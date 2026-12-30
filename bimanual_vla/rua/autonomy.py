"""One explicitly started right-arm task. No queued actions or automatic recovery."""
from collections import deque
from contextlib import contextmanager
from dataclasses import replace
import threading
import time

import numpy as np

from . import client, episode, motion_log, rgbd, right_arm as arm, segmentation

MAX_STEPS = 256
MAX_SECONDS = 1200
# Same base-centred envelope as planning.environment. Do not exempt low Z.
WORKSPACE_RADIUS_M = 1.1


class RunGuard:
    """Event interface shared by the UI and the low-level sender."""
    def __init__(self):
        self.event = threading.Event()
        self.last_poll = time.monotonic()
        self.deadline = self.last_poll + MAX_SECONDS
        self.reason = ""
        self.last_error = ""
        self.ui_work = ("event loop", self.last_poll)
        self.last_ui_work = ("none", 0.)
        self.heartbeat_failure = None

    @contextmanager
    def ui_phase(self, name):
        previous = self.ui_work
        started = time.monotonic()
        self.ui_work = name, started
        try:
            yield
        finally:
            self.last_ui_work = name, time.monotonic() - started
            self.ui_work = previous

    def heartbeat(self):
        if not self.is_set():
            self.last_poll = time.monotonic()
            self.ui_work = ("event loop", self.last_poll)

    def set(self):
        self.reason = self.reason or "Operator stop"
        self.event.set()

    def is_set(self):
        now = time.monotonic()
        if not self.event.is_set() and (now >= self.deadline or now - self.last_poll > 1):
            self.reason = "Time limit" if now >= self.deadline else "UI heartbeat lost"
            if self.reason == "UI heartbeat lost":
                phase, started = self.ui_work
                last, duration = self.last_ui_work
                self.heartbeat_failure = dict(gap_s=now-self.last_poll, phase=phase,
                                              phase_s=now-started, last_phase=last, last_s=duration)
            self.set()
        return self.event.is_set()

    def wait(self, timeout):
        return self.event.wait(timeout) or self.is_set()

    def check(self):
        if self.is_set():
            raise RuntimeError(self.reason)


def capture(live, identity):
    try:
        views, obs = arm.capture({}, 0, live=live)
    except arm.RecaptureZero as exc:
        views, obs = arm.capture({}, 0, live=live)
        if (obs.binding != exc.observation.binding or obs.tx != exc.observation.tx
                or obs.taken <= exc.observation.taken):
            raise RuntimeError("CAN changed or stale capture after joint zero")
        arm.check_limits(obs.q, arm.piper_limits.feedback_limits(), phase="Reacquired snapshot")
        arm.check_pose(np.asarray(obs.q), exc.reference, phase="Reacquired snapshot",
                       joint_limit=.0003, grip_limit=.0001)
        if obs.after_capture is not None:
            arm.check_limits(obs.after_capture, arm.piper_limits.feedback_limits(), phase="After recapture")
            arm.check_pose(np.asarray(obs.after_capture), exc.reference, phase="After recapture",
                           joint_limit=.0003, grip_limit=.0001)
    if obs.binding != identity or not isinstance(views, rgbd.Views) or obs.scene is not views:
        raise ValueError("Right arm or RGB-D binding changed")
    rgbd.check_depth(views)
    return obs


class SceneChanged(RuntimeError):
    """The current observation should replace the one used to plan an action."""


def recheck(obs, updated):
    if obs.tx != updated.tx or obs.binding != updated.binding:
        raise RuntimeError("CAN changed during planning")
    arm.verify(obs)
    arm.check_pose(np.asarray(updated.q), obs.q)
    return compare_views(obs, updated)


def compare_views(obs, updated):
    # A new obstacle or a moved object can invalidate a proposal even if IK still works.
    warnings = []
    for key, frame in obs.scene.frames.items():
        current = updated.scene.frames[key]
        a, b = frame.points_xyz_m, current.points_xyz_m
        valid_a, valid_b = rgbd.valid(a), rgbd.valid(b)
        changed = valid_a & valid_b & (np.abs(a[..., 2] - b[..., 2]) > .025)
        lost = valid_a & ~valid_b
        color = np.max(abs(frame.color_rgb.astype(np.int16) - current.color_rgb), axis=2) > 60
        reason = _change_reason(changed, lost, color)
        if not reason:
            continue
        # Both observations must locate a changed pixel beyond the workspace.
        # Use each frame's own extrinsics, especially for the moving wrist.
        located = valid_a & valid_b
        if key == "Right wrist":
            # The target-depth ceiling is not a visibility cutoff. Measured
            # distant points can establish background, but holes cannot.
            far_a = np.isfinite(a).all(axis=-1) & (a[..., 2] >= rgbd.MAX_DEPTH_M)
            far_b = np.isfinite(b).all(axis=-1) & (b[..., 2] >= rgbd.MAX_DEPTH_M)
            located = (valid_a | far_a) & (valid_b | far_b)
        candidates = located & (changed | lost | color)
        outside = np.zeros_like(candidates)
        if candidates.any():
            before = rgbd.transform(a[candidates], rgbd.rigid(obs.scene.matrices[key]))
            after = rgbd.transform(b[candidates], rgbd.rigid(updated.scene.matrices[key]))
            outside[candidates] = ((np.linalg.norm(before, axis=1) > WORKSPACE_RADIUS_M)
                                   & (np.linalg.norm(after, axis=1) > WORKSPACE_RADIUS_M))
        if outside.any():
            remaining = _change_reason(changed & ~outside, lost & ~outside, color & ~outside)
            if not remaining:
                warnings.append(f"{key}: background change beyond {WORKSPACE_RADIUS_M} m "
                                f"from arm base ({outside.sum()} pixels)")
                continue
            reason = remaining
        motion_log.record("scene_change", camera=key, reason=reason,
                          ignored_background=int(outside.sum()),
                          unknown_depth=int(((changed | lost | color) & ~located).sum()))
        raise SceneChanged(f"{key}: {reason}. Frame totals: depth shift {changed.mean():.1%}, "
                           f"depth loss {lost.mean():.1%}, color {color.mean():.1%}.")
    return "\nWarning: " + " / ".join(warnings) if warnings else ""


def preflight_recheck(obs, updated):
    try:
        return recheck(obs, updated)
    except arm.SnapshotExpired:
        # recheck already validated binding and tx. Expiry must not mask drift.
        arm.verify(updated)
        arm.check_pose(np.asarray(updated.q), obs.q)
        raise


def stable_after_drift(old, first, drift, live, identity, stop):
    """Read-only reobservation. Reject any jump within the new sample window."""
    previous = old
    warnings = set()
    samples = [drift.actual]
    for i in range(3):
        stop.check()
        current = first if i == 0 else capture(live, identity)
        if current.tx != old.tx or current.binding != old.binding:
            raise RuntimeError("CAN changed during snapshot recovery")
        if not (current.taken > previous.taken and all(
                current.scene.frames[k].timestamp_s > previous.scene.frames[k].timestamp_s
                for k in previous.scene.frames)):
            raise RuntimeError("Snapshot recovery requires fresh camera pairs")
        # Include the CAN reading taken just after the image pair, even if
        # the arm returned to its initial position by the next verification.
        batch = [np.asarray(current.q), arm.verify(current)]
        if current.after_capture is not None:
            batch.append(np.asarray(current.after_capture))
        samples.extend(batch)
        for q in batch:
            arm.check_limits(q, arm.piper_limits.feedback_limits(), phase="Snapshot recovery")
        motion_log.record("snapshot_resample", sample=i+1, actual=current.q, reference=old.q)
        if np.any(np.ptp(samples, axis=0) > np.array([.0003]*6 + [.0001])):
            raise RuntimeError("Unstable joint or jaw feedback during snapshot recovery")
        warnings.add(compare_views(previous, current))
        if i == 2:
            warnings.add(compare_views(first, current))
        previous = current
    stop.check()
    # The old-to-new delta restricts automatic continuation, never acquisition.
    for q in samples:
        arm.check_pose(q, old.q, phase="Snapshot recovery", joint_limit=.006, grip_limit=.0001)
    return current, "".join(sorted(warnings))


def _change_reason(changed, lost, color):
    import cv2
    total = (changed | lost | color).mean()
    if total > .04:
        return f"changed pixels {total:.2%} > 4%"
    for mask, size, label in ((color, 24, "color change"), (changed, 48, "depth change"),
                              (lost, 48, "depth loss")):
        scores = cv2.boxFilter(mask.astype(np.float32), -1, (size, size))
        _, peak, _, (x, y) = cv2.minMaxLoc(scores)
        if peak > .65:
            return f"local {label} > 65% ({size}×{size}) at ({x}, {y})"
    return ""


def position(q):
    return np.r_[arm.eef(q)[:3, 3], q[6]] * 1000


def _proposal(args, obs, det, context, stop, report, confirming):
    rejected = None
    while True:
        stop.check()
        text, calls = client.preview(*args, obs.scene, right_opening=obs.q[6]/arm.GRIPPER_MAX_M,
                                     visual_hint=det.hint, overlay=det.overlay, context=context,
                                     task_guard=stop)
        stop.check()
        arm.verify(obs)
        evidence = episode.finish(calls)
        if confirming and not evidence:
            raise RuntimeError("Completion was not confirmed on the next frame")
        if not calls:
            raise ValueError("Model returned no action tool. No motion from text.\n" + text[:600])
        if evidence:
            return calls, evidence, []
        try:
            points = arm.waypoints(obs, calls)
        except arm.ProposalTooLong as exc:
            if rejected:
                raise ValueError(f"{rejected}\nReplan also rejected. {exc}") from exc
            rejected = str(exc)
            report((rejected + "\nRequesting a shorter displacement once…", None))
            context += (f"\n{rejected} Nothing moved. Reassess this image. If safe, propose only "
                        "a shorter intermediate right-arm goto in metres, within 0.030 m total. "
                        "Do not switch to the gripper. If uncertain, stop with text.")
            continue
        if rejected and calls[0]["function"]["name"] != "goto":
            raise ValueError(f"{rejected}\nExpected a shorter goto, received a different action.")
        return calls, None, points


def run_segmented(args, live, identity, sam, stop, report, *, collision_check=True):
    history = episode.Episode()
    stop.check()
    targets = client.extract_targets(*args, live.fresh(), stop.check)
    if not targets:
        raise ValueError("No task objects identified")
    stop.check()
    sam.start()
    recent = deque(maxlen=8)
    previous = completed = expected_tx = None
    pending = deque()
    baseline = ()
    steps = 0
    while True:
        stop.check()
        context = history.begin(max_turns=MAX_STEPS + 2, max_seconds=MAX_SECONDS)
        obs = capture(live, identity)
        if expected_tx is not None and obs.tx != expected_tx:
            raise RuntimeError("Unexpected CAN traffic between steps")
        current = position(obs.q)
        if previous is not None:
            arm.check_pose(np.asarray(obs.q), previous)
            if np.linalg.norm(current - recent[-1]) < .08:
                raise RuntimeError("No measured progress")
            if sum(np.linalg.norm(current - p) < .4 for p in recent) >= 2:
                raise RuntimeError("Repeated pose or oscillation")
        recent.append(current)
        stop.check()
        det = segmentation.locate(obs.scene, targets)
        report((f"{steps} verified · checking next action\n{det.hint}", det))
        if det.issues:
            raise ValueError("; ".join(det.issues))
        stop.check()
        if pending:
            bounds = np.asarray(det.bounds)
            if bounds.shape != baseline.shape or np.max(np.abs(bounds - baseline)) > 10:
                raise RuntimeError("Target moved during segmented motion")
        else:
            context += (f"\nVerified steps: {steps}. Right EEF XYZ in base (m): "
                        f"{(current[:3]/1000).round(5).tolist()}. SAM3 surface medians are not grasp poses.")
            if completed:
                context += "\nRecheck completion on these new images. Only finish is allowed."
            calls, evidence, points = _proposal(args, obs, det, context, stop, report, completed is not None)
            if completed:
                recheck(completed[0], obs)
            if evidence:
                recheck(obs, capture(live, identity))
                stop.check()
                if completed:
                    return f"Model reports completion twice · {steps} verified steps\n{completed[1]}\n{evidence}"
                completed = obs, evidence
                previous = None
                report(("Checking completion on a fresh observation…", None))
                continue
            pending.extend(points)
            if pending:
                if not det.bounds:
                    raise RuntimeError("Missing target bounds for segmented motion")
                baseline = np.asarray(det.bounds)
                total = len(pending)
        if steps + max(1, len(pending)) > MAX_STEPS:
            raise RuntimeError("Step limit reached")
        progress = ""
        if pending:
            progress = f" · segment {total - len(pending) + 1}/{total}"
            delta = pending.popleft() - arm.eef(obs.q)[:3, 3]
            calls = [{"type": "function", "function": {"name": "goto",
                      "arguments": {"arm": "right", "by": delta.tolist()}}}]
        plan_kwargs = {} if collision_check else {"collision_check": False}
        step = arm.plan(obs, calls, **plan_kwargs)
        stop.check()
        updated = capture(live, identity)
        warning = recheck(obs, updated)
        # Keep the original pose and age. Only refresh the obstacle cloud.
        checked = replace(obs, scene=updated.scene)
        if collision_check:
            arm.check_motion(obs.q, step.target, checked.scene)
        stop.check()
        report((f"Executing right step {steps+1}{progress}{warning}\n{step.summary}", None))
        result = arm.execute(replace(step, observation=checked), stop, **plan_kwargs)
        expected_tx = arm.tx_count(identity[1])
        steps += 1
        previous = step.target
        history.record("verified execution", step.summary + "\n" + result)
        report((f"{steps} verified · observing again\n{result}", None))


def run(args, live, identity, sam, stop, report, *, collision_check=True):
    """The GUI always enters the official runtime. Never fall back to a different protocol."""
    from . import episode
    episode.load_harness()
    try:
        from . import official
    except ImportError as exc:
        raise RuntimeError(f"Fast-RUA runtime unavailable: {exc}. See docs/deployment/RUA.md") from exc
    from . import motion_log
    with motion_log.session(stop):
        return official.run(args, live, identity, sam, stop, report, collision_check=collision_check)
