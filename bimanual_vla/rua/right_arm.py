"""Single-use right Piper plans. Only execute() opens the SDK command port."""
from collections import deque
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
import math
from pathlib import Path
import socket
import struct
import time

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_vla.collection.can_identity import resolve_can_selector
from bimanual_vla.collection.home import competing_controller_processes
from bimanual_vla.collection.output import require_can_interface_up
from bimanual_vla.deployment.client import PiperContinuousIK, RAD_FACTOR, GRIPPER_FACTOR, connect_piper as _connect_piper
from .piper_limits import GRIPPER_MAX_M, check_limits, check_reference, check_inward, outside_limits
from bimanual_vla.deployment.execution_defaults import DEFAULT_INFERENCE_SPEED_PCT
from bimanual_vla.deployment.hardware_safety import NOMINAL_JOINT_LIMITS_RAD, effective_speed
from bimanual_vla.deployment.trajectory import smootherstep
from bimanual_vla.hardware_config import load_hardware_config, role_selector
from .client import snapshot, strict_json
from . import planning, rgbd, piper_servo, motion_log, piper_limits
from .piper_feedback import ZeroReview, zero_axis
from bimanual_vla.deployment.piper_execution import anchor_drift, jaw_units, joint_units, match_joints
from .piper_feedback import PAUSE_REVIEW, CARRIED_WIDTH, check_status, IdleJ4, IdleZero, MotionFeedback, FAST, DRIVERS, nearest_pose, check_carry_width

MAX_AGE = 30.0
MAX_STEP = .005  # metres, including change of jaw opening
MAX_PROPOSAL = .040  # autonomous XYZ only, never sent as a single target
MAX_ANGLE = .045  # radians per joint per proposal
SPEED_PERCENT = 5  # Reviewed single steps only.
FRAME_IDS = FAST | DRIVERS


@dataclass(frozen=True)
class Observation:
    binding: tuple
    taken: float
    q: tuple
    tx: int
    scene: object = None
    after_capture: tuple | None = None


@dataclass(frozen=True)
class Plan:
    observation: Observation
    kind: str
    target: tuple
    summary: str


def connect_piper(selector):
    """Make SDK transmissions visible to the separate RUA echo monitor."""
    driver = _connect_piper(selector)
    try:
        # piper_sdk 0.7.0a1 disables local loopback on its SocketCAN sender.
        # Leave CAN_RAW_RECV_OWN_MSGS off. Only other sockets need echoes.
        sender = driver.GetCanBus().send_bus.socket
        sender.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_LOOPBACK, 1)
        if sender.getsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_LOOPBACK) != 1:
            raise RuntimeError("Cannot verify local Piper CAN loopback")
        return driver
    except BaseException:
        driver.DisconnectPort()
        raise


def binding():
    config = load_hardware_config()
    serial = role_selector(config, "right")
    if not serial.startswith("serial:") or serial == role_selector(config, "left"):
        raise ValueError("Configure a unique right CAN serial in Devices.")
    name = resolve_can_selector(serial)
    require_can_interface_up(name)
    return serial, name, socket.if_nametoindex(name)


def tx_count(name):
    return int((Path("/sys/class/net") / name / "statistics/tx_packets").read_text())


@contextmanager
def idle_feedback(obs):
    """One receive-only socket for a model wait. No SDK or command echoes."""
    name = obs.binding[1]

    def verify_identity():
        if binding() != obs.binding or tx_count(name) != obs.tx:
            raise RuntimeError("CAN binding or activity changed during inference")

    verify_identity()
    receiver = MotionFeedback(name)
    if abs(obs.q[3] * RAD_FACTOR - 304) < 1e-6 and obs.q[6] <= .001:
        receiver.j4 = IdleJ4()
    receiver.idle_zero = IdleZero(obs.q, RAD_FACTOR, GRIPPER_FACTOR,
                                  legacy_j4=getattr(receiver, "j4", None) is not None)
    with receiver as reader:
        def read():
            return _decode(reader.read())

        read.j4 = getattr(reader, "j4", None)
        read.idle_zero = getattr(reader, "idle_zero", None)
        yield read
    verify_identity()


def feedback(name):
    """Fresh V2 frames only. No SDK initialization or transmit during preview."""
    frames = {}
    received = 0

    def timeout_error():
        missing = [f"0x{k:03X}" for k in sorted(FRAME_IDS - frames.keys())]
        motion_log.record("feedback_timeout", interface=name, packets=received, missing=missing)
        if not received:
            detail = "No CAN traffic. Check right arm power and CAN cable."
        elif missing:
            detail = "Missing " + ", ".join(missing)
        else:
            detail = "Feedback arrived too late."
        return RuntimeError(f"Right arm CAN feedback timed out on {name} (60 ms). {detail}")

    deadline = time.monotonic() + .06
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.bind((name,))
        while frames.keys() != FRAME_IDS:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise timeout_error()
            bus.settimeout(remaining)
            try:
                packet, _, flags, _ = bus.recvmsg(16)
            except socket.timeout as exc:
                raise timeout_error() from exc
            received += 1
            key, size, data = struct.unpack("=IB3x8s", packet)
            if 0x150 <= key <= 0x159:
                # SocketCAN marks local traffic, but cannot identify which
                # process sent it. Never whitelist a frame based on this flag.
                source = "local host, sender unknown" if flags & socket.MSG_DONTROUTE else "bus RX"
                raise RuntimeError(f"Unexpected control frame 0x{key:03X} on {name} ({source}). "
                                   "Stopped to avoid conflicting commands.")
            if key in FRAME_IDS and size == 8:
                frames[key] = data
    if time.monotonic() > deadline:
        raise timeout_error()
    return _decode(frames)


def _decode(frames):
    check_status(0x2A1, frames[0x2A1])
    if any(frames[i][5] != 0x40 for i in range(0x261, 0x267)) or frames[0x2A8][6] & 0x7f != 0x40:
        raise RuntimeError("Right drivers and gripper must be enabled and fault-free.")
    joints = struct.unpack(">6i", b"".join(frames[i] for i in range(0x2A5, 0x2A8)))
    opening = struct.unpack_from(">i", frames[0x2A8])[0] / GRIPPER_FACTOR
    q = np.r_[np.asarray(joints) / RAD_FACTOR, opening]
    try:
        check_limits(q, piper_limits.feedback_limits(), measured=True, phase="CAN feedback")
    except ValueError:
        motion_log.record("feedback_limit", actual=q, limits=piper_limits.feedback_limits())
        raise
    return q


TRACKING_RAD = .012
MAX_LAG_S = .050
MAX_LEAD_RAD = .036
CONFIRM_SAMPLES = 3
MAX_CATCHUP_S = .080
MIN_PROGRESS_RAD = .0001
STARTUP_OVERSHOOT_RAD = .015
STARTUP_TICKS = 10
STARTUP_COAST_S = .030
STARTUP_REBOUND_RAD = .0005
RECOVERY_WINDOW_S = .5


class SnapshotDrift(RuntimeError):
    """Mismatch between measured poses, never permission to send a trajectory."""

    def __init__(self, message, actual):
        super().__init__(message)
        self.actual = np.array(actual, dtype=float, copy=True)


def _joint_error(phase, q, reference, index, limit):
    actual, target = q[index], reference[index]
    return (f"{phase} tracking error J{index+1}: actual {actual:.5f}, target {target:.5f}, "
            f"error {abs(actual-target):.5f} rad ({math.degrees(abs(actual-target)):.2f} deg), "
            f"limit {limit:.5f} rad")


def check_pose(q, reference, *, tracking=False, phase="Snapshot", joint_limit=None, grip_limit=None):
    error = np.abs(np.asarray(q) - reference)
    if error.shape != (7,) or not np.isfinite(error).all():
        raise RuntimeError(f"{phase} tracking error: invalid pose")
    if joint_limit is None:
        joint_limit = TRACKING_RAD if tracking else .003
    if grip_limit is None:
        grip_limit = .0015 if tracking else .0006
    if anchor_drift(np.asarray(q)[:6], np.asarray(reference)[:6]) > joint_limit:
        index = int(np.argmax(error[:6]))
        message = _joint_error(phase, q, reference, index, joint_limit)
        if not tracking and phase == "Snapshot" and joint_limit == .003:
            raise SnapshotDrift(message, q)
        raise RuntimeError(message)
    if error[6] > grip_limit:
        raise RuntimeError(f"{phase} gripper tracking error: actual {q[6]*1000:.2f}, "
                           f"target {reference[6]*1000:.2f}, error {error[6]*1000:.2f} mm, "
                           f"limit {grip_limit*1000:.2f} mm")


class ConvergingTimeout(RuntimeError):
    """Only the catch-up deadline elapsed while every lagging axis was advancing."""


class StartupOvershoot:
    """Observe a single joint that ran ahead of a small inward reference."""

    @classmethod
    def detect(cls, start, last, actual, upcoming, tick, stamp):
        if not 2 <= tick <= STARTUP_TICKS or outside_limits(actual) or outside_limits(start):
            return None
        error = actual[:6]-last[:6]
        axes = np.flatnonzero(abs(error) > TRACKING_RAD)
        if len(axes) != 1 or np.max(abs(error)) > STARTUP_OVERSHOOT_RAD:
            return None
        axis = int(axes[0])
        travel = last[axis]-start[axis]
        # Never classify opposition to the commanded direction or a stationary
        # axis as an overshoot. Do not resume across a planned reversal.
        if (travel*error[axis] <= 0 or travel*(upcoming[axis]-last[axis]) < 0
                or np.max(abs(last[:6]-start[:6])) > TRACKING_RAD):
            return None
        return cls(axis, error[axis], stamp)

    def __init__(self, axis, error, stamp):
        self.axis = axis
        self.best = self.initial = self.last_error = abs(error)
        self.coasting = True
        self.sign = np.sign(error)
        self.since = self.previous = stamp

    def observe(self, actual, last, stamp):
        if not self.previous < stamp <= self.since + RECOVERY_WINDOW_S:
            raise RuntimeError("Startup recovery feedback stale or timed out")
        self.previous = stamp
        check_pose(actual, last, tracking=True, phase="Startup pause", joint_limit=STARTUP_OVERSHOOT_RAD)
        error = actual[:6]-last[:6]
        if np.any(abs(np.delete(error, self.axis)) > TRACKING_RAD):
            raise RuntimeError("Multiple tracking errors during startup pause")
        signed = self.sign*error[self.axis]
        elapsed = stamp - self.since
        # Only the initial same-direction run-on can move the baseline.
        # Once the axis starts returning, never reopen this window.
        if (stamp > self.since + STARTUP_COAST_S or signed <= 0
                or signed < self.best - STARTUP_REBOUND_RAD):
            self.coasting = False
        if self.coasting:
            self.best = max(self.best, signed)
        else:
            still_outward = (signed > self.initial + STARTUP_REBOUND_RAD
                             and signed >= self.last_error)
            if signed < -.003 or signed > self.best + STARTUP_REBOUND_RAD or still_outward:
                raise RuntimeError(f"J{self.axis+1} diverged during startup pause "
                                   f"at {elapsed*1000:.1f} ms, error {signed:.5f} rad "
                                   f"(previous {self.last_error:.5f} rad)")
            self.best = min(self.best, abs(signed))
        self.last_error = signed


class JointTracking:
    """Segment-local comparison against complete, recently echoed joint commands."""

    def __init__(self, start):
        self.history = deque(maxlen=8)
        self.adaptive = None
        self.previous = np.asarray(start[:6]).copy()
        self.last_stamp = None
        self.blocked = 0
        self.stalled = np.zeros(6, dtype=int)
        self.hold_since = None
        self.catchup = False
        self.initial_error = None
        self.best_error = None
        self.unimproved = np.zeros(6, dtype=int)

    def _hold(self, stamp, error, phase, actual, last, aligned_at):
        """Wait on a fixed target. A moving joint cannot mask a stuck sibling."""
        remaining = abs(error)
        if self.hold_since is None:
            self.hold_since = stamp
            self.best_error = remaining.copy()
            self.unimproved.fill(0)
        self.blocked += 1
        elapsed = stamp - self.hold_since
        improved = self.best_error - remaining >= MIN_PROGRESS_RAD
        lagging = remaining > TRACKING_RAD
        self.unimproved = np.where(lagging & ~improved, self.unimproved + 1, 0)
        diverging = lagging & (remaining > self.best_error + .003)
        self.best_error[improved] = remaining[improved]
        if diverging.any():
            bad = int(np.argmax(np.where(diverging, remaining - self.best_error, 0.)))
            reason = "moving away from held target"
        elif self.unimproved.max() >= CONFIRM_SAMPLES:
            bad = int(self.unimproved.argmax())
            reason = "no progress"
        elif elapsed >= MAX_CATCHUP_S - 1e-6:
            bad = int(remaining.argmax())
            reason = "catch-up timeout"
        else:
            return False
        detail = _joint_error(phase, actual, last, bad, TRACKING_RAD)
        failure = (ConvergingTimeout if reason == "catch-up timeout" and lagging.any()
                   and improved[lagging].all() else RuntimeError)
        raise failure(f"{detail}, {reason}, held for {self.blocked} samples "
                      f"({elapsed*1000:.1f} ms), matched command age {(stamp-aligned_at)*1000:.1f} ms")

    def ready(self, actual, last, reader, phase, upcoming=None):
        stamp, sent = reader.joint_time, reader.command_time
        if sent is None or not math.isfinite(sent) or not math.isfinite(stamp):
            raise RuntimeError(f"{phase}: missing joint command or feedback timestamp")
        if self.last_stamp is not None and stamp <= self.last_stamp:
            raise RuntimeError(f"{phase}: repeated joint feedback timestamp")
        self.last_stamp = stamp
        # During a hold, repeated observations must not renew an old command.
        if not self.history or sent > self.history[-1][0]:
            self.history.append((sent, last.copy()))
        elif sent < self.history[-1][0]:
            raise RuntimeError(f"{phase}: joint command clock moved backward")
        check_pose(actual, last, tracking=True, phase=phase, joint_limit=MAX_LEAD_RAD)
        error = last[:6] - actual[:6]
        progress = (actual[:6] - self.previous) * np.sign(error)
        self.previous = actual[:6].copy()
        self.stalled = np.where((abs(error) > TRACKING_RAD) & (progress <= .00002),
                                self.stalled + 1, 0)
        # The latest target remains valid after settling. Older targets expire
        # against feedback time, never model time or the number of loop ticks.
        match = match_joints(actual[:6], ((t, q[:6], ()) for t, q in self.history),
                             stamp, MAX_LAG_S, held_at=sent)
        if match is None:
            raise RuntimeError(f"{phase}: feedback predates the first joint command")
        _, aligned_at, aligned = match
        residual = abs(aligned[:6] - actual[:6])
        # A plausible older pose must not authorize movement in the wrong direction.
        reversing = ((abs(error) > TRACKING_RAD) & (progress < -MIN_PROGRESS_RAD)).any()
        lead = np.max(abs(upcoming[:6]-actual[:6])) if upcoming is not None else 0.
        too_far = lead > MAX_LEAD_RAD
        if self.adaptive is not None and upcoming is not None and not self.blocked:
            self.adaptive.observe(stamp - aligned_at, float(lead),
                                  float(np.max(abs(upcoming[:6] - last[:6]))))
        if self.blocked:
            # Track each initially lagging axis against the unchanged last command.
            axes = self.initial_error > TRACKING_RAD
            if (reversing or self.stalled.max() >= 2
                    or np.any((abs(error) > TRACKING_RAD) & ~axes)
                    or np.any(abs(error[axes]) > self.best_error[axes] + MIN_PROGRESS_RAD)):
                self.catchup = False
        if (reversing or self.stalled.max() >= 2 or residual.max() > TRACKING_RAD or too_far
                or (self.blocked and np.max(abs(error)) > TRACKING_RAD)):
            if not self.blocked:
                self.initial_error = abs(error)
                self.catchup = bool(too_far and not reversing and self.stalled.max() < 2)
            motion_log.record("tracking_pause", reversing=bool(reversing),
                              stalled=bool(self.stalled.max() >= 2), residual_rad=residual,
                              excessive_lead=bool(too_far), matched_age_s=stamp-aligned_at)
            return self._hold(stamp, error, phase, actual, last, aligned_at)
        if self.blocked:
            axes = self.initial_error > TRACKING_RAD
            if (stamp-self.hold_since > MAX_CATCHUP_S
                    or np.any(self.initial_error[axes]-abs(error[axes]) < MIN_PROGRESS_RAD)):
                self.catchup = False
            motion_log.record("catchup", eligible=self.catchup, initial_rad=self.initial_error,
                              remaining_rad=abs(error), elapsed_s=stamp-self.hold_since)
        self.blocked = 0
        self.hold_since = None
        return True


class SnapshotExpired(ValueError):
    """Only a stale pre-dispatch snapshot can be replaced automatically."""


def fresh(obs):
    age = time.monotonic() - obs.taken
    if not math.isfinite(age) or age < 0:
        raise ValueError("Invalid snapshot timestamp")
    if age > MAX_AGE:
        raise SnapshotExpired("Snapshot expired. Capture again.")


def _review_zero(name, reference, actual, phase, check, *, reader=None, deadline=None):
    """Read only. A fresh return to the legal reference is required, never fill a zero."""
    axis = zero_axis(reference, actual)
    if axis is None:
        return None
    began = time.monotonic()
    stamp = time.time() if reader is None else reader.stamps[0x2A5+axis//2]
    motion_log.record("joint_zero_suspect", phase=phase, joint=axis+1,
                      actual=actual, reference=reference)
    check_limits(reference, piper_limits.feedback_limits(), phase=phase)
    check_limits(actual, piper_limits.feedback_limits(), phase=phase)
    if CARRIED_WIDTH.get() is not None:
        raise RuntimeError("Joint zero while carrying")
    tx = tx_count(name)
    review = ZeroReview(reference, axis, stamp, RAD_FACTOR, GRIPPER_FACTOR)
    with ExitStack() as stack:
        if reader is None:
            receiver = MotionFeedback(name)
            receiver.monitor_motors = True
            reader = stack.enter_context(receiver)
        reader.zero_review = review
        stack.callback(setattr, reader, "zero_review", None)
        while True:
            check()
            now = time.monotonic()
            if now-began >= .35 or (deadline is not None and now >= deadline):
                raise RuntimeError(f"{phase}: J{axis+1} zero review expired")
            measured = _decode(reader.read())
            check_limits(measured, piper_limits.feedback_limits(), phase=phase)
            if review.ready:
                break
            time.sleep(.005)
    check()
    if tx_count(name) != tx or (deadline is not None and time.monotonic() >= deadline):
        raise RuntimeError(f"{phase}: CAN activity or timeout during joint review")
    check_pose(measured, reference, phase=phase, joint_limit=.0003, grip_limit=.0001)
    motion_log.record("joint_zero_restored", phase=phase, joint=axis+1, actual=measured)
    return measured


class RecaptureZero(SnapshotDrift):
    """An image may have been aligned with an unreliable joint sample."""

    def __init__(self, observation, reference, measured):
        super().__init__("Joint zero invalidated camera pair. Recapture required.", measured)
        self.observation = observation
        self.reference = reference


def verify(obs):
    fresh(obs)
    if binding() != obs.binding or tx_count(obs.binding[1]) != obs.tx:
        raise RuntimeError("CAN binding or activity changed. Capture again.")
    actual = feedback(obs.binding[1])
    if zero_axis(obs.q, actual) is not None:
        restored = _review_zero(obs.binding[1], obs.q, actual, "Snapshot", lambda: fresh(obs))
        raise RecaptureZero(obs, obs.q, restored)
    check_pose(actual, obs.q)
    return actual


def capture(selectors, fps, *, live=None):
    identity = binding()
    name = identity[1]
    tx = tx_count(name)
    before = feedback(name)
    obs = Observation(identity, time.monotonic(), tuple(before), tx)
    if live is not None:
        images = live.fresh()
    else:
        images = snapshot({k: selectors[k] for k in ("cam_high", "cam_right_wrist")}, fps)
    after = verify(obs)
    if zero_axis(after, before) is not None:
        # No trustworthy pre-exposure reference. Never promote the later
        # sample to a replacement pose for this image.
        check_limits(after, piper_limits.feedback_limits(), phase="After exposure")
        raise RecaptureZero(obs, after, after)
    if isinstance(images, rgbd.Views):
        pose = nearest_pose([(obs.taken, before), (time.monotonic(), after)],
                            images.frames["Right wrist"].timestamp_s)
        images.bind_wrist(identity, eef(pose))
        obs = Observation(identity, obs.taken, obs.q, tx, images, tuple(after))
    return images, obs


def eef(q):
    pose = np.eye(4)
    pose[:3, 3], pose[:3, :3] = PiperContinuousIK().pose(q[:6])
    return pose


def scene_cloud(views):
    if views is None:
        return None
    return np.concatenate([views.cloud(key) for key in views.matrices])


def check_motion(start, goal, views):
    return planning.check_path(start, goal, scene_cloud(views))


def number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("Expected a finite JSON number.")
    return float(x)


def _motion(calls):
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ValueError("Expected exactly one tool call.")
    call = calls[0]
    fn = call.get("function")
    if (call.get("type") != "function" or set(call) - {"id", "type", "function", "index"}
            or not isinstance(fn, dict) or set(fn) != {"name", "arguments"}):
        raise ValueError("Malformed tool call.")
    args = fn["arguments"]
    if isinstance(args, str):
        args = strict_json(args)
    kind = fn["name"]
    if kind not in ("goto", "gripper"):
        raise ValueError(f"Unsupported right arm tool {str(kind)[:60]!r}. Expected goto or gripper.")
    if not isinstance(args, dict):
        raise ValueError(f"{kind}: expected a JSON object, got {type(args).__name__}.")
    if "arm" not in args:
        raise ValueError(f'{kind}: missing required "arm":"right". Received keys: {list(args)[:6]!s:.120}')
    if args["arm"] != "right":
        raise ValueError(f'{kind}: rejected arm={str(args["arm"])[:40]!r}. Only "right" is allowed.')
    return kind, args


def _delta(args):
    if set(args) != {"arm", "by"} or not isinstance(args["by"], list) or len(args["by"]) != 3:
        raise ValueError("Expected arm and three numeric displacements in by.")
    return np.array([number(x) for x in args["by"]])


class ProposalTooLong(ValueError):
    """A well-formed right-arm translation needs a shorter proposal."""


def waypoints(obs, calls):
    """Fixed base-frame destinations. Do not accumulate tracking error across segments."""
    kind, args = _motion(calls)
    if kind != "goto":
        return []
    delta = _delta(args)
    distance = math.hypot(*delta)
    if not .0005 <= distance <= MAX_PROPOSAL:
        xyz = ", ".join(f"{float(x)*1000:.7g}" for x in delta)
        detail = (f"Rejected goto: XYZ [{xyz}] mm, total {distance*1000:.7g} mm. "
                  f"Allowed total: 0.5–{MAX_PROPOSAL*1000:g} mm.")
        if distance > MAX_PROPOSAL:
            raise ProposalTooLong(detail)
        raise ValueError(detail)
    if distance <= MAX_STEP:
        return []
    # Keep room for measured endpoint error before re-planning the next segment.
    count = math.ceil(distance / (MAX_STEP - .0005))
    start = eef(obs.q)[:3, 3]
    return [start + delta * (i / count) for i in range(1, count + 1)]


def plan(obs, calls, *, collision_check=True):
    fresh(obs)
    kind, args = _motion(calls)
    q = np.array(obs.q)
    target = q.copy()
    if kind == "goto" and set(args) == {"arm", "by"}:
        delta = _delta(args)
        if not .0005 <= np.linalg.norm(delta) <= MAX_STEP:
            raise ValueError("Right base displacement must be 0.5–5 mm.")
        ik = PiperContinuousIK()
        xyz, rotation = ik.pose(q[:6])
        goal = xyz + delta
        target[:6] = ik.solve(q[:6], goal, Rotation.from_matrix(rotation).as_euler("xyz", degrees=True),
                              max_joint_step_rad=MAX_ANGLE, position_tolerance_m=.00025,
                              rotation_tolerance_rad=.003, max_nfev=80,
                              joint_limits=NOMINAL_JOINT_LIMITS_RAD.copy())
        reached, orientation = ik.pose(target[:6])
        if (np.max(np.abs(target[:6]-q[:6])) > MAX_ANGLE or np.linalg.norm(reached-goal) > .00025
                or Rotation.from_matrix(rotation.T @ orientation).magnitude() > .003):
            raise ValueError("IK accuracy or joint step outside bounds.")
        summary = (f"Right base XYZ Δ (mm)  {np.round(delta*1000, 3)}\n"
                   f"Target XYZ (mm)  {np.round(goal*1000, 3)}\n"
                   f"Target joints (°)  {np.round(np.degrees(target[:6]), 3)}")
    elif kind == "gripper" and set(args) == {"arm", "opening"}:
        target[6] = number(args["opening"]) * GRIPPER_MAX_M
        if not .0001 <= abs(target[6]-q[6]) <= MAX_STEP:
            raise ValueError("Gripper opening change must be 0.1–5 mm.")
        summary = f"Right gripper (mm)  {q[6]*1000:.3f} → {target[6]*1000:.3f}"
    else:
        raise ValueError("Unsupported tool name or arguments.")
    check_limits(target, NOMINAL_JOINT_LIMITS_RAD)
    if collision_check:
        count = check_motion(q, target, obs.scene)
        checks = "self + table + observed depth" if obs.scene is not None else "self + table only (no depth)"
        summary += f"\nChecked {count + 1} path samples · {checks}"
    else:
        summary += "\nCollision check disabled"
    return Plan(obs, kind, tuple(target), summary)


def execute(step, stop, *, collision_check=True):
    """Run only within a confirmed step or task. Never enable, recover, home or retry."""
    obs = step.observation
    if competing_controller_processes():
        raise RuntimeError("Close other robot consoles and controllers first.")
    verify(obs)
    if stop.is_set():
        raise RuntimeError("Cancelled.")
    arm = connect_piper(obs.binding[0])
    try:
        return _stream(step, arm, stop, collision_check=collision_check)
    finally:
        arm.DisconnectPort()


def _stream(step, arm, stop, *, collision_check=True):
    obs = step.observation
    name = obs.binding[1]
    from . import piper_path
    limits = piper_path.joint_limits(arm._vla_joint_limits)
    goal = np.array(step.target)
    if binding() != obs.binding or arm.GetCanName() != name:
        raise RuntimeError("Right CAN binding changed.")
    start = feedback(name)
    check_pose(start, obs.q)
    check_limits(start, limits, phase="Single-step start")
    check_limits(goal, limits, phase="Single-step target")
    grip = step.kind == "gripper"
    if step.kind not in ("goto", "gripper"):
        raise ValueError("Unknown action.")
    delta = goal - start
    if grip:
        if (goal[6]-obs.q[6])*delta[6] <= 0 or abs(start[6]-obs.q[6]) > .0001:
            raise RuntimeError("Gripper moved since capture.")
        delta[:6] = 0
    else:
        ik = PiperContinuousIK()
        original, _ = ik.pose(obs.q[:6])
        current, _ = ik.pose(start[:6])
        endpoint, _ = ik.pose(goal[:6])
        if (np.linalg.norm(original-current) > .0002
                or np.linalg.norm(endpoint-current) > MAX_STEP):
            raise RuntimeError("Right displacement changed or exceeded 5 mm.")
        delta[6] = 0
    if abs(delta[6]) > MAX_STEP or np.max(abs(delta[:6])) > MAX_ANGLE:
        raise RuntimeError("Start pose changed. Capture again.")
    if collision_check:
        check_motion(start, start + delta, obs.scene)
    speed = effective_speed({"right": arm}, .04, speed_pct=SPEED_PERCENT)
    if not 0 < speed <= .04:
        raise RuntimeError("Invalid driver speed.")
    # Quintic peak slope is 1.875. Never advance by elapsed wall time on a delayed tick.
    ticks = math.ceil(50 * max(1., 2 * np.max(abs(delta[:6])) / speed, 2 * abs(delta[6]) / .003))
    if ticks > 250:
        raise RuntimeError("Driver speed too low.")
    if time.monotonic() - obs.taken + ticks * .04 + .3 >= MAX_AGE:
        raise RuntimeError("Not enough time left for this step. Capture again.")
    def check_stop():
        if stop.is_set():
            raise RuntimeError("Stopped.")

    last = start
    for i in range(1, ticks + 1):
        if stop.wait(.02):
            raise RuntimeError("Stopped sending targets. Check the arm before continuing.")
        actual = feedback(name)
        check_limits(actual, limits)
        check_pose(actual, last, tracking=True)
        fresh(obs)
        if socket.if_nametoindex(name) != obs.binding[2] or stop.is_set():
            raise RuntimeError("Stopped or CAN changed.")
        last = start + smootherstep(i / ticks) * delta
        check_limits(last, limits)
        joints = None if grip else joint_units(last[:6])
        if joints is not None:
            last[:6] = np.asarray(joints) / RAD_FACTOR
            check_limits(last, limits, phase="Quantized single-step command")
        piper_servo.publish_right(arm, joints, jaw_units(last[6]) if grip else None,
                                  SPEED_PERCENT, check_stop)
    if stop.wait(.2):
        raise RuntimeError("Stopped. Verify final position.")
    final = feedback(name)
    check_pose(final, last)
    if grip and abs(final[6]-last[6]) > .0001:
        raise RuntimeError("Gripper target not verified.")
    if not grip and np.linalg.norm(ik.pose(final[:6])[0]-endpoint) > .0004:
        raise RuntimeError("Right endpoint not verified.")
    return (f"Verified {step.kind}. Final joint angles (rad) {final[:6].round(5).tolist()}, "
            f"opening {final[6]*1000:.2f} mm. Reobserve before assuming task success.")


_REVIEWED_START = ContextVar("manual_boundary_start", default=None)
MANUAL_HOME = ContextVar("manual_home", default=None)
HOME_JOINT_RAD = .003
HOME_JAW_UM = 500


def at_home(q, target):
    """Saved joint space pose. Compare the float32 opening in integer CAN units."""
    return (np.max(abs(np.asarray(q)[:6] - target[:6])) <= HOME_JOINT_RAD
            and abs(jaw_units(q[6]) - jaw_units(target[6])) <= HOME_JAW_UM)


def recover_zero(obs, live, stop, *, collision_check, manual=False):
    """One low-speed boundary target. Never serialize an illegal ramp prefix."""
    from . import piper_path
    route = piper_path.zero_route(obs.q, stop.check)
    review = confirm_arrival(obs, route[0], stop, recovery=True, manual=manual,
                             boundary=route[1] if manual else None)
    stop.check()
    motion_log.record("zero_recovery", actual=route[0], target=route[1], depth=collision_check)
    proof = _REVIEWED_START.set(review if isinstance(review, _ReturnStartReview) else None)
    token = piper_path.ZERO_RECOVERY.set(True)
    try:
        final = execute_route(obs, route, live, stop, gentle=True, collision_check=collision_check)
    finally:
        piper_path.ZERO_RECOVERY.reset(token)
        _REVIEWED_START.reset(proof)
    check_limits(final, piper_path.joint_limits(), phase="Limit recovery feedback")
    check_pose(final, route[1], phase="Limit recovery", joint_limit=.0003, grip_limit=.0001)
    motion_log.record("zero_recovered", actual=final)
    return final


def verify_recovery(obs, final):
    from . import piper_path
    check_limits(obs.q, piper_path.joint_limits(), phase="Reobserved limit recovery")
    check_pose(obs.q, final, phase="Limit recovery drift", joint_limit=.0003, grip_limit=.0001)


def execute_route(obs, path, live, stop, gentle=False, *, collision_check=True):
    """Validate the whole robot path, then check live depth at each segment."""
    from . import piper_path
    if competing_controller_processes():
        raise RuntimeError("Close other robot consoles and controllers first.")
    if not np.array_equal(obs.q, path[0]):
        raise ValueError("Trajectory origin mismatch")
    writer = vars(stop).get("writer")
    if writer is None or not writer.consume(obs, path):
        piper_path.preview(path, stop.check)
    verify(obs)
    stop.check()
    if writer is not None:
        return writer.run(obs, path.copy(), live, stop, gentle, collision_check)
    driver = connect_piper(obs.binding[0])
    try:
        return _follow_route(obs, path, driver, live, stop, gentle, collision_check=collision_check)
    finally:
        driver.DisconnectPort()


class StartDrift(RuntimeError):
    """No motion sent. Rebuild from a fresh, stable observation at most once."""

    def __init__(self, actual, tx):
        super().__init__("Start changed after preflight. No command sent for this route.")
        self.actual = actual.copy()
        self.tx = tx


class RestoredStart(StartDrift):
    """Fresh raw feedback recovered before any command in this route."""


def check_origin(actual, expected, phase, *, tx=None):
    if tx is not None and np.max(abs(actual[:6]-expected[:6])) > .001:
        check_pose(actual, expected, phase=phase, joint_limit=.003, grip_limit=.0001)
        if not outside_limits(actual) and not outside_limits(expected):
            motion_log.record("start_drift", actual=actual, expected=expected, phase=phase)
            raise StartDrift(actual, tx)
    check_pose(actual, expected, phase=phase, joint_limit=.001, grip_limit=.0001)


def _follow_route(obs, path, driver, live, stop, gentle, *, collision_check=True):
    from . import piper_path
    name = obs.binding[1]
    if binding() != obs.binding or driver.GetCanName() != name:
        raise RuntimeError("Right CAN binding changed")
    driver_limits = np.array(driver._vla_joint_limits, dtype=float, copy=True)
    limits = piper_path.joint_limits(driver_limits)
    motion_log.record("route", actual=path[0], target=path[-1], limits=limits,
                      driver_limits=driver_limits, depth=collision_check)
    check_limits(path[0], limits, measured=True, phase="Route start")
    for i, point in enumerate(path[1:], 1):
        check_limits(point, limits, phase=f"Waypoint {i}")
    grip = path[-1, 6] != path[0, 6]
    config = None if grip else piper_path.servo_settings()
    if not grip:
        requested = effective_speed({"right": driver}, config.max_velocity,
                                    speed_pct=DEFAULT_INFERENCE_SPEED_PCT)
        adaptive = getattr(vars(stop).get("writer"), "adaptive", None)
        select_speed = (adaptive.select if isinstance(adaptive, piper_servo.AdaptiveSpeed)
                        else piper_servo.tracking_speed)

        def next_speed():
            selected = select_speed(requested, config, MAX_LEAD_RAD, MAX_LAG_S, gentle=gentle)
            motion_log.record("profile", speed=selected, hz=config.hz, gentle=gentle)
            return selected
    # SDK startup/limit queries can increment tx. From here through a drift
    # refresh no other transmissions are expected.
    origin_tx = tx_count(name) if not grip and vars(stop).get("writer") is not None else None
    def review_origin(reference, sample, phase):
        if origin_tx is not None and not piper_path.ZERO_RECOVERY.get():
            restored = _review_zero(name, reference, sample, phase, stop.check)
            if restored is not None:
                raise RestoredStart(restored, origin_tx)

    start = feedback(name)
    check_limits(start, limits, measured=True, phase="Driver feedback")
    review_origin(path[0], start, "After preflight")
    check_origin(start, path[0], "After preflight", tx=origin_tx)
    # Healthy, stationary feedback must precede any first command, including a
    # recovery from a calibrated zero offset. Never clip the observed start.
    for _ in range(2):
        stop.check()
        current = feedback(name)
        check_limits(current, limits, measured=True, phase="Initial stability")
        review_origin(start, current, "Initial stability")
        check_pose(current, start, phase="Initial stability", joint_limit=.0003, grip_limit=.0001)
    if piper_path.ZERO_RECOVERY.get():
        if grip or not gentle or CARRIED_WIDTH.get() is not None:
            raise RuntimeError("Invalid limit recovery mode")
        # Rebuild against live driver bounds. Retain the true starting pose for
        # collision checks. No interpolation from an out-of-range reference.
        recovery = piper_path.zero_route(current, stop.check, driver=driver_limits)
        if (path.shape != (2, 7) or not np.array_equal(path[1], recovery[1])
                or joint_units(current[:6]) != joint_units(path[0, :6])):
            raise RuntimeError("Limit recovery origin changed before dispatch")
        check_reference(recovery[1], limits, current, driver_limits, "Limit recovery")
        return _send_segment(obs, recovery, driver, live, stop, current,
                             [(0, recovery[1])], config, collision_check=collision_check,
                             origin_tx=origin_tx)
    if any(outside_limits(q, limits) for q in (start, current, path[0])):
        if piper_limits.DRIVER_LIMITS.get() is not None:
            raise RuntimeError("Measured joint outside driver limits. Separate recovery required.")
        start = current.copy()
        if grip:
            raise RuntimeError("Recover joints inside limits before gripping.")
        path = path.copy()
        path[0] = start
        path[:, 6] = start[6]
        piper_path.check_segments(path)
    if grip and vars(stop).get("writer") is not None:
        # Latch the measured arm once. Never servo back to stale model-time joints.
        start = current.copy()
        path = path.copy()
        path[:, :6] = start[:6]
        path[0] = start
        if np.any(np.sign(path[-1, 6]-start[6])*np.diff(path[:, 6]) <= 0):
            raise ValueError("No consistent gripper travel from measured opening")
        piper_path.check_segments(path)
        if not collision_check and not np.array_equal(start, obs.q):
            piper_path.preview(path, stop.check)
    # Check the full duration before sending. Monitored segments are retimed
    # from actual feedback at each subsequent boundary.
    speed = None if grip else next_speed()
    if not collision_check:
        commands = piper_path.checked_commands(path, speed, gentle, config, limits, stop.check,
                                              driver_limits=driver_limits)
        return _send_segment(obs, path, driver, live, stop, start, commands, config,
                             collision_check=False, origin_tx=origin_tx)
    piper_path.check_duration(path, speed, gentle, config)
    ticks = 0
    for i in range(1, len(path)):
        stop.check()
        if binding() != obs.binding or driver.GetCanName() != name:
            raise RuntimeError("Right CAN binding changed")
        # Use absolute endpoints and leave the inactive actuator at its measured position.
        segment = np.array([start, path[i]], dtype=float)
        fixed = slice(0, 6) if grip else slice(6, 7)
        segment[1, fixed] = start[fixed]
        try:
            if not grip and i > 1:
                speed = next_speed()
            commands = piper_path.checked_commands(segment, speed, gentle, config, limits, stop.check,
                                                  driver_limits=driver_limits if i == 1 else None)
            if not grip:
                ticks += len(commands)
                if ticks > 60 * config.hz:
                    raise ValueError("Retimed trajectory duration exceeds 60 s")
            start = _send_segment(obs, segment, driver, live, stop, start,
                                  commands, config, first=i == 1, planned=path[i],
                                  intermediate=i < len(path)-1, origin_tx=origin_tx if i == 1 else None)
        except StartDrift:
            raise
        except SettledHold as exc:
            if exc.next_knot is not None:
                exc.next_knot = i
            raise
        except (SettledTCPMiss, ArrivalPending):
            raise
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Segment {i}/{len(path)-1}: {exc}") from exc
    return start


class SettledTCPMiss(RuntimeError):
    """Sender finished a goto with stable feedback requiring reobservation."""

    def __init__(self, message, actual):
        super().__init__(message)
        self.actual = np.array(actual, copy=True)


# One encoder unit is allowed only for read-only reobservation, never success.
REVIEW_RAD = .003 + 1 / RAD_FACTOR


class ArrivalPending(RuntimeError):
    """A stationary near miss invalidates the route and blocks publication."""

    def __init__(self, actual, message):
        super().__init__(message)
        self.actual = np.array(actual, copy=True)


class _ReturnStartReview:
    """Independent manual-start evidence, never a substitute for command feedback."""

    def __init__(self):
        self.last = None
        self.since = None
        self.stationary = False
        self.samples = 0
        self.peak = np.zeros(6, dtype=int)
        self.reason = "no complete motor sample"
        self.pending_since = None
        self.anchor = None
        self.initial_currents = None
        self.loaded = False
        self.used = False

    # Measured passive envelope at the supervised right-arm startup posture.
    # This is a veto for a change in load, not a contact detector or motor rating.
    def matches_start(self, obs, actual, sample):
        if not sample or not obs.binding[0].startswith("serial:"):
            return False
        _, speeds, currents, positions = zip(*sample)
        currents = np.asarray(currents)
        if self.initial_currents is None:
            self.initial_currents = currents.copy()
        # Relative stability cannot establish absolute load. Also enforce the
        # measured load veto for the rig and posture where one is available.
        nominal = np.array([-86924, -124, 293, -4266, 20212, 5466])
        if (obs.binding[0] == "serial:003C00365246570620323934"
                and np.max(abs(actual[:6] * RAD_FACTOR - nominal)) <= 300):
            baseline = np.array([-184, 607, -1226, -112, -1490, -74])
            if np.max(abs(currents - baseline)) > 100:
                return False
        return (not any(speeds) and np.max(abs(currents - self.initial_currents)) <= 100
                and np.max(abs(np.asarray(positions) - actual[:6]*1000)) <= 15)

    def pending_ready(self, obs, boundary, stamp):
        return (boundary is not None and self.stationary and self.pending_since is not None
                and stamp - self.pending_since >= .75 and not self.loaded
                and np.max(abs(boundary[:6]-np.asarray(obs.q)[:6])) <= math.radians(.3)
                and boundary[6] == obs.q[6])

    def consume(self, obs, actual, reader, command):
        if self.used or self.obs is not obs or time.monotonic() - self.completed > 2.:
            raise RuntimeError("Manual recovery review expired or already consumed")
        self.used = True
        if (not np.array_equal(command, self.boundary)
                or not self.matches_start(obs, actual, reader.startup_sample())):
            raise RuntimeError("Manual recovery load or boundary changed before dispatch")
        motion_log.record("manual_boundary_dispatch", target=command, speed_pct=SPEED_PERCENT)

    def update(self, reader, frames, actual, dwell, obs):
        sample = reader.startup_sample()
        if sample is None:
            self.pending_since = None
            self.reason = "missing or stale motor current feedback"
            self.since = self.last = None
            self.stationary = False
            return
        stamps, speeds, currents, positions = zip(*sample)
        if self.last is not None and any(t <= prev for t, prev in zip(stamps, self.last)):
            raise RuntimeError("Repeated motor sample during manual return review")
        if any(abs(current) >= 32767 for current in currents):
            raise RuntimeError("Invalid or saturated motor current during manual return review")
        if self.anchor is None:
            self.anchor = (tuple(actual), positions)
        if self.anchor != (tuple(actual), positions) or not self.matches_start(obs, actual, sample):
            self.loaded = True
        if not dwell.steady_sample:
            self.pending_since = None
        elif self.pending_since is None:
            self.pending_since = reader.joint_time
        self.last = stamps
        self.samples += 1
        self.peak = np.maximum(self.peak, np.abs(currents))
        # 0x155..157 are commands, not a readback of the internal MOVE_J
        # target. MotionFeedback rejects their presence during this review.
        # Likewise 0x2AA..2AC reflect MOVE_P IK and can be stale in MOVE_J.
        if not dwell.steady_sample or not piper_servo.motors_quiet(np.asarray(speeds) * .001):
            self.since = None
        elif self.since is None:
            self.since = reader.joint_time
        duration = 0. if self.since is None else reader.joint_time - self.since
        self.stationary = dwell.still and dwell.pose_stable and duration >= .30
        self.reason = "insufficient continuous standstill"
        if self.stationary:
            self.reason = "manual start load or posture not verified"
        motion_log.record("return_start_sample", current_ma=currents, motor_position_raw=positions,
                          joint_rad=actual[:6], status_bytes=list(frames[0x2A1]),
                          quiet_ms=duration*1000, stationary=self.stationary)

    def finish(self, obs, status, ready):
        if binding() != obs.binding or tx_count(obs.binding[1]) != obs.tx or competing_controller_processes():
            raise RuntimeError("Control ownership changed during manual return review")
        motion_log.record("return_start_review", samples=self.samples, stationary=self.stationary,
                          peak_current_ma=self.peak if self.samples else None, motion_status=status,
                          previous_move_j_target=None, ready=ready,
                          reason="confirmed" if ready else self.reason)
        if not ready:
            load = f"peak |current| mA {self.peak.tolist()}" if self.samples else "load unknown"
            raise RuntimeError(f"Manual return blocked: {self.reason}, motion_status={status}, "
                               f"{load}. No recovery command sent.")


def confirm_arrival(obs, expected, stop, *, recovery=False, manual=False, boundary=None):
    """Require fresh physical standstill evidence without publishing a hold."""
    from . import piper_path
    name = obs.binding[1]
    if binding() != obs.binding or tx_count(name) != obs.tx:
        raise RuntimeError("CAN changed before arrival recheck")
    receiver = MotionFeedback(name)
    receiver.monitor_motors = True
    receiver.review_start = manual
    review = _ReturnStartReview() if manual else None
    dwell = piper_servo.EndpointDwell()
    deadline = time.monotonic() + 1.
    extended = False
    status = None
    reviewed_zero = False
    with receiver as reader:
        while time.monotonic() < deadline:
            if stop.wait(.01):
                raise RuntimeError("Stopped during arrival recheck")
            stop.check()
            frames = reader.read()
            actual = _decode(frames)
            if zero_axis(expected, actual) is not None:
                if recovery or reviewed_zero or not dwell.still or not dwell.pose_stable:
                    raise RuntimeError("Arrival drift: unverified joint zero")
                _review_zero(name, expected, actual, "Arrival", stop.check,
                             reader=reader, deadline=deadline)
                reviewed_zero = True
                dwell = piper_servo.EndpointDwell()
                continue
            check_pose(actual, expected, phase="Arrival drift", joint_limit=.0003, grip_limit=.0001)
            speeds = reader.motor_speeds()
            status = frames[0x2A1][4]
            arrived = dwell.update(reader.joint_time, actual, piper_path.tcp(actual), speeds)
            motion_log.record("arrival_check", actual=actual, motion_status=status,
                              motor_rad_s=speeds, still=dwell.still, arrived=arrived)
            # Recovery has one extra read-only window for the load review.
            if recovery and not extended and dwell.still and review is not None:
                extended = True
                deadline += 1.
                motion_log.record("recovery_wait", motion_status=status, extra_s=1.)
            if review is not None:
                review.update(reader, frames, actual, dwell, obs)
                if not review.stationary or boundary is not None:
                    continue
            if arrived and dwell.still:
                stop.check()
                if binding() != obs.binding or tx_count(name) != obs.tx:
                    raise RuntimeError("CAN changed during arrival recheck")
                if review is not None:
                    review.finish(obs, status, True)
                return actual
    if review is not None:
        if recovery and review.pending_ready(obs, boundary, reader.joint_time):
            stop.check()
            review.finish(obs, status, True)
            review.obs, review.boundary = obs, boundary.copy()
            review.completed = time.monotonic()
            motion_log.record("manual_boundary_review", motion_status=status, actual=actual,
                              target=boundary, peak_ma=review.peak)
            return review
        review.finish(obs, status, False)
    phase = "Before limit recovery" if recovery else "Arrival review"
    raise RuntimeError(f"{phase}: Stationary feedback not confirmed "
                       f"(motion_status={status}, motor quiet={dwell.quiet_ms:.0f} ms). "
                       "Check controller target and arm status. No further motion sent.")


class SettledHold(RuntimeError):
    """A partial motion stopped and confirmed at the last transmitted reference."""

    def __init__(self, reason, actual, reference, *, next_knot=None):
        self.next_knot = next_knot
        super().__init__(str(reason))
        self.actual = actual.copy()
        self.reference = reference.copy()


class PauseReplan(SettledHold):
    """Stationary but outside the resume tolerance. Discard the entire route."""


PAUSE_REVIEW_RAD = .006


def check_pause_replan(actual, reference):
    from . import piper_path
    check_pose(actual, reference, phase="Pause review", joint_limit=PAUSE_REVIEW_RAD, grip_limit=.0001)
    piper_path.verify_tcp(actual, reference, reobserve=True)
    rotation = piper_path.tcp(actual)[:3, :3] @ piper_path.tcp(reference)[:3, :3].T
    if not Rotation.from_matrix(rotation).magnitude() <= math.radians(.25):
        raise RuntimeError("Pause orientation outside reobservation range")


def _stable_endpoint(samples, actual):
    samples.append(actual.copy())
    if len(samples) < 3:
        return False
    spread = np.ptp(samples, axis=0)
    return spread[:6].max() <= .0003 and spread[6] <= .0001


JAW_TOLERANCE_M = .0005


def verify_opening(start, target, actual):
    """Require directed movement even for a request smaller than the tolerance."""
    travel = target - start
    progress = np.sign(travel) * (actual - start)
    if (not np.isfinite(progress) or travel == 0
            or progress < min(.00008, .5 * abs(travel))
            or abs(target - actual) > JAW_TOLERANCE_M + 1e-12):
        raise RuntimeError(f"Gripper target not verified: requested {target*1000:.2f} mm, "
                           f"measured {actual*1000:.2f} mm, error {abs(target-actual)*1000:.2f} mm "
                           f"(limit {JAW_TOLERANCE_M*1000:.2f} mm), "
                           f"directed progress {progress*1000:.2f} mm. Holding unknown.")


def _torque(frames):
    return struct.unpack_from(">h", frames[0x2A8], 4)[0] / 1000


def _jaw_feedback(frames, start, target, actual):
    effort = _torque(frames)
    direction = "Closing" if target < start else "Opening"
    return (f"{direction}: target {target*1000:.2f} mm, measured {actual*1000:.2f} mm, "
            f"reported torque {effort:.3f} N·m. Holding unknown.")


def _check_jaw_tracking(actual, last, frames, start, target, phase):
    try:
        check_pose(actual, last, tracking=True, phase=phase)
    except RuntimeError as exc:
        raise RuntimeError(f"{exc}. " + _jaw_feedback(frames, start, target, actual[6])) from exc


def _check_motion_limits(actual, limits, startup, start, last, tick):
    try:
        check_limits(actual, limits, measured=startup, phase="Motion feedback")
    except ValueError as exc:
        measured = np.rad2deg(actual[:6] - start[:6])
        commanded = np.rad2deg(last[:6] - start[:6])
        opposite = np.flatnonzero(measured * commanded < 0)
        motion_log.record("motion_limit_stop", tick=tick, actual=actual, reference=last,
                          start=start, measured_delta_deg=measured, reference_delta_deg=commanded,
                          opposite_joints=(opposite + 1).tolist())
        detail = ""
        if len(opposite):
            axis = opposite[np.argmax(abs(measured[opposite]))]
            detail = (f" J{axis+1} change from segment start {measured[axis]:+.3f} deg,"
                      f" commanded {commanded[axis]:+.3f} deg.")
        raise ValueError(f"{exc}. Tick {tick}.{detail}") from exc


def _review_motion_limit(reader, axis, limits, actual, last, command, tracking, guard, tick):
    """Keep the last command unchanged. The normal sender checks the second clean pose."""
    started = reader.joint_time
    deadline = time.monotonic() + .020
    sent = reader.command_time
    motion_log.record("limit_review", joint=axis+1, tick=tick, actual=actual, reference=last)
    reader.review_limits = limits
    try:
        for count in (1, 2):
            guard()
            if not tracking.ready(actual, last, reader, "Limit review"):
                raise RuntimeError("Tracking deviation during limit review")
            previous = reader.joint_time
            frames = reader.read()
            guard()
            if (reader.command_time != sent or not previous < reader.joint_time <= started + .020
                    or time.monotonic() > deadline):
                raise RuntimeError("Late or inconsistent feedback during limit review")
            actual = _decode(frames)
            check_limits(actual, limits, phase="Limit review")
            check_pose(actual, command, tracking=True, phase="Limit review", joint_limit=MAX_LEAD_RAD)
            motion_log.record("limit_review_sample", joint=axis+1, tick=tick, sample=count,
                              feedback_time=reader.joint_time, actual=actual)
        return frames, actual
    finally:
        reader.review_limits = None


def _send_segment(obs, path, driver, live, stop, start, commands, config, *,
                  first=True, collision_check=True, planned=None, intermediate=False, origin_tx=None):
    import threading
    from . import piper_path
    grip = config is None
    if planned is None:
        planned = path[-1]
    direction = np.sign(planned[6] - start[6])
    jaw_history = deque(maxlen=6)
    _, name, index = obs.binding
    limits = driver._vla_joint_limits
    zero_recovery = piper_path.ZERO_RECOVERY.get()
    feedback_limits = piper_path.joint_limits(limits)
    if zero_recovery:
        limits = feedback_limits
    startup = first and not grip and outside_limits(start, feedback_limits)
    previous_actual = start if startup else None
    history = deque(maxlen=80)
    done, ready = threading.Event(), threading.Event()
    failure = []
    segment_started = time.monotonic()
    phase = ("startup", segment_started)
    completed = None

    def diagnostic(now):
        label, since = phase
        detail = f"{label} for {(now-since)*1000:.0f} ms"
        if completed is not None:
            stamp, capture, cloud_time, route_time = completed
            detail += (f", last depth age {(now-stamp)*1000:.0f} ms (limit 600 ms)"
                       f", last cycle: capture {capture*1000:.0f} ms"
                       f", cloud {cloud_time*1000:.0f} ms, path {route_time*1000:.0f} ms")
        return detail

    def monitor():
        nonlocal phase, completed
        try:
            while not done.is_set():
                started = time.monotonic()
                phase = ("capture", started)
                if completed and isinstance(live, rgbd.Stream):
                    views = live.fresh(previous_pair=last_pair)
                else:
                    views = live.fresh()
                last_pair = max(f.timestamp_s for f in views.frames.values())
                received = time.monotonic()
                phase = ("cloud", received)
                if done.is_set():
                    return
                stamp = min(f.timestamp_s for f in views.frames.values())
                if not segment_started <= stamp <= received or (completed and stamp <= completed[0]):
                    raise RuntimeError("Expected new depth for this segment")
                if not history:
                    # No motion is allowed until the first depth check completes.
                    initial = feedback(name)
                    if not grip and not zero_recovery and zero_axis(start, initial) is not None:
                        restored = _review_zero(name, start, initial, "Depth start", stop.check)
                        if first and origin_tx is not None:
                            raise RestoredStart(restored, origin_tx)
                        raise RuntimeError("Joint zero invalidated segment depth alignment")
                    check_origin(initial, start, "Depth start", tx=origin_tx)
                    history.append((time.monotonic(), initial.copy()))
                elif len(history) == 1:
                    # The second pair can precede the sender's first CAN read.
                    # Await that sample, retaining the original skew bound.
                    until = time.monotonic() + .060
                    while len(history) == 1 and time.monotonic() < until:
                        if done.wait(.002):
                            return
                recent = tuple(history)
                actual = recent[-1][1]
                aligned = nearest_pose(recent, views.frames["Right wrist"].timestamp_s)
                views.bind_wrist(obs.binding, eef(aligned))
                worker = getattr(stop, "return_monitor", None)
                if worker is not None:
                    built = time.monotonic()
                    phase = ("depth worker", built)
                    worker(views, actual, path[-1])
                else:
                    rgbd.check_depth(views)
                    cloud = scene_cloud(views)
                    built = time.monotonic()
                    phase = ("path", built)
                    planning.check_route([actual, path[-1]], cloud, stop.check)
                # Publish one consistent record only after the path passes.
                # Freshness uses the older camera exposure, never completion time.
                completed = (stamp, received-started, built-received, time.monotonic()-built)
                ready.set()
        except Exception as exc:
            failure.append(exc)
            ready.set()

    def guard():
        stop.check()
        if collision_check:
            if failure:
                if isinstance(failure[0], StartDrift):
                    raise failure[0]
                raise RuntimeError("Path monitor: " + str(failure[0]))
            now = time.monotonic()
            if completed is None or not 0 <= now - completed[0] <= .6:
                raise RuntimeError("Motion depth check stalled: " + diagnostic(now))
        if socket.if_nametoindex(name) != index:
            raise RuntimeError("CAN device changed")

    watcher = None
    if collision_check:
        watcher = threading.Thread(target=copy_context().run, args=(monitor,), daemon=True)
        watcher.start()
    try:
        if collision_check and not ready.wait(2):
            raise RuntimeError("Motion depth monitor not ready: " + diagnostic(time.monotonic()))
        if first:
            fresh(obs)
        motion_log.record("preflight", wait_s=time.monotonic()-segment_started,
                          depth=completed, target=planned)
        receiver = MotionFeedback(name)
        receiver.monitor_motors = True
        proof = _REVIEWED_START.get()
        if proof is not None:
            if not (zero_recovery and len(commands) == 1 and not grip):
                raise RuntimeError("Invalid manual boundary dispatch")
            receiver.review_start = True
        with receiver as reader:
            primed = reader.read()  # Prime both feedback rates before starting the clock.
            if collision_check:
                initial = _decode(primed)
                if zero_axis(start, initial) is not None:
                    if first and origin_tx is not None and not zero_recovery and not grip:
                        restored = _review_zero(name, start, initial, "Depth alignment", guard, reader=reader)
                        raise RestoredStart(restored, origin_tx)
                    raise RuntimeError("Joint zero invalidated wrist alignment")
                history.append((time.monotonic(), initial))
            last = start
            period = .02 if grip else 1 / config.hz
            clock = piper_servo.ServoClock(period, time.monotonic)
            tracking = None if grip else JointTracking(start)
            writer = vars(stop).get("writer")
            adaptive = getattr(writer, "adaptive", None)
            if not grip and isinstance(adaptive, piper_servo.AdaptiveSpeed):
                tracking.adaptive = adaptive
            # Never infer a grasp command from encoder position or reapply
            # force across a gap. Only maintain an exactly verified opening.
            jaw_hold = (writer.jaw if writer is not None and not grip and not zero_recovery else None)
            if jaw_hold is not None and jaw_hold != jaw_units(start[6]):
                jaw_hold = writer.jaw = None
            pauses = 0
            next_knot = None
            recovery = None
            hold = None
            tick = 0
            limit_reviewed = False
            for tick, (_, command) in enumerate(commands, 1):
                while True:
                    guard()
                    clock.wait(stop)
                    guard()
                    frames = reader.read()
                    if getattr(reader, "waited", False) is True:
                        guard()
                        clock.after_feedback_wait()
                    actual = _decode(frames)
                    if last is start and zero_axis(start, actual) is not None:
                        if first and origin_tx is not None and not zero_recovery and not grip:
                            restored = _review_zero(name, start, actual, "Before send", guard, reader=reader)
                            raise RestoredStart(restored, origin_tx)
                        raise RuntimeError("Joint zero before segment start")
                    motion_log.record("tick", actual=actual, reference=last, tick=tick,
                                      torque_nm=_torque(frames), command_time=reader.command_time,
                                      jaw_time=getattr(reader, "jaw_time", None),
                                      depth=completed, feedback_time=reader.joint_time)
                    if (not limit_reviewed and last is not start and not grip and not startup
                            and not zero_recovery and not pauses and jaw_hold is None
                            and CARRIED_WIDTH.get() is None and piper_limits.DRIVER_LIMITS.get() is not None
                            and outside_limits(actual, limits)):
                        axis = piper_limits.inward_feedback_axis(actual, last, command, planned, limits)
                        if axis is not None:
                            limit_reviewed = True
                            frames, actual = _review_motion_limit(
                                reader, axis, limits, actual, last, command, tracking, guard, tick)
                            clock.after_feedback_wait()
                    _check_motion_limits(actual, limits, startup, start, last, tick)
                    check_carry_width(actual)
                    check_inward(actual, previous_actual, "Motion feedback", feedback_limits)
                    previous_actual = actual
                    history.append((time.monotonic(), actual))
                    motion_phase = f"Motion tick {tick}/{len(commands)}"
                    if last is start:
                        check_origin(actual, start, "Before first send", tx=origin_tx)
                        if zero_recovery and (joint_units(actual[:6]) != joint_units(start[:6])
                                              or abs(actual[6]-start[6]) > .0001):
                            raise RuntimeError("Limit recovery origin changed before first send")
                        if zero_recovery or (getattr(stop, "arrival_checked", False) is True and first):
                            speeds = reader.motor_speeds()
                            if proof is not None:
                                proof.consume(obs, actual, reader, command)
                            if not piper_servo.motors_quiet(speeds):
                                raise RuntimeError("Lost low-speed evidence before first send")
                    elif grip:
                        _check_jaw_tracking(actual, last, frames, start[6], planned[6], motion_phase)
                        jaw_history.append(actual[6])
                        if (len(jaw_history) == jaw_history.maxlen
                                and direction * (last[6]-actual[6]) > JAW_TOLERANCE_M
                                and direction * (actual[6]-jaw_history[0]) < .00005):
                            raise RuntimeError(f"Gripper stalled, possible obstruction. Last sent {last[6]*1000:.3f} mm. " +
                                               _jaw_feedback(frames, start[6], planned[6], actual[6]))
                    else:
                        try:
                            if not tracking.ready(actual, last, reader, motion_phase, command):
                                if first and writer is not None and not pauses:
                                    recovery = StartupOvershoot.detect(
                                        start, last, actual, command, tick, reader.joint_time)
                                pauses += 1
                                motion_log.record("hold", tick=tick, lag_rad=last[:6]-actual[:6],
                                                  upcoming_rad=command[:6]-actual[:6])
                                if recovery is not None:
                                    hold = RuntimeError(f"J{recovery.axis+1} startup overshoot")
                                    motion_log.record("startup_pause", axis=recovery.axis+1,
                                                      tick=tick, error_rad=recovery.best)
                                    next_knot = int(commands[tick-1][0])+1
                                    break
                                continue
                            if pauses and writer is not None:
                                # An interrupted fast profile cannot safely restart mid-ramp.
                                hold = RuntimeError("Tracking pause. Replan from the stopped pose.")
                                if tracking.catchup:
                                    next_knot = int(commands[tick-1][0]) + 1
                        except ConvergingTimeout as exc:
                            # Abandon every unsent command, including this tick.
                            hold = exc
                    break
                if hold is not None:
                    break
                check_limits(command, limits)
                hold_arm = grip and writer is not None
                if hold_arm:
                    if not np.array_equal(command[:6], start[:6]):
                        raise RuntimeError("Joint hold reference changed during jaw motion")
                    check_pose(actual, start, phase="Joint hold", joint_limit=.001,
                               grip_limit=GRIPPER_MAX_M)
                joints = None
                if not grip or hold_arm:
                    joints = joint_units(command[:6])
                    quantized = command.copy()
                    quantized[:6] = np.asarray(joints) / RAD_FACTOR
                    check_limits(quantized, limits, phase="CAN command")
                    check_reference(quantized, piper_limits.feedback_limits(), last,
                                    limits, "CAN command", actual=actual)
                if jaw_hold is not None and jaw_units(actual[6]) != jaw_hold:
                    jaw_hold = writer.jaw = None
                opening = jaw_units(command[6]) if grip else jaw_hold
                speed_pct = SPEED_PERCENT if zero_recovery else DEFAULT_INFERENCE_SPEED_PCT
                piper_servo.publish_right(driver, joints, opening, speed_pct, guard, reader)
                last = command.copy()
                if not grip or hold_arm:
                    last[:6] = np.asarray(joints) / RAD_FACTOR
                if grip:
                    last[6] = opening/GRIPPER_FACTOR
                motion_log.record("published", reference=last, tick=tick, grip=grip,
                                  joint_hold=hold_arm, jaw_hold=jaw_hold)
            if not tick:
                raise RuntimeError("Empty command stream")
            # Settling is read-only. Joint motion also requires the TCP dwell.
            motion_log.record("sent", elapsed_s=time.monotonic()-segment_started,
                              ticks=tick-1 if hold else tick, held=hold is not None)
            if hold:
                planned = last
                tracking = JointTracking(actual)
            dwell = piper_servo.EndpointDwell()
            stable = deque(maxlen=3)
            near = deque(maxlen=3)
            miss = None
            began = time.monotonic()
            deadline = began + RECOVERY_WINDOW_S
            extended = False
            empty = not grip and CARRIED_WIDTH.get() is None
            pause_review = empty and hold is not None and recovery is None and PAUSE_REVIEW.get()
            final_review = empty and hold is None and not intermediate
            home = MANUAL_HOME.get()
            home_endpoint = (home is not None and final_review and not zero_recovery
                             and home[0] == obs.binding
                             and np.array_equal(home[1][:6], planned[:6])
                             and np.array_equal(planned[:6], path[-1][:6]))
            review = final_review or pause_review
            window = piper_servo.MotorWindow() if final_review and not zero_recovery else None
            target_tcp = piper_path.tcp(planned)
            settling_review = None
            for sample in range(1, 201):
                if stop.wait(.01):
                    raise RuntimeError("Stopped before feedback verification")
                guard()
                frames = reader.read()
                if getattr(reader, "waited", False) is True:
                    guard()
                final = _decode(frames)
                status = frames[0x2A1][4]
                if (empty and not hold and not zero_recovery and dwell.pose_stable
                        and zero_axis(dwell.anchor, final) is not None):
                    if settling_review is not None or not dwell.still or extended:
                        raise RuntimeError("Unverified joint zero during settling")
                    check_limits(final, limits, phase="Settling")
                    axis = zero_axis(dwell.anchor, final)
                    settling_review = ZeroReview(dwell.anchor, axis, reader.stamps[0x2A5+axis//2],
                                                 RAD_FACTOR, GRIPPER_FACTOR)
                    reader.zero_review = settling_review
                    motion_log.record("joint_zero_suspect", phase="Settling", joint=axis+1,
                                      actual=final, reference=dwell.anchor)
                    dwell = piper_servo.EndpointDwell()
                    window = piper_servo.MotorWindow() if final_review else None
                    stable.clear()
                    near.clear()
                if settling_review is not None and settling_review.restored is None:
                    if time.monotonic() >= deadline or sample == 200:
                        raise RuntimeError("Joint zero during settling did not recover")
                    continue
                speeds = reader.motor_speeds()
                measured_tcp = piper_path.tcp(final)
                tcp_mm = float(np.linalg.norm(measured_tcp[:3, 3] - target_tcp[:3, 3]) * 1000)
                angle_deg = math.degrees(Rotation.from_matrix(
                    measured_tcp[:3, :3] @ target_tcp[:3, :3].T).magnitude())
                arrived = dwell.update(reader.joint_time, final, measured_tcp, speeds)
                settled = (arrived and (settling_review is None or settling_review.ready)
                           and dwell.still)
                if window is not None:
                    window.update(reader.joint_time, final, speeds, dwell)
                motion_log.record("settle", actual=final, target=planned, sample=sample,
                                  motion_status=status, motor_rad_s=speeds, tcp_error_mm=tcp_mm,
                                  still=dwell.still, extended=extended, tcp_error_deg=angle_deg,
                                  pose_stable=dwell.pose_stable, quiet_ms=dwell.quiet_ms,
                                  torque_nm=_torque(frames), feedback_time=reader.joint_time,
                                  command_time=reader.command_time, jaw_time=getattr(reader, "jaw_time", None))
                check_limits(final, limits, measured=zero_recovery)
                check_carry_width(final)
                check_inward(final, previous_actual, "Settling", feedback_limits)
                previous_actual = final
                if grip:
                    _check_jaw_tracking(final, last, frames, start[6], planned[6], "Gripper settling")
                elif recovery is not None:
                    recovery.observe(final, last, reader.joint_time)
                elif not tracking.ready(final, last, reader, "Settling"):
                    next_knot = None
                history.append((time.monotonic(), final))
                if sample < 18:
                    continue
                check_limits(final, piper_limits.feedback_limits(), phase="Settled endpoint")
                expired = sample >= (200 if extended else 50) or time.monotonic() >= deadline
                if extended:
                    try:
                        if arrival_review.update(final, planned, dwell, speeds):
                            if tcp_mm > 1000 * piper_path.TCP_REOBSERVE_M:
                                raise RuntimeError("Arrival correction outside TCP review range")
                            # Discard all evidence collected before the correction.
                            stable.clear()
                            near.clear()
                            if window is not None:
                                window = piper_servo.MotorWindow()
                            dwell = piper_servo.EndpointDwell()
                            dwell.update(reader.joint_time, final, measured_tcp, speeds)
                            arrived = settled = False
                            motion_log.record("arrival_correction", actual=final, tcp_error_mm=tcp_mm)
                    except RuntimeError as exc:
                        motion_log.record("arrival_rejected", motion_status=status, reason=str(exc),
                                          pose_stable=dwell.pose_stable, quiet_ms=dwell.quiet_ms)
                        raise
                motor_issue = ""
                endpoint_stable = False
                try:
                    if grip:
                        verify_opening(start[6], planned[6], final[6])
                    check_pose(final, last if hold else path[-1],
                               phase="Pause point" if hold else (
                                   "Intermediate endpoint" if intermediate else "Final endpoint"))
                    if home_endpoint:
                        # The jaw has its own subsequent route if needed. Check
                        # the latched opening here, then the saved one in run().
                        if not at_home(final, planned):
                            raise RuntimeError("Manual return joint or jaw tolerance not met")
                    elif not hold and not np.array_equal(planned, path[-1]):
                        check_pose(final, planned, phase="Planned endpoint")
                        piper_path.verify_tcp(final, path[-1], intermediate=intermediate)
                    if not home_endpoint:
                        piper_path.verify_tcp(final, planned, intermediate=intermediate or hold is not None)
                except piper_path.TCPNearMiss as exc:
                    stable.clear()
                    issue = str(exc)
                    if not grip and not intermediate and not hold:
                        piper_path.verify_tcp(final, path[-1], reobserve=True)
                        piper_path.verify_tcp(final, planned, reobserve=True)
                        if _stable_endpoint(near, final) and expired and settled:
                            miss = SettledTCPMiss(issue, final)
                            break
                except RuntimeError as exc:
                    near.clear()
                    stable.clear()
                    issue = str(exc)
                else:
                    near.clear()
                    endpoint_stable = _stable_endpoint(stable, final)
                    if endpoint_stable:
                        if settled:
                            break
                        if (extended and arrived and dwell.pose_stable and window is not None
                                and abs(final[6] - planned[6]) <= .0001 and angle_deg <= .25):
                            motor_issue = window.review(dwell.quiet_ms)
                            if not motor_issue:
                                motion_log.record("arrival_window_verified", samples=len(window.times),
                                                  duration_s=window.times[-1] - window.times[0],
                                                  quiet_ms=dwell.quiet_ms, tcp_error_mm=tcp_mm)
                                break
                        issue = "Position stable, waiting for continuous motor feedback"
                    else:
                        issue = "Endpoint not stable for three consecutive readings"
                if expired:
                    if settling_review is not None and not settling_review.ready:
                        raise RuntimeError("Insufficient stationary evidence after joint zero")
                    errors = abs(final - planned)
                    can_reobserve = (final_review and not zero_recovery and dwell.still
                                     and tcp_mm <= 1000 * piper_path.TCP_REOBSERVE_M
                                     and np.max(errors[:6]) <= REVIEW_RAD and errors[6] <= .0001)
                    if review:
                        # Observation time depends on feedback continuity, not
                        # the joint index, zero crossing or target pose.
                        # A late correction can leave a valid endpoint with only
                        # part of its dwell at the initial deadline. Keep listening.
                        pending_dwell = (endpoint_stable and dwell.steady_sample
                                         and dwell.pose_since is not None and errors[6] <= .0001)
                        can_wait = (not extended
                                    and (dwell.pose_stable or pending_dwell)
                                    and not (settled and can_reobserve))
                        if pause_review:
                            # A near miss can only request a new plan, never resume this curve.
                            if settled and dwell.pose_stable:
                                guard()
                                check_pause_replan(final, planned)
                                motion_log.record("pause_replan", actual=final, target=planned,
                                                  tcp_error_mm=tcp_mm, tcp_error_deg=angle_deg)
                                raise PauseReplan(hold, final, planned)
                            can_wait = (can_wait and np.max(errors[:6]) <= PAUSE_REVIEW_RAD
                                        and errors[6] <= .0001 and angle_deg <= .25
                                        and tcp_mm <= 1000 * piper_path.TCP_REOBSERVE_M)
                        reasons = []
                        if not dwell.pose_stable:
                            reasons.append("pose dwell incomplete" if dwell.continuous
                                           else "missing or stale feedback")
                        if not dwell.still:
                            reasons.append(motor_issue or "motor speed dwell incomplete")
                        if np.max(errors[:6]) > (PAUSE_REVIEW_RAD if pause_review else REVIEW_RAD):
                            reasons.append("joint deviation above reobservation limit")
                        if errors[6] > .0001:
                            reasons.append("jaw drift above reobservation limit")
                        if tcp_mm > 1000 * piper_path.TCP_REOBSERVE_M:
                            reasons.append("TCP error above reobservation limit")
                        motion_log.record("arrival_review", errors=errors, motion_status=status,
                                          reasons=reasons, extended=extended,
                                          tcp_error_mm=tcp_mm, tcp_error_deg=angle_deg,
                                          quiet_ms=dwell.quiet_ms, pose_stable=dwell.pose_stable,
                                          can_wait=bool(can_wait), can_reobserve=bool(can_reobserve),
                                          issue=issue)
                        if can_wait:
                            arrival_review = piper_servo.ArrivalReview(final)
                            arrival_review.rebuilding = not dwell.pose_stable
                            extended = True
                            deadline = began + 2.
                            motion_log.record("arrival_wait", actual=final, tcp_error_mm=tcp_mm)
                            continue
                    if can_reobserve:
                        guard()
                        raise ArrivalPending(final, f"Stationary, endpoint unverified "
                                             f"(motion_status={status}, TCP error {tcp_mm:.3f} mm). "
                                             "Discard route. Confirm arrival before further motion.")
                    if not settled:
                        issue = (f"Joint/TCP or motor feedback still unsettled "
                                 f"(motion_status={frames[0x2A1][4]}). {issue}")
                    if review:
                        issue += (f" {', '.join(reasons)}. TCP {tcp_mm:.3f} mm / {angle_deg:.3f} deg, "
                                  f"motor quiet {dwell.quiet_ms:.0f}/200 ms, "
                                  f"extended={extended}, motion_status={status}.")
                    if grip:
                        issue += " " + _jaw_feedback(frames, start[6], planned[6], final[6])
                    raise RuntimeError(issue)
        guard()
        if watcher is not None and getattr(stop, "return_monitor", None) is not None:
            done.set()
            watcher.join()
            guard()
        motion_log.record("settled", actual=final, target=planned, samples=sample,
                          home_endpoint=home_endpoint, tcp_error_mm=tcp_mm,
                          elapsed_s=time.monotonic()-segment_started, depth=completed)
        if hold:
            motion_log.record("pause_verified", startup=recovery is not None, next_knot=next_knot)
            raise SettledHold(hold, final, last, next_knot=next_knot)
        if miss is not None:
            raise miss
        return final
    finally:
        done.set()
        if watcher is not None:
            watcher.join()
