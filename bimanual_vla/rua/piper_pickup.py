"""One staged attempt at a time. Only pickup_step may request a movement."""
from dataclasses import replace
from uuid import uuid4

import numpy as np
from rua_harness.kernel.host import CallFailed
from rua_harness.motion.pose import angles_of

from . import piper_planner as planner, motion_log, piper_operations as ops, piper_path as path, right_arm as arm


def refuse(reason):
    raise CallFailed("NotExecuted", reason)


def measured(session, label):
    obj = session.vision.measure(label)
    if not obj.found or obj.center_xyz is None or not np.isfinite(obj.center_xyz).all():
        refuse("Need a unique depth measurement of " + label)
    return obj


def relative_center(q, center):
    tcp = path.tcp(q)
    return tcp[:3, :3].T @ (np.asarray(center) - tcp[:3, 3])


class Pickup:
    def __init__(self, session):
        self.s = session
        self.plan_id = None
        self.stages = []
        self.result = "idle"
        self.holding = None
        self.label = None
        self.reason = ""
        self.empty_attempts = 0
        self.held_width = None

    def status(self):
        return dict(id=self.plan_id, target=self.label, holding=self.holding,
                    stage=self.stages[0][0] if self.stages else self.result,
                    remaining=[name for name, _ in self.stages], note=self.reason,
                    opening_mm=round(self.s.obs.q[6]*1000, 2), frame=self.s.seq)

    def abort(self, reason):
        if self.result == "check_release":
            refuse("Release verification pending. Abort cannot clear a release check.")
        self.stages.clear()
        self.plan_id = None
        self.result = "aborted"
        self.reason = str(reason)[:200]
        return self.status()

    def rim(self, target, *, opening, gap, under, inset, lift, pitch, dry_run):
        if dry_run is not True:
            refuse("rim_pick plans only. Inspect the plan before pickup_step(id).")
        rim = self._rim(target)
        if rim is None:
            labels = [t.text for t in self.s.targets if t.role != "place"]
            if target not in labels:
                refuse(f"Pick target name does not match. Use the exact pick label from {labels!r}.")
            detail = getattr(self.s.det, "rim_notes", {}).get(target, "No bowl rim measurement")
            refuse(f"No current depth-supported pick rim. {detail}. Reobserve the named target.")
        reason = "No alternative supported arc. Reobserve the bowl."
        for angle in (rim.angle, *rim.alternatives)[:4]:
            self.s.stop.check()
            site = replace(rim, angle=angle)
            goal = ops.rim_pose(site, path.scalar(opening)*arm.GRIPPER_MAX_M, under, inset, pitch)
            if self.empty_attempts and np.linalg.norm(goal[:3, 3]-self.goal[:3, 3]) < .008:
                continue
            try:
                return self._plan(target, goal, opening, gap, .06, lift, site)
            except (planner.NoSolution, planner.ClearanceError, path.GoalLimit) as exc:
                reason = str(exc)
        refuse(reason)

    def _rim(self, target):
        return next((r for t, r in getattr(self.s.det, "rims", ())
                     if t.text == target and t.role != "place"), None)

    def plan(self, target, xyz, angles, *, opening, gap, approach, lift):
        return self._plan(target, ops.pose(xyz, angles), opening, gap, approach, lift, self._rim(target))

    def _plan(self, target, goal, opening, gap, approach, lift, rim):
        s = self.s
        if self.result == "check_release" or self.holding or self.stages or s.endpoint_misses or s.moved or s.refresh_reason:
            refuse("Finish or abort the previous attempt and inspect fresh views first.")
        if self.empty_attempts >= 2:
            refuse("Repeated empty pick. Stop and inspect the scene.")
        if not any(t.text == target and t.role != "place" for t in s.targets):
            refuse("Select a measured pick target from the task card")
        width = ops.bounded(opening, .05, 1, "opening") * arm.GRIPPER_MAX_M
        gap = ops.bounded(gap, .001, width-.002, "gap metres")
        if self.empty_attempts and np.linalg.norm(goal[:3, 3]-self.goal[:3, 3]) < .003:
            refuse("Do not retry an empty pick at the same point")
        obj = measured(s, target)
        center = np.array(obj.center_xyz)
        if obj.size is None or np.any(abs(center-goal[:3, 3]) > max(obj.size)*.6+.015):
            refuse("Grasp point not near measured target")
        if rim is None and ("bowl" in target.lower() or "碗" in target):
            refuse("Bowl rim is uncertain. Acquire a fresh depth view.")
        if rim is not None and rim.radius*2 > arm.GRIPPER_MAX_M:
            issue = rim.check(goal, max(width, s.obs.q[6]),
                              (s.obs.scene.cloud(c) for c in s.obs.scene.matrices))
            if issue:
                refuse(issue)
        stages = ops.preflight(s, goal, width, gap, approach, lift)
        self.stages = stages
        self.plan_id = uuid4().hex
        self.label, self.center, self.rim_at_plan = target, center, rim
        self.expected = np.array(s.obs.q)
        self.reason = "Geometry checked. Each step requires fresh checks."
        self.result = "planned"
        self.width = width
        self.goal = goal.copy()
        return dict(self.status(), xyz=goal[:3, 3].tolist(), angles=angles_of(goal[:3, :3]),
                    opening=opening, gap=gap, approach=approach, lift=lift)

    def _recheck(self, stage):
        s = self.s
        arm.check_pose(s.obs.q, self.expected, phase="Pickup stage")
        if stage in ("lift", "trial"):
            return
        obj = measured(s, self.label)
        if np.linalg.norm(np.asarray(obj.center_xyz)-self.center) > .008:
            refuse("Pick target moved. Discard the old plan.")
        if self.rim_at_plan is not None:
            r, old = self._rim(self.label), self.rim_at_plan
            if r is None or max(np.linalg.norm(r.center-old.center), abs(r.top-old.top),
                                abs(r.radius-old.radius)) > .008:
                refuse("Pick rim changed. Replan from fresh depth.")
        if stage == "descend" and s.obs.q[6] < self.width-arm.JAW_TOLERANCE_M:
            refuse("Pre-opening not verified")
        if stage == "close":
            self.before = np.array(obj.center_xyz)

    def step(self, plan_id):
        if plan_id != self.plan_id or not self.stages:
            refuse("No matching active pickup")
        name, value = self.stages[0]
        if name == "verify":
            refuse("Assess the trial lift with pickup_verify first.")
        s = self.s
        try:
            s.observe(looking=True)
            if s.refresh_reason or s.det.issues:
                refuse("Scene changed before pickup step")
            self._recheck(name)
            if name in ("open", "close"):
                s.gripper("right", value / arm.GRIPPER_MAX_M)
            else:
                a = angles_of(value[:3, :3])
                cap = .03 if name in ("descend", "trial") else .08
                token = path.TCP_SPEED.set(cap)
                try:
                    move = s.goto("right", xyz=value[:3, 3], pitch=a[0], yaw=a[1], roll=a[2],
                                  gentle=True, path="auto" if name == "approach" else "line")
                finally:
                    path.TCP_SPEED.reset(token)
                if not move.reached or not planner.matches_pose(path.tcp(s.obs.q), value):
                    refuse("Pickup waypoint unverified. Discard remaining stages.")
            self.stages.pop(0)
            self.expected = np.array(s.obs.q)
            if name == "close":
                self.closed = path.tcp(s.obs.q)
                if s.obs.q[6] < .001:
                    self.empty_attempts += 1
                    return self.abort("Likely empty. Inspect before replanning.")
            if not self.stages:
                self.result = "lifted"
            motion_log.record("pickup", stage_name=name, opening=s.obs.q[6])
            return self.status()
        except Exception:
            self.abort("Step interrupted. Never replay the old plan.")
            raise

    def verify(self, visible, note):
        if not self.stages or self.stages[0][0] != "verify" or self.s.moved:
            refuse("Verify in a new reply after the trial lift.")
        if type(visible) is not bool or not isinstance(note, str) or not note.strip():
            refuse("Give a boolean and visible evidence")
        s = self.s
        s.observe(looking=True)
        arm.check_pose(s.obs.q, self.expected, phase="Trial lift")
        if s.refresh_reason or s.det.issues:
            return self.abort("Scene changed. Holding unknown.")
        obj = measured(s, self.label)
        tcp = path.tcp(s.obs.q)
        delta = tcp[:3, 3] - self.closed[:3, 3]
        moved = np.asarray(obj.center_xyz) - self.before
        if not visible or delta[2] < .012 or np.linalg.norm(moved-delta) > .006:
            if np.linalg.norm(moved) < .004:
                self.empty_attempts += 1
                self.holding = False
                return self.abort("Target stayed behind. Inspect and plan a new approach.")
            return self.abort("Lift evidence disagrees. Holding unknown.")
        self.holding = True
        self.held_width = s.obs.q[6]
        self.offset = relative_center(s.obs.q, obj.center_xyz)
        self.empty_attempts = 0
        s.vision.perception().grasped(tcp, "right", obj.id)
        self.stages.pop(0)
        self.reason = "Visual assessment and measured displacement agree. " + note[:150]
        return self.status()

    def check_carry(self):
        if not self.holding:
            return
        s = self.s
        try:
            obj = measured(s, self.label)
        except CallFailed as exc:
            self.holding = None
            raise RuntimeError("Cannot verify the carried object. Inspect before moving.") from exc
        if (abs(s.obs.q[6]-self.held_width) > .0006 or
                np.linalg.norm(relative_center(s.obs.q, obj.center_xyz)-self.offset) > .012):
            self.holding = None
            raise RuntimeError("Possible slip. Hold position and inspect the object.")

    def jaw_changed(self, travel):
        if self.holding:
            s = self.s
            s.vision.perception().released(path.tcp(s.obs.q), "right")
            self.reason = "Jaw changed. Release unverified."
            if travel > .002:
                self.release_pose = path.tcp(s.obs.q)
                self.result = "check_release"
        self.holding = None

    def check_release(self):
        if self.result != "check_release" or self.stages:
            return
        s = self.s
        tcp = path.tcp(s.obs.q)
        if np.linalg.norm(tcp[:3, 3]-self.release_pose[:3, 3]) < .015:
            return
        try:
            obj = measured(s, self.label)
        except CallFailed as exc:
            raise RuntimeError("Cannot verify release. Inspect before moving.") from exc
        expected = self.release_pose[:3, 3] + self.release_pose[:3, :3] @ self.offset
        if (np.linalg.norm(expected-obj.center_xyz) <= .008 and
                np.linalg.norm(relative_center(s.obs.q, obj.center_xyz)-self.offset) > .012):
            self.holding = False
            self.result, self.reason = "released", "Object stayed at the release site."
        else:
            raise RuntimeError("Release uncertain. Inspect before further motion.")
