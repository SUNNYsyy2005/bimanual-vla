"""Piper feedback decisions shared by native, policy and RUA controllers.

The caller owns the SDK connection, publishing clock and safety checks.
The synchronous MOVE_J publisher never starts a thread or queues a target.
"""
from dataclasses import dataclass
import struct
import time

import numpy as np
from scipy.spatial.transform import Rotation


RAD_FACTOR = 57295.7795
GRIPPER_FACTOR = 1_000_000.0
PIPER_CTRL_MODE_CAN = 0x01
PIPER_MOVE_MODE_J = 0x01


def joint_units(joints):
    """Round radians once to the six signed Piper millidegree values."""
    raw = np.rint(np.asarray(joints, dtype=float) * RAD_FACTOR)
    if raw.shape != (6,) or not np.all((raw >= -2**31) & (raw < 2**31)):
        raise ValueError("Invalid Piper joint command")
    return tuple(map(int, raw))


def jaw_units(opening):
    return round(float(opening) * GRIPPER_FACTOR)


@dataclass(frozen=True)
class MoveJCommand:
    """Validated wire units. None omits that actuator from this tick."""
    joints: tuple[int, ...] | None
    opening: int | None

    def __post_init__(self):
        if self.joints is None and self.opening is None:
            raise ValueError("Empty Piper command")
        if self.joints is not None:
            struct.pack(">6i", *self.joints)
        if self.opening is not None:
            struct.pack(">i", self.opening)


def publish_move_j(drivers, commands, *, speed_pct, effort, mit=False,
                   guard=None, expect=None):
    """Publish one tick in VLA order. Stop on the first guard or SDK error."""
    if not commands or any(side not in drivers for side in commands):
        raise ValueError("Missing Piper command or driver")
    mode = (PIPER_CTRL_MODE_CAN, PIPER_MOVE_MODE_J, speed_pct, 0xAD if mit else 0)
    mode_frame = bytes((*mode, 0, 0, 0, 0))
    jaw_frames = {side: struct.pack(">iHBB", cmd.opening, effort, 1, 0)
                  for side, cmd in commands.items() if cmd.opening is not None}
    traces = {side: {} for side in commands}
    for side, cmd in commands.items():
        if cmd.joints is None:
            continue
        if guard is not None:
            guard()
        if expect is not None:
            expect(side, 0x151, mode_frame)
        drivers[side].ModeCtrl(*mode)
        traces[side]["mode_ctrl_monotonic"] = time.monotonic()
    for side, cmd in commands.items():
        if cmd.joints is None:
            continue
        if guard is not None:
            guard()
        if expect is not None:
            for k in range(3):
                expect(side, 0x155+k, struct.pack(">ii", *cmd.joints[2*k:2*k+2]))
        drivers[side].JointCtrl(*cmd.joints)
        traces[side].update(piper_jointctrl_units=list(cmd.joints),
                            joint_ctrl_at=time.time(), joint_ctrl_monotonic=time.monotonic())
    for side, frame in jaw_frames.items():
        if guard is not None:
            guard()
        if expect is not None:
            expect(side, 0x159, frame)
        opening = commands[side].opening
        drivers[side].GripperCtrl(opening, effort, 0x01, 0)
        traces[side].update(piper_gripperctrl_units=opening,
                            gripper_ctrl_at=time.time(), gripper_ctrl_monotonic=time.monotonic())
    return traces


def firmware_fault(status, code):
    reason = {1: "emergency stop", 2: "IK has no solution", 3: "singularity",
              4: "target joint limit exceeded", 5: "joint communication fault",
              6: "brake not released", 7: "collision", 9: "joint status abnormal",
              14: "controller overtemperature"}
    if status != 0 or code != 0:
        return (f"firmware rejected target: {reason.get(status, 'arm/controller fault')} "
                f"(arm_status={status}, err_code={code})")
    return None


def match_joints(measured, history, stamp, window, *, held_at=None):
    """Choose one complete command by minimax error, newest first on ties.

    Entries are (timestamp, joint vector, projected policy indices). Only
    a reference explicitly held by the caller may outlive the window.
    """
    best = None
    for at, joints, projected in history:
        if at > stamp or (stamp - at > window and at != held_at):
            continue
        errors = np.abs(measured - joints)
        if projected:
            errors = np.delete(errors, sorted(projected))
        if not errors.size:
            continue
        error = float(np.max(errors))
        if not np.isfinite(error):
            raise ValueError("Nonfinite joint feedback or command")
        if best is None or (error, -at) < (best[0], -best[1]):
            best = error, at, joints
    return best


def stationary(dt, joints, xyz, rotation, motion_status):
    """Measured deltas in radians, metres and relative rotation matrix."""
    return motion_status == 0 and low_speed(dt, joints, xyz, rotation)


def low_speed(dt, joints, xyz, rotation):
    """Kinematic evidence alone cannot establish firmware arrival."""
    return (np.isfinite(dt) and dt > 0
            and np.max(np.abs(joints)) < .01 * dt
            and np.linalg.norm(xyz) < .002 * dt
            and Rotation.from_matrix(rotation).magnitude() < .02 * dt)


def dwell(since, stamp, stable, duration):
    if not stable:
        return None, False
    if since is None:
        since = stamp
    return since, stamp - since >= duration


def anchor_drift(joints, previous):
    """Largest measured change since the preceding stopped sample."""
    if previous is None or joints.shape != previous.shape:
        return np.inf
    return np.max(np.abs(joints - previous))


def measured_anchor(joints, openings):
    """Assemble a joint restart pose without inferring new gripper actions."""
    joints = np.asarray(joints, dtype=float)
    openings = np.asarray(openings, dtype=float)
    if (openings.ndim != 1 or not openings.size or joints.shape != (6 * openings.size,)
            or not np.isfinite(joints).all() or not np.isfinite(openings).all()):
        raise ValueError("Invalid Piper hold reference or measured joints")
    return np.column_stack((joints.reshape(-1, 6), openings)).ravel()
