"""Piper feedback decisions shared by native, policy and RUA controllers.

No SDK, transport, or command publishing here. Each caller owns its clock,
mode, safety limits and authority to resume.
"""
import numpy as np
from scipy.spatial.transform import Rotation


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
    return (motion_status == 0 and np.isfinite(dt) and dt > 0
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
