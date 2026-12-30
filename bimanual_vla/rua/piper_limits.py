"""Separate measured startup offset from legal targets on this right-arm rig."""
from contextvars import ContextVar
import math
import numpy as np

from bimanual_vla.deployment.gripper_limits import GRIPPER_MAX_M
from bimanual_vla.deployment.hardware_safety import NOMINAL_JOINT_LIMITS_RAD
from bimanual_vla.deployment.piper_execution import RAD_FACTOR, joint_units

START_OFFSET_RAD = math.radians(1.)
DRIVER_LIMITS = ContextVar("rua_driver_limits", default=None)


def validated_limits(values):
    limits = np.array(values, dtype=float, copy=True)
    if (limits.shape != (6, 2) or not np.isfinite(limits).all()
            or np.any(abs(limits) > 2 * math.pi) or np.any(limits[:, 0] >= limits[:, 1])):
        raise RuntimeError("Missing or invalid six-axis Piper driver limits")
    limits.setflags(write=False)
    return limits


def feedback_limits():
    current = DRIVER_LIMITS.get()
    return NOMINAL_JOINT_LIMITS_RAD if current is None else current


def outside_limits(q, limits=None):
    if limits is None:
        limits = feedback_limits()
    return any(not low <= value <= high for value, (low, high) in zip(q[:6], limits))


def inward_feedback_axis(actual, last, upcoming, goal, limits):
    """One feedback count only. No tolerance is applied to a target."""
    axes = [i for i, (low, high) in enumerate(limits) if not low <= actual[i] <= high]
    if len(axes) != 1:
        return None
    i = axes[0]
    low, high = limits[i]
    sign, edge = (1, low) if actual[i] < low else (-1, high)
    if abs(actual[i] - edge) > 1 / RAD_FACTOR + 1e-12:
        return None
    for q in (last, upcoming, goal):
        check_limits(q, limits, phase="Limit review target")
    next_angle = joint_units(upcoming[:6])[i] / RAD_FACTOR
    if (sign * (last[i] - edge) <= 0 or sign * (next_angle - last[i]) < 0
            or sign * (goal[i] - last[i]) < 0):
        return None
    return i


def inward(value, previous, low, high):
    """Only permit an existing deviation on the same side to shrink or hold."""
    return (low - START_OFFSET_RAD <= previous <= value < low
            or high < value <= previous <= high + START_OFFSET_RAD)


def check_inward(q, previous, phase, limits=None):
    if limits is None:
        limits = feedback_limits()
    for i, (low, high) in enumerate(limits):
        if not low <= q[i] <= high and (previous is None or not inward(q[i], previous[i], low, high)):
            raise ValueError(f"{phase}: J{i+1} moved outward or crossed back past its limit")


def check_limits(q, limits, *, measured=False, phase="Command"):
    q = np.asarray(q, dtype=float)
    limits = np.asarray(limits, dtype=float)
    if (q.shape != (7,) or limits.shape != (6, 2) or not np.isfinite(limits).all()
            or np.any(limits[:, 0] >= limits[:, 1])):
        raise ValueError(f"{phase}: invalid joint vector or limits")
    if not 0 <= q[6] <= GRIPPER_MAX_M:
        raise ValueError(f"{phase}: gripper {q[6]*1000:.3f} mm outside [0, {GRIPPER_MAX_M*1000:.2f}] mm")
    for i, (low, high) in enumerate(limits):
        if low <= q[i] <= high:
            continue
        if measured and inward(q[i], q[i], low, high):
            continue
        offset = max(low-q[i], q[i]-high)
        raise ValueError(f"{phase}: J{i+1} {math.degrees(q[i]):.4f} deg outside "
                         f"[{math.degrees(low):.4f}, {math.degrees(high):.4f}] deg "
                         f"by {math.degrees(offset):.4f} deg")


def check_reference(q, limits, previous, driver_limits, phase, *, actual=None):
    """Check the quantized command against both history and current feedback."""
    check_limits(q, limits, measured=DRIVER_LIMITS.get() is None, phase=phase)
    if outside_limits(q, limits):
        # Preserve only the legacy driver-permitted J2/J3 quantized prefix.
        # The general 1 degree allowance never extends command bounds.
        for i, (low, high) in enumerate(limits):
            if low <= q[i] <= high:
                continue
            if not ((i == 1 and low == 0 and -.2 <= math.degrees(q[i]) < 0)
                    or (i == 2 and high == 0 and 0 < math.degrees(q[i]) <= .5)):
                raise ValueError(f"{phase}: J{i+1} reference outside joint limits")
        check_inward(q, previous, phase, limits)
        if actual is not None:
            check_inward(q, actual, phase, limits)
        if driver_limits is None:
            raise ValueError(f"{phase}: missing driver limits for startup")
    if driver_limits is not None:
        check_limits(q, driver_limits, phase=f"{phase}, driver limits")
