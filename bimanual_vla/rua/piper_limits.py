"""Separate measured zero offset from legal targets on this right-arm rig."""
import math
import numpy as np

from bimanual_vla.deployment.gripper_limits import GRIPPER_MAX_M

J2_ZERO_OFFSET = math.radians(.2)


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
        if measured and i == 1 and low == 0 and -J2_ZERO_OFFSET <= q[i] < 0:
            continue
        offset = max(low-q[i], q[i]-high)
        raise ValueError(f"{phase}: J{i+1} {math.degrees(q[i]):.4f} deg outside "
                         f"[{math.degrees(low):.4f}, {math.degrees(high):.4f}] deg "
                         f"by {math.degrees(offset):.4f} deg")


def inward_j2(previous, value):
    """Only the negative prefix may stay level or advance toward zero."""
    return -J2_ZERO_OFFSET <= previous <= value < 0


def check_reference(q, limits, previous, driver_limits, phase):
    """Allow only inward, driver-legal quantized references during startup."""
    if q[1] >= 0:
        check_limits(q, limits, phase=phase)
        return
    if not inward_j2(previous, q[1]):
        raise ValueError(f"{phase}: J2 moved outward or returned below zero")
    check_limits(q, limits, measured=True, phase=phase)
    if driver_limits is None:
        raise ValueError(f"{phase}: missing driver limits for J2 startup")
    check_limits(q, driver_limits, phase=f"{phase} still below zero, driver limits")
