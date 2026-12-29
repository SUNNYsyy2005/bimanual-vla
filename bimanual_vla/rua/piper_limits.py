"""Separate measured zero offset from legal targets on this right-arm rig."""
import math
import numpy as np

from bimanual_vla.deployment.gripper_limits import GRIPPER_MAX_M

# Joint index, outward sign and maximum measured zero offset.
ZERO_STOPS = ((1, -1, math.radians(.2)), (2, 1, math.radians(.5)))


def outside_zero(q):
    return q[1] < 0 or q[2] > 0


def inward(index, value, previous):
    return any(i == index and 0 < sign*value <= sign*previous <= tolerance
               for i, sign, tolerance in ZERO_STOPS)


def check_inward(q, previous, phase):
    for i, sign, _ in ZERO_STOPS:
        if sign*q[i] > 0 and (previous is None or not inward(i, q[i], previous[i])):
            raise ValueError(f"{phase}: J{i+1} moved outward or crossed back past zero")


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
        if measured and ((low == 0 and q[i] < 0) or (high == 0 and q[i] > 0)) and inward(i, q[i], q[i]):
            continue
        offset = max(low-q[i], q[i]-high)
        raise ValueError(f"{phase}: J{i+1} {math.degrees(q[i]):.4f} deg outside "
                         f"[{math.degrees(low):.4f}, {math.degrees(high):.4f}] deg "
                         f"by {math.degrees(offset):.4f} deg")


def check_reference(q, limits, previous, driver_limits, phase, *, actual=None):
    """Check the quantized command against both history and current feedback."""
    check_limits(q, limits, measured=True, phase=phase)
    if outside_zero(q):
        check_inward(q, previous, phase)
        if actual is not None:
            check_inward(q, actual, phase)
        if driver_limits is None:
            raise ValueError(f"{phase}: missing driver limits for startup")
    if driver_limits is not None:
        check_limits(q, driver_limits, phase=f"{phase}, driver limits")
