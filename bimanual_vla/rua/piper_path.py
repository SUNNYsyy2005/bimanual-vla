"""Piper TCP geometry and bounded, continuous point-to-point joint trajectories."""
from contextvars import ContextVar
import math

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_vla.deployment.client import ExecutionBlocked
from bimanual_vla.deployment.piper_execution import joint_units
from bimanual_vla.deployment.servo import RuckigJointPlanner, ServoConfig, ServoError
from . import planning, right_arm as arm
from .piper_limits import DRIVER_LIMITS, check_reference, outside_limits

# Midpoint of the inner pad contact surfaces in the pinned Pika URDF, link6 frame.
# RUA points along local X and closes along Y. Piper points along local Z.
TOOL = np.array([[0., 0., -1., -.0005], [0., 1., 0., 0.],
                 [1., 0., 0., .1727], [0., 0., 0., 1.]])
# Propagated into EpisodeWriter by copy_context(). No global profile changes.
ZERO_RECOVERY = ContextVar("piper_zero_recovery", default=False)
TCP_SPEED = ContextVar("piper_tcp_speed", default=None)
MAX_REACH = .20
MAX_TURN = math.radians(45)
TCP_FINAL_M = .0005
TCP_INTERMEDIATE_M = .001
TCP_REOBSERVE_M = .002  # Never an acceptance threshold.


class BelowResolution(ValueError):
    """No command is justified by the requested displacement."""


class GoalLimit(ValueError):
    """The goal exceeds the per-command limits, before any IK is attempted."""


def joint_limits(driver=None):
    """Use the verified driver for live episodes. Keep offline preview bounds."""
    pinned = DRIVER_LIMITS.get()
    if pinned is not None:
        if driver is not None and not np.array_equal(driver, pinned):
            raise RuntimeError("Driver joint limits changed since planning")
        return pinned.copy()
    model, _ = planning.robot()
    low, high = arm.NOMINAL_JOINT_LIMITS_RAD.T
    limits = np.column_stack((np.maximum(low, model.lowerPositionLimit[:6]),
                              np.minimum(high, model.upperPositionLimit[:6])))
    if driver is not None:
        driver = np.asarray(driver, dtype=float)
        if driver.shape != limits.shape or not np.isfinite(driver).all():
            raise ValueError("Invalid driver joint limits")
        limits[:, 0] = np.maximum(limits[:, 0], driver[:, 0])
        limits[:, 1] = np.minimum(limits[:, 1], driver[:, 1])
    if not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Invalid Piper/Pika IK joint limits")
    return limits


def zero_route(q, check, *, driver=None):
    """Select the nearest CAN-representable position within all applicable limits."""
    start = np.asarray(q, dtype=float)
    limits = joint_limits(driver)
    arm.check_limits(start, limits, measured=True, phase="Limit recovery start")
    if not outside_limits(start, limits):
        raise ValueError("No measured joint offset to recover")
    low, high = limits.T
    lower = np.ceil(low * arm.RAD_FACTOR)
    upper = np.floor(high * arm.RAD_FACTOR)
    if np.any(lower > upper):
        raise ValueError("No representable CAN target within driver limits")
    goal = start.copy()
    goal[:6] = np.clip(joint_units(start[:6]), lower, upper) / arm.RAD_FACTOR
    arm.check_limits(goal, limits, phase="Limit recovery target")
    delta = abs(goal[:6] - start[:6])
    index = int(np.argmax(delta))
    if delta[index] > arm.TRACKING_RAD:
        raise ValueError(f"J{index+1} recovery needs {math.degrees(delta[index]):.4f} deg, "
                         f"above tracking limit {math.degrees(arm.TRACKING_RAD):.4f} deg. "
                         "No command sent. Check encoder zero and joint limits.")
    route = np.array([start, goal])
    preview(route, check)
    return route


def translation_preview(q, goal):
    """An intermediate translation for preflight only, preserving the current TCP rotation."""
    start = tcp(q)
    delta = goal[:3, 3] - start[:3, 3]
    distance = math.hypot(*delta)
    if not math.isfinite(distance) or distance <= MAX_REACH:
        return None
    # Keep each hypothetical leg well inside the limit despite coordinate rounding.
    legs = math.ceil(distance / (.75 * MAX_REACH))
    by = np.round(delta / legs, 5)
    start[:3, 3] += by
    return start, by.tolist()


def tcp(q):
    return arm.eef(q) @ TOOL


class TCPNearMiss(RuntimeError):
    """A final target miss that may warrant fresh evidence after settling."""


def verify_tcp(actual, target, *, intermediate=False, reobserve=False):
    """Compare FK positions in the right base frame, never camera estimates."""
    limit = TCP_INTERMEDIATE_M if intermediate else TCP_FINAL_M
    if reobserve:
        limit = TCP_REOBSERVE_M
    measured = tcp(actual)[:3, 3]
    expected = tcp(target)[:3, 3]
    error = np.linalg.norm(measured - expected)
    if not np.isfinite(error) or error > limit:
        stage = "intermediate" if intermediate else "final"
        if reobserve:
            stage = "reobservation"
        failure = TCPNearMiss if not intermediate and error <= TCP_REOBSERVE_M else RuntimeError
        raise failure(f"TCP {stage} endpoint not verified: error {error*1000:.3f} mm "
                      f"(limit {limit*1000:.2f} mm), right base XYZ mm "
                      f"target {(expected*1000).round(3).tolist()}, "
                      f"measured {(measured*1000).round(3).tolist()}")


def intermediate_route(q, candidate, check):
    """Backtrack along the approach ray only. The caller still preflights the result."""
    first = tcp(q)
    waypoint, translation = candidate
    delta = np.asarray(translation, dtype=float)
    scale = 1
    while True:
        check()
        by = np.round(delta / scale, 5)
        goal = first.copy()
        goal[:3, 3] += by
        try:
            route = line(q, goal, check)
        except (ExecutionBlocked, ValueError) as exc:
            check()
            scale *= 2
            if scale > 32 or np.linalg.norm(delta) / scale < .004:
                raise ValueError(f"No closer straight waypoint at current orientation: {exc}") from exc
            continue
        actual = tcp(route[-1])[:3, 3] - first[:3, 3]
        remaining = waypoint[:3, 3] - first[:3, 3] - actual
        if np.linalg.norm(remaining) >= np.linalg.norm(delta):
            raise ValueError("Intermediate endpoint does not approach the target")
        return route, by.tolist()


def vector(value):
    if not isinstance(value, (tuple, list, np.ndarray)) or len(value) != 3:
        raise ValueError("Expected three coordinates in metres")
    return np.array([scalar(x) for x in value])


def scalar(x):
    if isinstance(x, np.generic):
        x = x.item()
    return arm.number(x)


def check_goal(first, goal):
    if not np.isfinite(goal).all():
        raise ValueError("Non-finite TCP goal")
    relative = Rotation.from_matrix(first[:3, :3].T @ goal[:3, :3]).as_rotvec()
    distance = np.linalg.norm(goal[:3, 3] - first[:3, 3])
    angle = np.linalg.norm(relative)
    if distance > MAX_REACH or angle > MAX_TURN:
        raise GoalLimit(f"TCP request {distance*1000:.1f} mm, {math.degrees(angle):.1f} deg exceeds 200 mm / 45 deg")
    if distance < .0005 and angle < .002:
        raise BelowResolution("Target already reached or below motion resolution")
    return relative, distance, angle


def split_goal(first, goal):
    """Bounded translation and shortest rotation, leaving margin for feedback drift."""
    delta = goal[:3, 3]-first[:3, 3]
    rotation = Rotation.from_matrix(first[:3, :3].T @ goal[:3, :3]).as_rotvec()
    count = math.ceil(max(np.linalg.norm(delta)/(.85*MAX_REACH),
                          np.linalg.norm(rotation)/(.85*MAX_TURN)))
    if not 2 <= count <= 6:
        raise GoalLimit("No bounded automatic split")
    for i in range(1, count):
        pose = first.copy()
        pose[:3, 3] += delta * (i/count)
        pose[:3, :3] = first[:3, :3] @ Rotation.from_rotvec(rotation * (i/count)).as_matrix()
        yield pose
    yield goal.copy()


def rebase(route, actual, next_knot=1):
    """Retain only unissued absolute knots and start a new profile at rest."""
    if not 1 <= next_knot < len(route):
        raise ValueError("Invalid continuation index")
    toward = route[next_knot, :6] - route[next_knot-1, :6]
    if toward @ (route[next_knot, :6] - actual[:6]) <= 0:
        raise ValueError("Continuation would backtrack")
    remaining = np.vstack((actual, route[next_knot:]))
    remaining[:, 6] = actual[6]
    check_segments(remaining)
    if np.any(np.max(abs(np.diff(remaining[:, :6], axis=0)), axis=1) < 1e-9):
        raise ValueError("Continuation has a stationary segment")
    check_goal(tcp(actual), tcp(remaining[-1]))
    return remaining


def line(q, goal, check):
    """Solve a straight TCP path with shortest-arc orientation interpolation."""
    first = tcp(q)
    relative, distance, angle = check_goal(first, goal)
    count = math.ceil(max(distance / .004, angle / .015))
    ik = arm.PiperContinuousIK()
    limits = joint_limits()
    path = [np.asarray(q, dtype=float)]
    pending = [i / count for i in range(count, 0, -1)]
    reached = 0.
    while pending:
        check()
        f = pending.pop()
        pose = first.copy()
        pose[:3, 3] += f * (goal[:3, 3] - first[:3, 3])
        pose[:3, :3] = first[:3, :3] @ Rotation.from_rotvec(relative * f).as_matrix()
        flange = pose @ np.linalg.inv(TOOL)
        last = path[-1]
        target = ik.solve(last[:6], flange[:3, 3], Rotation.from_matrix(flange[:3, :3]).as_euler("xyz", degrees=True),
                          max_joint_step_rad=arm.MAX_ANGLE, position_tolerance_m=.00025,
                          rotation_tolerance_rad=.003, max_nfev=80,
                          joint_limits=limits.copy())
        nxt = np.r_[target, last[6]]
        arm.check_limits(nxt, limits)
        actual = tcp(nxt)
        if (np.max(abs(nxt-last)) > arm.MAX_ANGLE or np.linalg.norm(actual[:3, 3]-pose[:3, 3]) > .0005
                or Rotation.from_matrix(actual[:3, :3].T @ pose[:3, :3]).magnitude() > .003):
            if (f - reached) * count > .063:
                pending.extend((f, (f + reached) / 2))
                continue
            raise ValueError(f"IK could not follow TCP line at {f:.1%}")
        reached = f
        path.append(nxt)
    return np.asarray(path)


def align_endpoint(route, joints):
    """Use the selected terminal IK on the same branch, within Piper step limits."""
    if (np.max(np.abs(route[-1, :6] - joints)) < .05 and
            np.max(np.abs(route[-2, :6] - joints)) <= arm.MAX_ANGLE):
        route[-1, :6] = joints


def grip(q, opening):
    if opening in ("open", "close"):
        opening = float(opening == "open")
    width = scalar(opening) * arm.GRIPPER_MAX_M
    if not 0 <= width <= arm.GRIPPER_MAX_M:
        raise ValueError("Invalid opening")
    if abs(width-q[6]) < .0001:
        raise BelowResolution("Jaw already within 0.1 mm. Holding unknown.")
    return np.linspace(q, [*q[:6], width], math.ceil(abs(width-q[6]) / .0045) + 1)


def check_segments(path):
    if len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Missing trajectory")
    delta = np.abs(np.diff(path, axis=0))
    if (delta[:, :6].max() > arm.MAX_ANGLE or delta[:, 6].max() > arm.MAX_STEP
            or (delta[:, :6].any() and delta[:, 6].any())):
        raise ValueError("Unsafe joint or gripper segment")


def preview(path, check):
    check_segments(path)
    planning.check_route(path, None, check)


def preflight(path, views, check, *, collision_check=True):
    check_segments(path)
    if collision_check:
        if views is None:
            raise ValueError("Missing depth")
        planning.check_route(path, arm.scene_cloud(views), check)


def servo_settings():
    """Snapshot the saved inference limits once per goal, capped at the approved profile."""
    from bimanual_vla.collection.gui import load_gui_preferences

    prefs = load_gui_preferences()
    defaults = ServoConfig()

    def limit(key, default, ceiling):
        value = float(prefs.get(key, default))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {key}")
        return min(value, ceiling)

    return ServoConfig(
        hz=100.,
        max_velocity=limit("inference_joint_max_speed_rad_s", defaults.max_velocity, 1.2),
        max_acceleration=limit("inference_joint_max_acceleration_rad_s2", defaults.max_acceleration, 8.),
        max_jerk=limit("inference_joint_max_jerk_rad_s3", defaults.max_jerk, 60.),
    )


def _runs(path, segmented):
    """Keep sharp corners and explicit depth boundaries at zero velocity."""
    steps = np.diff(path[:, :6], axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    start = 0
    for i in range(1, len(steps)):
        if (segmented or lengths[i-1] * lengths[i] == 0 or
                steps[i-1] @ steps[i] < math.cos(math.radians(15)) * lengths[i-1] * lengths[i]):
            if lengths[start] > 0:
                yield start, i
            start = i
    if lengths[start] > 0:
        yield start, len(path)-1


def _curve_limits(curve, speed, config):
    """Bound all joint derivatives under scalar Ruckig time scaling."""
    a, b, c, _ = curve.c
    h = np.diff(curve.x)[:, None]
    # Bernstein control values bound the first and second derivatives
    # throughout each cubic, including extrema between reference ticks.
    d1 = np.max(abs(np.stack([c, c+b*h, c+2*b*h+3*a*h*h])))
    d2 = np.max(abs(np.stack([2*b, 2*b+6*a*h])))
    d3 = np.max(abs(6*a))
    v, acc, jerk = speed, config.max_acceleration, config.max_jerk
    return max(1., d1, math.sqrt((d1*acc + d2*v*v) / acc),
               ((d1*jerk + 3*d2*v*acc + d3*v**3) / jerk)**(1/3))


def _joint_profiles(path, speed, gentle, config, segmented):
    """A synchronized scalar clock follows the IK knots without stopping at each one."""
    from scipy.interpolate import CubicSpline

    if not 0 < speed <= config.max_velocity:
        raise ValueError("Invalid driver speed")
    elapsed = 0.
    for start, end in _runs(path, segmented):
        knots = path[start:end+1, :6]
        distances = np.r_[0., np.cumsum(np.max(abs(np.diff(knots, axis=0)), axis=1))]
        curve = CubicSpline(distances, knots, bc_type="natural")
        scale = _curve_limits(curve, speed, config) * (1.5 if gentle else 1.)
        cap = TCP_SPEED.get()
        if cap is not None:
            xyz = np.array([tcp(q)[:3, 3] for q in path[start:end+1]])
            slope = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(distances)
            scale = max(scale, 1.15 * speed * slope.max() / cap)
        timing = ServoConfig(hz=config.hz, max_velocity=speed / scale,
                             max_acceleration=config.max_acceleration / scale**2,
                             max_jerk=config.max_jerk / scale**3)
        try:
            clock = RuckigJointPlanner.path_clock(distances[-1], timing)
        except ServoError as exc:
            raise ValueError(f"Invalid Ruckig trajectory: {exc}") from exc
        elapsed += clock.duration
        if not 0 < clock.duration <= elapsed <= 60:
            raise ValueError("Invalid Ruckig trajectory or duration exceeds 60 s")
        yield start, end, curve, clock
    if not elapsed:
        raise ValueError("Empty joint trajectory")


def _grip_timing(path):
    cumulative = np.r_[0., np.cumsum(abs(np.diff(path[:, 6])) / .003)]
    if not 0 < cumulative[-1] <= 60:
        raise ValueError("Invalid gripper trajectory duration")
    return cumulative


def check_duration(path, speed, gentle, config):
    check_segments(path)
    if config is None:
        _grip_timing(path)
        return
    # Exhaust the nominal profiles without materializing every 100 Hz sample.
    for _ in _joint_profiles(path, speed, gentle, config, segmented=True):
        pass


def _grip_samples(path, gentle):
    # Preserve the separate 50 Hz gripper interpolation and 3 mm/s ceiling.
    cumulative = _grip_timing(path)
    duration = cumulative[-1]
    # Quintic peak slope is 1.875. Keep the speed ceiling and avoid a
    # one-second minimum on each tiny final correction.
    ticks = math.ceil(50 * max(.4, (3 if gentle else 1.875) * duration))
    for i in range(1, ticks+1):
        t = arm.smootherstep(i/ticks) * duration
        j = min(len(path)-2, np.searchsorted(cumulative, t, side="right")-1)
        u = np.clip((t-cumulative[j])/(cumulative[j+1]-cumulative[j]), 0., 1.)
        yield j, path[j] + u * (path[j+1]-path[j])


def samples(path, speed, gentle, *, config=None, segmented=False):
    check_segments(path)
    if path[-1, 6] != path[0, 6]:
        yield from _grip_samples(path, gentle)
        return
    config = config or servo_settings()
    for start, end, curve, clock in _joint_profiles(path, speed, gentle, config, segmented):
        ticks = round(clock.duration * config.hz)
        if ticks < 1:
            raise ValueError("Ruckig path shorter than one tick")
        try:
            distances = clock.sample_checked(ticks)[0][:, 0]
        except ServoError as exc:
            raise ValueError(f"Invalid Ruckig samples: {exc}") from exc
        if (np.any(np.diff(distances) < 0) or not np.isfinite(distances).all()
                or abs(distances[-1] - curve.x[-1]) > 1e-9):
            raise ValueError("Invalid Ruckig path progress")
        for distance in distances[:-1]:
            if not 0 <= distance <= curve.x[-1]:
                raise ValueError("Ruckig left the checked path")
            j = min(end - 1, start + np.searchsorted(curve.x, distance, side="right") - 1)
            yield j, np.r_[curve(distance), path[start, 6]]
        yield end - 1, path[end].copy()


def checked_commands(path, speed, gentle, config, limits, check, *, driver_limits=None):
    """Compile and recheck the actual 100 Hz polyline, including CAN quantization."""
    commands = list(samples(path, speed, gentle, config=config))
    if not commands:
        raise ValueError("Empty command stream")
    if config is None:
        for _, point in commands:
            check()
            arm.check_limits(point, limits, phase="Jaw trajectory")
        return commands
    arm.check_limits(path[0], limits, measured=True, phase="Trajectory start")
    arm.check_limits(path[-1], limits, phase="Trajectory target")
    executed = [path[0]]
    fk = arm.PiperContinuousIK()._kinematics
    cap = TCP_SPEED.get()
    previous = tcp(path[0])[:3, 3] if cap is not None else None
    for j, point in commands:
        check()
        q = point.copy()
        q[:6] = np.asarray(joint_units(q[:6])) / arm.RAD_FACTOR
        check_reference(q, limits, executed[-1], driver_limits,
                        f"Quantized reference {len(executed)}")
        # Compare to the nearest point on this source segment. Bound TCP
        # deviation even if a spline overshoots near a short IK interval.
        a = path[j, :6]
        delta = path[j+1, :6] - a
        u = np.clip((q[:6]-a) @ delta / (delta @ delta), 0., 1.)
        p, r = fk.evaluate(q[:6])
        if cap is not None:
            position = p + r @ TOOL[:3, 3]
            if np.linalg.norm(position - previous) * config.hz > cap:
                raise ValueError("Quantized reference exceeds requested TCP speed")
            previous = position
        ref, rot = fk.evaluate(a + u*delta)
        if (np.linalg.norm(p-ref + (r-rot) @ TOOL[:3, 3]) > .0005 or
                Rotation.from_matrix(r.T @ rot).magnitude() > .003):
            raise ValueError("Smoothed reference deviates from the checked IK path")
        executed.append(q)
    if outside_limits(path[0], limits):
        check_segments(np.asarray(executed))
        planning.check_route(executed, None, check, startup=True)
    else:
        preview(np.asarray(executed), check)
    return commands
