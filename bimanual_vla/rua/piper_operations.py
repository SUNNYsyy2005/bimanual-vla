"""Geometry for checked Piper skills. No I/O or execution authority."""
import math

import numpy as np
from scipy.spatial.transform import Rotation
from rua_harness.motion.pose import rotation_of

from . import piper_path as path, piper_planner as planner, right_arm as arm


class UnsafeEntry(ValueError):
    """A proposed descent would miss the measured rim."""


def bounded(value, low, high, name):
    value = path.scalar(value)
    if not low <= value <= high:
        raise ValueError(f"{name} outside [{low}, {high}]")
    return value


def pose(xyz, angles):
    goal = np.eye(4)
    goal[:3, 3] = path.vector(xyz)
    goal[:3, :3] = rotation_of(*path.vector(angles))
    return goal


def arc_plan(q, center, angle, axis, check, geometry):
    center = path.vector(center)
    if isinstance(axis, str):
        if axis not in ("x", "y", "z"):
            raise ValueError("Use x, y, z or a direction vector")
        axis = np.eye(3)["xyz".index(axis)]
    axis = path.vector(axis)
    norm = np.linalg.norm(axis)
    theta = math.radians(bounded(angle, -45, 45, "arc degrees"))
    if not 1e-6 < norm < 1e6 or abs(theta) < .003:
        raise ValueError("Invalid axis or negligible arc")
    axis /= norm
    start = path.tcp(q)
    offset = start[:3, 3] - center
    length = abs(theta) * np.linalg.norm(np.cross(axis, offset))
    if not math.isfinite(length) or length > path.MAX_REACH:
        raise ValueError("Arc exceeds TCP travel limit")
    count = math.ceil(max(length/.004, abs(theta)/.015))
    knots = [np.array(q)]
    goal = start.copy()
    for fraction in np.linspace(1/count, 1, count):
        turn = Rotation.from_rotvec(axis * theta * fraction).as_matrix()
        goal[:3, 3] = center + turn @ offset
        goal[:3, :3] = turn @ start[:3, :3]
        knots.extend(path.line(knots[-1], goal, check)[1:])
    route = np.asarray(knots)
    geometry(route)
    return planner.Plan(route, goal, "arc", [])


def check_entry(route, rims, held=False):
    """Reject entry through a wide bowl mouth before sending an arm command."""
    if held:
        return
    for target, rim in rims:
        if target.role == "place" or rim.radius*2 <= arm.GRIPPER_MAX_M:
            continue
        poses = [path.tcp(q) for q in route]
        width = route[0, 6]
        vertices = planner.finger_vertices(width)
        previous = None
        for tcp in poses:
            bottom = tcp[2, 3] + (vertices @ tcp[2, :3]).min()
            delta = tcp[:2, 3] - rim.center
            distance = np.linalg.norm(delta)
            if (previous is not None and bottom <= rim.top + .003
                    and distance <= rim.radius + .012
                    and (bottom < previous[0] - 1e-6 or distance < previous[1] - .0001)):
                radial = abs(tcp[:2, 1] @ delta) / max(distance, 1e-9)
                if (radial < .8 or abs(distance-rim.radius) > .012 or
                        abs(distance-rim.radius) + .002 >= radial*width/2):
                    raise UnsafeEntry("Unsafe bowl entry. Pre-open above the rim and straddle one wall.")
            previous = bottom, distance


def rim_pose(rim, opening, under, inset, pitch):
    under = bounded(under, .002, .02, "under")
    inset = bounded(inset, 0, .012, "inset")
    pitch = bounded(pitch, 60, 90, "pitch")
    if opening/2 <= inset + .002:
        raise ValueError("Requested opening cannot straddle rim")
    radial = np.array([math.cos(rim.angle), math.sin(rim.angle)])
    xy = rim.center + (rim.radius-inset)*radial
    yaw = math.degrees(rim.angle) % 180
    return pose([*xy, rim.top-under], [pitch, yaw, 0])


def preflight(session, grasp, opening, gap, approach, lift):
    """Check the entire staged pick, including both jaw sweeps and the trial lift."""
    q = np.array(session.obs.q)
    above = grasp.copy()
    above[2, 3] += bounded(approach, .03, .15, "approach")
    trial = grasp.copy()
    trial[2, 3] += .015
    high = grasp.copy()
    high[2, 3] += bounded(lift, .025, .15, "lift")
    stages = []
    for name, target in (("open", opening), ("approach", above), ("descend", grasp),
                         ("close", gap), ("trial", trial), ("verify", None), ("lift", high)):
        if target is None:
            stages.append((name, None))
            continue
        if name in ("open", "close"):
            if name == "open" and q[6] >= opening - arm.JAW_TOLERANCE_M:
                continue
            route = path.grip(q, target / arm.GRIPPER_MAX_M)
            session.check_route(route)
            q = route[-1]
        else:
            if planner.matches_pose(path.tcp(q), target):
                if name == "approach":
                    continue
                raise ValueError("Missing pickup leg")
            legs = planner.plan_goal(q, target, "auto" if name=="approach" else "line",
                                     session.stop.check, session.check_route, session.start_q,
                                     absolute=True, allow_flip=False)
            for leg in legs:
                check_entry(leg.route, getattr(session.det, "rims", ()))
                q = leg.route[-1]
            if not planner.matches_pose(path.tcp(q), target):
                raise ValueError("Pickup geometry requires a different endpoint")
        stages.append((name, target))
    return stages
