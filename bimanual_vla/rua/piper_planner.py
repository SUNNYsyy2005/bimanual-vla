"""Fast-RUA endpoint search and path selection for the Piper/Pika TCP."""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from rua_harness.motion import driver, ik
from rua_harness.motion.pose import angles_of, finger_flip, rotation_of

from bimanual_vla.deployment.client import ExecutionBlocked, RuntimeHardwareFault
from bimanual_vla.deployment.piper_kinematics import rotation_error_jacobian
from . import piper_path as path, planning, right_arm as arm

# Upstream motion.driver bounds for auto swing, empty-hand symmetry and tip correction.
SWING_OFF_M, SWING_DIP_M = driver.SWING_OFF_M, driver.SWING_DIP_M
FLIP_PITCH, CLEAR_RAISE_M = driver.FLIP_PITCH, driver.CLEAR_RAISE_M
TABLE_CLEARANCE_M = .012


class ClearanceError(ValueError):
    """The requested orientation needs a higher TCP."""


class NoSolution(ValueError):
    """No exact endpoint for this orientation. A preview may suggest another."""


@dataclass
class Plan:
    route: np.ndarray
    goal: np.ndarray
    kind: str
    notes: list[str]
    flipped: bool = False


@lru_cache(maxsize=8)
def finger_vertices(opening):
    """Finger meshes in TCP coordinates, including the two URDF slider offsets."""
    import pinocchio as pin
    model, geometry = planning.robot()
    data, scene = model.createData(), geometry.createData()
    pin.updateGeometryPlacements(model, data, geometry, scene,
                                 planning.configuration(np.r_[np.zeros(6), opening]))
    inverse = np.linalg.inv(data.oMi[6].homogeneous @ path.TOOL)
    points = []
    for i in (8, 9):
        pose = inverse @ scene.oMg[i].homogeneous
        vertices = geometry.geometryObjects[i].geometry.vertices()
        points.append(vertices @ pose[:3, :3].T + pose[:3, 3])
    return np.vstack(points)


def minimum_z(rotation, opening):
    # Retain 0.5 mm for FK/IK tolerances. Full collision geometry is checked later.
    return TABLE_CLEARANCE_M + .0005 - np.einsum("ij,j->i", finger_vertices(opening), rotation[2]).min()


def corrected(goal, opening):
    dz = minimum_z(goal[:3, :3], opening) - goal[2, 3]
    if dz <= 0:
        return goal, []
    if dz > CLEAR_RAISE_M:
        raise ClearanceError(f"Fingertip clearance: TCP must be at least {(goal[2,3]+dz)*1000:.1f} mm high")
    pose = goal.copy()
    pose[2, 3] += dz
    return pose, [f"Raised TCP {1000*dz:.2f} mm for fingertip clearance"]


class Chain:
    """Use upstream seed selection, travel cost and swing geometry with Piper SDK FK."""
    def __init__(self, check):
        self.check = check
        self.low, self.high = path.joint_limits().T
        self.fk = arm.PiperContinuousIK()._kinematics

    def clip(self, q):
        return np.clip(q, self.low, self.high)

    def within_range(self, q):
        return np.all((q >= self.low) & (q <= self.high))

    def grasp_pose(self, q):
        pos, rot = self.fk.evaluate(q)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rot, pos
        return pose @ path.TOOL

    def search(self, q, goal, start):
        flange = goal @ np.linalg.inv(path.TOOL)

        def residual(joints, derivative=False):
            self.check()
            xyz, rot, jac = self.fk.evaluate(joints, jacobian=True)
            turn = Rotation.from_matrix(flange[:3, :3] @ rot.T).as_rotvec()
            if derivative:
                return np.vstack((-jac[:3], ik.ROT_LENGTH * rotation_error_jacobian(turn, jac[3:])))
            return np.r_[flange[:3, 3] - xyz, ik.ROT_LENGTH * turn]

        seeds = ik.seeds_for(self, q[:6], extra=[start[:6], (self.low+self.high)/2])
        found = []
        for seed in seeds:
            result = least_squares(residual, self.clip(seed), jac=lambda x: residual(x, True),
                                   bounds=(self.low, self.high), max_nfev=80)
            joints = result.x
            error = ik.pose_error(goal, self.grasp_pose(joints))
            sol = ik.Solution(joints, float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:])))
            if not (sol.pos_err <= driver.NEAR_MISS_M and sol.rot_err <= math.radians(driver.NEAR_MISS_DEG)):
                continue
            if any(np.max(abs(joints-prev.q)) < .00001 for prev in found):
                continue
            if not self.clear(joints, q[6]):
                continue
            found.append(sol)
            if exact(sol) and ik.travel(q[:6], joints) < 1.:
                break
        return sorted(found, key=lambda sol: rank(q, sol))

    def clear(self, joints, opening):
        """Endpoint clearance before comparing IK branches. Check the path separately."""
        import pinocchio as pin
        model, geometry = planning.robot()
        data, scene = model.createData(), geometry.createData()
        pin.updateGeometryPlacements(model, data, geometry, scene,
                                     planning.configuration(np.r_[joints, opening]))
        try:
            planning.check_world(scene, geometry.geometryObjects, None)
        except ValueError:
            return False
        return not pin.computeCollisions(geometry, scene, True)

    def solutions(self, q, goal, start):
        return [sol.q for sol in self.search(q, goal, start) if exact(sol)]

    def swing(self, q, joints, auto):
        self.check()
        off, dip = ik.swing_curve(self, np.asarray(q[:6]), joints)
        if auto and (off > SWING_OFF_M or dip > SWING_DIP_M):
            raise ValueError(f"Auto swing deviates {off*1000:.1f} mm, dips {dip*1000:.1f} mm")
        # Bound both the sender's time horizon and its per-knot joint deltas.
        span = np.max(np.abs(joints-q[:6]))
        if span > .04 * 60:
            raise ValueError("Swing exceeds trajectory duration budget")
        steps = max(1, math.ceil(span / (arm.MAX_ANGLE * .9)))
        route = np.linspace(q, np.r_[joints, q[6]], steps + 1)
        first = self.grasp_pose(q[:6])
        for knot in route[1:]:
            self.check()
            arm.check_limits(knot, arm.NOMINAL_JOINT_LIMITS_RAD)
            pose = self.grasp_pose(knot[:6])
            if (np.linalg.norm(pose[:3, 3] - first[:3, 3]) > path.MAX_REACH or
                    Rotation.from_matrix(first[:3, :3].T @ pose[:3, :3]).magnitude() > path.MAX_TURN):
                raise ValueError("Swing leaves TCP motion bounds")
        return route, f"Joint swing deviates {off*1000:.1f} mm, dips {dip*1000:.1f} mm"


def exact(sol):
    return sol.clear and sol.pos_err <= .0005 and sol.rot_err <= .003


def rank(q, sol):
    if exact(sol):
        return (0, ik.travel(q[:6], sol.q))
    return (1, sol.pos_err + ik.ROT_LENGTH * sol.rot_err, ik.travel(q[:6], sol.q))


def orientations(q, goal, allow_flip):
    options = [goal]
    if allow_flip and q[6] >= .9 * arm.GRIPPER_MAX_M and abs(angles_of(goal[:3, :3])[0]) >= FLIP_PITCH:
        twin = goal.copy()
        twin[:3, :3] = finger_flip(goal[:3, :3])
        options.append(twin)
    return options


def endpoints(chain, q, goal, start, allow_flip):
    """Rank all terminal solutions, then enforce the live command bounds."""
    first = path.tcp(q)
    options = orientations(q, goal, allow_flip)
    found, failures = [], []
    for i, option in enumerate(options):
        try:
            if not np.isfinite(option).all():
                raise ValueError("Non-finite TCP goal")
            target, notes = corrected(option, q[6])
        except ValueError as exc:
            failures.append(exc)
            continue
        if i:
            notes = ["Open gripper: symmetric finger orientation (180 degrees)", *notes]
        solutions = chain.search(q, target, start)
        try:
            path.check_goal(first, option)
            path.check_goal(first, target)
        except ValueError as exc:
            failures.append(exc)
            continue
        found.extend((sol, target, notes, bool(i)) for sol in solutions)
    if not found and len(failures) == len(options):
        raise failures[0]
    return sorted(found, key=lambda item: rank(q, item[0]))


def plan(q, goal, mode, check, check_geometry, start, *, allow_flip=False):
    """Select the terminal posture before interpolating. Never retry a collision as IK."""
    check()
    chain = Chain(check)
    choices = endpoints(chain, q, goal, start, allow_flip)
    if not choices or not exact(choices[0][0]):
        raise NoSolution("No exact, clear Piper endpoint within joint limits")
    sol, target, notes, flipped = choices[0]
    if mode != "swing":
        try:
            route = path.line(q, target, check)
        except (RuntimeHardwareFault, planning.CurrentPoseBlocked):
            raise
        except (ExecutionBlocked, ValueError) as exc:
            check()
            if mode == "line":
                raise NoSolution(f"Straight IK failed: {exc}") from exc
            notes = [*notes, f"Straight IK failed: {exc}"]
        else:
            path.align_endpoint(route, sol.q)
            check_geometry(route)
            return Plan(route, target, "line", notes, flipped)
    why = "No safe joint swing"
    for candidate, pose, info, flip in choices:
        if not exact(candidate):
            continue
        try:
            route, curve = chain.swing(q, candidate.q, mode == "auto")
        except ValueError as exc:
            why = str(exc)
            continue
        check_geometry(route)
        return Plan(route, pose, "swing", [*(notes if flip == flipped else info), curve], flip)
    raise NoSolution(why)


def matches_pose(reached, pose):
    return (np.linalg.norm(reached[:3, 3]-pose[:3, 3]) <= .0005 and
            Rotation.from_matrix(reached[:3, :3].T @ pose[:3, :3]).magnitude() <= .003)


def plan_goal(q, goal, mode, check, check_geometry, start, *, absolute, allow_flip):
    """Only split absolute auto requests. No execution until every leg passes."""
    try:
        return [plan(q, goal, mode, check, check_geometry, start, allow_flip=allow_flip)]
    except path.GoalLimit as exc:
        if mode != "auto" or not absolute:
            raise
        original = exc
    chain = Chain(check)
    if not any(matches_pose(chain.grasp_pose(sol), goal) for sol in chain.solutions(q, goal, start)):
        raise original
    legs = []
    current = q
    for pose in path.split_goal(path.tcp(q), goal):
        check()
        try:
            leg = plan(current, pose, "auto", check, check_geometry, start)
        except NoSolution as exc:
            raise path.GoalLimit(f"{original}. Intermediate IK failed: {exc}") from exc
        # No height correction or replacement posture in a multi-leg request.
        reached = path.tcp(leg.route[-1])
        if not np.array_equal(leg.goal, pose) or not matches_pose(reached, pose):
            raise path.GoalLimit(f"{original}. Exact intermediate pose unavailable")
        legs.append(leg)
        current = leg.route[-1]
    return legs


class Alternatives:
    """Single-arm adaptation of Driver._alternatives and its height search."""
    def __init__(self, chain, q, start):
        self.chain, self.q, self.start = chain, q, start
        self.chains = {"right": chain}

    def _lands(self, arm, pose, q_now):
        for sol in self.chain.search(self.q, pose, self.start):
            if exact(sol):
                return sol
        return None

    def _tilt_remark(self, arm, reached, asked):
        # There is no verified carried-object state on Piper.
        return ""

    def poses(self, goal):
        pitch, yaw, roll = angles_of(goal[:3, :3])
        xyz = goal[:3, 3]
        floor = minimum_z(goal[:3, :3], self.q[6])
        yield goal, "requested pose"
        if xyz[2] < floor:
            for offset in (0., .002, .005, .01):
                higher = goal.copy()
                higher[2, 3] = floor + offset
                yield higher, "higher fingertip clearance"
        # Prefer retaining the target position to lowering an unknown payload.
        for angle in (60., 45., 30., 0.):
            if angle < pitch - 5.:
                flatter = goal.copy()
                flatter[:3, :3] = rotation_of(angle, yaw, roll)
                yield flatter, "flatter pitch"
        for turn in (90., -90., 45., -45., 180.):
            turned = goal.copy()
            turned[:3, :3] = rotation_of(pitch, yaw + turn, roll)
            yield turned, "different yaw"
        if pitch >= 60:
            for angles in radial_angles(xyz):
                tilted = goal.copy()
                tilted[:3, :3] = rotation_of(*angles)
                yield tilted, "radial Piper approach"
        down = [-.02, -.04, -.06, -.10]
        if pitch >= driver.REACH_LOWER_PITCH:
            down.extend([-.15, -.20, -driver.REACH_LOWER_M])
        current_z = self.chain.grasp_pose(self.q[:6])[2, 3]
        if xyz[2] > current_z + .01:
            floor = max(floor, current_z + .01)
        for offsets in ([.03, .06], [dz for dz in down if xyz[2]+dz >= floor]):
            # The upstream bisection calls our Piper-specific _lands predicate.
            result = driver.Driver._height(self, "right", xyz, (pitch, yaw, roll), self.q[:6], offsets)
            if result:
                higher = goal.copy()
                higher[2, 3] = result[0]
                yield higher, "different height"


def radial_angles(xyz):
    heading = math.degrees(math.atan2(-xyz[0], xyz[1]))
    for angle in (65., 55., 45.):
        yield angle, heading, 0.


def full_approach(q, goal, check, check_geometry, start, memory, *, prefer_radial=False):
    """Preview a reproducible absolute command. Never authorize a different goal."""
    current = path.tcp(q)
    xyz = goal[:3, 3]
    if np.linalg.norm(xyz - current[:3, 3]) < .0005:
        return None, ""
    options = [("current orientation", angles_of(current[:3, :3]))]
    radial = [("radial Piper approach", a) for a in radial_angles(xyz)]
    options = radial + options if prefer_radial else options + radial
    for label, angles in options:
        check()
        # Resolve the exact arguments that the next model cell would submit,
        # including the session's remembered orientation.
        pitch, yaw, roll = (round(float(a), 6) for a in angles)
        candidate = goal.copy()
        _, rotation, _ = memory.resolve(current[:3, :3], pitch, yaw, roll)
        candidate[:3, :3] = rotation
        if matches_pose(candidate, goal):
            continue
        try:
            legs = plan_goal(q, candidate, "auto", check, check_geometry, start,
                             absolute=True, allow_flip=False)
        except (RuntimeHardwareFault, planning.CurrentPoseBlocked):
            raise
        except (ExecutionBlocked, ValueError):
            check()
            continue
        reached = path.tcp(legs[-1].route[-1])
        if not np.array_equal(legs[-1].goal, candidate) or not matches_pose(reached, candidate):
            continue
        turn = math.degrees(Rotation.from_matrix(goal[:3, :3].T @ rotation).magnitude())
        kinds = ", ".join(leg.kind for leg in legs)
        command = f"xyz={xyz.tolist()}, pitch={pitch}, yaw={yaw}, roll={roll}"
        note = (f"Full alternative path checked to the same XYZ ({label}, {kinds}). "
                f"Final orientation changes by {turn:.1f} deg. Geometry only. "
                "Grasp and live clearance unverified. No movement.")
        return command, note
    return None, ""


def approach(q, goal, check, check_geometry, start, *, allow_flip=False):
    """Return only a checked, explicit command. Never dispatch an approximate solution."""
    first = path.tcp(q)
    chain = Chain(check)
    reason = "No clear endpoint IK within Piper limits"
    for candidate, label in Alternatives(chain, q, start).poses(goal):
        check()
        try:
            target, correction = corrected(candidate, q[6])
        except ClearanceError:
            continue
        choices = [(sol, i) for i, option in enumerate(orientations(q, target, allow_flip))
                   for sol in chain.search(q, option, start)]
        for sol, flip in sorted(choices, key=lambda item: rank(q, item[0]))[:2]:
            endpoint = chain.grasp_pose(sol.q)
            distance = np.linalg.norm(endpoint[:3, 3] - first[:3, 3])
            initial_turn = Rotation.from_matrix(first[:3,:3].T @ endpoint[:3,:3]).magnitude()
            span = np.max(abs(sol.q-q[:6]))
            fraction = min(1., .6 / max(span, 1e-6))
            for _ in range(6):
                check()
                waypoint = chain.grasp_pose(q[:6] + fraction * (sol.q - q[:6]))
                fraction /= 2
                turn = Rotation.from_matrix(first[:3,:3].T @ waypoint[:3,:3]).magnitude()
                step = np.linalg.norm(waypoint[:3, 3] - first[:3, 3])
                if step > .95 * path.MAX_REACH or turn > .95 * path.MAX_TURN:
                    continue
                remaining = np.linalg.norm(waypoint[:3, 3]-endpoint[:3, 3])
                if distance > .005 and remaining > distance-.001:
                    continue
                if distance <= .005 and initial_turn > .01:
                    left = Rotation.from_matrix(waypoint[:3,:3].T @ endpoint[:3,:3]).magnitude()
                    if left >= initial_turn-.001:
                        continue
                pitch, heading, roll = angles_of(waypoint[:3, :3])
                waypoint[:3, :3] = rotation_of(pitch, heading, roll)
                waypoint[:3, 3] = np.round(waypoint[:3, 3], 6)
                try:
                    result = plan(q, waypoint, "auto", check, check_geometry, start)
                except (planning.CurrentPoseBlocked, RuntimeHardwareFault):
                    raise
                except (ExecutionBlocked, ValueError) as exc:
                    check()
                    reason = f"Waypoint rejected: {exc}"
                    break
                command = (f"xyz={waypoint[:3, 3].tolist()}, pitch={pitch}, "
                           f"yaw={heading}, roll={roll}")
                delta = ik.pose_error(goal, endpoint)
                offset = np.linalg.norm(delta[:3]) * 1000
                rotation_delta = math.degrees(np.linalg.norm(delta[3:]))
                note = (f"Endpoint IK only at pitch/yaw/roll {angles_of(endpoint[:3,:3])}. "
                        f"Candidate ({label}) xyz={endpoint[:3,3].round(5).tolist()}. "
                        f"Endpoint differs from original request by {offset:.1f} mm / {rotation_delta:.1f} deg. "
                        f"Checked one {result.kind} waypoint for geometry only. "
                        "Remaining path and grasp unverified. No movement.")
                if flip:
                    note += " Endpoint uses a half-turn of the fingers."
                if not exact(sol):
                    note += (f" Approximate endpoint, IK residual against candidate {sol.pos_err*1000:.1f} mm, "
                             f"{math.degrees(sol.rot_err):.1f} deg. Review before selecting.")
                return command, " ".join([note, *correction, *result.notes])
    return None, reason + ". No movement."
