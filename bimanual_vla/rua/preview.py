"""In-memory Fast-RUA host. No driver, code execution or network transport."""
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation
from rua_harness.motion.pose import angles_of, rotation_of
from rua_harness.robot import results
from rua_harness.robot.proxy import Robot, RobotError

from bimanual_vla.data.action_conventions import absolute_eef_targets_to_model_actions
from bimanual_vla.data.contract import (
    build_delivery_state_from_opening_fraction,
    gripper_opening_m,
    rotation_matrix_from_state,
)

ARMS = ("left", "right")


def _array(value, shape):
    data = np.asarray(value)
    if data.shape != shape or data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError(f"expected finite numeric array of shape {shape}")
    return data.astype(float)


def _frames(values):
    frames = _array(values, (2, 4, 4))
    for frame in frames:
        r = frame[:3, :3]
        if not (np.allclose(frame[3], [0, 0, 0, 1]) and
                np.allclose(r.T @ r, np.eye(3), atol=1e-6) and np.linalg.det(r) > 0):
            raise ValueError("expected rigid transforms")
    return frames


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def _opening(value):
    if isinstance(value, str) and value in ("open", "close"):
        return float(value == "open")
    fraction = _number(value)
    if not 0 <= fraction <= 1:
        raise ValueError("opening must be in [0, 1]")
    return fraction


class PreviewMove(results.Move):
    def __repr__(self):
        if self.dry_run:
            return f"Preview {self.arm}: target {self.target}, angles {self.target_angles}, reachability unknown"
        return super().__repr__()

    __str__ = __repr__


class PiperPreview:
    """Preview ideal TCP endpoints, expressed in the Fast-RUA dual-arm world."""

    def __init__(self, state, world_from_base, eef_from_tool, *, instruction="", images=None,
                 step_limit=200):
        if type(step_limit) is not int or step_limit < 1:
            raise ValueError("expected positive step_limit")
        self.limit = step_limit
        self.step = 0
        self.instruction = instruction
        self.images = images or {}
        self._bases = _frames(world_from_base)
        self._tools = _frames(eef_from_tool)
        self._state = _array(state, (20,)).reshape(2, 10)
        self._poses = []
        for base, row, tool in zip(self._bases, self._state, self._tools):
            _opening(row[9])
            eef = np.eye(4)
            eef[:3, :3] = rotation_matrix_from_state(row)
            eef[:3, 3] = row[:3]
            self._poses.append(base @ eef @ tool)
        self._angles = [angles_of(p[:3, :3]) for p in self._poses]
        self._start = self._state.copy()
        self._home = self._poses.copy()
        self._initial_angles = self._angles.copy()
        self.trace = []
        self.robot = Robot(self.dispatch)

    @property
    def state20(self):
        return self._state.flatten()

    def _status(self, i):
        pose, home = self._poses[i], self._home[i]
        opening = float(self._state[i, 9])
        turn = Rotation.from_matrix(pose[:3, :3] @ home[:3, :3].T).magnitude()
        return results.ArmStatus(
            ARMS[i], tuple(pose[:3, 3]), self._angles[i], opening, opening, None, (),
            float(np.linalg.norm(pose[:3, 3] - home[:3, 3])), float(np.degrees(turn)),
        )

    def _commit(self, name, changes, steps=1):
        if self.step + steps > self.limit:
            raise RobotError("preview step limit exceeded")
        target = self._state.copy()
        for i, (pose, angles, opening) in changes.items():
            eef = np.linalg.inv(self._bases[i]) @ pose @ np.linalg.inv(self._tools[i])
            target[i] = build_delivery_state_from_opening_fraction(
                eef[:3, 3], eef[:3, :3], opening)
        action = absolute_eef_targets_to_model_actions(
            self.state20, target.flatten(), arm_count=2)
        if not np.isfinite(action).all():
            raise ValueError("non-finite action")
        for i, (pose, angles, _) in changes.items():
            self._poses[i], self._angles[i] = pose, angles
        self._state = target
        self.step += steps
        self.trace.append(dict(tool=name, step=self.step, action14=action.tolist(),
                               state20=self.state20.tolist()))

    def _goto(self, arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None,
              dry_run=False, path="auto", contact=False, gentle=False):
        if path != "auto" or contact or gentle:
            raise RobotError("paths, contact and speed are unavailable in endpoint preview")
        if type(dry_run) is not bool:
            raise ValueError("dry_run must be boolean")
        i = ARMS.index(arm)
        pose = self._poses[i].copy()
        if xyz is not None:
            pose[:3, 3] = _array(xyz, (3,))
        if by is not None:
            pose[:3, 3] += _array(by, (3,))
        angles = tuple(old if new is None else _number(new)
                       for old, new in zip(self._angles[i], (pitch, yaw, roll)))
        if any(v is not None for v in (pitch, yaw, roll)):
            pose[:3, :3] = rotation_of(*angles)
        opening = self._state[i, 9] if grip is None else _opening(grip)
        target = tuple(pose[:3, 3])
        if not np.isfinite(target).all():
            raise ValueError("invalid endpoint")
        if not dry_run:
            self._commit("goto", {i: (pose, angles, opening)})
        status = self._status(i)
        return PreviewMove(arm, not dry_run, not dry_run, target, angles, status.at,
                            status.angles, steps=int(not dry_run), dry_run=dry_run, path="preview",
                            notes=["Offline endpoint only. Reachability and collisions unchecked."],
                            steps_left=self.limit - self.step)

    def _gripper(self, arm, opening):
        i = ARMS.index(arm)
        goal = _opening(opening)
        self._commit("gripper", {i: (self._poses[i], self._angles[i], goal)})
        return results.Grip(arm, goal, gripper_opening_m(goal), None, steps=1,
                            goal=goal, steps_left=self.limit - self.step)

    def _home_arms(self, arm="both"):
        indices = range(2) if arm == "both" else [ARMS.index(arm)]
        self._commit("home", {i: (self._home[i], self._initial_angles[i], self._start[i, 9])
                              for i in indices})
        return results.Homing({ARMS[i]: (0., 0.) for i in indices}, steps=1,
                              steps_left=self.limit - self.step)

    def _wait(self, n):
        if type(n) is not int or not 1 <= n <= 200:
            raise ValueError("wait expects 1..200 steps")
        self._commit("wait", {}, n)
        return results.Waited(n, self.limit - self.step)

    def _image(self, cam="head"):
        image = np.asarray(self.images[cam])
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("expected H x W x 3 uint8 RGB")
        return image.copy()

    def dispatch(self, name, args, kwargs):
        tools = {
            "goto": self._goto, "gripper": self._gripper, "home": self._home_arms,
            "wait": self._wait, "image": self._image,
            "state": lambda: results.Status(self.step, self.limit,
                                             {a: self._status(i) for i, a in enumerate(ARMS)}),
            "task": lambda: results.TaskInfo(self.instruction, self.step, self.limit, {
                a: (tuple(self._home[i][:3, 3]), self._initial_angles[i])
                for i, a in enumerate(ARMS)}),
        }
        if name not in tools:
            raise RobotError(f"unsupported preview tool: {name}")
        try:
            return tools[name](*args, **kwargs)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise RobotError(f"{name}: {exc}") from exc
