"""Single-use right Piper plans. Only execute() opens the SDK command port."""
from dataclasses import dataclass
import math
from pathlib import Path
import socket
import struct
import time

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_vla.collection.can_identity import resolve_can_selector
from bimanual_vla.collection.home import competing_controller_processes
from bimanual_vla.collection.output import require_can_interface_up
from bimanual_vla.deployment.client import PiperContinuousIK, RAD_FACTOR, GRIPPER_FACTOR, connect_piper
from bimanual_vla.deployment.gripper_limits import GRIPPER_MAX_M
from bimanual_vla.deployment.hardware_safety import NOMINAL_JOINT_LIMITS_RAD, effective_speed
from bimanual_vla.deployment.trajectory import smootherstep
from bimanual_vla.hardware_config import load_hardware_config, role_selector
from .client import snapshot, strict_json

MAX_AGE = 30.0
MAX_STEP = .005  # metres, including change of jaw opening
MAX_ANGLE = .045  # radians per joint per proposal
SPEED_PERCENT = 5
FRAME_IDS = {0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8, *range(0x261, 0x267)}


@dataclass(frozen=True)
class Observation:
    binding: tuple
    taken: float
    q: tuple
    tx: int


@dataclass(frozen=True)
class Plan:
    observation: Observation
    kind: str
    target: tuple
    summary: str


def binding():
    config = load_hardware_config()
    serial = role_selector(config, "right")
    if not serial.startswith("serial:") or serial == role_selector(config, "left"):
        raise ValueError("Configure a unique right CAN serial in Devices.")
    name = resolve_can_selector(serial)
    require_can_interface_up(name)
    return serial, name, socket.if_nametoindex(name)


def tx_count(name):
    return int((Path("/sys/class/net") / name / "statistics/tx_packets").read_text())


def feedback(name):
    """Fresh V2 frames only. No SDK initialization or transmit during preview."""
    frames = {}
    deadline = time.monotonic() + .06
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.bind((name,))
        while frames.keys() != FRAME_IDS:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("Incomplete right arm feedback.")
            bus.settimeout(remaining)
            key, size, data = struct.unpack("=IB3x8s", bus.recv(16))
            if 0x150 <= key <= 0x159:
                raise RuntimeError("Another controller is transmitting.")
            if key in FRAME_IDS and size == 8:
                frames[key] = data
    if time.monotonic() > deadline:
        raise RuntimeError("Right feedback timed out.")
    status = frames[0x2A1]
    if status[:4] != bytes([1, 0, 1, 0]) or status[6:] != bytes(2):
        raise RuntimeError("Right arm requires healthy CAN MOVE_J mode.")
    if any(frames[i][5] != 0x40 for i in range(0x261, 0x267)) or frames[0x2A8][6] & 0x7f != 0x40:
        raise RuntimeError("Right drivers and gripper must be enabled and fault-free.")
    joints = struct.unpack(">6i", b"".join(frames[i] for i in range(0x2A5, 0x2A8)))
    opening = struct.unpack_from(">i", frames[0x2A8])[0] / GRIPPER_FACTOR
    q = np.r_[np.asarray(joints) / RAD_FACTOR, opening]
    check_limits(q, NOMINAL_JOINT_LIMITS_RAD)
    return q


def check_limits(q, limits):
    if (not np.isfinite(q).all() or not 0 <= q[6] <= GRIPPER_MAX_M
            or not np.all((limits[:, 0] <= q[:6]) & (q[:6] <= limits[:, 1]))):
        raise ValueError("Joint or gripper outside limits.")


def check_pose(q, reference, *, tracking=False):
    error = np.abs(q - reference)
    if error[:6].max() > (.012 if tracking else .003) or error[6] > (.0015 if tracking else .0006):
        raise RuntimeError("Right arm moved or tracking error exceeded. Take a new snapshot.")


def fresh(obs):
    if not 0 <= time.monotonic() - obs.taken <= MAX_AGE:
        raise ValueError("Snapshot expired. Capture again.")


def verify(obs):
    fresh(obs)
    if binding() != obs.binding or tx_count(obs.binding[1]) != obs.tx:
        raise RuntimeError("CAN binding or activity changed. Capture again.")
    check_pose(feedback(obs.binding[1]), obs.q)


def capture(selectors, fps, *, live=None):
    identity = binding()
    name = identity[1]
    tx = tx_count(name)
    before = feedback(name)
    obs = Observation(identity, time.monotonic(), tuple(before), tx)
    if live is not None:
        images = live.fresh()
    else:
        images = snapshot({k: selectors[k] for k in ("cam_high", "cam_right_wrist")}, fps)
    verify(obs)
    return images, obs


def number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("Expected a finite JSON number.")
    return float(x)


def plan(obs, calls):
    fresh(obs)
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ValueError("Expected exactly one tool call.")
    call = calls[0]
    fn = call.get("function")
    if (call.get("type") != "function" or set(call) - {"id", "type", "function", "index"}
            or not isinstance(fn, dict) or set(fn) != {"name", "arguments"}):
        raise ValueError("Malformed tool call.")
    args = fn["arguments"]
    if isinstance(args, str):
        args = strict_json(args)
    if not isinstance(args, dict) or args.get("arm") != "right":
        raise ValueError("Only an explicit right arm proposal is supported.")
    q = np.array(obs.q)
    target = q.copy()
    kind = fn["name"]
    if kind == "goto" and set(args) == {"arm", "by"}:
        if not isinstance(args["by"], list) or len(args["by"]) != 3:
            raise ValueError("Expected three displacements.")
        delta = np.array([number(x) for x in args["by"]])
        if not .0005 <= np.linalg.norm(delta) <= MAX_STEP:
            raise ValueError("Right base displacement must be 0.5–5 mm.")
        ik = PiperContinuousIK()
        xyz, rotation = ik.pose(q[:6])
        goal = xyz + delta
        target[:6] = ik.solve(q[:6], goal, Rotation.from_matrix(rotation).as_euler("xyz", degrees=True),
                              max_joint_step_rad=MAX_ANGLE, position_tolerance_m=.00025,
                              rotation_tolerance_rad=.003, max_nfev=80,
                              joint_limits=NOMINAL_JOINT_LIMITS_RAD.copy())
        reached, orientation = ik.pose(target[:6])
        if (np.max(np.abs(target[:6]-q[:6])) > MAX_ANGLE or np.linalg.norm(reached-goal) > .00025
                or Rotation.from_matrix(rotation.T @ orientation).magnitude() > .003):
            raise ValueError("IK accuracy or joint step outside bounds.")
        summary = (f"Right base XYZ Δ (mm)  {np.round(delta*1000, 3)}\n"
                   f"Target XYZ (mm)  {np.round(goal*1000, 3)}\n"
                   f"Target joints (°)  {np.round(np.degrees(target[:6]), 3)}")
    elif kind == "gripper" and set(args) == {"arm", "opening"}:
        target[6] = number(args["opening"]) * GRIPPER_MAX_M
        if not .0001 <= abs(target[6]-q[6]) <= MAX_STEP:
            raise ValueError("Gripper opening change must be 0.1–5 mm.")
        summary = f"Right gripper (mm)  {q[6]*1000:.3f} → {target[6]*1000:.3f}"
    else:
        raise ValueError("Unsupported tool name or arguments.")
    check_limits(target, NOMINAL_JOINT_LIMITS_RAD)
    return Plan(obs, kind, tuple(target), summary)


def execute(step, stop):
    """Run only after local confirmation. Never enable, recover, home or retry."""
    obs = step.observation
    if competing_controller_processes():
        raise RuntimeError("Close other robot consoles and controllers first.")
    verify(obs)
    if stop.is_set():
        raise RuntimeError("Cancelled.")
    arm = connect_piper(obs.binding[0])
    try:
        return _stream(step, arm, stop)
    finally:
        arm.DisconnectPort()


def _stream(step, arm, stop):
    obs = step.observation
    name = obs.binding[1]
    limits = arm._vla_joint_limits
    goal = np.array(step.target)
    if binding() != obs.binding or arm.GetCanName() != name:
        raise RuntimeError("Right CAN binding changed.")
    start = feedback(name)
    check_pose(start, obs.q)
    check_limits(start, limits)
    check_limits(goal, limits)
    grip = step.kind == "gripper"
    if step.kind not in ("goto", "gripper"):
        raise ValueError("Unknown action.")
    delta = goal - start
    if grip:
        if (goal[6]-obs.q[6])*delta[6] <= 0 or abs(start[6]-obs.q[6]) > .0001:
            raise RuntimeError("Gripper moved since capture.")
        delta[:6] = 0
    else:
        ik = PiperContinuousIK()
        original, _ = ik.pose(obs.q[:6])
        current, _ = ik.pose(start[:6])
        endpoint, _ = ik.pose(goal[:6])
        if (np.linalg.norm(original-current) > .0002
                or np.linalg.norm(endpoint-current) > MAX_STEP):
            raise RuntimeError("Right displacement changed or exceeded 5 mm.")
        delta[6] = 0
    if abs(delta[6]) > MAX_STEP or np.max(abs(delta[:6])) > MAX_ANGLE:
        raise RuntimeError("Start pose changed. Capture again.")
    speed = effective_speed({"right": arm}, .04, speed_pct=SPEED_PERCENT)
    if not 0 < speed <= .04:
        raise RuntimeError("Invalid driver speed.")
    # Quintic peak slope is 1.875. Never advance by elapsed wall time on a delayed tick.
    ticks = math.ceil(50 * max(1., 2 * np.max(abs(delta[:6])) / speed, 2 * abs(delta[6]) / .003))
    if ticks > 250:
        raise RuntimeError("Driver speed too low.")
    if time.monotonic() - obs.taken + ticks * .04 + .3 >= MAX_AGE:
        raise RuntimeError("Not enough time left for this step. Capture again.")
    last = start
    for i in range(1, ticks + 1):
        if stop.wait(.02):
            raise RuntimeError("Stopped sending targets. Check the arm before continuing.")
        actual = feedback(name)
        check_limits(actual, limits)
        check_pose(actual, last, tracking=True)
        fresh(obs)
        if socket.if_nametoindex(name) != obs.binding[2] or stop.is_set():
            raise RuntimeError("Stopped or CAN changed.")
        last = start + smootherstep(i / ticks) * delta
        check_limits(last, limits)
        if grip:
            arm.GripperCtrl(round(last[6]*GRIPPER_FACTOR), 200, 0x01, 0)
        else:
            arm.ModeCtrl(0x01, 0x01, SPEED_PERCENT, 0x00)
            if stop.is_set():
                raise RuntimeError("Stopped.")
            arm.JointCtrl(*map(int, np.rint(last[:6]*RAD_FACTOR)))
    if stop.wait(.2):
        raise RuntimeError("Stopped. Verify final position.")
    final = feedback(name)
    check_pose(final, last)
    if grip and abs(final[6]-last[6]) > .0001:
        raise RuntimeError("Gripper target not verified.")
    if not grip and np.linalg.norm(ik.pose(final[:6])[0]-endpoint) > .0004:
        raise RuntimeError("Right endpoint not verified.")
    return "Step finished. Capture a new snapshot for the next action."
