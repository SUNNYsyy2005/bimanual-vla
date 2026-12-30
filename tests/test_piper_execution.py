"""Offline checks of shared Piper decisions. No SDK writer or CAN socket."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bimanual_vla.deployment import piper_execution as ex
from bimanual_vla.rua.piper_feedback import check_status
from bimanual_vla.rua.piper_servo import EndpointDwell


@pytest.mark.parametrize("status,reason", [(1, "emergency stop"), (2, "IK"), (3, "singularity"),
                                           (4, "limit"), (5, "communication"), (7, "collision")])
def test_firmware_fault_in_both_modes(status, reason):
    fault = ex.firmware_fault(status, 258)
    assert reason in fault
    with pytest.raises(RuntimeError) as err:
        check_status(0x2A1, bytes([1, status, 1, 0, 0, 0, 1, 2]))
    assert fault in str(err.value)


def test_move_j_mode_and_error_code_are_independent():
    with pytest.raises(RuntimeError, match="MOVE_J"):
        check_status(0x2A1, bytes([1, 0, 0, 0, 0, 0, 0, 0]))
    with pytest.raises(RuntimeError, match="err_code=1"):
        check_status(0x2A1, bytes([1, 0, 1, 0, 0, 0, 0, 1]))


def test_match_uses_a_complete_reference_and_ignores_future_commands():
    q = np.zeros(6)
    a, b = q.copy(), q.copy()
    a[0], b[1] = .01, .01
    history = [(1., q, ()), (1.07, a, ()), (1.09, b, ()), (1.11, q, ())]
    assert ex.match_joints(q, history, 1.1, .05)[:2] == (.01, 1.09)
    assert ex.match_joints(q, history, 2., .05) is None
    assert ex.match_joints(q, history, 2., .05, held_at=1.11)[:2] == (0., 1.11)
    assert ex.match_joints(q, [(1., a, (0,))], 1., .05)[0] == 0.


@pytest.mark.parametrize("cause", ["joint", "linear", "rotation", "missing", "gap", "duplicate"])
def test_endpoint_dwell_restarts_on_motion_or_stale_feedback(cause):
    check = EndpointDwell()
    q = np.zeros(7)
    tcp = np.eye(4)
    for i in range(20):
        assert not check.update(i * .01, q, tcp, (0.,)*6)
    if cause == "joint":
        q[0] = .0002
    if cause == "linear":
        tcp[0, 3] = .00003
    if cause == "rotation":
        tcp[:3, :3] = Rotation.from_rotvec([0., .0003, 0.]).as_matrix()
    now = {"gap": .28, "duplicate": .19}.get(cause, .20)
    assert not check.update(now, q, tcp, None if cause == "missing" else (0.,)*6)
    for i in range(1, 21):
        assert not check.update(now + i * .01, q, tcp, (0.,)*6)
    assert check.update(now + .22, q, tcp, (0.,)*6)


def test_dual_arm_anchor_keeps_each_opening_and_copies_joints():
    q = np.arange(12, dtype=float) / 100
    anchor = ex.measured_anchor(q, [.015, .026])
    q[:] = 0
    assert anchor[[5, 6, 12, 13]].tolist() == [.05, .015, .11, .026]
    with pytest.raises(ValueError):
        ex.measured_anchor(q, [.015])


def test_shared_move_j_keeps_vla_two_arm_order_and_telemetry():
    from unittest.mock import Mock, call

    bus = Mock()
    drivers = {"left": bus.left, "right": bus.right}
    q = (0, 1, -2, 3, -4, 5)
    commands = {"left": ex.MoveJCommand(q, 31000), "right": ex.MoveJCommand(q, 70000)}
    traces = ex.publish_move_j(drivers, commands, speed_pct=62, effort=900, mit=True)
    assert bus.mock_calls == [
        call.left.ModeCtrl(1, 1, 62, 0xAD), call.right.ModeCtrl(1, 1, 62, 0xAD),
        call.left.JointCtrl(*q), call.right.JointCtrl(*q),
        call.left.GripperCtrl(31000, 900, 1, 0), call.right.GripperCtrl(70000, 900, 1, 0)]
    for side, row in traces.items():
        assert row["piper_jointctrl_units"] == list(q)
        assert row["piper_gripperctrl_units"] == commands[side].opening
        assert row["mode_ctrl_monotonic"] <= row["joint_ctrl_monotonic"] <= row["gripper_ctrl_monotonic"]


@pytest.mark.parametrize("abort_at", [1, 2, 3, None])
def test_rua_guards_every_send_and_registers_only_its_echoes(abort_at):
    import struct
    from unittest.mock import Mock, call
    from bimanual_vla.rua.piper_servo import publish_right

    bus = Mock()
    q = ex.joint_units(np.array([1, 2, -3, 4, -5, 6]) / ex.RAD_FACTOR)
    checks = 0

    def guard():
        nonlocal checks
        checks += 1
        if checks == abort_at:
            raise RuntimeError("stop")

    def send():
        publish_right(bus.driver, q, ex.jaw_units(.04135), 100, guard, bus.reader)

    if abort_at:
        with pytest.raises(RuntimeError, match="stop"):
            send()
    else:
        send()
    calls = [
        call.reader.expect(0x151, bytes([1, 1, 100, 0, 0, 0, 0, 0])),
        call.driver.ModeCtrl(1, 1, 100, 0),
        call.reader.expect(0x155, struct.pack(">ii", 1, 2)),
        call.reader.expect(0x156, struct.pack(">ii", -3, 4)),
        call.reader.expect(0x157, struct.pack(">ii", -5, 6)),
        call.driver.JointCtrl(*q),
        call.reader.expect(0x159, struct.pack(">iHBB", 41350, 200, 1, 0)),
        call.driver.GripperCtrl(41350, 200, 1, 0)]
    assert bus.mock_calls == calls[:{1: 0, 2: 2, 3: 6, None: 8}[abort_at]]


def test_path_clock_reaches_short_endpoint_without_motor_margin():
    from bimanual_vla.deployment.servo import RuckigJointPlanner, ServoConfig

    config = ServoConfig()
    planner = RuckigJointPlanner.path_clock(.0002, config)
    positions, speeds, accelerations = planner.sample_checked(round(planner.duration * config.hz))
    assert np.all(np.diff(positions[:, 0]) >= 0)
    assert positions[-1, 0] == pytest.approx(.0002)
    assert abs(speeds[-1, 0]) < 1e-9
    assert abs(accelerations[-1, 0]) < 1e-9
