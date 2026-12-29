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


@pytest.mark.parametrize("cause", ["joint", "linear", "rotation", "status", "gap", "duplicate"])
def test_endpoint_dwell_restarts_on_motion_or_stale_feedback(cause):
    check = EndpointDwell()
    q = np.zeros(7)
    tcp = np.eye(4)
    for i in range(20):
        assert not check.update(i * .01, q, tcp, 0)
    if cause == "joint":
        q[0] = .0002
    if cause == "linear":
        tcp[0, 3] = .00003
    if cause == "rotation":
        tcp[:3, :3] = Rotation.from_rotvec([0., .0003, 0.]).as_matrix()
    now = {"gap": .28, "duplicate": .19}.get(cause, .20)
    assert not check.update(now, q, tcp, int(cause == "status"))
    for i in range(1, 21):
        assert not check.update(now + i * .01, q, tcp, 0)
    assert check.update(now + .22, q, tcp, 0)


def test_dual_arm_anchor_keeps_each_opening_and_copies_joints():
    q = np.arange(12, dtype=float) / 100
    anchor = ex.measured_anchor(q, [.015, .026])
    q[:] = 0
    assert anchor[[5, 6, 12, 13]].tolist() == [.05, .015, .11, .026]
    with pytest.raises(ValueError):
        ex.measured_anchor(q, [.015])
