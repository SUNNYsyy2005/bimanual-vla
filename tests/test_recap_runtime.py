import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from bimanual_vla.deployment.recap_runtime import RecapRuntime
from bimanual_vla.deployment.servo import ServoLoop


def test_full_open_float32_servo_command_is_valid_at_handoff(tmp_path):
    result, quest, calls, fresh = runtime(tmp_path)
    command = np.tile(np.r_[np.zeros(6), np.float32(.07)], 2)
    result.execution.servo_loop.last_published_command.return_value = command
    result.session.request("takeover")
    assert all(target[6] == 1. for target in result.targets.values())


@pytest.mark.parametrize("opening", [float('nan'), -.001, .071])
def test_invalid_servo_gripper_commands_block_handoff(tmp_path, opening):
    result, quest, calls, fresh = runtime(tmp_path)
    command = np.tile(np.r_[np.zeros(6), opening], 2)
    result.execution.servo_loop.last_published_command.return_value = command
    with pytest.raises(RuntimeError, match="invalid commanded gripper"):
        result.session.request("takeover")
    quest.engage.assert_not_called()


def runtime(tmp_path, *, safe=True):
    calls = []
    command = np.tile(np.r_[np.zeros(6), 0.], 2)
    servo = Mock(last_published_command=Mock(return_value=command))
    controller = SimpleNamespace(pipers={"left": object(), "right": object()},
        servo_loop=servo, robot_enabled={"left", "right"},
        discard_pending_actions=Mock(), close_ik_workers=Mock(),
        close_servo=Mock(side_effect=lambda: calls.append("policy_stopped") or safe))
    quest = Mock()
    quest.controller.status = "ready"
    quest.settle.side_effect = lambda targets: calls.append("measured_settled")
    quest.engage.side_effect = lambda targets: calls.append("human_engaged")
    args = SimpleNamespace(recap_quest_model_dir="model", recap_adb_serial="",
                           gripper_effort=1000, recap_control_dir=tmp_path, recap_session_id="s")
    fresh = SimpleNamespace(_filtered_gripper_opening={}, servo_loop=None)
    with patch("bimanual_vla.deployment.recap_runtime.RecapQuest", return_value=quest):
        result = RecapRuntime(controller, args, Mock(run_dir=tmp_path), Mock(), lambda: fresh,
                              vr_enabled=True)
    return result, quest, calls, fresh


@pytest.mark.parametrize("mit_mode", [False, True])
def test_vr_takeover_writer_follows_inference_mit_toggle(tmp_path, mit_mode):
    controller = SimpleNamespace(pipers={"left": object(), "right": object()}, servo_loop=None)
    args = SimpleNamespace(recap_quest_model_dir="model", recap_adb_serial="",
                           gripper_effort=1000, recap_control_dir=tmp_path, recap_session_id="s",
                           mit_mode=mit_mode)
    with patch("bimanual_vla.deployment.recap_runtime.RecapQuest") as factory:
        factory.return_value.controller.status = "ready"
        RecapRuntime(controller, args, Mock(run_dir=tmp_path), Mock(), lambda: None, vr_enabled=True)
    assert factory.call_args.kwargs["mit_mode"] is mit_mode


def test_handoff_orders_stop_settle_engage_and_keeps_commanded_grip(tmp_path):
    result, quest, calls, fresh = runtime(tmp_path)
    result.session.request("takeover")
    assert calls == ["policy_stopped", "measured_settled", "human_engaged"]
    assert result.targets["left"][6] == 0
    quest.stop.return_value = {"left": np.r_[np.zeros(6), 0.], "right": np.r_[np.zeros(6), .7]}
    previous = result.session.barrier
    result.session.request("resume")
    assert fresh.resume_gripper_targets == {"left": 0., "right": .7}
    assert fresh._filtered_gripper_opening == fresh.resume_gripper_targets
    assert not result.session.accepts_policy(previous)
    result.close()
    assert result.session.finished and result.session.outcome == "aborted"


def test_stop_failure_never_grants_human_writer(tmp_path):
    result, quest, calls, _ = runtime(tmp_path, safe=False)
    with pytest.raises(RuntimeError, match="stop safely"):
        result.session.request("takeover")
    quest.engage.assert_not_called()
    quest.settle.assert_not_called()
    assert result.session.owner == "hold" and result.session.error


def test_published_command_is_a_copy_not_mutable_servo_state():
    servo = ServoLoop.__new__(ServoLoop)
    servo._condition = threading.Condition()
    servo._last_sample = None
    assert servo.last_published_command() is None
    servo._last_sample = {"command_qpos": np.zeros(14)}
    servo.last_published_command()[:] = 7
    assert not servo._last_sample["command_qpos"].any()


def test_handoff_pose_is_not_resent_after_the_resumed_policy_moved(tmp_path):
    result, quest, calls, fresh = runtime(tmp_path)
    result.targets = {s: np.r_[np.zeros(6), 0.] for s in result.sides}
    result.execution = SimpleNamespace(servo_loop=None)
    result.hold_until_policy()  # bridge until the resumed policy publishes
    assert quest.hold.call_count == 1
    result.execution.servo_loop = Mock()
    result.hold_until_policy()  # policy servo running: handoff pose is stale
    result.execution.servo_loop = None  # e.g. reconnect closed the servo
    result.hold_until_policy()
    assert quest.hold.call_count == 1
    assert result.targets is None


def test_left_x_press_toggles_recap_ownership_on_edges(tmp_path):
    result, quest, calls, fresh = runtime(tmp_path)
    sample = SimpleNamespace(buttons={"X": True})
    quest.controller.reader.snapshot.side_effect = [sample, sample, SimpleNamespace(buttons={"X": False}),
                                                     SimpleNamespace(buttons={"X": True})]
    assert result._poll_button_command() == "takeover"
    # A held X is one request only.
    assert result._poll_button_command() is None
    assert result._poll_button_command() is None
    result.session.owner = "human"
    assert result._poll_button_command() == "resume"


def test_a_requires_release_after_connection_and_tracking_gap_and_beats_x(tmp_path):
    result, quest, _, _ = runtime(tmp_path)
    frames = [dict(A=True), dict(A=False), dict(A=True, X=True), dict(A=True),
              None, dict(A=True), dict(A=False), dict(A=True)]
    quest.controller.reader.snapshot.side_effect = [
        SimpleNamespace(buttons=buttons) if buttons is not None else None for buttons in frames]
    assert [result._poll_button_command() for _ in frames] == [
        None, None, "stop_and_label", None, None, None, None, "stop_and_label"]


@pytest.mark.parametrize("owner", ["policy", "human"])
def test_a_safely_stops_current_owner_and_waits_for_gui_label(tmp_path, owner):
    result, quest, calls, _ = runtime(tmp_path)
    result.session.owner = owner
    quest.controller.reader.snapshot.side_effect = [
        SimpleNamespace(buttons={"A": False}), SimpleNamespace(buttons={"A": True})]
    assert not result.poll(object())
    assert result.poll(object())
    assert result.session.finished and result.session.label_requested
    assert result.session.owner == "hold" and result.session.outcome == "unlabelled"
    if owner == "human":
        quest.stop.assert_called_once()
    else:
        assert calls == ["policy_stopped"]
    result.close()
    assert result.session.outcome == "unlabelled"  # close must not convert it to aborted
    quest.engage.assert_not_called()


def test_a_can_stop_before_first_policy_connection_and_preempts_pending_takeover(tmp_path):
    result, quest, _, _ = runtime(tmp_path)
    result.execution.servo_loop = None
    quest.controller.reader.snapshot.side_effect = [
        SimpleNamespace(buttons={"A": False}), SimpleNamespace(buttons={"A": True})]
    assert not result.poll(None)
    result.mailbox.poll = Mock(return_value="takeover")
    assert result.poll(None)
    assert result.session.label_requested
    quest.engage.assert_not_called()
    quest.settle.assert_not_called()


def test_a_stop_failure_keeps_fault_and_does_not_request_success_dialog(tmp_path):
    result, quest, _, _ = runtime(tmp_path, safe=False)
    result._a_ready = True
    quest.controller.reader.snapshot.return_value = SimpleNamespace(buttons={"A": True})
    with pytest.raises(RuntimeError, match="stop safely"):
        result.poll(object())
    assert result.session.error
    assert result.session.outcome == "aborted"
    assert not result.session.label_requested


def test_recap_hold_forwards_feedback_tolerance_through_send_wrapper():
    import numpy as np
    import pytest
    from unittest.mock import Mock, patch
    from bimanual_vla.deployment import recap_quest as rq
    limits = np.tile([-1., 1.], (6, 1))
    limits[1, 0] = 0
    arm = Mock()
    with patch.object(rq, 'QuestController') as factory, \
            patch.object(rq, 'effective_limits', return_value=limits):
        factory.return_value.solver_factory = Mock()
        quest = rq.RecapQuest({'right': arm}, 'model', 'serial')
    quest.hardware.read = Mock(return_value={})
    quest.hardware.check_ownership = Mock()
    held = np.r_[0., np.deg2rad(-1.928), np.zeros(4), .5]
    quest.hold({'right': held})  # measured hold from stop(): within tolerance
    assert arm.JointCtrl.call_args.args == (0, -1928, 0, 0, 0, 0)
    np.testing.assert_array_equal(quest.last_sent['right'], held)
    # A direct write without the tolerance stays strict.
    with pytest.raises(RuntimeError, match='J2='):
        quest.hardware.send('right', held)
