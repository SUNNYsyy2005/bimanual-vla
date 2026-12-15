"""Idle inference-page teleoperation, using no ADB, CAN or motor commands."""
import io
import queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from bimanual_vla.collection.gui import CollectorGUI
from bimanual_vla.collection.quest.control import MEASURED_LIMIT_TOLERANCE_RAD
from bimanual_vla.deployment.idle_quest import IdleButtons, IdleQuestHardware, IdleQuestSession


def sample(sequence, **buttons):
    return SimpleNamespace(source_time=sequence, poses={"l": np.eye(4), "r": np.eye(4)},
                           buttons={"A": False, "B": False, "Y": False, **buttons})


def test_engaged_reports_only_sides_holding_y_or_b():
    from types import SimpleNamespace
    from bimanual_vla.deployment.idle_quest import IdleQuestSession
    session = IdleQuestSession(arms={"left": "can0", "right": "can1"}, cameras={},
                               arm_mode="dual", arm_side="right", model_dir="unused", serial="")
    assert session.engaged() is False  # no controller yet
    clutches = {"left": SimpleNamespace(active=False), "right": SimpleNamespace(active=False)}
    session.controller = SimpleNamespace(clutches=clutches)
    assert session.engaged() is False  # standby: panel may take hardware
    clutches["right"].active = True
    assert session.engaged() is True
    clutches["right"].active = False
    assert session.engaged() is False


def test_idle_a_requires_release_and_never_uses_collection_x_shortcut():
    keys = IdleButtons()
    assert keys.update(sample(1, A=True)) == []  # held during connection
    assert keys.update(sample(2, X=True)) == []
    assert keys.update(sample(3, A=True)) == ["return_saved_home"]
    assert keys.update(sample(3, A=True)) == []  # same snapshot
    assert keys.update(sample(4, A=True)) == []  # long press
    keys.update(None)
    assert keys.update(sample(5, A=True)) == []  # tracking loss disarms
    assert keys.update(sample(6)) == []
    assert keys.update(sample(7, A=True, B=True)) == ["return_saved_home"]  # same as GUI home button
    assert keys.update(sample(8, A=True)) == []  # release A again
    keys.update(sample(9))
    assert keys.update(sample(10, A=True)) == ["return_saved_home"]


def test_enable_only_adopts_the_arm_whose_clutch_was_pressed():
    hw = IdleQuestHardware({"left": Mock(), "right": Mock()})
    measured = {"left": np.zeros(7), "right": np.zeros(7)}
    hw.read = Mock(return_value=measured)
    hw.prepare_for_reset = Mock(return_value=measured)
    hw.send = Mock()
    hw.enable("right", measured["right"])
    hw.prepare_for_reset.assert_called_once_with(measured, speed_pct=80, sides=("right",))
    hw.send.assert_called_once_with("right", measured["right"],
                                    tolerance=MEASURED_LIMIT_TOLERANCE_RAD)
    assert not hw.arms["left"].mock_calls


def make_session(**kwargs):
    return IdleQuestSession(arms={"left": "can0", "right": "can1"}, cameras={},
                            arm_mode="bimanual", arm_side="both", model_dir="model", serial="quest",
                            **kwargs)


@pytest.mark.parametrize("mit_mode", [False, True])
def test_session_passes_inference_mit_toggle_to_vr_writer(mit_mode):
    controller = Mock()
    session = make_session(mit_mode=mit_mode)
    with patch("bimanual_vla.deployment.idle_quest.check_devices", return_value=None), \
            patch("bimanual_vla.deployment.client.connect_piper", side_effect=[Mock(), Mock()]), \
            patch("bimanual_vla.deployment.idle_quest.QuestController",
                  return_value=controller) as factory:
        session.start()
    hardware = factory.call_args.kwargs["hardware"]
    assert isinstance(hardware, IdleQuestHardware)
    assert hardware.mit_mode is mit_mode
    assert hardware.mit_mode_byte == (0xAD if mit_mode else 0x00)
    session.close()


def test_session_starts_without_collection_recording_and_releases_writer_before_ports():
    events = []
    arms = [Mock(), Mock()]
    for index, arm in enumerate(arms):
        arm.DisconnectPort.side_effect = lambda index=index: events.append(f"disconnect{index}")
    controller = Mock()
    controller.close.side_effect = lambda: events.append("writer_closed")
    session = make_session()
    with patch("bimanual_vla.deployment.idle_quest.check_devices", return_value=None), \
            patch("bimanual_vla.deployment.client.connect_piper", side_effect=arms), \
            patch("bimanual_vla.deployment.idle_quest.QuestController", return_value=controller):
        session.start()
    assert isinstance(controller.collection_buttons, IdleButtons)
    controller.enable_collection_actions.assert_not_called()
    controller.begin_episode.assert_not_called()
    for arm in arms:
        arm.EnablePiper.assert_not_called()
        arm.JointCtrl.assert_not_called()
    session.close()
    assert events == ["writer_closed", "disconnect0", "disconnect1"]
    assert session.arms == {}


def test_partial_start_failure_is_cleaned_and_duplicate_can_is_rejected_before_open():
    session = make_session()
    arm = Mock()
    with patch("bimanual_vla.deployment.idle_quest.check_devices", return_value=None), \
            patch("bimanual_vla.deployment.client.connect_piper",
                  side_effect=[arm, RuntimeError("right feedback missing")]):
        with pytest.raises(RuntimeError, match="feedback missing"):
            session.start()
    session.close()
    arm.DisconnectPort.assert_called_once()
    session = make_session()
    session.request["arms"] = {"left": "can0", "right": "can0"}
    with patch("bimanual_vla.deployment.client.connect_piper") as connect:
        with pytest.raises(ValueError, match="same interface"):
            session.start()
        connect.assert_not_called()


def test_writer_close_failure_keeps_can_handles_and_prevents_inference_launch():
    session = make_session()
    arm = Mock()
    session.arms = {"left": arm}
    session.controller = Mock()
    session.controller.clutches = {"left": SimpleNamespace(active=False)}  # standby: Y/B released
    session.controller.close.side_effect = RuntimeError("writer did not stop")
    ui = SimpleNamespace(_idle_quest=session, _idle_quest_connecting=False,
                         _idle_quest_wanted=True, recap_status_var=Mock(),
                         inference_return_only=True)
    ui._stop_idle_quest = lambda: CollectorGUI._stop_idle_quest(ui)
    with patch("bimanual_vla.collection.gui.messagebox.showerror") as error, \
            patch("bimanual_vla.collection.gui.subprocess.Popen") as launch:
        CollectorGUI._launch_inference_process(ui, ["client"], "policy")
    launch.assert_not_called()
    arm.DisconnectPort.assert_not_called()
    assert ui._idle_quest is session
    assert not ui._idle_quest_wanted
    assert not ui.inference_return_only
    error.assert_called_once()


def test_inference_spawn_happens_only_after_idle_session_is_closed():
    events = []
    ui = SimpleNamespace(
        _idle_quest=Mock(**{"engaged.return_value": False}), _idle_quest_connecting=False,
        inference_log_widget=None, _append_inference_log=Mock(),
        inference_status_var=Mock(), inference_pid_var=Mock(), messages=queue.Queue(),
        _set_connection_config_enabled=Mock(), _update_mode_controls=Mock())
    ui._stop_idle_quest = lambda: events.append("idle_closed") or True
    process = Mock(pid=7, stdout=io.StringIO(""))
    process.wait.return_value = 0
    def launch(*args, **kwargs):
        events.append("spawn")
        return process
    with patch("bimanual_vla.collection.gui.subprocess.Popen", side_effect=launch):
        CollectorGUI._launch_inference_process(ui, ["client"], "policy")
        ui.inference_process_thread.join(timeout=2)
    assert events == ["idle_closed", "spawn"]


def test_inference_launch_is_refused_while_y_or_b_is_held():
    session = Mock(**{"engaged.return_value": True})
    ui = SimpleNamespace(_idle_quest=session, _idle_quest_connecting=False,
                         _idle_quest_wanted=True, recap_status_var=Mock(),
                         inference_return_only=True, _stop_idle_quest=Mock())
    with patch("bimanual_vla.collection.gui.messagebox.showwarning") as warning, \
            patch("bimanual_vla.collection.gui.subprocess.Popen") as launch:
        CollectorGUI._launch_inference_process(ui, ["client"], "policy")
    launch.assert_not_called()
    ui._stop_idle_quest.assert_not_called()  # VR keeps the arm it is moving
    warning.assert_called_once()
    assert ui._idle_quest is session and ui._idle_quest_wanted
    assert not ui.inference_return_only


def test_standby_release_keeps_reconnect_wish_and_resume_schedules_it():
    ui = SimpleNamespace(_idle_quest=Mock(**{"engaged.return_value": False}),
                         _idle_quest_connecting=False, _idle_quest_wanted=True,
                         recap_status_var=Mock(), root=Mock(), _start_idle_quest=Mock())
    def stop():
        ui._idle_quest = None
        ui._idle_quest_wanted = False  # a real stop may clear it; release restores it
        return True
    ui._stop_idle_quest = stop
    assert CollectorGUI._release_idle_quest_for(ui, "Activate CAN") is True
    assert ui._idle_quest is None and ui._idle_quest_wanted
    CollectorGUI._resume_idle_quest(ui)
    ui.root.after.assert_called_once_with(250, ui._start_idle_quest)


def test_unknown_clutch_state_is_treated_as_vr_owning_the_arm():
    session = Mock()
    session.engaged.side_effect = RuntimeError("controller gone")
    ui = SimpleNamespace(_idle_quest=session, _idle_quest_connecting=False, _idle_quest_fault=None)
    assert CollectorGUI._idle_quest_engaged(ui) is True
    assert CollectorGUI._idle_quest_locks_panel(ui) is True
    ui._idle_quest = None
    assert CollectorGUI._idle_quest_locks_panel(ui) is False


def test_idle_a_calls_the_existing_home_button_action_once():
    controller = Mock(ui_actions=queue.Queue())
    controller.ui_actions.put("return_saved_home")
    session = Mock(controller=controller)
    session.engaged.return_value = False  # standby
    ui = SimpleNamespace(_idle_quest=session,
                         _idle_quest_connecting=False, _idle_quest_fault=None,
                         recap_buttons={}, _set_recap_device_status=Mock(),
                         recap_status_var=Mock(), return_inference_to_initial=Mock(),
                         _set_connection_config_enabled=Mock(), _update_mode_controls=Mock())
    CollectorGUI._poll_idle_quest(ui)
    CollectorGUI._poll_idle_quest(ui)
    ui.return_inference_to_initial.assert_called_once_with()
    # The panel refreshes only when the Y/B state changes, not on every poll.
    ui._update_mode_controls.assert_called_once_with()


@pytest.mark.parametrize("code,restore", [(0, True), (2, False)])
def test_restore_idle_vr_only_after_normal_inference_or_home_completion(code, restore):
    ui = SimpleNamespace(
        inference_process=None, inference_restart_requested=False,
        inference_return_after_stop=False, inference_return_only=True,
        inference_pid_var=Mock(), inference_manual_trigger_path=None,
        inference_status_var=Mock(), _set_connection_config_enabled=Mock(),
        _update_mode_controls=Mock(), root=Mock(), _idle_quest_wanted=True,
        _start_idle_quest=Mock(), inference_pause_button=None, recap_status_var=Mock())
    CollectorGUI._finish_inference(ui, code, True)
    if restore:
        ui.root.after.assert_called_once_with(250, ui._start_idle_quest)
    else:
        ui.root.after.assert_not_called()
        assert not ui._idle_quest_wanted
        ui.recap_status_var.set.assert_any_call(
            "Inference failed; idle VR not reconnected — click Connect VR")


def test_return_then_restart_does_not_restore_an_idle_writer_between_processes():
    ui = SimpleNamespace(
        inference_process=None, inference_restart_requested=True,
        inference_return_after_stop=True, inference_return_only=False,
        inference_pid_var=Mock(), inference_manual_trigger_path=None,
        inference_status_var=Mock(), _set_connection_config_enabled=Mock(),
        _update_mode_controls=Mock(), root=Mock(), _idle_quest_wanted=True,
        _start_idle_quest=Mock(), return_inference_to_initial=Mock(), start_inference=Mock(),
        inference_pause_button=None)
    CollectorGUI._finish_inference(ui, 0, True)
    ui.root.after.assert_called_once_with(250, ui.return_inference_to_initial)


# --- Panel actions release standby idle VR and hand it back afterwards ---
import pytest  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import Mock, patch  # noqa: E402

from bimanual_vla.collection.gui import CollectorGUI  # noqa: E402


def _idle_vr_ui(*, engaged=False, connecting=False, stop_ok=True):
    session = Mock()
    session.engaged.return_value = engaged
    ui = SimpleNamespace(_idle_quest=session, _idle_quest_connecting=connecting, _idle_quest_fault=None,
                         _idle_quest_wanted=True, recap_status_var=Mock(), root=Mock(),
                         _start_idle_quest=Mock())

    def stop():
        if not stop_ok:
            return False
        # Mirrors the real stop: writer gone and the wish cleared.
        ui._idle_quest = None
        ui._idle_quest_wanted = False
        return True

    ui._stop_idle_quest = Mock(side_effect=stop)
    return ui


def test_standby_idle_vr_is_released_but_keeps_the_reconnect_wish():
    ui = _idle_vr_ui()
    assert CollectorGUI._idle_quest_release_refusal(ui) is None
    ui._stop_idle_quest.assert_called_once_with()
    assert ui._idle_quest is None and ui._idle_quest_wanted is True


def test_held_clutch_or_connecting_refuses_without_stopping_the_writer():
    for ui, word in ((_idle_vr_ui(engaged=True), "Y/B"), (_idle_vr_ui(connecting=True), "Wait")):
        reason, reported = CollectorGUI._idle_quest_release_refusal(ui)
        assert word in reason and reported is False
        ui._stop_idle_quest.assert_not_called()


def test_failed_stop_is_not_reported_twice():
    assert CollectorGUI._idle_quest_release_refusal(_idle_vr_ui(stop_ok=False))[1] is True
    with patch("bimanual_vla.collection.gui.messagebox") as box:
        assert CollectorGUI._release_idle_quest_for(_idle_vr_ui(stop_ok=False), "Device settings") is False
    box.showwarning.assert_not_called()


def test_hardware_dialog_hold_resumes_only_after_the_last_dialog_closes():
    ui = SimpleNamespace(_idle_quest_wanted=True, root=Mock(), _start_idle_quest=Mock())
    settings, wizard = Mock(), Mock()
    CollectorGUI._hold_idle_quest_for_dialog(ui, settings)
    CollectorGUI._hold_idle_quest_for_dialog(ui, wizard)
    on_settings = settings.bind.call_args.args[1]
    on_wizard = wizard.bind.call_args.args[1]
    on_settings(SimpleNamespace(widget=Mock()))  # child widget destroyed
    on_settings(SimpleNamespace(widget=settings))
    ui.root.after.assert_not_called()
    on_wizard(SimpleNamespace(widget=wizard))
    ui.root.after.assert_called_once_with(250, ui._start_idle_quest)


def test_start_idle_quest_waits_while_a_hardware_dialog_is_open():
    ui = SimpleNamespace(_idle_quest_wanted=True, _idle_quest=None, _idle_quest_connecting=False,
                         _inference_running=Mock(return_value=False), app_mode="inference", piper=None,
                         recording=False, _replay_running=Mock(return_value=False),
                         _can_activation_running=Mock(return_value=False), _idle_quest_holds={Mock()},
                         recap_status_var=Mock())
    CollectorGUI._start_idle_quest(ui)
    assert ui._idle_quest is None and ui._idle_quest_wanted is True
    assert "waiting" in ui.recap_status_var.set.call_args.args[0]


@pytest.mark.parametrize("outcome, resumed", [("completed", True), ("stopped", False), ("failed", False)])
def test_only_a_completed_replay_hands_the_arms_back_to_idle_vr(outcome, resumed):
    ui = SimpleNamespace(_idle_quest_wanted=True, root=Mock(), _start_idle_quest=Mock(), recap_status_var=Mock(),
                         piper=None, replay_dialog=SimpleNamespace(outcome=outcome),
                         _set_connection_config_enabled=Mock(), _update_mode_controls=Mock())
    CollectorGUI._replay_activity_changed(ui, True)
    ui.root.after.assert_not_called()
    CollectorGUI._replay_activity_changed(ui, False)
    assert ui.root.after.called is resumed
    assert ui._idle_quest_wanted is resumed


@pytest.mark.parametrize("success", [True, False])
def test_can_activation_reconnects_idle_vr_only_on_success(success):
    ui = Mock()
    ui._idle_quest_wanted = True
    payload = {"can0": {"bitrate": 1000000, "bus_info": "usb"}} if success else "ip link failed"
    with patch("bimanual_vla.collection.gui.messagebox"):
        CollectorGUI._finish_can_activation(ui, success, payload)
    assert ui.root.after.called is success
    assert ui._idle_quest_wanted is success


def test_camera_swap_releases_standby_vr_and_always_resumes_it():
    ui = _idle_vr_ui()
    ui.arm_mode = "not-bimanual"
    ui.swap_wrist_cameras_var = Mock()
    CollectorGUI.swap_camera_roles(ui)
    ui._stop_idle_quest.assert_called_once_with()
    ui.root.after.assert_called_once_with(250, ui._start_idle_quest)


def test_camera_swap_with_held_clutch_restores_the_checkbox():
    ui = _idle_vr_ui(engaged=True)
    ui.swap_wrist_cameras_var = Mock()
    ui.swap_wrist_cameras_var.get.return_value = True
    with patch("bimanual_vla.collection.gui.messagebox") as box:
        CollectorGUI.swap_camera_roles(ui)
    ui.swap_wrist_cameras_var.set.assert_called_once_with(False)
    box.showwarning.assert_called_once()
    ui._stop_idle_quest.assert_not_called()


def test_disconnecting_collection_devices_hands_the_arms_back_to_idle_vr():
    ui = Mock(recording=False)
    ui._replay_running.return_value = False
    ui._can_activation_running.return_value = False
    ui._idle_quest_wanted = True
    CollectorGUI.disconnect(ui)
    ui._cleanup_devices.assert_called_once_with()
    ui.root.after.assert_called_once_with(250, ui._start_idle_quest)


@pytest.mark.parametrize('degrees, accepted', [(-1.928, True), (-5., False)])
def test_idle_enable_holds_measured_pose_only_within_feedback_tolerance(degrees, accepted):
    from bimanual_vla.collection.quest.control import InvalidCommand
    arm = Mock()
    hw = IdleQuestHardware({'left': Mock(), 'right': arm})
    limits = np.tile([-1., 1.], (6, 1))
    limits[1, 0] = 0
    hw.limits = {'left': limits.copy(), 'right': limits}
    measured = {'left': np.zeros(7), 'right': np.r_[0., np.deg2rad(degrees), np.zeros(4), .5]}
    hw.read = Mock(return_value=measured)
    hw.prepare_for_reset = Mock(return_value=measured)
    hw.check_ownership = Mock()
    if accepted:
        hw.enable('right', measured['right'])
        assert arm.JointCtrl.call_args.args == (0, round(degrees * 1000), 0, 0, 0, 0)
    else:
        with pytest.raises(InvalidCommand, match='J2=-5.000000000.*feedback tolerance'):
            hw.enable('right', measured['right'])
        arm.JointCtrl.assert_not_called()
