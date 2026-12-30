"""Offline right-arm verification. No real socket or motor connection."""
import json
import time
from unittest.mock import Mock

import numpy as np
import pytest

from tests.rua_fakes import mock_motion_feedback
from bimanual_vla.rua import client
from bimanual_vla.rua import right_arm as r


def observation():
    return r.Observation(("serial:test", "canFake", 42), time.monotonic(),
                         (0., .6, -.9, .2, .5, .1, .02), 3)


def call(name="gripper", **kwargs):
    args = {"arm": "right", **kwargs}
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.mark.parametrize("calls", [
    [], [call(opening=.25)] * 2, [call(arm="left", opening=.25)], [call(opening="0.25")],
    [call(opening=True)], [call(opening=float("nan"))], [call(opening=1)], [call(opening=-1)],
    [call("function=name", opening=.25)], [call("goto", by=[.004, .004, 0])],
    [call("goto", by=[.001, 0])], [call(opening=.25, extra=1)],
    [{"type": "function", "function": {"name": "gripper",
      "arguments": '{"arm":"left","arm":"right","opening":0.25}'}}],
])
def test_bad_tool_blocked(calls):
    with pytest.raises(ValueError):
        r.plan(observation(), calls)


def test_valid_ik():
    pytest.importorskip("piper_sdk")
    obs = observation()
    step = r.plan(obs, [call("goto", by=[0., 0., .002])])
    assert step.kind == "goto" and step.target[-1] == obs.q[-1]
    assert np.max(np.abs(np.subtract(step.target, obs.q))) <= r.MAX_ANGLE


def test_expired_or_changed_device(monkeypatch):
    obs = observation()
    monkeypatch.setattr(r, "binding", lambda: ("serial:test", "canFake", 43))
    with pytest.raises(RuntimeError, match="binding"):
        r.verify(obs)
    monkeypatch.setattr(r.time, "monotonic", lambda: obs.taken + 31)
    with pytest.raises(ValueError, match="expired"):
        r.plan(obs, [call(opening=.25)])


def test_right_request_separate_from_preview(monkeypatch):
    request = Mock(return_value={"choices": [{"message": {"tool_calls": [call(opening=.25)]}}]})
    monkeypatch.setattr(client, "request", request)
    args = ("url", "token", "model", "test", {"right": client.Image.new("RGB", (10, 10))})
    _, calls = client.preview(*args, right_opening=.22)
    assert calls == [call(opening=.25)]
    payload = request.call_args.args[-1]
    assert "full opening 70 mm" in payload["messages"][0]["content"]
    assert "0.071" in payload["tools"][1]["function"]["description"]
    schema = request.call_args.args[-1]["tools"][0]["function"]["parameters"]
    assert schema["properties"]["arm"]["enum"] == ["right"]
    assert "left" in client.TOOLS[0]["function"]["parameters"]["properties"]["arm"]["enum"]


@pytest.fixture
def hardware(monkeypatch):
    obs = observation()
    arm = Mock()
    arm.GetCanName.return_value = "canFake"
    arm._vla_joint_limits = r.NOMINAL_JOINT_LIMITS_RAD
    arm._vla_joint_speeds = np.ones(6)
    state = np.array(obs.q)
    commands = []

    def grip(raw, *_):
        state[6] = raw / r.GRIPPER_FACTOR
        commands.append(state.copy())

    def joints(*raw):
        state[:6] = np.asarray(raw) / r.RAD_FACTOR
        commands.append(state.copy())

    arm.GripperCtrl.side_effect = grip
    arm.JointCtrl.side_effect = joints
    stop = Mock()
    stop.wait.return_value = stop.is_set.return_value = False
    monkeypatch.setattr(r, "binding", lambda: obs.binding)
    monkeypatch.setattr(r, "tx_count", lambda _: obs.tx)
    monkeypatch.setattr(r, "feedback", lambda _: state.copy())
    monkeypatch.setattr(r, "competing_controller_processes", lambda: [])
    monkeypatch.setattr(r, "connect_piper", lambda _: arm)
    monkeypatch.setattr(r.socket, "if_nametoindex", lambda _: 42)
    return arm, stop, commands


@pytest.mark.parametrize("kind", ["gripper", "goto"])
def test_stream_one_actuator_only(hardware, kind):
    arm, stop, commands = hardware
    if kind == "goto":
        pytest.importorskip("piper_sdk")
    step = r.plan(observation(), [call(opening=.25) if kind == "gripper" else call("goto", by=[0, 0, .002])])
    r.execute(step, stop)
    np.testing.assert_allclose(commands[-1], step.target, atol=.00001)
    assert np.max(np.abs(np.diff(commands, axis=0))) < .001
    (arm.JointCtrl if kind == "gripper" else arm.GripperCtrl).assert_not_called()
    arm.EnableArm.assert_not_called()
    arm.DisconnectPort.assert_called_once()


def test_stop_consumes_one_step(hardware):
    arm, stop, commands = hardware
    stop.wait.side_effect = [False, True]
    with pytest.raises(RuntimeError, match="Stopped"):
        r.execute(r.plan(observation(), [call(opening=.25)]), stop)
    assert len(commands) == 1
    arm.DisconnectPort.assert_called_once()


def test_tracking_fault_stops_stream(hardware, monkeypatch):
    arm, stop, commands = hardware
    arm.GripperCtrl.side_effect = None
    with pytest.raises(RuntimeError, match="tracking"):
        r.execute(r.plan(observation(), [call(opening=.25)]), stop)
    arm.DisconnectPort.assert_called_once()


def test_right_gui_requires_confirmation(monkeypatch):
    import os
    if not os.environ.get("DISPLAY"):
        pytest.skip("Tk display needed")
    import tkinter as tk
    from bimanual_vla.rua import panel as ui

    root = tk.Tk()
    root.withdraw()
    try:
        panel = ui.RuaPanel(root, tk.Frame(root), lambda: ({}, 30), lambda: None)
        panel.sam_mode.set("Off")
        panel.model = "test"
        images = {"Overhead": client.Image.new("RGB", (10, 10))}
        panel.instruction.insert("end", "open")
        root.update()
        panel._show(images)
        panel.right_mode.set(True)
        panel._mode()
        assert not panel.images and panel.send.instate(["disabled"])
        run = Mock(return_value="mock step")
        monkeypatch.setattr(r, "execute", run)
        monkeypatch.setattr(r, "verify", lambda obs: None)
        monkeypatch.setattr(r, "capture", lambda *_: (images, observation()))
        monkeypatch.setattr(client, "preview", lambda *a, **kw: ("suggestion", [call(opening=.25)]))

        def wait():
            deadline = time.monotonic() + 3
            while panel.busy and time.monotonic() < deadline:
                root.update()
                time.sleep(.01)
            assert not panel.busy

        for allow in (False, True):
            panel._snapshot()
            wait()
            panel.send.invoke()
            wait()
            assert panel.pending and panel.send.instate(["disabled"])
            run.assert_not_called()
            monkeypatch.setattr(ui.messagebox, "askyesno", lambda *a, **kw: allow)
            panel.review.invoke()
            wait()
            assert not panel.pending
            panel._review()
        run.assert_called_once()
        panel.disarm()
        assert not panel.observation and not panel.images
    finally:
        root.destroy()


@pytest.mark.parametrize("key,byte,bad", [
    (0x2A1, 1, 1), (0x2A1, 7, 1), (0x261, 5, 0), (0x266, 5, 0x50), (0x2A8, 6, 0x41),
])
def test_can_fault_disallows_plan(monkeypatch, key, byte, bad):
    import struct
    from unittest.mock import MagicMock
    frames = {k: bytearray(8) for k in r.FRAME_IDS}
    frames[0x2A1][:4] = bytes([1, 0, 1, 0])
    for k in range(0x261, 0x267):
        frames[k][5] = 0x40
    frames[0x2A8][6] = 0x40
    frames[key][byte] = bad
    fake = MagicMock()
    fake.return_value.__enter__.return_value.recvmsg.side_effect = [
        (struct.pack("=IB3x8s", k, 8, data), [], 0, None) for k, data in frames.items()]
    monkeypatch.setattr(r.socket, "socket", fake)
    with pytest.raises(RuntimeError):
        r.feedback("fake")
    fake.return_value.__enter__.return_value.send.assert_not_called()


@pytest.mark.parametrize("flags,source", [(r.socket.MSG_DONTROUTE, "local host"), (0, "bus RX")])
def test_command_frames_still_stop_feedback(monkeypatch, flags, source):
    import struct
    from unittest.mock import MagicMock
    fake = MagicMock()
    reader = fake.return_value.__enter__.return_value
    reader.recvmsg.return_value = struct.pack("=IB3x8s", 0x157, 8, bytes(8)), [], flags, None
    monkeypatch.setattr(r.socket, "socket", fake)
    with pytest.raises(RuntimeError, match=f"0x157 on fake .*{source}"):
        r.feedback("fake")
    reader.send.assert_not_called()


def test_plan_optional_collision_check(monkeypatch):
    import time
    obs = r.Observation(("serial:fake", "canFake", 1), time.monotonic(), (0.0, 0.6, -0.9, 0.2, 0.5, 0.1, 0.02), 1)
    call = [{"type": "function", "function": {"name": "gripper", "arguments": {"arm": "right", "opening": 0.25}}}]
    called = []
    monkeypatch.setattr(r, "check_motion", lambda *a, **kw: called.append(a) or 0)
    step = r.plan(obs, call, collision_check=False)
    assert not called
    assert "Collision check disabled" in step.summary
    step_on = r.plan(obs, call, collision_check=True)
    assert len(called) == 1
    assert "Checked" in step_on.summary


def test_preflight_optional_collision_check(monkeypatch):
    import numpy as np
    from bimanual_vla.rua import piper_path, planning
    path = np.array([[0.0, 0.6, -0.9, 0.2, 0.5, 0.1, 0.02],
                     [0.0, 0.6, -0.9, 0.2, 0.5, 0.1, 0.022]])
    called = []
    monkeypatch.setattr(planning, "check_route", lambda *a, **kw: called.append(a))
    piper_path.preflight(path, None, lambda: None, collision_check=False)
    assert not called
    with pytest.raises(ValueError, match="Unsafe joint or gripper segment"):
        bad = np.array([[0.0, 0.6, -0.9, 0.2, 0.5, 0.1, 0.02],
                        [0.0, 0.6, -0.9, 0.2, 0.5, 0.1, 0.05]])
        piper_path.preflight(bad, None, lambda: None, collision_check=False)


def test_execute_route_optional_collision_check(monkeypatch):
    import threading
    import time
    from unittest.mock import MagicMock
    import numpy as np
    from bimanual_vla.rua import planning
    q0 = np.array([0.0, 0.6, -0.9, 0.2, 0.5, 0.1, 0.02])
    q1 = np.array([0.0, 0.6, -0.9, 0.2, 0.5, 0.1, 0.022])
    path = np.stack([q0, q1])
    obs = r.Observation(("serial:fake", "canFake", 1), time.monotonic(), tuple(q0), 1, scene=None)
    state = {"q": q0.copy()}
    driver = MagicMock()
    driver.GetCanName.return_value = "canFake"
    driver._vla_joint_limits = r.NOMINAL_JOINT_LIMITS_RAD.copy()
    driver.GripperCtrl.side_effect = lambda pos, *_: state.__setitem__("q", np.r_[q0[:6], pos / r.GRIPPER_FACTOR])
    monkeypatch.setattr(r, "competing_controller_processes", lambda: [])
    monkeypatch.setattr(r, "binding", lambda: obs.binding)
    monkeypatch.setattr(r, "tx_count", lambda name: obs.tx)
    mock_motion_feedback(monkeypatch)
    monkeypatch.setattr(r, "feedback", lambda name: state["q"].copy())
    monkeypatch.setattr(r, "connect_piper", lambda serial: driver)
    monkeypatch.setattr(r, "effective_speed", lambda *a, **kw: 0.04)
    monkeypatch.setattr(r.socket, "if_nametoindex", lambda name: 1)
    check_calls = []
    monkeypatch.setattr(planning, "check_route", lambda *a, **kw: check_calls.append(a))

    class Stop:
        def __init__(self):
            self.ev = threading.Event()
        def check(self):
            pass
        def wait(self, t):
            return False

    live = MagicMock()
    live.fresh.side_effect = AssertionError("live.fresh should not be called when collision_check=False")
    final = r.execute_route(obs, path, live, Stop(), collision_check=False)
    assert len(check_calls) == 1 and check_calls[0][1] is None
    assert np.allclose(final, q1, atol=1e-4)


@pytest.mark.parametrize("far_rows", [0, 17, 20])
def test_execute_route_enabled_runs_monitor_and_joins(monkeypatch, far_rows):
    import threading
    import time
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import numpy as np
    from bimanual_vla.rua import planning, rgbd

    q0 = np.array([0.0, 0.6, -0.9, 0.2, 0.5, 0.1, 0.02])
    q1 = np.array([0.0, 0.6, -0.9, 0.2, 0.5, 0.1, 0.022])
    path = np.stack([q0, q1])

    def make_views():
        y, x = np.mgrid[:20, :20]
        pts = np.stack(((x - 10) / 100, (y - 10) / 100, np.full(x.shape, .5)), axis=-1)
        frames = {k: SimpleNamespace(color_rgb=np.zeros((20, 20, 3), np.uint8),
                                     points_xyz_m=pts.copy(), intrinsics=(100., 100., 10., 10.),
                                     timestamp_s=time.monotonic()) for k in rgbd.LABELS.values()}
        return rgbd.Views(frames, {k: np.eye(4) for k in frames})

    obs = r.Observation(("serial:fake", "canFake", 1), time.monotonic(), tuple(q0), 1, scene=make_views())
    state = {"q": q0.copy()}
    driver = MagicMock()
    driver.GetCanName.return_value = "canFake"
    driver._vla_joint_limits = r.NOMINAL_JOINT_LIMITS_RAD.copy()
    driver.GripperCtrl.side_effect = lambda pos, *_: state.__setitem__("q", np.r_[q0[:6], pos / r.GRIPPER_FACTOR])
    monkeypatch.setattr(r, "competing_controller_processes", lambda: [])
    monkeypatch.setattr(r, "binding", lambda: obs.binding)
    monkeypatch.setattr(r, "tx_count", lambda name: obs.tx)
    mock_motion_feedback(monkeypatch)
    monkeypatch.setattr(r, "feedback", lambda name: state["q"].copy())
    monkeypatch.setattr(r, "connect_piper", lambda serial: driver)
    monkeypatch.setattr(r, "effective_speed", lambda *a, **kw: 0.04)
    monkeypatch.setattr(r.socket, "if_nametoindex", lambda name: 1)

    check_calls = []
    monkeypatch.setattr(planning, "check_route", lambda *a, **kw: check_calls.append(a))

    class Stop:
        def check(self):
            pass
        def wait(self, t):
            return False

    live = MagicMock()
    def monitored_views():
        views = make_views()
        views.frames["Right wrist"].points_xyz_m[:far_rows, :, 2] = 3.
        return views
    live.fresh.side_effect = monitored_views
    monkeypatch.setattr(rgbd.Views, "bind_wrist", lambda *a, **kw: None)
    threads_before = threading.active_count()
    if far_rows == 20:
        with pytest.raises(RuntimeError, match="Right wrist: insufficient depth"):
            r.execute_route(obs, path, live, Stop(), collision_check=True)
        driver.GripperCtrl.assert_not_called()
        driver.JointCtrl.assert_not_called()
        return
    final = r.execute_route(obs, path, live, Stop(), collision_check=True)
    assert len(check_calls) >= 2  # preflight + at least one monitor iteration
    assert live.fresh.called
    assert np.allclose(final, q1, atol=1e-4)
    assert threading.active_count() <= threads_before


@pytest.mark.parametrize("partial", [False, True])
def test_feedback_timeout_identifies_bus_and_missing_frames(monkeypatch, partial):
    import struct
    from unittest.mock import MagicMock
    fake = MagicMock()
    reader = fake.return_value.__enter__.return_value
    packets = [(struct.pack("=IB3x8s", 0x2A1, 8, bytes(8)), [], 0, None)] if partial else []
    reader.recvmsg.side_effect = packets + [r.socket.timeout("timed out")]
    monkeypatch.setattr(r.socket, "socket", fake)
    record = MagicMock()
    monkeypatch.setattr(r.motion_log, "record", record)
    with pytest.raises(RuntimeError, match="CAN feedback timed out on canFake") as error:
        r.feedback("canFake")
    assert ("Missing" if partial else "No CAN traffic") in str(error.value)
    missing = [f"0x{k:03X}" for k in sorted(r.FRAME_IDS) if not partial or k != 0x2A1]
    record.assert_called_once_with("feedback_timeout", interface="canFake",
                                   packets=int(partial), missing=missing)
    reader.send.assert_not_called()
