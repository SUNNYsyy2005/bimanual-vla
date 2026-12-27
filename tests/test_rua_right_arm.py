"""Offline right-arm verification. No real socket or motor connection."""
import json
import time
from unittest.mock import Mock

import numpy as np
import pytest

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
    fake.return_value.__enter__.return_value.recv.side_effect = [
        struct.pack("=IB3x8s", k, 8, data) for k, data in frames.items()]
    monkeypatch.setattr(r.socket, "socket", fake)
    with pytest.raises(RuntimeError):
        r.feedback("fake")
    fake.return_value.__enter__.return_value.send.assert_not_called()
