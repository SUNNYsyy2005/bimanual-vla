"""Offline tests with synthetic RGB-D, simulated feedback and no motor transport."""
from types import SimpleNamespace
import time
from unittest.mock import Mock

import numpy as np
import pytest

from bimanual_vla.rua import autonomy as auto, client, rgbd, right_arm as arm

IDENTITY = ("serial:fake", "canFake", 42)
DONE = {"type": "function", "function": {"name": "finish", "arguments": {"evidence": "bowl on plate"}}}
GRIP = {"type": "function", "function": {"name": "gripper", "arguments": {"arm": "right", "opening": .25}}}


def scene():
    frames = {k: SimpleNamespace(color_rgb=np.zeros((100, 100, 3), np.uint8),
                                 points_xyz_m=np.full((100, 100, 3), .5)) for k in rgbd.LABELS.values()}
    return rgbd.Views(frames, {k: np.eye(4) for k in frames})


@pytest.fixture
def sim(monkeypatch):
    state = SimpleNamespace(q=(0., .6, -.9, .2, .5, .1, .02), tx=3, stop=auto.RunGuard(),
                            live=Mock(), sam=Mock(), report=Mock(), preview=Mock(), scene=scene)
    def capture(*args, **kwargs):
        v = state.scene()
        return v, arm.Observation(IDENTITY, time.monotonic(), state.q, state.tx, v)

    def execute(step, stop):
        assert not stop.is_set()
        state.q = step.target
        state.tx += 1
        return "Feedback OK"

    state.execute = Mock(side_effect=execute)
    monkeypatch.setattr(arm, "capture", capture)
    monkeypatch.setattr(arm, "verify", lambda obs: None)
    monkeypatch.setattr(arm, "tx_count", lambda _: state.tx)
    monkeypatch.setattr(arm, "check_motion", Mock(return_value=10))
    monkeypatch.setattr(arm, "execute", state.execute)
    monkeypatch.setattr(client, "preview", state.preview)
    monkeypatch.setattr(client, "extract_targets", lambda *args: [client.Target("bowl")])
    monkeypatch.setattr(auto.segmentation, "locate", lambda *args: SimpleNamespace(
        issues=[], hint="bowl", overlay=None, bounds=((12, 20, 32, 40),)))
    state.run = lambda: auto.run_segmented(("url", "token", "model", "task"), state.live, IDENTITY,
                                  state.sam, state.stop, state.report)
    return state


def test_wrist_distant_pixels_excluded_only_from_capture_coverage(sim):
    views = scene()
    wrist = views.frames["Right wrist"].points_xyz_m
    wrist[:80, :, 2] = 2.0
    wrist[80:95] = 0
    sim.scene = lambda: views
    obs = auto.capture(sim.live, IDENTITY)
    assert len(obs.scene.cloud("Right wrist")) == 500
    with pytest.raises(ValueError, match="insufficient aligned depth"):
        views.measure("Right wrist", np.ones((100, 100), bool))
    wrist[95, 0] = 0
    with pytest.raises(ValueError, match="499/2000"):
        auto.capture(sim.live, IDENTITY)


@pytest.mark.parametrize("label,z", [
    ("Right wrist", 3.), ("Right wrist", np.inf), ("Right wrist", np.nan),
    ("Right wrist", 0.), ("Right wrist", .04), ("Overhead", 3.),
])
def test_depth_rejects_missing_or_unusable_samples(sim, label, z):
    views = scene()
    points = views.frames[label].points_xyz_m
    points[..., 2] = z
    sim.scene = lambda: views
    with pytest.raises(ValueError, match=label + ": insufficient depth"):
        auto.capture(sim.live, IDENTITY)
    points[:10, :, 2] = .5
    if label == "Right wrist" and z == 3.:
        points[..., 2] = z
        points[0, :29, 2] = .5
    with pytest.raises(ValueError, match=label + ": insufficient depth"):
        auto.capture(sim.live, IDENTITY)


def test_verified_feedback_and_double_finish(sim):
    sim.preview.side_effect = [("", [GRIP]), ("", [DONE]), ("", [DONE])]
    assert "1 verified" in sim.run()
    sim.execute.assert_called_once()
    assert "verified execution" in sim.preview.call_args_list[1].kwargs["context"]
    assert sim.preview.call_args.kwargs["task_guard"] is sim.stop


@pytest.mark.parametrize("calls", [None, [GRIP, GRIP], [{"type": "function", "function": {}}]])
def test_no_motion_for_prose_or_invalid_tool(sim, calls):
    sim.preview.return_value = ("<plan>repeat</plan>", calls)
    with pytest.raises(ValueError):
        sim.run()
    sim.execute.assert_not_called()


def test_stop_during_model_request(sim):
    def delayed(*args, **options):
        sim.stop.set()
        return "", [GRIP]
    sim.preview.side_effect = delayed
    with pytest.raises(RuntimeError, match="stop"):
        sim.run()
    sim.execute.assert_not_called()


def test_disagreeing_finish_never_moves(sim):
    sim.preview.side_effect = [("", [DONE]), ("", [GRIP])]
    with pytest.raises(RuntimeError, match="not confirmed"):
        sim.run()
    sim.execute.assert_not_called()


@pytest.mark.parametrize("fault", ["calibration", "depth", "changed", "can", "stalled"])
def test_blocked(sim, fault):
    changed = scene()
    if fault == "calibration":
        changed.matrices.pop("Right wrist")
    elif fault == "depth":
        changed.frames["Overhead"].points_xyz_m[:] = 0
    elif fault == "changed":
        changed.frames["Overhead"].color_rgb[:30, :30] = 255
    elif fault == "stalled":
        sim.stop.last_poll -= 2
    def predict(*args, **kwargs):
        if fault == "can":
            sim.tx += 1
        return "", [GRIP]
    sim.scene = Mock(side_effect=[scene(), changed])
    sim.preview.side_effect = predict
    with pytest.raises((ValueError, RuntimeError)):
        sim.run()
    sim.execute.assert_not_called()


def test_frozen_feedback(sim):
    sim.preview.return_value = "", [GRIP]
    sim.execute.side_effect = lambda *_: "done"
    with pytest.raises(RuntimeError, match="tracking error"):
        sim.run()
    sim.execute.assert_called_once()


def test_task_limit(sim, monkeypatch):
    monkeypatch.setattr(auto, "MAX_STEPS", 1)
    sim.preview.return_value = "", [GRIP]
    with pytest.raises(RuntimeError, match="Step limit"):
        sim.run()
    sim.execute.assert_called_once()


def test_multiple_steps(sim):
    second = {"type": "function", "function": {"name": "gripper",
              "arguments": {"arm": "right", "opening": .29}}}
    sim.preview.side_effect = [("", [GRIP]), ("", [second]), ("", [DONE]), ("", [DONE])]
    assert "2 verified" in sim.run()
    assert sim.execute.call_count == 2
    assert sim.preview.call_args_list[2].kwargs["right_opening"] == pytest.approx(.29)


def test_oscillation(sim):
    back = {"type": "function", "function": {"name": "gripper",
            "arguments": {"arm": "right", "opening": .02 / arm.GRIPPER_MAX_M}}}
    sim.preview.side_effect = [("", [x]) for x in [GRIP, back, GRIP, back]]
    with pytest.raises(RuntimeError, match="oscillation"):
        sim.run()
    assert sim.execute.call_count == 4


def test_autonomous_gui(sim, monkeypatch):
    import os
    import tkinter as tk
    from bimanual_vla.rua import panel as ui
    if not os.environ.get("DISPLAY"):
        pytest.skip("Tk display needed")
    root = tk.Tk()
    root.withdraw()
    try:
        panel = ui.RuaPanel(root, tk.Frame(root), lambda: ({}, 30), lambda: None)
        panel.model = "test"
        panel.instruction.insert("end", "place bowl")
        root.update()
        panel._refresh()
        assert panel.autorun.instate(["disabled"])
        live = Mock(spec=rgbd.Stream)
        live.arm, live.wrist = IDENTITY[0], np.eye(4)
        panel.live = live
        panel._refresh()
        assert not panel.autorun.instate(["disabled"])
        monkeypatch.setattr(arm, "binding", lambda: IDENTITY)
        from bimanual_vla.rua import planning
        prepared = Mock()
        monkeypatch.setattr(planning, "robot", prepared)
        confirm = Mock(side_effect=[False, True])
        monkeypatch.setattr(ui.messagebox, "askyesno", confirm)
        def run(args, stream, identity, sam, event, report, *, collision_check):
            assert collision_check
            event.last_error = "Model Python · turn 2\nNameError: sample"
            assert event.wait(2)
            return "stale completion"
        mocked = Mock(side_effect=run)
        monkeypatch.setattr(auto, "run", mocked)
        panel.autorun.invoke()
        mocked.assert_not_called()
        prepared.assert_called_once()
        assert panel.stop_event is None
        panel.autorun.invoke()
        assert panel.busy and panel.autorun.instate(["disabled"]) and panel.stop.grid_info()
        panel.stop.invoke()
        deadline = time.monotonic() + 3
        while panel.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert not panel.busy and not panel.actions.grid_info()
        assert "stopped" in panel.output.get("1.0", "end-1c")
        assert "NameError: sample" in panel.output.get("1.0", "end-1c")
        assert not panel.follow.get()
        mocked.assert_called_once()
    finally:
        root.destroy()


def test_live_model_contract_and_cancel(monkeypatch):
    request = Mock(return_value={"choices": [{"message": {"tool_calls": [GRIP]}}]})
    monkeypatch.setattr(client, "request", request)
    guard = auto.RunGuard()
    args = "url", "token", "model", "place bowl", scene()
    _, calls = client.preview(*args, right_opening=.23, task_guard=guard)
    assert calls == [GRIP]
    payload = request.call_args.args[-1]
    assert "executes immediately" in payload["messages"][0]["content"]
    assert payload["tools"][0]["function"]["parameters"]["properties"]["arm"]["enum"] == ["right"]
    guard.set()
    with pytest.raises(RuntimeError, match="stop"):
        client.preview(*args, right_opening=.23, task_guard=guard)
    request.assert_called_once()


@pytest.mark.parametrize("args,retries,reason", [
    ('{"opening":0.25}', 1, "missing required"),
    ({"by": [0, 0, .003]}, 1, "missing required"),
    ({"arm": "left", "opening": .25}, 0, "rejected arm='left'"),
    ({"arm": None, "opening": .25}, 0, "rejected arm"),
    ({"side": "left", "opening": .25}, 0, "missing required"),
    ([], 0, "expected a JSON object"),
])
def test_arm_protocol_rejection(monkeypatch, args, retries, reason):
    name = "goto" if "by" in args else "gripper"
    call = {"type": "function", "function": {"name": name, "arguments": args}}
    request = Mock(return_value={"choices": [{"message": {"tool_calls": [call]}}]})
    monkeypatch.setattr(client, "request", request)
    _, calls = client.preview("url", "token", "model", "task", scene(),
                              right_opening=.23, task_guard=auto.RunGuard())
    assert request.call_count == 1 + retries
    with pytest.raises(ValueError, match=reason):
        arm.plan(arm.Observation(IDENTITY, time.monotonic(), (.0,)*7, 0), calls)


def test_missing_arm_requires_new_explicit_proposal(monkeypatch):
    missing = {"type": "function", "function": {"name": "gripper", "arguments": {"opening": .25}}}
    request = Mock(side_effect=[{"choices": [{"message": {"tool_calls": [call]}}]}
                                for call in (missing, GRIP)])
    monkeypatch.setattr(client, "request", request)
    _, calls = client.preview("url", "token", "model", "task", scene(),
                              right_opening=.23, task_guard=auto.RunGuard())
    assert calls == [GRIP] and request.call_count == 2
    assert "arm" not in missing["function"]["arguments"]


def move(by, name="goto", side="right"):
    return {"type": "function", "function": {"name": name, "arguments": {"arm": side, "by": by}}}


def test_segmented_motion(sim):
    start = auto.position(sim.q)
    sim.preview.side_effect = [("", [move([0, 0, .04])]), ("", [DONE]), ("", [DONE])]
    sim.run()
    assert sim.preview.call_count == 3
    assert sim.execute.call_count == 9
    for call in sim.execute.call_args_list:
        step = call.args[0]
        assert np.linalg.norm(auto.position(step.target) - auto.position(step.observation.q)) <= 5
    np.testing.assert_allclose(auto.position(sim.q) - start, [0, 0, 40, 0], atol=.25)


@pytest.mark.parametrize("action", [move([0, 0, .0401]), move([.03, .03, 0]),
                                    move([0, 0, .04], "function"), move([0, 0, .04], side="left"),
                                    move("[0,0,0.04]")])
def test_invalid_segmented_move(sim, action):
    sim.preview.return_value = "", [action]
    with pytest.raises(ValueError):
        sim.run()
    sim.execute.assert_not_called()


def test_segmented_stop(sim):
    sim.preview.return_value = "", [move([0, 0, .04])]
    def cancel(*args):
        sim.stop.set()
        return "Stopped"
    sim.execute.side_effect = cancel
    with pytest.raises(RuntimeError, match="stop"):
        sim.run()
    sim.execute.assert_called_once()


def test_segmented_target_shift(sim, monkeypatch):
    sim.preview.return_value = "", [move([0, 0, .04])]
    monkeypatch.setattr(auto.segmentation, "locate", Mock(side_effect=[
        SimpleNamespace(hint="", issues=[], overlay=None, bounds=((x, 20, 32, 40),)) for x in (10, 24)]))
    with pytest.raises(RuntimeError, match="Target moved"):
        sim.run()
    sim.execute.assert_called_once()


def test_literal_function_requires_fresh_named_call(monkeypatch):
    malformed = move("[0,0,0.04]", "function")
    explicit = move([0, 0, .04])
    request = Mock(side_effect=[{"choices": [{"message": {"tool_calls": [call]}}]}
                                for call in (malformed, explicit)])
    monkeypatch.setattr(client, "request", request)
    _, calls = client.preview("url", "token", "model", "task", scene(),
                              right_opening=.23, task_guard=auto.RunGuard())
    assert calls == [explicit] and request.call_count == 2
    assert malformed["function"]["name"] == "function"
    assert "invalid literal name" in request.call_args.args[-1]["messages"][-1]["content"]


@pytest.mark.parametrize("side,count", [("right", 2), ("left", 1)])
def test_invalid_name_never_rewritten(monkeypatch, side, count):
    bad = move("[0,0,0.04]", "function", side)
    request = Mock(return_value={"choices": [{"message": {"tool_calls": [bad]}}]})
    monkeypatch.setattr(client, "request", request)
    _, calls = client.preview("url", "token", "model", "task", scene(),
                              right_opening=.23, task_guard=auto.RunGuard())
    assert request.call_count == count
    with pytest.raises(ValueError, match="Unsupported right arm tool"):
        arm.waypoints(arm.Observation(IDENTITY, time.monotonic(), (.0,)*7, 0), calls)


def test_oversized_goto_replans_once(sim):
    sim.preview.side_effect = [("", [move([.03, .03, 0])]), ("", [move([0, 0, .008])]),
                               ("", [DONE]), ("", [DONE])]
    sim.run()
    assert "42.42641 mm" in sim.preview.call_args_list[1].kwargs["context"]
    assert sim.execute.call_count == 2


def test_replan_still_too_long(sim):
    sim.preview.return_value = "", [move([0, 0, .06])]
    with pytest.raises(ValueError, match=r"Replan also rejected.*total 60 mm"):
        sim.run()
    assert sim.preview.call_count == 2
    sim.execute.assert_not_called()


def test_replan_cannot_switch_to_gripper(sim):
    sim.preview.side_effect = [("", [move([0, 0, .08])]), ("", [GRIP])]
    with pytest.raises(ValueError, match="different action"):
        sim.run()
    sim.execute.assert_not_called()


@pytest.mark.parametrize("z", [0., .0004])
def test_tiny_goto_never_scaled_up(sim, z):
    sim.preview.return_value = "", [move([0, 0, z])]
    with pytest.raises(ValueError, match="Rejected goto: XYZ"):
        sim.run()
    sim.preview.assert_called_once()
    sim.execute.assert_not_called()


def test_late_heartbeat_never_revives_task_and_logs_phase(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from bimanual_vla.rua import motion_log

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    guard = auto.RunGuard()
    with pytest.raises(RuntimeError, match="UI heartbeat lost"):
        with motion_log.session(guard):
            with guard.ui_phase("draw"):
                guard.last_poll -= 1.1
                guard.heartbeat()
                guard.check()
    guard.heartbeat()
    assert guard.is_set()
    rows = [json.loads(line) for line in Path(guard.motion_log).read_text().splitlines()]
    lost = next(r for r in rows if r["stage"] == "ui_heartbeat_lost")
    assert lost["phase"] == "draw" and lost["gap_s"] > 1.


def test_heartbeat_is_a_separate_tk_timer_and_stops_on_render_failure(monkeypatch):
    import os
    import tkinter as tk
    from bimanual_vla.rua import panel as ui
    if not os.environ.get("DISPLAY"):
        pytest.skip("Tk display needed")
    root = tk.Tk()
    root.withdraw()
    try:
        panel = ui.RuaPanel(root, tk.Frame(root), lambda: ({}, 30), lambda: None)
        guard = panel._start_motion("Offline")
        callbacks = []
        after = panel.side.after

        def schedule(ms, callback):
            callbacks.append(callback.__name__)
            return after(ms, callback)

        monkeypatch.setattr(panel.side, "after", schedule)
        def work(report):
            report("idle")
            guard.wait(2)
            return "discarded"

        def render(_):
            raise RuntimeError("render failure")

        panel._run("offline", work, panel._write, render, guard=guard)
        assert "heartbeat" in callbacks and "poll" in callbacks
        deadline = time.monotonic() + 3
        while panel.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert guard.is_set() and "render failure" in guard.reason
        assert not panel.busy and panel.stop_event is None
    finally:
        root.destroy()


@pytest.mark.parametrize("case", ["restored", "repeated", "changed", "drift", "stale"])
def test_joint_zero_recapture_is_bounded(monkeypatch, case):
    reference = (0., .6, -.0011, .2, .5, .1, .02)
    old = arm.Observation(IDENTITY, 1., reference, 3, scene())
    error = arm.RecaptureZero(old, reference, reference)
    views = scene()
    after = list(reference)
    if case == "drift":
        after[2] = 0.
    new = arm.Observation(IDENTITY, 1. if case == "stale" else 2., reference,
                          4 if case == "changed" else 3, views, tuple(after))
    capture = Mock(side_effect=[error, error if case == "repeated" else (views, new)])
    monkeypatch.setattr(arm, "capture", capture)
    if case == "restored":
        assert auto.capture(Mock(), IDENTITY) is new
    else:
        with pytest.raises(RuntimeError):
            auto.capture(Mock(), IDENTITY)
    assert capture.call_count == 2
