"""Real local Episode and worker, synthetic cameras, stubbed hardware and Dashboard."""
from types import SimpleNamespace
from unittest.mock import Mock
import json
import threading
import time

import numpy as np
import pytest

from tests.rua_fakes import mock_motion_feedback
from bimanual_vla.rua import autonomy, client, episode, piper_path, rgbd, right_arm as arm

episode.load_harness()
pytest.importorskip("rua_harness")
from bimanual_vla.rua import official, piper_planner as planner
from bimanual_vla.rua.piper_vision import Vision

Q = (0., .6, -.9, .2, .5, .1, .02)
ID = ("serial:fake", "canFake", 42)


def scene():
    y, x = np.mgrid[:100, :120]
    points = np.stack(((x-60)/200, (y-50)/200, np.full(x.shape, .5)), axis=-1)
    frames = {k: SimpleNamespace(color_rgb=np.zeros((100, 120, 3), np.uint8),
                                 points_xyz_m=points.copy(), intrinsics=(100., 100., 60., 50.),
                                 timestamp_s=time.monotonic()) for k in rgbd.LABELS.values()}
    return rgbd.Views(frames, {k: np.eye(4) for k in frames})


def reply(code=None, status="completed"):
    args = {"code": code} if code else {"status": status, "summary": "verified test scene"}
    return {"tool_calls": [{"id": "c", "type": "function", "function": {
        "name": "python" if code else "finish", "arguments": json.dumps(args)}}]}


@pytest.fixture
def sim(monkeypatch, tmp_path):
    from bimanual_vla.rua import piper_servo
    simulated_limits = piper_path.joint_limits()
    monkeypatch.setattr(piper_servo.EpisodeWriter, "_read_limits", lambda *args: simulated_limits)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    from contextlib import nullcontext
    state = SimpleNamespace(q=Q, stop=autonomy.RunGuard(), notify=Mock(), replies=Mock())
    monkeypatch.setattr(arm, "idle_feedback", lambda obs: nullcontext(lambda: np.array(state.q)))
    def capture(*a):
        return arm.Observation(ID, time.monotonic(), state.q, 1, scene())

    def execute(obs, route, *a, gentle=False, collision_check=True):
        state.q = tuple(route[-1])
        return route[-1]

    state.execute = Mock(side_effect=execute)
    monkeypatch.setattr(autonomy, "capture", capture)
    monkeypatch.setattr(arm, "verify", lambda _: None)
    monkeypatch.setattr(arm, "execute_route", state.execute)
    monkeypatch.setattr(client, "_reply", state.replies)
    monkeypatch.setattr(client, "extract_targets", lambda *a: [client.Target("test")])
    monkeypatch.setattr(autonomy.segmentation, "locate", lambda *a: SimpleNamespace(issues=[], hint="test"))
    monkeypatch.setattr(arm.planning, "check_route", Mock())
    def run(*, collision_check=True):
        return autonomy.run(("mock", "secret", "model", "test"), Mock(), ID, Mock(),
                            state.stop, state.notify, collision_check=collision_check)
    state.run = run
    # Simulate the independent Tk heartbeat during cold mesh loads / IK.
    done = threading.Event()
    def poll():
        while not done.wait(.05):
            state.stop.heartbeat()
    ui = threading.Thread(target=poll, daemon=True)
    ui.start()
    try:
        yield state
    finally:
        done.set()
        ui.join()


def test_worker_and_persistent_episode(sim):
    sim.replies.side_effect = [reply("p=robot.state().right.at; robot.look('all',grid=True); print('pose',p)"),
                               reply("print('saved',p); robot.goto('right',by=[0,0,.008],dry_run=True)"),
                               reply("robot.goto('right',by=[0,0,.008])"), reply(), reply()]
    result = sim.run()
    assert "completed" in result and "1 verified" in result
    sim.execute.assert_called_once()
    text = str(sim.notify.call_args_list)
    assert "saved" in text and "Traceback" not in text and "reachable, 1 steps" in text
    assert sim.replies.call_count == 5


def test_left_rejected_even_when_caught(sim):
    sim.replies.return_value = reply("robot.goto('left',by=[.01,0,0])")
    with pytest.raises(RuntimeError, match="configured right"):
        sim.run()
    sim.execute.assert_not_called()


def test_no_motion_on_finish_recheck(sim):
    sim.replies.side_effect = [reply(), reply("robot.gripper('right', 0.1)")]
    with pytest.raises(RuntimeError, match="not confirmed"):
        sim.run()
    sim.execute.assert_not_called()


def test_continuous_route():
    pose = piper_path.tcp(Q)
    pose[2, 3] += .04
    path = piper_path.line(Q, pose, lambda: None)
    assert len(path) > 5
    samples = np.array([p for _, p in piper_path.samples(path, .04, False)])
    assert np.max(np.abs(np.diff(samples, axis=0))) <= .04/50
    np.testing.assert_allclose(piper_path.tcp(samples[-1])[:3, 3], pose[:3, 3], atol=.0005)
    pose[2, 3] += .2
    with pytest.raises(ValueError, match="200 mm"):
        piper_path.line(Q, pose, lambda: None)


def test_projection():
    vision = Vision(scene(), 1, Mock())
    p = vision.world("head", (70, 60))
    np.testing.assert_allclose(p.xyz, [.05, .05, .5])
    np.testing.assert_allclose(vision.pixel(p.xyz, "right_wrist"), [70, 60])


def test_workspace_isolated(sim):
    sim.replies.side_effect = [reply("import os; print('secrets?', 'secret' in os.environ.values())"),
                               reply(status="stuck")]
    assert "stuck" in sim.run()
    sim.execute.assert_not_called()


def test_absolute_and_orientation(sim):
    sim.replies.side_effect = [reply("s=robot.state().right; robot.goto('right', xyz=s.at, yaw=s.angles[1]+1)"),
                               reply(), reply()]
    sim.run()
    sim.execute.assert_called_once()
    np.testing.assert_allclose(piper_path.tcp(sim.q)[:3, 3], piper_path.tcp(Q)[:3, 3], atol=.0005)


def test_motion_not_repeated_within_cell(sim):
    sim.replies.return_value = reply("for i in range(2): robot.goto('right',by=[0,0,.006])")
    with pytest.raises(RuntimeError, match="one motion"):
        sim.run()
    sim.execute.assert_called_once()


def test_dashboard_stop_wins(sim):
    def delayed(*args):
        sim.stop.set()
        return reply("robot.gripper('right', 0.3)")
    sim.replies.side_effect = delayed
    with pytest.raises(RuntimeError, match="stop"):
        sim.run()
    sim.execute.assert_not_called()


def test_geometry_blocks_preflight(sim, monkeypatch):
    monkeypatch.setattr(arm.planning, "check_route", Mock(side_effect=ValueError("obstacle")))
    sim.replies.return_value = reply("robot.goto('right', by=[0,0,.005])")
    with pytest.raises(RuntimeError, match="obstacle"):
        sim.run()
    sim.execute.assert_not_called()


@pytest.mark.parametrize("case", ["complete", "stop", "obstacle", "stale", "later", "cached", "drift",
                                  "reuse_first_frame", "slow_path"])
def test_segment_sender(monkeypatch, case):
    mock_motion_feedback(monkeypatch)
    pose = piper_path.tcp(Q)
    pose[2, 3] += .016
    route = piper_path.line(Q, pose, lambda: None)
    q = np.array(Q)
    stop = autonomy.RunGuard()
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    driver.GetCanName.return_value = ID[1]

    def joints(*raw):
        q[:6] = np.asarray(raw)/arm.RAD_FACTOR
        if case == "stop":
            stop.set()

    old_scene = scene()
    old_scene.arm = ID[0]
    first_frames = {}
    def fresh():
        time.sleep(.01)
        if case == "cached":
            return old_scene
        if case == "drift":
            q[0] = .002
        views = scene()
        views.arm = ID[0]
        if case == "reuse_first_frame":
            first_frames[threading.current_thread()] = views
            return next(iter(first_frames.values()))
        if case == "stale":
            for frame in views.frames.values():
                frame.timestamp_s -= 2
        return views

    driver.JointCtrl.side_effect = joints
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "feedback", lambda name: q.copy())
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    monkeypatch.setattr(arm, "effective_speed", lambda *a, **kw: .04)
    windows = []
    def check_window(window, cloud, check):
        if cloud is None:  # quantized trajectory preflight, before the depth monitor
            assert len(window) > 2
            return
        windows.append(np.asarray(window))
        if case == "slow_path" and len(windows) == 1:
            time.sleep(.63)
        if case == "obstacle" or (case == "later" and np.array_equal(window[-1], route[2])):
            raise ValueError("obstacle")
    monkeypatch.setattr(arm.planning, "check_route", check_window)
    monkeypatch.setattr(stop, "wait", lambda t: stop.is_set())
    obs = arm.Observation(ID, time.monotonic(), Q, 1, scene())
    args = obs, route, driver, SimpleNamespace(fresh=fresh), stop, False
    if case == "complete":
        np.testing.assert_allclose(arm._follow_route(*args), route[-1], atol=.00002)
        assert driver.JointCtrl.call_count >= 50
        assert all(c.args == (1, 1, 100, 0) for c in driver.ModeCtrl.call_args_list)
        assert all(len(w) == 2 for w in windows)
        for i in range(1, len(route)):
            assert any(np.array_equal(w[1], route[i]) for w in windows)
    elif case == "slow_path":
        with pytest.raises(RuntimeError, match=r"Motion depth check stalled: .*limit 600 ms.*capture .*cloud .*path "):
            arm._follow_route(*args)
        driver.JointCtrl.assert_not_called()
    elif case == "reuse_first_frame":
        with pytest.raises(RuntimeError, match="Segment 2/.*Expected new depth"):
            arm._follow_route(*args)
        np.testing.assert_allclose(q, route[1], atol=.00002)
    elif case == "later":
        with pytest.raises(RuntimeError, match="Segment 2/.*obstacle"):
            arm._follow_route(*args)
        np.testing.assert_allclose(q, route[1], atol=.00002)
        np.testing.assert_allclose(windows[-1][0], q)
    else:
        with pytest.raises(RuntimeError):
            arm._follow_route(*args)
        assert driver.JointCtrl.call_count == int(case == "stop")
    driver.GripperCtrl.assert_not_called()


def test_missing_sandbox_fails_closed(sim, monkeypatch):
    start = official.Kernel.start
    def unconfined(worker):
        start(worker)
        worker.sandbox_note = "landlock: not available on this kernel"
    monkeypatch.setattr(official.Kernel, "start", unconfined)
    with pytest.raises(RuntimeError, match="isolation unavailable"):
        sim.run()
    sim.replies.assert_not_called()
    sim.execute.assert_not_called()


@pytest.fixture
def fake_masks(monkeypatch):
    import base64
    import io
    from PIL import Image
    png = io.BytesIO()
    Image.new("L", (120, 100), 255).save(png, format="PNG")
    def sam(route, data=None):
        if route == "health":
            return {"ok": True}
        if route == "image":
            return {"image_id": 1}
        return {"masks": [{"score": .9, "png_b64": base64.b64encode(png.getvalue()).decode()}]}
    monkeypatch.setattr(autonomy.segmentation, "request", sam)


def test_real_proxy_vision(sim, fake_masks):
    sim.replies.side_effect = [reply("a=robot.find('head','bowl'); b=robot.measure(a[0]); "
                                    "robot.look('head',masks=b); print('depth',b.top)"), reply(), reply()]
    sim.run()
    assert "depth 0.5" in str(sim.notify.call_args_list)
    sim.execute.assert_not_called()


@pytest.mark.parametrize("bad, error", [
    ("robot.look('head', masks=bowl.find, plate.find)", "SyntaxError"),
    ("robot.look('head', masks=[bowl.find, plate.find])", "AttributeError"),
])
def test_multi_mask_correction_reaches_model(sim, fake_masks, bowl_masks, bad, error):
    setup = "bowl=robot.find('head','black bowl')\nplate=robot.measure('plate',cams='head')\n"
    sim.replies.side_effect = [reply(setup + bad),
                               reply(setup + "robot.look('head', masks=[bowl, plate])"),
                               reply(status="stuck")]
    sim.run()
    messages = sim.replies.call_args_list[1].args[2]["messages"]
    answer = next(m["content"] for m in messages if m["role"] == "tool")
    assert error in answer and "masks=[a, b]" in answer
    last = sim.replies.call_args.args[2]["messages"][-1]
    assert last["role"] == "user" and any(part["type"] == "image_url" for part in last["content"])
    sim.execute.assert_not_called()


def test_gripper(sim):
    sim.replies.side_effect = [reply("robot.gripper('right', .4)"), reply(), reply()]
    sim.run()
    assert sim.q[6] == pytest.approx(.4*arm.GRIPPER_MAX_M)
    sim.execute.assert_called_once()


def test_true_collision_geometry_without_hardware():
    if not arm.planning.URDF.exists():
        pytest.skip("Piper/Pika mesh cache unavailable")
    goal = piper_path.tcp(Q)
    goal[2, 3] += .04
    route = piper_path.line(Q, goal, lambda: None)
    assert arm.planning.check_route(route, None) > 10
    with pytest.raises(ValueError, match="Insufficient valid workspace"):
        arm.planning.check_route(route, np.zeros((0, 3)))


@pytest.mark.parametrize("joint,value", [(0, 2.3), (5, -2.15), (5, 2.15), (4, np.nan)])
def test_urdf_violation_reports_joint_and_waypoint(joint, value):
    if not arm.planning.URDF.exists():
        pytest.skip("Piper/Pika mesh cache unavailable")
    bad = np.array(Q)
    bad[joint] = value
    with pytest.raises(ValueError, match=rf"URDF joint limits at waypoint 1: joint{joint+1}=.*expected"):
        arm.planning.check_route([Q, bad], None)


def test_bare_look_refreshes_camera_pair(sim, monkeypatch):
    capture = Mock(wraps=autonomy.capture)
    monkeypatch.setattr(autonomy, "capture", capture)
    sim.replies.side_effect = [reply("robot.look('all')"), reply(status="stuck")]
    sim.run()
    assert capture.call_count == 2
    messages = sim.replies.call_args.args[2]["messages"]
    counts = [sum(part["type"] == "image_url" for part in m["content"])
              for m in messages if isinstance(m.get("content"), list)]
    assert sum(counts) <= 3
    assert counts[-1] == 2
    sim.execute.assert_not_called()


def test_cloud_outside_workspace_is_not_clear():
    if not arm.planning.URDF.exists():
        pytest.skip("Piper/Pika mesh cache unavailable")
    with pytest.raises(ValueError, match="after robot and table filtering"):
        arm.planning.check_route([Q, Q], np.ones((3000, 3))*2)


def test_unexpected_protocol_cannot_reach_motion(sim):
    sim.replies.return_value = {"tool_calls": [{"type": "function", "function": {
        "name": "goto", "arguments": {"arm": "right", "by": [0, 0, .01]}}}]}
    with pytest.raises(RuntimeError, match="requires python"):
        sim.run()
    sim.execute.assert_not_called()


def changing_wrist(monkeypatch, offsets):
    capture = autonomy.capture
    shifts = iter(offsets)
    def shifted(*args):
        obs = capture(*args)
        obs.scene.frames["Right wrist"].points_xyz_m[..., 2] += next(shifts)
        return obs
    monkeypatch.setattr(autonomy, "capture", shifted)


def test_look_accepts_changed_wrist_and_discards_same_turn_action(sim, monkeypatch):
    changing_wrist(monkeypatch, [0, .04])
    sim.replies.side_effect = [reply("robot.look('head'); robot.goto('right',by=[0,0,.008])"),
                               reply(status="stuck")]
    sim.run()
    assert "Right wrist: changed pixels" in str(sim.replies.call_args.args[2]["messages"])
    sim.execute.assert_not_called()


@pytest.mark.parametrize("camera", ["Overhead", "Right wrist"])
def test_background_walk_warns_without_discarding_route(sim, monkeypatch, camera):
    capture = autonomy.capture
    def background(*args):
        obs = capture(*args)
        frame = obs.scene.frames[camera]
        # Camera depth alone is inside 1.1 m. Its base-frame position is outside.
        obs.scene.matrices[camera][0, 3] = 1.6
        if background.seen:
            frame.color_rgb[:40, :40] = 255
            frame.points_xyz_m[:40, :40, 2] += .15
        background.seen = True
        return obs
    background.seen = False
    monkeypatch.setattr(autonomy, "capture", background)
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.008])"), reply(), reply()]
    sim.run()
    sim.execute.assert_called_once()
    assert f"Warning: {camera}: background change" in str(sim.notify.call_args_list)


@pytest.mark.parametrize("before,after", [(1.4, .5), (.5, 1.4), (1.4, 0.), (0., 0.), (.5, .5)])
def test_background_does_not_hide_local_change(sim, before, after):
    old, new = (autonomy.capture(None, ID) for _ in range(2))
    for obs, z in ((old, before), (new, after)):
        frame = obs.scene.frames["Overhead"]
        frame.points_xyz_m[:40, :40, 2] = 1.5
        frame.points_xyz_m[60:81, 60:81, 2] = z
    frame.color_rgb[:40, :40] = 255
    frame.color_rgb[60:81, 60:81] = 255
    with pytest.raises(autonomy.SceneChanged, match="local color change"):
        autonomy.recheck(old, new)


@pytest.mark.parametrize("before,after,ignore", [
    (2., 3., True), (1.8, 2.1, True), (2.1, 1.8, True),
    (.5, 2.1, False), (2.1, .5, False), (2.1, 0., False),
    (np.nan, 2.1, False), (2.1, np.inf, False),
])
def test_wrist_distant_color_requires_two_background_measurements(sim, before, after, ignore):
    old, new = (autonomy.capture(None, ID) for _ in range(2))
    for obs, z in ((old, before), (new, after)):
        frame = obs.scene.frames["Right wrist"]
        frame.points_xyz_m[75:99, 4:28, 2] = z
    frame.color_rgb[76:97, 5:26] = 255
    if ignore:
        assert "background change" in autonomy.recheck(old, new)
    else:
        with pytest.raises(autonomy.SceneChanged, match="Right wrist"):
            autonomy.recheck(old, new)


def test_wrist_far_depth_loss_and_near_change(sim):
    old, new = (autonomy.capture(None, ID) for _ in range(2))
    for obs, z in ((old, 1.8), (new, 2.2)):
        frame = obs.scene.frames["Right wrist"]
        frame.points_xyz_m[:50, :50, 2] = z
    assert "background change" in autonomy.recheck(old, new)
    frame.color_rgb[60:81, 60:81] = 255
    with pytest.raises(autonomy.SceneChanged, match="local color change"):
        autonomy.recheck(old, new)


def test_wrist_change_uses_both_transforms(sim):
    old, new = (autonomy.capture(None, ID) for _ in range(2))
    old.scene.matrices["Right wrist"][0, 3] = 1.6
    new.scene.frames["Right wrist"].color_rgb[:40, :40] = 255
    with pytest.raises(autonomy.SceneChanged, match="Right wrist"):
        autonomy.recheck(old, new)


def test_scene_change_discards_route_before_motion(sim, monkeypatch):
    changing_wrist(monkeypatch, [0, .04, 0, .04, .04, .04, .04, .04])
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.008])"),
                               reply("robot.goto('right',by=[0,0,.004])"), reply(status="stuck")]
    sim.run()
    sim.execute.assert_called_once()
    assert (piper_path.tcp(sim.q)[2, 3] - piper_path.tcp(Q)[2, 3]) == pytest.approx(.004, abs=.0005)


def test_continually_changing_wrist_stops(sim, monkeypatch):
    from bimanual_vla.rua import piper_session
    from itertools import cycle
    monkeypatch.setattr(piper_session, "SCENE_WAIT_S", .1)
    changing_wrist(monkeypatch, cycle([0, .04]))
    sim.replies.return_value = reply("robot.goto('right',by=[0,0,.008])")
    with pytest.raises(RuntimeError, match="Scene still changing"):
        sim.run()
    sim.execute.assert_not_called()


def test_scene_recovery_after_three_replans(sim, monkeypatch):
    changing_wrist(monkeypatch, [0] + [.04]*3 + [0]*3 + [.04]*5)
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.008])")]*3 + [
        reply("robot.goto('right',by=[0,0,.004])"), reply(status="stuck")]
    sim.run()
    sim.execute.assert_called_once()
    assert "Views stable again" in str(sim.replies.call_args_list[3].args[2]["messages"])
    assert (piper_path.tcp(sim.q)[2, 3]-piper_path.tcp(Q)[2, 3]) == pytest.approx(.004, abs=.0005)


def test_overhead_transient_waits_for_three_matching_pairs(sim, monkeypatch):
    capture = autonomy.capture
    frames = [capture() for _ in range(5)]
    frames[1].scene.frames["Overhead"].points_xyz_m[..., 2].flat[:686] += .04
    reader = Mock(side_effect=frames)
    monkeypatch.setattr(autonomy, "capture", reader)
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.008])"), reply(status="stuck")]
    sim.run()
    assert reader.call_count == 5
    assert "5.72% > 4%" in str(sim.notify.call_args_list)
    sim.execute.assert_not_called()


def test_scene_wait_honors_operator_stop(sim, monkeypatch):
    changing_wrist(monkeypatch, [0, .04])
    def stop_on_wait(event):
        if "Waiting for stable views" in event[0]:
            sim.stop.set()
    sim.notify.side_effect = stop_on_wait
    sim.replies.return_value = reply("robot.goto('right',by=[0,0,.008])")
    with pytest.raises(RuntimeError, match="Operator stop"):
        sim.run()
    sim.execute.assert_not_called()


def test_scene_recovery_budget(sim, monkeypatch):
    changing_wrist(monkeypatch, [0] + ([.04]*3 + [0]*3)*3 + [.04])
    sim.replies.return_value = reply("robot.goto('right',by=[0,0,.008])")
    with pytest.raises(RuntimeError, match="after 6 replans"):
        sim.run()
    sim.execute.assert_not_called()


def test_scene_recovery_propagates_camera_fault(sim, monkeypatch):
    capture = autonomy.capture
    first, second = capture(), capture()
    second.scene.frames["Overhead"].points_xyz_m[..., 2] += .04
    monkeypatch.setattr(autonomy, "capture", Mock(side_effect=[first, second, RuntimeError("camera lost")]))
    sim.replies.return_value = reply("robot.goto('right',by=[0,0,.008])")
    with pytest.raises(RuntimeError, match="camera lost"):
        sim.run()
    sim.execute.assert_not_called()


def test_code_error_kept_after_stop(sim):
    sim.replies.side_effect = [reply("print(unknown_thing)"), reply(status="stuck")]
    sim.run()
    assert "NameError" in sim.stop.last_error
    assert "unknown_thing" in sim.stop.last_error
    sim.execute.assert_not_called()


def test_out_of_range_preview_returns_move_without_python_error(sim):
    sim.replies.side_effect = [
        reply("m=robot.goto('right', xyz=[0.272,-0.549,0.13], pitch=90, yaw=0, roll=0, dry_run=True); "
              "print(m.reached, m.moved, m.notes)"),
        reply(status="stuck")]
    sim.run()
    text = str(sim.notify.call_args_list)
    assert "Preflight rejected" in text and "False False" in text and "200 mm / 45 deg" in text
    assert not sim.stop.last_error and "Traceback" not in text
    sim.execute.assert_not_called()


def test_rejected_preview_cannot_fall_through_to_motion(sim):
    sim.replies.side_effect = [
        reply("robot.goto('right', by=[.3,0,0], dry_run=True); robot.gripper('right',.4)"),
        reply(status="stuck")]
    sim.run()
    sim.execute.assert_not_called()


def test_far_preview_preserves_rotation_and_rechecks_path(sim, monkeypatch):
    sim.q = (*Q[:6], .001)
    original = piper_path.tcp(sim.q)
    line = Mock(wraps=piper_path.line)
    monkeypatch.setattr(piper_path, "line", line)
    sim.replies.side_effect = [reply("print(robot.state().right)\n"
                                    "print(robot.goto('right',by=[0,0,.201],pitch=0,yaw=0,roll=0,dry_run=True))\n"
                                    "robot.goto('right',by=[0,0,.201],pitch=0,yaw=0,roll=0)"),
                               reply(status="stuck")]
    sim.run()
    candidate = line.call_args.args[1]
    np.testing.assert_allclose(candidate[:3, :3], original[:3, :3])
    np.testing.assert_allclose(candidate[:3, 3]-original[:3, 3], [0, 0, .1005])
    text = str(sim.notify.call_args_list)
    assert "measured gripper opening 1.00 mm" in text
    assert arm.planning.check_route.call_args.args[1] is None
    assert "Intermediate translation only passed preflight" in text
    assert "fully open (blocked?)" not in text
    assert "Motion skipped after failed preflight" in text
    assert not sim.stop.last_error
    sim.execute.assert_not_called()


def test_intermediate_obstacle_is_reported(sim, monkeypatch):
    monkeypatch.setattr(arm.planning, "check_route", Mock(side_effect=ValueError("obstacle")))
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.201],dry_run=True)"), reply(status="stuck")]
    sim.run()
    assert "Intermediate translation also blocked: obstacle" in str(sim.notify.call_args_list)
    sim.execute.assert_not_called()


def test_context_preserves_whole_exchanges():
    messages = [dict(role="system"), dict(role="user")]
    for i in range(8):
        messages.extend([dict(role="assistant", index=i), dict(role="tool", content="x"*3000)])
    result = official.model_window(messages)
    assert result[:2] == messages[:2]
    assert [m["role"] for m in result[2:]] == ["assistant", "tool"]*2
    assert [m["index"] for m in result[2::2]] == [6, 7]
    assert len(result[-1]["content"]) < 2000
    assert len(messages[-1]["content"]) == 3000


def test_alternative_is_checked_and_not_auto_executed(sim, monkeypatch):
    original = piper_path.line
    def constrained(q, goal, check):
        if .01 < abs(goal[0, 3]-piper_path.tcp(q)[0, 3]) < .2:
            raise ValueError("IK")
        return original(q, goal, check)
    monkeypatch.setattr(piper_path, "line", constrained)
    sim.replies.side_effect = [reply("robot.goto('right',by=[.3,0,0],dry_run=True)"),
                               reply(status="stuck")]
    sim.run()
    prompt = sim.replies.call_args.args[2]["messages"]
    assert len(prompt) == 2 and "by=[0.00938, 0.0, 0.0]" in str(prompt[-1]["content"][-1])
    arm.planning.check_route.assert_called_once()
    sim.execute.assert_not_called()


def test_unreachable_approach_never_substitutes_a_lift(monkeypatch):
    start = piper_path.tcp(Q)
    goal = start.copy()
    goal[:3, 3] += [.28, -.33, -.2]
    line = Mock(side_effect=ValueError("IK failed"))
    monkeypatch.setattr(piper_path, "line", line)
    with pytest.raises(ValueError, match="No closer straight waypoint"):
        piper_path.intermediate_route(Q, piper_path.translation_preview(Q, goal), lambda: None)
    assert 1 < line.call_count <= 6
    for call in line.call_args_list:
        step = call.args[1][:3, 3] - start[:3, 3]
        assert step[0] > 0 and step[1] < 0 and step[2] < 0
        np.testing.assert_allclose(call.args[1][:3, :3], start[:3, :3])


def test_first_failed_preview_owns_hint(sim):
    sim.replies.side_effect = [
        reply("robot.goto('right',by=[0,0,.201],dry_run=True)\n"
              "robot.goto('right',by=[.3,0,0],dry_run=True)"),
        reply(status="stuck")]
    sim.run()
    prompt = sim.replies.call_args.args[2]["messages"][-1]["content"][-1]["text"]
    assert "by=[0.0, 0.0, 0.1005]" in prompt
    arm.planning.check_route.assert_called_once()
    sim.execute.assert_not_called()


@pytest.mark.parametrize("direction", [-1, 1])
def test_repeated_absolute_goal_uses_measured_progress(sim, direction):
    target = piper_path.tcp(sim.q)[:3, 3] + [0, 0, .25]
    def preview(dx):
        xyz = (target + [dx, 0, 0]).tolist()
        return reply(f"robot.goto('right',xyz={xyz},dry_run=True)")
    sim.replies.side_effect = [preview(0), reply(f"robot.goto('right',by=[0,0,{direction*.008}])"),
                               preview(.001), reply(status="stuck")]
    if direction < 0:
        with pytest.raises(RuntimeError, match="No progress toward repeated TCP goal"):
            sim.run()
    else:
        assert "1 verified" in sim.run()
    sim.execute.assert_called_once()


def test_near_limit_observation_discloses_joint_constraint(sim):
    sim.q = (Q[0], .001, -.002, *Q[3:])
    sim.replies.return_value = reply(status="stuck")
    sim.run()
    task = sim.replies.call_args.args[2]["messages"][1]["content"][0]["text"]
    assert "Joints [2, 3]" in task and "dry_run=True" in task
    sim.execute.assert_not_called()


@pytest.mark.parametrize("dz", [.008, .3])
def test_current_pose_block_ends_replanning(sim, monkeypatch, dz):
    error = arm.planning.CurrentPoseBlocked("Depth obstacle near link1_0 (current pose)")
    monkeypatch.setattr(arm.planning, "check_route", Mock(side_effect=error))
    sim.replies.return_value = reply(f"robot.goto('right', by=[0,0,{dz}], dry_run=True)")
    with pytest.raises(RuntimeError, match="link1_0"):
        sim.run()
    sim.replies.assert_called_once()
    sim.execute.assert_not_called()


def test_preview_is_reused_only_on_same_snapshot(sim, monkeypatch):
    original = piper_path.preflight
    preflight = Mock(wraps=original)
    monkeypatch.setattr(piper_path, "preflight", preflight)
    def checked_execution(obs, route, *args):
        piper_path.preflight(route, obs.scene, sim.stop.check)
        sim.q = tuple(route[-1])
        return route[-1]
    sim.execute.side_effect = checked_execution
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.008],dry_run=True)"),
                               reply("robot.goto('right',by=[0,0,.008])"), reply(), reply()]
    sim.run()
    assert preflight.call_count == 1
    preview, execution = arm.planning.check_route.call_args_list
    assert preview.args[1] is None
    assert execution.args[1] is not None


def test_collision_check_toggle_end_to_end(sim, monkeypatch):
    """Geometry checks run independently of the live depth monitor."""
    from unittest.mock import MagicMock
    from bimanual_vla.rua import planning

    def reject_environment(route, cloud, check):
        if cloud is not None:
            raise ValueError("Depth obstacle near link6")
    check_route = Mock(side_effect=reject_environment)
    monkeypatch.setattr(planning, "check_route", check_route)

    # 1) Enabled (default): geometry preview never consults the scene.
    sim.replies.side_effect = [
        reply("print(robot.goto('right',by=[0,0,.008],dry_run=True))"),
        reply(status="stuck"),
    ]
    res_on = autonomy.run(("mock", "secret", "model", "test"), Mock(), ID, Mock(),
                          sim.stop, sim.notify, collision_check=True)
    assert "stuck" in res_on
    assert check_route.call_count == 1 and check_route.call_args.args[1] is None
    assert "Environment unverified" in str(sim.notify.call_args_list)
    sim.execute.assert_not_called()

    # 2) Disabled: run through REAL arm.execute_route (with stubbed CAN driver) without monitor thread.
    check_route.reset_mock()
    monkeypatch.undo()  # restore real arm.execute_route before re-applying stubs
    monkeypatch.setattr(arm.piper_servo, "query_limits", Mock())
    mock_motion_feedback(monkeypatch)
    state_q = {"q": np.array(Q, dtype=float)}
    driver = MagicMock()
    driver.GetCanName.return_value = ID[1]
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD.copy()
    driver.JointCtrl.side_effect = lambda *j: state_q.__setitem__(
        "q", np.r_[np.asarray(j, dtype=float) / arm.RAD_FACTOR, state_q["q"][6]])
    monkeypatch.setattr(autonomy, "capture", lambda *a: arm.Observation(ID, time.monotonic(), tuple(state_q["q"]), 1, scene()))
    monkeypatch.setattr(arm, "verify", lambda _: None)
    monkeypatch.setattr(arm, "competing_controller_processes", lambda: [])
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "tx_count", lambda name: 1)
    stop = autonomy.RunGuard()
    monkeypatch.setattr(arm, "feedback", lambda name: (stop.heartbeat(), state_q["q"].copy())[1])
    monkeypatch.setattr(arm, "connect_piper", lambda serial: driver)
    monkeypatch.setattr(arm, "effective_speed", lambda *a, **kw: 0.04)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    monkeypatch.setattr(client, "extract_targets", lambda *a: [client.Target("test")])
    monkeypatch.setattr(autonomy.segmentation, "locate", lambda *a: SimpleNamespace(issues=[], hint="test"))
    monkeypatch.setattr(planning, "check_route", check_route)

    live = Mock()
    live.fresh.side_effect = lambda: scene()
    replies = Mock(side_effect=[
        reply("print(robot.goto('right',by=[0,0,.008],dry_run=True))"),
        reply("robot.goto('right',by=[0,0,.008])"),
        reply(),
        reply(),
    ])
    monkeypatch.setattr(client, "_reply", replies)
    notify = Mock()
    res_off = autonomy.run(("mock", "secret", "model", "test"), live, ID, Mock(),
                           stop, notify, collision_check=False)
    assert "completed" in res_off and "1 verified" in res_off
    assert check_route.called and all(c.args[1] is None for c in check_route.call_args_list)
    assert live.fresh.call_count == 1  # only open() extract_targets, never monitor thread
    assert driver.JointCtrl.called
    driver.ModeCtrl.assert_called_with(1, 1, 100, 0)
    assert "collision check disabled" in str(notify.call_args_list)


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("mode", ["auto", "swing"])
def test_swing_preflight_and_feedback(sim, monkeypatch, enabled, mode):
    line = Mock(side_effect=ValueError("no straight IK"))
    monkeypatch.setattr(piper_path, "line", line)
    cmd = f"robot.goto('right',by=[0,0,.008],path='{mode}'"
    sim.replies.side_effect = [reply(f"print({cmd},dry_run=True))"), reply(cmd + ")"), reply(), reply()]
    assert "1 verified" in sim.run(collision_check=enabled)
    assert line.call_count == (2 if mode == "auto" else 0)
    sim.execute.assert_called_once()
    assert sim.execute.call_args.kwargs.get("collision_check", True) is enabled
    route = sim.execute.call_args.args[1]
    assert np.max(np.abs(np.diff(route, axis=0))) <= arm.MAX_ANGLE
    assert np.all(route[:, 6] == Q[6])
    assert piper_path.tcp(route[-1])[2, 3] == pytest.approx(piper_path.tcp(Q)[2, 3]+.008, abs=.0005)
    assert "Joint swing" in str(sim.notify.call_args_list)
    assert arm.planning.check_route.call_args.args[1] is None


def test_only_auto_falls_back_on_ik_failure(monkeypatch):
    goal = piper_path.tcp(Q)
    goal[2, 3] += .008
    check = Mock()
    verify = Mock()
    monkeypatch.setattr(piper_path, "line", Mock(side_effect=ValueError("no straight IK")))
    with pytest.raises(ValueError, match="no straight IK"):
        planner.plan(Q, goal, "line", check, verify, Q)
    verify.assert_not_called()
    plan = planner.plan(Q, goal, "auto", check, verify, Q)
    assert plan.kind == "swing"
    verify.assert_called_once_with(plan.route)
    assert check.call_count > 1


@pytest.mark.parametrize("off,dip", [(.031, 0.), (0., .011)])
def test_auto_swing_limits(monkeypatch, off, dip):
    monkeypatch.setattr(planner.ik, "swing_curve", lambda *a: (off, dip))
    with pytest.raises(ValueError, match="Auto swing deviates"):
        planner.Chain(lambda: None).swing(Q, np.array(Q[:6]), True)


def test_solver_cancelled_during_search():
    stop = Mock(side_effect=[None, RuntimeError("cancelled")])
    with pytest.raises(RuntimeError, match="cancelled"):
        planner.Chain(stop).solutions(Q, piper_path.tcp(Q), Q)


def test_symmetric_pose_only_when_open_and_permitted(monkeypatch):
    current = np.eye(4)
    current[2, 3] = .3
    current[:3, :3] = planner.rotation_of(90, 180, 0)
    goal = current.copy()
    goal[0, 3] += .02
    goal[:3, :3] = planner.rotation_of(90, 0, 0)
    monkeypatch.setattr(piper_path, "tcp", lambda q: current.copy())
    monkeypatch.setattr(planner.Chain, "search", lambda self, q, goal, start:
                        [planner.ik.Solution(np.array(q[:6]), 0., 0.)])
    monkeypatch.setattr(piper_path, "line", Mock(return_value=np.array([Q, Q])))
    opened = (*Q[:6], arm.GRIPPER_MAX_M)
    for q, allow in [(Q, True), (opened, False)]:
        with pytest.raises(piper_path.GoalLimit):
            planner.plan(q, goal, "auto", Mock(), Mock(), Q, allow_flip=allow)
    result = planner.plan(opened, goal, "auto", Mock(), Mock(), Q, allow_flip=True)
    np.testing.assert_allclose(result.goal[:3, :3], current[:3, :3], atol=1e-9)
    assert "symmetric" in result.notes[0]


def test_pika_finger_correction_is_bounded():
    goal = np.eye(4)
    goal[:3, :3] = planner.rotation_of(90, 0, 0)
    z = planner.minimum_z(goal[:3, :3], Q[6])
    assert .029 < z < .032
    goal[2, 3] = z - .003
    corrected, notes = planner.corrected(goal, Q[6])
    assert corrected[2, 3] == pytest.approx(z)
    assert "3.00 mm" in notes[0]
    goal[2, 3] = .012
    with pytest.raises(ValueError, match="Fingertip clearance"):
        planner.corrected(goal, Q[6])


@pytest.mark.parametrize("enabled", [True, False])
def test_recorded_bowl_candidate_is_checked_not_sent(sim, enabled):
    sim.q = (-1.544773, .001431, -.001990, -.080966, .328331, .069167, .0003)
    sim.replies.side_effect = [reply("robot.goto('right',xyz=[.277,-.552,.12],pitch=90,yaw=0,roll=0,dry_run=True)"),
                               reply(status="stuck")]
    sim.run(collision_check=enabled)
    sim.execute.assert_not_called()
    arm.planning.check_route.assert_called_once()
    route = arm.planning.check_route.call_args.args[0]
    target = np.array([.277, -.552, .12])
    assert np.linalg.norm(piper_path.tcp(route[-1])[:3, 3]-target) < np.linalg.norm(
        piper_path.tcp(sim.q)[:3, 3]-target)
    prompt = sim.replies.call_args.args[2]["messages"][-1]["content"][-1]["text"]
    assert "Endpoint IK only" in prompt and "pitch=" in prompt and "Remaining path" in prompt


def test_swing_rejection_never_dispatches(sim, monkeypatch):
    monkeypatch.setattr(arm.planning, "check_route", Mock(side_effect=ValueError("swept obstacle")))
    sim.replies.return_value = reply("robot.goto('right',by=[0,0,.008],path='swing')")
    with pytest.raises(RuntimeError, match="swept obstacle"):
        sim.run()
    sim.execute.assert_not_called()


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("lock_roll", [True, False])
def test_large_rotation_preview_respects_symmetry_and_roll_lock(sim, monkeypatch, enabled, lock_roll):
    # Synthetic vertical open-gripper pose with the reported 119.4 mm / 177.9 degree delta.
    sim.q = (*Q[:6], arm.GRIPPER_MAX_M)
    current = np.eye(4)
    current[2, 3] = .3
    current[:3, :3] = planner.rotation_of(90, 177.9, 0)
    monkeypatch.setattr(piper_path, "tcp", lambda q: current.copy())
    monkeypatch.setattr(planner.Chain, "search", lambda self, q, goal, start:
                        [planner.ik.Solution(np.array(q[:6]), 0., 0.)])
    line = Mock(return_value=np.array([sim.q, sim.q]))
    monkeypatch.setattr(piper_path, "line", line)
    approach = Mock(return_value=(None, "No bounded waypoint"))
    monkeypatch.setattr(planner, "approach", approach)
    full = Mock(return_value=(None, ""))
    monkeypatch.setattr(planner, "full_approach", full)
    roll = ",roll=0" if lock_roll else ""
    sim.replies.side_effect = [
        reply(f"print(robot.goto('right',xyz=[.1194,0,.3],pitch=90,yaw=0{roll},dry_run=True))"),
        reply(status="stuck"),
    ]
    sim.run(collision_check=enabled)
    sim.execute.assert_not_called()
    if lock_roll:
        full.assert_called_once()
        line.assert_not_called()
        approach.assert_called_once()
        assert "119.4 mm, 177.9 deg" in str(sim.notify.call_args_list)
    else:
        full.assert_not_called()
        approach.assert_not_called()
        line.assert_called_once()
        assert "symmetric" in str(sim.notify.call_args_list)


def test_fast_rua_orientation_commit_and_alias():
    from bimanual_vla.rua.piper_pose import PoseMemory
    memory = PoseMemory()
    measured = planner.rotation_of(87, 160, 15)
    _, retained, _ = memory.resolve(measured, None, None, None)
    np.testing.assert_allclose(retained, measured)
    target = np.eye(4)
    target[:3, :3] = planner.rotation_of(90, 180, 0)
    memory.verified((90, 0, 0), SimpleNamespace(goal=target, flipped=True))
    memory.grip_goal = 0.
    # Previewing another pose should never overwrite the earlier command.
    memory.resolve(measured, 10, 20, 30)
    _, same, notes = memory.resolve(measured, 90, 0, None)
    assert "equivalent" in notes[0]
    np.testing.assert_allclose(same, target[:3, :3], atol=1e-8)
    _, explicit, notes = memory.resolve(measured, 90, 0, 0)
    assert not notes
    np.testing.assert_allclose(explicit, planner.rotation_of(90, 0, 0), atol=1e-8)


def test_endpoint_ranking_precedes_path_selection(monkeypatch):
    q = np.array([*Q[:6], arm.GRIPPER_MAX_M])
    goal = np.eye(4)
    goal[:3, :3] = planner.rotation_of(90, 0, 0)
    goal[2, 3] = .3
    # Isolate ranking from the real arm's 45-degree single-command cap.
    monkeypatch.setattr(piper_path, "check_goal", Mock())
    sol = planner.ik.Solution
    chain = Mock()
    chain.search.side_effect = [[sol(q[:6]+.2, 0, 0)], [sol(q[:6], .01, 0), sol(q[:6]+.01, 0, 0)]]
    choices = planner.endpoints(chain, q, goal, q, True)
    assert chain.search.call_count == 2
    assert [c[3] for c in choices] == [True, False, True]
    assert not planner.exact(choices[-1][0])


def test_near_miss_is_only_an_offer(sim, monkeypatch):
    goal = piper_path.tcp(Q)
    goal[2, 3] += .02
    reachable = goal.copy()
    reachable[2, 3] -= .01
    endpoint = piper_path.line(Q, reachable, lambda: None)[-1]
    original = planner.Chain.search

    def search(self, q, target, start):
        if np.allclose(target, goal):
            return [planner.ik.Solution(endpoint[:6], .01, 0.)]
        return original(self, q, target, start)

    monkeypatch.setattr(planner.Chain, "search", search)
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.02])"), reply(status="stuck")]
    sim.run()
    sim.execute.assert_not_called()
    assert "Approximate endpoint" in str(sim.notify.call_args_list)
    assert "10.0 mm" in str(sim.notify.call_args_list)
    arm.planning.check_route.assert_called_once()


def test_official_wait_is_observation_only(sim):
    sim.replies.side_effect = [reply("print('waited',robot.wait(1))"), reply(status="stuck")]
    sim.run()
    sim.execute.assert_not_called()
    assert "waited 1" in str(sim.notify.call_args_list)


def test_upstream_depth_scene_prompt_types_and_records(fake_masks):
    v = Vision(scene(), 1, Mock())
    try:
        for prompt in (dict(at=(60, 50)), dict(points=[(60, 50), (5, 5)], labels=[1, 0]),
                       dict(box=(25, 25, 70, 70))):
            mask = v.find("head", **prompt)[0]
            assert mask.seq == 1 and mask.frame_id == "1/head"
        obj = v.measure(mask, cams="head")
        assert obj.found and obj.grip_yaw is not None
        assert obj.size[0] >= obj.size[1]
        v.update(scene(), 2)
        assert v.calls["things"]()[0].id == obj.id
        with pytest.raises(ValueError, match="current observation"):
            v.current(mask)
        with pytest.raises(ValueError, match="not known"):
            v.measure(mask)
    finally:
        v.close()


def test_pair_triangulation_and_cv_conventions():
    views = scene()
    views.matrices["Right wrist"][0, 3] = .1
    v = Vision(views, 1, Mock())
    result = v.world("head", (60, 50), pair=("right_wrist", (40, 50)))
    np.testing.assert_allclose(result.xyz, (0., 0., .5))
    assert result.gap_mm < .01
    assert result.angle_deg > 0


def test_two_view_depth_disagreement_rejected(fake_masks):
    views = scene()
    views.matrices["Right wrist"][0, 3] = .1
    v = Vision(views, 1, Mock())
    try:
        masks = [v.find(cam, "plate")[0] for cam in ("head", "right_wrist")]
        with pytest.raises(ValueError, match="Views disagree"):
            v.measure(masks)
    finally:
        v.close()


def test_pinned_proxy_all_public_calls_accounted_for():
    from rua_harness.robot.proxy import Robot

    vision = Vision(scene(), 1, Mock())
    calls = set(vision.calls) | {"goto", "gripper", "home", "wait", "task", "state"}
    assert {name for name in vars(Robot) if not name.startswith("_")} == calls


def test_explicit_home_only_offers_return(sim):
    sim.replies.side_effect = [reply("robot.goto('right', by=[0,0,.008])"),
                               reply("robot.home('right')"), reply(status="stuck")]
    sim.run()
    sim.execute.assert_called_once()
    assert "Return to starting TCP proposed only" in str(sim.notify.call_args_list)


@pytest.mark.parametrize("extra", ["contact=True"])
def test_simulator_motion_overrides_not_executed(sim, extra):
    sim.replies.return_value = reply(f"robot.goto('right',by=[0,0,.01],{extra})")
    with pytest.raises(RuntimeError, match="separate gripper"):
        sim.run()
    sim.execute.assert_not_called()


def test_grip_feedback_stays_unknown(sim):
    sim.replies.side_effect = [reply("g=robot.gripper('right','close');print(g, g.holding)"),
                               reply(status="stuck")]
    sim.run()
    text = str(sim.notify.call_args_list)
    assert "holding unknown" in text and "measured 0.00 mm" in text
    assert "fingers did not close" not in text
    assert "None" in text


def test_driver_height_search_uses_piper_landing_predicate(monkeypatch):
    goal = piper_path.tcp(Q)
    goal[2, 3] = .25
    alts = planner.Alternatives(planner.Chain(lambda: None), Q, Q)
    def lands(arm_name, pose, joints):
        if pose[2, 3] >= .271:
            return planner.ik.Solution(np.array(Q[:6]), 0., 0.)
    monkeypatch.setattr(alts, "_lands", lands)
    heights = [p[2, 3] for p, label in alts.poses(goal) if label == "different height"]
    assert len(heights) == 1
    assert .271 <= heights[0] <= .275


@pytest.mark.skipif(not arm.planning.URDF.is_file(), reason="Requires Piper + Pika meshes")
def test_large_rotation_alternative_with_real_fk_and_geometry():
    from scipy.spatial.transform import Rotation
    q = np.array([-1.544773, .001431, -.001990, -.080966, .328331, .069167, .0003])
    goal = piper_path.tcp(q)
    goal[2, 3] += .1194
    goal[:3, :3] = Rotation.from_euler("z", 177.9, degrees=True).as_matrix() @ goal[:3, :3]
    routes = []

    def preview(route):
        piper_path.preview(route, lambda: None)
        routes.append(route)

    with pytest.raises(piper_path.GoalLimit, match="119.4 mm, 177.9 deg"):
        planner.plan(q, goal, "auto", lambda: None, preview, q)
    assert not routes
    command, note = planner.approach(q, goal, lambda: None, preview, q)
    assert command and "differs from original request" in note
    assert len(routes) == 1
    piper_path.check_goal(piper_path.tcp(q), piper_path.tcp(routes[0][-1]))


@pytest.fixture
def bowl_masks(monkeypatch):
    from bimanual_vla.rua.piper_vision import LocalMasks, Segment
    pixels = np.zeros((100, 120), bool)
    pixels[30:70, 40:80] = True
    segment = Mock(side_effect=lambda *a, **kw: [Segment(pixels.copy(), .95, (40, 30, 80, 70), 1600)])
    monkeypatch.setattr(LocalMasks, "health", lambda self: {"ok": True})
    monkeypatch.setattr(LocalMasks, "segment", segment)
    return segment


@pytest.mark.parametrize("bad,good", [("Right wrist", "head"), ("Overhead", "right_wrist")])
def test_single_valid_cloud_only(bowl_masks, bad, good):
    views = scene()
    views.frames[bad].points_xyz_m[30:60, 40:80] = np.nan
    views.matrices[bad][0, 3] = .3
    v = Vision(views, 1, Mock())
    try:
        obj = v.measure("black bowl")
        assert obj.found and obj.views == [good]
        assert list(obj.masks) == list(obj.frame_ids) == [good]
        assert abs(obj.center_xyz[0]) < .01 and obj.size[0] < .21
        assert bad in str(obj.notes)
    finally:
        v.close()


@pytest.mark.parametrize("mode", ["text", "mask", "still_missing", "no_match"])
def test_failed_measure_refreshes_once(sim, bowl_masks, monkeypatch, mode):
    capture = Mock(wraps=autonomy.capture)
    monkeypatch.setattr(autonomy, "capture", capture)
    original = rgbd.Views.measure
    first = []
    def measure(views, *args):
        if not first:
            first.append(views)
        if mode == "still_missing" or (mode != "no_match" and views is first[0]):
            raise rgbd.TargetDepthError("insufficient aligned depth")
        return original(views, *args)
    monkeypatch.setattr(rgbd.Views, "measure", measure)
    if mode == "no_match":
        bowl_masks.side_effect = lambda *a, **kw: []
    target = "robot.find('head','bowl')[0]" if mode == "mask" else "'bowl'"
    sim.replies.side_effect = [reply(f"obj=robot.measure({target}); print('new frame',obj.seq); "
                                     "robot.goto('right',by=[0,0,.008])"), reply(status="stuck")]
    sim.run()
    text = str(sim.notify.call_args_list)
    assert capture.call_count == 2, text
    assert "Measurement refreshed" in text
    if mode == "text":
        assert "new frame 2" in text and "Review them" in text
    elif mode == "mask":
        assert "Find the target again" in text
    else:
        assert bowl_masks.call_count == 4
    sim.execute.assert_not_called()


@pytest.mark.parametrize("missing", [True, False])
def test_startup_wrist_fallback(fake_masks, bowl_masks, monkeypatch, missing):
    seg = autonomy.segmentation
    if missing:
        monkeypatch.setattr(seg, "request", lambda *a: {"ok": True, "image_id": 1, "masks": []})
    views = scene()
    views.frames["Overhead"].points_xyz_m[:] = np.nan
    v = Vision(views, 1, Mock())
    try:
        det = seg.locate(views, [client.Target("bowl")], v.measure)
        assert not det.issues and "Right wrist only" in det.hint
        bowl_masks.side_effect = lambda *a, **kw: []
        det = seg.locate(views, [client.Target("bowl")], v.measure)
        assert det.issues and det.retryable
    finally:
        v.close()


def test_startup_retries_missing_target(sim, monkeypatch):
    missing = SimpleNamespace(hint="missing", issues=["depth missing"], retryable=True)
    found = SimpleNamespace(hint="found", issues=[])
    locate = Mock(side_effect=[missing, found])
    monkeypatch.setattr(autonomy.segmentation, "locate", locate)
    sim.replies.side_effect = [reply(status="stuck")]
    sim.run()
    assert locate.call_count == 2
    assert locate.call_args_list[0].args[0] is not locate.call_args_list[1].args[0]
    sim.execute.assert_not_called()


def test_waypoint_survives_read_only_cell_until_new_exposure(sim):
    sim.replies.side_effect = [
        reply("robot.goto('right',by=[.3,0,0],dry_run=True)"),
        reply("print(robot.state().right)"),
        reply("robot.look('all')"),
        reply(status="stuck"),
    ]
    sim.run()
    windows = [call.args[2]["messages"] for call in sim.replies.call_args_list]
    assert "single intermediate step" in str(windows[1][-1]["content"])
    assert "single intermediate step" in str(windows[2][-1]["content"])
    assert "single intermediate step" not in str(windows[3][-1]["content"])
    sim.execute.assert_not_called()


def test_stop_preserves_simultaneous_motion_fault(sim):
    def interrupted(*args):
        sim.stop.set()
        raise RuntimeError("Segment 1/15: tracking failed")
    sim.execute.side_effect = interrupted
    sim.replies.return_value = reply("robot.goto('right',by=[0,0,.006])")
    with pytest.raises(RuntimeError, match="Segment 1/15: tracking failed"):
        sim.run()
    assert sim.stop.is_set()
    sim.execute.assert_called_once()


@pytest.mark.parametrize("segmented", [False, True])
def test_ruckig_reference_limits_and_geometry(segmented, monkeypatch):
    from bimanual_vla.collection import gui
    monkeypatch.setattr(gui, "load_gui_preferences", lambda: {})
    config = piper_path.servo_settings()
    assert (config.hz, config.max_velocity, config.max_acceleration, config.max_jerk) == (100, 1.2, 8, 60)
    end = np.array(Q) + [.12, .6, -.4, .2, .3, -1.25, 0]
    route = np.linspace(Q, end, 33)
    commands = list(piper_path.samples(route, 1.2, False, config=config, segmented=segmented))
    points = np.array([point for _, point in commands])
    assert len(points) < (1000 if segmented else 150)
    np.testing.assert_array_equal(points[-1], end)
    for index, point in commands:
        step = route[index+1] - route[index]
        fraction = (point[5] - route[index, 5]) / step[5]
        assert -1e-9 <= fraction <= 1 + 1e-9
        np.testing.assert_allclose(point, route[index] + fraction * step, atol=1e-12)
    padded = np.vstack([Q, Q, Q, points, end, end])
    for order, limit in enumerate((1.2, 8., 60.), 1):
        assert np.max(abs(np.diff(padded, n=order, axis=0))) * config.hz**order <= limit + 1e-7
    if segmented:
        assert all(np.any(np.all(points == knot, axis=1)) for knot in route[1:])
    else:
        slower = list(piper_path.samples(route, 1.2, True, config=config))
        assert len(slower) > len(points)


def test_ruckig_preserves_corner_and_driver_cap():
    from bimanual_vla.deployment.servo import ServoConfig
    route = np.tile(Q, (3, 1))
    route[1:, 0] += .04
    route[2, 1] += .04
    points = np.array([p for _, p in piper_path.samples(route, .1, False, config=ServoConfig())])
    assert any(np.array_equal(p, route[1]) for p in points)
    assert np.all((points[:, 1] == route[0, 1]) | (points[:, 0] == route[1, 0]))
    assert np.max(abs(np.diff(points, axis=0))) <= .001 + 1e-12


def test_ruckig_saved_limits(monkeypatch):
    from bimanual_vla.collection import gui
    prefs = dict(inference_joint_max_speed_rad_s="0.5", inference_joint_max_acceleration_rad_s2="4",
                 inference_joint_max_jerk_rad_s3="90", inference_joint_jerk_limit_enabled=False)
    monkeypatch.setattr(gui, "load_gui_preferences", lambda: prefs)
    config = piper_path.servo_settings()
    assert (config.max_velocity, config.max_acceleration, config.max_jerk) == (.5, 4, 60)
    assert config.jerk_limit_enabled
    prefs["inference_joint_max_speed_rad_s"] = "nan"
    with pytest.raises(ValueError, match="inference_joint_max_speed"):
        piper_path.servo_settings()


def test_gripper_keeps_separate_speed_limit():
    route = piper_path.grip(Q, "close")
    points = np.array([p for _, p in piper_path.samples(route, None, False)])
    assert np.max(abs(np.diff(points[:, 6]))) * 50 <= .003
    assert np.all(points[:, :6] == route[0, :6])
    np.testing.assert_allclose(points[-1], route[-1])


def test_sender_waits_for_previous_can_echo_within_tick(monkeypatch):
    mock_motion_feedback(monkeypatch)
    clock = [0.]
    sent = []
    q = np.array(Q)
    def wait(delay):
        clock[0] += delay
        return False

    def feedback(name):
        if sent and clock[0] - sent[-1] < .004:
            raise RuntimeError("Simulated late local control frame")
        return q.copy()

    def joints(*values):
        sent.append(clock[0])
        clock[0] += .001  # SDK latency is inside the tick
        q[:6] = np.asarray(values) / arm.RAD_FACTOR

    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    driver.JointCtrl.side_effect = joints
    stop = Mock(wait=wait)
    monkeypatch.setattr(arm, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(arm, "feedback", feedback)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    obs = arm.Observation(ID, 0., Q, 1, scene())
    route = np.tile(Q, (4, 1))
    route[:, 0] += np.arange(4) * .0001
    arm._send_segment(obs, route, driver, None, stop, q.copy(), list(enumerate(route[1:])),
                      SimpleNamespace(hz=100), collision_check=False)
    np.testing.assert_allclose(sent, [.01, .02, .03])


def test_curved_ik_clock_rechecks_quantized_reference(monkeypatch):
    from bimanual_vla.deployment.servo import ServoConfig
    q = np.r_[np.deg2rad([-83.62, 58.949, -40.8, 1.369, 45.083, -52.361]), .0002]
    goal = piper_path.tcp(q)
    goal[:3, 3] = [.019, -.242, .136]
    goal[:3, :3] = planner.rotation_of(41, -175, -15)
    route = piper_path.line(q, goal, lambda: None)
    cfg = ServoConfig()
    checks = Mock()
    monkeypatch.setattr(arm.planning, "check_route", checks)
    args = route, 1.2, False, cfg, arm.NOMINAL_JOINT_LIMITS_RAD, lambda: None
    commands = piper_path.checked_commands(*args)
    segmented = list(piper_path.samples(route, 1.2, False, config=cfg, segmented=True))
    assert len(commands) < len(segmented) / 2
    refs = np.array([point for _, point in commands])
    np.testing.assert_array_equal(refs[-1], route[-1])
    checked = checks.call_args.args[0]
    np.testing.assert_allclose(checked[1:, :6], np.rint(refs[:, :6]*arm.RAD_FACTOR)/arm.RAD_FACTOR)
    padded = np.vstack([q, q, q, refs, route[-1], route[-1]])
    for order, limit in enumerate((1.2, 8., 60.), 1):
        assert np.max(abs(np.diff(padded, n=order, axis=0))) * cfg.hz**order <= limit + 1e-7
    checks.side_effect = ValueError("Smoothed route blocked")
    with pytest.raises(ValueError, match="Smoothed route blocked"):
        piper_path.checked_commands(*args)


def test_piper_ik_excludes_urdf_incompatible_wrist():
    if not arm.planning.URDF.exists():
        pytest.skip("Piper/Pika mesh cache unavailable")
    q = np.array([-1.40443154, 1.44134526, -1.01948172, .012409291, .985692149, -1.512066, .0002])
    target = q.copy()
    target[5] = -2.15
    arm.check_limits(target, arm.NOMINAL_JOINT_LIMITS_RAD)
    chain = planner.Chain(lambda: None)
    assert chain.within_range(q[:6])
    assert not chain.within_range(target[:6])
    assert chain.low[5] == arm.planning.robot()[0].lowerPositionLimit[5]
    assert np.all(chain.low >= arm.NOMINAL_JOINT_LIMITS_RAD[:, 0])
    assert np.all(chain.high <= arm.NOMINAL_JOINT_LIMITS_RAD[:, 1])
    for sol in chain.search(q, piper_path.tcp(target), q):
        assert chain.within_range(sol.q)


@pytest.mark.parametrize("lag", [0, 1, 2])
def test_delayed_ruckig_tracking(lag):
    start = np.asarray(Q)
    end = start.copy()
    end[5] += .4
    route = np.linspace(start, end, 12)
    samples = [start] + [p for _, p in piper_path.samples(route, 1.2, False)]
    tracker = arm.JointTracking(start)
    for i, target in enumerate(samples[1:], 1):
        actual = samples[max(0, i-lag)]
        reader = SimpleNamespace(command_time=i*.01, joint_time=i*.01+.007)
        assert tracker.ready(actual, target, reader, "Motion", samples[min(i+1, len(samples)-1)])


def test_tracking_requires_a_single_coherent_pose():
    start = np.asarray(Q)
    first, second, mixed = start.copy(), start.copy(), start.copy()
    first[1] += .02
    second[0] += .02
    tracker = arm.JointTracking(start)
    assert tracker.ready(first, first, SimpleNamespace(command_time=1., joint_time=1.005), "Motion")
    assert not tracker.ready(mixed, second, SimpleNamespace(command_time=1.01, joint_time=1.015), "Motion")


def test_tracking_hold_does_not_renew_old_command():
    start = np.asarray(Q)
    target = start.copy()
    target[5] += .02
    tracker = arm.JointTracking(start)
    assert tracker.ready(start, start, SimpleNamespace(command_time=1., joint_time=1.005), "Motion")
    assert tracker.ready(start, target, SimpleNamespace(command_time=1.01, joint_time=1.015), "Motion")
    for t in (1.025, 1.035):
        assert not tracker.ready(start, target, SimpleNamespace(command_time=1.01, joint_time=t), "Motion")
    with pytest.raises(RuntimeError, match=r"Motion tracking error J6: .*0.02000 rad.*no progress"):
        tracker.ready(start, target, SimpleNamespace(command_time=1.01, joint_time=1.045), "Motion")


@pytest.mark.parametrize("case", ["recover", "blocked", "large", "grip", "stop", "final"])
def test_tracking_hold_never_advances_without_feedback(monkeypatch, case):
    mock_motion_feedback(monkeypatch)
    q = np.array(Q)
    route = np.tile(Q, (4, 1))
    route[:, 0] += np.arange(4) * .003
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    sends = []
    reads = 0
    stopped = False

    def send(*values):
        sends.append((reads, values))
        q[:6] = np.asarray(values) / arm.RAD_FACTOR

    def receive(name):
        nonlocal reads, stopped
        reads += 1
        actual = q.copy()
        if len(sends) == 1:
            if case in ("blocked", "stop") or (case == "recover" and reads <= 4):
                actual[5] -= .018
            if case == "stop":
                stopped = True
            if case == "large":
                actual[3] -= .05
            if case == "grip":
                actual[6] += .002
        if case == "final" and len(sends) == 3:
            actual[2] -= .004
        return actual

    driver.JointCtrl.side_effect = send
    monkeypatch.setattr(arm, "feedback", receive)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    obs = arm.Observation(ID, time.monotonic(), Q, 1, scene())
    stop = SimpleNamespace(check=lambda: None, wait=lambda t: stopped)
    args = (obs, route, driver, None, stop, q.copy(), list(enumerate(route[1:])), SimpleNamespace(hz=100))
    if case == "recover":
        arm._send_segment(*args, collision_check=False)
        assert [tick for tick, _ in sends] == [2, 5, 6]
        assert [int(v[0]) for _, v in sends] == list(np.rint(route[1:, 0]*arm.RAD_FACTOR))
    else:
        message = {"blocked": "Motion tick 2/3 tracking error J6", "large": "tracking error J4",
                   "grip": "gripper tracking error", "stop": "Stopped sending",
                   "final": "Final endpoint tracking error J3"}[case]
        with pytest.raises(RuntimeError, match=message):
            arm._send_segment(*args, collision_check=False)
        assert len(sends) == (3 if case == "final" else 1)
        if case in ("large", "grip"):
            assert reads == 3


def test_reverse_motion_does_not_match_future_or_expired_pose():
    start = np.asarray(Q)
    target = start.copy()
    target[3] += .02
    tracker = arm.JointTracking(start)
    assert tracker.ready(start, start, SimpleNamespace(command_time=1., joint_time=1.005), "Motion")
    reverse = start.copy()
    reverse[3] -= .01
    assert not tracker.ready(reverse, target, SimpleNamespace(command_time=1.03, joint_time=1.035), "Motion")
    with pytest.raises(RuntimeError, match="repeated joint feedback"):
        tracker.ready(reverse, target, SimpleNamespace(command_time=1.03, joint_time=1.035), "Motion")
    with pytest.raises(RuntimeError, match="predates"):
        arm.JointTracking(start).ready(target, target, SimpleNamespace(command_time=2., joint_time=1.99), "Motion")


def test_tracking_holds_before_sending_excessive_lead():
    start = np.asarray(Q)
    target, upcoming = start.copy(), start.copy()
    target[0], upcoming[0] = .026, .038
    tracker = arm.JointTracking(start)
    assert tracker.ready(start, start, SimpleNamespace(command_time=1., joint_time=1.005), "Motion")
    assert not tracker.ready(start, target, SimpleNamespace(command_time=1.02, joint_time=1.025),
                             "Motion", upcoming)
    assert tracker.ready(target, target, SimpleNamespace(command_time=1.02, joint_time=1.035),
                         "Motion", upcoming)


def test_delayed_j3_holds_then_finishes_without_skipping():
    # Synthetic 79-tick profile illustrating the previously rejected tick 19.
    start = np.array([-1.533, .108, 0., .59, .44, -.768, .0005])
    end = start.copy()
    end[2] -= .60
    from bimanual_vla.deployment.servo import ServoConfig
    route = np.linspace(start, end, 16)
    commands = [q for _, q in piper_path.samples(route, 1.2, False, config=ServoConfig())]
    assert len(commands) == 79
    tracker = arm.JointTracking(start)
    history = [start]
    issued = []
    sent = 0.
    for tick in range(1, 220):
        reader = SimpleNamespace(command_time=sent, joint_time=tick*.01-.0052)
        actual = history[max(0, len(history)-5)]
        last = history[-1]
        upcoming = commands[len(issued)]
        if tracker.ready(actual, last, reader, "Motion", upcoming):
            assert np.max(abs(upcoming-actual)) <= arm.MAX_LEAD_RAD
            sent = tick*.01
            issued.append(upcoming)
            history.append(upcoming)
        else:
            history.append(last)
        if len(issued) == len(commands):
            break
    assert len(history) > len(commands)+1
    np.testing.assert_array_equal(issued, commands)


def test_converging_hold_needs_latest_target_and_has_deadline():
    start = np.array(Q)
    goal = start.copy()
    goal[2] -= .030
    tracker = arm.JointTracking(start)
    for i in range(8):
        actual = start.copy()
        actual[2] -= i*.001
        reader = SimpleNamespace(command_time=2., joint_time=2.005+i*.01)
        assert not tracker.ready(actual, goal, reader, "Motion")
    reader.joint_time = 2.085
    with pytest.raises(RuntimeError, match=r"J3: .*catch-up timeout.*80.0 ms"):
        tracker.ready(actual, goal, reader, "Motion")


def test_catchup_recovers_after_more_than_three_samples():
    start = np.array(Q)
    goal = start.copy()
    goal[2] -= .03
    tracker = arm.JointTracking(start)
    for i in range(6):
        actual = start.copy()
        actual[2] -= i*.004
        reader = SimpleNamespace(command_time=2., joint_time=2.005+i*.01)
        assert tracker.ready(actual, goal, reader, "Motion") == (i == 5)
    assert tracker.blocked == 0


def test_progress_of_one_joint_cannot_hide_stalled_sibling():
    start = np.array(Q)
    goal = start.copy()
    goal[1:3] += [.03, .02]
    tracker = arm.JointTracking(start)
    with pytest.raises(RuntimeError, match=r"J3: .*no progress"):
        for i in range(3):
            actual = start.copy()
            actual[1] += i*.002
            reader = SimpleNamespace(command_time=2., joint_time=2.005+i*.01)
            assert not tracker.ready(actual, goal, reader, "Motion")


def test_catchup_rejects_divergence():
    start = np.array(Q)
    goal = start.copy()
    goal[2] -= .02
    tracker = arm.JointTracking(start)
    reader = SimpleNamespace(command_time=2., joint_time=2.005)
    assert not tracker.ready(start, goal, reader, "Motion")
    reader.joint_time += .01
    start[2] += .004
    with pytest.raises(RuntimeError, match=r"J3: .*moving away"):
        tracker.ready(start, goal, reader, "Motion")


@pytest.mark.parametrize("start,actual", [(.040, .04110), (.043, .04110), (.040, .04085)])
def test_jaw_directed_progress_within_half_mm(start, actual):
    arm.verify_opening(start, .04135, actual)


@pytest.mark.parametrize("actual", [.04110, .041, .04084, .04186])
def test_jaw_near_target_still_requires_directed_progress(actual):
    with pytest.raises(RuntimeError, match="directed progress"):
        arm.verify_opening(.04110, .04135, actual)


@pytest.mark.parametrize("case", ["reported", "blocked", "late", "unstable", "stop"])
def test_jaw_settling_in_sender(monkeypatch, case):
    import struct
    reader = mock_motion_feedback(monkeypatch)
    original = reader.read
    def with_effort():
        frames = original()
        frames[0x2a8] = frames[0x2a8][:4] + struct.pack(">h", -126) + frames[0x2a8][6:]
        return frames
    reader.read = with_effort
    q = np.array(Q)
    q[6] = .043
    route = np.tile(q, (2, 1))
    route[1, 6] = .04135
    commands = list(piper_path.samples(route, None, False))
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    ticks = 0
    def read(name):
        nonlocal ticks
        actual = q.copy()
        if driver.GripperCtrl.call_count == len(commands):
            ticks += 1
            actual[6] = .04110
            if case in ("late", "stop") and ticks <= 23:
                actual[6] = .042
            if case == "unstable" and ticks % 2:
                actual[6] = .04150
        return actual
    def grip(pos, *args):
        if case != "blocked":
            q[6] = pos / arm.GRIPPER_FACTOR
    driver.GripperCtrl.side_effect = grip
    monkeypatch.setattr(arm, "feedback", read)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    obs = arm.Observation(ID, time.monotonic(), tuple(q), 1, scene())
    stop = SimpleNamespace(check=lambda: None, wait=lambda t: case == "stop" and ticks >= 21)
    args = (obs, route, driver, None, stop, q.copy(), commands, None)
    if case in ("reported", "late"):
        final = arm._send_segment(*args, collision_check=False)
        assert final[6] == pytest.approx(.04110)
        assert ticks == (44 if case == "late" else 22)
    else:
        reason = {"blocked": r"stalled.*Closing.*43.00 mm.*-0.126 N·m.*Holding unknown",
                  "unstable": "not stable", "stop": "Stopped before feedback"}[case]
        with pytest.raises(RuntimeError, match=reason):
            arm._send_segment(*args, collision_check=False)
    if case == "blocked":
        assert driver.GripperCtrl.call_count < len(commands)
    else:
        assert driver.GripperCtrl.call_count == len(commands)
    driver.JointCtrl.assert_not_called()


@pytest.mark.parametrize("case", ["intermediate", "pending_flag", "late", "final", "unstable", "moving"])
def test_tcp_settling_keeps_final_precision(monkeypatch, case):
    reader = mock_motion_feedback(monkeypatch)
    if case in ("moving", "pending_flag"):
        original = reader.read

        def moving():
            frames = original()
            frames[0x2A1] = bytes([1, 0, 1, 0, 1, 0, 0, 0])
            return frames

        reader.read = moving
        if case == "moving":
            reader.motor_speeds = lambda: (.03,)*6
    q = np.array(Q)
    route = np.tile(q, (2, 1))
    route[1, 2] += .004
    tcp = piper_path.tcp(route[1])[:3, 3]
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    ticks = 0
    def read(name):
        nonlocal ticks
        if not driver.JointCtrl.called:
            return q
        ticks += 1
        result = route[1].copy()
        if case != "late" or ticks <= 23:
            result[2] -= .0015 if case != "unstable" else .0013 + .00045*(ticks % 2)
            assert .0005 < np.linalg.norm(piper_path.tcp(result)[:3, 3]-tcp) < .001
        return result
    monkeypatch.setattr(arm, "feedback", read)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    obs = arm.Observation(ID, time.monotonic(), Q, 1, scene())
    stop = SimpleNamespace(check=lambda: None, wait=lambda t: False)
    args = (obs, route, driver, None, stop, q.copy(), [(0, route[1])], SimpleNamespace(hz=100))
    if case == "moving":
        with pytest.raises(RuntimeError, match="motion_status=1"):
            arm._send_segment(*args, collision_check=False, intermediate=True)
    elif case == "unstable":
        with pytest.raises(RuntimeError) as exc:
            arm._send_segment(*args, collision_check=False)
        assert not isinstance(exc.value, arm.SettledTCPMiss)
    elif case == "final":
        with pytest.raises(arm.SettledTCPMiss, match=r"TCP final endpoint.*0.50 mm.*target.*measured"):
            arm._send_segment(*args, collision_check=False)
    else:
        arm._send_segment(*args, collision_check=False, intermediate=case in ("intermediate", "pending_flag"))
        assert ticks in ((22, 23) if case in ("intermediate", "pending_flag") else (45, 46))
    driver.JointCtrl.assert_called_once()


def simulate_tcp_miss(sim, *, error_mm=.553, drift=0.):
    def miss(obs, route, *args, **kwargs):
        final = route[-1].copy()
        xyz = piper_path.tcp(final)[:3, 3]
        final[2] -= .001
        mm = np.linalg.norm(piper_path.tcp(final)[:3, 3]-xyz)*1000
        final[2] = route[-1, 2] - .001 * error_mm / mm
        sim.q = final.copy()
        sim.q[2] += drift
        raise arm.SettledTCPMiss("simulated stable endpoint", final)
    sim.execute.side_effect = miss


@pytest.mark.parametrize("millimetres", [.553, 1.035])
def test_tcp_miss_replans_from_measured_pose(sim, millimetres):
    original = sim.execute.side_effect
    simulate_tcp_miss(sim, error_mm=millimetres)
    def replan(*args):
        sim.execute.assert_called_once()
        prompt = str(args[2]["messages"])
        images = args[2]["messages"][-1]["content"]
        assert sum(part["type"] == "image_url" for part in images) == 2
        assert f"{millimetres:.3f} mm" in prompt and "Movement occurred" in prompt
        assert "No movement." not in prompt
        sim.execute.side_effect = original
        return reply("robot.goto('right',by=[0,0,.006])")
    iterator = iter([reply("robot.goto('right',by=[0,0,.008]); robot.gripper('right',.5)"),
                     replan, reply(), reply()])
    def response(*args):
        item = next(iterator)
        return item(*args) if callable(item) else item
    sim.replies.side_effect = response
    assert "1 verified" in sim.run(collision_check=False)
    first, second = sim.execute.call_args_list
    assert not np.array_equal(first.args[1][-1], second.args[1][0])
    assert "0 verified" in str(sim.notify.call_args_list)


@pytest.mark.parametrize("case,reason", [
    ("twice", "Two consecutive"), ("drift", "Endpoint drift"),
    ("completion", "unverified goto"), ("large", "Settled endpoint tracking error")])
def test_tcp_miss_stop_conditions(sim, case, reason):
    simulate_tcp_miss(sim, drift=.0004 if case == "drift" else 0.,
                      error_mm=2.05 if case == "large" else .553)
    move = reply("robot.goto('right',by=[0,0,.008])")
    sim.replies.side_effect = [move, reply("robot.gripper('right',.5)"),
                               reply() if case == "completion" else move]
    with pytest.raises(RuntimeError, match=reason):
        sim.run()
    assert sim.execute.call_count == (2 if case == "twice" else 1)


@pytest.mark.parametrize("case", ["waypoint", "stale", "different"])
def test_tcp_waypoint_requires_checked_route_and_same_observation(sim, case):
    simulate_tcp_miss(sim)
    steps = [reply("robot.goto('right',by=[0,0,.201],dry_run=True)")]
    if case == "stale":
        steps.append(reply("robot.look('all')"))
    step = .008 if case == "different" else .1005
    sim.replies.side_effect = steps + [reply(f"robot.goto('right',by=[0,0,{step}])"), reply(status="stuck")]
    result = sim.run()
    sim.execute.assert_called_once()
    assert ("1 verified" if case == "waypoint" else "0 verified") in result


def test_j2_zero_offset_cannot_override_driver_limits(monkeypatch):
    q = np.r_[np.deg2rad([-87.901, -.113, -6.496, .797, 25.76, 3.009]), .0006]
    limits = arm.NOMINAL_JOINT_LIMITS_RAD
    arm.check_limits(q, limits, measured=True)
    with pytest.raises(ValueError, match="J2 -0.1130"):
        arm.check_limits(q, limits)
    for joint, value in [(1, np.deg2rad(-1.001)), (2, np.deg2rad(1.001)), (6, .071)]:
        wrong = q.copy()
        wrong[joint] = value
        with pytest.raises(ValueError):
            arm.check_limits(wrong, limits, measured=True)
    goal = q.copy()
    goal[1] = .01
    assert arm.planning.check_route([q, goal], None) > 0
    with pytest.raises(ValueError, match="joint2"):
        arm.planning.check_route([goal, q], None)
    driver = Mock()
    driver._vla_joint_limits = limits
    driver.GetCanName.return_value = ID[1]
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "feedback", lambda _: q.copy())
    monkeypatch.setattr(arm, "effective_speed", lambda *a, **kw: .04)
    obs = arm.Observation(ID, time.monotonic(), tuple(q), 1, scene())
    for depth in (True, False):
        with pytest.raises(ValueError if not depth else RuntimeError, match="driver limits: J2"):
            arm._follow_route(obs, np.array([q, goal]), driver, None, autonomy.RunGuard(),
                              False, collision_check=depth)
    driver.JointCtrl.assert_not_called()
    driver.ModeCtrl.assert_not_called()


@pytest.mark.parametrize("offset", [-97, -113, -151, 0])
@pytest.mark.parametrize("depth", [True, False])
def test_inward_startup(monkeypatch, offset, depth):
    mock_motion_feedback(monkeypatch)
    q = np.r_[np.array([-87901, offset, -6496, 797, 25760, 3009])/arm.RAD_FACTOR, .0006]
    if offset in (-151, 0):
        # Recorded startup in 1798514746620478177, plus isolated J3.
        q = np.r_[np.array([-88006, offset, 372, -751, 19198, 1054])/arm.RAD_FACTOR, .0005]
    goal = q.copy()
    goal[1] = .01
    if q[2] > 0:
        goal[2] = -.01
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD.copy()
    driver._vla_joint_limits[1, 0] = np.deg2rad(-.5)  # synthetic hardware range
    driver.GetCanName.return_value = ID[1]

    def send(*raw):
        q[:6] = np.asarray(raw)/arm.RAD_FACTOR

    def fresh():
        time.sleep(.01)
        views = scene()
        views.arm = ID[0]
        return views

    driver.JointCtrl.side_effect = send
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "feedback", lambda _: q.copy())
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda _: ID[2])
    monkeypatch.setattr(arm, "effective_speed", lambda *a, **kw: .04)
    monkeypatch.setattr(arm, "scene_cloud", lambda _: None)
    stop = autonomy.RunGuard()
    monkeypatch.setattr(stop, "wait", lambda _: False)
    obs = arm.Observation(ID, time.monotonic(), tuple(q), 1, scene())
    if q[2] > 0:
        with pytest.raises(RuntimeError if depth else ValueError, match="driver limits: J3"):
            arm._follow_route(obs, np.array([q, goal]), driver, None, stop, False, collision_check=depth)
        driver.JointCtrl.assert_not_called()
        driver.ModeCtrl.assert_not_called()
        driver._vla_joint_limits[2, 1] = np.deg2rad(.5)
    result = arm._follow_route(obs, np.array([q, goal]), driver, SimpleNamespace(fresh=fresh),
                               stop, False, collision_check=depth)
    refs = [call.args[1] for call in driver.JointCtrl.call_args_list]
    if offset:
        assert offset <= refs[0] < 0 < refs[-1]
    if offset in (-151, 0):
        j3 = [call.args[2] for call in driver.JointCtrl.call_args_list]
        assert 372 >= j3[0] > 0 > j3[-1]
        assert np.all(np.diff(j3) <= 0)
    assert np.all(np.diff(refs) >= 0)
    np.testing.assert_allclose(result, goal, atol=.00002)


def test_j2_startup_no_reentry_or_negative_goal():
    from bimanual_vla.rua.piper_limits import check_reference
    limits = arm.NOMINAL_JOINT_LIMITS_RAD
    driver = limits.copy()
    driver[1, 0] = np.deg2rad(-.5)
    start = np.r_[np.deg2rad([-87.901, -.113, -6.496, .797, 25.76, 3.009]), .0006]
    mid = start.copy()
    mid[1] *= .5
    goal = start.copy()
    goal[1] = .01
    for previous in (mid, goal):
        with pytest.raises(ValueError, match="J2"):
            check_reference(start, limits, previous, driver, "test")
        with pytest.raises(ValueError, match="joint2"):
            arm.planning.check_route([previous, start, goal], None, startup=True)
    with pytest.raises(ValueError, match="missing driver"):
        check_reference(mid, limits, start, None, "test")
    with pytest.raises(ValueError, match="joint2"):
        arm.planning.check_route([start, mid], None, startup=True)
    with pytest.raises(ValueError, match="joint2"):
        arm.planning.check_route([start, mid, goal], None)


def test_actual_gripper_limits_and_timing():
    assert arm.GRIPPER_MAX_M == pytest.approx(.070)
    assert piper_path.grip(Q, .5)[-1, 6] == pytest.approx(.035)
    for width in [.0002, .001, .0025, .0045]:
        path = piper_path.grip(Q, (Q[6]+width)/arm.GRIPPER_MAX_M)
        commands = list(piper_path.samples(path, None, False))
        pts = np.vstack([Q, *(v for _, v in commands)])
        assert np.max(abs(np.diff(pts[:, 6]))) * 50 <= .003
        if width == .0002:
            assert len(commands) == 20


def test_format_retry_never_dispatches_invalid_call(sim):
    invalid = reply("robot.gripper('right',.4)")
    invalid["tool_calls"][0]["function"]["arguments"] = "{"
    sim.replies.side_effect = [invalid, reply(status="stuck")]
    sim.run()
    assert sim.replies.call_count == 2
    sim.execute.assert_not_called()


@pytest.mark.parametrize("code", ["robot.goto('right',by=[0,0,0])",
                                  "robot.gripper('right',.2857142857)"])
def test_below_resolution_returns_to_model(sim, code):
    sim.replies.side_effect = [reply(code), reply(status="stuck")]
    assert "0 verified" in sim.run()
    sim.execute.assert_not_called()


def test_missing_target_after_movement_reacquires_without_resending(sim, monkeypatch):
    ok = SimpleNamespace(hint="found", issues=[])
    lost = SimpleNamespace(hint="absent", issues=["target depth"], retryable=True)
    locate = Mock(side_effect=[ok, lost, lost, ok])
    monkeypatch.setattr(autonomy.segmentation, "locate", locate)
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.008])"), reply(status="stuck")]
    assert "1 verified" in sim.run()
    assert locate.call_count == 4
    sim.execute.assert_called_once()
    from pathlib import Path
    log = Path(sim.stop.motion_log)
    assert log.stat().st_mode & 0o777 == 0o600
    assert "secret" not in log.read_text()
    assert '"stage": "endpoint"' in log.read_text()


def test_snapshot_expiry_discards_old_action(sim, monkeypatch):
    monkeypatch.setattr(autonomy, "recheck", Mock(side_effect=[arm.SnapshotExpired("expired"), "", "", ""]))
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.008])"), reply(status="stuck")]
    sim.run()
    sim.execute.assert_not_called()
    assert "Previous route discarded" in str(sim.replies.call_args_list[-1])


def test_converging_timeout_discards_remaining_commands(monkeypatch):
    mock_motion_feedback(monkeypatch)
    q = np.array(Q)
    route = np.tile(q, (3, 1))
    route[1:, 2] -= [.03, .035]
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    reads = 0
    def feedback(name):
        nonlocal reads
        if not driver.JointCtrl.called:
            return q.copy()
        reads += 1
        actual = q.copy()
        actual[2] -= min(.03, reads * .001 if reads <= 9 else .03)
        return actual
    monkeypatch.setattr(arm, "feedback", feedback)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    stop = SimpleNamespace(check=lambda: None, wait=lambda t: False)
    obs = arm.Observation(ID, time.monotonic(), Q, 1, scene())
    with pytest.raises(arm.SettledHold, match="catch-up timeout") as info:
        arm._send_segment(obs, route, driver, None, stop, q, list(enumerate(route[1:])),
                          SimpleNamespace(hz=100), collision_check=False)
    np.testing.assert_allclose(info.value.actual, route[1], atol=.00002)
    driver.JointCtrl.assert_called_once()


@pytest.mark.parametrize("near", [False, True])
def test_partial_hold_reobserves_and_blocks_gripper(sim, near):
    def held(obs, route, *args):
        sim.q = route[1].copy()
        if near:
            assert arm.PAUSE_REVIEW.get()
            sim.q[5] += .0038
            raise arm.PauseReplan("near miss", sim.q, route[1])
        raise arm.SettledHold("converging timeout", sim.q, sim.q)
    sim.execute.side_effect = held
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.016])"),
                               reply("robot.gripper('right','close')"), reply(status="stuck")]
    assert "0 verified" in sim.run()
    assert "unsent trajectory discarded" in str(sim.replies.call_args_list[1])
    sim.execute.assert_called_once()


def test_reobservation_bound_does_not_increase_acceptance(monkeypatch):
    def pose(mm):
        matrix = np.eye(4)
        matrix[0, 3] = mm / 1000
        return matrix
    monkeypatch.setattr(piper_path, "tcp", pose)
    for mm in (1.035, 2.0):
        with pytest.raises(piper_path.TCPNearMiss):
            piper_path.verify_tcp(mm, 0.)
        with pytest.raises(RuntimeError, match="1.00 mm"):
            piper_path.verify_tcp(mm, 0., intermediate=True)
        piper_path.verify_tcp(mm, 0., reobserve=True)
    with pytest.raises(RuntimeError, match="2.00 mm"):
        piper_path.verify_tcp(2.001, 0., reobserve=True)


def test_hardware_fault_cannot_become_planner_alternative(sim, monkeypatch):
    monkeypatch.setattr(planner, "plan", Mock(side_effect=planner.RuntimeHardwareFault("driver failed")))
    sim.replies.return_value = reply("robot.goto('right',by=[0,0,.008],dry_run=True)")
    with pytest.raises(RuntimeError, match="driver failed"):
        sim.run()
    sim.replies.assert_called_once()
    sim.execute.assert_not_called()


def test_episode_writer_reuse_and_stationary_grip(monkeypatch, tmp_path):
    monkeypatch.setattr(arm, "tx_count", lambda _: 1)
    from bimanual_vla.rua import piper_servo, motion_log
    from pathlib import Path
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    mock_motion_feedback(monkeypatch)
    q = np.array(Q)
    q[:6] = np.rint(q[:6]*arm.RAD_FACTOR)/arm.RAD_FACTOR
    driver = Mock()
    driver.GetCanName.return_value = ID[1]
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD.copy()
    threads = set()

    def joint(*raw):
        threads.add(threading.get_ident())
        q[:6] = np.array(raw)/arm.RAD_FACTOR

    driver.JointCtrl.side_effect = joint
    driver.GripperCtrl.side_effect = lambda width, *args: q.__setitem__(6, width/arm.GRIPPER_FACTOR)
    connect, query = Mock(return_value=driver), Mock()
    monkeypatch.setattr(arm, "connect_piper", connect)
    monkeypatch.setattr(piper_servo, "query_limits", query)
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "feedback", lambda _: q.copy())
    monkeypatch.setattr(arm, "verify", Mock())
    monkeypatch.setattr(arm, "competing_controller_processes", lambda: [])
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda _: ID[2])
    monkeypatch.setattr(arm, "effective_speed", lambda *a, **kw: .3)
    writer = piper_servo.EpisodeWriter(ID)
    stop = SimpleNamespace(writer=writer, check=lambda: None, wait=lambda t: False)
    preview = Mock(wraps=piper_path.preview)
    monkeypatch.setattr(piper_path, "preview", preview)
    with motion_log.session(stop):
        try:
            writer.prepare_limits(stop)
            obs = arm.Observation(ID, time.monotonic(), tuple(q), 1, scene())
            route = piper_path.grip(q, .022/arm.GRIPPER_MAX_M)
            preview(route, stop.check)
            writer.checked(obs, route)
            motion_log.pictures(obs.scene, "before")
            arm.execute_route(obs, route, None, stop, collision_check=False)
            assert preview.call_count == 1
            assert driver.JointCtrl.call_count == driver.GripperCtrl.call_count > 1
            assert len({call.args for call in driver.JointCtrl.call_args_list}) == 1
            obs = arm.Observation(ID, time.monotonic(), tuple(q), 2, scene())
            route = np.tile(q, (2, 1))
            route[1, 0] += .01
            writer.checked(obs, route)
            route[1, 0] += .001
            driver.GripperCtrl.reset_mock()
            arm.execute_route(obs, route, None, stop, collision_check=False)
            assert preview.call_count == 3  # changed route plus quantized stream
            assert driver.GripperCtrl.called
            assert {c.args[0] for c in driver.GripperCtrl.call_args_list} == {22000}
        finally:
            writer.close()
    connect.assert_called_once()
    assert query.call_count == 2
    driver.DisconnectPort.assert_called_once()
    assert len(threads) == 1 and threading.get_ident() not in threads
    log = Path(stop.motion_log)
    assert log.with_suffix(".0.jpg").stat().st_mode & 0o777 == 0o600
    records = list(map(json.loads, log.read_text().splitlines()))
    assert sum(r["stage"] == "tick" for r in records) > 64
    profiles = [r for r in records if r["stage"] == "adaptive_speed"]
    assert len(profiles) == 1 and profiles[0]["selected"] == .3
    assert writer.adaptive.peak_lead > 0
    summary = motion_log.replay(records)
    assert summary["published"] == driver.JointCtrl.call_count
    assert summary["segments"] == 2 and summary["holds"] == 0
    assert records[-1]["stage"] == "summary"


@pytest.mark.parametrize("lag", [4, 5])
def test_rua_profile_avoids_stop_start_with_delayed_feedback(lag):
    from bimanual_vla.deployment.servo import ServoConfig
    from bimanual_vla.rua.piper_servo import tracking_speed
    cfg = ServoConfig()
    start = np.array(Q)
    end = start.copy()
    end[1] += .6
    route = np.linspace(start, end, 17)
    speed = tracking_speed(1.2, cfg, arm.MAX_LEAD_RAD, arm.MAX_LAG_S, gentle=True)
    assert tracking_speed(.04, cfg, arm.MAX_LEAD_RAD, arm.MAX_LAG_S, gentle=True) == .04
    tracking = arm.JointTracking(start)
    issued = [start]
    for tick, (_, ref) in enumerate(piper_path.samples(route, speed, False, config=cfg)):
        actual = issued[max(0, len(issued)-lag)]
        if tick:
            clock = SimpleNamespace(joint_time=tick*.01-.001, command_time=(tick-1)*.01)
            assert tracking.ready(actual, issued[-1], clock, "test", ref)
        issued.append(ref)
    np.testing.assert_allclose(issued[-1], end)


@pytest.mark.parametrize("lag", [2, 4, 5, 6])
def test_episode_speed_uses_feedback_between_checked_profiles(lag):
    from bimanual_vla.deployment.servo import ServoConfig
    from bimanual_vla.rua.piper_servo import AdaptiveSpeed
    cfg = ServoConfig()
    adaptive = AdaptiveSpeed()
    args = cfg, arm.MAX_LEAD_RAD, arm.MAX_LAG_S
    start = np.array(Q)
    end = start.copy()
    end[1] += .6
    speeds = []
    for _ in range(8):
        speed = adaptive.select(1.2, *args, gentle=False)
        speeds.append(speed)
        tracking = arm.JointTracking(start)
        tracking.adaptive = adaptive
        issued = [start]
        route = np.linspace(start, end, 17)
        for tick, (_, ref) in enumerate(piper_path.samples(route, speed, False, config=cfg)):
            actual = issued[max(0, len(issued)-lag)]
            if tick:
                clock = SimpleNamespace(joint_time=tick*.01-.005, command_time=(tick-1)*.01)
                assert tracking.ready(actual, issued[-1], clock, "test", ref)
            issued.append(ref)
        np.testing.assert_allclose(issued[-1], end)
        start, end = end, start
    assert speeds[0] == pytest.approx(.54)
    assert np.all(np.array(speeds[1:]) <= np.array(speeds[:-1])*1.15 + 1e-9)
    if lag == 2:
        assert speeds[-1] == pytest.approx(1.2)
    elif lag == 4:
        assert speeds[-1] == pytest.approx(.72, abs=.001)
    elif lag == 5:
        assert speeds[-1] == pytest.approx(.0324 / .055)
    else:
        assert speeds[-1] == pytest.approx(.54, abs=.001)
    assert adaptive.select(1.2, *args, gentle=True) <= .6
    assert adaptive.select(.04, *args, gentle=False) == .04


def test_episode_speed_reduces_on_excess_lead_even_with_few_samples():
    from bimanual_vla.deployment.servo import ServoConfig
    from bimanual_vla.rua.piper_servo import AdaptiveSpeed
    adaptive = AdaptiveSpeed()
    args = 1.2, ServoConfig(), arm.MAX_LEAD_RAD, arm.MAX_LAG_S
    initial = adaptive.select(*args, gentle=False)
    for _ in range(7):
        adaptive.observe(.01, .01, .005)
    assert adaptive.select(*args, gentle=False) == initial
    adaptive.observe(.047, .038, .005)
    reduced = adaptive.select(*args, gentle=False)
    assert reduced < initial
    assert adaptive.select(*args, gentle=False) == reduced
    assert AdaptiveSpeed().select(*args, gentle=False) == initial


def test_rim_support_and_local_review():
    from bimanual_vla.rua import piper_grasp
    y, x = np.indices((180, 180))
    radius = np.hypot(x-90, y-90)
    mask = radius <= 45
    z = np.where(mask, np.where(radius > 39, .04, .01), -.02)
    depth = .8-z
    raw = np.stack(((x-90)*depth/600, (y-90)*depth/600, depth), axis=-1)
    frame = SimpleNamespace(points_xyz_m=raw, intrinsics=(600, 600, 90, 90),
                            color_rgb=np.zeros((180, 180, 3), np.uint8))
    matrix = np.diag([1., -1., -1., 1.])
    matrix[2, 3] = .8
    views = rgbd.Views({"Overhead": frame}, {"Overhead": matrix})
    rim = piper_grasp.estimate(views, "Overhead", mask)
    assert rim.radius == pytest.approx(.057, abs=.002)
    assert rim.plane[2] == pytest.approx(-.02)
    assert "Too wide" in rim.hint()
    pose = np.eye(4)
    pose[:3, :3] = planner.rotation_of(90, 0, 0)
    pose[:3, 3] = [rim.radius, 0, .038]
    assert rim.check(pose, .04, [np.empty((0, 3)), views.cloud()]) is None
    assert "depth" in rim.check(pose, .04, [np.empty((0, 3))])
    pose[2, 3] = .09
    assert "height" in rim.check(pose, .04, [np.empty((0, 3)), views.cloud()])
    pose[0, 3] = 0
    assert "aligned" in rim.check(pose, .04, [np.empty((0, 3)), views.cloud()])
    assert piper_grasp.estimate(views, "Overhead", np.roll(mask, 50, axis=0)) is None


def test_unconfirmed_bowl_close_does_not_send(sim, monkeypatch):
    monkeypatch.setattr(client, "extract_targets", lambda *a: [client.Target("black bowl", "pick")])
    monkeypatch.setattr(autonomy.segmentation, "locate",
                        lambda *a: SimpleNamespace(issues=[], hint="uncertain", rims=()))
    sim.replies.side_effect = [reply("robot.gripper('right', 'close')"), reply(status="stuck")]
    assert "0 verified" in sim.run()
    sim.execute.assert_not_called()
    assert "Rim not confirmed" in str(sim.replies.call_args_list[-1])


def test_moved_rim_requires_new_observation(sim, monkeypatch):
    from bimanual_vla.rua.piper_grasp import Rim
    target = client.Target("black bowl", "pick")
    monkeypatch.setattr(client, "extract_targets", lambda *a: [target])

    def detection(x):
        rim = Rim(np.array([x, -.3]), .055, .04, np.array([0., 0., -.02]), 0.)
        return SimpleNamespace(issues=[], hint="bowl", rims=((target, rim),))

    monkeypatch.setattr(autonomy.segmentation, "locate",
                        Mock(side_effect=[detection(.1), detection(.115), detection(.115)]))
    sim.replies.side_effect = [reply("robot.gripper('right', 'close')"), reply(status="stuck")]
    assert "0 verified" in sim.run()
    sim.execute.assert_not_called()
    assert "Rim estimate changed" in str(sim.replies.call_args_list[-1])


@pytest.mark.parametrize("case", ["ordinary", "late", "busy", "near", "loaded", "stale", "stop"])
def test_writer_discards_remainder_after_feedback_pause(monkeypatch, case):
    reader = mock_motion_feedback(monkeypatch)
    original = reader.read

    def frames():
        data = original()
        if reads == 62 and case == "stale":
            raise RuntimeError("Stale CAN feedback")
        if case == "busy" or (case != "ordinary" and reads < 60):
            data[0x2A1] = bytes([1, 0, 1, 0, 1, 0, 0, 0])
        return data

    # Exercise late/stale/STOP using motor evidence, independently of byte 4.
    reader.motor_speeds = lambda: ((.03,)*6 if case == "busy" or
                                   (case != "ordinary" and reads < 60) else (0.,)*6)
    reader.read = frames
    start = np.array(Q)
    route = np.tile(start, (4, 1))
    route[:, 0] += np.arange(4)*.003
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    reads = 0

    def feedback(name):
        nonlocal reads
        reads += 1
        pose = route[1].copy() if driver.JointCtrl.called else start.copy()
        if reads in (3, 4):
            pose[5] -= .018
        if reads > 4 and case == "near":
            pose[5] += .0038
        return pose

    monkeypatch.setattr(arm, "feedback", feedback)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    stop = SimpleNamespace(writer=SimpleNamespace(jaw=None), wait=lambda t: False, check=lambda: None)
    obs = arm.Observation(ID, time.monotonic(), Q, 1, scene())
    token = arm.PAUSE_REVIEW.set(case not in ("ordinary", "loaded"))
    stop.wait = lambda t: reads == 62 and case == "stop"
    try:
        failure = {"busy": "still unsettled", "loaded": "still unsettled",
                   "stale": "Stale CAN", "stop": "Stopped before"}.get(case)
        with pytest.raises(RuntimeError if failure else arm.SettledHold,
                           match=failure or "Tracking pause") as result:
            arm._send_segment(obs, route, driver, None, stop, start, list(enumerate(route[1:])),
                              SimpleNamespace(hz=100), collision_check=False)
        if case == "near":
            assert isinstance(result.value, arm.PauseReplan) and result.value.next_knot is None
        if case in ("late", "near"):
            assert reads >= 79
        if case == "loaded":
            assert reads < 60
    finally:
        arm.PAUSE_REVIEW.reset(token)
    driver.JointCtrl.assert_called_once()


def test_zero_stops_recover_independently():
    from bimanual_vla.rua.piper_limits import check_inward, check_reference
    limits = arm.NOMINAL_JOINT_LIMITS_RAD
    driver = limits.copy()
    driver[1, 0], driver[2, 1] = np.deg2rad([-.5, .5])
    start = np.r_[np.deg2rad([-88.006, -.2, .5, -.751, 19.198, 1.054]), .0005]
    arm.check_limits(start, limits, measured=True)
    with pytest.raises(ValueError, match="J3"):
        arm.check_limits(np.r_[start[0], 0., start[2:]], limits, phase="Target")
    goal = start.copy()
    goal[1:3] = [.01, -.01]
    for index, other in ((1, 2), (2, 1)):
        mid = start.copy()
        mid[index] = 0.
        mid[other] *= .5
        check_reference(mid, limits, start, driver, "test")
        assert arm.planning.check_route([start, mid, goal], None, startup=True)
        bad = mid.copy()
        bad[index] = start[index]/2
        with pytest.raises(ValueError, match=f"J{index+1}"):
            check_inward(bad, mid, "test")
        with pytest.raises(ValueError, match=f"J{index+1}"):
            check_reference(bad, limits, start, driver, "test", actual=mid)
        with pytest.raises(ValueError, match=f"joint{index+1}"):
            arm.planning.check_route([start, mid, bad, goal], None, startup=True)
        with pytest.raises(ValueError, match=f"joint{other+1}"):
            arm.planning.check_route([start, mid], None, startup=True)


def _split_request():
    target = np.array(Q)
    target[5] += .95
    pose = piper_path.tcp(target)
    pitch, yaw, roll = planner.angles_of(pose[:3, :3])
    return (f"xyz={pose[:3, 3].tolist()}, pitch={pitch}, yaw={yaw}, roll={roll}", pose)


@pytest.mark.parametrize("case", ["preview", "execute", "blocked"])
def test_auto_absolute_split_checks_all_legs_before_first_command(sim, case):
    request, pose = _split_request()
    if case == "blocked":
        arm.planning.check_route.side_effect = [1, ValueError("second leg blocked")]
    sim.replies.side_effect = [
        reply(f"print(robot.goto('right', {request}, dry_run={case == 'preview'}))"),
        reply(status="stuck")]
    if case == "blocked":
        with pytest.raises(RuntimeError, match="second leg blocked"):
            sim.run()
        sim.execute.assert_not_called()
        return
    result = sim.run()
    assert "Auto split into 2" in str(sim.notify.call_args_list)
    if case == "preview":
        sim.execute.assert_not_called()
        assert arm.planning.check_route.call_count == 2
        return
    assert sim.execute.call_count == 2 and "1 verified" in result
    for call in sim.execute.call_args_list:
        obs, route = call.args[:2]
        np.testing.assert_array_equal(obs.q, route[0])
        piper_path.check_goal(piper_path.tcp(obs.q), piper_path.tcp(route[-1]))
    assert planner.matches_pose(piper_path.tcp(sim.q), pose)


@pytest.mark.parametrize("case", ["recover", "twice", "new_obstacle"])
def test_retime_only_once_from_verified_pose(sim, case):
    routes = []

    def pause(obs, route, live, stop, gentle):
        routes.append(route)
        if len(routes) == 1 or case == "twice":
            sim.q = (route[0]+route[1])/2
            if case == "new_obstacle":
                arm.planning.check_route.side_effect = [1, ValueError("continuation blocked")]
            raise arm.SettledHold("lead", sim.q, sim.q, next_knot=1)
        assert gentle
        assert np.array_equal(obs.q, route[0])
        np.testing.assert_array_equal(route[1:], routes[0][1:])
        sim.q = tuple(route[-1])
        return route[-1]

    sim.execute.side_effect = pause
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.016])"), reply(status="stuck")]
    if case == "new_obstacle":
        with pytest.raises(RuntimeError, match="continuation blocked"):
            sim.run()
        sim.execute.assert_called_once()
        return
    result = sim.run()
    assert sim.execute.call_count == 2
    assert ("1 verified" if case == "recover" else "0 verified") in result


def test_gripper_keyword_correction_does_not_mix_previous_traceback(sim):
    sim.execute.side_effect = RuntimeError("Gripper stalled")
    sim.replies.side_effect = [reply("robot.gripper('right', fraction=.55)"),
                               reply("robot.gripper('right', opening=.55)")]
    with pytest.raises(RuntimeError, match="Gripper stalled"):
        sim.run()
    assert "opening=..." in str(sim.replies.call_args_list[1])
    assert not sim.stop.last_error
    sim.execute.assert_called_once()


@pytest.mark.parametrize("case", ["recover", "coast", "persistent", "diverge", "stop", "sibling"])
def test_j5_startup_pauses_without_publishing(monkeypatch, case):
    mock_motion_feedback(monkeypatch)
    start = np.r_[np.array([-87381, 396, -156, 504, 19242, 437])/arm.RAD_FACTOR, .0006]
    last = np.r_[np.array([-87370, 520, -253, 504, 19298, 551])/arm.RAD_FACTOR, .0006]
    route = np.vstack((start, start + (last-start)*10))
    commands = [(0, start+(last-start)*i/6) for i in range(1, 10)]
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    reads = 0

    def feedback(name):
        nonlocal reads
        reads += 1
        count = driver.JointCtrl.call_count
        if count < 6:
            return start.copy()
        pose = last.copy()
        if reads < 19 or case == "persistent":
            pose[4] = (19993 if reads == 8 else 20001)/arm.RAD_FACTOR
        if case == "coast" and reads in (9, 10):
            pose[4] = 20098/arm.RAD_FACTOR
        if reads > 9 and case == "diverge":
            pose[4] = 20050/arm.RAD_FACTOR
        if reads > 9 and case == "sibling":
            pose[0] += .013
        return pose

    monkeypatch.setattr(arm, "feedback", feedback)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    stop = SimpleNamespace(writer=SimpleNamespace(jaw=None), check=lambda: None,
                           wait=lambda t: case == "stop" and reads >= 9)
    obs = arm.Observation(ID, time.monotonic(), tuple(start), 1, scene())
    expected = {"recover": "startup overshoot", "coast": "startup overshoot", "persistent": "tracking error|timed out",
                "diverge": "diverged", "stop": "Stopped", "sibling": "Multiple tracking"}
    with pytest.raises(RuntimeError, match=expected[case]) as caught:
        arm._send_segment(obs, route, driver, None, stop, start, commands,
                          SimpleNamespace(hz=100), collision_check=False)
    if case in ("recover", "coast"):
        assert isinstance(caught.value, arm.SettledHold)
        assert caught.value.next_knot == 1
        assert reads >= 28
    else:
        assert not isinstance(caught.value, arm.SettledHold)
    assert driver.JointCtrl.call_count == 6
    driver.GripperCtrl.assert_not_called()


def test_startup_observer_rejects_reverse_large_late_and_stale():
    start = np.array(Q)
    last = start.copy()
    last[4] += .001
    overshoot = last.copy()
    overshoot[4] += .013
    observe = arm.StartupOvershoot.detect
    assert observe(start, last, overshoot, last, 11, 1.) is None
    assert observe(start, last, overshoot, start, 7, 1.) is None
    assert observe(start, last, 2*last-overshoot, last, 7, 1.) is None
    assert observe(start, last, 2*overshoot-last, last, 7, 1.) is None
    for stamp in [1., 1.501]:
        with pytest.raises(RuntimeError, match="stale or timed out"):
            observe(start, last, overshoot, last, 7, 1.).observe(last, last, stamp)


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("direction", [-1, 1])
def test_startup_coast_then_convergence(axis, direction):
    # First two errors and feedback interval from motion-1798533376141581235.
    # The remaining samples simulate convergence. The log stops after one read.
    last = np.array([0., .2, -.2, 0., .3, 0., .001])

    def offset(error):
        q = last.copy()
        q[axis] += direction * error
        return q

    pause = arm.StartupOvershoot.detect(offset(-.000524), last, offset(.012339478), offset(.0003), 7, 1.)
    assert pause is not None
    pause.observe(offset(.013962634), last, 1.00998354)
    pause.observe(offset(.0141), last, 1.020)
    pause.observe(offset(.0135), last, 1.031)
    pause.observe(offset(.009), last, 1.041)
    pause.observe(last, last, 1.051)


@pytest.mark.parametrize("samples", [
    [(10, .0151)],  # hard cap, even on the first fresh sample
    [(10, -.0031)],
    [(10, .014), (20, .012), (25, .013)],  # rebound after convergence
    [(10, .014), (30, .0141), (31, .0142)],
    [(10, .014), (31, .014)],
    [(31, .014)],  # no new baseline from a late first sample
])
def test_startup_coast_stops_on_divergence(samples):
    last = np.array(Q)
    pause = arm.StartupOvershoot(4, .01234, 1.)
    for i, (ms, error) in enumerate(samples):
        actual = last.copy()
        actual[4] += error
        if i < len(samples)-1:
            pause.observe(actual, last, 1. + ms/1000)
        else:
            with pytest.raises(RuntimeError, match="diverged|tracking error"):
                pause.observe(actual, last, 1. + ms/1000)


def test_reobserved_pause_has_intermediate_tolerance_only(sim):
    def pause(obs, route, *args):
        if sim.execute.call_count == 1:
            reference = route[1].copy()
            actual = reference.copy()
            actual[0] += .0024
            assert .0005 < np.linalg.norm(
                (piper_path.tcp(actual)-piper_path.tcp(reference))[:3, 3]) < .001
            sim.q = actual
            raise arm.SettledHold("lead", actual, reference, next_knot=2)
        sim.q = tuple(route[-1])
        return route[-1]

    sim.execute.side_effect = pause
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.016])"), reply(status="stuck")]
    assert "1 verified" in sim.run()
    assert sim.execute.call_count == 2


def test_normal_profile_uses_saved_and_driver_limits():
    from bimanual_vla.deployment.servo import ServoConfig
    from bimanual_vla.rua.piper_servo import tracking_speed
    cfg = ServoConfig(max_velocity=1.2)
    args = cfg, arm.MAX_LEAD_RAD, arm.MAX_LAG_S
    assert tracking_speed(1.2, *args, gentle=False) == 1.2
    assert tracking_speed(.8, *args, gentle=False) == .8
    assert tracking_speed(1.2, *args, gentle=True) == pytest.approx(.6)
    assert tracking_speed(.3, *args, gentle=True) == .3


@pytest.mark.parametrize("case", ["stable", "repeat", "tx", "changed", "unstable", "blocked"])
def test_refresh_drift_once_before_motion(sim, monkeypatch, case):
    calls = []
    def send(obs, route, live, stop, gentle):
        calls.append(route.copy())
        if len(calls) == 1 or case == "repeat":
            actual = np.array(obs.q)
            actual[5] += .00138
            sim.q = actual.copy()
            if case == "unstable":
                sim.q[5] += .0005
            if case == "changed":
                monkeypatch.setattr(autonomy, "recheck", Mock(side_effect=autonomy.SceneChanged("moved")))
            if case == "blocked":
                arm.planning.check_route.side_effect = ValueError("obstacle")
            arm.check_origin(actual, route[0], "After preflight", tx=2 if case == "tx" else 1)
        assert gentle
        np.testing.assert_array_equal(route[0], sim.q)
        np.testing.assert_array_equal(route[1:], calls[0][1:])
        sim.q = tuple(route[-1])
        return route[-1]

    sim.execute.side_effect = send
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.016])"), reply(status="stuck")]
    if case == "stable":
        assert "1 verified" in sim.run()
        assert len(calls) == 2
    else:
        message = {"repeat": "Start changed", "tx": "CAN changed", "unstable": "Drift stability",
                   "changed": "moved", "blocked": "obstacle"}[case]
        with pytest.raises(RuntimeError, match=message):
            sim.run()
        assert len(calls) == (2 if case == "repeat" else 1)


def test_start_drift_is_not_a_general_bypass():
    q = np.array(Q)
    for index, delta, tx in [(5, .0031, 1), (6, .0002, 1), (5, .00138, None)]:
        actual = q.copy()
        actual[index] += delta
        with pytest.raises(RuntimeError) as caught:
            arm.check_origin(actual, q, "After preflight", tx=tx)
        assert not isinstance(caught.value, arm.StartDrift)


@pytest.mark.parametrize("case", ["converging", "reverse", "stall", "no_lead"])
def test_pause_can_recover_despite_initial_aligned_residual(case):
    q = np.array(Q)
    tracker = arm.JointTracking(q)
    last = q.copy()
    last[1] += .031
    upcoming = last.copy()
    if case != "no_lead":
        upcoming[1] += .006
    clock = SimpleNamespace(joint_time=1.005, command_time=1.)
    assert not tracker.ready(q, last, clock, "Motion", upcoming)
    for i, offset in enumerate([.005, .004 if case == "reverse" else .010, .018, .024]):
        actual = q.copy()
        actual[1] += offset if case != "stall" or i else 0.
        clock.joint_time += .01
        ready = tracker.ready(actual, last, clock, "Motion", upcoming)
        assert ready == (i == 3)
    assert tracker.catchup == (case == "converging")

def test_piper_skill_tools_in_real_worker(sim, bowl_masks):
    sim.replies.side_effect = [reply("print('CURRENT',robot.depth().shape, len(robot.instances('bowl')), "
                                    "robot.pickup_status()['stage'])"), reply(status="stuck")]
    sim.run()
    assert "CURRENT (100, 120) 1 idle" in str(sim.notify.call_args_list)
    sim.execute.assert_not_called()


def test_preopen_before_motion(sim):
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.008],grip=.5,speed=.05,dry_run=True)"),
                               reply("robot.goto('right',by=[0,0,.008],grip=.5,speed=.05)"), reply(status="stuck")]
    sim.run()
    jaw, move = (call.args[1] for call in sim.execute.call_args_list)
    assert jaw[-1,6] == pytest.approx(.035)
    assert np.allclose(jaw[:, :6], Q[:6]) and np.allclose(move[:, 6], .035)
    assert piper_path.TCP_SPEED.get() is None


def test_failed_preopen_never_moves_arm(sim):
    def stalled(obs, route, *a, **kw):
        return obs.q
    sim.execute.side_effect = stalled
    sim.replies.return_value = reply("robot.goto('right',by=[0,0,.008],grip=.5)")
    with pytest.raises(RuntimeError, match="Gripper target not verified"):
        sim.run()
    sim.execute.assert_called_once()


def test_piper_arc_and_speed():
    from bimanual_vla.rua import piper_operations as ops
    from bimanual_vla.deployment.servo import ServoConfig
    plan = ops.arc_plan(Q, [0,0,0], 3, "z", lambda: None, Mock())
    assert planner.matches_pose(piper_path.tcp(plan.route[-1]), plan.goal)
    with pytest.raises(ValueError):
        ops.arc_plan(Q, [0,0,0], 90, "z", lambda: None, Mock())
    token = piper_path.TCP_SPEED.set(.05)
    try:
        cfg = ServoConfig(hz=100, max_velocity=1.2, max_acceleration=8, max_jerk=60)
        commands = piper_path.checked_commands(plan.route, .6, False, cfg, piper_path.joint_limits(), lambda: None)
        xyz = np.array([piper_path.tcp(q)[:3,3] for q in [Q]+[q for _,q in commands]])
        assert np.linalg.norm(np.diff(xyz,axis=0),axis=1).max()*cfg.hz <= .05
    finally:
        piper_path.TCP_SPEED.reset(token)


def test_guard_wide_bowl_before_descent(monkeypatch):
    from bimanual_vla.rua import piper_operations as ops, piper_grasp
    rim = piper_grasp.Rim(np.array([.08,-.37]), .055, .05, np.zeros(3), 0.)
    rims = [(client.Target("black bowl","pick"), rim)]
    monkeypatch.setattr(piper_path,"tcp",lambda q: ops.pose(q[:3],(90,0,0)))
    route = np.tile([.08,-.37,.085,0.,0.,0.,.0006], (2,1))
    route[1,2] = .031
    with pytest.raises(ValueError, match="bowl entry"):
        ops.check_entry(route,rims)
    route[:,6] = .045
    with pytest.raises(ValueError, match="bowl entry"):
        ops.check_entry(route,rims)
    route[:,0] += .052
    ops.check_entry(route,rims)
    ops.check_entry(route[::-1],rims)


@pytest.mark.parametrize("follows", [True,False])
def test_pickup_through_worker(sim, monkeypatch, follows, bowl_masks):
    from rua_harness.robot import results as rr
    start = piper_path.tcp(Q)
    center = start[:3, 3] - [0,0,.06]
    def measure(self, target, **kwargs):
        xyz = center
        if follows and self.q[6] < .012:
            xyz = piper_path.tcp(self.q)[:3,3]
        return rr.Thing(1, "test", True, center_xyz=tuple(xyz), size=(.03,.01,.03))
    monkeypatch.setattr(Vision, "measure", measure)
    step = "print(robot.pickup_step(p['id']))"
    cells = ["a=robot.state().right; p=robot.pickup_plan('test',np.array(a.at)-[0,0,.06],a.angles,"
             "opening=.5,gap=.01); print(p)", step,step,step,step,
             "print(robot.pickup_verify(True,'visible change'))"]
    if follows:
        cells.append(step)
    sim.replies.side_effect = [reply(code) for code in cells]+[reply(status="stuck")]
    sim.run()
    text = str(sim.notify.call_args_list)
    assert "Traceback" not in text, text[-2100:]
    assert ("'holding': True" if follows else "Target stayed behind") in text
    assert sim.execute.call_count == (5 if follows else 4)


def test_ambiguity_blocks_until_refined(sim, monkeypatch):
    from rua_harness.robot import results as rr
    a = rr.Thing(1,"test",True,center_xyz=(.1,.2,.3))
    b = rr.Thing(2,"test",True,center_xyz=(.2,.2,.3))
    monkeypatch.setattr(Vision, "instances", lambda *a_: [a,b])
    monkeypatch.setattr(Vision, "measure", lambda *args, **kw: b)
    def locate(views, targets, measure):
        ambiguity = ["test: multiple matches"] if targets[0].text == "test" else []
        return SimpleNamespace(issues=ambiguity, hint="test")
    monkeypatch.setattr(autonomy.segmentation, "locate", locate)
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.008])"),
                               reply("robot.refine_target('test',0,'blue test')"),
                               reply("robot.refine_target('test',1,'blue test')"),
                               reply("robot.goto('right',by=[0,0,.008])"),reply(status="stuck")]
    sim.run()
    sim.execute.assert_called_once()
    assert "uniquely match" in str(sim.notify.call_args_list)


def test_width_drift_and_release(monkeypatch):
    from bimanual_vla.rua import piper_pickup, piper_feedback
    s = Mock()
    s.obs.q = np.array(Q)
    pick = piper_pickup.Pickup(s)
    pick.holding, pick.label, pick.held_width = True, "sample", .02
    pick.offset = np.zeros(3)
    obj = s.vision.measure.return_value
    obj.center_xyz = piper_path.tcp(Q)[:3,3]
    pick.check_carry()
    token = piper_feedback.CARRIED_WIDTH.set(.02)
    try:
        piper_feedback.check_carry_width(Q)
        with pytest.raises(RuntimeError,match="slip"):
            piper_feedback.check_carry_width([*Q[:6],.021])
    finally:
        piper_feedback.CARRIED_WIDTH.reset(token)
    s.obs.q[6] += .02
    pick.jaw_changed(.02)
    assert pick.result == "check_release" and pick.holding is None
    s.obs.q[0] += .10
    pick.check_release()
    assert pick.result == "released" and pick.holding is False
    s.vision.perception.return_value.released.assert_called_once()


def test_bowl_alternate_site_and_no_replay(monkeypatch):
    from bimanual_vla.rua import piper_grasp, piper_pickup
    from rua_harness.kernel.host import CallFailed
    s = Mock()
    rim = piper_grasp.Rim(np.array([.08,-.37]), .055, .05, np.zeros(3), 0., (1.57,))
    s.det.rims = [(client.Target("bowl","pick"), rim)]
    pick = piper_pickup.Pickup(s)
    pick._plan = Mock(side_effect=[planner.NoSolution("IK"), {"id":"ok"}])
    assert pick.rim("bowl", opening=.65,gap=.005,under=.006,inset=.003,
                    lift=.06,pitch=90,dry_run=True) == {"id":"ok"}
    assert pick._plan.call_count == 2
    a,b = (call.args[1] for call in pick._plan.call_args_list)
    assert np.linalg.norm(a[:3,3]-b[:3,3]) > .04
    with pytest.raises(CallFailed):
        pick.step("invalid")
    s.goto.assert_not_called()


def test_invalid_combined_motion_no_jaw(sim):
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.4],grip=.6)"),reply(status="stuck")]
    sim.run()
    sim.execute.assert_not_called()

def test_pickup_abort_cannot_clear_pending_release():
    from bimanual_vla.rua import piper_pickup
    from rua_harness.kernel.host import CallFailed
    session = Mock()
    session.obs.q, session.seq = Q, 1
    pick = piper_pickup.Pickup(session)
    pick.plan_id, pick.stages = "old", [("open", .03)]
    assert pick.abort("cancel")["id"] is None
    with pytest.raises(CallFailed):
        pick.step("old")
    pick.result = "check_release"
    with pytest.raises(CallFailed, match="pending"):
        pick.abort("cancel")
    assert pick.result == "check_release"
    session.gripper.assert_not_called()


def test_home_requires_empty_hand_and_explicit_request(sim):
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.008])"),
                               reply("robot.home('right',dry_run=False)"), reply(status="stuck")]
    sim.run()
    sim.execute.assert_called_once()
    assert "Confirm the hand is empty" in str(sim.notify.call_args_list)


def test_no_blind_carry_or_release(monkeypatch):
    from bimanual_vla.rua import piper_pickup
    session = Mock()
    session.obs.q = Q
    session.vision.measure.return_value.found = False
    pick = piper_pickup.Pickup(session)
    pick.holding, pick.label, pick.held_width = True, "bowl", .020
    with pytest.raises(RuntimeError, match="carried object"):
        pick.check_carry()
    assert pick.holding is None
    pick.result = "check_release"
    pick.release_pose = np.eye(4)
    with pytest.raises(RuntimeError, match="verify release"):
        pick.check_release()

# Last settled feedback in motion-1798527526461501218. Only the later J4
# reading was reported, so keep the other axes unchanged in this replay.
J4_SETTLED = (-1.4596014, .6769085, -.723055, .005305800927, .6450388, .0074351, .0006)


@pytest.mark.parametrize("case", ["stable", "expired", "large", "unstable", "repeat", "jaw",
                                  "tx", "camera", "scene", "capture_jump", "gripper", "unknown", "transient"])
def test_snapshot_drift_before_goto(sim, monkeypatch, case):
    sim.q = J4_SETTLED if case != "unknown" else (*J4_SETTLED[:6], .02)
    first = sim.q
    captures = []
    def capture(live, identity):
        n = len(captures)
        q = np.array(sim.q)
        if n == 1:
            q[3] = -.001 if case == "large" else 0.
            if case == "jaw":
                q[6] += .0002
        if n == 2 and case == "unstable":
            q[3] = .0004
        if n == 4 and case == "repeat":
            q[3] = first[3]
        sim.q = tuple(q)
        views = scene()
        if n == 2 and case == "camera":
            views.frames["Right wrist"] = captures[-1].scene.frames["Right wrist"]
        if n == 2 and case == "scene":
            views.frames["Overhead"].color_rgb[:] = 255
        after = np.array(sim.q)
        if case == "transient" and n == 2:
            after[3] += .001
        obs = arm.Observation(ID, time.monotonic(), sim.q, 2 if n == 2 and case == "tx" else 1,
                              views, tuple(after))
        captures.append(obs)
        if case == "capture_jump" and n == 1:
            arm.check_pose(q, first)
        return obs

    def verify(obs):
        if case == "expired" and obs is captures[0]:
            raise arm.SnapshotExpired("expired")
        arm.check_pose(np.array(sim.q), obs.q)
        return np.array(sim.q)

    monkeypatch.setattr(autonomy, "capture", capture)
    monkeypatch.setattr(arm, "verify", verify)
    command = "robot.gripper('right', .3)" if case == "gripper" else "robot.goto('right',by=[0,0,.008])"
    sim.replies.side_effect = [reply(command), reply("robot.goto('right',by=[0,0,.004])"), reply(status="stuck")]
    if case in ("stable", "expired"):
        assert "1 verified" in sim.run()
        sim.execute.assert_called_once()
        start, route = sim.execute.call_args.args[:2]
        assert start is captures[4] and start.q[3] == 0
        assert "Previous route discarded" in str(sim.replies.call_args_list[1])
        assert (piper_path.tcp(route[-1])-piper_path.tcp(start.q))[2,3] == pytest.approx(.004, abs=.0005)
        return
    reason = {"large": "Snapshot recovery", "unstable": "Unstable joint", "repeat": "Repeated snapshot",
              "jaw": "gripper tracking", "tx": "CAN changed", "camera": "fresh camera",
              "transient": "Unstable joint",
              "scene": "Overhead"}.get(case, "Snapshot tracking error")
    with pytest.raises(RuntimeError, match=reason):
        sim.run()
    sim.execute.assert_not_called()

@pytest.mark.parametrize("case", ["gradual", "jump", "returned", "large", "jaw", "expired", "fault", "j4", "j6"])
def test_inference_wait_reobserves_before_using_model_reply(sim, monkeypatch, case):
    from contextlib import contextmanager
    from pathlib import Path

    sim.q = J4_SETTLED
    if case == "j6":
        sim.q = (*sim.q[:5], 355 / arm.RAD_FACTOR, sim.q[6])
    started, observed = threading.Event(), threading.Event()
    owner = threading.get_ident()
    samples = []
    reader_open = False
    offsets = {"jump": [0., .005, .005], "returned": [.002, .004, .002, 0.],
               "large": [.002, .004, .006, .008], "jaw": [0., .0007],
               "expired": [0., 0.], "fault": [0.]}.get(case, [.001, .002, .003, .004, .005])
    offsets = [] if case in ("j4", "j6") else list(offsets)

    @contextmanager
    def reader(obs):
        nonlocal reader_open
        assert not reader_open
        reader_open = True
        cycle = 0
        inject_j4 = case == "j4" and not started.is_set()

        inject_j6 = case == "j6" and not started.is_set()
        if inject_j6:
            from tests.rua_fakes import idle_cycle
            from bimanual_vla.rua.piper_feedback import MotionFeedback
            rx = MotionFeedback("fake")
            rx.idle_zero = arm.IdleZero(obs.q, arm.RAD_FACTOR, arm.GRIPPER_FACTOR)
            raw_q = np.rint(np.asarray(obs.q[:6]) * arm.RAD_FACTOR).astype(int)

        def read():
            nonlocal cycle
            if inject_j6 and started.is_set():
                for _ in range(48 if cycle == 0 else 4):
                    raw = raw_q.copy()
                    if 46 <= cycle <= 47:
                        raw[5] = 0
                    idle_cycle(rx, cycle, raw)
                    cycle += 1
                sim.q = (*obs.q[:5], raw[5] / arm.RAD_FACTOR, obs.q[6])
                samples.append(sim.q)
                observed.set()
                return np.array(sim.q)
            if inject_j4 and started.is_set():
                for _ in range(4):
                    raw = 0 if 1 <= cycle <= 6 else 304
                    _j4_cycle(read.j4, cycle, raw)
                    cycle += 1
                sim.q = (*J4_SETTLED[:3], raw / arm.RAD_FACTOR, *J4_SETTLED[4:])
                samples.append(sim.q)
                observed.set()
                return np.array(sim.q)
            assert threading.get_ident() == owner
            if started.is_set() and offsets:
                q = np.array(J4_SETTLED)
                if case == "jaw":
                    q[6] += offsets.pop(0)
                else:
                    q[3] -= offsets.pop(0)
                sim.q = tuple(q)
                samples.append(sim.q)
                if not offsets:
                    observed.set()
                    if case == "fault":
                        raise RuntimeError("Lost CAN during inference")
            return np.array(sim.q)

        if inject_j6:
            read.idle_zero = rx.idle_zero
        if case == "j4":
            read.j4 = arm.IdleJ4()
        try:
            yield read
        finally:
            reader_open = False

    def dashboard(*args):
        assert threading.get_ident() != owner
        if not started.is_set():
            started.set()
            assert observed.wait(2)
            return reply("robot.gripper('right',.7)")
        if sim.replies.call_count == 2:
            assert "discarded" in str(args[2]["messages"]).lower()
            return reply("robot.goto('right',by=[0,0,.004])")
        return reply(status="stuck")

    def verify(obs):
        return np.array(sim.q)

    monkeypatch.setattr(arm, "verify", verify)
    monkeypatch.setattr(arm, "idle_feedback", reader)
    if case == "expired":
        original = autonomy.capture
        def capture(*args):
            from dataclasses import replace
            obs = original(*args)
            return obs if started.is_set() else replace(obs, taken=obs.taken-31)
        monkeypatch.setattr(autonomy, "capture", capture)

    send = sim.execute.side_effect
    def guarded_send(*args, **kwargs):
        assert not reader_open
        return send(*args, **kwargs)
    sim.execute.side_effect = guarded_send
    sim.replies.side_effect = dashboard
    if case in ("gradual", "expired", "j4", "j6"):
        assert "1 verified" in sim.run()
        sim.execute.assert_called_once()
        route = sim.execute.call_args.args[1]
        np.testing.assert_allclose(route[0], samples[-1])
        assert np.all(route[:, 6] == J4_SETTLED[6])
    else:
        reason = {"jump": "Abrupt", "returned": "reversed", "large": "Snapshot recovery",
                  "jaw": "gripper tracking", "fault": "Lost CAN"}[case]
        with pytest.raises(RuntimeError, match=reason):
            sim.run()
        sim.execute.assert_not_called()
    assert not reader_open
    rows = [json.loads(line) for line in Path(sim.stop.motion_log).read_text().splitlines()]
    assert any(r["stage"] == "inference_wait" for r in rows)
    if case == "j6":
        assert samples[0][5] == 0 and samples[-1][5] == 355 / arm.RAD_FACTOR
        assert any(r["stage"] == "idle_zero_review" and r["settled"] for r in rows)
        assert sum(r["stage"] == "snapshot_resample" for r in rows) == 3
    if case == "large":
        assert sum(r["stage"] == "snapshot_resample" for r in rows) == 3


def test_inference_stop_does_not_wait_for_http(sim):
    blocked, release, ended = threading.Event(), threading.Event(), threading.Event()
    def request(*args):
        blocked.set()
        release.wait(5)
        ended.set()
        return reply("robot.gripper('right',.5)")
    sim.replies.side_effect = request
    def stop():
        if blocked.wait(3):
            sim.stop.set()
    stopper = threading.Thread(target=stop)
    stopper.start()
    try:
        with pytest.raises(RuntimeError, match="stop"):
            sim.run()
        assert blocked.is_set() and not ended.is_set()
    finally:
        release.set()
        stopper.join()
    assert ended.wait(1)
    sim.execute.assert_not_called()

def test_inference_receiver_never_writes_and_checks_tx_on_exit(monkeypatch):
    obs = arm.Observation(ID, time.monotonic(), Q, 1)
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "tx_count", Mock(side_effect=[1, 2]))
    monkeypatch.setattr(arm, "feedback", lambda _: np.array(Q))
    monkeypatch.setattr(arm, "connect_piper", Mock(side_effect=AssertionError("opened driver")))
    reader = mock_motion_feedback(monkeypatch)
    with pytest.raises(RuntimeError, match="CAN binding or activity changed"):
        with arm.idle_feedback(obs) as read:
            np.testing.assert_allclose(read(), Q, atol=.00002)
    arm.connect_piper.assert_not_called()
    reader.expect.assert_not_called()


def test_inference_history_keeps_reversal_even_after_return_to_peak():
    trace = official.inference_watch.WaitTrace(arm.Observation(ID, time.monotonic(), Q, 1))
    for offset in (.002, .004, .002, .004):
        q = np.array(Q)
        q[3] += offset
        trace.add(q)
    assert trace.shifted
    with pytest.raises(RuntimeError, match="reversed"):
        trace.check_history()


def _j4_cycle(watch, cycle, raw, *, status=None, position=5, speed=0, motor=True):
    import struct
    t = cycle * .005
    if motor:
        watch.accept(0x254, struct.pack(">hhi", speed, -90, position), t)
    watch.accept(0x2A6, struct.pack(">ii", -41517, raw), t + .0005)
    flag = int(raw == 0) if status is None else status
    watch.accept(0x2A1, bytes([1, 0, 1, 0, flag, 0, 0, 0]), t + .0049)


@pytest.mark.parametrize("fault", ["wrong_status", "motor_gap", "speed", "position", "angle", "timeout"])
def test_idle_j4_requires_consistent_evidence(fault):
    watch = arm.IdleJ4()
    _j4_cycle(watch, 0, 304)
    _j4_cycle(watch, 1, 0)
    with pytest.raises(RuntimeError, match="J4"):
        for i in range(2, 610):
            _j4_cycle(watch, i, 305 if fault == "angle" else 0,
                      status=0 if fault == "wrong_status" else None,
                      motor=fault != "motor_gap", speed=80 if fault == "speed" else 0,
                      position=3 if fault == "position" else 5)
    assert not watch.settled


def test_idle_j4_resets_dwell_on_recurrence():
    watch = arm.IdleJ4()
    for i in range(65):
        _j4_cycle(watch, i, 0 if i in (1, 17) else 304)
        if i < 58:
            assert not watch.settled
    assert watch.settled and watch.zeros == 2


def test_idle_j4_ignores_late_arrival_flag():
    watch = arm.IdleJ4()
    for i in range(46):
        _j4_cycle(watch, i, 0 if i == 1 else 304)
    assert watch.settled
    _j4_cycle(watch, 46, 304, status=1)
    assert watch.settled


@pytest.mark.parametrize("case", ["initial", "pulse", "missing", "persistent"])
def test_idle_j4_rechecks_transient_evidence(case):
    watch = arm.IdleJ4()

    def run():
        for i in range(65):
            raw = 0 if i < 4 else 304
            speed = ([-74, 63, -53][i-2] if case == "pulse" and 2 <= i <= 4
                     else 80 if case == "persistent" else 0)
            motor = case != "missing" and (case != "initial" or i >= 2)
            _j4_cycle(watch, i, raw, speed=speed, motor=motor)
            if i < 44:
                assert not watch.settled

    if case in ("missing", "persistent"):
        with pytest.raises(RuntimeError, match="Missing initial|Sustained J4"):
            run()
        assert not watch.settled
    else:
        run()
        assert watch.settled and watch.zeros == 4
        assert watch.first_motor_pending == (case == "initial")


@pytest.mark.parametrize("case", ["agree", "different", "ambiguous", "both_sparse", "head_ok"])
def test_rim_only_wrist_fallback(monkeypatch, case):
    from PIL import Image
    seg = autonomy.segmentation
    y, x = np.indices((180, 180))
    radius = np.hypot(x-90, y-90)
    mask = radius <= 45
    z = np.where(mask, np.where(radius > 39, .04, .01), -.02)
    depth = .8-z
    raw = np.stack(((x-90)*depth/600, (y-90)*depth/600, depth), axis=-1)
    frames, matrices = {}, {}
    for label in ("Overhead", "Right wrist"):
        points = raw.copy()
        if (label == "Overhead" and case != "head_ok") or case == "both_sparse":
            points[mask & (x % 2 == 0)] = np.nan
        frames[label] = SimpleNamespace(points_xyz_m=points, intrinsics=(600, 600, 90, 90),
                                        color_rgb=np.zeros((180, 180, 3), np.uint8))
        matrix = np.diag([1., -1., -1., 1.])
        matrix[2, 3] = .8
        if label == "Right wrist" and case == "different":
            matrix[0, 3] = .045
        matrices[label] = matrix
    views = rgbd.Views(frames, matrices)
    monkeypatch.setattr(seg, "request", lambda *a: {"image_id": 1, "masks": [{}]})
    monkeypatch.setattr(seg, "_mask", lambda *a: (Image.fromarray(mask).convert("L"), [45, 45, 135, 135]))
    wrist = Mock(return_value=SimpleNamespace(found=True, masks={"right_wrist": SimpleNamespace(pixels=mask)}))
    if case == "ambiguous":
        wrist.side_effect = ValueError("Ambiguous object in right_wrist")
    det = seg.locate(views, [client.Target("black bowl", "pick")], wrist)
    assert not det.issues
    if case == "head_ok":
        wrist.assert_not_called()
        assert len(det.rims) == 1
        return
    wrist.assert_called_once_with("black bowl", cams="right_wrist")
    assert "Overhead valid depth" in det.hint and "60%" in det.hint
    note = det.rim_notes["black bowl"]
    if case == "agree":
        assert len(det.rims) == 1 and "Right wrist rim confirmed" in note
        assert det.rims[0][1].radius == pytest.approx(.057, abs=.002)
    else:
        assert not det.rims
        assert {"different": "differs by", "ambiguous": "Ambiguous",
                "both_sparse": "Right wrist valid depth"}[case] in note


@pytest.mark.parametrize("target", ["black bowl", "other bowl"])
def test_rim_pick_reports_name_or_depth_issue(sim, monkeypatch, target):
    monkeypatch.setattr(client, "extract_targets", lambda *a: [client.Target("black bowl", "pick")])
    monkeypatch.setattr(autonomy.segmentation, "locate", lambda *a: SimpleNamespace(
        issues=[], hint="uncertain", rims=(), rim_notes={"black bowl": "Overhead rim points 12"}))
    sim.replies.side_effect = [reply(f"robot.rim_pick({target!r})"), reply(status="stuck")]
    assert "0 verified" in sim.run()
    sim.execute.assert_not_called()
    expected = "Overhead rim points 12" if target == "black bowl" else "Pick target name does not match"
    assert expected in str(sim.replies.call_args_list[-1])


def test_idle_j4_rejects_speed_outside_passive_capture():
    watch = arm.IdleJ4()
    _j4_cycle(watch, 0, 304)
    _j4_cycle(watch, 1, 0)
    with pytest.raises(RuntimeError, match="outside observed idle range"):
        _j4_cycle(watch, 2, 304, speed=-200)


@pytest.mark.parametrize("case", ["pending", "late", "drift", "missing", "moving", "far", "lost"])
def test_move_j_unconfirmed_arrival_never_resends(monkeypatch, case):
    # Numeric endpoint from motion-1798531398676225650. Motor speeds and
    # observations beyond the original 46 frames are synthetic.
    measured = np.array([-1.52517342, .60678117, -.57328830, 0., .89034481, 0., .0006])
    target = np.array([-1.52389346, .60792335, -.57480137, .00184622, .89033370, .00300929, .0006])
    if case == "far":
        target[5] = .00304
    if case == "late":
        target = measured.copy()
    start = measured.copy()
    start[2] -= .004
    reader = mock_motion_feedback(monkeypatch)
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    samples = 0

    def read(name):
        nonlocal samples
        if not driver.JointCtrl.called:
            return start
        samples += 1
        return measured

    original = reader.read
    def frames():
        data = original()
        if case != "late" or samples <= 60:
            data[0x2A1] = bytes([1, 0, 1, 0, 1, 0, 0, 0])
        return data

    reader.read = frames
    def speeds():
        if case == "missing":
            return None
        if case == "lost":
            return (.03,)*6
        moving = case == "moving" or (case == "drift" and samples > 40)
        return (0.,)*5 + (.02 if moving else 0.,)
    reader.motor_speeds = speeds
    monkeypatch.setattr(arm, "feedback", read)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    obs = arm.Observation(ID, time.monotonic(), tuple(start), 1, scene())
    stop = SimpleNamespace(check=lambda: None, wait=lambda _: False, arrival_checked=case == "lost")

    def send():
        return arm._send_segment(obs, np.array([start, target]), driver, None, stop, start,
                                 [(0, target)], SimpleNamespace(hz=100), collision_check=False)

    if case == "pending":
        with pytest.raises(arm.ArrivalPending, match="0.816 mm"):
            send()
        assert samples == 50
    elif case == "late":
        np.testing.assert_allclose(send(), measured, atol=1e-6)
        assert 21 <= samples <= 23
    else:
        with pytest.raises(RuntimeError) as err:
            send()
        assert not isinstance(err.value, arm.ArrivalPending)
        assert samples == {"drift": 200, "missing": 50, "moving": 200, "far": 200, "lost": 0}[case]
    assert driver.JointCtrl.call_count == int(case != "lost")
    driver.GripperCtrl.assert_not_called()


@pytest.mark.parametrize("case", ["blocked", "recovered", "complete"])
def test_pending_arrival_reobserves_but_blocks_execution(sim, monkeypatch, case):
    original = sim.execute.side_effect
    def unverified(obs, route, *args, **kwargs):
        sim.q = route[-1].copy()
        sim.execute.side_effect = original
        raise arm.ArrivalPending(sim.q, "Stationary, endpoint unverified")
    sim.execute.side_effect = unverified
    confirm = Mock(side_effect=RuntimeError("still pending") if case == "blocked" else None)
    monkeypatch.setattr(arm, "confirm_arrival", confirm)
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.008])"),
                               reply() if case == "complete" else reply("robot.goto('right',by=[0,0,.006])"),
                               reply(), reply()]
    if case == "recovered":
        assert "1 verified" in sim.run()
        assert sim.execute.call_count == 2
    else:
        with pytest.raises(RuntimeError, match="still pending|unverified goto"):
            sim.run()
        sim.execute.assert_called_once()
    assert confirm.call_count == int(case != "complete")
    assert "Stationary, endpoint unverified" in str(sim.replies.call_args_list[1])
    assert "0 verified" in str(sim.notify.call_args_list)


@pytest.mark.parametrize("case", ["arrived", "moving", "drift", "stopped"])
def test_arrival_gate_is_read_only(monkeypatch, case):
    reader = mock_motion_feedback(monkeypatch)
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "tx_count", lambda _: 1)
    monkeypatch.setattr(arm, "connect_piper", Mock(side_effect=AssertionError("opened SDK")))
    monkeypatch.setattr(arm, "feedback", lambda _: np.array(Q))
    original = reader.read
    def frames():
        data = original()
        if reader.joint_time < 1.11:
            data[0x2A1] = bytes([1, 0, 1, 0, 1, 0, 0, 0])
        return data
    reader.read = frames
    if case == "moving":
        reader.motor_speeds = lambda: (.012,)*6
    obs = arm.Observation(ID, time.monotonic(), Q, 1, scene())
    expected = np.array(Q)
    if case == "drift":
        expected[0] += .0005
    stop = SimpleNamespace(check=lambda: None, wait=lambda _: case == "stopped" or reader.joint_time > 1.5)
    if case == "arrived":
        arm.confirm_arrival(obs, expected, stop)
        assert 1.21 <= reader.joint_time < 1.31
    else:
        with pytest.raises(RuntimeError, match="Stopped during arrival|Arrival drift"):
            arm.confirm_arrival(obs, expected, stop)
    arm.connect_piper.assert_not_called()
    reader.expect.assert_not_called()


@pytest.mark.parametrize("case", ["verified", "j6_miss", "away", "stale", "jaw", "past", "too_far"])
def test_arrival_correction_rebuilds_evidence(monkeypatch, case):
    # motion-1798533458250850462, frames 53-54. Only the J1 correction is recorded.
    before = np.array([-1.527215456, .690085733, -.731188237, 0., .994785314, 0., .0006])
    target = np.array([-1.525512224, .691513098, -.731874573, .00020715, .99575453, .004394446, .0006])
    after = before.copy()
    after[0] = -1.526046085
    if case != "j6_miss":
        target[5] = 0.
    if case == "away":
        after[0] = before[0] - .001
    if case == "past":
        after[0] = target[0] + .0005
    if case == "jaw":
        after[6] += .0002
    if case == "too_far":
        target[0] = before[0] + .004
        after[0] = before[0] + .0035

    reader = mock_motion_feedback(monkeypatch)
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    samples = 0

    def read(name):
        nonlocal samples
        if driver.JointCtrl.called:
            samples += 1
        return after if samples >= 54 else before

    original = reader.read

    def frames():
        data = original()
        if samples < 54:
            data[0x2A1] = bytes([1, 0, 1, 0, 1, 0, 0, 0])
        if samples == 54 and case == "stale":
            reader.joint_time += .06
        return data

    # Delay acceptance using actual motor pulses rather than the arrival flag.
    reader.motor_speeds = lambda: ((.02,)*6 if samples in (12, 26, 40, 50) else (0.,)*6)
    reader.read = frames
    monkeypatch.setattr(arm, "feedback", read)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    obs = arm.Observation(ID, time.monotonic(), tuple(before), 1, scene())
    stop = SimpleNamespace(check=lambda: None, wait=lambda _: False)

    def send():
        return arm._send_segment(obs, np.array([before, target]), driver, None, stop, before,
                                 [(0, target)], SimpleNamespace(hz=100), collision_check=False)

    if case == "verified":
        np.testing.assert_allclose(send(), after, atol=1e-6)
        assert 75 <= samples <= 76
    else:
        with pytest.raises(RuntimeError) as err:
            send()
        assert samples == (200 if case == "j6_miss" else 54)
        if case == "j6_miss":
            assert "J6" in str(err.value)
    driver.JointCtrl.assert_called_once()
    driver.GripperCtrl.assert_not_called()


@pytest.mark.parametrize("case", ["unchanged", "late", "balanced", "noisy", "missing", "drift", "stop", *range(6)])
def test_noisy_motor_wait_is_read_only(monkeypatch, case):
    # Pose and target from motion-1798531827972505125. Pulse train and
    # subsequent feedback are synthetic. The balanced case has no 200 ms quiet interval.
    measured = np.array([-1.5253654067, .5549797957, -.602732004, 0., .8617737717, 0., .0006])
    target = np.array([-1.5248479854, .5557335262, -.6033708913, -.0002170795,
                       .8623570837, .0036041370, .0006])
    axis = case if isinstance(case, int) else 5
    if isinstance(case, int):
        measured = np.array([-.8 + .1*axis, .5 + .06*axis, -.85, .15, .45, -.12, .0006])
        target = measured.copy()
        target[axis] += .005 * (-1 if axis % 2 else 1)
    if case in ("late", "noisy", "balanced"):
        target[5] = .002
    start = measured.copy()
    start[2] -= .004
    reader = mock_motion_feedback(monkeypatch)
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    samples = 0

    def read(name):
        nonlocal samples
        if not driver.JointCtrl.called:
            return start
        samples += 1
        q = measured.copy()
        if case == "drift" and samples >= 70:
            q[1] += .0005
        return q

    original = reader.read

    def frames():
        data = original()
        if samples < 65:
            data[0x2A1] = bytes([1, 0, 1, 0, 1, 0, 0, 0])
        return data

    rng = np.random.default_rng(16)
    pulses = np.zeros(201)
    for offset in range(1, 191, 10):
        offset += int(rng.integers(0, 4))
        pulses[offset:offset+2] = rng.uniform(.025, .085) * np.array([1, -1])

    def speeds():
        if case == "balanced":
            return (0.,)*5 + (pulses[samples],)
        if case == "missing" and samples == 70:
            return None
        pulse = samples % 5 == 0 and (samples <= 80 or case == "noisy")
        velocities = [0.] * 6
        velocities[axis] = -.128 if pulse else 0.
        return velocities

    reader.read = frames
    reader.motor_speeds = speeds
    monkeypatch.setattr(arm, "feedback", read)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    obs = arm.Observation(ID, time.monotonic(), tuple(start), 1, scene())
    stop = SimpleNamespace(check=lambda: None, wait=lambda _: case == "stop" and samples == 70)

    def send():
        return arm._send_segment(obs, np.array([start, target]), driver, None, stop, start,
                                 [(0, target)], SimpleNamespace(hz=100), collision_check=False)

    if case == "balanced":
        np.testing.assert_allclose(send(), measured, atol=1e-6)
        assert 101 <= samples < 200
    elif case == "late":
        np.testing.assert_allclose(send(), measured, atol=1e-6)
        assert 101 <= samples <= 102
    else:
        with pytest.raises(RuntimeError) as err:
            send()
        assert not isinstance(err.value, (arm.ArrivalPending, arm.SettledTCPMiss))
        if case in ("unchanged", "noisy") or isinstance(case, int):
            assert samples == 200 and "extended=True" in str(err.value)
        else:
            assert samples == 70
    driver.JointCtrl.assert_called_once()
    driver.GripperCtrl.assert_not_called()


@pytest.mark.parametrize("repeat", [False, True])
def test_same_xyz_alternative_requires_new_selection(sim, repeat):
    # motion-1798532051493365098. Angles reconstructed from the reported deltas.
    sim.q = (-1.4185163498822806, 1.5268314832857803, -1.2169831811084795,
             0., 1.05646524976591, .599154079053938, .0006)
    request = reply("robot.goto('right',xyz=[-.02,-.34,.16],pitch=90,yaw=0,roll=0,dry_run=True)")
    responses = iter([request] * (1 + repeat))

    def respond(*args, **kwargs):
        if sim.execute.called:
            return reply(status="completed")
        pending = next(responses, None)
        if pending:
            return pending
        prompt = args[2]["messages"][-1]["content"][-1]["text"]
        assert "Complete alternative" in prompt
        assert ("radial Piper approach" if repeat else "current orientation") in prompt
        assert arm.planning.check_route.called
        return reply(prompt.splitlines()[-1])

    sim.replies.side_effect = respond
    assert "1 verified" in sim.run()
    sim.execute.assert_called_once()
    assert arm.planning.check_route.call_count >= 2 + repeat
    assert np.linalg.norm(piper_path.tcp(sim.q)[:3, 3] - [-.02, -.34, .16]) <= .0005


@pytest.mark.parametrize("targets,stop", [
    ([1, 2, 3, 4], None),
    ([1] * 4, "Repeated rejected previews"),
    (range(1, 9), "No verified progress"),
])
def test_rejection_budget_by_pose(sim, monkeypatch, targets, stop):
    monkeypatch.setattr(planner, "plan_goal", Mock(side_effect=planner.NoSolution("unreachable")))
    for name in ("full_approach", "approach"):
        monkeypatch.setattr(planner, name, Mock(return_value=(None, "")))
    sim.replies.side_effect = [
        *(reply(f"robot.goto('right',by=[0,0,{i/1000}],dry_run=True)") for i in targets),
        reply(status="stuck"),
    ]
    if stop:
        with pytest.raises(RuntimeError, match=stop):
            sim.run()
    else:
        sim.run()
    sim.execute.assert_not_called()


def test_grip_request_never_offers_alternate_orientation(sim, monkeypatch):
    monkeypatch.setattr(planner, "plan_goal", Mock(side_effect=planner.NoSolution("unreachable")))
    for name in ("full_approach", "approach"):
        monkeypatch.setattr(planner, name, Mock())
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.01],grip='open',dry_run=True)"),
                               reply(status="stuck")]
    sim.run()
    planner.full_approach.assert_not_called()
    planner.approach.assert_not_called()
    sim.execute.assert_not_called()


def test_different_causes_do_not_count_as_identical_previews(sim, monkeypatch):
    errors = [planner.NoSolution(reason) for reason in ("IK", "geometry") * 2]
    monkeypatch.setattr(planner, "plan_goal", Mock(side_effect=errors))
    for name in ("full_approach", "approach"):
        monkeypatch.setattr(planner, name, Mock(return_value=(None, "")))
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.01],dry_run=True)")] * 4 + [
        reply(status="stuck")]
    sim.run()
    sim.execute.assert_not_called()


@pytest.mark.parametrize("case", ["quiet", "missing", "unconfirmed", "pulse", "stop"])
def test_partial_dwell_at_initial_deadline(monkeypatch, case):
    # motion-1798533684751706100. Shift the last J5 correction and J1 pulse
    # to a deterministic 50-sample deadline. Subsequent feedback is synthetic.
    final = np.array([-1.530967914, .779097525, -.842435524, 0., 1.109627979, 0., .0006])
    target = np.array([-1.529604570, .780226206, -.843008933, 0., 1.109980258, 0., .0006])
    start = final.copy()
    start[4] -= .00138
    reader = mock_motion_feedback(monkeypatch)
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    samples = 0

    def read(name):
        nonlocal samples
        if driver.JointCtrl.called:
            samples += 1
        return start if samples < 34 else final

    original = reader.read

    def frames():
        data = original()
        if case == "unconfirmed":
            data[0x2A1] = bytes([1, 0, 1, 0, 1, 0, 0, 0])
        return data

    def speeds():
        if samples == 50 and case == "missing":
            return None
        if samples in (8, 20, 47) or (case == "pulse" and samples > 50):
            return (.022,) + (0.,)*5
        return (0.,)*6

    reader.read = frames
    reader.motor_speeds = speeds
    monkeypatch.setattr(arm, "feedback", read)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda name: ID[2])
    obs = arm.Observation(ID, time.monotonic(), tuple(start), 1, scene())
    stop = SimpleNamespace(check=lambda: None, wait=lambda _: case == "stop" and samples >= 53)

    def send():
        return arm._send_segment(obs, np.array([start, target]), driver, None, stop, start,
                                 [(0, target)], SimpleNamespace(hz=100), collision_check=False)

    if case in ("quiet", "unconfirmed"):
        np.testing.assert_allclose(send(), final, atol=1e-6)
        assert 68 <= samples <= 69
    else:
        with pytest.raises(RuntimeError):
            send()
        assert samples == {"missing": 50, "unconfirmed": 50, "pulse": 200, "stop": 53}[case]
    driver.JointCtrl.assert_called_once()
    driver.GripperCtrl.assert_not_called()


def test_replanned_goto_can_resume_after_earlier_pause(sim):
    # motion-1798534310467629714. Only the completion after knot 7 is synthetic.
    sim.q = (-1.528681532, .001692969, -.001396263, 0., .312745549, .009005899, .0006)
    pauses = [
        ([-1.540043626, .505813871, -.526600742, .014381513, .796079579, -.013892821, .0006], None),
        ([-1.534161866, .587565093, -.619836231, .006440265, .888634389, -.006981317, .0006], 7),
    ]
    routes = []

    def execute(obs, route, live, stop, gentle):
        routes.append(route.copy())
        if pauses:
            q, knot = pauses.pop(0)
            sim.q = np.array(q)
            raise arm.SettledHold("Tracking pause", sim.q, sim.q, next_knot=knot)
        assert gentle and len(routes) == 3
        np.testing.assert_array_equal(route[0], obs.q)
        np.testing.assert_array_equal(route[1:], routes[1][7:])
        sim.q = route[-1].copy()
        return sim.q

    sim.execute.side_effect = execute
    goto = "robot.goto('right',xyz=[.009370511,-.222474652,.192194337],pitch=55,yaw=-177.59,roll=0)"
    sim.replies.side_effect = [reply(goto), reply(goto), reply(), reply()]
    assert "1 verified" in sim.run()
    assert len(routes) == 3
    assert len(routes[-1]) == 14


@pytest.mark.parametrize("case", ["weak", "limit", "finish"])
def test_pause_budget_and_completion(sim, case):
    def pause(obs, route, *args):
        fraction = .01 if case == "weak" else .2
        sim.q = route[0] + fraction * (route[-1] - route[0])
        raise arm.SettledHold("Tracking pause", sim.q, sim.q,
                              next_knot=1 if case == "weak" else None)

    sim.execute.side_effect = pause
    attempts, reason = {"weak": (2, "without meaningful progress"),
                        "limit": (4, "Four tracking pauses"),
                        "finish": (1, "unverified goto")}[case]
    sim.replies.side_effect = [reply("robot.goto('right',by=[0,0,.016])") for _ in range(attempts)] + [reply()]
    with pytest.raises(RuntimeError, match=reason):
        sim.run()
    assert sim.execute.call_count == attempts


@pytest.mark.parametrize("case", ["ok", "outward", "driver", "stalled", "busy"])
def test_zero_recovery_one_legal_reference(monkeypatch, case):
    from tests.test_rua_return import START
    reader = mock_motion_feedback(monkeypatch)
    q = START.copy()
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD.copy()
    driver.GetCanName.return_value = ID[1]
    if case == "driver":
        driver._vla_joint_limits[1, 0] = .001
    if case == "busy":
        reader.motor_speeds = lambda: (.05,)*6

    def send(*raw):
        if case != "stalled":
            q[:6] = np.array(raw)/arm.RAD_FACTOR
        if case == "outward":
            q[1] = START[1] - .0001

    driver.JointCtrl.side_effect = send
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "tx_count", lambda name: 1)
    monkeypatch.setattr(arm, "feedback", lambda name: q.copy())
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda _: ID[2])
    monkeypatch.setattr(arm, "competing_controller_processes", lambda: False)
    monkeypatch.setattr(arm, "connect_piper", lambda serial: driver)
    monkeypatch.setattr(arm, "effective_speed", lambda *a, **kw: 1.2)
    stop = autonomy.RunGuard()
    monkeypatch.setattr(stop, "wait", lambda _: False)
    obs = arm.Observation(ID, time.monotonic(), tuple(q), 1, scene())
    if case == "ok":
        final = arm.recover_zero(obs, None, stop, collision_check=False)
        np.testing.assert_array_equal(final[1:3], [0, 0])
    else:
        with pytest.raises((ValueError, RuntimeError)):
            arm.recover_zero(obs, None, stop, collision_check=False)
    assert not piper_path.ZERO_RECOVERY.get()
    if case in ("driver", "busy"):
        driver.JointCtrl.assert_not_called()
    else:
        driver.JointCtrl.assert_called_once_with(-86924, 0, 0, -4266, 20212, 5466)
        driver.ModeCtrl.assert_called_once_with(1, 1, 5, 0)
    driver.GripperCtrl.assert_not_called()


@pytest.mark.parametrize("preview", [True, False])
def test_initial_goto_replans_after_zero_recovery(sim, monkeypatch, preview):
    from tests.test_rua_return import START
    sim.q = tuple(START)
    monkeypatch.setattr(arm, "confirm_arrival", Mock())
    sim.replies.side_effect = [reply(f"robot.goto('right', by=[0,0,.04], dry_run={preview})"),
                               reply(status="stuck")]
    result = sim.run(collision_check=False)
    if preview:
        sim.execute.assert_not_called()
        assert "0 verified" in result
    else:
        assert "1 verified" in result
        assert sim.execute.call_count == 2
        first, second = (c.args[1] for c in sim.execute.call_args_list)
        np.testing.assert_array_equal(first[-1], second[0])
        np.testing.assert_array_equal(first[-1, 1:3], [0, 0])
        xyz = piper_path.tcp(START)[:3, 3] + [0, 0, .04]
        np.testing.assert_allclose(piper_path.tcp(second[-1])[:3, 3], xyz, atol=.0005)


@pytest.mark.parametrize("preview", [True, False])
def test_initial_preopen_after_limit_recovery(sim, monkeypatch, preview):
    from tests.test_rua_return import START
    sim.q = tuple(START)
    monkeypatch.setattr(arm, "confirm_arrival", Mock())
    sim.replies.side_effect = [reply(f"robot.goto('right', by=[0,0,.04], grip=.5, dry_run={preview})"),
                               reply(status="stuck")]
    sim.run(collision_check=False)
    if preview:
        sim.execute.assert_not_called()
        arm.confirm_arrival.assert_not_called()
        assert "Outside Piper" not in str(sim.replies.call_args_list)
        return
    recovery, jaw, move = (call.args[1] for call in sim.execute.call_args_list)
    np.testing.assert_array_equal(recovery[-1, 1:3], [0, 0])
    np.testing.assert_array_equal(recovery[:, 6], START[6])
    np.testing.assert_array_equal(recovery[-1], jaw[0])
    np.testing.assert_array_equal(jaw[-1], move[0])
    assert jaw[-1, 6] == pytest.approx(.035)
    target = piper_path.tcp(START)[:3, 3] + [0, 0, .04]
    np.testing.assert_allclose(piper_path.tcp(move[-1])[:3, 3], target, atol=.0005)


@pytest.mark.parametrize("pending", [False, True])
def test_startup_uses_independent_standstill(monkeypatch, pending):
    from tests.test_rua_return import START
    reader = mock_motion_feedback(monkeypatch)
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "tx_count", lambda _: 1)
    monkeypatch.setattr(arm, "feedback", lambda _: START)
    monkeypatch.setattr(arm, "time", SimpleNamespace(monotonic=lambda: reader.joint_time))
    original = reader.read

    def frames():
        data = original()
        if pending or reader.joint_time < 2.2:
            data[0x2A1] = bytes([1, 0, 1, 0, 1, 0, 0, 0])
        return data

    reader.read = frames
    obs = arm.Observation(ID, 1., START, 1, scene())
    stop = SimpleNamespace(check=lambda: None, wait=lambda _: False)
    arm.confirm_arrival(obs, START, stop, recovery=True)
    assert 1.21 <= reader.joint_time < 1.3
    reader.expect.assert_not_called()


def test_no_preopen_while_recovery_unconfirmed(sim, monkeypatch):
    from tests.test_rua_return import START
    sim.q = tuple(START)
    confirm = Mock(side_effect=RuntimeError("Firmware arrival not confirmed"))
    monkeypatch.setattr(arm, "confirm_arrival", confirm)
    sim.replies.return_value = reply("robot.goto('right', by=[0,0,.04], grip=.5)")
    with pytest.raises(RuntimeError, match="Firmware arrival not confirmed"):
        sim.run(collision_check=False)
    confirm.assert_called_once()
    sim.execute.assert_not_called()
