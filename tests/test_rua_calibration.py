"""Synthetic pose, depth and session tests. No command port is opened."""
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bimanual_vla.rua import client, episode, planning, rgbd, wrist


def synthetic_samples(overhead):
    rng = np.random.default_rng(123)
    hand = wrist.pose(Rotation.from_rotvec([.3, -.1, .07]).as_matrix(), [.03, .02, .05])
    fixed = wrist.pose(Rotation.from_euler("x", 2.9).as_matrix(), [.3, .12, .63])
    samples = []
    for _ in range(wrist.TOTAL):
        arm = wrist.pose(Rotation.from_rotvec(rng.normal(0, .45, 3)).as_matrix(), rng.normal(0, .13, 3))
        tag = (np.linalg.inv(fixed) @ arm @ hand if overhead else np.linalg.inv(arm @ hand) @ fixed)
        samples.append((arm, tag))
    return samples, fixed if overhead else hand


@pytest.mark.parametrize("overhead", [False, True])
def test_hand_eye_direction_holdout_and_profile(tmp_path, overhead):
    samples, expected = synthetic_samples(overhead)
    path = tmp_path / "calib.json"
    wrist.save(samples, "123", ("serial:test",), path, overhead)
    np.testing.assert_allclose(rgbd.calibration(path, "123", not overhead), expected, atol=1e-7)
    with pytest.raises(ValueError):
        rgbd.calibration(path, "wrong", not overhead)
    before = path.read_bytes()
    samples[-1][1][0, 3] += .05
    with pytest.raises(ValueError, match="consistency"):
        wrist.save(samples, "123", ("serial:test",), path, overhead)
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="rotation diversity"):
        wrist.fit(samples[:1] * wrist.TOTAL, overhead)


@pytest.mark.parametrize("ids", [[0], [1, 3, 7], list(range(1, 10))])
def test_board_pose(ids):
    intr = SimpleNamespace(fx=900., fy=900., ppx=640., ppy=360., coeffs=np.zeros(5))
    k = np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]])
    r, t = np.array([2.9, .12, .2]), np.array([.04, -.01, .54])
    corners = [cv2.projectPoints(wrist.board_points(i), r, t, k, None)[0] for i in ids]
    recovered, count, rms = wrist.estimate(corners, np.array(ids), intr, ids != [0])
    assert count == len(ids) and rms < 1e-5
    np.testing.assert_allclose(recovered, wrist.pose(cv2.Rodrigues(r)[0], t), atol=1e-6)
    with pytest.raises(ValueError):
        wrist.estimate(corners, np.array(ids), intr, ids == [0])


def views():
    xyz = np.ones((24, 24, 3)) * [.1, .2, .45]
    xyz[:2] = np.nan
    frame = SimpleNamespace(color_rgb=np.zeros(xyz.shape, np.uint8), points_xyz_m=xyz)
    base = wrist.pose(np.eye(3), [.04, .02, -.1])
    return rgbd.Views({"Overhead": frame}, {"Overhead": base})


def test_depth_measure_rejects_holes_and_wrong_mask():
    scene = views()
    mask = np.ones((24, 24))
    np.testing.assert_allclose(scene.measure("Overhead", mask), [.14, .22, .35])
    with pytest.raises(ValueError, match="dimensions"):
        scene.measure("Overhead", mask[:10])
    mask[2:] = 0
    with pytest.raises(ValueError, match="insufficient"):
        scene.measure("Overhead", mask)


def test_session_bounds_and_finish():
    task = episode.Episode()
    task.begin()
    task.record("verified execution", "gripper")
    assert "verified execution" in task.begin()
    task.started = time.monotonic() - 601
    with pytest.raises(ValueError, match="Session limit"):
        task.begin()
    assert task.begin() == ""
    call = {"type": "function", "function": {"name": "finish", "arguments": '{"evidence":"on plate"}'}}
    assert episode.finish([call]) == "on plate"
    assert episode.finish([call, call]) is None
    call["function"]["arguments"] = "{}"
    with pytest.raises(ValueError):
        episode.finish([call])


def test_tool_feedback_uses_bound_views(monkeypatch):
    scene = views()
    if episode.perception_session("test", scene, "") is None:
        pytest.skip("Fast-RUA not installed")
    measure = {"id": "test1", "type": "function", "function": {
        "name": "measure", "arguments": '{"view":"Overhead","x":10,"y":12}'}}
    post = Mock(side_effect=[{"choices": [{"message": {"tool_calls": [measure]}}]},
                             {"choices": [{"message": {"content": "result"}}]}])
    monkeypatch.setattr(client, "request", post)
    assert client.preview("url", "fake", "test", "measure", scene, right_opening=.25) == ("result", None)
    result = post.call_args.args[3]["messages"][-1]
    assert result["role"] == "tool" and result["tool_call_id"] == "test1"
    np.testing.assert_allclose(json.loads(result["content"])["surface_m"], [.14, .22, .35])


@pytest.mark.skipif(not planning.URDF.is_file(), reason="Requires Piper + Pika meshes")
def test_planner_rejects_obstacle_and_table():
    q = np.array([0., .6, -.9, .2, .5, .1, .02])
    assert planning.check_path(q, q) >= 5
    with pytest.raises(ValueError, match="Insufficient"):
        planning.check_path(q, q, np.zeros((10, 3)))
    with pytest.raises(ValueError, match="Table|Self collision"):
        below = np.array([0., 1.4, -.1, 0., .5, 0., .04])
        planning.check_path(below, below)


def test_bound_calibration_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(rgbd, "CONFIG", tmp_path)
    monkeypatch.setattr(rgbd, "arm_selector", lambda: "serial:AA")
    over = rgbd.profile_path("Overhead", "123", "serial:AA")
    wrist_path = rgbd.profile_path("Right wrist", "456", "serial:AA")
    wrist.save(synthetic_samples(True)[0], "123", ("serial:AA",), over, True)
    wrist.save(synthetic_samples(False)[0], "456", ("serial:AA",), wrist_path)
    selectors = {"cam_high": "serial:123", "cam_right_wrist": "serial:456"}
    assert rgbd.configured(selectors)
    stream = rgbd.Stream(selectors, 30)
    assert stream.wrist is not None
    frame = views()
    frame.wrist, frame.arm = stream.wrist, stream.arm
    frame.bind_wrist(("serial:AA",), np.eye(4))
    np.testing.assert_allclose(frame.matrices["Right wrist"], stream.wrist)
    with pytest.raises(ValueError, match="Arm changed"):
        frame.bind_wrist(("serial:BB",), np.eye(4))
    monkeypatch.setattr(rgbd, "arm_selector", lambda: "serial:BB")
    assert not rgbd.configured(selectors)
    with pytest.raises(ValueError, match="different arm"):
        rgbd.calibration(over, "123", arm="serial:BB")


def test_strip_pose_uses_full_corners_and_correct_ids():
    intr = SimpleNamespace(fx=900., fy=900., ppx=640., ppy=360., coeffs=np.zeros(5))
    k = np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]])
    r, t = np.array([2.9, .12, .2]), np.array([.04, -.01, .54])
    ids = np.array([12, 10, 11])
    corners = [cv2.projectPoints(wrist.board_points(i), r, t, k, None)[0] for i in ids]
    for n in [2, 3]:
        pose, count, residual = wrist.estimate(corners[:n], ids[:n], intr, "strip")
        assert count == n and residual < 1e-5
        np.testing.assert_allclose(pose, wrist.pose(cv2.Rodrigues(r)[0], t), atol=1e-6)
    with pytest.raises(ValueError):
        wrist.estimate(corners[:1], ids[:1], intr, "strip")
    with pytest.raises(ValueError):
        wrist.estimate(corners, ids, intr, True)


@pytest.mark.skipif(not planning.URDF.is_file(), reason="Requires Piper + Pika meshes")
def test_all_rigid_mounts_fit_one_camera(tmp_path):
    from bimanual_vla.rua import mounts
    camera = wrist.pose(Rotation.from_rotvec([2.95, -.2, .1]).as_matrix(), [.3, .1, .7])
    carrier = wrist.pose(Rotation.from_rotvec([.2, -.6, .7]).as_matrix(), [.015, .02, .05])
    rng = np.random.default_rng(700)
    placements = [mounts.transforms(q) for q in rng.uniform(
        [-1, .1, -1.2, -.5, -.4, -.5, .005], [1, 1., -.1, .5, .4, .5, .085], (wrist.TOTAL, 7))]
    for link in mounts.MOUNTS.values():
        samples = [(p[link], np.linalg.inv(camera) @ p[link] @ carrier) for p in placements]
        out = tmp_path / f"{link}.json"
        wrist.save(samples, "cam", ("serial:test",), out, True, "strip", link)
        info = json.loads(out.read_text())
        assert info["frames"]["mount"] == link and "T_eef_tag" not in info["transforms"]
        assert info["board"] == "3x1" and info["tag_edge_m"] == .032
        np.testing.assert_allclose(info["transforms"]["T_base_camera"], camera, atol=1e-6)
        np.testing.assert_allclose(info["transforms"]["T_mount_tag"], carrier, atol=1e-6)
        np.testing.assert_allclose(wrist.predict(samples[-1][0], camera, carrier, True), samples[-1][1])
    with pytest.raises(ValueError, match="mounting"):
        wrist.save(samples, "cam", ("serial:test",), out, False, True, "link2")


@pytest.mark.skipif(not planning.URDF.is_file(), reason="Requires Piper + Pika meshes")
def test_distal_joints_do_not_change_forearm_or_pass_diversity():
    from bimanual_vla.rua import mounts
    poses = [mounts.transforms([.2, .4, -.6, x, x, x, .01]) for x in np.linspace(-.4, .4, 15)]
    assert not np.allclose(poses[0]["link6"], poses[-1]["link6"])
    assert wrist.coverage([(p["link3"], np.eye(4)) for p in poses], True)[1] < 1e-7
    image = mounts.render(poses[0], "link3", (480, 340), -.9, .45, 1.)
    assert image.shape == (340, 480, 3) and np.any(image[:, :, 0] > 200)


def test_auto_capture_requires_continuous_quality_and_one_per_stop():
    first, second = synthetic_samples(True)[0][:2]
    sampler = wrist.AutoSampler()
    for i in range(6):
        assert not sampler.ready(first, i*.06, .9)
    for i in range(4):
        assert not sampler.ready(first, .4+i*.06, .2)
    assert not sampler.ready(None, .64, .1)
    assert not sampler.ready(first, .70, .2)
    assert not sampler.ready(first, 1.2, .2)  # stale interval must restart the timer
    assert sum(sampler.ready(first, 1.26+i*.06, .2) for i in range(30)) == 1
    assert sum(sampler.ready(second, 3.06+i*.06, .2) for i in range(12)) == 1
    assert "Already captured" in wrist.sample_issue([first], first, True, True)
    assert "Rotation mismatch" in wrist.sample_issue([first], (second[0], first[1]), True, True)


@pytest.mark.parametrize("overhead", [True, False])
def test_auto_captures_diverse_stops_and_skips_repeats(overhead):
    samples, expected = synthetic_samples(overhead)
    picked = []
    sampler = wrist.AutoSampler()
    stamp = 0.
    for sample in samples:
        for frame in [None, *([sample]*20)]:
            stamp += .066
            if sampler.ready(frame, stamp, .2) and not wrist.sample_issue(picked, frame, overhead, True):
                picked.append(frame)
    assert len(picked) == wrist.TOTAL
    np.testing.assert_allclose(wrist.fit(picked, overhead)[0], expected, atol=1e-7)


def test_auto_requests_second_axis():
    def sample(angle):
        pose = wrist.pose(Rotation.from_euler("x", angle, degrees=True).as_matrix(), np.zeros(3))
        return pose, pose
    poses = [sample(angle) for angle in [0, 15, 30, 45]]
    assert "another rotation axis" in wrist.sample_issue(poses, sample(60), True, True)


def test_auto_popup_stops_before_saving(tmp_path, monkeypatch):
    import os
    import tkinter as tk
    from PIL import Image
    from bimanual_vla.rua import calibration_ui as ui
    if not os.environ.get("DISPLAY"):
        pytest.skip("Needs Tk display")
    monkeypatch.setattr(rgbd, "CONFIG", tmp_path)
    monkeypatch.setattr(ui.right_arm, "binding", lambda: ("serial:test", "fake", 1))
    monkeypatch.setattr(ui.ArmView, "listen", lambda _: None)
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(ui, "time", SimpleNamespace(monotonic=lambda: clock.now))
    root = tk.Tk()
    root.withdraw()
    try:
        w = ui.CalibrationWindow(root, {"overhead": "serial:123", "right_wrist": "serial:456",
                                        "right": "serial:test"})
        w.withdraw()
        w.camera.set("Overhead")
        w.refresh()
        assert w.mount == "link3" and w.grid_board == "strip"
        w.identity = ui.right_arm.binding()
        w.worker = SimpleNamespace(is_alive=lambda: True)
        monkeypatch.setattr(w, "after", lambda *args: None)
        w.auto_button.invoke()
        assert w.auto.get()
        image = Image.new("RGB", (16, 16))
        w.auto_frame(None, clock.now, np.inf, "ID 1 · max 2.10 px", False)
        w.auto_frame(None, clock.now, .45, "Collecting valid frames 1/8", True)
        assert "ID 1" in w.last_issue.get() and "1/8" in w.progress.get()
        w.auto_frame(synthetic_samples(True)[0][0], clock.now, .85, "Stable", False)
        assert "0.850" in w.progress.get()
        for sample in synthetic_samples(True)[0]:
            for frame in [None, *([sample] * 9)]:
                clock.now += .067
                w.post(image, "test", frame, clock.now, .25)
                w.poll()
        assert len(w.samples) == 15 and w.solution and not w.auto.get()
        assert not w.last_issue.get()
        assert w.buttons[3].instate(["!disabled"]) and not w.output.exists()
        assert w.switches[2].instate(["disabled"])
        w.undo()
        assert w.solution is None and len(w.samples) == 14
        assert w.buttons[3].instate(["disabled"])
        w.worker = None
        w.close()
    finally:
        root.destroy()


def test_grid_shared_edge_bias_preserves_pitch_and_rejects_shifted_tag():
    intr = SimpleNamespace(fx=657., fy=655., ppx=634., ppy=354., coeffs=np.zeros(5))
    k = np.array([[657., 0., 634.], [0., 655., 354.], [0., 0., 1.]])
    ids = np.arange(1, 10)
    r, t = np.array([2.85, .18, .1]), np.array([.03, -.01, .28])
    corners = []
    for tag in ids:
        nominal = wrist.board_points(tag)
        center = nominal.mean(axis=0)
        actual = center + (nominal - center) * (38.88 / 40)
        corners.append(cv2.projectPoints(actual, r, t, k, None)[0])
    info = {}
    result, count, residual = wrist.estimate(corners, ids, intr, True, diagnostics=info)
    assert count == 9 and info["raw_mean"] > 1 and residual < .1
    assert abs(info["edge_mm"] - 38.88) < .08
    np.testing.assert_allclose(result[:3, 3], t, atol=.0003)
    corners[4] += [6, 1]
    with pytest.raises(ValueError, match="ID 5"):
        wrist.estimate(corners, ids, intr, True)


def test_stability_distinguishes_arm_and_board_motion():
    with pytest.raises(ValueError, match="3/8"):
        wrist.stable_sample([(np.eye(4), np.eye(4)) for _ in range(3)])
    for idx, reason in enumerate(("Arm moving", "Board estimate jitter")):
        history = [(np.eye(4), np.eye(4)) for _ in range(8)]
        history[-1][idx][0, 3] = .005
        with pytest.raises(ValueError, match=reason):
            wrist.stable_sample(history)


def test_recheck_requires_identical_tags_and_original_limits(monkeypatch):
    detector = Mock()
    first = wrist.ReprojectionError("ID 1 max 2.10")
    ids = np.arange(1, 10)
    good = (np.eye(4), 9, .62)
    detector.detectMarkers.return_value = ([], ids[::-1], [])
    monkeypatch.setattr(wrist, "estimate", Mock(side_effect=[first, good]))
    result, info = wrist.estimate_frame(None, [], ids, None, True, detector)
    assert result is good and info["contour"]
    monkeypatch.setattr(wrist, "estimate", Mock(side_effect=[first, ValueError("failed")]))
    with pytest.raises(wrist.ReprojectionError, match="ID 1"):
        wrist.estimate_frame(None, [], ids, None, True, detector)
    detector.detectMarkers.return_value = ([], ids[1:], [])
    monkeypatch.setattr(wrist, "estimate", Mock(side_effect=[first, good]))
    with pytest.raises(wrist.ReprojectionError, match="ID 1"):
        wrist.estimate_frame(None, [], ids, None, True, detector)


def test_offline_shape_flags_rigid_rod_but_not_adjacent_outlier():
    x, angle = np.meshgrid(np.linspace(-.04, .04, 81), np.arange(8) * np.pi / 4)
    rod = np.column_stack((x.ravel(), .003 * np.cos(angle.ravel()), .003 * np.sin(angle.ravel())))
    points = np.vstack((rod, [0., .012, 0.]))
    before = points.copy()
    flags = planning.offline_thin_candidates(points)
    assert flags[:-1][np.abs(rod[:, 0]) < .02].all()
    assert not flags[-1]
    np.testing.assert_array_equal(points, before)


def test_offline_shape_rejects_table_edge_and_sparse_noise():
    x, y = np.meshgrid(np.arange(-20, 21) * .002, np.arange(21) * .002)
    table = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    assert not planning.offline_thin_candidates(table).any()
    assert not planning.offline_thin_candidates(table[:10]).any()
    assert not planning.offline_thin_candidates(np.zeros((20, 3))).any()


def test_surface_distance_uses_face_interior_and_preserves_margin():
    import hppfcl as fcl
    from scipy.spatial import cKDTree
    mesh = fcl.Box(.2, .2, .2)
    skin = cKDTree(np.array([[.1, .1, .1], [-.1, -.1, -.1]]))
    pts = np.array([[0, 0, .10326], [0, 0, .1119], [0, 0, .1121], [0, 0, .13]])
    assert planning.on_surface(pts, skin, mesh).tolist() == [True, True, False, False]
    _, edge = planning.classify_surface(pts, skin, mesh)
    assert edge.tolist() == [False, False, True, False]
    assert (planning.SKIN_M, planning.MARGIN_M, planning.VOXEL_M) == (.012, .006, .003)


def test_cable_allowance_requires_both_wrist_patch_and_surface_distance():
    import hppfcl as fcl
    from scipy.spatial import cKDTree
    # The negative X face is at -27.5 mm. Probe both sides of each
    # local threshold, including an external point just outside the patch.
    mesh = fcl.Box(.055, .2, .2)
    skin = cKDTree([[-.0275, -.1, -.1], [.0275, .1, .1]])
    local = np.array([[-40, -50, 5], [-40, -50, 11.1], [-40, -50, 11.6],
                      [-40.6, -50, 5], [-41.1, -50, 5], [-39, -50, 5]]) / 1000
    inside, edge = planning.classify_surface(local, skin, mesh, geometry_name="link5_0")
    assert inside.tolist() == [True, True, False, True, False, True]
    assert edge.tolist() == [False, False, True, False, True, False]
    for name in ("link7_0", "link6_0", None):
        inside, _ = planning.classify_surface(local, skin, mesh, geometry_name=name)
        assert inside.tolist() == [False, False, False, False, False, True]
    assert (planning.WRIST_CABLE_SKIN_M, planning.WRIST_CABLE_RADIUS_M) == (.0135, .0065)


@pytest.mark.skipif(not planning.URDF.is_file(), reason="Requires Piper + Pika meshes")
def test_measured_wrist_patch_keeps_nearby_obstacle():
    from bimanual_vla.rua import piper_path
    import pinocchio as pin
    q = np.array([-1.544773, .001431, -.001990, -.080966, .328331, .069167, .0003])
    model, geometry = planning.robot()
    scene = geometry.createData()
    pin.updateGeometryPlacements(model, model.createData(), geometry, scene, planning.configuration(q))
    pose = scene.oMg[5]
    local = np.array([[-40.53, -50.18, 3.74], [-40.51, -50.10, 2.88],
                      [-39.97, -48.84, 7.13], [-40.47, -51.30, 2.97]]) / 1000
    _, skin = planning.surfaces()[5]
    assert not planning.on_surface(local, skin, geometry.geometryObjects[5].geometry).any()
    background = np.full((1000, 3), .45)
    cloud = np.vstack([background, local @ pose.rotation.T + pose.translation])
    goal = piper_path.tcp(q)
    goal[2, 3] += .02
    route = piper_path.line(q, goal, lambda: None)
    assert planning.check_route(route, cloud) > 1
    outside = pose.rotation @ np.array([-.04051, -.05010, .0115]) + pose.translation
    with pytest.raises(ValueError, match="Depth obstacle near link5_0"):
        planning.check_route(route, np.vstack([cloud, outside]))


def test_skin_edge_keeps_isolated_obstacle_without_coarse_voxel_expansion(monkeypatch):
    import hppfcl as fcl
    from scipy.spatial import cKDTree
    hull = np.array([[-.1, -.1, -.1], [.1, .1, .1]])
    obj = SimpleNamespace(name="wrist", geometry=fcl.Box(.2, .2, .2))
    objects = [obj, obj]
    monkeypatch.setattr(planning, "robot", lambda: (None, SimpleNamespace(geometryObjects=objects)))
    monkeypatch.setattr(planning, "surfaces", lambda: [(hull, cKDTree(hull))] * 2)
    pose = SimpleNamespace(rotation=np.eye(3), translation=np.array([0., 0., .2]))
    scene = SimpleNamespace(oMg=[pose, pose])
    background = np.full((1000, 3), .45)
    cloud = np.vstack([background, [0., 0., .31], [0., 0., .3122]])
    obstacles = planning.environment(cloud, scene)
    assert len(obstacles) == 2
    pose.translation[2] += .005
    planning.check_world(scene, objects, obstacles)
    pose.translation[2] += .002
    with pytest.raises(ValueError, match="Depth obstacle near wrist"):
        planning.check_world(scene, objects, obstacles)


@pytest.mark.skipif(not planning.URDF.is_file(), reason="Requires Piper + Pika meshes")
def test_measured_pose_obstacle_on_finger_path():
    from bimanual_vla.rua import piper_path
    q = np.array([-1.544773, .001431, -.001990, -.080966, .328331, .069167, .0003])
    goal = piper_path.tcp(q)
    goal[2, 3] += .065
    path = piper_path.line(q, goal, lambda: None)
    background = np.random.default_rng(0).uniform([.4, .4, .01], [.5, .5, .1], size=(4000, 3))
    assert planning.check_route(path, background) > 10
    obstacle = np.vstack([background, [-.000586, -.240402, .211123]])
    with pytest.raises(ValueError, match=r"Depth obstacle near link.*path sample"):
        planning.check_route(path, obstacle)


@pytest.mark.skipif(not planning.URDF.is_file(), reason="Requires Piper + Pika meshes")
def test_mesh_cover_matches_triangle_checks():
    rng = np.random.default_rng(47)
    for (_, index), obj in zip(planning.surfaces(), planning.robot()[1].geometryObjects):
        mesh = obj.geometry
        vertices = mesh.vertices()
        # Include broad faces and points immediately around the distance bands.
        centers = []
        for i in rng.integers(mesh.num_tris, size=128):
            tri = mesh.tri_indices(int(i))
            centers.append(vertices[[tri[0], tri[1], tri[2]]].mean(0))
        direction = rng.normal(size=(len(centers), 3))
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        points = np.concatenate([centers + direction * d for d in
                                 (.008, .01199, .01201, .015, .01799, .01801, .035)])
        reference = planning.classify_surface(points, index.vertices, mesh, geometry_name=obj.name)
        result = planning.classify_surface(points, index, mesh, geometry_name=obj.name)
        np.testing.assert_array_equal(result, reference, err_msg=obj.name)


@pytest.mark.skipif(not planning.URDF.is_file(), reason="Requires Piper + Pika meshes")
def test_swept_boxes_include_intermediate_poses_and_voxel_margin():
    import pinocchio as pin
    model, geometry = planning.robot()
    data, scene = model.createData(), geometry.createData()
    points = [planning.configuration([angle, .6, -.9, .2, .5, .1, .02])
              for angle in (-1., 0., 1.)]
    boxes = planning._swept_boxes(points, model, geometry, None)
    assert len(boxes) == len(geometry.geometryObjects)-1
    pad = planning.MARGIN_M + planning.VOXEL_M
    for q in points:
        pin.updateGeometryPlacements(model, data, geometry, scene, q)
        for i, (lo, hi) in enumerate(boxes, 1):
            pose = scene.oMg[i]
            world = geometry.geometryObjects[i].geometry.vertices() @ pose.rotation.T + pose.translation
            assert (world >= lo + pad).all() and (world <= hi - pad).all()
