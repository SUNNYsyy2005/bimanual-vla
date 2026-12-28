"""Offline dual-frame evidence, synchronized capture and modal UI. No CAN or cameras."""
import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from bimanual_vla.rua import wrist_tracking as tracking, wrist_capture as capture, wrist_report

Q = np.array([0., .6, -.9, .2, .5, .1, .02])
DEVICES = ("123", "serial:arm")


def view(dx=0., *, ambiguous=False, occluded=False):
    pose = np.eye(4)
    pose[0, 3] = dx
    points = np.array([[dx, 0., .5], [0., .05, .5]])
    if ambiguous:
        points = np.vstack((points, [0., 0., .5]))
    raw = np.zeros((80, 100, 3))
    raw[..., 2] = .4 if occluded else 1.
    sample = tracking.Sample(Q, raw, np.zeros(raw.shape, np.uint8), np.eye(4),
                             np.array([100., 100., 50., 40.]), DEVICES)
    return tracking.View(sample, pose, np.zeros((len(points), 2)), points, cKDTree(points))


def test_distinct_coordinates_and_repeated_poses():
    ref = view()
    result = tracking.compare(ref, [view(.04), view(.08), view(.08)])
    assert result.label.tolist() == [tracking.FOLLOW, tracking.STATIC]
    assert result.follow.tolist() == [2, 0]
    assert result.fixed.tolist() == [0, 2]
    assert not tracking.compare(ref, [view(.04), view(.0401), view(.041)]).label.any()


def test_occlusion_holes_conflict_and_rotation_axis():
    ref = view()
    assert not tracking.compare(ref, [view(.04, occluded=True), view(.08)]).label.any()
    assert tracking.compare(ref, [view(.04, ambiguous=True), view(.08)]).label[0] == tracking.UNKNOWN
    missing = view(.04)
    missing.sample.raw[:] = 0
    assert not tracking.compare(ref, [missing, view(.08)]).label.any()
    rotated = [view(), view()]
    for other, angle in zip(rotated, (20, 40)):
        other.pose[:3, :3] = Rotation.from_euler('z', angle, degrees=True).as_matrix()
    assert tracking.compare(ref, rotated).label[0] == tracking.UNKNOWN
    shifted = view(.12)
    shifted.tree = cKDTree(ref.xyz)
    assert tracking.compare(ref, [view(.04), view(.08), shifted]).label[0] == tracking.UNKNOWN


def synthetic(q):
    pose = tracking.mounts.transforms(q)["link5"]
    camera = np.diag([1., -1., -1., 1.])
    camera[:3, 3] = [.1, 0., 1.]
    y, x = np.mgrid[:200, :320]
    rays = np.stack(((x-160)/250, (y-100)/250, np.ones_like(x)), axis=-1)
    raw = rays.copy()
    color = np.full(raw.shape, 45, np.uint8)
    for point, tint in ((pose @ [-.08, -.04, 0., 1.], [0, 185, 215]),
                        (np.array([.075, .077, .45, 1.]), [200, 130, 80])):
        a, b, z = tracking.to_local(point[:3], camera)
        region = (x-160-250*a/z)**2 + (y-100-250*b/z)**2 <= 9
        raw[region] *= z
        color[region] = tint
    return tracking.Sample(q, raw, color, camera, np.array([250., 250., 160., 100.]), DEVICES)


@pytest.mark.skipif(not tracking.planning.URDF.is_file(), reason="Piper meshes unavailable")
def test_synthetic_pose_series_and_offline_report(tmp_path):
    for i in range(3):
        q = Q.copy()
        q[1] += i * .2
        capture.save(tmp_path, i+1, synthetic(q))
    samples = capture.load(tmp_path)
    views, results = tracking.analyze(samples)
    assert len(views) == 3
    for item in results:
        assert (item.label == tracking.FOLLOW).any()
        assert (item.label == tracking.STATIC).any()
    path, n = wrist_report.write(tmp_path)
    assert n == 3 and "/*DATA*/" not in path.read_text() and "data:image/png" in path.read_text()
    samples[1].devices = ("999", "serial:arm")
    with pytest.raises(ValueError, match="changed"):
        tracking.validate(samples[1], samples[0])


def frame(t):
    return SimpleNamespace(points_xyz_m=np.full((32, 32, 3), .5), timestamp_s=t,
                           color_rgb=np.zeros((32, 32, 3), np.uint8), intrinsics=(30., 30., 16., 16.))


def test_stability_synchronization_and_duplicates(monkeypatch):
    monkeypatch.setattr(capture.mounts, "transforms", lambda q: {"link5": np.eye(4)})
    camera = np.eye(4)
    camera[:3, 3] = -.5
    s = capture.StablePoses(camera)
    assert "time gap" in s.push(frame(1.), (.8, Q), (1., Q))[1]
    assert "moving" in s.push(frame(1.), (.98, Q), (1.02, Q + .01))[1]
    for i in range(5):
        t = 2 + .1*i
        f = frame(t)
        if i == 2:
            f.points_xyz_m[5, 5, 2] = 1.
        result, status = s.push(f, (t-.02, Q), (t+.02, Q))
    assert result is not None and result[1][5, 5, 2] == 0
    for i in range(5):
        t = 3 + .1*i
        result, status = s.push(frame(t), (t-.02, Q), (t+.02, Q))
    assert result is None and "Repeated" in status


@pytest.mark.skipif(not os.getenv("DISPLAY"), reason="Tk display unavailable")
def test_calibration_dialog_without_tracking(monkeypatch, tmp_path):
    import tkinter as tk
    from bimanual_vla.rua import calibration_ui as ui
    monkeypatch.setattr(ui.ArmView, "listen", lambda _: None)
    monkeypatch.setattr(ui.rgbd, "CONFIG", tmp_path)
    root = tk.Tk()
    root.withdraw()
    try:
        w = ui.CalibrationWindow(root, {"overhead": "serial:123", "right_wrist": "serial:456",
                                         "right": "serial:arm"})
        assert not hasattr(w, "tracking_button")
        assert root.grab_current() == w
        w.close()
    finally:
        root.destroy()


def test_read_only_collector_saves_and_releases(monkeypatch, tmp_path):
    import threading
    stop = threading.Event()
    clock = SimpleNamespace(now=0.)
    camera = Mock()
    def read(timeout_ms):
        clock.now += .06
        return frame(clock.now)
    camera.read.side_effect = read
    def feedback(name):
        clock.now += .02
        return Q, np.eye(4)
    monkeypatch.setattr(capture, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(capture.wrist, "read_state", feedback)
    monkeypatch.setattr(capture.right_arm, "binding", lambda: ("serial:arm", "fake", 1))
    monkeypatch.setattr(capture.rgbd, "overhead_path", lambda s: tmp_path)
    monkeypatch.setattr(capture.rgbd, "RealSenseDepthCamera", lambda *a, **kw: camera)
    monkeypatch.setattr(capture.rgbd, "calibration", lambda *a, **kw: np.eye(4))
    def transforms(q):
        pose = np.eye(4)
        pose[:3, 3] = .5
        return {"link5": pose}
    monkeypatch.setattr(capture.mounts, "transforms", transforms)
    def notify(text, image, count):
        assert clock.now < 3, text
        if count:
            stop.set()
    capture.collect({"right": "serial:arm", "overhead": "serial:123"}, tmp_path, stop, notify)
    camera.close.assert_called_once()
    samples = capture.load(tmp_path)
    assert len(samples) == 1 and samples[0].devices == DEVICES
    np.testing.assert_allclose(samples[0].q, Q)
