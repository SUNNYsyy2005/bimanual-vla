"""Offline coverage for embedded cameras and analysis clock alignment."""
import json
import os
import select
import socket
from types import SimpleNamespace

import cv2
import numpy as np

from bimanual_vla.collection.camera import CameraPreview
from bimanual_vla.collection.preview_channel import ENV_KEY, receive
from bimanual_vla.data.playback import Recordings


def test_preview_socket_preserves_rgb_and_throttles(monkeypatch):
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with parent:
        parent.setblocking(False)
        monkeypatch.setenv(ENV_KEY, str(child.detach()))
        preview = CameraPreview(enabled=True, fps=1)
        try:
            assert ENV_KEY not in os.environ
            assert preview.due()
            preview.update({"cam_high": np.full((60, 80, 3), [250, 10, 5], np.uint8)})
            assert not preview.due()
            assert select.select([parent], [], [], 2)[0]
            image = receive(parent)["cam_high"]
            assert image.shape == (60, 80, 3)
            np.testing.assert_allclose(image[0, 0], [250, 10, 5], atol=4)
        finally:
            preview.close()


def test_episode_timestamp_seek_and_legacy_index(tmp_path):
    path = tmp_path / "episode.npz"
    frames = np.arange(4 * 5 * 6 * 3, dtype=np.uint8).reshape(4, 5, 6, 3)
    np.savez_compressed(path, images_cam_high=frames,
                        image_timestamps_cam_high=[9, 10.01, 11.01, 12.01],
                        images_cam_wrist=frames.transpose(0, 3, 1, 2).copy())
    with Recordings(SimpleNamespace(path=path, timestamps=[10, 11, 12], kind="episode")) as recordings:
        recordings.load()
        for sample in (2, 0, 1):
            np.testing.assert_equal(recordings.frame("cam_high", sample), frames[sample + 1])
            np.testing.assert_equal(recordings.frame("cam_wrist", sample), frames[sample])


def test_run_jpeg_uses_monotonic_time_and_ignores_truncated_tail(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    with (videos / "timestamps.jsonl").open("w") as stream:
        for i in range(2):
            cv2.imwrite(str(videos / f"{i}.jpg"), np.full((16, 16, 3), 120 * i, np.uint8))
            print(json.dumps(dict(camera="cam_high", frame_index=i, storage=f"videos/{i}.jpg",
                                  timestamp=50 + i, monotonic_timestamp=1 + i)), file=stream)
        stream.write("{")
    data = SimpleNamespace(path=tmp_path, timestamps=[100, 101], monotonic_timestamps=[1, 2], kind="run")
    with Recordings(data) as recordings:
        recordings.load()
        assert recordings.frame("cam_high", 0).mean() == 0
        assert recordings.frame("cam_high", 1).mean() == 120


def test_bridge_subprocess_does_not_need_a_display():
    import subprocess
    import sys

    script = """
import numpy as np
import time
from bimanual_vla.collection.camera import CameraPreview
preview = CameraPreview(enabled=True)
preview.update({key: np.full((360, 640, 3), value, np.uint8)
                for key, value in [('cam_high', 30), ('cam_left_wrist', 90), ('cam_right_wrist', 160)]})
time.sleep(0.4)
preview.close()
"""
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with parent, child:
        parent.setblocking(False)
        subprocess.run([sys.executable, "-c", script], check=True, timeout=10,
                       env={**os.environ, "DISPLAY": "", ENV_KEY: str(child.fileno())},
                       pass_fds=(child.fileno(),))
        images = receive(parent)
        assert set(images) == {"cam_high", "cam_left_wrist", "cam_right_wrist"}
        assert abs(images["cam_right_wrist"].mean() - 160) < 4


def test_mp4_seek(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    writer = cv2.VideoWriter(str(videos / "cam_high.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    if not writer.isOpened():
        import pytest
        pytest.skip("OpenCV lacks an MP4 encoder")
    try:
        with (videos / "timestamps.jsonl").open("w") as stream:
            for i in range(4):
                writer.write(np.full((48, 64, 3), 60 * i, np.uint8))
                print(json.dumps(dict(camera="cam_high", frame_index=i, storage="videos/cam_high.mp4",
                                      timestamp=10 + i / 10)), file=stream)
    finally:
        writer.release()
    data = SimpleNamespace(path=tmp_path, timestamps=[10.02, 10.12, 10.31], kind="run")
    with Recordings(data) as recordings:
        recordings.load()
        for sample, value in ((2, 180), (0, 0), (1, 60)):
            assert abs(recordings.frame("cam_high", sample).mean() - value) < 8


def test_legacy_single_arm_camera_names(tmp_path):
    path = tmp_path / "ep_0001.npz"
    frames = np.zeros((2, 6, 8, 3), np.uint8)
    np.savez_compressed(path, image=frames, wrist_image=frames)
    with Recordings(SimpleNamespace(path=path, timestamps=[10, 11], kind="episode")) as recordings:
        recordings.load()
        assert set(recordings.tracks) == {"cam_high", "cam_wrist"}


def test_configured_roots_match_analysis_and_recording(tmp_path):
    from bimanual_vla.collection.gui import CollectorGUI
    gui = SimpleNamespace(out_var=SimpleNamespace(get=lambda: str(tmp_path / "dataset")),
                          record_root_var=SimpleNamespace(get=lambda: str(tmp_path / "runs")))
    assert CollectorGUI._data_process_roots(gui) == (CollectorGUI.record_root_dir.fget(gui),
                                                     CollectorGUI.dataset_root_dir.fget(gui))


def test_preview_routes_single_arm_aliases_without_mixing_sides():
    from bimanual_vla.collection.gui import preview_slots

    for side, other in (("left", "right"), ("right", "left")):
        slots = preview_slots(side)
        assert slots["cam_wrist"] == slots[f"cam_{side}_wrist"] == "primary_wrist"
        assert f"cam_{other}_wrist" not in slots
    slots = preview_slots("both")
    assert "cam_wrist" not in slots
    assert slots["cam_left_wrist"] != slots["cam_right_wrist"]


def test_preview_timeout_and_recovery_follow_slot_not_alias(monkeypatch):
    from bimanual_vla.collection import gui, preview_channel

    messages = {}
    frames = {}
    slots = gui.preview_slots("right")
    app = SimpleNamespace(
        preview_channel=object(), preview_started=0, preview_seen={}, preview_key_to_slot=slots,
        _set_preview_message=messages.__setitem__,
        _show_preview=lambda images: [messages.pop(slots[key], None) for key in images],
    )
    monkeypatch.setattr(preview_channel, "receive", lambda channel: frames)
    for seconds, key, expected in (
        (1, "cam_high", None),
        (9, "cam_high", "No preview frames received"),
        (10, "cam_wrist", None),
        (13, "cam_right_wrist", None),
        (16, "cam_high", "Signal lost"),
        (17, "cam_wrist", None),
    ):
        monkeypatch.setattr(gui, "time", SimpleNamespace(monotonic=lambda: seconds))
        frames.clear()
        frames[key] = object()
        gui.CollectorGUI._poll_inference_preview(app)
        assert messages.get("primary_wrist") == expected
