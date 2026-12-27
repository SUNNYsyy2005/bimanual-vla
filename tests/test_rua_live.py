"""Stream, local segmentation and supervised follow-up without physical devices."""
import base64
import io
import os
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from bimanual_vla.rua import live, segmentation, client


def test_stream_keeps_only_complete_fresh_views(monkeypatch):
    camera = Mock()
    monkeypatch.setattr(live, "CameraCapture", camera)
    stream = live.LiveCamera({"cam_high": "0", "cam_left_wrist": "1", "cam_right_wrist": "2"}, 60)
    assert camera.call_args.kwargs["cam_ids"] == {"cam_high": "0", "cam_right_wrist": "2"}
    assert camera.call_args.kwargs["fps"] == 30
    frames = {k: np.zeros((3, 2, 5), np.uint8) for k in stream.ids}
    def next_frame(previous, **kwargs):
        return SimpleNamespace(images=frames, monotonic_timestamps=dict.fromkeys(previous, time.monotonic()))
    stream.camera.read_next.side_effect = next_frame
    assert stream.fresh()["Overhead"].size == (5, 2)
    stream._publish(frames, {}, time.monotonic())
    key, images = stream.preview(None)
    assert list(images) == ["Overhead", "Right wrist"]
    assert stream.preview(key)[1] is None
    stream._publish(frames, {}, time.monotonic()-1)
    with pytest.raises(RuntimeError, match="stalled"):
        stream.preview(key)
    stream.camera.read_next.side_effect = None
    stream.camera.read_next.return_value = SimpleNamespace(images=frames, monotonic_timestamps={"cam_high": 0})
    with pytest.raises(RuntimeError, match="Stale"):
        stream.fresh()
    stream.close()
    camera.return_value.close.assert_called_once()


def test_sam_frozen_overlay_and_original(monkeypatch):
    mask = Image.new("1", (20, 20))
    mask.paste(1, (3, 4, 10, 15))
    data = io.BytesIO()
    mask.save(data, "PNG")
    mock = Mock(side_effect=[{"image_id": "id"}, {"masks": [
        {"png_b64": base64.b64encode(data.getvalue()).decode()}]}])
    monkeypatch.setattr(segmentation, "request", mock)
    original = Image.new("RGB", mask.size)
    overlay, hint = segmentation.locate({"Overhead": original}, "red cup")
    assert "Overhead" in hint and "[3, 4, 9, 14]" in hint
    assert original.getbbox() is None and overlay.getbbox() == (3, 4, 10, 15)
    assert mock.call_args.args[1]["image_id"] == "id"
    assert mock.call_args.args[1]["text"] == "red cup"


def test_no_weight_no_process(monkeypatch, tmp_path):
    monkeypatch.setenv("SAM3_CHECKPOINT_PATH", str(tmp_path / "missing.pt"))
    monkeypatch.setattr(segmentation.LocalSAM, "ready", lambda _: False)
    with pytest.raises(RuntimeError, match="weights missing"):
        segmentation.LocalSAM().start()


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="Tk display needed")
def test_live_followup_does_not_execute_twice(monkeypatch):
    import tkinter as tk
    from bimanual_vla.rua import panel as ui, right_arm as arm
    root = tk.Tk()
    root.withdraw()
    try:
        panel = ui.RuaPanel(root, tk.Frame(root), lambda: ({}, 30), lambda: None)
        panel.model = "test"
        panel.instruction.insert("end", "open")
        root.update()
        panel.right_mode.set(True)
        panel._mode()
        stream = Mock()
        stream.fresh.side_effect = [{"Overhead": Image.new("RGB", (10, 10), color)} for color in ("red", "blue")]
        panel.live = stream
        panel.follow.set(True)
        panel.target.set("cup")
        obs = arm.Observation(("serial:test", "canFake", 42), time.monotonic(),
                              (0., .6, -.9, .2, .5, .1, .02), 3)
        monkeypatch.setattr(arm, "capture", lambda *a, live: (live.fresh(), obs))
        monkeypatch.setattr(arm, "verify", lambda _: None)
        monkeypatch.setattr(panel.sam, "start", Mock())
        monkeypatch.setattr(segmentation, "locate", lambda frames, target: (frames["Overhead"], "box"))
        run = Mock(return_value="done")
        monkeypatch.setattr(arm, "execute", run)
        request = Mock(return_value=("proposal", [{"type": "function", "function": {
            "name": "gripper", "arguments": {"arm": "right", "opening": .25}}}]))
        monkeypatch.setattr(client, "preview", request)
        monkeypatch.setattr(ui.messagebox, "askyesno", lambda *a, **kw: True)

        def wait():
            until = time.monotonic() + 3
            while panel.busy and time.monotonic() < until:
                root.update()
                time.sleep(.01)
            assert not panel.busy and panel.pending

        panel._send()
        wait()
        run.assert_not_called()
        panel.review.invoke()
        wait()
        run.assert_called_once()
        assert request.call_count == 2 and request.call_args.kwargs["visual_hint"] == "box"
        assert request.call_args.args[4]["Overhead"].getpixel((0, 0)) == (0, 0, 255)
        panel.leave()
        stream.close.assert_called_once()
        assert panel.pending is None and not panel.follow.get()
    finally:
        root.destroy()
