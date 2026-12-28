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
    result = segmentation.locate({"Overhead": original}, [client.Target("red cup")])
    overlay, hint = result.overlay, result.hint
    assert "Overhead" in hint and "[3, 4, 9, 14]" in hint
    assert original.getbbox() is None and overlay.getbbox() is not None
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
        panel.sam_mode.set("Manual")
        panel.target.set("cup")
        obs = arm.Observation(("serial:test", "canFake", 42), time.monotonic(),
                              (0., .6, -.9, .2, .5, .1, .02), 3)
        monkeypatch.setattr(arm, "capture", lambda *a, live: (live.fresh(), obs))
        monkeypatch.setattr(arm, "verify", lambda _: None)
        monkeypatch.setattr(panel.sam, "start", Mock())
        monkeypatch.setattr(segmentation, "locate", lambda frames, target: segmentation.Detection(frames["Overhead"], "box", [], []))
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


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="Tk display needed")
def test_mask_precedes_remote_failure(monkeypatch):
    import tkinter as tk
    from threading import Event
    from bimanual_vla.rua.panel import RuaPanel

    root = tk.Tk()
    root.withdraw()
    release = Event()
    try:
        panel = RuaPanel(root, tk.Frame(root), lambda: ({}, 30), lambda: None)
        panel.model = "test"
        panel.instruction.insert("end", "describe")
        panel.sam_mode.set("Manual")
        panel.target.set("cup")
        overlay = Image.new("RGB", (10, 10), "green")
        panel._show({"Overhead": Image.new("RGB", (10, 10))})
        monkeypatch.setattr(panel.sam, "start", Mock())
        monkeypatch.setattr(segmentation, "locate", Mock(return_value=segmentation.Detection(overlay, "box", [], [])))

        def delayed(*args, **kwargs):
            release.wait(4)
            raise RuntimeError("remote failed")

        monkeypatch.setattr(client, "preview", delayed)
        panel._send()
        deadline = time.monotonic() + 3
        while not panel.reference and time.monotonic() < deadline:
            root.update()
        assert panel.busy and panel.reference["SAM3 · Overhead"] is overlay
        release.set()
        while panel.busy and time.monotonic() < deadline:
            root.update()
        assert "remote failed" in panel.output.get("1.0", "end")
        assert panel.reference["SAM3 · Overhead"] is overlay and not panel.pending
    finally:
        release.set()
        root.destroy()


def test_sam3_first_use(monkeypatch, tmp_path):
    monkeypatch.delenv("SAM3_CHECKPOINT_PATH", raising=False)
    monkeypatch.setenv("FAST_RUA_HARNESS", str(tmp_path))
    monkeypatch.setenv("SAM3_PYTHON", str(tmp_path / "python"))
    (tmp_path / "python").touch()
    (tmp_path / "services").mkdir()
    (tmp_path / "services/sam3_server.py").touch()
    checkpoint = tmp_path / "checkpoints/sam3.pt"
    sam = segmentation.LocalSAM()
    monkeypatch.setattr(sam, "ready", Mock(side_effect=[False, False, True, False, True]))
    download = Mock(return_value=SimpleNamespace(returncode=3))
    launch = Mock()
    launch.return_value.poll.return_value = None
    monkeypatch.setattr(segmentation.subprocess, "run", download)
    monkeypatch.setattr(segmentation.subprocess, "Popen", launch)
    with pytest.raises(RuntimeError, match="hf auth login"):
        sam.start()
    launch.assert_not_called()

    def install(*args, **kwargs):
        checkpoint.parent.mkdir()
        checkpoint.touch()
        return SimpleNamespace(returncode=0)

    download.side_effect = install
    sam.start()
    assert str(checkpoint) in launch.call_args.args[0]
    assert launch.call_args.kwargs["env"]["HF_HUB_OFFLINE"] == "1"
    sam.close()
    sam.start()
    assert download.call_count == 2
    sam.close()


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="Tk display needed")
def test_live_preview_layout_and_repeat(monkeypatch):
    import tkinter as tk
    from bimanual_vla.rua.panel import RuaPanel

    root = tk.Tk()
    root.withdraw()
    try:
        panel = RuaPanel(root, tk.Frame(root), lambda: ({}, 30), lambda: None)
        panel.instruction.insert("end", "describe")
        root.update()
        monkeypatch.setattr(panel.canvas, "winfo_width", lambda: 1112)
        monkeypatch.setattr(panel.canvas, "winfo_height", lambda: 560)
        panel.model = "test"
        panel.sam_mode.set("Off")
        panel.live = Mock()
        panel.live_images = {name: Image.new("RGB", (424, 240)) for name in ("Overhead", "Right wrist")}
        panel.live.fresh.return_value = panel.live_images
        request = Mock(return_value="preview")
        monkeypatch.setattr(client, "preview", request)
        panel._refresh()
        assert panel.next_button.instate(["!disabled"])
        panel.next_button.invoke()
        panel._send()
        deadline = time.monotonic() + 5
        while (request.call_count < 2 or panel.busy) and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert panel.live.fresh.call_count == request.call_count == 2
        assert panel.repeat_timer and not panel.pending
        assert panel.photos[0].width() > 1.9 * panel.photos[1].width()
        x, y, _, _, label = panel.tiles[2]
        panel._select_view(SimpleNamespace(x=x+10, y=y+10))
        assert panel.tiles[0][-1] == label == "Sent · Overhead"
        panel.next_button.invoke()
        assert not panel.follow.get() and panel.repeat_timer is None
        panel.leave()
    finally:
        root.destroy()


def test_multi_instance_masks_share_frame(monkeypatch):
    def match(x):
        mask = Image.new("1", (160, 80))
        mask.paste(1, (x, 10, x + 30, 60))
        data = io.BytesIO()
        mask.save(data, "PNG")
        return {"png_b64": base64.b64encode(data.getvalue()).decode()}

    api = Mock(side_effect=[{"image_id": "frame"}, {"masks": [match(1), match(50)]},
                            {"masks": [match(110)]}, {"masks": []}])
    monkeypatch.setattr(segmentation, "request", api)
    original = Image.new("RGB", (160, 80))
    result = segmentation.locate({"Overhead": original}, [
        client.Target("bowl", "pick"), client.Target("plate", "place"), client.Target("cup")])
    assert [c.args[0] for c in api.call_args_list] == ["image", "segment", "segment", "segment"]
    assert all(c.args[1]["image_id"] == "frame" for c in api.call_args_list[1:])
    assert "A2 Pick · bowl" in result.hint and "B1 Place · plate" in result.hint
    assert result.issues == ["bowl: multiple matches", "cup: not found"]
    assert result.overlay.getpixel((12, 45)) != result.overlay.getpixel((120, 45))
    assert not original.getbbox()


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="Tk display needed")
def test_auto_reuses_prompts_but_pauses_on_ambiguity(monkeypatch):
    import tkinter as tk
    from bimanual_vla.rua.panel import RuaPanel

    root = tk.Tk()
    root.withdraw()
    try:
        panel = RuaPanel(root, tk.Frame(root), lambda: ({}, 30), lambda: None)
        panel.model = "test"
        panel.instruction.insert("end", "move the bowl")
        root.update()
        assert panel.sam_mode.get() == "Auto"
        panel.live = Mock()
        image = Image.new("RGB", (80, 80))
        panel.live.fresh.return_value = {"Overhead": image}
        extract = Mock(return_value=(client.Target("bowl", "pick"),))
        monkeypatch.setattr(client, "extract_targets", extract)
        monkeypatch.setattr(panel.sam, "start", Mock())
        locate = Mock(side_effect=[segmentation.Detection(image, "box", [], issues)
                                   for issues in ([], ["multiple matches"])])
        monkeypatch.setattr(segmentation, "locate", locate)
        preview = Mock(return_value="ok")
        monkeypatch.setattr(client, "preview", preview)
        for _ in range(2):
            panel.follow.set(True)
            panel._send()
            deadline = time.monotonic() + 3
            while panel.busy and time.monotonic() < deadline:
                root.update()
                time.sleep(.01)
            assert not panel.busy
        assert not panel.follow.get() and panel.repeat_timer is None and not panel.pending
        assert "Paused" in panel.output.get("1.0", "end")
        assert locate.call_count == 2 and extract.call_count == preview.call_count == 1
        assert preview.call_args.kwargs["overlay"] is image
        panel.leave()
    finally:
        root.destroy()
