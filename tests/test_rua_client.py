"""Exercise the desktop preview without a server, checkpoint or robot."""
import json
import os
import time
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import pytest
from PIL import Image

from bimanual_vla.rua import client


def test_login_and_token(monkeypatch):
    calls = Mock(side_effect=[{"token": "issued"}, {"state": "ready"}, {"state": "stopped"}])
    monkeypatch.setattr(client, "request", calls)
    assert client.connect(client.DEFAULT_URL, "alice", "password")[0] == "issued"
    assert calls.call_args_list[0].kwargs["body"] == {"username": "alice", "password": "password"}
    assert calls.call_args.args == (client.DEFAULT_URL, "rua/status", "issued")
    assert client.connect(client.DEFAULT_URL, "", "direct")[1]["state"] == "stopped"
    assert calls.call_args.args[-1] == "direct"


def test_no_credentials_in_url_or_http_errors(monkeypatch):
    for origin in ("file:///tmp", "http://alice@host", "http://host/a", "http://host?token=x"):
        with pytest.raises(ValueError):
            client.dashboard_url(origin)
    opener = Mock()
    opener.open.side_effect = HTTPError(client.DEFAULT_URL, 401, "sensitive", {}, None)
    monkeypatch.setattr(client, "build_opener", lambda *_: opener)
    with pytest.raises(RuntimeError, match="401") as exc:
        client.connect(client.DEFAULT_URL, "", "sensitive")
    assert "sensitive" not in str(exc.value)
    request = opener.open.call_args.args[0]
    assert request.full_url == client.DEFAULT_URL + "/api/rua/status"
    assert request.get_header("Authorization") == "Bearer sensitive"


def test_preview_only(monkeypatch, tmp_path):
    path = tmp_path / "test.png"
    Image.new("RGBA", (1400, 900)).save(path)
    images = client.load_images([path])
    frame = images["Image 1"]
    assert frame.mode == "RGB" and frame.width * frame.height <= client.PIXELS
    with pytest.raises(ValueError):
        client.load_images([path]*4)
    proposal = {"function": {"name": "unknown", "arguments": "invalid"}}
    message = {"content": "你好", "tool_calls": [proposal]}
    post = Mock(return_value={"choices": [{"message": message}]})
    monkeypatch.setattr(client, "request", post)
    for enabled in (True, False):
        reply = client.preview(client.DEFAULT_URL, "token", "model", "describe", images, enabled)
        assert reply.startswith("你好") and "not executed" in reply and "unknown" in reply
        _, route, _, payload = post.call_args.args
        assert route == "rua/v1/chat/completions" and ("tools" in payload) == enabled
        assert str(path) not in json.dumps(payload)
        assert payload["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert post.call_count == 2


def test_snapshot_closes_camera_even_on_error():
    import numpy as np
    with patch("bimanual_vla.collection.camera.CameraCapture") as capture:
        camera = capture.return_value
        camera.latest_preview_images = {"cam_high": np.zeros((10, 20, 3), dtype=np.uint8)}
        views = client.snapshot({"cam_high": "0", "cam_left_wrist": ""}, 30)
        assert views["Overhead"].size == (20, 10)
        assert capture.call_args.kwargs["cam_ids"] == {"cam_high": "0"}
        camera.read.side_effect = RuntimeError("capture failed")
        with pytest.raises(RuntimeError):
            client.snapshot({"cam_high": "0"}, 30)
        assert camera.close.call_count == 2


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="Requires a Tk display")
def test_unified_gui(tmp_path, monkeypatch):
    import tkinter as tk
    from bimanual_vla.collection.gui import CollectorGUI
    from bimanual_vla.data.panel import DataProcessPanel

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BIMANUAL_VLA_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(DataProcessPanel, "refresh_sources", lambda *_: None)
    monkeypatch.setattr(CollectorGUI, "_refresh_quest_devices", lambda *_: None)
    monkeypatch.setattr(CollectorGUI, "_poll_can_recovery", lambda *_: None)
    root = tk.Tk()
    root.withdraw()

    def switch(name):
        gui.model_selector.set(name)
        gui.model_selector.event_generate("<<ComboboxSelected>>")
        root.update()
        assert gui.model_kind == name
        assert not gui.inference_allow_execution_var.get()

    def wait():
        deadline = time.monotonic() + 3
        while panel.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert not panel.busy

    try:
        gui = CollectorGUI(root)
        gui.set_app_mode("inference")
        gui.inference_async_enabled_var.set(True)
        gui.inference_rtc_enabled_var.set(True)
        gui.inference_allow_execution_var.set(True)
        switch("Local ACT")
        assert gui.local_act_var.get() and not gui.inference_rtc_enabled_var.get()
        assert gui.device_notebook.tab(4, "state") == "hidden"
        gui.inference_allow_execution_var.set(True)
        switch("Remote RUA")
        panel = gui.rua_panel
        assert panel.side.grid_info() and not gui.inference_wall.grid_info()
        with patch("subprocess.Popen") as proc:
            gui.start_inference()
            gui.return_inference_to_initial()
            gui.toggle_connection()
            gui._launch_inference_process([], "")
            proc.assert_not_called()
            with pytest.raises(ValueError, match="preview only"):
                gui._validate_inference_settings()
        monkeypatch.setattr(client, "connect", lambda *_: ("abc", {"state": "ready", "model": "model"}))
        monkeypatch.setattr(client, "preview", lambda *_: "preview response")
        panel.secret.set("test")
        panel._connect()
        assert gui.model_selector.instate(["disabled"])
        wait()
        assert not panel.secret.get()
        panel._show({"Image 1": Image.new("RGB", (8, 8))})
        panel.instruction.insert("end", "Describe the image")
        panel.send.invoke()
        wait()
        assert panel.output.get("1.0", "end-1c") == "preview response"
        panel.url.set("http://other")
        assert not panel.token and panel.send.instate(["disabled"])
        switch("Remote VLA")
        assert gui.inference_wall.grid_info() and gui.inference_rtc_enabled_var.get()
        assert gui.device_notebook.tab(4, "state") == "normal"
    finally:
        root.destroy()
