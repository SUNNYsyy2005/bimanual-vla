"""Exercise the desktop preview without a server, checkpoint or robot."""
import sys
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
    monkeypatch.setitem(sys.modules, "keyring", Mock())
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
        prefs = tmp_path / ".config/bimanual-vla/rua/prompts.json"
        prefs.parent.mkdir(parents=True, exist_ok=True)
        prefs.write_text(json.dumps({"selected": True, "tools": True}))
        gui = CollectorGUI(root)
        assert gui.model_kind == "Remote RUA" and gui.rua_panel.tools.get()
        gui.set_app_mode("inference")
        switch("Remote VLA")
        gui.inference_async_enabled_var.set(True)
        gui.inference_rtc_enabled_var.set(True)
        gui.inference_allow_execution_var.set(True)
        switch("Local ACT")
        assert gui.local_act_var.get() and not gui.inference_rtc_enabled_var.get()
        assert gui.device_notebook.tab(4, "state") == "hidden"
        gui.inference_allow_execution_var.set(True)
        switch("Remote RUA")
        panel = gui.rua_panel
        from bimanual_vla.rua import return_home
        import numpy as np
        with patch.object(return_home.arm, "binding", return_value=("serial:test", "can0", 1)), \
                patch.object(return_home, "saved_target", return_value=np.zeros(7)), \
                patch.object(return_home, "run", return_value="home verified") as run, \
                patch("tkinter.messagebox.askyesno", side_effect=[False, True]) as confirm:
            panel.home_button.invoke()
            confirm.assert_called_once()
            run.assert_not_called()
            panel.home_button.invoke()
            assert panel.busy and panel.stop.cget("state") == "normal"
            wait()
            run.assert_called_once()
            assert panel.output.get("1.0", "end-1c") == "home verified"
        panel.calibrate_button.invoke()
        window = gui._camera_calibration
        assert window.winfo_exists() and window.devices["right"] == gui.right_can_var.get()
        assert window.devices["right_wrist"] == gui.right_wrist_var.get()
        window.close()
        panel.sam_mode.set("Off")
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


@pytest.mark.parametrize("user", ["alice", ""])
def test_saved_token_scope_and_removal(monkeypatch, user):
    from bimanual_vla.rua import credentials
    store = {}
    ring = Mock()
    ring.set_password.side_effect = lambda s, a, t: store.update({(s, a): t})
    ring.get_password.side_effect = lambda s, a: store.get((s, a))
    ring.delete_password.side_effect = lambda s, a: store.pop((s, a))
    monkeypatch.setitem(sys.modules, "keyring", ring)
    login = Mock(return_value=("verified", {"state": "ready"}))
    monkeypatch.setattr(client, "connect", login)
    url = client.DEFAULT_URL
    credentials.connect(url, user, "input", "")
    assert list(store.values()) == ["verified"]
    credentials.connect(url + "/", user, "", "")
    login.assert_called_with(url + "/", "", "verified")
    for address, account in [(url, "bob"), ("http://other", user)]:
        with pytest.raises(ValueError, match="No saved"):
            credentials.connect(address, account, "", "")
    assert login.call_count == 2
    credentials.forget(url, user)
    assert not store


@pytest.mark.parametrize("saved", [None, "expired"])
def test_root1_ssh_fallback(monkeypatch, saved):
    from bimanual_vla.rua import credentials
    ring = Mock()
    ring.get_password.return_value = saved
    monkeypatch.setitem(sys.modules, "keyring", ring)
    ssh = Mock(return_value="fresh")
    monkeypatch.setattr(credentials, "_root1_token", ssh)
    login = Mock(side_effect=([client.Unauthorized()] if saved else []) + [("fresh", {"state": "ready"})])
    monkeypatch.setattr(client, "connect", login)
    assert credentials.connect(client.DEFAULT_URL, "root1", "", "")[0] == "fresh"
    ssh.assert_called_once_with()
    login.assert_called_with(client.DEFAULT_URL, "", "fresh")
    assert ring.set_password.call_args.args[-1] == "fresh"


def test_root1_ssh_uses_system_libraries(monkeypatch):
    from bimanual_vla.rua import credentials
    monkeypatch.setenv("LD_LIBRARY_PATH", "/conda/lib")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/test/agent")
    with patch.object(credentials.subprocess, "run") as run:
        run.return_value.stdout = "'example'\n"
        assert credentials._root1_token() == "example"
    env = run.call_args.kwargs["env"]
    assert "LD_LIBRARY_PATH" not in env
    assert env["SSH_AUTH_SOCK"] == "/test/agent"
    assert os.environ["LD_LIBRARY_PATH"] == "/conda/lib"


def test_ssh_scope(monkeypatch):
    from bimanual_vla.rua import credentials
    ring = Mock()
    ring.get_password.return_value = None
    monkeypatch.setitem(sys.modules, "keyring", ring)
    ssh = Mock()
    monkeypatch.setattr(credentials, "_root1_token", ssh)
    for url, user in [("http://other", "root1"), (client.DEFAULT_URL, "alice"), (client.DEFAULT_URL, "")]:
        with pytest.raises(ValueError, match="No saved"):
            credentials.connect(url, user, "", "")
    monkeypatch.setattr(client, "connect", Mock(side_effect=client.Unauthorized()))
    with pytest.raises(client.Unauthorized):
        credentials.connect(client.DEFAULT_URL, "root1", "wrong", "")
    ssh.assert_not_called()


def test_auto_target_response(monkeypatch):
    post = Mock()
    monkeypatch.setattr(client, "request", post)
    image = Image.new("RGB", (40, 40))

    def parse(raw):
        post.return_value = {"choices": [{"message": {"content": raw}, "finish_reason": "stop"}]}
        return client.extract_targets(client.DEFAULT_URL, "fake", "model", "move", {"Overhead": image})

    assert parse('```json\n[{"text":"bowl","role":"pick"},{"text":"plate","role":"place"}]\n```') == (
        client.Target("bowl", "pick"), client.Target("plate", "place"))
    payload = post.call_args.args[-1]
    assert "tools" not in payload and payload["messages"][1]["content"][1]["type"] == "image_url"
    for invalid in ('<plan>move</plan>', '[{"role":"execute","text":"arm"}]',
                    '[{"role":"pick","text":"x","text":"y"}]', '{}'):
        with pytest.raises(ValueError, match="Manual"):
            parse(invalid)


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="Requires a Tk display")
def test_rua_prompts_survive_leave_and_clear(tmp_path):
    import tkinter as tk
    from bimanual_vla.rua.panel import RuaPanel

    root = tk.Tk()
    root.withdraw()
    path = tmp_path / "rua" / "prompts.json"
    def reopen():
        return RuaPanel(root, tk.Frame(root), lambda: ({}, 30), lambda: None, prompt_path=path)
    try:
        panel = reopen()
        prompt = "把黑碗放到盘子上。\nKeep it upright.\n"
        panel.instruction.insert("end", prompt)
        panel.target.set("black bowl, plate")
        panel.url.set("http://gpu:8092")
        panel.user.set("alice")
        panel.sam_mode.set("Manual")
        panel.collision_check.set(False)
        panel.secret.set("never save this")
        panel.right_mode.set(True)
        panel.leave()
        assert "never save this" not in path.read_text()
        assert "secret" not in json.loads(path.read_text())
        assert path.stat().st_mode & 0o777 == 0o600
        restored = reopen()
        assert restored.instruction.get("1.0", "end-1c") == prompt
        assert restored.target.get() == "black bowl, plate"
        assert restored.right_mode.get() and restored.tools.get()
        assert restored.url.get() == "http://gpu:8092" and restored.user.get() == "alice"
        assert restored.sam_mode.get() == "Manual" and not restored.collision_check.get()
        assert not restored.busy and restored.stop_event is None and not restored.follow.get()
        assert not restored.secret.get() and not restored.token and not restored.live
        restored.instruction.delete("1.0", "end")
        restored.target.set("")
        restored.leave()
        assert reopen()._prompts() == {"instruction": "", "target": ""}
    finally:
        root.destroy()


def test_target_format_retry_and_stop(monkeypatch):
    bad = {"choices": [{"message": {"content": "<plan>...</plan>"}}]}
    target = {"targets": [{"text": "black bowl", "role": "pick"}]}
    good = {"choices": [{"message": {"content": [{"type": "text", "text": json.dumps(target)}]}}]}
    post = Mock(side_effect=[bad, good])
    monkeypatch.setattr(client, "request", post)
    args = (client.DEFAULT_URL, "fake", "model", "move", {})
    assert client.extract_targets(*args) == (client.Target("black bowl", "pick"),)
    assert post.call_count == 2
    assert post.call_args_list[0].args[-1]["messages"] != post.call_args.args[-1]["messages"]
    post.reset_mock()
    post.side_effect = [bad, good]
    with pytest.raises(RuntimeError, match="stop"):
        client.extract_targets(*args, Mock(side_effect=[None, RuntimeError("stop")]))
    assert post.call_count == 1
    post.reset_mock()
    post.side_effect = [{"choices": [{"finish_reason": "length", "message": {"content": "[]"}}]}] * 2
    with pytest.raises(ValueError, match="truncated"):
        client.extract_targets(*args)
    assert post.call_count == 2
