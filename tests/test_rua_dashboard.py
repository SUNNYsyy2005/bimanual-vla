from unittest.mock import Mock

import pytest
from flask import Flask

from server_4090 import rua_service as rua
from tests import test_dashboard_checkpoint_management as dashboard


@pytest.fixture
def client(monkeypatch, tmp_path):
    app = Flask(__name__)
    app.register_blueprint(rua.api)
    monkeypatch.setattr(rua, "ENV", tmp_path)
    monkeypatch.setattr(rua, "ROOT", tmp_path)
    (tmp_path / "vllm").touch()
    (tmp_path / "python").touch()
    monkeypatch.setattr(rua, "active", lambda unit: False)
    monkeypatch.setattr(rua, "ready", lambda model: model == "4B")
    monkeypatch.setattr(rua, "launch", Mock())
    monkeypatch.setattr(rua, "gpus", lambda: [
        dict(index=1, uuid="GPU-test", free=22000, total=24576),
        dict(index=3, uuid="GPU-busy", free=8100, total=24576)])
    return app.test_client()


def test_auth_and_ui(tmp_path):
    app, token, *_ = dashboard.DashboardCheckpointManagementTest()._make_app(tmp_path)
    client = app.test_client()
    assert b'id="ruaPanel"' in client.get("/").data
    assert client.get("/api/rua/status").status_code == 401
    assert client.post("/api/rua/start", json={}).status_code == 401
    response = client.post("/api/rua/start", headers={"Authorization": "Bearer "+token}, json={})
    assert response.status_code == 400


def test_launch(client):
    data = client.get("/api/rua/status").get_json()
    assert data["models"]["4B"]["ready"] and not data["models"]["9B"]["ready"]
    assert client.post("/api/rua/start", json={"model": "4B", "gpu": 1}).status_code == 202
    unit, *args = rua.launch.call_args.args
    assert unit == rua.UNIT and "127.0.0.1" in args and "Fast-RUA-4B-SFT" in args
    assert "--setenv=CUDA_VISIBLE_DEVICES=GPU-test" in args


@pytest.mark.parametrize("model,gpu,code", [
    ("../../tmp", 1, 400), ("4B", True, 400), ("4B", 0, 409), ("4B", 3, 409), ("9B", 1, 409)])
def test_reject(client, model, gpu, code):
    assert client.post("/api/rua/start", json=dict(model=model,gpu=gpu)).status_code == code
    rua.launch.assert_not_called()


def test_already_running(client, monkeypatch):
    monkeypatch.setattr(rua, "active", lambda unit: True)
    assert client.post("/api/rua/start", json={"model":"4B","gpu":1}).status_code == 409
    monkeypatch.setattr(rua, "command", Mock())
    assert client.post("/api/rua/stop", json={}).status_code == 202
    rua.command.assert_called_once_with("systemctl", "--user", "stop", "--no-block", rua.UNIT)


def test_download(client):
    assert client.post("/api/rua/download", json={"model":"9B"}).status_code == 202
    assert rua.launch.call_args.args[-1] == "9B"


def test_no_external_images(client):
    data = {"messages":[{"role":"user","content":[{"type":"image_url",
            "image_url":{"url":"https://example.com/image.jpeg"}}]}]}
    assert client.post("/api/rua/v1/chat/completions", json=data).status_code == 400
    data["messages"][0]["content"][0]["image_url"]["url"] = "data:image/png;base64,AAAA"
    assert client.post("/api/rua/v1/chat/completions", json=data).status_code == 409


@pytest.mark.parametrize("stream", [True, False])
def test_gateway(client, monkeypatch, stream):
    import io
    import json
    monkeypatch.setattr(rua, "current_model", lambda: "Fast-RUA-4B-SFT")
    output = b'data: {"choices":[]}\n\ndata: [DONE]\n\n' if stream else b'{"choices":[]}'
    upstream = io.BytesIO(output)
    def mock_open(req, timeout):
        assert req.full_url == "http://127.0.0.1:18301/v1/chat/completions"
        payload = json.loads(req.data)
        assert payload.get("stream", False) == stream
        assert payload["model"] == "Fast-RUA-4B-SFT"
        assert "chat_template" not in payload
        return upstream
    monkeypatch.setattr(rua.local, "open", mock_open)
    response = client.post("/api/rua/v1/chat/completions", json={
        "stream":stream, "chat_template":"ignored", "messages":[{"role":"user","content":"test"}]})
    if stream:
        assert response.mimetype == "text/event-stream" and response.data == output
    else:
        assert response.get_json() == {"choices":[]}
    response.close()
    assert upstream.closed


def test_checkpoint_integrity_and_resume(tmp_path, monkeypatch):
    import hashlib
    from server_4090 import rua_models as models
    monkeypatch.setattr(models, "ROOT", tmp_path)
    data = b"abcde"
    monkeypatch.setitem(models.MODELS, "4B", ("rev", len(data), hashlib.sha256(data).hexdigest()))
    monkeypatch.setattr(models.shutil, "disk_usage", lambda path: Mock(free=5*1024**3))
    folder = models.directory("4B")
    folder.mkdir(parents=True)
    (folder/"model.safetensors.part").write_bytes(b"ab")
    def get(args, check):
        target = args[args.index("-o")+1]
        if "-r" in args:
            assert args[args.index("-r")+1] == "2-4"
            target.write_bytes(b"cde")
        else:
            target.write_text("test")
    monkeypatch.setattr(models.subprocess, "run", get)
    models.download("4B")
    assert models.ready("4B")
    assert (folder/"model.safetensors").read_bytes() == data
    (folder/"model.safetensors").unlink()
    (folder/"model.safetensors.part").write_bytes(b"xxxxx")
    with pytest.raises(ValueError, match="SHA256"):
        models.download("4B")
    assert not models.ready("4B")
