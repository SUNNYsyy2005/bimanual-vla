import os
import signal
from unittest.mock import Mock

import pytest

from server_4090 import app as dashboard, gpu_control
from tests import test_dashboard_checkpoint_management as fixtures

URL = "/api/gpus/processes/stop"


@pytest.fixture
def control(tmp_path, monkeypatch):
    monkeypatch.setenv("BIMANUAL_GPU_PROCESS_CONTROL", "1")
    send = Mock()
    monkeypatch.setattr(signal, "pidfd_send_signal", send, raising=False)
    monkeypatch.setattr(gpu_control, "_open_pid", lambda pid: os.open(os.devnull, os.O_RDONLY))
    monkeypatch.setattr(gpu_control, "_identity", lambda pid: "123" if pid == 12345 else None)
    inventory = Mock(return_value=[{"uuid": "GPU-test", "processes": [{"pid": 12345}, {"pid": 9876}]}])
    monkeypatch.setattr(dashboard, "gpu_inventory", inventory)
    app, token, *_ = fixtures.DashboardCheckpointManagementTest()._make_app(tmp_path)
    return (app.test_client(), {"Authorization": "Bearer " + token}, send, inventory,
            {"gpu_uuid": "GPU-test", "pid": 12345, "start_ticks": "123"})


def test_controls_require_header_and_matching_identity(control):
    client, headers, send, inventory, data = control
    processes = client.get("/api/gpus", headers=headers).get_json()["gpus"][0]["processes"]
    assert processes[0]["start_ticks"] == "123" and "start_ticks" not in processes[1]
    assert client.post(URL, json=data).status_code == 401
    for changes, status in [({"pid": 9876}, 409), ({"start_ticks": "456"}, 409),
                            ({"gpu_uuid": "GPU-other"}, 409), ({"force": True}, 409),
                            ({"pid": True}, 400), ({"force": "false"}, 400)]:
        assert client.post(URL, headers=headers, json={**data, **changes}).status_code == status
    inventory.return_value = []
    assert client.post(URL, headers=headers, json=data).status_code == 409
    send.assert_not_called()


def test_process_change_during_inventory(control, monkeypatch):
    client, headers, send, _, data = control
    monkeypatch.setattr(gpu_control, "_identity", Mock(side_effect=["123", "456"]))
    assert client.post(URL, headers=headers, json=data).status_code == 409
    send.assert_not_called()


def test_force_only_after_term_timeout(control, monkeypatch):
    client, headers, send, _, data = control
    poll = Mock()
    poll.poll.side_effect = [[], [(1, 1)]]
    monkeypatch.setattr(gpu_control.select, "poll", lambda: poll)
    assert not client.post(URL, headers=headers, json=data).get_json()["exited"]
    item = client.get("/api/gpus", headers=headers).get_json()["gpus"][0]["processes"][0]
    assert item["can_force"]
    data["force"] = True
    assert client.post(URL, headers=headers, json=data).get_json()["exited"]
    assert client.post(URL, headers=headers, json=data).status_code == 409
    assert [c.args[1] for c in send.call_args_list] == [signal.SIGTERM, signal.SIGKILL]
