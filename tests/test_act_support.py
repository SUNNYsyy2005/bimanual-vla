import base64
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from bimanual_vla.data.action_conventions import JOINT_ACTION_SEMANTICS, NEW_GRIPPER_SEMANTICS
from bimanual_vla.training.act_contract import (
    CAMERAS, METADATA, NAMES, checkpoint_directory, checkpoint_metadata, dataset_contract,
)


def write_dataset(root: Path):
    meta = root / "meta"
    meta.mkdir(parents=True)
    features = {key: {"dtype": "float32", "shape": [14], "names": NAMES} for key in ("observation.state", "action")}
    features.update({
        f"observation.images.{key}": {
            "dtype": "video", "shape": [3, 224, 224], "names": ["channels", "height", "width"],
        } for key in CAMERAS
    })
    info = {
        "codebase_version": "v2.1", "schema": "joint", "arm_mode": "bimanual", "arm_side": "both",
        "contract_version": 3, "action_semantics": JOINT_ACTION_SEMANTICS,
        "gripper_semantics": NEW_GRIPPER_SEMANTICS, "action_offset": 1, "total_tasks": 1,
        "total_episodes": 1, "fps": 30, "features": features,
    }
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "tasks.jsonl").write_text('{"task_index": 0, "task": "fold box"}\n')
    (meta / "episodes_stats.jsonl").write_text("{}\n")
    return info


@pytest.mark.parametrize("field,value", [
    ("total_tasks", 2), ("action_offset", 0), ("schema", "delivery"), ("arm_mode", "single"),
])
def test_rejects_unsupported_contract(tmp_path, field, value):
    info = write_dataset(tmp_path)
    info[field] = value
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match=field):
        dataset_contract(tmp_path, 50)


def make_checkpoint(path, contract):
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"weights")
    (path / METADATA).write_text(json.dumps(contract))


def test_act_checkpoint_matches_robot_client(tmp_path):
    from bimanual_vla.deployment.client import validate_policy_metadata

    write_dataset(tmp_path / "data")
    contract = dataset_contract(tmp_path / "data", 50)
    step = tmp_path / "act/folding/checkpoints/000100"
    weights = step / "pretrained_model"
    make_checkpoint(weights, contract)
    assert checkpoint_directory(step) == weights
    protocol = validate_policy_metadata(
        dict(checkpoint_metadata(weights), transport="local_act"), "both", "bimanual", "joint",
        allow_execution=False, expected_transport="local_act",
    )
    assert protocol.action_hz == 30
    assert protocol.action_horizon == 50
    assert protocol.action_dim == 14
    assert not protocol.rtc_supported


def test_dashboard_submits_to_act_environment_and_lists_complete_checkpoints(tmp_path):
    from server_4090.app import TaskManager, create_app

    dataset = tmp_path / "datasets" / "fold"
    write_dataset(dataset)
    checkpoint_root = tmp_path / "checkpoints"
    weights = checkpoint_root / "act/fold/checkpoints/000010/pretrained_model"
    make_checkpoint(weights, dataset_contract(dataset, 50))
    (checkpoint_root / "act/fold/checkpoints/000020/pretrained_model").mkdir(parents=True)
    config = dict(
        openpi_repo=str(tmp_path), openpi_python=sys.executable, dataset_root=str(dataset.parent),
        workspace_root=str(tmp_path / "workspace"), assets_base_dir=str(tmp_path / "assets"),
        checkpoint_base_dir=str(checkpoint_root), base_checkpoint=str(tmp_path / "base"),
        cluster_targets={"h100": dict(
            host="login-server", submit_host="login-server", partition="h100", workdir="/data/openpi",
            dashboard_repo="/data/bimanual", openpi_python="/conda/openpi/bin/python",
            act_python="/conda/act/bin/python", dataset_root="/data/datasets",
            assets_base_dir="/data/assets", checkpoint_base_dir="/data/checkpoints",
            base_checkpoint="/data/base",
        )},
    )
    config_path = tmp_path / "dashboard.json"
    config_path.write_text(json.dumps(config))
    token = "a" * 32
    with patch.dict(os.environ, {"BIMANUAL_VLA_SERVER_TOKEN": token}):
        app = create_app(config_path)
    client = app.test_client()
    assert b'id="actTrainForm"' in client.get("/").data
    headers = {"Authorization": f"Bearer {token}"}
    catalog = client.get("/api/act/checkpoints", headers=headers)
    assert catalog.status_code == 200
    assert catalog.json["targets"][0]["id"] == "h100"
    assert [entry["path"] for entry in catalog.json["checkpoints"]] == [str(weights)]
    with patch.object(TaskManager, "start", return_value={"id": "train-example"}) as start:
        response = client.post("/api/act/train", headers=headers, json={
            "dataset_id": "fold", "exp_name": "dry-run", "execution_target": "h100",
        })
    assert response.status_code == 201, response.json
    kind, runner = start.call_args.args
    commands = json.loads(base64.urlsafe_b64decode(runner[runner.index("--commands-json") + 1]))
    assert kind == "train"
    assert commands[0][:5] == ["env", "PYTHONPATH=/data/bimanual", "/conda/act/bin/python",
                               "-m", "bimanual_vla.training.act"]
    assert "/data/datasets/fold" in commands[0]
    assert "/data/checkpoints/act/dry-run" in commands[0]
