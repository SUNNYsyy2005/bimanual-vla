"""The first ACT deployment format: one bimanual joint task."""
from __future__ import annotations

import json
import math
from pathlib import Path

from bimanual_vla.data.action_conventions import JOINT_ACTION_SEMANTICS, NEW_GRIPPER_SEMANTICS

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
DIM = 14
METADATA = "bimanual_act.json"
NAMES = [
    name
    for arm in ("left", "right")
    for name in (
        *(f"{arm}_joint_{i}_rad" for i in range(1, 7)),
        f"{arm}_gripper_opening_fraction",
    )
]


def dataset_contract(root: Path, chunk_size: int) -> dict:
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text())
    required = {
        "codebase_version": "v2.1",
        "schema": "joint",
        "arm_mode": "bimanual",
        "arm_side": "both",
        "contract_version": 3,
        "action_semantics": JOINT_ACTION_SEMANTICS,
        "gripper_semantics": NEW_GRIPPER_SEMANTICS,
        "action_offset": 1,
        "total_tasks": 1,
    }
    for key, expected in required.items():
        if info.get(key) != expected:
            raise ValueError(f"ACT requires dataset {key}={expected!r}; got {info.get(key)!r}")
    if info.get("recap"):
        raise ValueError("ACT does not support RECAP datasets")
    features = info["features"]
    for key in ("observation.state", "action"):
        feature = features.get(key, {})
        if (feature.get("dtype") != "float32" or feature.get("shape") != [DIM]
                or feature.get("names") != NAMES):
            raise ValueError(f"ACT requires canonical left/right 14D joint features in {key}")
    image_keys = {name for name in features if name.startswith("observation.images.")}
    if image_keys != {f"observation.images.{camera}" for camera in CAMERAS}:
        raise ValueError("ACT requires exactly the overhead and two wrist cameras")
    sizes = set()
    for key in image_keys:
        feature = features[key]
        if feature.get("dtype") not in {"image", "video"}:
            raise ValueError(f"Unsupported ACT image feature: {key}")
        names = feature.get("names")
        dims = dict(zip(names, feature["shape"], strict=True)) if names and len(names) == 3 else {}
        h, w, c = (dims.get(name) for name in ("height", "width", "channels"))
        if c != 3 or not isinstance(h, int) or h != w or h <= 0:
            raise ValueError(f"ACT requires a square RGB image for {key}")
        sizes.add(h)
    if len(sizes) != 1:
        raise ValueError("ACT cameras must have the same image size")
    fps = float(info["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("ACT requires positive dataset fps")
    tasks = [json.loads(line) for line in (meta / "tasks.jsonl").read_text().splitlines() if line.strip()]
    if len(tasks) != 1 or not isinstance(tasks[0].get("task"), str) or not tasks[0]["task"].strip():
        raise ValueError("ACT requires one task with a nonempty name")
    if not (meta / "episodes_stats.jsonl").is_file():
        raise ValueError("ACT requires the LeRobot v2.1 episode statistics")
    resize = info.get("image_resize_mode", "stretch")
    if resize not in {"pad", "stretch"}:
        raise ValueError(f"Unsupported ACT image resize mode: {resize}")
    return {
        "version": 1,
        "model_variant": "act",
        "dataset_id": root.name,
        "task": tasks[0]["task"],
        "contract_version": 3,
        "arm_mode": "bimanual",
        "arm_side": "both",
        "schema": "joint",
        "state_dim": DIM,
        "action_dim": DIM,
        "model_action_dim": DIM,
        "state_names": NAMES,
        "action_names": NAMES,
        "camera_keys": list(CAMERAS),
        "action_offset": 1,
        "model_action_start_offset": 1,
        "action_hz": fps,
        "action_horizon": chunk_size,
        "action_semantics": JOINT_ACTION_SEMANTICS,
        "wire_action_semantics": JOINT_ACTION_SEMANTICS,
        "wire_action_convention": "absolute_joint_target",
        "gripper_semantics": NEW_GRIPPER_SEMANTICS,
        "state_gripper_semantics": NEW_GRIPPER_SEMANTICS,
        "image_resize_mode": resize,
        "image_size": sizes.pop(),
        "rtc_supported": False,
    }


def checkpoint_directory(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "pretrained_model").is_dir():
        path /= "pretrained_model"
    missing = [
        name for name in (METADATA, "config.json", "model.safetensors")
        if not (path / name).is_file() or (path / name).stat().st_size == 0
    ]
    if missing:
        raise ValueError(f"Incomplete ACT checkpoint {path}: missing {', '.join(missing)}")
    return path


def checkpoint_metadata(path: Path) -> dict:
    data = json.loads((path / METADATA).read_text())
    expected = {
        "version": 1, "model_variant": "act", "contract_version": 3,
        "schema": "joint", "arm_mode": "bimanual", "arm_side": "both",
        "state_dim": DIM, "action_dim": DIM, "model_action_dim": DIM,
        "state_names": NAMES, "action_names": NAMES, "camera_keys": list(CAMERAS),
        "action_semantics": JOINT_ACTION_SEMANTICS, "wire_action_semantics": JOINT_ACTION_SEMANTICS,
        "wire_action_convention": "absolute_joint_target", "gripper_semantics": NEW_GRIPPER_SEMANTICS,
        "state_gripper_semantics": NEW_GRIPPER_SEMANTICS,
        "action_offset": 1, "model_action_start_offset": 1, "rtc_supported": False,
    }
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"Unsupported ACT checkpoint {key}: {data.get(key)!r}")
    for key in ("image_size", "action_horizon"):
        if type(data.get(key)) is not int or data[key] <= 0:
            raise ValueError(f"Invalid ACT checkpoint {key}: {data.get(key)!r}")
    if (data.get("image_resize_mode") not in {"pad", "stretch"}
            or not math.isfinite(float(data["action_hz"])) or float(data["action_hz"]) <= 0):
        raise ValueError("Invalid ACT checkpoint image or time metadata")
    return data
