"""GUI for collecting single-arm or bimanual output-arm episodes.

The GUI records the same explicit NPZ contracts as :mod:`collect_output_arm`:
single-arm 7D/10D with two cameras, or bimanual 14D/20D in fixed left+right
order with three cameras.  It reads measured output-arm feedback only; for
same-step master-arm joint commands use :mod:`teleop_single` or :mod:`teleop`.

The live view stays in the Tk window and shows every active RGB camera plus one
compact seven-value state row per arm. Missing or stale hardware feedback is
still rejected before and during recording.
"""

from __future__ import annotations

from bimanual_vla.collection.can_identity import (list_can_adapters, validate_can_selector,
                                                 resolve_can_selector, resolve_can_pair, load_can_bindings, save_can_bindings)
from bimanual_vla.hardware_config import load_hardware_config, save_hardware_config, role_selector

import json
import math
import os
import pathlib
import queue
import re
import shutil
import signal
import subprocess
import tempfile
import sys
import threading
import time
import socket
import uuid
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import replace
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from bimanual_vla.deployment.pose_trajectory import PoseTrajectoryConfig
from bimanual_vla.deployment.execution_defaults import (
    DEFAULT_ACTION_HZ, DEFAULT_SERVO_HZ, DEFAULT_INFERENCE_SPEED_PCT, DEFAULT_TRAJECTORY_MAX_SPEED_RAD_S,
    DEFAULT_TRAJECTORY_MAX_ACCELERATION_RAD_S2, DEFAULT_TRAJECTORY_MAX_JERK_RAD_S3,
)

try:
    from PIL import Image, ImageTk
except ImportError:  # pragma: no cover - OpenCV fallback is for minimal installs.
    Image = None
    ImageTk = None

from bimanual_vla.collection.session import CollectionConfig, CollectionSession, SessionState
from bimanual_vla.device_guard import DeviceCheckRejected, arm_role_request, camera_role_request, check_devices
from bimanual_vla.collection.camera import select_video_device, enumerate_rgb_camera_identities
from bimanual_vla.collection.output import (
    DEFAULT_CAN,
    DEFAULT_CAMERA_FPS,
    DEFAULT_HIGH_DEVICE,
    DEFAULT_LEFT_CAN,
    DEFAULT_LEFT_WRIST_DEVICE,
    DEFAULT_RIGHT_CAN,
    DEFAULT_RIGHT_WRIST_DEVICE,
    DEFAULT_WRIST_DEVICE,
    CAMERA_SOURCE_HW,
    next_episode_index,
)
from bimanual_vla.data.contract import BIMANUAL, DELIVERY_SCHEMA, JOINT_SCHEMA, SINGLE_ARM, EpisodeContract
from bimanual_vla.data.action_conventions import rotation6d_to_matrix
from bimanual_vla.data.upload import DEFAULT_SERVER, safe_dataset_name
from bimanual_vla.data.arm_geometry import normalize_arm_base_offset
from bimanual_vla.data.panel import DataProcessPanel


# Collection uses 224x224 stretch images; legacy inference may still letterbox.
# The preview restores the native aspect according to the active resize mode.
CAMERA_PREVIEW_ASPECT = CAMERA_SOURCE_HW[1] / CAMERA_SOURCE_HW[0]
PREVIEW_SLOTS = (
    ("high", "Overhead camera"),
    ("primary_wrist", "Left wrist camera"),
    ("right_wrist", "Right wrist camera"),
)
PREVIEW_DEFAULT_HW = (320, 560)
ADD_DATASET_OPTION = "Add new dataset..."
EPISODE_FILE_RE = re.compile(r"ep_\d+\.npz")
CAN_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")
CAN_BITRATE = 1_000_000
GUI_PREFERENCES_PATH = pathlib.Path("~/.config/bimanual-vla/collect_gui_preferences.json").expanduser()
RETURN_POSE_PATH = pathlib.Path("~/.config/bimanual-vla/return_pose.json").expanduser()
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_STORAGE_ROOT = pathlib.Path("/mnt/nvme0n1p1/bimanual-vla")
if not DATA_STORAGE_ROOT.is_dir():
    DATA_STORAGE_ROOT = PROJECT_ROOT
DATA_STORAGE_ROOT = pathlib.Path(os.environ.get("BIMANUAL_VLA_DATA_ROOT", DATA_STORAGE_ROOT))
_can_helper_config = pathlib.Path(
    os.environ.get(
        "BIMANUAL_VLA_CAN_ACTIVATE_SCRIPT",
        str(PROJECT_ROOT / "piper_sdk" / "piper_sdk" / "can_activate.sh"),
    )
).expanduser()
CAN_ACTIVATE_SCRIPT = (
    _can_helper_config if _can_helper_config.is_absolute()
    else (PROJECT_ROOT / _can_helper_config).resolve()
)
RTC_CLIENT_MODULE = "bimanual_vla.deployment.client"
DATA_UPLOAD_MODULE = "bimanual_vla.data.upload"
EPISODE_VIEWER_MODULE = "bimanual_vla.data.viewer"


class _EnglishMessageBox:
    """Message dialogs with explicit English controls.

    Tk's native messagebox obtains button captions from the desktop locale.
    That made the otherwise English GUI show garbled localized captions, so
    all GUI messages use the same small modal dialog as confirmations.
    """

    @staticmethod
    def _show(title: str, message: str, parent: tk.Misc | None = None) -> None:
        owner = parent or tk._default_root
        if owner is None:
            return
        dialog = tk.Toplevel(owner)
        dialog.title(str(title))
        dialog.transient(owner)
        dialog.resizable(False, False)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=16)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=str(message), justify="left", wraplength=560).pack(
            anchor="w", fill="x"
        )
        ttk.Button(body, text="OK", command=dialog.destroy, style="Accent.TButton").pack(
            anchor="e", pady=(16, 0)
        )
        dialog.bind("<Return>", lambda _event: dialog.destroy())
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.wait_window()

    def showinfo(self, title: str, message: str, **kwargs: object) -> None:
        self._show(title, message, kwargs.get("parent"))

    def showwarning(self, title: str, message: str, **kwargs: object) -> None:
        self._show(title, message, kwargs.get("parent"))

    def showerror(self, title: str, message: str, **kwargs: object) -> None:
        self._show(title, message, kwargs.get("parent"))

    def askyesno(self, title: str, message: str, **kwargs: object) -> bool:
        return ask_english_yes_no(kwargs.get("parent") or tk._default_root, title, message)


# Keep the existing call sites and test seams, but remove locale-dependent
# native message boxes from the application.
messagebox = _EnglishMessageBox()


def _hardware_set_selector(config: dict[str, object], role: str, selector: str) -> dict[str, object]:
    """Update one identity in the shared hardware file."""
    result = json.loads(json.dumps(config))
    selector = str(selector or "").strip()
    if role in {"left", "right", "single"}:
        result.setdefault("arms", {}).setdefault(role, {})["can"] = {"selector": selector}
    else:
        # Camera identity is a serial/model record.  A resolved /dev/videoN
        # node is a runtime handle and must never replace that identity.
        if selector.lower().startswith("serial:"):
            camera = result.setdefault("cameras", {}).setdefault(role, {})
            camera["selector"] = selector
            camera["serial"] = selector.split(":", 1)[1]
    return result


def fluid_label(label: ttk.Label) -> ttk.Label:
    """Size a text label by the slot the layout gives it, not by its text.

    A one-character request keeps changing text out of the parent's size
    computation, and wrapping follows the allocated width, so text reflows
    as the window scales instead of pushing neighbouring panels.  Grid it
    with sticky="ew" (or pack with fill="x").
    """
    def rewrap(event: tk.Event) -> None:
        if label.cget("wraplength") != max(1, event.width):
            label.configure(wraplength=max(1, event.width))

    label.configure(width=1)
    label.bind("<Configure>", rewrap, add="+")
    return label


def resolve_gui_path(value: str | pathlib.Path) -> pathlib.Path:
    raw = str(value).strip()
    if not raw:
        raise ValueError("Path cannot be empty")
    path = pathlib.Path(raw).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_gui_preferences(path: str | pathlib.Path = GUI_PREFERENCES_PATH) -> dict[str, object]:
    """Load non-project GUI preferences without making startup fragile."""
    try:
        value = json.loads(pathlib.Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def load_eef_pose_profiles(preferences):
    """Migrate old smoothing settings only to the existing local IK mode."""
    saved = preferences.get("inference_eef_pose_profiles", {})
    profiles = {}
    for mode in ("local_ik_joint", "piper_eef"):
        item = saved.get(mode, {}) if isinstance(saved, dict) else {}
        if not isinstance(item, dict):
            item = {}
        settings = item.get("settings", {})
        if not isinstance(settings, dict):
            settings = {}
        profiles[mode] = dict(enabled=bool(item.get("enabled", preferences.get(
            "inference_pose_trajectory_enabled", False) if mode == "local_ik_joint" else False)),
            settings={name: str(settings.get(name, preferences.get("inference_pose_" + name, default)
                if mode == "local_ik_joint" else default)) for name, default in vars(PoseTrajectoryConfig()).items()})
    return profiles


def save_gui_preferences(
    values: dict[str, object],
    path: str | pathlib.Path = GUI_PREFERENCES_PATH,
) -> None:
    """Persist GUI credentials/settings in a user-only file."""
    target = pathlib.Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(values, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.chmod(temporary, 0o600)
    temporary.replace(target)


def return_pose_matches_inference_config(
    path: str | pathlib.Path,
    *,
    arm_mode: str,
    arm_side: str,
    can: str,
    left_can: str,
    right_can: str,
) -> bool:
    """Return whether a saved pose is safe to pass to the current client.

    Return poses are shared by GUI sessions, so an old bimanual pose must not
    be handed to a single-arm client (or vice versa).  Keep this check here so
    startup can skip stale files instead of letting the child process fail
    after cameras and CAN have already been opened.
    """
    try:
        saved = json.loads(pathlib.Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(saved, dict) or saved.get("arm_mode") != arm_mode:
        return False
    if arm_mode == BIMANUAL:
        if saved.get("left_can") != left_can or saved.get("right_can") != right_can:
            return False
        expected_size = 14
    else:
        if saved.get("arm_side") != arm_side or saved.get("can") != can:
            return False
        expected_size = 7
    qpos = saved.get("qpos")
    try:
        values = np.asarray(qpos, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return values.shape == (expected_size,) and bool(np.isfinite(values).all())


def validate_can_name(can_name: str) -> str:
    """Validate a SocketCAN interface name before passing it to system tools."""
    name = can_name.strip()
    if not CAN_NAME_RE.fullmatch(name):
        raise ValueError(f"invalid CAN interface name: {can_name!r}")
    return name


def parse_can_bus_info(output: str) -> str:
    """Extract one USB bus-info value from ``ethtool -i`` output."""
    match = re.search(r"^bus-info:\s*(\S+)\s*$", output, flags=re.MULTILINE)
    if match is None:
        raise RuntimeError("ethtool output does not contain bus-info")
    return match.group(1)


def parse_can_link_status(output: str, can_name: str) -> dict[str, object]:
    """Parse operational state and bitrate from ``ip -details link`` output."""
    name = validate_can_name(can_name)
    header = re.search(
        rf"^\d+:\s+{re.escape(name)}:\s+<([^>]*)>",
        output,
        flags=re.MULTILINE,
    )
    bitrate = re.search(r"\bbitrate\s+(\d+)\b", output)
    flags = set() if header is None else set(header.group(1).split(","))
    return {
        "name": name,
        "up": "UP" in flags,
        "bitrate": None if bitrate is None else int(bitrate.group(1)),
    }


def build_can_activation_command(
    can_name: str,
    bus_info: str,
    *,
    helper_path: str | pathlib.Path = CAN_ACTIVATE_SCRIPT,
) -> list[str]:
    """Build a password-free command for activating one physical CAN adapter."""
    name = validate_can_name(can_name)
    address = bus_info.strip()
    if not address or any(character.isspace() for character in address):
        raise ValueError(f"invalid CAN USB bus-info: {bus_info!r}")
    return [
        "sudo",
        "-S",
        "-p",
        "",
        "bash",
        str(pathlib.Path(helper_path)),
        name,
        str(CAN_BITRATE),
        address,
    ]


def activate_can_interfaces(
    can_names: list[str] | tuple[str, ...],
    password: str,
    *,
    expected_bus_info: dict[str, str] | None = None,
    helper_path: str | pathlib.Path = CAN_ACTIVATE_SCRIPT,
    runner=subprocess.run,
) -> dict[str, dict[str, object]]:
    """Activate and verify one or two SocketCAN interfaces at Piper bitrate."""
    names = tuple(validate_can_name(value) for value in can_names)
    if not names:
        raise ValueError("at least one CAN interface is required")
    if len(set(names)) != len(names):
        raise ValueError("CAN interface names must be distinct")
    helper = pathlib.Path(helper_path)
    if not helper.is_file():
        raise FileNotFoundError(f"CAN activation helper not found: {helper}")

    list_result = runner(
        ["ip", "-brief", "link", "show", "type", "can"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    if list_result.returncode != 0:
        detail = (list_result.stderr or list_result.stdout).strip()
        raise RuntimeError(f"cannot list CAN interfaces: {detail or 'ip link failed'}")
    current_names = tuple(
        validate_can_name(line.split()[0])
        for line in list_result.stdout.splitlines()
        if line.strip()
    )
    if not current_names:
        raise RuntimeError("no SocketCAN interfaces were detected")

    current_bus_info: dict[str, str] = {}
    for name in current_names:
        result = runner(
            ["ethtool", "-i", name],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"cannot inspect {name}: {detail or 'ethtool failed'}")
        current_bus_info[name] = parse_can_bus_info(result.stdout)

    desired_bus_info = (
        {name: current_bus_info[name] for name in names}
        if expected_bus_info is None
        else {name: expected_bus_info[name].strip() for name in names}
    )
    if any(not address for address in desired_bus_info.values()):
        raise ValueError("expected CAN USB bus-info must not be empty")
    if len(set(desired_bus_info.values())) != len(desired_bus_info):
        raise ValueError("expected CAN USB bus-info values must be distinct")

    current_name_by_bus = {address: name for name, address in current_bus_info.items()}
    missing = [
        f"{name} expected at {address}"
        for name, address in desired_bus_info.items()
        if address not in current_name_by_bus
    ]
    if missing:
        raise RuntimeError("missing CAN adapter: " + "; ".join(missing))

    desired_buses = set(desired_bus_info.values())
    for desired_name in names:
        occupying_bus = current_bus_info.get(desired_name)
        if occupying_bus is not None and occupying_bus not in desired_buses:
            raise RuntimeError(
                f"cannot use {desired_name}: it is occupied by an unexpected adapter at {occupying_bus}"
            )

    # Kernel CAN names are enumeration-dependent. Move every misnamed adapter
    # to a temporary name first so a complete can0/can1 swap has no collision.
    temporary_by_bus: dict[str, str] = {}
    used_names = set(current_names) | set(names)
    for index, (desired_name, address) in enumerate(desired_bus_info.items()):
        current_name = current_name_by_bus[address]
        if current_name == desired_name:
            continue
        temporary_name = f"pcan_tmp{index}"
        suffix = 0
        while temporary_name in used_names:
            suffix += 1
            temporary_name = f"pcan_t{index}_{suffix}"
        used_names.add(temporary_name)
        for command in (
            ["sudo", "-S", "-p", "", "ip", "link", "set", current_name, "down"],
            [
                "sudo",
                "-S",
                "-p",
                "",
                "ip",
                "link",
                "set",
                current_name,
                "name",
                temporary_name,
            ],
        ):
            result = runner(
                command,
                input=password + "\n",
                check=False,
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            if result.returncode != 0:
                detail = "\n".join(
                    part.strip() for part in (result.stdout, result.stderr) if part.strip()
                )
                raise RuntimeError(
                    f"failed to normalize {current_name} for {desired_name}: "
                    f"{detail or 'ip link failed'}"
                )
        temporary_by_bus[address] = temporary_name

    for name in names:
        command = build_can_activation_command(
            name,
            desired_bus_info[name],
            helper_path=helper,
        )
        result = runner(
            command,
            input=password + "\n",
            check=False,
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        if result.returncode != 0:
            detail = "\n".join(
                part.strip() for part in (result.stdout, result.stderr) if part.strip()
            )
            raise RuntimeError(f"failed to activate {name}: {detail or 'activation helper failed'}")

    statuses: dict[str, dict[str, object]] = {}
    for name in names:
        result = runner(
            ["ip", "-details", "link", "show", name],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"cannot verify {name}: {detail or 'ip link failed'}")
        status = parse_can_link_status(result.stdout, name)
        inspect_result = runner(
            ["ethtool", "-i", name],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if inspect_result.returncode != 0:
            raise RuntimeError(f"cannot verify USB mapping for {name}")
        status["bus_info"] = parse_can_bus_info(inspect_result.stdout)
        if not status["up"] or status["bitrate"] != CAN_BITRATE:
            raise RuntimeError(
                f"{name} activation verification failed: "
                f"up={status['up']} bitrate={status['bitrate']}"
            )
        if status["bus_info"] != desired_bus_info[name]:
            raise RuntimeError(
                f"{name} USB mapping verification failed: "
                f"expected {desired_bus_info[name]}, got {status['bus_info']}"
            )
        statuses[name] = status
    return statuses


def move_episodes_to_trash(
    output_dir: str | pathlib.Path,
    selected_paths: list[str | pathlib.Path],
    *,
    timestamp: str | None = None,
) -> list[pathlib.Path]:
    """Move selected raw episodes into a recoverable dataset-local trash folder."""
    output_root = pathlib.Path(output_dir).expanduser().resolve()
    if not selected_paths:
        raise ValueError("no episodes were selected")
    sources: list[pathlib.Path] = []
    for value in selected_paths:
        source = pathlib.Path(value).expanduser().resolve()
        if source.parent != output_root or not EPISODE_FILE_RE.fullmatch(source.name):
            raise ValueError(f"unsafe episode path outside {output_root}: {source}")
        if not source.is_file():
            raise FileNotFoundError(source)
        sources.append(source)

    suffix = timestamp or f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1_000_000_000:09d}"
    trash_dir = output_root / ".trash" / suffix
    counter = 1
    while trash_dir.exists():
        trash_dir = output_root / ".trash" / f"{suffix}-{counter}"
        counter += 1
    trash_dir.mkdir(parents=True)

    moved: list[pathlib.Path] = []
    for source in sources:
        destination = trash_dir / source.name
        shutil.move(str(source), str(destination))
        moved.append(destination)
    return moved


def summarize_dataset_directory(directory: str | pathlib.Path) -> dict[str, int]:
    """Return lightweight episode/frame counts for the active dataset folder."""
    root = pathlib.Path(directory).expanduser()
    summary = {"episodes": 0, "frames": 0, "success": 0, "failure": 0, "invalid": 0}
    if not root.is_dir():
        return summary
    for path in sorted(root.glob("ep_*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                state = np.asarray(data["state"])
                if state.ndim != 2:
                    raise ValueError("state is not a matrix")
                summary["episodes"] += 1
                summary["frames"] += max(0, int(state.shape[0]) - 1)
                success = bool(np.asarray(data["success"]).reshape(()))
                summary["success" if success else "failure"] += 1
        except (OSError, KeyError, ValueError, TypeError):
            summary["invalid"] += 1
    return summary


def discover_dataset_names(root: str | pathlib.Path) -> tuple[str, ...]:
    """List existing raw dataset directories available below a dataset root."""
    path = pathlib.Path(root).expanduser()
    names: list[str] = []
    if path.is_dir() and any(path.glob("ep_*.npz")):
        names.append(path.name)
    if path.is_dir():
        for child in sorted(path.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                try:
                    names.append(safe_dataset_name(child.name))
                except ValueError:
                    continue
    return tuple(dict.fromkeys(names))


def episode_list_values(
    path: str | pathlib.Path,
    dataset_name: str,
) -> tuple[str, str]:
    """Return concise table values while keeping the episode path out of the UI."""
    episode_path = pathlib.Path(path)
    match = re.search(r"(\d+)$", episode_path.stem)
    episode = f"Episode {int(match.group(1)):04d}" if match else episode_path.stem
    return dataset_name, episode


def build_dataset_tool_command(
    *,
    python_executable: str,
    module_name: str,
    source_dir: str | pathlib.Path,
    dataset_name: str,
    fps: int | None,
    action: str,
    server: str = DEFAULT_SERVER,
    workers: int = 4,
    install_mode: str = "merge",
    allow_incomplete_gripper_coverage: bool = False,
    rebuild: bool = False,
    arm_base_offset: tuple[float, float, float] | None = None,
    target_schema: str | None = None,
) -> list[str]:
    """Build a token-free uploader command for the GUI background worker."""
    if target_schema not in (None, JOINT_SCHEMA, DELIVERY_SCHEMA):
        raise ValueError("target schema must be joint or delivery")
    name = safe_dataset_name(dataset_name.strip() + (f"_{target_schema}" if target_schema else ""))
    if (fps is not None and fps <= 0) or workers <= 0:
        raise ValueError("FPS and upload workers must be positive")
    if action not in {"prepare", "upload"}:
        raise ValueError(f"unsupported dataset action: {action}")
    if install_mode not in {"install", "merge", "overwrite"}:
        raise ValueError(f"unsupported upload mode: {install_mode}")
    source = pathlib.Path(source_dir).expanduser().resolve()
    command = [
        python_executable,
        "-m",
        module_name,
        str(source),
        "--name",
        name,
    ]
    if fps is not None:
        command.extend(("--fps", str(fps)))
    if target_schema is not None:
        command.extend(("--target-schema", target_schema))
    if allow_incomplete_gripper_coverage:
        command.append("--allow-incomplete-gripper-coverage")
    if rebuild:
        command.append("--rebuild")
    if arm_base_offset is not None:
        normalized_offset = normalize_arm_base_offset(arm_base_offset, required=True)
        command.extend(("--arm-base-offset", *(str(value) for value in normalized_offset)))
    if action == "prepare":
        command.append("--prepare-only")
        return command
    if not server.strip():
        raise ValueError("server URL must not be empty")
    command.extend(("--server", server.strip(), "--workers", str(workers)))
    if install_mode == "merge":
        command.append("--merge")
    elif install_mode == "overwrite":
        command.append("--overwrite")
    return command


def build_inference_bridge_command(
    *,
    python_executable: str,
    module_name: str,
    host: str,
    port: int,
    hz: float,
    arm_mode: str,
    arm_side: str,
    can: str,
    left_can: str,
    right_can: str,
    cam_high_device: str,
    cam_wrist_device: str,
    cam_left_wrist_device: str,
    cam_right_wrist_device: str,
    instruction: str,
    allow_execution: bool,
    mit_mode_enabled: bool = False,
    send_policy_telemetry: bool = True,
    preresize_policy_images: bool = False,
    control_hz: float = DEFAULT_ACTION_HZ,
    camera_fps: int = 30,  # This rig negotiates a 20 FPS request down to 15.
    inference_trigger_mode: str = "periodic",
    inference_trigger_step: int = 10,
    camera_preview: bool = False,
    rtc_enabled: bool = True,
    rtc_inference_delay_steps: int = 8,
    rtc_execution_horizon: int = 12,
    rtc_max_guidance_weight: float = 5.0,
    rtc_prefix_attention_schedule: str = "linear",
    rtc_client_blend_steps: int = 0,
    async_inference: bool = True,
    sync_wait_steps: int = 8,
    lowpass_filter_enabled: bool = True,
    trajectory_smoothing_hz: float = 3.0,
    gripper_lowpass_alpha: float = 0.5,
    trajectory_shaping_enabled: bool = True,
    servo_backend: str = "ruckig",
    eef_control_mode: str = "local_ik_joint",
    servo_hz: float = DEFAULT_SERVO_HZ,
    pose_trajectory_enabled: bool = False,
    pose_trajectory_settings: dict[str, float] | None = None,
    joint_lowpass_enabled: bool | None = None,
    joint_tracking_enabled: bool = True,
    joint_speed_limit_enabled: bool = True,
    joint_acceleration_limit_enabled: bool = True,
    joint_spike_suppression_enabled: bool = False,
    joint_chunk_smoothing_enabled: bool = True,
    joint_jerk_limit_enabled: bool = True,
    joint_lookahead_enabled: bool = True,
    joint_max_speed_rad_s: float = DEFAULT_TRAJECTORY_MAX_SPEED_RAD_S,
    joint_max_acceleration_rad_s2: float = DEFAULT_TRAJECTORY_MAX_ACCELERATION_RAD_S2,
    joint_max_jerk_rad_s3: float = DEFAULT_TRAJECTORY_MAX_JERK_RAD_S3,
    joint_tracking_time_constant_s: float = 0.25,
    joint_lookahead_rad: float = 0.02,
    blend_enabled: bool = True,
    blend_steps: int = 3,
    blend_profile: str = "smootherstep",
    rtc_client_blend_enabled: bool | None = None,
    gripper_lowpass_enabled: bool | None = None,
    gripper_endpoint_filter_enabled: bool = True,
    gripper_hysteresis: float = 0.05,
    gripper_confirm_steps: int = 2,
    gripper_open_lookahead_enabled: bool = False,
    gripper_open_lookahead_steps: int = 0,
    eef_goal_position_tolerance_m: float = .005,
    eef_goal_rotation_tolerance_rad: float = .05,
    eef_goal_timeout_s: float = 2.,
    ik_rate_limit_enabled: bool = True,
    ik_max_joint_step_rad: float = 0.02,
    auto_next_inference: bool = True,
    manual_trigger_file: str | None = None,
) -> list[str]:
    """Build the local robot-observation bridge command without shell quoting."""
    if not host.strip():
        raise ValueError("policy host must not be empty")
    if not 1 <= int(port) <= 65_535:
        raise ValueError("policy port must be in [1, 65535]")
    if not math.isfinite(float(hz)) or float(hz) <= 0:
        raise ValueError("inference rate must be positive and finite")
    if not math.isfinite(float(control_hz)) or float(control_hz) <= 0:
        raise ValueError("control rate must be positive and finite")
    if servo_backend not in {"off", "ruckig", "legacy"}:
        raise ValueError("servo backend must be off, ruckig, or legacy")
    if eef_control_mode not in {"local_ik_joint", "piper_eef"}:
        raise ValueError("unknown EEF control mode")
    pose_config = PoseTrajectoryConfig(**(pose_trajectory_settings or {}))
    if pose_trajectory_enabled and eef_control_mode == "local_ik_joint" and (not trajectory_shaping_enabled or servo_backend != "ruckig"):
        raise ValueError("end-effector reference shaping requires the Ruckig planner")
    if pose_trajectory_enabled and pose_config.max_update_dt_s < 1.0 / control_hz:
        raise ValueError("end-effector reference timeout must cover one control period")
    if not math.isfinite(float(servo_hz)) or servo_hz <= 0:
        raise ValueError("servo rate must be positive and finite")
    if trajectory_shaping_enabled and servo_backend == "ruckig" and servo_hz < control_hz:
        raise ValueError("servo rate must be at least the reference rate")
    if inference_trigger_mode not in {"periodic", "chunk_step"}:
        raise ValueError("inference trigger mode must be periodic or chunk_step")
    if int(inference_trigger_step) < 1:
        raise ValueError("inference trigger step must be positive")
    if int(sync_wait_steps) < 1:
        raise ValueError("sync wait steps must be positive")
    if not async_inference and not auto_next_inference and not manual_trigger_file:
        raise ValueError("manual next-inference mode requires a trigger file path")
    # RTC prefix guidance requires an old chunk still executing while the new
    # one is generated. Synchronous mode always fully drains the queue (and
    # therefore has no live "previous chunk") before the next request is
    # launched, so RTC is force-disabled here regardless of the checkbox --
    # this is the safety net behind the GUI's own grey-out/auto-uncheck.
    rtc_enabled = bool(rtc_enabled) and bool(async_inference)
    if rtc_enabled and not 0 <= int(rtc_inference_delay_steps) <= int(rtc_execution_horizon):
        raise ValueError("RTC requires 0 <= inference delay steps <= execution horizon")
    if not 1 <= int(rtc_execution_horizon) <= 50:
        raise ValueError("RTC execution horizon must be in [1, 50]")
    if float(rtc_max_guidance_weight) <= 0:
        raise ValueError("RTC guidance weight must be positive")
    if rtc_prefix_attention_schedule not in {"zeros", "ones", "linear", "exp"}:
        raise ValueError("unsupported RTC prefix attention schedule")
    if int(rtc_client_blend_steps) not in {0, 2, 3, 4}:
        raise ValueError("RTC client blend steps must be one of 0, 2, 3, 4")
    if int(blend_steps) not in {2, 3, 4}:
        raise ValueError("client blend steps must be 2, 3, or 4")
    if blend_profile not in {"linear", "smootherstep"}:
        raise ValueError("blend profile must be linear or smootherstep")
    for name, value in (
        ("joint low-pass cutoff", trajectory_smoothing_hz),
        ("joint max speed", joint_max_speed_rad_s),
        ("joint max acceleration", joint_max_acceleration_rad_s2),
        ("joint max jerk", joint_max_jerk_rad_s3),
        ("joint tracking time constant", joint_tracking_time_constant_s),
        ("gripper low-pass alpha", gripper_lowpass_alpha),
        ("gripper hysteresis", gripper_hysteresis),
        ("IK max joint step", ik_max_joint_step_rad),
    ):
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if not math.isfinite(float(joint_lookahead_rad)) or joint_lookahead_rad < 0:
        raise ValueError("joint lookahead must be finite and non-negative")
    if not 0 < gripper_lowpass_alpha <= 1:
        raise ValueError("gripper low-pass alpha must be in (0, 1]")
    if not 0 < gripper_hysteresis < 0.5:
        raise ValueError("gripper hysteresis must be in (0, 0.5)")
    if int(gripper_confirm_steps) < 1 or int(gripper_open_lookahead_steps) < 0:
        raise ValueError("gripper confirmation must be positive; lookahead must be non-negative")
    if any(not math.isfinite(value) or value <= 0 for value in (
            eef_goal_position_tolerance_m, eef_goal_rotation_tolerance_rad, eef_goal_timeout_s)):
        raise ValueError("EEF arrival tolerances and timeout must be finite and positive")
    if not 1 <= int(camera_fps) <= 60:
        raise ValueError("inference camera FPS must be in [1, 60]")
    if float(ik_max_joint_step_rad) > 0.30:
        raise ValueError("IK max joint step must not exceed the 0.30 rad search radius")
    if arm_mode not in {SINGLE_ARM, BIMANUAL}:
        raise ValueError(f"unsupported arm mode: {arm_mode}")
    if arm_mode == BIMANUAL:
        if arm_side != "both":
            raise ValueError("bimanual inference requires arm side both")
        if validate_can_selector(left_can) == validate_can_selector(right_can):
            raise ValueError("left and right CAN interfaces must be distinct")
        camera_devices = (cam_high_device.strip(), cam_left_wrist_device.strip(), cam_right_wrist_device.strip())
        explicit_camera_devices = [
            device for device in camera_devices if device.lower() != "auto"
        ]
        if len(set(explicit_camera_devices)) != len(explicit_camera_devices):
            raise ValueError("bimanual camera devices must be distinct")
    elif arm_side not in {"left", "right"}:
        raise ValueError("single-arm inference requires arm side left or right")
    instruction = instruction.strip()
    if not instruction:
        raise ValueError("instruction must not be empty")

    # In single-arm mode the legacy ``cam_wrist_device`` field defaults to
    # ``auto``. Auto-discovery cannot distinguish the two identical D405
    # cameras, so inherit the side-specific selector saved by the GUI. An
    # explicit single-arm selector still takes precedence.
    selected_single_wrist = cam_wrist_device.strip()
    if arm_mode == SINGLE_ARM and selected_single_wrist.lower() == "auto":
        selected_single_wrist = (
            cam_right_wrist_device.strip()
            if arm_side == "right"
            else cam_left_wrist_device.strip()
        )

    command = [
        python_executable,
        "-m",
        module_name,
        "--host",
        host.strip(),
        "--port",
        str(int(port)),
        "--hz",
        str(float(hz)),
        "--control-hz",
        str(float(control_hz)),
        "--camera-fps",
        str(int(camera_fps)),
        "--inference-trigger-mode",
        inference_trigger_mode if async_inference else "periodic",
        "--inference-trigger-step",
        str(int(inference_trigger_step)),
        "--arm-mode",
        arm_mode,
        "--arm-side",
        "both" if arm_mode == BIMANUAL else arm_side,
        "--can",
        validate_can_selector(can),
        "--left-can",
        validate_can_selector(left_can),
        "--right-can",
        validate_can_selector(right_can),
        "--cam-high-device",
        cam_high_device.strip(),
        "--cam-wrist-device",
        selected_single_wrist,
        "--cam-left-wrist-device",
        cam_left_wrist_device.strip(),
        "--cam-right-wrist-device",
        cam_right_wrist_device.strip(),
        "--instruction",
        instruction,
    ]
    if camera_preview:
        command.append("--camera-preview")
    if allow_execution:
        command.append("--allow-execution")
    command.append("--mit-mode" if mit_mode_enabled else "--no-mit-mode")
    command.append(
        "--send-policy-telemetry" if send_policy_telemetry
        else "--no-send-policy-telemetry"
    )
    command.append(
        "--preresize-policy-images" if preresize_policy_images
        else "--no-preresize-policy-images"
    )
    command.append("--rtc-enabled" if rtc_enabled else "--no-rtc-enabled")
    rtc_blend_steps = 0  # RTC blending removed; ignore legacy saved settings.
    command.extend(
        (
            "--rtc-inference-delay-steps",
            str(int(rtc_inference_delay_steps)),
            "--rtc-execution-horizon",
            str(int(rtc_execution_horizon)),
            "--rtc-max-guidance-weight",
            str(float(rtc_max_guidance_weight)),
            "--rtc-prefix-attention-schedule",
            rtc_prefix_attention_schedule,
            "--rtc-client-blend-steps",
            str(rtc_blend_steps),
        )
    )
    # Asynchronous inference and wait steps.
    if not async_inference:
        command.extend(("--no-async-inference", "--sync-wait-steps", str(int(sync_wait_steps))))
        if not auto_next_inference:
            command.extend(
                (
                    "--no-auto-next-inference",
                    "--manual-trigger-file",
                    str(manual_trigger_file),
                )
            )
    joint_lowpass = lowpass_filter_enabled if joint_lowpass_enabled is None else joint_lowpass_enabled
    backend = servo_backend if trajectory_shaping_enabled else "off"
    gripper_lowpass = lowpass_filter_enabled if gripper_lowpass_enabled is None else gripper_lowpass_enabled
    switches = {
        "trajectory-shaping": trajectory_shaping_enabled,
        "trajectory-lowpass": joint_lowpass,
        "trajectory-tracking": joint_tracking_enabled,
        "trajectory-speed-limit": joint_speed_limit_enabled,
        "trajectory-acceleration-limit": joint_acceleration_limit_enabled,
        "trajectory-spike-suppression": joint_spike_suppression_enabled and backend == "legacy",
        "trajectory-chunk-smoothing": joint_chunk_smoothing_enabled and backend == "ruckig",
        "trajectory-jerk-limit": joint_jerk_limit_enabled,
        "trajectory-lookahead": joint_lookahead_enabled,
        "gripper-lowpass": gripper_lowpass,
        "gripper-endpoint-filter": gripper_endpoint_filter_enabled,
        "ik-rate-limit": ik_rate_limit_enabled and backend != "ruckig",
    }
    command.extend(
        flag if enabled else "--no-" + flag[2:]
        for name, enabled in switches.items()
        for flag in ("--" + name,)
    )
    command.extend((
        "--speed-pct", str(DEFAULT_INFERENCE_SPEED_PCT),
        "--servo-backend", backend,
        "--eef-control-mode", eef_control_mode,
        "--servo-hz", str(float(servo_hz)),
        "--no-servo-waypoint-velocity",
        "--pose-trajectory" if pose_trajectory_enabled else "--no-pose-trajectory",
        "--trajectory-smoothing-cutoff-hz", str(float(trajectory_smoothing_hz)),
        "--trajectory-tracking-time-constant-s", str(float(joint_tracking_time_constant_s)),
        "--trajectory-max-speed-rad-s", str(float(joint_max_speed_rad_s)),
        "--trajectory-max-acceleration-rad-s2", str(float(joint_max_acceleration_rad_s2)),
        "--trajectory-max-jerk-rad-s3", str(float(joint_max_jerk_rad_s3)),
        "--trajectory-command-lookahead-rad", str(float(joint_lookahead_rad)),
        "--gripper-lowpass-alpha", str(float(gripper_lowpass_alpha)),
        "--gripper-hysteresis", str(float(gripper_hysteresis)),
        "--gripper-confirm-steps", str(int(gripper_confirm_steps)),
        "--eef-goal-position-tolerance-m", str(float(eef_goal_position_tolerance_m)),
        "--eef-goal-rotation-tolerance-rad", str(float(eef_goal_rotation_tolerance_rad)),
        "--eef-goal-timeout-s", str(float(eef_goal_timeout_s)),
        "--gripper-open-lookahead-steps", str(int(gripper_open_lookahead_steps) if gripper_open_lookahead_enabled else "0"),
        "--ik-max-joint-step-rad", str(float(ik_max_joint_step_rad)),
        "--blend-steps", str(int(blend_steps) if blend_enabled and not rtc_enabled else 0),
        "--blend-profile", blend_profile,
    ))
    for name, value in vars(pose_config).items():
        command.extend(("--pose-" + name.replace("_", "-"), str(float(value))))
    return command


def ask_english_yes_no(parent: tk.Misc, title: str, message: str) -> bool:
    """Show a Tk confirmation dialog with explicit English button labels.

    ``messagebox.askyesno`` delegates button labels to the desktop locale. On
    this workstation that produces Chinese labels with a font that cannot
    render them, so the native buttons appear garbled even though the message
    itself is English.
    """
    result = {"confirmed": False}
    dialog = tk.Toplevel(parent)
    dialog.title(title)
    dialog.transient(parent)
    dialog.resizable(False, False)
    dialog.grab_set()
    body = ttk.Frame(dialog, padding=16)
    body.pack(fill="both", expand=True)
    ttk.Label(body, text=message, justify="left", wraplength=520).pack(
        anchor="w",
        fill="x",
    )
    buttons = ttk.Frame(body)
    buttons.pack(fill="x", pady=(16, 0))
    buttons.columnconfigure(0, weight=1)
    buttons.columnconfigure(1, weight=1)

    def finish(confirmed: bool) -> None:
        result["confirmed"] = confirmed
        dialog.destroy()

    ttk.Button(buttons, text="Yes", command=lambda: finish(True)).grid(
        row=0,
        column=0,
        sticky="ew",
        padx=(0, 4),
    )
    ttk.Button(buttons, text="No", command=lambda: finish(False)).grid(
        row=0,
        column=1,
        sticky="ew",
        padx=(4, 0),
    )
    dialog.protocol("WM_DELETE_WINDOW", lambda: finish(False))
    dialog.wait_window()
    return bool(result["confirmed"])


def preview_slots(arm_side: str) -> dict[str, str]:
    if arm_side == "both":
        return {"cam_high": "high", "cam_left_wrist": "primary_wrist", "cam_right_wrist": "right_wrist"}
    # Single-arm inference sends cam_wrist, while collection may qualify it by side.
    return {"cam_high": "high", "cam_wrist": "primary_wrist", f"cam_{arm_side}_wrist": "primary_wrist"}


def prepare_preview_frame(
    frame: np.ndarray,
    *,
    target_aspect: float = CAMERA_PREVIEW_ASPECT,
    resize_mode: str = "pad",
) -> np.ndarray | None:
    """Convert a camera frame to HWC RGB and remove capture letterboxing.

    The collector stores every observation as a square image for the model
    contract. ``CameraCapture`` preserves the camera content inside that
    square and pads the remaining area with black pixels. Cropping the square
    back to the configured source aspect ratio gives the operator an
    undistorted live view without changing the recorded data.
    """
    rgb = np.asarray(frame)
    if rgb.ndim == 3 and rgb.shape[0] in (1, 3, 4) and rgb.shape[-1] not in (1, 3, 4):
        rgb = rgb.transpose(1, 2, 0)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    if not np.isfinite(target_aspect) or target_aspect <= 0:
        raise ValueError("target_aspect must be positive and finite")

    height, width = rgb.shape[:2]
    if resize_mode == "stretch":
        return cv2.resize(rgb, (max(1, round(height * target_aspect)), height), interpolation=cv2.INTER_LINEAR)
    current_aspect = width / height
    if current_aspect > target_aspect:
        # Wider than the source stream: trim the side padding.
        cropped_width = max(1, round(height * target_aspect))
        left = (width - cropped_width) // 2
        rgb = rgb[:, left : left + cropped_width]
    elif current_aspect < target_aspect:
        # Taller than the source stream: trim the top/bottom padding.
        cropped_height = max(1, round(width / target_aspect))
        top = (height - cropped_height) // 2
        rgb = rgb[top : top + cropped_height, :]
    return np.ascontiguousarray(rgb.astype(np.uint8, copy=False))


def letterbox_preview_frame(
    frame: np.ndarray,
    *,
    target_hw: tuple[int, int] = PREVIEW_DEFAULT_HW,
    source_aspect: float = CAMERA_PREVIEW_ASPECT,
    resize_mode: str = "pad",
) -> np.ndarray | None:
    """Render a camera frame into a fixed rectangle without distortion."""
    target_h, target_w = (int(value) for value in target_hw)
    if target_h <= 0 or target_w <= 0:
        raise ValueError("target_hw values must be positive")
    rgb = prepare_preview_frame(frame, target_aspect=source_aspect, resize_mode=resize_mode)
    if rgb is None:
        return None
    height, width = rgb.shape[:2]
    scale = min(target_w / width, target_h / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(rgb, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    tile = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y0 = (target_h - resized_height) // 2
    x0 = (target_w - resized_width) // 2
    tile[y0 : y0 + resized_height, x0 : x0 + resized_width] = resized
    return tile


def format_arm_state_rows(
    state: np.ndarray | None,
    *,
    schema: str,
    arm_mode: str,
    arm_side: str,
) -> tuple[tuple[str, tuple[float, ...]], ...]:
    """Return one seven-value display row per arm from the collected state."""
    if state is None:
        return ()
    values = np.asarray(state, dtype=np.float64).reshape(-1)
    sides = ("left", "right") if arm_mode == BIMANUAL else (arm_side,)
    block_size = 10 if schema == DELIVERY_SCHEMA else 7
    if values.shape != (block_size * len(sides),) or not np.isfinite(values).all():
        return ()
    rows = []
    for index, side in enumerate(sides):
        block = values[index * block_size : (index + 1) * block_size]
        if schema == DELIVERY_SCHEMA:
            rotation = rotation6d_to_matrix(block[3:9])
            rpy = Rotation.from_matrix(rotation).as_euler("xyz")
            display = tuple(float(value) for value in (*block[:3], *rpy, block[9]))
        else:
            display = tuple(float(value) for value in block)
        rows.append((side, display))
    return tuple(rows)


def build_return_home_command(command, pose_path):
    """Keep an explicit home return independent of the inference session pose."""
    result = []
    skip_value = False
    for argument in command:
        if skip_value:
            skip_value = False
        elif argument in ('--initial-pose-file', '--return-target-file', '--recap-control-dir',
                          '--recap-session-id', '--recap-quest-model-dir', '--recap-adb-serial'):
            skip_value = True
        elif argument == '--recap-vr-enabled':
            continue
        elif argument != '--return-only':
            result.append(argument)
    result += ['--initial-pose-file', str(pose_path), '--return-only']
    if '--allow-execution' not in result:
        result.append('--allow-execution')
    return result


class CollectorGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Bimanual VLA · Robot Console")
        width = min(1680, self.root.winfo_screenwidth() - 48)
        height = min(1080, self.root.winfo_screenheight() - 96)
        self.root.geometry(f"{width}x{height}")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.hardware_config = load_hardware_config()
        self.gui_preferences = load_gui_preferences()

        self.session: CollectionSession | None = None
        self.piper = None
        self.cameras = None
        self.capture_thread: threading.Thread | None = None
        self.capture_stop: threading.Event | None = None
        self.can_activation_thread: threading.Thread | None = None
        self._can_recovery_busy = False
        self._can_recovery_last_error = ""
        self.dataset_task_thread: threading.Thread | None = None
        self.dataset_task_process: subprocess.Popen | None = None
        self.dataset_task_name: str | None = None
        self.inference_process: subprocess.Popen | None = None
        self.inference_process_thread: threading.Thread | None = None
        self.inference_stop_requested = False
        self.inference_pause_button: ttk.Button | None = None
        self.inference_control_owner: str | None = None
        self.inference_restart_requested = False
        self.inference_log_widget: tk.Text | None = None
        self.inference_mode_frame: ttk.Frame | None = None
        self.collection_mode_frame: ttk.Frame | None = None
        self.data_process_frame: ttk.Frame | None = None
        self.data_process_panel: DataProcessPanel | None = None
        self.inference_mode_selectors: list[ttk.Combobox] = []
        self.inference_mode_display_vars: list[tk.StringVar] = []
        self.inference_start_button: ttk.Button | None = None
        self.inference_stop_button: ttk.Button | None = None
        self.inference_activate_can_button: ttk.Button | None = None
        self.inference_connect_button: ttk.Button | None = None
        self.inference_vr_connect_button: ttk.Button | None = None
        self.inference_swap_camera_button: ttk.Checkbutton | None = None
        self.app_mode = "collection"
        self.prepared_lerobot_path: str | None = None
        self.dataset_tools_window: tk.Toplevel | None = None
        self.dataset_log_widget: tk.Text | None = None
        self.dataset_action_buttons: list[ttk.Button] = []
        self.data_lock = threading.Lock()
        self.latest_images: dict[str, np.ndarray] = {}
        self.latest_qpos: np.ndarray | None = None
        self.latest_state: np.ndarray | None = None
        self.messages: queue.Queue = queue.Queue()
        self.recording = False
        self._space_pressed = False
        self._space_action_pending = False
        self.episode_index = 0

        # PhotoImage references must be retained for Tk to keep them alive.
        self.preview_photos: dict[str, object] = {}
        self.preview_labels: dict[str, tk.Canvas] = {}
        self.preview_cards: dict[str, tk.Frame] = {}
        self.preview_title_labels: dict[str, tk.Label] = {}
        self.preview_image_items: dict[str, int] = {}
        self.preview_text_items: dict[str, int] = {}
        self.episode_paths: dict[str, pathlib.Path] = {}
        self.preview_key_to_slot: dict[str, str] = {}

        def preference(key, choices, default):
            value = self.gui_preferences.get(key)
            return value if type(value) is type(default) and value in choices else default

        self.arm_mode_var = tk.StringVar(value=preference("collection_arm_mode", (SINGLE_ARM, BIMANUAL), BIMANUAL))
        self.collection_control_source_var = tk.StringVar(
            value=preference("collection_control_source", ("passive", "quest_vr"), "passive")
        )
        quest = self.hardware_config.get("quest", {})
        self.quest_model_dir_var = tk.StringVar(value=str(quest.get("model_dir") or ""))
        self.quest_adb_serial_var = tk.StringVar(value=str(quest.get("adb_serial") or ""))
        self.quest_device_status_var = tk.StringVar(value="")
        self._quest_scan_busy = False
        self._quest_serial_entries: list[ttk.Combobox] = []
        self.quest_status_var = tk.StringVar(value="")
        self.quest_input_status_var = tk.StringVar(value="VR collection disconnected")
        self.quest_hand_vars = {
            side: tk.StringVar(value=f"{label}: tracking -- | buttons -- | trigger --")
            for side, label in (("left", "Left"), ("right", "Right"))
        }
        self._pending_collection_reset = None
        self.schema_var = tk.StringVar(value=preference("collection_schema", ("both", JOINT_SCHEMA, DELIVERY_SCHEMA), "both"))
        self.dataset_schema_var = tk.StringVar(value="joint")
        self.arm_side_var = tk.StringVar(value=preference("collection_arm_side", ("left", "right"), "left"))
        self.left_can_var = tk.StringVar(value=role_selector(self.hardware_config, "left"))
        self.right_can_var = tk.StringVar(value=role_selector(self.hardware_config, "right"))
        self.high_var = tk.StringVar(value=role_selector(self.hardware_config, "overhead"))
        self.left_wrist_var = tk.StringVar(
            value=role_selector(self.hardware_config, "left_wrist")
        )
        self.right_wrist_var = tk.StringVar(
            value=role_selector(self.hardware_config, "right_wrist")
        )
        self._sync_single_arm_device_selectors()
        self.rlsok_resolver_var = tk.StringVar(
            value=str(
                self.hardware_config.get("resolver", {}).get("path")
                or self.gui_preferences.get("rlsok_resolver")
                or os.environ.get("BIMANUAL_VLA_RLSOK_RESOLVER", "")
            )
        )
        self.camera_fps = preference("camera_fps", (15, 30), DEFAULT_CAMERA_FPS)
        self.capture_fps = preference("collection_fps", range(1, self.camera_fps + 1), self.camera_fps)
        self.fps_var = tk.StringVar(value=str(self.capture_fps))
        self.camera_fps_var = tk.StringVar(value=str(self.camera_fps))
        self.out_var = tk.StringVar(value=str(
            self.gui_preferences.get("dataset_root") or DATA_STORAGE_ROOT / "episodes_piper_v21"
        ))
        self.record_root_var = tk.StringVar(value=str(
            self.gui_preferences.get("deployment_record_root") or os.environ.get("BIMANUAL_VLA_RECORD_ROOT")
            or DATA_STORAGE_ROOT / "deployment_runs"
        ))
        self.task_var = tk.StringVar(value="pick_cube")
        self.instruction_var = tk.StringVar(value=str(self.gui_preferences.get("task_instruction") or ""))
        self.task_summary_var = tk.StringVar(value=self.task_var.get())
        self.instruction_summary_var = tk.StringVar(value=self.instruction_var.get())
        self.dataset_source_var = tk.StringVar(
            value=str(resolve_gui_path(self.out_var.get()).resolve())
        )
        self.dataset_name_var = tk.StringVar(value="episodes_piper_v21")
        self._dataset_before_add = self.dataset_name_var.get()
        remembered_server = str(self.gui_preferences.get("upload_server") or "").strip()
        self.dataset_server_var = tk.StringVar(
            value=remembered_server or os.environ.get("BIMANUAL_VLA_SERVER", DEFAULT_SERVER)
        )
        remembered_token = str(self.gui_preferences.get("upload_token") or "")
        self.dataset_token_var = tk.StringVar(
            value=remembered_token or os.environ.get("BIMANUAL_VLA_SERVER_TOKEN", "")
        )
        self.remember_upload_token_var = tk.BooleanVar(
            value=bool(self.gui_preferences.get("remember_upload_token", True))
        )
        remembered_can_password = str(self.gui_preferences.get("can_admin_password") or "")
        self.can_admin_password = remembered_can_password
        self.remember_can_password_var = tk.BooleanVar(
            value=bool(self.gui_preferences.get("remember_can_password", True))
        )
        self.local_act_var = tk.BooleanVar(value=False)
        self.act_path_var = tk.StringVar(value=self.gui_preferences.get("act_checkpoint", ""))
        self.act_device_var = tk.StringVar(value=self.gui_preferences.get("act_device", "cuda"))
        self.inference_host_var = tk.StringVar(
            value=str(
                self.gui_preferences.get("inference_host")
                or os.environ.get("BIMANUAL_VLA_POLICY_HOST", "192.168.101.9")
            )
        )
        self.inference_port_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_port") or "8099")
        )
        self.inference_hz_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_hz") or "4")
        )
        self.inference_control_hz_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_control_hz") or DEFAULT_ACTION_HZ)
        )
        self.inference_trigger_mode_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_trigger_mode") or "periodic")
        )
        self.inference_trigger_step_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_trigger_step") or "10")
        )
        # Execution is authorized locally for this GUI session only.
        self.inference_allow_execution_var = tk.BooleanVar(value=False)
        self.inference_camera_preview_var = tk.BooleanVar(
            value=bool(self.gui_preferences.get("embedded_camera_preview", True))
        )
        self.inference_mit_mode_var = tk.BooleanVar(
            value=bool(self.gui_preferences.get("inference_mit_mode_enabled", False))
        )
        self.inference_send_policy_telemetry_var = tk.BooleanVar(
            value=bool(self.gui_preferences.get("inference_send_policy_telemetry", True))
        )
        self.inference_preresize_policy_images_var = tk.BooleanVar(
            value=bool(self.gui_preferences.get("inference_preresize_policy_images", False))
        )
        self.inference_rtc_enabled_var = tk.BooleanVar(
            value=bool(self.gui_preferences.get("inference_rtc_enabled", True))
        )
        self.inference_rtc_delay_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_rtc_delay_steps", 8))
        )
        self.inference_rtc_horizon_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_rtc_horizon") or "12")
        )
        self.inference_rtc_weight_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_rtc_weight") or "5.0")
        )
        self.inference_rtc_schedule_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_rtc_schedule") or "linear")
        )
        self.inference_async_enabled_var = tk.BooleanVar(
            value=bool(self.gui_preferences.get("inference_async_enabled", True))
        )
        self.inference_sync_wait_steps_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_sync_wait_steps") or "8")
        )
        self.inference_auto_next_var = tk.BooleanVar(
            value=bool(self.gui_preferences.get("inference_auto_next", True))
        )
        self.inference_manual_trigger_path: pathlib.Path | None = None
        self.recap_enabled_var = tk.BooleanVar(value=False)
        self.recap_status_var = tk.StringVar(value="RECAP disabled")
        self.recap_vr_connection_var = tk.StringVar(value="Headset: disconnected")
        self.recap_left_controller_var = tk.StringVar(value="Left controller: unavailable")
        self.recap_right_controller_var = tk.StringVar(value="Right controller: unavailable")
        self.recap_directory = None
        self.recap_session_id = ""
        self.recap_pending_id = None
        self.recap_buttons = {}
        self._idle_quest = None
        self._idle_quest_connecting = False
        self._idle_quest_wanted = False
        self._idle_quest_fault = None
        self.recap_checkbutton: ttk.Checkbutton | None = None
        self.inference_return_button = None
        self.inference_return_pose_path = (
            RETURN_POSE_PATH
            if return_pose_matches_inference_config(
                RETURN_POSE_PATH,
                arm_mode=self.arm_mode,
                arm_side=self.arm_side,
                can=self.can_var.get(),
                left_can=self.left_can_var.get(),
                right_can=self.right_can_var.get(),
            )
            else None
        )
        self.inference_session_command = None
        self.inference_return_only = False
        self.inference_return_after_stop = False
        self.inference_next_button: ttk.Button | None = None
        self.inference_lowpass_filter_enabled_var = tk.BooleanVar(
            value=bool(self.gui_preferences.get("inference_lowpass_filter_enabled", True))
        )
        self.inference_trajectory_smoothing_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_trajectory_smoothing_hz") or "3.0")
        )
        self.inference_gripper_lowpass_alpha_var = tk.StringVar(
            value=str(self.gui_preferences.get("inference_gripper_lowpass_alpha") or "0.5")
        )
        preferences = self.gui_preferences
        legacy_lowpass = bool(preferences.get("inference_lowpass_filter_enabled", True))
        self.inference_trajectory_shaping_var = tk.BooleanVar(
            value=bool(preferences.get("inference_trajectory_shaping_enabled", True))
        )
        self.inference_servo_backend_var = tk.StringVar(
            value=str(preferences.get("inference_servo_backend") or "ruckig")
        )
        self.inference_servo_hz_var = tk.StringVar(
            value=str(preferences.get("inference_servo_hz") or DEFAULT_SERVO_HZ)
        )
        self.inference_pose_trajectory_var = tk.BooleanVar(
            value=bool(preferences.get("inference_pose_trajectory_enabled", False)))
        self.inference_pose_settings = {
            name: tk.StringVar(value=str(preferences.get("inference_pose_" + name, default)))
            for name, default in vars(PoseTrajectoryConfig()).items()
        }
        mode = str(preferences.get("inference_eef_control_mode", "local_ik_joint"))
        if mode not in {"local_ik_joint", "piper_eef"}:
            mode = "local_ik_joint"
        self.inference_eef_control_mode_var = tk.StringVar(value=mode)
        self._eef_mode_active = mode
        self._eef_pose_profiles = load_eef_pose_profiles(preferences)
        self._load_eef_pose_profile(mode)
        self.inference_eef_control_mode_var.trace_add("write", self._on_eef_control_mode_changed)
        self.inference_joint_lowpass_var = tk.BooleanVar(
            value=bool(preferences.get("inference_joint_lowpass_enabled", legacy_lowpass))
        )
        self.inference_joint_tracking_var = tk.BooleanVar(
            value=bool(preferences.get("inference_joint_tracking_enabled", True))
        )
        self.inference_joint_speed_limit_var = tk.BooleanVar(
            value=bool(preferences.get("inference_joint_speed_limit_enabled", True))
        )
        self.inference_joint_acceleration_limit_var = tk.BooleanVar(
            value=bool(preferences.get("inference_joint_acceleration_limit_enabled", True))
        )
        self.inference_joint_spike_suppression_var = tk.BooleanVar(
            value=bool(preferences.get("inference_joint_spike_suppression_enabled", False))
        )
        self.inference_joint_chunk_smoothing_var = tk.BooleanVar(
            value=bool(preferences.get("inference_joint_chunk_smoothing_enabled", True))
        )
        self.inference_joint_jerk_limit_var = tk.BooleanVar(
            value=bool(preferences.get("inference_joint_jerk_limit_enabled", True))
        )
        self.inference_joint_lookahead_var = tk.BooleanVar(
            value=bool(preferences.get("inference_joint_lookahead_enabled", True))
        )
        self.inference_joint_tracking_time_var = tk.StringVar(
            value=str(preferences.get("inference_joint_tracking_time_constant_s") or "0.25")
        )
        self.inference_joint_max_speed_var = tk.StringVar(
            value=str(preferences.get("inference_joint_max_speed_rad_s") or DEFAULT_TRAJECTORY_MAX_SPEED_RAD_S)
        )
        self.inference_joint_max_acceleration_var = tk.StringVar(
            value=str(preferences.get("inference_joint_max_acceleration_rad_s2") or DEFAULT_TRAJECTORY_MAX_ACCELERATION_RAD_S2)
        )
        self.inference_joint_max_jerk_var = tk.StringVar(
            value=str(preferences.get("inference_joint_max_jerk_rad_s3") or DEFAULT_TRAJECTORY_MAX_JERK_RAD_S3)
        )
        self.inference_joint_lookahead_rad_var = tk.StringVar(
            value=str(
                preferences.get("inference_joint_lookahead_rad")
                if preferences.get("inference_joint_lookahead_rad") is not None else "0.02"
            )
        )
        self._nonrtc_blend_preference = bool(preferences.get("inference_blend_enabled", True))
        self.inference_blend_enabled_var = tk.BooleanVar(
            value=self._nonrtc_blend_preference if not self.inference_rtc_enabled_var.get() else False
        )
        self.inference_blend_steps_var = tk.StringVar(
            value=str(preferences.get("inference_blend_steps") or "3")
        )
        self.inference_blend_profile_var = tk.StringVar(
            value=str(preferences.get("inference_blend_profile") or "smootherstep")
        )
        self.inference_gripper_lowpass_var = tk.BooleanVar(
            value=bool(preferences.get("inference_gripper_lowpass_enabled", legacy_lowpass))
        )
        self.inference_gripper_endpoint_var = tk.BooleanVar(
            value=bool(preferences.get("inference_gripper_endpoint_filter_enabled", True))
        )
        self.inference_gripper_hysteresis_var = tk.StringVar(
            value=str(preferences.get("inference_gripper_hysteresis") or "0.05")
        )
        self.inference_gripper_confirm_steps_var = tk.StringVar(
            value=str(preferences.get("inference_gripper_confirm_steps") or "2")
        )
        self.inference_gripper_lookahead_var = tk.BooleanVar(
            value=bool(preferences.get("inference_gripper_open_lookahead_enabled", False))
        )
        self.inference_gripper_lookahead_steps_var = tk.StringVar(
            value=str(
                preferences.get("inference_gripper_open_lookahead_steps")
                if preferences.get("inference_gripper_open_lookahead_steps") is not None else "0"
            )
        )
        self.inference_eef_goal_vars = {
            name: tk.StringVar(value=str(preferences.get("inference_" + name, default)))
            for name, default in (("eef_goal_position_tolerance_m", .005),
                                  ("eef_goal_rotation_tolerance_rad", .05), ("eef_goal_timeout_s", 2.))
        }
        self.inference_ik_rate_limit_var = tk.BooleanVar(
            value=bool(preferences.get("inference_ik_rate_limit_enabled", True))
        )
        self.inference_ik_max_step_var = tk.StringVar(
            value=str(preferences.get("inference_ik_max_joint_step_rad") or "0.02")
        )
        self.inference_status_var = tk.StringVar(value="Inference idle")
        self.inference_pid_var = tk.StringVar(value="No inference process")
        self.dataset_workers_var = tk.StringVar(value="4")
        self.dataset_install_mode_var = tk.StringVar(value="merge")
        self.dataset_allow_gripper_var = tk.BooleanVar(value=False)
        self.dataset_rebuild_var = tk.BooleanVar(value=False)
        self.arm_base_offset_x_var = tk.StringVar(value=str(self.gui_preferences.get("arm_base_offset_x_m") or ""))
        self.arm_base_offset_y_var = tk.StringVar(value=str(self.gui_preferences.get("arm_base_offset_y_m") or ""))
        self.arm_base_offset_z_var = tk.StringVar(value=str(self.gui_preferences.get("arm_base_offset_z_m") or ""))
        self.status_var = tk.StringVar(value="Disconnected")
        self.progress_var = tk.StringVar(value="No episode started")
        self.dataset_stats_var = tk.StringVar(value="Dataset: no episodes")
        self.device_summary_var = tk.StringVar(value="")
        self.arm_state_header_var = tk.StringVar(value="Arm data")
        self.arm_state_vars = {
            "left": tk.StringVar(value="Waiting for data"),
            "right": tk.StringVar(value="Waiting for data"),
        }
        self.swap_wrist_cameras_var = tk.BooleanVar(
            value=bool(self.gui_preferences.get("swap_wrist_cameras", False))
        )
        self.task_settings_window: tk.Toplevel | None = None
        self._build_ui()
        if self.rua_panel.selected:
            self.model_selector.set("Remote RUA")
            self.model_selector.event_generate("<<ComboboxSelected>>")
        self._disable_button_focus(self.root)
        self._configure_mode_ui()
        self.refresh_files()
        self._install_space_shortcut()
        self.root.after(100, self._poll_messages)
        self.root.after(0, self._refresh_quest_devices)
        if os.environ.get("BIMANUAL_VLA_DESKTOP"):
            self._scan_desktop()
        # USB-CAN names are assigned by enumeration and can change after a
        # hot-plug. Keep the configured serial mapping alive while the GUI is
        # idle, so reconnecting the adapters does not require restarting GUI.
        self.root.after(1000, self._poll_can_recovery)

    def _scan_desktop(self):
        from .desktop import hardware_summary
        results = []
        worker = threading.Thread(target=lambda: results.append(hardware_summary()), daemon=True)
        worker.start()

        def poll():
            if worker.is_alive():
                self.root.after(150, poll)
            elif results:
                self.desktop_status.configure(text=results[0])

        self.root.after(150, poll)

    def _build_ui(self):
        colors = {
            "window": "#ffffff",
            "surface": "#ffffff",
            "surface_alt": "#eff5f8",
            "border": "#d9e3eb",
            "text": "#142d43",
            "secondary": "#51687c",
            "accent": "#08796f",
            "accent_teal": "#08796f",
            "accent_slate": "#394d65",
            "camera": "#172839",
        }
        self.root.configure(bg=colors["window"])
        # Pixel sizes match the fixed camera and form padding on high-DPI X11.
        available_fonts = set(tkfont.families(self.root))
        ui_font = next((face for face in ("Inter", "Noto Sans", "Ubuntu", "Liberation Sans")
                        if face in available_fonts), "DejaVu Sans")
        self.ui_font = ui_font
        tkfont.nametofont("TkDefaultFont").configure(family=ui_font, size=-14)
        tkfont.nametofont("TkTextFont").configure(family=ui_font, size=-14)
        tkfont.nametofont("TkHeadingFont").configure(family=ui_font, size=-16, weight="bold")
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background=colors["window"], foreground=colors["text"])
        style.configure("TLabelframe", borderwidth=0, relief="flat")
        style.configure("TLabelframe.Label", foreground=colors["text"], font=(ui_font, -15, "bold"))
        style.configure("TFrame", background=colors["window"])
        style.configure("TLabel", background=colors["window"], foreground=colors["text"])
        style.configure(
            "TButton",
            font=(ui_font, -14),
            padding=(10, 6),
            relief="flat",
            focuscolor=colors["window"],
            focusthickness=0,
        )
        style.configure("TButton", background="#e8eff5", borderwidth=0)
        style.map("TButton", background=[("disabled", "#edf2f6"), ("active", "#d5e5ee")],
                  foreground=[("disabled", "#63778a")])
        style.configure("Stop.TButton", foreground="white", background="#ba3548", font=(ui_font, -14, "bold"))
        style.map("Stop.TButton", background=[("disabled", "#e7d8dd"), ("active", "#9d2336")])
        style.layout("TNotebook", [("Notebook.padding", {"sticky": "nswe"})])
        self.tab_backgrounds = []
        for background, line in (("#ffffff", "#e8eff5"), ("#e5f7f4", "#08796f")):
            image = tk.PhotoImage(width=5, height=5)
            image.put(background, to=(0, 0, 5, 3))
            image.put(line, to=(0, 3, 5, 5))
            self.tab_backgrounds.append(image)
        style.element_create("Workspace.tab", "image", self.tab_backgrounds[0],
                             ("selected", self.tab_backgrounds[1]), border=(1, 1, 1, 2), sticky="nsew")
        style.layout("TNotebook.Tab", [
            ("Workspace.tab", {"sticky": "nswe", "children": [
                ("Notebook.padding", {"sticky": "nswe", "children": [
                    ("Notebook.label", {"sticky": "nswe"})
                ]})
            ]})
        ])
        style.map("TNotebook.Tab", padding=[("selected", (8, 9))])
        style.configure("TNotebook", borderwidth=0, background="white")
        style.configure("TNotebook.Tab", relief="flat", borderwidth=0, background="#f1f5f8", padding=(8, 9), font=(ui_font, -14, "bold"))
        style.map("TNotebook.Tab", background=[("selected", "#d6f4ee")], foreground=[("selected", "#075d57")])
        style.map("TCheckbutton", background=[("disabled", "white"), ("active", "#eaf7f5")])
        style.configure("Vertical.TScrollbar", arrowsize=10, borderwidth=0, background="#cbd8df",
                        troughcolor="#f3f6fa", lightcolor="#cbd8df", darkcolor="#cbd8df")
        style.configure("Horizontal.TScale", background="#0c8175", troughcolor="#e4edf1",
                        borderwidth=0, sliderlength=15)
        style.configure("TCheckbutton", focuscolor=colors["window"], focusthickness=0)
        style.configure("Accent.TButton", foreground="#ffffff", background=colors["accent"])
        style.map(
            "Accent.TButton",
            background=[("active", "#105363"), ("disabled", "#a8c7ea")],
            foreground=[("disabled", "#f3f3f3")],
        )
        for style_name, background, active in (
            ("Teal.TButton", colors["accent_teal"], "#0b806f"),
            ("Slate.TButton", colors["accent_slate"], "#263d56"),
        ):
            style.configure(
                style_name,
                foreground="#ffffff",
                background=background,
                focuscolor=background,
                focusthickness=0,
            )
            style.map(
                style_name,
                background=[("disabled", "#dfe7ee"), ("active", active)],
                foreground=[("disabled", "#536a7c")],
            )
        style.configure(
            "Card.TLabelframe",
            background=colors["surface"],
            bordercolor=colors["border"],
            relief="flat",
            borderwidth=1,
        )
        style.configure(
            "Card.TLabelframe.Label",
            background=colors["window"],
            foreground=colors["text"],
            font=(ui_font, -15, "bold"),
        )
        style.configure("Card.TFrame", background=colors["surface"])
        style.configure("Card.TLabel", background=colors["surface"], foreground=colors["text"])
        style.configure("Secondary.Card.TLabel", background=colors["surface"], foreground=colors["secondary"])
        style.map("TCombobox", fieldbackground=[("readonly", "#f5f9fb")], foreground=[("readonly", colors["text"])])
        style.configure("TCombobox", padding=(7, 5), bordercolor=colors["border"], lightcolor="#ffffff", darkcolor="#ffffff")
        style.configure("TEntry", padding=(7, 5), bordercolor=colors["border"], lightcolor="#ffffff", darkcolor="#ffffff")
        style.configure(
            "Episodes.Treeview",
            background=colors["surface"],
            fieldbackground=colors["surface"],
            foreground=colors["text"],
            rowheight=30,
            borderwidth=0,
            relief="flat",
            font=(ui_font, -13),
        )
        style.configure(
            "Episodes.Treeview.Heading",
            background=colors["surface_alt"],
            foreground=colors["secondary"],
            relief="flat",
            padding=(8, 7),
            font=(ui_font, -13, "bold"),
        )
        style.map(
            "Episodes.Treeview",
            background=[("selected", colors["accent"])],
            foreground=[("selected", "#ffffff")],
        )

        def make_card(parent: tk.Misc, title: str) -> tuple[tk.Frame, ttk.Frame]:
            card = tk.Frame(
                parent,
                bg=colors["surface"],
                highlightthickness=0,
                bd=0,
            )
            tk.Label(
                card,
                text=title,
                bg=colors["surface"],
                fg=colors["text"],
                font=(ui_font, -15, "bold"),
                anchor="w",
            ).pack(fill="x", padx=14, pady=(12, 7))
            body = ttk.Frame(card, style="Card.TFrame", padding=(14, 0, 14, 12))
            body.pack(fill="both", expand=True)
            return card, body

        banner = tk.Frame(self.root, bg="#ffffff", height=64)
        banner.pack(fill="x")
        banner.pack_propagate(False)
        mark = tk.Canvas(banner, width=36, height=36, bg="#08796f", highlightthickness=0)
        mark.pack(side="left", padx=(18, 10))
        for points in ((7, 11, 12, 11, 18, 26, 24, 11, 29, 11), (7, 26, 11, 26, 13, 20), (29, 26, 25, 26, 23, 20)):
            mark.create_line(*points, fill="#ffffff", width=3, capstyle="round", joinstyle="round")
        tk.Label(banner, text="Bimanual VLA", bg="#ffffff", fg="#142d43",
                 font=(ui_font, -21, "bold")).pack(side="left")
        mode_switch = tk.Frame(banner, bg="#ffffff")
        mode_switch.pack(side="right", padx=18)

        def mode_button(title, mode):
            button = tk.Button(mode_switch, text=title, command=lambda: self.set_app_mode(mode),
                               relief="flat", bd=0, padx=15, pady=8, takefocus=0, highlightthickness=0,
                               bg="#203a51", fg="#142d43", activebackground="#08796f",
                               activeforeground="white", font=(ui_font, -14, "bold"))
            button.pack(side="left", padx=2)
            return button

        self.collection_mode_button = mode_button("Data collection", "collection")
        self.inference_mode_button = mode_button("Model inference", "inference")
        self.data_process_button = mode_button("Data analysis", "data_process")

        if os.environ.get("BIMANUAL_VLA_DESKTOP"):
            self.desktop_status = tk.Label(self.root, text="Checking devices…", anchor="w",
                                           bg="#ffffff", fg="#51687c", padx=18, pady=3)
            self.desktop_status.pack(fill="x")
        ttk.Separator(self.root).pack(fill="x")
        main = ttk.Frame(self.root, padding=(10, 10))
        main.pack(fill="both", expand=True)
        self.collection_mode_frame = main
        # Keep the cameras fixed while the operator scrolls a short display.
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, minsize=490)
        main.rowconfigure(0, weight=1)
        panel = self.collection_form = tk.Canvas(main, width=1, height=1, bg=colors["window"], highlightthickness=0)
        panel.grid(row=0, column=1, sticky="nsew")
        scroll = ttk.Scrollbar(panel, orient="vertical", command=panel.yview)
        panel.configure(yscrollcommand=scroll.set)
        left = ttk.Frame(panel)
        form = panel.create_window(0, 0, window=left, anchor="nw")

        def fit_form(_event):
            height = max(panel.winfo_height(), left.winfo_reqheight())
            overflow = height > panel.winfo_height()
            if overflow:
                scroll.place(relx=1, rely=0, relheight=1, anchor="ne")
            else:
                scroll.place_forget()
            width = max(1, panel.winfo_width() - (scroll.winfo_reqwidth() + 5 if overflow else 0))
            panel.itemconfigure(form, width=width, height=0 if overflow else height)
            panel.configure(scrollregion=(0, 0, width, height))

        def scroll_form(event):
            if not str(event.widget).startswith(str(panel) + ".") or isinstance(
                event.widget, (ttk.Treeview, ttk.Combobox)
            ):
                return
            direction = -1 if event.num == 4 or event.delta > 0 else 1
            panel.yview_scroll(direction, "units")

        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.root.bind(sequence, scroll_form, add="+")
        panel.bind("<Configure>", fit_form)
        left.bind("<Configure>", fit_form)
        right = self.collection_wall = ttk.Frame(main)
        right.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(3, weight=1)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)

        task_card, task = make_card(left, "Task and dataset")
        task_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        task.columnconfigure(1, weight=1)
        task.columnconfigure(2, weight=0)
        self.collection_options_frame = ttk.Frame(task, style="Card.TFrame")
        self.collection_options_frame.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.collection_options_frame.columnconfigure(1, weight=1)
        self.collection_options_frame.grid_remove()
        options = self.collection_options_frame
        selectors = [
            ("Arm mode", self.arm_mode_var, (("Single arm", SINGLE_ARM), ("Bimanual", BIMANUAL))),
            (
                "Collection format",
                self.schema_var,
                (("Joint + End-effector", "both"), ("Joint", JOINT_SCHEMA), ("End-effector", DELIVERY_SCHEMA)),
            ),
            ("Single-arm side", self.arm_side_var, (("right", "right"), ("left", "left"))),
        ]
        self.mode_selectors = []
        self.mode_display_vars = []
        for row, (label, variable, values) in enumerate(selectors):
            ttk.Label(options, text=label, style="Card.TLabel").grid(row=row, column=0, sticky="w", pady=4)
            display_to_value = dict(values)
            value_to_display = {value: display for display, value in values}
            display_var = tk.StringVar(value=value_to_display[variable.get()])
            selector = ttk.Combobox(
                options,
                textvariable=display_var,
                values=tuple(display_to_value),
                state="readonly",
            )
            selector.grid(row=row, column=1, sticky="ew", pady=3, padx=(8, 0))

            def changed(_event=None, *, source=display_var, target=variable, mapping=display_to_value):
                self._change_arm_defaults(target, mapping[source.get()])

            selector.bind("<<ComboboxSelected>>", changed)
            self.mode_selectors.append(selector)
            self.mode_display_vars.append(display_var)

        ttk.Label(task, text="Dataset").grid(row=0, column=0, sticky="w", pady=3)
        self.dataset_name_entry = ttk.Combobox(
            task,
            textvariable=self.dataset_name_var,
            values=(),
            state="readonly",
        )
        self.dataset_name_entry.grid(row=0, column=1, sticky="ew", pady=3, padx=(8, 0))
        self.dataset_name_entry.bind("<<ComboboxSelected>>", self._dataset_selection_changed)
        self.edit_dataset_button = ttk.Button(task, text="New", width=5, command=self.edit_dataset_name)
        self.edit_dataset_button.grid(row=0, column=2, padx=(8, 0))
        ttk.Label(task, text="Task", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Label(
            task,
            textvariable=self.task_summary_var,
            style="Secondary.Card.TLabel",
            anchor="w",
        ).grid(row=1, column=1, sticky="ew", pady=3, padx=(8, 0))
        ttk.Button(
            task,
            text="Edit",
            width=5,
            command=self.open_task_settings,
        ).grid(row=1, column=2, sticky="e", pady=3, padx=(8, 0))
        ttk.Label(options, text="Instruction", style="Card.TLabel").grid(row=3, column=0, sticky="w", pady=4)
        fluid_label(ttk.Label(
            options,
            textvariable=self.instruction_summary_var,
            style="Secondary.Card.TLabel",
            anchor="w",
            justify="left",
        )).grid(row=3, column=1, columnspan=2, sticky="ew", pady=3, padx=(8, 0))
        device_bar = ttk.Frame(options, style="Card.TFrame")
        device_bar.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        device_bar.columnconfigure(0, weight=1)
        fluid_label(ttk.Label(
            device_bar,
            textvariable=self.device_summary_var,
            style="Secondary.Card.TLabel",
            justify="left",
        )).grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.collection_settings_button = ttk.Button(
            task, text="Settings +", command=self._toggle_collection_settings)
        self.collection_settings_button.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self.connection_entries = []
        self.device_rows = {"single": [], "bimanual": []}
        self.device_entries = []

        controls_card, controls = make_card(left, "Collection controls")
        controls_card.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        for column in range(3):
            controls.columnconfigure(column, weight=1)
        self.activate_can_button = ttk.Button(controls, text="Activate CAN", command=self.activate_can, style="Teal.TButton")
        self.activate_can_button.grid(row=0, column=0, padx=3, pady=3, sticky="ew")
        self.connect_button = ttk.Button(controls, text="Connect devices", command=self.toggle_connection, style="Accent.TButton")
        self.connect_button.grid(row=0, column=1, padx=3, pady=3, sticky="ew")
        self.start_button = ttk.Button(controls, text="Start episode", command=self.start_episode, state="disabled", style="Teal.TButton")
        self.start_button.grid(row=1, column=0, padx=3, pady=3, sticky="ew")
        self.stop_button = ttk.Button(controls, text="Stop episode", command=self.stop_episode, state="disabled", style="Slate.TButton")
        self.stop_button.grid(row=1, column=1, padx=3, pady=3, sticky="ew")
        self.device_settings_button = ttk.Button(controls, text="Devices", command=self.open_device_settings)
        self.device_settings_button.grid(row=0, column=2, padx=3, pady=3, sticky="ew")
        self.swap_camera_button = ttk.Checkbutton(
            options,
            text="Swap wrist cameras",
            variable=self.swap_wrist_cameras_var,
            command=self.swap_camera_roles,
        )
        self.swap_camera_button.grid(row=8, column=0, columnspan=2, padx=3, pady=3, sticky="w")
        ttk.Label(controls, text="Control source", style="Card.TLabel").grid(row=2, column=0, sticky="w", padx=3)
        quest_source = ttk.Combobox(controls, textvariable=self.collection_control_source_var,
                                   values=("passive", "quest_vr"), state="readonly", width=14)
        quest_source.grid(row=2, column=1, columnspan=2, sticky="ew", padx=3, pady=3)
        def source_changed(_event):
            self._save_arm_defaults()
            self._refresh_quest_devices()

        quest_source.bind("<<ComboboxSelected>>", source_changed)
        self.mode_selectors.append(quest_source)
        self.quest_stop_button = ttk.Button(controls, text="VR STOP", style="Stop.TButton", command=self._quest_emergency_stop)
        self.quest_stop_button.grid(row=1, column=2, sticky="ew", padx=3)
        self.quest_controls = ttk.Frame(controls, style="Card.TFrame")
        self.quest_controls.grid(row=3, column=0, columnspan=3, sticky="ew", padx=3, pady=3)
        self.quest_controls.columnconfigure(0, weight=1)
        self.quest_controls.columnconfigure(1, weight=1)
        self.quest_reset_button = ttk.Button(self.quest_controls, text="Return to saved home",
            command=lambda: self._request_collection_reset('saved'), state="disabled")
        self.quest_reset_button.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        ttk.Button(self.quest_controls, text="Controls help", command=self._show_collection_help).grid(
            row=0, column=1, sticky="ew", padx=(3, 0))
        self.quest_save_pose_button = ttk.Button(options, text="Save current pose as home",
            command=self._save_collection_reset_pose, state="disabled")
        self.quest_save_pose_button.grid(row=9, column=0, columnspan=3, sticky="ew", pady=4)
        self.quest_live_card, quest_input = make_card(right, "VR input")
        self.quest_live_card.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        fluid_label(ttk.Label(quest_input, textvariable=self.quest_status_var)).pack(anchor="w", fill="x")
        fluid_label(ttk.Label(quest_input, textvariable=self.quest_input_status_var)).pack(anchor="w", fill="x")
        for var in self.quest_hand_vars.values():
            fluid_label(ttk.Label(quest_input, textvariable=var)).pack(anchor="w", fill="x", pady=2)
        self.collection_control_source_var.trace_add('write', lambda *_: self._update_collection_source_ui())
        self._update_collection_source_ui()

        arm_data_card, arm_data = make_card(right, "Robot status")
        arm_data_card.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        arm_data.columnconfigure(1, weight=1)
        status_line = ttk.Frame(arm_data, style="Card.TFrame")
        status_line.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 7))
        status_line.columnconfigure(0, weight=1)
        self.collection_status_label = fluid_label(ttk.Label(
            status_line,
            textvariable=self.status_var,
            style="Card.TLabel",
            font=(ui_font, -14, "bold"),
            anchor="w",
            justify="left",
        ))
        self.collection_status_label.grid(row=0, column=0, sticky="ew")
        # Progress sits below the status so the status keeps the full width.
        ttk.Label(
            status_line,
            textvariable=self.progress_var,
            style="Secondary.Card.TLabel",
        ).grid(row=1, column=0, sticky="w")
        ttk.Separator(arm_data).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.arm_state_dimension_label = ttk.Label(
            arm_data,
            textvariable=self.arm_state_header_var,
            style="Secondary.Card.TLabel",
            font=(ui_font, -13),
        )
        self.arm_state_dimension_label.grid(row=2, column=0, columnspan=2, sticky="w", pady=(0, 4))
        self.arm_state_labels = {}
        for row, side in enumerate(("left", "right"), start=3):
            side_label = ttk.Label(arm_data, text=side.capitalize(), width=7, style="Card.TLabel", font=(ui_font, -14, "bold"))
            side_label.grid(row=row, column=0, sticky="nw", pady=4)
            value_label = fluid_label(ttk.Label(
                arm_data,
                textvariable=self.arm_state_vars[side], style="Secondary.Card.TLabel",
                justify="left",
            ))
            value_label.grid(row=row, column=1, sticky="ew", pady=4)
            self.arm_state_labels[side] = (side_label, value_label)

        files_card, files = make_card(left, "Saved episodes")
        files_card.grid(row=3, column=0, sticky="nsew")
        files.columnconfigure(0, weight=1)
        files.rowconfigure(0, weight=1)
        self.listbox = ttk.Treeview(
            files,
            columns=("dataset", "episode"),
            show="headings",
            height=3,
            selectmode="extended",
            style="Episodes.Treeview",
        )
        headings = {"dataset": "Dataset", "episode": "Episode"}
        widths = {"dataset": 230, "episode": 140}
        for column, heading in headings.items():
            self.listbox.heading(column, text=heading)
            self.listbox.column(column, width=widths[column], minwidth=90, anchor="w", stretch=True)
        self.listbox.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(files, orient="vertical", command=self.listbox.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        def update_list_scroll(first, last):
            scrollbar.set(first, last)
            if float(first) <= 0 and float(last) >= 1:
                scrollbar.grid_remove()
            else:
                scrollbar.grid()
        self.listbox.configure(yscrollcommand=update_list_scroll)
        self.listbox.bind("<Double-1>", lambda _event: self.preview_selected())
        fluid_label(ttk.Label(
            files,
            textvariable=self.dataset_stats_var,
            foreground="#52606d",
            justify="left",
        )).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        file_actions = ttk.Frame(files)
        file_actions.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        file_actions.columnconfigure(0, weight=1)
        file_actions.columnconfigure(1, weight=1)
        self.delete_episode_button = ttk.Button(
            file_actions,
            text="Delete selected",
            command=self.delete_selected_episodes,
        )
        self.delete_episode_button.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.dataset_tools_button = ttk.Button(
            file_actions,
            text="Convert / upload",
            command=self.open_dataset_tools,
        )
        self.dataset_tools_button.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        ttk.Button(file_actions, text="Replay selected", command=self.replay_selected).grid(
            row=1, column=0, sticky="ew", padx=(0, 3), pady=(4, 0))
        ttk.Button(file_actions, text="Refresh", command=self.refresh_files).grid(
            row=1, column=1, sticky="ew", padx=(3, 0), pady=(4, 0))

        # Reuse the same canvases in both modes. The owning process alone opens cameras.
        preview = self.camera_wall = ttk.Frame(self.root)
        preview.grid(in_=right, row=0, column=0, sticky="nsew")
        preview.columnconfigure(0, weight=1, uniform="wrist")
        preview.columnconfigure(1, weight=1, uniform="wrist")
        # A 2:1 row ratio gives the full-width overhead view and the two
        # half-width wrist views approximately the same 16:9 content area.
        preview.rowconfigure(0, weight=2, uniform="camera_row")
        preview.rowconfigure(1, weight=1, uniform="camera_row")
        placements = {
            "high": (0, 0, 2),
            "primary_wrist": (1, 0, 1),
            "right_wrist": (1, 1, 1),
        }
        for slot, title in PREVIEW_SLOTS:
            row, column, span = placements[slot]
            card = tk.Frame(preview, bg=colors["camera"], bd=0, highlightthickness=0)
            card.grid(row=row, column=column, columnspan=span, sticky="nsew", padx=5, pady=5)
            title_label = tk.Label(
                card,
                text=title,
                bg=colors["camera"],
                fg="#f5f7fa",
                font=(ui_font, -14, "bold"),
            )
            title_label.configure(anchor="w")
            title_label.pack(fill="x", padx=12, pady=(7, 6))
            label = tk.Canvas(
                card,
                bg="#0d1d2d",
                highlightthickness=0,
                bd=0,
                # The grid row decides the size; frames are fitted on Configure.
                width=1,
                height=1,
            )
            label.pack(fill="both", expand=True)
            image_item = label.create_image(0, 0, anchor="nw")
            text_item = label.create_text(
                280,
                158,
                text="Waiting for camera...",
                fill="#94acbe",
                font=(ui_font, -14),
            )
            label.bind(
                "<Configure>",
                lambda event, item=text_item: event.widget.coords(
                    item,
                    event.width // 2,
                    event.height // 2,
                ),
            )
            self.preview_cards[slot] = card
            self.preview_title_labels[slot] = title_label
            self.preview_labels[slot] = label
            self.preview_image_items[slot] = image_item
            self.preview_text_items[slot] = text_item

        self._build_inference_mode_ui()
        self._build_data_process_mode_ui()
        for card in (task_card, controls_card, files_card):
            card.bind("<Configure>", fit_form)
        self.root.minsize(960, 600)

    def _build_inference_mode_ui(self) -> None:
        container = self.inference_mode_frame = ttk.Frame(self.root, padding=10)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)
        self.inference_wall = ttk.Frame(container)
        self.inference_wall.grid(row=0, column=0, sticky="nsew")
        self.inference_wall.columnconfigure(0, weight=1)
        self.inference_wall.rowconfigure(0, weight=1)
        self.preview_channel = None
        self.preview_seen = {}
        frame = ttk.Frame(container, width=532, padding=(14, 5, 6, 6))
        frame.grid(row=0, column=1, sticky="ns")
        frame.grid_propagate(False)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        model_row = ttk.Frame(frame)
        model_row.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ttk.Label(model_row, text="Model").pack(side="left", padx=(0, 14))
        self.model_kind = "Remote VLA"
        self.model_selector = ttk.Combobox(model_row, state="readonly",
                                           values=("Remote VLA", "Local ACT", "Remote RUA"))
        self.model_selector.set(self.model_kind)
        self.model_selector.pack(side="left", fill="x", expand=True)
        notebook = ttk.Notebook(frame)
        notebook.grid(row=1, column=0, sticky="nsew", pady=(0, 10))

        def page(title, *, shared=False):
            tab = ttk.Frame(notebook)
            notebook.add(tab, text=title)
            if shared:
                # A single editor is mounted either in the collection sidebar
                # or in the inference notebook. Both see the same draft.
                self.device_tab = tab
                self.device_notebook = notebook
                tab.columnconfigure(0, weight=1)
                tab.rowconfigure(0, weight=1)
                tab = self.device_page = ttk.Frame(self.root, width=1, height=1)
                tab.pack_propagate(False)
                tab.grid(in_=self.device_tab, row=0, column=0, sticky="nsew")
            canvas = tk.Canvas(tab, bg="white", highlightthickness=0)
            if shared:
                self.device_canvas = canvas
            scroll = ttk.Scrollbar(tab, command=canvas.yview)
            canvas.pack(side="left", fill="both", expand=True)
            canvas.configure(yscrollcommand=scroll.set)
            body = ttk.Frame(canvas, padding=(0, 14))
            body.columnconfigure(0, weight=1)
            item = canvas.create_window(0, 0, window=body, anchor="nw")

            def resize(_event):
                canvas.itemconfigure(item, width=canvas.winfo_width())
                canvas.configure(scrollregion=canvas.bbox("all"))
                if body.winfo_reqheight() > canvas.winfo_height():
                    scroll.pack(side="right", fill="y")
                else:
                    scroll.pack_forget()

            def wheel(event):
                if str(event.widget).startswith(str(canvas)) and scroll.winfo_ismapped():
                    canvas.yview_scroll(-1 if event.num == 4 or event.delta > 0 else 1, "units")

            for sequence in ("<Button-4>", "<Button-5>", "<MouseWheel>"):
                self.root.bind(sequence, wheel, add="+")
            canvas.bind("<Configure>", resize)
            body.bind("<Configure>", resize)
            return body

        policy = page("Policy")
        timing_page = page("Timing")
        motion_page = page("Motion")
        right_panel = page("Devices", shared=True)
        recap_page = page("RECAP")
        recap_tab = notebook.tabs()[-1]
        logs = ttk.Frame(notebook)
        notebook.add(logs, text="Logs")

        def enable_when(widget: tk.Misc, *conditions: tuple[tk.BooleanVar, bool],
                        enabled_state: str = "normal") -> None:
            """Keep inactive parameter fields out of the editing and validation path."""
            def refresh(*_args: object) -> None:
                active = all(variable.get() == expected for variable, expected in conditions)
                widget.configure(state=enabled_state if active else "disabled")

            for variable, _expected in conditions:
                variable.trace_add("write", refresh)
            refresh()

        config = ttk.LabelFrame(policy, text="Policy and task", padding=10)
        config.grid(row=1, column=0, sticky="nsew", padx=(0, 8), pady=(0, 8))
        config.columnconfigure(1, weight=1)
        ttk.Label(config, text="Policy host").grid(row=0, column=0, sticky="w", pady=5)
        host_entry = ttk.Entry(config, textvariable=self.inference_host_var, width=18)
        host_entry.grid(
            row=0, column=1, sticky="ew", padx=(12, 0), pady=5
        )
        ttk.Label(config, text="Policy port").grid(row=1, column=0, sticky="w", pady=5)
        port_entry = ttk.Entry(config, textvariable=self.inference_port_var, width=18)
        port_entry.grid(
            row=1, column=1, sticky="ew", padx=(12, 0), pady=5
        )
        enable_when(host_entry, (self.local_act_var, False))
        enable_when(port_entry, (self.local_act_var, False))
        act = ttk.Frame(config)
        act.grid(row=2, column=0, columnspan=2, sticky="ew", pady=4)
        act.columnconfigure(1, weight=1)
        ttk.Label(act, text="Bimanual ACT · Checkpoint").grid(row=0, column=0, sticky="w")
        act_device = ttk.Combobox(act, textvariable=self.act_device_var, width=6,
                                  values=("cuda", "cpu"), state="readonly")
        act_device.grid(row=0, column=2, sticky="e")
        enable_when(act_device, (self.local_act_var, True), enabled_state="readonly")
        path_entry = ttk.Entry(act, textvariable=self.act_path_var, width=14)
        path_entry.grid(row=1, column=0, columnspan=2, sticky="ew", padx=(0, 6), pady=4)
        enable_when(path_entry, (self.local_act_var, True))

        def choose_act():
            path = filedialog.askdirectory(parent=self.root, title="Select ACT pretrained_model")
            if path:
                self.act_path_var.set(path)

        browse = ttk.Button(act, text="Browse…", command=choose_act)
        browse.grid(row=1, column=2)
        enable_when(browse, (self.local_act_var, True))

        def reset_execution(*_):
            self.inference_allow_execution_var.set(False)
            if self.local_act_var.get():
                self.inference_rtc_enabled_var.set(False)

        for variable in (self.local_act_var, self.act_path_var, self.act_device_var):
            variable.trace_add("write", reset_execution)
        timing = ttk.LabelFrame(timing_page, text="Inference timing", padding=(10, 6))
        timing.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        timing.columnconfigure(1, weight=1)
        ttk.Label(timing, text="Periodic / retry rate (Hz)").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(timing, textvariable=self.inference_hz_var, width=18).grid(
            row=0, column=1, sticky="ew", padx=(12, 0), pady=3
        )
        ttk.Checkbutton(timing, text="Asynchronous inference", variable=self.inference_async_enabled_var).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=3
        )
        ttk.Label(timing, text="Async request trigger").grid(row=2, column=0, sticky="w", pady=3)
        trigger_mode_box = ttk.Combobox(
            timing, textvariable=self.inference_trigger_mode_var,
            values=("periodic", "chunk_step"), state="readonly", width=13,
        )
        trigger_mode_box.grid(row=2, column=1, sticky="ew", padx=(12, 0), pady=3)
        enable_when(trigger_mode_box, (self.inference_async_enabled_var, True), enabled_state="readonly")
        ttk.Label(timing, text="Chunk source step").grid(row=3, column=0, sticky="w", pady=3)
        trigger_step_entry = ttk.Entry(timing, textvariable=self.inference_trigger_step_var, width=9)
        trigger_step_entry.grid(row=3, column=1, sticky="ew", padx=(12, 0), pady=3)

        def refresh_trigger_step(*_args: object) -> None:
            active = (
                self.inference_async_enabled_var.get()
                and self.inference_trigger_mode_var.get() == "chunk_step"
            )
            trigger_step_entry.configure(state="normal" if active else "disabled")

        self.inference_async_enabled_var.trace_add("write", refresh_trigger_step)
        self.inference_trigger_mode_var.trace_add("write", refresh_trigger_step)
        refresh_trigger_step()
        ttk.Label(timing, text="Robot control rate (Hz)").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Entry(timing, textvariable=self.inference_control_hz_var, width=9).grid(
            row=4, column=1, sticky="ew", padx=(12, 0), pady=3
        )
        ttk.Label(timing, text="Must match the policy action rate.", foreground="#51687c").grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(0, 3)
        )

        instruction_line = ttk.Frame(config)
        instruction_line.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(8, 3))
        instruction_line.columnconfigure(1, weight=1)
        ttk.Label(instruction_line, text="Instruction").grid(row=0, column=0, sticky="w")
        fluid_label(ttk.Label(
            instruction_line,
            textvariable=self.instruction_summary_var,
            justify="left",
        )).grid(row=0, column=1, sticky="ew", padx=(12, 8))
        ttk.Button(instruction_line, text="...", width=3, command=self.open_task_settings).grid(
            row=0, column=2, sticky="e"
        )

        options = ttk.Frame(config)
        options.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Checkbutton(
            options,
            text="Allow execution",
            variable=self.inference_allow_execution_var,
        ).pack(anchor="w", pady=4)
        ttk.Checkbutton(
            options,
            text="Camera preview",
            variable=self.inference_camera_preview_var,
        ).pack(anchor="w", pady=4)
        ttk.Checkbutton(
            options,
            text="Piper MIT mode (0xAD)",
            variable=self.inference_mit_mode_var,
        ).pack(anchor="w", pady=4)
        request_diagnostics = ttk.LabelFrame(
            timing_page, text="Policy request diagnostics", padding=(10, 6)
        )
        request_diagnostics.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        ttk.Checkbutton(
            request_diagnostics,
            text="Send detailed client diagnostics",
            variable=self.inference_send_policy_telemetry_var,
        ).pack(anchor="w")
        fluid_label(ttk.Label(
            request_diagnostics,
            text="Local monitoring continues when off. Restart inference to compare latency.",
            foreground="#51687c",
        )).pack(anchor="w", fill="x", pady=(3, 0))
        devices = ttk.Frame(right_panel, padding=(8, 0))
        devices.grid(row=0, column=0, sticky="ew")
        devices.columnconfigure(0, weight=1)
        arm = ttk.Frame(devices)
        arm.grid(row=0, column=0, sticky="ew")
        arm.columnconfigure(1, weight=1)
        ttk.Label(arm, text="Shared hardware", font=(self.ui_font, -16, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self.device_back = ttk.Button(arm, text="Back to collection", command=self._close_device_editor)
        self.device_back.grid(row=0, column=1, sticky="e")
        self.device_back.grid_remove()
        ttk.Label(arm, text="Arm mode").grid(row=2, column=0, sticky="w", pady=5)
        arm_display = tk.StringVar(value="Bimanual" if self.arm_mode == BIMANUAL else "Single arm")
        arm_selector = ttk.Combobox(
            arm,
            textvariable=arm_display,
            values=("Single arm", "Bimanual"),
            state="readonly",
        )
        arm_selector.grid(row=2, column=1, sticky="ew", padx=(12, 0), pady=5)
        arm_selector.bind(
            "<<ComboboxSelected>>",
            lambda _event: self._set_arm_mode_from_display(arm_display.get()),
        )
        self.inference_mode_selectors.append(arm_selector)
        self.inference_mode_display_vars.append(arm_display)

        ttk.Label(arm, text="Arm side").grid(row=3, column=0, sticky="w", pady=5)
        side_display = tk.StringVar(value="Both" if self.arm_side == "both" else self.arm_side.capitalize())
        side_selector = ttk.Combobox(
            arm,
            textvariable=side_display,
            values=("Left", "Right"),
            state="readonly",
        )
        side_selector.grid(row=3, column=1, sticky="ew", padx=(12, 0), pady=5)
        side_selector.bind(
            "<<ComboboxSelected>>",
            lambda _event: self._set_arm_side_from_display(side_display.get()),
        )
        self.inference_mode_selectors.append(side_selector)
        self.inference_mode_display_vars.append(side_display)

        self._build_device_editor(devices)
        device_buttons = ttk.Frame(devices)
        device_buttons.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        device_buttons.columnconfigure(0, weight=1)
        device_buttons.columnconfigure(1, weight=1)
        self.inference_activate_can_button = ttk.Button(
            device_buttons,
            text="Activate CAN",
            command=self.activate_can,
            style="Teal.TButton",
        )
        self.inference_activate_can_button.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.inference_connect_button = ttk.Button(
            device_buttons,
            text="Connect devices",
            command=self.toggle_connection,
            style="Accent.TButton",
        )
        self.inference_connect_button.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        vr = ttk.Frame(devices)
        vr.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        vr.columnconfigure(1, weight=1)
        self.inference_vr_connect_button = ttk.Button(vr, text="Connect VR", command=self._connect_quest)
        self.inference_vr_connect_button.grid(row=0, column=0, sticky="w", padx=(0, 10))
        fluid_label(ttk.Label(vr, textvariable=self.quest_device_status_var, foreground="#51687c")).grid(
            row=0, column=1, sticky="ew")
        self.inference_swap_camera_button = ttk.Checkbutton(
            devices,
            text="Swap left/right wrist cameras",
            variable=self.swap_wrist_cameras_var,
            command=self.swap_camera_roles,
            takefocus=False,
        )
        self.inference_swap_camera_button.grid(row=3, column=0, sticky="w", pady=(8, 0))
        ttk.Checkbutton(
            options,
            text="Pre-resize policy images to 224 px",
            variable=self.inference_preresize_policy_images_var,
        ).pack(anchor="w", pady=4)
        self.inference_only_devices = (device_buttons, vr, self.inference_swap_camera_button)
        motion = ttk.LabelFrame(motion_page, text="Action continuity settings", padding=10)
        motion.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        motion.columnconfigure(0, weight=1)
        tabs = ttk.Notebook(motion)
        selector = ttk.Frame(motion)
        selector.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(selector, text="EEF control").pack(side="left")
        self.inference_eef_mode_selector = ttk.Combobox(selector, textvariable=self.inference_eef_control_mode_var,
            values=("local_ik_joint", "piper_eef"), state="readonly", width=19)
        self.inference_eef_mode_selector.pack(side="right")
        tabs.grid(row=1, column=0, sticky="nsew")
        chunk_tab = ttk.Frame(tabs, padding=10)
        joint_tab = ttk.Frame(tabs, padding=10)
        pose_tab = ttk.Frame(tabs, padding=10)
        gripper_tab = ttk.Frame(tabs, padding=10)
        tabs.add(chunk_tab, text="Chunk transition")
        tabs.add(joint_tab, text="Joint planner")
        tabs.add(pose_tab, text="End effector")
        tabs.add(gripper_tab, text="Gripper")
        def refresh_eef_mode(*_):
            tabs.tab(joint_tab, state="disabled" if self.inference_eef_control_mode_var.get() == "piper_eef" else "normal")
        self.inference_eef_control_mode_var.trace_add("write", refresh_eef_mode)
        refresh_eef_mode()

        for tab in (chunk_tab, joint_tab, pose_tab, gripper_tab):
            tab.columnconfigure(1, weight=1)

        pose_switch = ttk.Checkbutton(pose_tab, text="EEF target smoothing (host)",
                                      variable=self.inference_pose_trajectory_var)
        pose_switch.grid(row=0, column=0, columnspan=3, sticky="w")
        for row, (name, label, unit) in enumerate((
            ("max_linear_speed_m_s", "Translation speed", "m/s"),
            ("max_linear_acceleration_m_s2", "Translation acceleration", "m/s²"),
            ("max_angular_speed_rad_s", "Rotation speed", "rad/s"),
            ("max_angular_acceleration_rad_s2", "Rotation acceleration", "rad/s²"),
            ("response_time_s", "Response time", "s"),
            ("max_position_tracking_error_m", "Position tracking limit", "m"),
            ("max_rotation_tracking_error_rad", "Rotation tracking limit", "rad"),
            ("max_update_dt_s", "Reference timeout", "s"),
        ), start=1):
            ttk.Label(pose_tab, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Label(pose_tab, text=unit).grid(row=row, column=1, sticky="e", padx=7)
            entry = ttk.Entry(pose_tab, textvariable=self.inference_pose_settings[name], width=9)
            entry.grid(row=row, column=2, sticky="e")
            enable_when(entry, (self.inference_pose_trajectory_var, True))
        ttk.Label(pose_tab, text="local_ik_joint: local IK → Ruckig → JointCtrl.\n"
                  "piper_eef: firmware IK → MOVE P + EndPoseCtrl.\n"
                  "Smoothing settings are saved separately for each mode.\n"
                  "RTC bypasses normal target smoothing; disable RTC to test it.\n"
                  "This is host filtering, not a firmware IK switch.", foreground="#51687c",
                  justify="left").grid(row=9, column=0, columnspan=3, sticky="w", pady=(6, 0))

        rtc_checkbox = ttk.Checkbutton(
            chunk_tab, text="Model-side RTC", variable=self.inference_rtc_enabled_var
        )
        rtc_checkbox.grid(
            row=0, column=0, columnspan=3, sticky="w", pady=3
        )
        # RTC prefix guidance assumes an old chunk is still actively executing
        # while the new one is generated (the async overlap window). In
        # synchronous mode the queue is fully drained -- and RTC forcibly
        # disabled -- before the next request is even launched, so there is
        # never a real "previous chunk" to blend against. Grey the checkbox
        # out and force it off whenever async is unchecked; restore the
        # user's prior choice when they switch back to async.
        enable_when(rtc_checkbox, (self.inference_async_enabled_var, True), (self.local_act_var, False))
        self._rtc_enabled_preference_before_sync = bool(self.inference_rtc_enabled_var.get())

        def force_rtc_off_in_sync_mode(*_args: object) -> None:
            if self.local_act_var.get():
                self.inference_rtc_enabled_var.set(False)
                return
            if self.inference_async_enabled_var.get():
                self.inference_rtc_enabled_var.set(
                    self._rtc_enabled_preference_before_sync
                )
            else:
                self._rtc_enabled_preference_before_sync = bool(
                    self.inference_rtc_enabled_var.get()
                )
                self.inference_rtc_enabled_var.set(False)

        self.inference_async_enabled_var.trace_add("write", force_rtc_off_in_sync_mode)
        ttk.Label(chunk_tab, text="Execution horizon").grid(row=1, column=0, sticky="w", pady=3)
        rtc_horizon_entry = ttk.Entry(chunk_tab, textvariable=self.inference_rtc_horizon_var, width=9)
        rtc_horizon_entry.grid(row=1, column=2, sticky="e")
        ttk.Label(chunk_tab, text="Max guidance weight").grid(row=2, column=0, sticky="w", pady=3)
        rtc_weight_entry = ttk.Entry(chunk_tab, textvariable=self.inference_rtc_weight_var, width=9)
        rtc_weight_entry.grid(row=2, column=2, sticky="e")
        ttk.Label(chunk_tab, text="Prefix schedule").grid(row=3, column=0, sticky="w", pady=3)
        rtc_schedule_box = ttk.Combobox(chunk_tab, textvariable=self.inference_rtc_schedule_var,
                                        values=("zeros", "ones", "linear", "exp"), state="readonly", width=11)
        rtc_schedule_box.grid(row=3, column=2, sticky="e")
        for widget in (rtc_horizon_entry, rtc_weight_entry):
            enable_when(widget, (self.inference_rtc_enabled_var, True))
        enable_when(rtc_schedule_box, (self.inference_rtc_enabled_var, True), enabled_state="readonly")
        blend_check = ttk.Checkbutton(chunk_tab, text="Blend when RTC is off", variable=self.inference_blend_enabled_var)
        blend_check.grid(
            row=4, column=0, columnspan=2, sticky="w", pady=3
        )
        enable_when(blend_check, (self.inference_rtc_enabled_var, False))
        blend_steps_box = ttk.Combobox(chunk_tab, textvariable=self.inference_blend_steps_var,
                                       values=("2", "3", "4"), state="readonly", width=9)
        blend_steps_box.grid(row=4, column=2, sticky="e")
        enable_when(blend_steps_box, (self.inference_rtc_enabled_var, False),
                    (self.inference_blend_enabled_var, True), enabled_state="readonly")
        ttk.Label(chunk_tab, text="Inference delay steps").grid(row=5, column=0, sticky="w", pady=3)
        rtc_delay_entry = ttk.Entry(chunk_tab, textvariable=self.inference_rtc_delay_var, width=9)
        rtc_delay_entry.grid(row=5, column=2, sticky="e")
        enable_when(rtc_delay_entry, (self.inference_rtc_enabled_var, True))
        active_rtc_mode = self.inference_rtc_enabled_var.get()
        def sync_blend_mode(*_args: object) -> None:
            nonlocal active_rtc_mode
            next_rtc_mode = self.inference_rtc_enabled_var.get()
            if next_rtc_mode == active_rtc_mode:
                return
            if active_rtc_mode:
                self.inference_blend_enabled_var.set(self._nonrtc_blend_preference)
            else:
                self._nonrtc_blend_preference = self.inference_blend_enabled_var.get()
                self.inference_blend_enabled_var.set(False)
            active_rtc_mode = next_rtc_mode

        self.inference_rtc_enabled_var.trace_add("write", sync_blend_mode)
        ttk.Label(chunk_tab, text="Blend profile").grid(row=6, column=0, sticky="w", pady=3)
        blend_profile_box = ttk.Combobox(chunk_tab, textvariable=self.inference_blend_profile_var,
                                         values=("smootherstep", "linear"), state="readonly", width=13)
        blend_profile_box.grid(row=6, column=2, sticky="e")
        def refresh_blend_profile(*_args: object) -> None:
            active = not self.inference_rtc_enabled_var.get() and self.inference_blend_enabled_var.get()
            blend_profile_box.configure(state="readonly" if active else "disabled")

        for variable in (self.inference_blend_enabled_var, self.inference_rtc_enabled_var):
            variable.trace_add("write", refresh_blend_profile)
        refresh_blend_profile()
        ttk.Label(chunk_tab, text="Sync wait steps").grid(row=7, column=0, sticky="w", pady=3)
        sync_wait_entry = ttk.Entry(chunk_tab, textvariable=self.inference_sync_wait_steps_var, width=9)
        sync_wait_entry.grid(row=7, column=2, sticky="e")
        enable_when(sync_wait_entry, (self.inference_async_enabled_var, False))
        auto_next_check = ttk.Checkbutton(
            chunk_tab,
            text="Automatic next inference",
            variable=self.inference_auto_next_var,
        )
        auto_next_check.grid(row=8, column=0, columnspan=2, sticky="w", pady=3)
        enable_when(auto_next_check, (self.inference_async_enabled_var, False))
        fluid_label(ttk.Label(
            chunk_tab,
            text="Unchecked: hold at the end of each chunk and wait for the "
            "\"Next inference\" button before launching the next request.",
            foreground="#51687c",
            justify="left",
        )).grid(row=9, column=0, columnspan=3, sticky="ew", pady=(0, 3))
        for variable in (self.inference_async_enabled_var, self.inference_auto_next_var):
            variable.trace_add("write", lambda *_args: self._update_mode_controls())

        ttk.Checkbutton(joint_tab, text="Enable reference planner",
                        variable=self.inference_trajectory_shaping_var).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 6)
        )
        ttk.Label(joint_tab, text="Planner backend").grid(row=1, column=0, sticky="w")
        backend_box = ttk.Combobox(joint_tab, textvariable=self.inference_servo_backend_var,
                                   values=("ruckig", "legacy"), state="readonly", width=12)
        backend_box.grid(row=1, column=2, sticky="e")
        ruckig_panel = ttk.Frame(joint_tab)
        ruckig_panel.grid(row=2, column=0, columnspan=3, sticky="ew")
        ruckig_panel.columnconfigure(1, weight=1)
        for row, (label, variable, unit) in enumerate((
            ("Reference output frequency", self.inference_servo_hz_var, "Hz"),
            ("Maximum speed", self.inference_joint_max_speed_var, "rad/s"),
            ("Maximum acceleration", self.inference_joint_max_acceleration_var, "rad/s²"),
        )):
            ttk.Label(ruckig_panel, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Label(ruckig_panel, text=unit).grid(row=row, column=1, sticky="e", padx=7)
            entry = ttk.Entry(ruckig_panel, textvariable=variable, width=9)
            entry.grid(row=row, column=2, sticky="e")
            enable_when(entry, (self.inference_trajectory_shaping_var, True))
        ruckig_jerk_check = ttk.Checkbutton(
            ruckig_panel, text="Jerk limit", variable=self.inference_joint_jerk_limit_var
        )
        ruckig_jerk_check.grid(row=3, column=0, sticky="w", pady=3)
        ttk.Label(ruckig_panel, text="rad/s³", foreground="#51687c").grid(
            row=3, column=1, sticky="e", padx=7
        )
        ruckig_jerk_entry = ttk.Entry(
            ruckig_panel, textvariable=self.inference_joint_max_jerk_var, width=9
        )
        ruckig_jerk_entry.grid(row=3, column=2, sticky="e")
        enable_when(ruckig_jerk_check, (self.inference_trajectory_shaping_var, True))
        enable_when(
            ruckig_jerk_entry,
            (self.inference_trajectory_shaping_var, True),
            (self.inference_joint_jerk_limit_var, True),
        )
        chunk_smoothing_check = ttk.Checkbutton(
            ruckig_panel,
            text="Chunk target smoothing",
            variable=self.inference_joint_chunk_smoothing_var,
        )
        chunk_smoothing_check.grid(row=4, column=0, columnspan=3, sticky="w", pady=3)
        enable_when(chunk_smoothing_check, (self.inference_trajectory_shaping_var, True))
        ttk.Label(ruckig_panel, text=f"Piper firmware speed: {DEFAULT_INFERENCE_SPEED_PCT}%.\n"
                  "Policy targets → continuous position references.\n"
                  "Planner limits speed and acceleration; jerk is optional.\n"
                  "Piper tracks commands. Feedback deviation is monitored.\n"
                  "Trained joint RTC uses the planned trajectory as its prefix.",
                  foreground="#51687c", justify="left").grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))
        legacy_panel = ttk.Frame(joint_tab)
        legacy_panel.grid(row=2, column=0, columnspan=3, sticky="ew")
        legacy_panel.columnconfigure(1, weight=1)
        joint_controls = (
            ("Reference low-pass", self.inference_joint_lowpass_var, self.inference_trajectory_smoothing_var, "Cutoff Hz"),
            ("Second-order tracking", self.inference_joint_tracking_var, self.inference_joint_tracking_time_var, "Time s"),
            ("Speed limit", self.inference_joint_speed_limit_var, self.inference_joint_max_speed_var, "rad/s"),
            ("Acceleration limit", self.inference_joint_acceleration_limit_var, self.inference_joint_max_acceleration_var, "rad/s²"),
            ("Short-horizon spike suppression", self.inference_joint_spike_suppression_var, self.inference_rtc_horizon_var, "RTC steps"),
            ("Jerk limit", self.inference_joint_jerk_limit_var, self.inference_joint_max_jerk_var, "rad/s³"),
            ("Velocity lookahead", self.inference_joint_lookahead_var, self.inference_joint_lookahead_rad_var, "rad"),
            ("Delivery IK step limit", self.inference_ik_rate_limit_var, self.inference_ik_max_step_var, "rad/step"),
        )
        for row, (label, enabled_var, value_var, unit) in enumerate(joint_controls, start=1):
            check = ttk.Checkbutton(legacy_panel, text=label, variable=enabled_var)
            check.grid(row=row, column=0, sticky="w", pady=3)
            ttk.Label(legacy_panel, text=unit, foreground="#51687c").grid(row=row, column=1, sticky="e", padx=(6, 7))
            entry = ttk.Entry(legacy_panel, textvariable=value_var, width=9)
            entry.grid(row=row, column=2, sticky="e")
            if enabled_var is self.inference_ik_rate_limit_var:
                enable_when(entry, (enabled_var, True))
            else:
                enable_when(check, (self.inference_trajectory_shaping_var, True))
                enable_when(entry, (self.inference_trajectory_shaping_var, True), (enabled_var, True))

        def refresh_servo_panel(*_args: object) -> None:
            ruckig = self.inference_servo_backend_var.get() == "ruckig"
            (legacy_panel if ruckig else ruckig_panel).grid_remove()
            (ruckig_panel if ruckig else legacy_panel).grid()
            backend_box.configure(state="readonly" if self.inference_trajectory_shaping_var.get() else "disabled")

        self.inference_servo_backend_var.trace_add("write", refresh_servo_panel)
        self.inference_trajectory_shaping_var.trace_add("write", refresh_servo_panel)
        refresh_servo_panel()

        gripper_controls = (
            ("Opening low-pass", self.inference_gripper_lowpass_var, self.inference_gripper_lowpass_alpha_var, "α"),
            ("Endpoint hysteresis", self.inference_gripper_endpoint_var, self.inference_gripper_hysteresis_var, "fraction"),
            ("Opening lookahead (joint/legacy only)", self.inference_gripper_lookahead_var, self.inference_gripper_lookahead_steps_var, "steps"),
        )
        for row, (label, enabled_var, value_var, unit) in enumerate(gripper_controls):
            ttk.Checkbutton(gripper_tab, text=label, variable=enabled_var).grid(row=row, column=0, sticky="w", pady=5)
            ttk.Label(gripper_tab, text=unit, foreground="#51687c").grid(row=row, column=1, sticky="e", padx=(6, 7))
            entry = ttk.Entry(gripper_tab, textvariable=value_var, width=9)
            entry.grid(row=row, column=2, sticky="e")
            enable_when(entry, (enabled_var, True))
        ttk.Label(gripper_tab, text="Confirm cycles").grid(row=3, column=0, sticky="w", pady=5)
        confirm_entry = ttk.Entry(gripper_tab, textvariable=self.inference_gripper_confirm_steps_var, width=9)
        confirm_entry.grid(row=3, column=2, sticky="e")
        enable_when(confirm_entry, (self.inference_gripper_endpoint_var, True))
        for row, (name, label) in enumerate((
                ("eef_goal_position_tolerance_m", "Recovery arrival distance (m)"),
                ("eef_goal_rotation_tolerance_rad", "Recovery arrival angle (rad)"),
                ("eef_goal_timeout_s", "Recovery phase timeout (s)")), start=4):
            ttk.Label(gripper_tab, text=label).grid(row=row, column=0, sticky="w", pady=5)
            ttk.Entry(gripper_tab, textvariable=self.inference_eef_goal_vars[name], width=9).grid(row=row, column=2, sticky="e")
        fluid_label(ttk.Label(gripper_tab, text="Normal EEF tracking stays continuous. IK recovery holds grip until arrival; timeout stops motion.",
                  foreground="#51687c")).grid(row=7, column=0, columnspan=3, sticky="ew", pady=(12, 0))

        action = ttk.Frame(frame)
        action.grid(row=2, column=0, columnspan=2, sticky="nsew")
        action.columnconfigure(0, weight=1)
        action.rowconfigure(2, weight=1)
        buttons = ttk.Frame(action)
        buttons.grid(row=0, column=0, sticky="ew")
        buttons.columnconfigure((0, 1, 2), weight=1, uniform="command")
        self.inference_start_button = ttk.Button(
            buttons,
            text="Start inference",
            command=self.start_inference,
            style="Accent.TButton",
        )
        self.inference_start_button.grid(row=0, column=0, columnspan=1, sticky="ew", padx=3, pady=3)
        self.inference_stop_button = ttk.Button(
            buttons,
            text="Stop inference",
            command=self.stop_inference,
            state="disabled",
            style="Slate.TButton",
        )
        self.inference_stop_button.grid(row=0, column=2, columnspan=1, sticky="ew", padx=3, pady=3)
        self.inference_return_button = ttk.Button(
            buttons, text="Return to saved home", command=self.return_inference_to_initial,
            state="disabled")
        self.inference_return_button.grid(row=1, column=0, columnspan=2, sticky="ew", padx=3, pady=3)
        self.inference_next_button = ttk.Button(
            buttons,
            text="Next inference",
            command=self.trigger_next_inference,
            state="disabled",
        )
        self.inference_next_button.grid(row=1, column=2, columnspan=1, sticky="ew", padx=3, pady=3)
        self.inference_pause_button = ttk.Button(
            buttons, text="Pause inference", command=self.toggle_inference_pause,
            state="disabled",
        )
        self.inference_pause_button.grid(row=0, column=1, columnspan=1, sticky="ew", padx=3, pady=3)
        recap_frame = ttk.LabelFrame(recap_page, text="VR RECAP", padding=6)
        recap_frame.grid(row=3, column=0, sticky="ew", pady=6)
        self.recap_checkbutton = ttk.Checkbutton(
            recap_frame, text="Record human takeovers",
            variable=self.recap_enabled_var, command=self._on_recap_enabled,
        )
        self.recap_checkbutton.pack(anchor="w")
        recap_buttons = ttk.Frame(recap_frame)
        recap_buttons.pack(fill="x")
        for command, label in (("takeover", "Take over"), ("resume", "Resume policy"),
                               ("success", "Success"), ("failure", "Failure"), ("aborted", "Abort")):
            button = ttk.Button(recap_buttons, text=label, state="disabled",
                                command=lambda command=command: self._request_recap(command))
            index = len(self.recap_buttons)
            button.grid(row=index // 3, column=index % 3, sticky="ew", padx=3, pady=3)
            self.recap_buttons[command] = button
        fluid_label(ttk.Label(recap_frame, textvariable=self.recap_status_var)).pack(anchor="w", fill="x")
        status_grid = ttk.Frame(recap_frame)
        status_grid.pack(fill="x", pady=(3, 0))
        for row, variable in enumerate((self.recap_vr_connection_var,
                                        self.recap_left_controller_var,
                                        self.recap_right_controller_var)):
            ttk.Label(status_grid, textvariable=variable, anchor="w", width=34).grid(
                row=row, column=0, sticky="w")
        ttk.Label(recap_frame, text="Y/B: move. Trigger: gripper. Release Y/B to hold.",
                  foreground="#51687c").pack(anchor="w")
        ttk.Label(recap_frame, text="Idle A: saved home. Running X: takeover / resume.",
                  foreground="#51687c").pack(anchor="w")
        ttk.Label(recap_frame, text="Running A: stop inference and choose rollout outcome.",
                  foreground="#51687c").pack(anchor="w")
        ttk.Button(recap_frame, text="Export labelled episodes...", command=self._export_recap_runs).pack(anchor="w", pady=4)
        ttk.Button(recap_frame, text="Upload RECAP dataset...", command=self._upload_recap_dataset).pack(anchor="w")
        ttk.Label(action, textvariable=self.inference_status_var, wraplength=480,
                  font=(self.ui_font, -14, "bold")).grid(row=1, column=0, sticky="w", pady=4)
        ttk.Label(action, textvariable=self.inference_pid_var, foreground="#51687c").grid(
            row=2, column=0, sticky="w")
        self.inference_log_widget = tk.Text(
            logs,
            height=8,
            wrap="word",
            state="disabled",
            bg="#142b40",
            fg="#e8eaed",
            insertbackground="#ffffff",
            relief="flat",
            padx=10,
            pady=8,
        )
        self.inference_log_widget.pack(fill="both", expand=True, pady=(8, 0))
        from bimanual_vla.rua.panel import RuaPanel

        def cameras():
            return {"cam_high": self.high_var.get().strip(),
                    "cam_left_wrist": self.left_wrist_var.get().strip(),
                    "cam_right_wrist": self.right_wrist_var.get().strip()}, self.camera_fps

        def home_path():
            if (not self._rua_active() or self._model_locked() or self._device_dirty
                    or self.session is not None or self._idle_quest_locks_panel()):
                raise ValueError("Apply device changes and stop other controllers before returning.")
            return RETURN_POSE_PATH

        self.rua_panel = RuaPanel(
            container, frame, cameras, self._update_mode_controls, self.open_camera_calibration,
            home_path=home_path,
            prompt_path=pathlib.Path.home() / ".config/bimanual-vla/rua/prompts.json",
        )
        remote_fields = [*config.grid_slaves(row=0), *config.grid_slaves(row=1),
                         instruction_line, request_diagnostics, vr]
        act.grid_remove()

        def set_visible(widget, visible):
            if visible:
                widget.grid()
            else:
                widget.grid_remove()

        def select_model(_event):
            choice = self.model_selector.get()
            if choice == self.model_kind:
                return
            if self._model_locked() or getattr(self, "_device_dirty", False):
                self.model_selector.set(self.model_kind)
                messagebox.showwarning("Model locked", "Stop active sessions and apply or reset device changes first.")
                return
            local = choice == "Local ACT"
            rua = choice == "Remote RUA"
            if local:
                self._vla_rtc = (self.inference_rtc_enabled_var.get() if self.inference_async_enabled_var.get()
                                 else self._rtc_enabled_preference_before_sync)
            was_local = self.local_act_var.get()
            self.model_kind = choice
            self.local_act_var.set(local)  # also clears execution permission
            if was_local:
                self._rtc_enabled_preference_before_sync = self._vla_rtc
                self.inference_rtc_enabled_var.set(self.inference_async_enabled_var.get() and self._vla_rtc)
            self._idle_quest_wanted = False
            self.recap_enabled_var.set(False)
            notebook.select(0)
            notebook.tab(recap_tab, state="hidden" if local else "normal")
            for widget in remote_fields:
                set_visible(widget, not local)
            set_visible(act, local)
            for widget in (notebook, action, self.inference_wall):
                set_visible(widget, not rua)
            self.rua_panel.visible(rua)
            self._update_mode_controls()

        self.model_selector.bind("<<ComboboxSelected>>", select_model)
        container.pack_forget()

    def _data_process_roots(self) -> tuple[pathlib.Path, ...]:
        """Return read-only roots visible to the Data process page."""
        return (resolve_gui_path(self.record_root_var.get()), resolve_gui_path(self.out_var.get()))

    def _build_data_process_mode_ui(self) -> None:
        frame = ttk.Frame(self.root)
        self.data_process_frame = frame
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        self.data_process_panel = DataProcessPanel(frame, self._data_process_roots)
        self.data_process_panel.grid(row=0, column=0, sticky="nsew")
        frame.pack_forget()

    def _arm_defaults(self):
        return {"collection_arm_mode": self.arm_mode, "collection_arm_side": self.arm_side_var.get(),
                "collection_schema": self.schema_var.get(),
                "collection_control_source": self.collection_control_source_var.get()}

    def _change_arm_defaults(self, variable, value):
        if self._devices_locked():
            self._sync_arm_displays()
            return
        variable.set(value)
        self._configure_mode_ui()
        self._save_arm_defaults()

    def _save_arm_defaults(self):
        # Save the selection immediately without applying partially edited
        # hardware, passwords or inference parameters.
        values = {**load_gui_preferences(), **self._arm_defaults()}
        try:
            save_gui_preferences(values)
        except OSError as exc:
            messagebox.showerror("Cannot save arm defaults", str(exc), parent=self.root)
        else:
            self.gui_preferences.update(self._arm_defaults())

    def _set_arm_mode_from_display(self, value: str) -> None:
        self._change_arm_defaults(self.arm_mode_var, BIMANUAL if value == "Bimanual" else SINGLE_ARM)

    def _set_arm_side_from_display(self, value: str) -> None:
        if value in ("Left", "Right") and self.arm_mode == SINGLE_ARM:
            self._change_arm_defaults(self.arm_side_var, value.lower())

    def _sync_arm_displays(self):
        mode = "Bimanual" if self.arm_mode == BIMANUAL else "Single arm"
        self.mode_display_vars[0].set(mode)
        self.mode_display_vars[2].set(self.arm_side_var.get())
        self.inference_mode_display_vars[0].set(mode)
        self.inference_mode_display_vars[1].set(self.arm_side.capitalize())

    @property
    def dataset_root_dir(self) -> pathlib.Path:
        path = resolve_gui_path(self.out_var.get())
        path.mkdir(parents=True, exist_ok=True)
        return path.resolve()

    @property
    def record_root_dir(self) -> pathlib.Path:
        path = resolve_gui_path(self.record_root_var.get())
        path.mkdir(parents=True, exist_ok=True)
        return path.resolve()

    @property
    def out_dir(self) -> pathlib.Path:
        """Return the active named dataset directory, creating it if needed.

        Keep the historical default layout compatible: when the root directory
        already has the same name as the active dataset, use that directory
        directly. Renaming the dataset creates a named child directory below
        the configured root.
        """
        root = self.dataset_root_dir
        name = safe_dataset_name(self.dataset_name_var.get().strip())
        path = root if root.name == name else root / name
        path.mkdir(parents=True, exist_ok=True)
        return path.resolve()

    @property
    def arm_mode(self) -> str:
        return self.arm_mode_var.get()

    @property
    def schema(self) -> str:
        return DELIVERY_SCHEMA if self.schema_var.get() == "both" else self.schema_var.get()

    @property
    def arm_side(self) -> str:
        return "both" if self.arm_mode == BIMANUAL else self.arm_side_var.get()

    @property
    def contract(self) -> EpisodeContract:
        return EpisodeContract(
            schema=self.schema,
            arm_mode=self.arm_mode,
            arm_side=self.arm_side,
        )

    def _camera_role_title(self, key: str) -> str:
        if key == "cam_high":
            return "Overhead camera"
        if key == "cam_left_wrist":
            return "Left wrist camera"
        if key == "cam_right_wrist":
            return "Right wrist camera"
        return f"{self.arm_side.capitalize()} wrist camera"

    def _update_device_summary(self) -> None:
        if self.arm_mode == BIMANUAL:
            can_text = f"CAN {self.left_can_var.get()} / {self.right_can_var.get()}"
            camera_text = "3 cameras"
        else:
            can_text = f"CAN {self.can_var.get()}"
            camera_text = "2 cameras"
        self.device_summary_var.set(
            f"{can_text}   |   {camera_text}\n"
            f"{self.fps_var.get()} Hz collection   |   {self.camera_fps_var.get()} Hz camera"
        )

    def _set_preview_message(self, slot: str, message: str) -> None:
        canvas = self.preview_labels[slot]
        width = max(1, canvas.winfo_width())
        height = max(1, canvas.winfo_height())
        canvas.itemconfigure(self.preview_image_items[slot], image="")
        canvas.coords(self.preview_text_items[slot], width // 2, height // 2)
        canvas.itemconfigure(self.preview_text_items[slot], text=message, state="normal")

    def _sync_single_arm_device_selectors(self) -> None:
        # Alias the selected role so binding a new serial also updates the
        # active single-arm command, including after a restart.
        if self.arm_side == "right":
            self.can_var, self.wrist_var = self.right_can_var, self.right_wrist_var
        else:
            self.can_var, self.wrist_var = self.left_can_var, self.left_wrist_var

    def _configure_mode_ui(self):
        if not hasattr(self, "preview_labels"):
            return
        self._sync_single_arm_device_selectors()
        bimanual = self.arm_mode == BIMANUAL
        self._sync_arm_displays()
        self.preview_key_to_slot = preview_slots(self.arm_side)
        for camera_key, slot in self.preview_key_to_slot.items():
            self.preview_title_labels[slot].configure(text=self._camera_role_title(camera_key))
        if bimanual:
            self.preview_cards["right_wrist"].grid()
        else:
            self.preview_cards["right_wrist"].grid_remove()
        self.preview_cards["primary_wrist"].grid_configure(columnspan=1 if bimanual else 2)
        active_slots = set(self.preview_key_to_slot.values())
        for slot in self.preview_labels:
            self._set_preview_message(
                slot,
                "Waiting for camera..." if slot in active_slots else "Inactive",
            )
        self.preview_photos.clear()
        self.arm_state_header_var.set(
            "Arm data: x y z rx ry rz gripper"
            if self.schema == DELIVERY_SCHEMA
            else "Arm data: j1 j2 j3 j4 j5 j6 gripper"
        )
        for side, widgets in self.arm_state_labels.items():
            visible = bimanual or side == self.arm_side
            for widget in widgets:
                widget.grid() if visible else widget.grid_remove()
            self.arm_state_vars[side].set("Waiting for data")
        if len(self.mode_selectors) >= 3:
            side_state = "disabled" if bimanual or self.session is not None else "readonly"
            self.mode_selectors[2].configure(state=side_state)
        if self.session is None:
            self.latest_qpos = None
            self.latest_state = None
        self.swap_camera_button.configure(
            state="normal" if bimanual and not self.recording else "disabled"
        )
        self._update_device_summary()
        self._refresh_dataset_choices()
        if hasattr(self, "listbox"):
            self.refresh_files()
        self._update_mode_controls()

    def _inference_running(self) -> bool:
        process = self.inference_process
        return process is not None and process.poll() is None

    def _replay_running(self) -> bool:
        dialog = getattr(self, "replay_dialog", None)
        return dialog is not None and dialog.running

    def _model_locked(self):
        return (self.rua_panel.busy or self._inference_running() or self._replay_running()
                or self.recording or self.piper is not None or self._idle_quest_busy()
                or self._can_activation_running())

    def _rua_active(self):
        return (getattr(self, "model_kind", None) == "Remote RUA"
                and self.app_mode == "inference")

    def set_app_mode(self, mode: str) -> None:
        if getattr(getattr(self, "rua_panel", None), "busy", False):
            messagebox.showwarning("Preview active", "Wait for the RUA request to finish first.")
            return
        if self._replay_running():
            messagebox.showwarning("Mode locked", "Stop hardware replay before switching modes.")
            return
        if mode not in {"collection", "inference", "data_process"} or mode == self.app_mode:
            return
        if self.recording:
            messagebox.showwarning("Mode locked", "Stop and save the current episode first.")
            return
        if self._inference_running():
            messagebox.showwarning("Mode locked", "Stop inference before switching modes.")
            return
        if mode == "inference" and self.piper is not None:
            messagebox.showwarning(
                "Mode locked",
                "Disconnect collection devices before starting model inference.",
            )
            return
        if mode == "data_process" and self.piper is not None:
            messagebox.showwarning(
                "Mode locked",
                "Disconnect collection devices before opening Data process.",
            )
            return
        if self.app_mode == "inference":
            # Idle VR belongs to the inference page: leaving it disconnects VR
            # (refused while Y/B is held) and it does not reconnect on its own.
            if not CollectorGUI._release_idle_quest_for(self, "Mode locked"):
                return
            self._idle_quest_wanted = False
        if hasattr(self, "device_page") and self.app_mode == "collection":
            self._close_device_editor()
        if mode != "inference" and hasattr(self, "rua_panel"):
            self.rua_panel.leave()
        self.app_mode = mode
        if hasattr(self, "camera_wall"):
            self.camera_wall.grid_forget()
            if mode != "data_process":
                parent = self.collection_wall if mode == "collection" else self.inference_wall
                self.camera_wall.grid(in_=parent, row=0, column=0, sticky="nsew")
                self.camera_wall.lift()
                for slot in self.preview_labels:
                    self._set_preview_message(slot, "Waiting for camera" if mode == "collection"
                                              else "Preview starts with inference")
        if mode == "collection":
            self.inference_mode_frame.pack_forget()
            self.data_process_frame.pack_forget()
            self.collection_mode_frame.pack(fill="both", expand=True)
        elif mode == "inference":
            self.collection_mode_frame.pack_forget()
            self.data_process_frame.pack_forget()
            self.inference_mode_frame.pack(fill="both", expand=True)
        else:
            self.collection_mode_frame.pack_forget()
            self.inference_mode_frame.pack_forget()
            self.data_process_frame.pack(fill="both", expand=True)
            if self.data_process_panel is not None:
                self.data_process_panel.refresh_sources()
        self._update_mode_controls()

    def _update_mode_controls(self) -> None:
        running = self._inference_running()
        idle_busy = CollectorGUI._idle_quest_busy(self)
        connecting = getattr(self, "_idle_quest_connecting", False)
        # Standby idle VR leaves the panel usable; connecting, Y/B held or a
        # release fault means VR owns the arms and panel hardware actions lock.
        locked = CollectorGUI._idle_quest_locks_panel(self)
        if hasattr(self, "rua_panel"):
            self.model_selector.configure(state="disabled" if self._model_locked() else "readonly")
        if hasattr(self, "inference_eef_mode_selector"):
            self.inference_eef_mode_selector.configure(state="disabled" if running else "readonly")
        collection_active = self.app_mode == "collection"
        inference_active = self.app_mode == "inference"
        data_process_active = self.app_mode == "data_process"
        if hasattr(self, "collection_mode_button"):
            self.collection_mode_button.configure(
                bg="#dbf5ef" if collection_active else "#ffffff",
                fg="#06675e" if collection_active else "#51687c",
            )
            self.inference_mode_button.configure(
                bg="#dbf5ef" if inference_active else "#ffffff",
                fg="#06675e" if inference_active else "#51687c",
            )
            self.data_process_button.configure(
                bg="#dbf5ef" if data_process_active else "#ffffff",
                fg="#06675e" if data_process_active else "#51687c",
            )
        if self.inference_start_button is not None:
            self.inference_start_button.configure(state="disabled" if running or locked else "normal")
        if self.inference_stop_button is not None:
            self.inference_stop_button.configure(state="normal" if running and not self.inference_stop_requested else "disabled")
        if getattr(self, "inference_return_button", None) is not None:
            available = (RETURN_POSE_PATH.is_file()
                         and not self.inference_stop_requested and not self.inference_return_only
                         and not self.recording and self.piper is None and not locked)
            self.inference_return_button.configure(state="normal" if available else "disabled")
        if self.inference_next_button is not None:
            manual_mode = (
                not self.inference_async_enabled_var.get()
                and not self.inference_auto_next_var.get()
            )
            if manual_mode:
                self.inference_next_button.grid()
            else:
                self.inference_next_button.grid_remove()
            self.inference_return_button.grid_configure(columnspan=2 if manual_mode else 3)
            self.inference_next_button.configure(
                state=("normal" if running and manual_mode
                       and self.inference_control_owner in (None, "policy") else "disabled")
            )
        if self.inference_activate_can_button is not None:
            self.inference_activate_can_button.configure(
                state="disabled" if running or locked or self._can_activation_running() else "normal"
            )
        if self.inference_connect_button is not None:
            self.inference_connect_button.configure(state="disabled" if running or locked else "normal")
        if hasattr(self, "device_page"):
            self._update_device_lock()
        if self.inference_vr_connect_button is not None:
            self.inference_vr_connect_button.configure(
                text="Disconnect VR" if idle_busy else "Connect VR",
                state="disabled" if running or connecting or self._quest_scan_busy else "normal"
            )
        if self.recap_checkbutton is not None:
            self.recap_checkbutton.configure(state="disabled" if running else "normal")
        if self.inference_swap_camera_button is not None:
            self.inference_swap_camera_button.configure(
                state=(
                    "normal"
                    if self.arm_mode == BIMANUAL and self.app_mode == "inference" and not locked
                    else "disabled"
                )
            )

    def _set_connection_config_enabled(self, enabled: bool) -> None:
        self._editor_lock = None
        requested = self._config_enabled = bool(enabled)
        enabled = (requested and not self._inference_running() and not self._replay_running()
                   and not CollectorGUI._idle_quest_locks_panel(self))
        selector_state = "readonly" if enabled else "disabled"
        for selector in self.mode_selectors:
            selector.configure(state=selector_state)
        if self.inference_vr_connect_button is not None:
            # Disconnect VR stays usable while Y/B is held or after a release
            # fault; only an in-progress connection blocks the toggle.
            vr_toggle = (requested and not self._inference_running() and not self._replay_running()
                         and not getattr(self, "_idle_quest_connecting", False))
            self.inference_vr_connect_button.configure(
                state="normal" if vr_toggle and not self._quest_scan_busy else "disabled"
            )
        dataset_state = "disabled" if self.recording else "readonly"
        self.dataset_name_entry.configure(state=dataset_state)
        self.edit_dataset_button.configure(state=dataset_state)
        self.swap_camera_button.configure(
            state="normal"
            if self.arm_mode == BIMANUAL and not self.recording and enabled
            else "disabled"
        )
        if self.inference_activate_can_button is not None:
            self.inference_activate_can_button.configure(
                state="normal" if enabled and not self._can_activation_running() else "disabled"
            )
        if self.inference_connect_button is not None:
            self.inference_connect_button.configure(state="normal" if enabled else "disabled")
        self._update_mode_controls()

    def _toggle_collection_settings(self):
        if self.collection_options_frame.winfo_manager():
            self.collection_options_frame.grid_remove()
            self.collection_settings_button.configure(text="Settings +")
        else:
            self.collection_options_frame.grid()
            self.collection_settings_button.configure(text="Settings -")

    def _update_collection_source_ui(self):
        vr = self.collection_control_source_var.get() == 'quest_vr'
        for widget in (self.quest_controls, self.quest_live_card, self.quest_stop_button):
            if vr:
                widget.grid()
            else:
                widget.grid_remove()

    def _show_collection_help(self):
        messagebox.showinfo(
            "Collection controls",
            "Space: start/stop an episode.\n"
            "Hold Y (left) / B (right): move the arm. Release: hold position.\n"
            "Trigger: 0 = released, 1 = fully pressed.\n"
            "X: start/stop recording. Hold A for 1 second: return to the connection pose.\n"
            "Return to saved home: use the fixed pose in return_pose.json.\n"
            "Release Y/B before any return or re-engagement.", parent=self.root)

    def _refresh_dataset_choices(self) -> None:
        if hasattr(self, "dataset_name_entry"):
            names = discover_dataset_names(self.dataset_root_dir)
            self.dataset_name_entry.configure(values=(*names, ADD_DATASET_OPTION))

    def _apply_dataset_name(self, value: str, *, parent: tk.Misc | None = None) -> bool:
        if self.recording or (self.session is not None and self.session.state is SessionState.REVIEW):
            messagebox.showwarning(
                "Dataset locked",
                "Save or discard the current episode before changing datasets.",
                parent=parent,
            )
            return False
        try:
            name = safe_dataset_name(value.strip())
            root = self.dataset_root_dir
            target = root if root.name == name else root / name
            target.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Invalid dataset name", str(exc), parent=parent)
            return False
        self.dataset_name_var.set(name)
        self._dataset_before_add = name
        self.dataset_source_var.set(str(target.resolve()))
        self.episode_index = next_episode_index(target)
        if self.session is not None:
            self.session.config = replace(self.session.config, output_dir=target)
            self.session.episode_index = self.episode_index
        self._refresh_dataset_choices()
        self.refresh_files()
        self.status_var.set(f"Ready: dataset {name}, next episode {self.episode_index:04d}")
        return True

    def _dataset_selection_changed(self, _event=None) -> None:
        value = self.dataset_name_var.get()
        if value == ADD_DATASET_OPTION:
            current = getattr(self, "_dataset_before_add", "")
            self.dataset_name_var.set(current)
            self.edit_dataset_name()
            return
        self._dataset_before_add = value
        self._apply_dataset_name(value, parent=self.root)

    def _disable_button_focus(self, widget: tk.Misc) -> None:
        """Keep mouse-operated controls from retaining a dotted focus ring."""
        for child in widget.winfo_children():
            if isinstance(child, (ttk.Button, ttk.Checkbutton)):
                child.configure(takefocus=False)
            self._disable_button_focus(child)

    def _store_eef_pose_profile(self):
        self._eef_pose_profiles[self._eef_mode_active] = dict(
            enabled=self.inference_pose_trajectory_var.get(),
            settings={name: value.get().strip() for name, value in self.inference_pose_settings.items()})

    def _load_eef_pose_profile(self, mode):
        profile = self._eef_pose_profiles[mode]
        self.inference_pose_trajectory_var.set(profile["enabled"])
        for name, value in self.inference_pose_settings.items():
            value.set(profile["settings"][name])

    def _on_eef_control_mode_changed(self, *_):
        mode = self.inference_eef_control_mode_var.get()
        if mode == self._eef_mode_active:
            return
        if mode not in self._eef_pose_profiles or self._inference_running():
            self.inference_eef_control_mode_var.set(self._eef_mode_active)
            if self._inference_running():
                messagebox.showwarning("Control mode locked", "Stop the client before switching EEF control modes.")
            return
        self._store_eef_pose_profile()
        self._eef_mode_active = mode
        self._load_eef_pose_profile(mode)

    def _save_gui_preferences(self) -> bool:
        self._store_eef_pose_profile()
        hardware = self.hardware_config
        hardware = _hardware_set_selector(hardware, "left", self.left_can_var.get())
        hardware = _hardware_set_selector(hardware, "right", self.right_can_var.get())
        hardware = _hardware_set_selector(hardware, "overhead", self.high_var.get())
        hardware = _hardware_set_selector(hardware, "left_wrist", self.left_wrist_var.get())
        hardware = _hardware_set_selector(hardware, "right_wrist", self.right_wrist_var.get())
        for role in ("overhead", "left_wrist", "right_wrist"):
            selector = role_selector(hardware, role)
            if selector.lower() == "auto":
                self.status_var.set(f"Camera {role} must use a serial/model identity, not auto")
                return False
        hardware.setdefault("quest", {})["model_dir"] = self.quest_model_dir_var.get().strip()
        hardware.setdefault("quest", {})["adb_serial"] = self.quest_adb_serial_var.get().strip()
        hardware.setdefault("resolver", {})["path"] = self.rlsok_resolver_var.get().strip()
        try:
            save_hardware_config(hardware)
            self.hardware_config = hardware
        except (OSError, ValueError) as exc:
            self.status_var.set(f"Could not save hardware configuration: {exc}")
            return False
        values: dict[str, object] = {
            "dataset_root": self.out_var.get().strip(),
            "deployment_record_root": self.record_root_var.get().strip(),
            "inference_eef_control_mode": self.inference_eef_control_mode_var.get(),
            "inference_eef_pose_profiles": self._eef_pose_profiles,
            "can_selector": self.can_var.get().strip(),
            "left_can_selector": self.left_can_var.get().strip(),
            "right_can_selector": self.right_can_var.get().strip(),
            "task_instruction": self.instruction_var.get().strip(),
            "upload_server": self.dataset_server_var.get().strip(),
            "remember_can_password": bool(self.remember_can_password_var.get()),
            "remember_upload_token": bool(self.remember_upload_token_var.get()),
            "act_checkpoint": self.act_path_var.get().strip(),
            "act_device": self.act_device_var.get(),
            "inference_host": self.inference_host_var.get().strip(),
            "inference_port": self.inference_port_var.get().strip(),
            "inference_hz": self.inference_hz_var.get().strip(),
            "inference_control_hz": self.inference_control_hz_var.get().strip(),
            "inference_trigger_mode": self.inference_trigger_mode_var.get().strip(),
            "inference_trigger_step": self.inference_trigger_step_var.get().strip(),
            "embedded_camera_preview": bool(self.inference_camera_preview_var.get()),
            "inference_mit_mode_enabled": bool(self.inference_mit_mode_var.get()),
            "inference_send_policy_telemetry": bool(
                self.inference_send_policy_telemetry_var.get()
            ),
            "inference_preresize_policy_images": bool(
                self.inference_preresize_policy_images_var.get()
            ),
            "inference_rtc_enabled": getattr(self, "_vla_rtc", False) if self.local_act_var.get()
                                     else bool(self.inference_rtc_enabled_var.get()),
            "inference_rtc_delay_steps": self.inference_rtc_delay_var.get().strip(),
            "inference_rtc_horizon": self.inference_rtc_horizon_var.get().strip(),
            "inference_rtc_weight": self.inference_rtc_weight_var.get().strip(),
            "inference_rtc_schedule": self.inference_rtc_schedule_var.get().strip(),
            "inference_async_enabled": bool(self.inference_async_enabled_var.get()),
            "inference_sync_wait_steps": self.inference_sync_wait_steps_var.get().strip(),
            "inference_auto_next": bool(self.inference_auto_next_var.get()),
            "inference_lowpass_filter_enabled": bool(self.inference_lowpass_filter_enabled_var.get()),
            "inference_trajectory_smoothing_hz": self.inference_trajectory_smoothing_var.get().strip(),
            "inference_gripper_lowpass_alpha": self.inference_gripper_lowpass_alpha_var.get().strip(),
            "inference_trajectory_shaping_enabled": self.inference_trajectory_shaping_var.get(),
            "inference_servo_backend": self.inference_servo_backend_var.get(),
            "inference_servo_hz": self.inference_servo_hz_var.get().strip(),
            "inference_pose_trajectory_enabled": self.inference_pose_trajectory_var.get(),
            **{"inference_pose_" + name: value.get().strip()
               for name, value in self.inference_pose_settings.items()},
            "inference_joint_lowpass_enabled": self.inference_joint_lowpass_var.get(),
            "inference_joint_tracking_enabled": self.inference_joint_tracking_var.get(),
            "inference_joint_speed_limit_enabled": self.inference_joint_speed_limit_var.get(),
            "inference_joint_acceleration_limit_enabled": self.inference_joint_acceleration_limit_var.get(),
            "inference_joint_spike_suppression_enabled": self.inference_joint_spike_suppression_var.get(),
            "inference_joint_chunk_smoothing_enabled": self.inference_joint_chunk_smoothing_var.get(),
            "inference_joint_jerk_limit_enabled": self.inference_joint_jerk_limit_var.get(),
            "inference_joint_lookahead_enabled": self.inference_joint_lookahead_var.get(),
            "inference_joint_tracking_time_constant_s": self.inference_joint_tracking_time_var.get().strip(),
            "inference_joint_max_speed_rad_s": self.inference_joint_max_speed_var.get().strip(),
            "inference_joint_max_acceleration_rad_s2": self.inference_joint_max_acceleration_var.get().strip(),
            "inference_joint_max_jerk_rad_s3": self.inference_joint_max_jerk_var.get().strip(),
            "inference_joint_lookahead_rad": self.inference_joint_lookahead_rad_var.get().strip(),
            "inference_blend_enabled": (
                self._nonrtc_blend_preference if self.inference_rtc_enabled_var.get()
                else self.inference_blend_enabled_var.get()
            ),
            "inference_blend_steps": self.inference_blend_steps_var.get().strip(),
            "inference_blend_profile": self.inference_blend_profile_var.get().strip(),
            "inference_gripper_lowpass_enabled": self.inference_gripper_lowpass_var.get(),
            "inference_gripper_endpoint_filter_enabled": self.inference_gripper_endpoint_var.get(),
            "inference_gripper_hysteresis": self.inference_gripper_hysteresis_var.get().strip(),
            "inference_gripper_confirm_steps": self.inference_gripper_confirm_steps_var.get().strip(),
            "inference_gripper_open_lookahead_enabled": self.inference_gripper_lookahead_var.get(),
            "inference_gripper_open_lookahead_steps": self.inference_gripper_lookahead_steps_var.get().strip(),
            **{"inference_" + name: value.get().strip() for name, value in self.inference_eef_goal_vars.items()},
            "inference_ik_rate_limit_enabled": self.inference_ik_rate_limit_var.get(),
            "inference_ik_max_joint_step_rad": self.inference_ik_max_step_var.get().strip(),
            "left_wrist_device": self.left_wrist_var.get().strip(),
            **self._arm_defaults(),
            "collection_fps": self.capture_fps,
            "camera_fps": self.camera_fps,
            "right_wrist_device": self.right_wrist_var.get().strip(),
            "rlsok_resolver": self.rlsok_resolver_var.get().strip(),
            "swap_wrist_cameras": bool(self.swap_wrist_cameras_var.get()),
        }
        if self.remember_can_password_var.get() and self.can_admin_password:
            values["can_admin_password"] = self.can_admin_password
        if self.remember_upload_token_var.get() and self.dataset_token_var.get().strip():
            values["upload_token"] = self.dataset_token_var.get().strip()
        try:
            save_gui_preferences(values)
        except OSError as exc:
            self.status_var.set(f"Could not save GUI preferences: {exc}")
            return False
        self.gui_preferences = values
        return True

    def _update_task_summary(self) -> None:
        self.task_summary_var.set(self.task_var.get().strip() or "Not set")
        instruction = self.instruction_var.get().strip()
        self.instruction_summary_var.set(instruction or "Uses the task name")

    def open_task_settings(self) -> None:
        if self.task_settings_window is not None and self.task_settings_window.winfo_exists():
            self.task_settings_window.lift()
            self.task_settings_window.focus_force()
            return
        dialog = tk.Toplevel(self.root)
        self.task_settings_window = dialog
        dialog.title("Task details")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=16)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        pending_task = tk.StringVar(value=self.task_var.get())
        pending_instruction = tk.StringVar(value=self.instruction_var.get())
        ttk.Label(body, text="Task name", width=16).grid(row=0, column=0, sticky="w", pady=5)
        task_entry = ttk.Entry(body, textvariable=pending_task, width=54)
        task_entry.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=5)
        ttk.Label(body, text="Instruction", width=16).grid(row=1, column=0, sticky="w", pady=5)
        instruction_entry = ttk.Entry(body, textvariable=pending_instruction, width=54)
        instruction_entry.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=5)
        if self.app_mode == "inference":
            ttk.Label(
                body,
                text="A running bridge must restart before a changed instruction takes effect.",
                foreground="#51687c",
            ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        buttons = ttk.Frame(body)
        buttons.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(14, 0))
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)

        def close_dialog() -> None:
            self.task_settings_window = None
            dialog.destroy()

        def apply_settings() -> None:
            task_name = pending_task.get().strip()
            if not task_name:
                messagebox.showerror("Task details", "Task name must not be empty.", parent=dialog)
                return
            self.task_var.set(task_name)
            self.instruction_var.set(pending_instruction.get().strip())
            self._update_task_summary()
            self._save_gui_preferences()
            if self._inference_running():
                restart = ask_english_yes_no(
                    dialog,
                    "Restart inference",
                    "The bridge received the instruction at startup. Restart inference now to apply the new instruction?\n\n"
                    "The current bridge will stop gracefully. The client execution setting will apply when inference restarts.",
                )
                if restart:
                    self.inference_restart_requested = True
                    self.inference_status_var.set("Applying new instruction; restarting inference...")
                    self.stop_inference()
                else:
                    self.inference_status_var.set(
                        "Instruction changed; restart inference to apply it"
                    )
            else:
                self.status_var.set("Task details updated")
            close_dialog()

        ttk.Button(buttons, text="Cancel", command=close_dialog).grid(
            row=0, column=0, sticky="ew", padx=(0, 4)
        )
        ttk.Button(
            buttons,
            text="Apply",
            command=apply_settings,
            style="Accent.TButton",
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))
        active_entry = instruction_entry if self.app_mode == "inference" else task_entry
        active_entry.focus_set()
        active_entry.selection_range(0, tk.END)
        dialog.bind("<Escape>", lambda _event: close_dialog())
        dialog.bind("<Return>", lambda _event: apply_settings())
        dialog.protocol("WM_DELETE_WINDOW", close_dialog)

    def _devices_locked(self):
        return (not getattr(self, "_config_enabled", True) or self.session is not None
                or self._inference_running() or self._replay_running() or self._can_activation_running()
                or self._idle_quest_busy() or self._idle_quest_locks_panel())

    def _update_device_lock(self):
        locked = self._devices_locked()
        state = (locked, self.arm_mode)
        if state == getattr(self, "_editor_lock", None):
            return
        self._editor_lock = state
        for widget in self.device_editors:
            widget.configure(state="disabled" if locked else "normal")
        for selector in (self.mode_selectors[0], self.inference_mode_selectors[0]):
            selector.configure(state="disabled" if locked else "readonly")
        for selector in (self.mode_selectors[2], self.inference_mode_selectors[1]):
            selector.configure(state="disabled" if locked or self.arm_mode == BIMANUAL else "readonly")
        self.device_settings_button.configure(state="disabled" if locked else "normal")
        self._device_feedback()

    def open_camera_calibration(self):
        from bimanual_vla.rua.calibration_ui import CalibrationWindow

        existing = getattr(self, "_camera_calibration", None)
        if existing is not None and existing.winfo_exists():
            existing.lift()
            return
        if self._device_dirty:
            messagebox.showwarning("Camera calibration", "Apply or reset the Devices draft first.", parent=self.root)
            return
        if self._model_locked() or self.session is not None or self._idle_quest_locks_panel():
            messagebox.showwarning("Camera calibration", "Stop collection, replay, VR and inference first.", parent=self.root)
            return
        panel = self.rua_panel
        if panel.live and not messagebox.askyesno("Camera calibration",
                "Stop live cameras and discard the current proposal to calibrate?", parent=self.root):
            return
        panel.leave()
        panel._show({})
        self._camera_calibration = CalibrationWindow(self.root, {
            "overhead": self.high_var.get().strip(), "right_wrist": self.right_wrist_var.get().strip(),
            "right": self.right_can_var.get().strip()})

    def open_device_settings(self) -> None:
        if self._replay_running():
            messagebox.showwarning("Replay active", "Stop hardware replay before changing devices.")
            return
        if self.app_mode == "inference":
            self.device_notebook.select(self.device_tab)
        else:
            self.collection_form.grid_remove()
            self.device_page.grid_forget()
            self.device_page.grid(in_=self.collection_mode_frame, row=0, column=1, sticky="nsew")
            self.device_back.grid()
            for widget in self.inference_only_devices:
                widget.grid_remove()
        self.device_page.lift()
        self.device_canvas.yview_moveto(0)

    def _close_device_editor(self):
        self.device_page.grid_forget()
        self.device_page.grid(in_=self.device_tab, row=0, column=0, sticky="nsew")
        self.device_back.grid_remove()
        for widget in self.inference_only_devices:
            widget.grid()
        self.collection_form.grid()

    def _build_device_editor(self, parent):
        body = ttk.Frame(parent)
        body.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        body.columnconfigure(0, weight=1)
        fields_by_tab = {
            "Robot & CAN": {"Left CAN": self.left_can_var, "Right CAN": self.right_can_var,
                            "RLSOK resolver": self.rlsok_resolver_var},
            "Cameras": {"Overhead": self.high_var, "Left wrist": self.left_wrist_var,
                        "Right wrist": self.right_wrist_var, "Camera rate (Hz)": self.camera_fps_var},
            "Recording": {"Collection rate (Hz)": self.fps_var, "Dataset root": self.out_var,
                          "Run / rollout root": self.record_root_var},
            "Quest VR": {"Model directory": self.quest_model_dir_var, "ADB serial": self.quest_adb_serial_var},
        }
        self.device_values = {key: var for section in fields_by_tab.values() for key, var in section.items()}
        self.device_pending = {}
        self.device_editors = []
        self.device_feedback = tk.StringVar()
        groups = ttk.Notebook(body)
        groups.grid(row=0, column=0, sticky="ew")

        def browse(variable):
            path = filedialog.askdirectory(parent=self.root, initialdir=variable.get())
            if path:
                variable.set(path)

        def adapters():
            return ["serial:" + row["serial"] for row in list_can_adapters() if row["serial"]]

        for title, fields in fields_by_tab.items():
            group = ttk.Frame(groups, padding=(0, 8))
            groups.add(group, text=title)
            group.columnconfigure(1, weight=1)
            for row, (label, variable) in enumerate(fields.items()):
                pending = self.device_pending[label] = tk.StringVar(value=variable.get())
                variable.trace_add("write", lambda *_, var=variable, dst=pending: dst.set(var.get()))
                pending.trace_add("write", self._device_feedback)
                ttk.Label(group, text=label).grid(row=row, column=0, sticky="w", pady=6)
                if label == "ADB serial":
                    widget = ttk.Combobox(group, textvariable=pending, width=16)
                    self._quest_serial_entries.append(widget)
                    self.quest_refresh_button = ttk.Button(group, text="Refresh", width=7,
                                                           command=self._refresh_quest_devices)
                    self.quest_refresh_button.grid(row=row, column=2, padx=(6, 0))
                    fluid_label(ttk.Label(group, textvariable=self.quest_device_status_var)).grid(
                        row=row+1, column=0, columnspan=3, sticky="ew")
                elif label.endswith("CAN"):
                    widget = ttk.Combobox(group, textvariable=pending, width=16)
                    widget.configure(postcommand=lambda box=widget: box.configure(values=adapters()))
                else:
                    widget = ttk.Entry(group, textvariable=pending, width=12)
                if label.endswith("root") or label == "Model directory":
                    button = ttk.Button(group, text="Browse", width=7, command=lambda var=pending: browse(var))
                    button.grid(row=row, column=2, padx=(6, 0))
                    self.device_editors.append(button)
                widget.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=3)
                self.device_editors.append(widget)
            if "Overhead" in fields:
                calibrate = ttk.Button(group, text="Camera calibration…", command=self.open_camera_calibration)
                calibrate.grid(row=len(fields), column=0, columnspan=3, sticky="ew", pady=4)
                self.device_editors.append(calibrate)
        buttons = ttk.Frame(body)
        buttons.grid(row=1, column=0, sticky="ew")
        buttons.columnconfigure(0, weight=1)
        for index, (text, command) in enumerate((
                ("Bind hardware", self.open_hardware_identity_wizard),
                ("Reset", self._reset_device_draft), ("Apply", self._apply_devices))):
            button = ttk.Button(buttons, text=text, command=command,
                                style="Accent.TButton" if text == "Apply" else "TButton")
            button.grid(row=0, column=index, sticky="ew", padx=(0 if not index else 6, 0))
            self.device_editors.append(button)
        fluid_label(ttk.Label(body, textvariable=self.device_feedback, foreground="#51687c")).grid(
            row=2, column=0, sticky="ew", pady=(8, 0))
        self._device_feedback()

    def _device_feedback(self, *_):
        self._device_dirty = any(self.device_pending[k].get().strip() != v.get().strip()
                                 for k, v in self.device_values.items())
        if getattr(self, "_editor_lock", (False,))[0]:
            message = "Hardware in use. Disconnect devices or VR before editing."
        elif self._device_dirty:
            message = "Unsaved changes · Apply to collection and inference"
        else:
            message = "Shared by collection and inference · Arm selection saves automatically"
        self.device_feedback.set(message)

    def _reset_device_draft(self):
        for label, variable in self.device_values.items():
            self.device_pending[label].set(variable.get())

    def _apply_devices(self):
        if self._devices_locked():
            return
        values = {label: variable.get().strip() for label, variable in self.device_pending.items()}
        try:
            fps = int(values["Collection rate (Hz)"])
            camera_fps = int(values["Camera rate (Hz)"])
            if camera_fps not in (15, 30) or not 0 < fps <= camera_fps:
                raise ValueError("Camera rate must be 15 or 30 Hz and at least the collection rate.")
            names = []
            for side in ("Left", "Right"):
                value = values[side + " CAN"]
                if value or self.arm_mode == BIMANUAL or side.lower() == self.arm_side:
                    names.append(validate_can_selector(value))
            if len(names) != len(set(names)):
                raise ValueError("Left and right CAN names must be distinct.")
            for label in ("Left wrist", "Right wrist", "Overhead"):
                selector = values[label]
                if selector != self.device_values[label].get() and not (
                        selector.startswith("serial:") and selector[7:].strip()):
                    raise ValueError(f"{label} requires a stable serial. Use Bind hardware to identify it.")
            for label in ("Dataset root", "Run / rollout root"):
                resolve_gui_path(values[label]).mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Invalid device settings", str(exc), parent=self.root)
            return
        for label, variable in self.device_values.items():
            variable.set(values[label])
        self.capture_fps, self.camera_fps = fps, camera_fps
        self._update_device_summary()
        if not self._apply_dataset_name(self.dataset_name_var.get(), parent=self.root):
            return
        if self._save_gui_preferences():
            self.device_feedback.set("Saved for collection and inference")
        else:
            self.device_feedback.set(self.status_var.get())

    def open_hardware_identity_wizard(self, *, on_identity_saved=None) -> None:
        """Guide first-time hardware binding by comparing before/after scans."""
        if self.session is not None or self._inference_running() or self._replay_running():
            messagebox.showinfo("Hardware identity", "Disconnect devices and stop inference before configuring hardware.")
            return
        # Scans must not race the idle VR writer for CAN/cameras/ADB: release
        # standby VR and reconnect when the wizard closes by any path.
        if not CollectorGUI._release_idle_quest_for(self, "Hardware identity"):
            return
        dialog = tk.Toplevel(self.root)
        CollectorGUI._hold_idle_quest_for_dialog(self, dialog)
        dialog.title("Configure hardware identity")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        roles = {
            "Left arm CAN": "left_can", "Right arm CAN": "right_can",
            "Overhead RGB camera": "overhead", "Left wrist RGB camera": "left_wrist",
            "Right wrist RGB camera": "right_wrist", "Quest headset": "quest",
        }
        role_var = tk.StringVar(value="Overhead RGB camera")
        status_var = tk.StringVar(value="Select a role, scan before insertion, then insert one device.")
        result_var = tk.StringVar(value="")
        ttk.Label(body, text="Device role").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Combobox(body, textvariable=role_var, values=tuple(roles), state="readonly", width=32).grid(
            row=0, column=1, sticky="ew", pady=4
        )
        ttk.Label(body, textvariable=status_var, wraplength=500).grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 4))
        ttk.Label(body, textvariable=result_var, wraplength=500).grid(row=2, column=0, columnspan=2, sticky="w", pady=4)
        state: dict[str, object] = {"before": None}

        def scan() -> dict[str, dict[str, str]]:
            can = {item["serial"]: item for item in list_can_adapters() if item.get("serial")}
            cameras = {item["serial"]: item for item in enumerate_rgb_camera_identities()}
            quest: dict[str, dict[str, str]] = {}
            if roles[role_var.get()] == "quest":
                try:
                    from bimanual_vla.collection.quest.devices import discover_devices
                    quest = {item.serial: {"serial": item.serial, "model": item.model or ""} for item in discover_devices()}
                except Exception:
                    quest = {}
            kind = "can" if "CAN" in role_var.get() else "camera" if "camera" in role_var.get().lower() else "quest"
            return can if kind == "can" else cameras if kind == "camera" else quest

        def before() -> None:
            try:
                state["before"] = scan()
                status_var.set("Baseline captured. Insert exactly one device, then click Detect inserted device.")
                result_var.set(f"Existing devices: {len(state['before'])}")
            except Exception as exc:
                status_var.set(f"Scan failed: {exc}")

        def detect() -> None:
            before_items = state.get("before")
            if before_items is None:
                status_var.set("Capture the baseline before detecting an insertion.")
                return
            try:
                current = scan()
                added = [item for serial, item in current.items() if serial not in before_items]
                if len(added) != 1:
                    status_var.set(f"Expected one new device, found {len(added)}. Disconnect extras and retry.")
                    result_var.set("Candidates: " + ", ".join(item.get("serial", "?") for item in added))
                    return
                item = added[0]
                result_var.set(f"Detected serial={item.get('serial')} model={item.get('model') or 'unknown'}")
                state["detected"] = item
                status_var.set("Detection complete. Click Save identity to bind this role.")
            except Exception as exc:
                status_var.set(f"Detection failed: {exc}")

        def save() -> None:
            item = state.get("detected")
            if not isinstance(item, dict):
                status_var.set("Detect an inserted device first.")
                return
            role = roles[role_var.get()]
            serial = str(item.get("serial") or "").strip()
            if not serial:
                status_var.set("Detected device has no stable serial; it cannot be bound safely.")
                return
            config = self.hardware_config
            if role == "left_can":
                self.left_can_var.set(f"serial:{serial}")
                config = _hardware_set_selector(config, "left", f"serial:{serial}")
            elif role == "right_can":
                self.right_can_var.set(f"serial:{serial}")
                config = _hardware_set_selector(config, "right", f"serial:{serial}")
            elif role == "quest":
                config = json.loads(json.dumps(config))
                config.setdefault("quest", {})["adb_serial"] = serial
                self.quest_adb_serial_var.set(serial)
            else:
                config = json.loads(json.dumps(config))
                record = {"serial": serial, "model": str(item.get("model") or ""), "selector": f"serial:{serial}"}
                config.setdefault("cameras", {})[role] = record
                variable = {"overhead": self.high_var, "left_wrist": self.left_wrist_var, "right_wrist": self.right_wrist_var}[role]
                variable.set(record["selector"])
            save_hardware_config(config)
            self.hardware_config = config
            if on_identity_saved is not None:
                on_identity_saved(role, f"serial:{serial}")
            self._save_gui_preferences()
            status_var.set("Saved to hardware.json")

        actions = ttk.Frame(body)
        actions.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        for column in range(4):
            actions.columnconfigure(column, weight=1)
        ttk.Button(actions, text="Scan before insertion", command=before).grid(row=0, column=0, sticky="ew", padx=2)
        ttk.Button(actions, text="Detect inserted device", command=detect).grid(row=0, column=1, sticky="ew", padx=2)
        ttk.Button(actions, text="Save identity", command=save).grid(row=0, column=2, sticky="ew", padx=2)
        ttk.Button(actions, text="Close", command=dialog.destroy).grid(row=0, column=3, sticky="ew", padx=2)
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)

    def edit_dataset_name(self) -> None:
        """Choose an existing dataset or create a new named directory."""
        if self.recording or (self.session is not None and self.session.state is SessionState.REVIEW):
            messagebox.showwarning("Dataset locked", "Finish the current episode first.")
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Add new dataset")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=14)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=f"Create a folder under {self.dataset_root_dir}").pack(anchor="w")
        value = tk.StringVar(value="")
        entry = ttk.Entry(
            body,
            textvariable=value,
            width=42,
        )
        entry.pack(fill="x", pady=(10, 0))
        entry.focus_set()

        buttons = ttk.Frame(body)
        buttons.pack(fill="x", pady=(12, 0))
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)

        def cancel() -> None:
            dialog.destroy()

        def confirm() -> None:
            if self._apply_dataset_name(value.get(), parent=dialog):
                dialog.destroy()

        ttk.Button(buttons, text="Cancel", command=cancel).grid(
            row=0, column=0, sticky="ew", padx=(0, 4)
        )
        ttk.Button(buttons, text="Create and use", command=confirm, style="Accent.TButton").grid(
            row=0, column=1, sticky="ew", padx=(4, 0)
        )
        dialog.bind("<Return>", lambda _event: confirm())
        dialog.bind("<Escape>", lambda _event: cancel())
        dialog.protocol("WM_DELETE_WINDOW", cancel)

    def swap_camera_roles(self) -> None:
        """Swap wrist roles without dropping the active robot connection."""
        if CollectorGUI._idle_quest_busy(self):
            # Idle VR has the wrist cameras open with the old roles: release standby
            # VR, swap, then reconnect so it picks up the new mapping.
            if not CollectorGUI._release_idle_quest_for(self, "Camera roles locked"):
                self.swap_wrist_cameras_var.set(not self.swap_wrist_cameras_var.get())
                return
            try:
                CollectorGUI.swap_camera_roles(self)
            finally:
                CollectorGUI._resume_idle_quest(self)
            return
        if getattr(self, "_device_dirty", False):
            self.swap_wrist_cameras_var.set(not self.swap_wrist_cameras_var.get())
            self.open_device_settings()
            return
        if self.arm_mode != BIMANUAL:
            self.swap_wrist_cameras_var.set(False)
            return
        if self._inference_running():
            left = self.left_wrist_var.get()
            right = self.right_wrist_var.get()
            self.left_wrist_var.set(right)
            self.right_wrist_var.set(left)
            restart = ask_english_yes_no(
                self.root,
                "Restart inference",
                "Swap the wrist camera roles and restart inference now?\n\n"
                "The current bridge will stop gracefully. The client execution setting will apply when inference restarts.",
            )
            if restart:
                self.inference_restart_requested = True
                self.inference_status_var.set("Applying camera swap; restarting inference...")
                self._save_gui_preferences()
                self.stop_inference()
            else:
                self.left_wrist_var.set(left)
                self.right_wrist_var.set(right)
                self.swap_wrist_cameras_var.set(not self.swap_wrist_cameras_var.get())
            return
            return
        if self.recording or (self.session is not None and self.session.state is SessionState.REVIEW):
            self.swap_wrist_cameras_var.set(not self.swap_wrist_cameras_var.get())
            messagebox.showwarning("Camera roles locked", "Finish the current episode first.")
            return
        left = self.left_wrist_var.get()
        right = self.right_wrist_var.get()
        previous_config = self.session.config if self.session is not None else None
        self.left_wrist_var.set(right)
        self.right_wrist_var.set(left)
        if self.session is None:
            self.status_var.set(
                "Wrist cameras swapped" if self.swap_wrist_cameras_var.get() else "Wrist cameras restored"
            )
            self._save_gui_preferences()
            return

        # Stop the reader before replacing the V4L2 handles, but keep the
        # latest frame in memory so a reconnect does not flash black.
        if self.capture_stop is not None:
            self.capture_stop.set()
        if self.capture_thread is not None and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)
        self.capture_thread = None
        self.capture_stop = None
        self.status_var.set("Switching wrist cameras...")
        self.root.update_idletasks()
        self.session.config = replace(
            previous_config,
            cam_left_wrist_device=right,
            cam_right_wrist_device=left,
        )
        try:
            checks = self.session.reconnect_cameras()
        except Exception as exc:
            self.session.config = previous_config
            self.left_wrist_var.set(left)
            self.right_wrist_var.set(right)
            self.swap_wrist_cameras_var.set(not self.swap_wrist_cameras_var.get())
            self.status_var.set(f"Camera swap failed; original mapping restored: {exc}")
            messagebox.showerror("Camera swap failed", str(exc))
            self._restart_capture_thread()
            return

        self.cameras = self.session.cameras
        for key, info in checks.items():
            slot = self.preview_key_to_slot.get(key)
            if slot is not None:
                self.preview_title_labels[slot].configure(
                    text=f"{self._camera_role_title(key)}\n{info.get('video_device', '?')}"
                )
        self._restart_capture_thread()
        self.status_var.set(
            "Wrist cameras swapped" if self.swap_wrist_cameras_var.get() else "Wrist cameras restored"
        )
        self._save_gui_preferences()

    def _restart_capture_thread(self) -> None:
        """Start the GUI reader after a camera-only reconnect."""
        if self.session is None or self.cameras is None:
            return
        self.capture_stop = threading.Event()
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()

    def _update_start_button(self):
        if (
            self.piper is None
            or self.cameras is None
            or self.recording
            or self._dataset_task_running()
            or (getattr(self, 'session', None) is not None
                and (self.session.state is not SessionState.READY
                     or (self.session.quest_controller is not None
                         and self.session.quest_controller.resetting)))
        ):
            state = "disabled"
        else:
            state = "normal"
        self.start_button.configure(state=state)

    def _dataset_task_running(self) -> bool:
        thread = getattr(self, "dataset_task_thread", None)
        return thread is not None and thread.is_alive()

    def _update_dataset_action_buttons(self) -> None:
        busy = self.recording or self._dataset_task_running()
        state = "disabled" if busy else "normal"
        if hasattr(self, "delete_episode_button"):
            self.delete_episode_button.configure(state=state)
        for button in getattr(self, "dataset_action_buttons", []):
            button.configure(state=state)

    def _can_activation_running(self) -> bool:
        thread = self.can_activation_thread
        return (thread is not None and thread.is_alive()) or getattr(self, "_can_recovery_busy", False)

    def _configured_can_names(self) -> tuple[str, ...]:
        if self.arm_mode == BIMANUAL:
            return resolve_can_pair(self.left_can_var.get(), self.right_can_var.get())
        return (resolve_can_selector(self.can_var.get()),)

    def _ask_can_activation_password(self, can_names: tuple[str, ...]) -> str | None:
        result: dict[str, str | None] = {"password": None}
        dialog = tk.Toplevel(self.root)
        dialog.title("Activate CAN")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=16)
        body.pack(fill="both", expand=True)
        ttk.Label(
            body,
            text=f"Administrator password for {', '.join(can_names)}",
        ).pack(anchor="w")
        password_var = tk.StringVar(value=self.can_admin_password)
        entry = ttk.Entry(body, textvariable=password_var, show="*", width=42)
        entry.pack(fill="x", pady=(10, 6))
        ttk.Checkbutton(
            body,
            text="Remember on this computer",
            variable=self.remember_can_password_var,
            takefocus=False,
        ).pack(anchor="w")
        buttons = ttk.Frame(body)
        buttons.pack(fill="x", pady=(14, 0))
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)

        def cancel() -> None:
            dialog.destroy()

        def confirm() -> None:
            password = password_var.get()
            if not password:
                messagebox.showerror(
                    "Activate CAN",
                    "Administrator password must not be empty",
                    parent=dialog,
                )
                return
            result["password"] = password
            self.can_admin_password = password if self.remember_can_password_var.get() else ""
            self._save_gui_preferences()
            dialog.destroy()

        ttk.Button(buttons, text="Cancel", command=cancel, takefocus=False).grid(
            row=0, column=0, sticky="ew", padx=(0, 4)
        )
        ttk.Button(
            buttons,
            text="Activate",
            command=confirm,
            style="Accent.TButton",
            takefocus=False,
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))
        entry.focus_set()
        dialog.bind("<Escape>", lambda _event: cancel())
        dialog.bind("<Return>", lambda _event: confirm())
        dialog.protocol("WM_DELETE_WINDOW", cancel)
        dialog.wait_window()
        return result["password"]

    def activate_can(self) -> None:
        if CollectorGUI._rua_active(self):
            return
        if getattr(self, "_device_dirty", False):
            self.open_device_settings()
            messagebox.showwarning("Unsaved devices", "Apply or reset device changes first.")
            return
        if CollectorGUI._idle_quest_locks_panel(self):
            # Refuse before the password prompt; standby VR is released later.
            messagebox.showwarning("Cannot activate CAN",
                                   "Release Y/B and wait for the VR connection before reconfiguring CAN.")
            return
        if self._replay_running():
            messagebox.showwarning("Cannot activate CAN", "Stop hardware replay first.")
            return
        if self._inference_running():
            messagebox.showwarning("Cannot activate CAN", "Stop inference before reconfiguring CAN interfaces.")
            return
        if self.piper is not None:
            messagebox.showwarning(
                "Cannot activate CAN",
                "Disconnect robot devices before reconfiguring CAN interfaces.",
            )
            return
        if self._can_activation_running():
            return
        try:
            can_names = self._configured_can_names()
            if len(set(can_names)) != len(can_names):
                raise ValueError("Left and right CAN interface names must be distinct")
        except ValueError as exc:
            messagebox.showerror("Invalid CAN configuration", str(exc))
            return
        password = self._ask_can_activation_password(can_names)
        if password is None:
            return
        # Standby idle VR hands the arms over for the reconfiguration and
        # reconnects only if activation succeeds (see _finish_can_activation).
        if not CollectorGUI._release_idle_quest_for(self, "Cannot activate CAN"):
            return

        self.status_var.set(f"Activating CAN interfaces: {', '.join(can_names)}...")
        self.activate_can_button.configure(state="disabled")
        if self.inference_activate_can_button is not None:
            self.inference_activate_can_button.configure(state="disabled")
        self.connect_button.configure(state="disabled")
        if self.inference_connect_button is not None:
            self.inference_connect_button.configure(state="disabled")
        self._set_connection_config_enabled(False)

        selectors = ((self.left_can_var.get(), self.right_can_var.get())
                     if self.arm_mode == BIMANUAL else (self.can_var.get(),))

        def worker(secret: str) -> None:
            try:
                current_names = (resolve_can_pair(*selectors) if len(selectors) == 2
                                 else (resolve_can_selector(selectors[0]),))
                # USB topology changes when adapters are moved between ports
                # or a hub is re-enumerated. Resolve each current interface's
                # actual bus-info instead of rejecting valid adapters because
                # they no longer match an old hard-coded port.
                statuses = activate_can_interfaces(
                    current_names,
                    secret,
                )
                self.messages.put(("can_activation_done", statuses))
            except Exception as exc:
                self.messages.put(("can_activation_error", str(exc)))
            finally:
                # Drop the only long-lived worker reference to the password.
                secret = ""

        self.can_activation_thread = threading.Thread(
            target=worker,
            args=(password,),
            name="can-activation",
            daemon=True,
        )
        password = ""
        self.can_activation_thread.start()

    def _poll_can_recovery(self) -> None:
        """Re-activate hot-plugged CAN adapters using stable serial bindings.

        This runs only while no robot session or inference process owns the
        adapters.  A remembered administrator password enables silent recovery;
        otherwise the GUI reports the condition and the existing Activate CAN
        dialog remains available.  No robot command is sent here.
        """
        try:
            if (
                not CollectorGUI._rua_active(self)
                and self.piper is None
                and not self._inference_running()
                and not self._replay_running()
                and not CollectorGUI._idle_quest_busy(self)
                and self.can_activation_thread is None
                and not self._can_recovery_busy
            ):
                selectors = (
                    (self.left_can_var.get(), self.right_can_var.get())
                    if self.arm_mode == BIMANUAL else (self.can_var.get(),)
                )
                names = (
                    resolve_can_pair(*selectors)
                    if len(selectors) == 2
                    else (resolve_can_selector(selectors[0]),)
                )
                statuses = []
                for name in names:
                    status_output = subprocess.run(
                        ["ip", "-details", "link", "show", name],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=5.0,
                    )
                    if status_output.returncode != 0:
                        raise RuntimeError(
                            (status_output.stderr or status_output.stdout).strip()
                            or f"cannot inspect {name}"
                        )
                    statuses.append(parse_can_link_status(status_output.stdout, name))
                needs_activation = any(
                    not status["up"] or status["bitrate"] != CAN_BITRATE
                    for status in statuses
                )
                if needs_activation:
                    if not self.can_admin_password:
                        self.status_var.set(
                            "CAN adapters need activation after hot-plug; click Activate CAN"
                        )
                        return
                    self._can_recovery_busy = True

                    def recover() -> None:
                        try:
                            statuses = activate_can_interfaces(names, self.can_admin_password)
                            self.messages.put(("can_recovery_done", statuses))
                        except Exception as exc:
                            self.messages.put(("can_recovery_error", str(exc)))

                    threading.Thread(
                        target=recover,
                        name="can-hotplug-recovery",
                        daemon=True,
                    ).start()
        except (OSError, RuntimeError, ValueError):
            # During the unplug interval no serial selector resolves. Retry on
            # the next poll after udev has finished creating the interface.
            pass
        finally:
            self.root.after(1000, self._poll_can_recovery)

    def _append_inference_log(self, line: str) -> None:
        widget = self.inference_log_widget
        if widget is None:
            return
        widget.configure(state="normal")
        widget.insert("end", line.rstrip("\n") + "\n")
        widget.see("end")
        widget.configure(state="disabled")

    def _validate_inference_settings(self) -> tuple[list[str], str]:
        if CollectorGUI._rua_active(self):
            raise ValueError("The VLA bridge is preview only in RUA mode. Use the dedicated right arm controls.")
        local_act = self.local_act_var.get()
        if local_act and self.recap_enabled_var.get():
            raise ValueError("Disable VR RECAP for local ACT.")
        if local_act and self.inference_rtc_enabled_var.get():
            raise ValueError("Disable model-side RTC for local ACT.")
        def numeric_setting(variable: tk.StringVar, enabled: bool, default: int | float,
                            parse: type[int] | type[float]) -> int | float:
            return parse(variable.get()) if enabled else default

        shaping = self.inference_trajectory_shaping_var.get()
        ruckig = shaping and self.inference_servo_backend_var.get() == "ruckig"
        legacy = shaping and self.inference_servo_backend_var.get() == "legacy"
        endpoint_filter = self.inference_gripper_endpoint_var.get()
        try:
            port = 8099 if local_act else int(self.inference_port_var.get())
            hz = float(self.inference_hz_var.get())
            control_hz = float(self.inference_control_hz_var.get())
            servo_hz = numeric_setting(self.inference_servo_hz_var, ruckig, 100.0, float)
            trigger_mode = (
                self.inference_trigger_mode_var.get().strip()
                if self.inference_async_enabled_var.get() else "periodic"
            )
            trigger_step = numeric_setting(
                self.inference_trigger_step_var,
                self.inference_async_enabled_var.get() and trigger_mode == "chunk_step",
                10, int,
            )
            rtc_horizon = numeric_setting(
                self.inference_rtc_horizon_var,
                self.inference_rtc_enabled_var.get()
                or (legacy and self.inference_joint_spike_suppression_var.get()),
                12, int,
            )
            rtc_weight = numeric_setting(self.inference_rtc_weight_var, self.inference_rtc_enabled_var.get(), 5.0, float)
            rtc_blend_steps = 0
            rtc_delay = numeric_setting(self.inference_rtc_delay_var, self.inference_rtc_enabled_var.get(), 8, int)
            sync_wait_steps = numeric_setting(self.inference_sync_wait_steps_var, not self.inference_async_enabled_var.get(), 8, int)
            trajectory_smoothing_hz = numeric_setting(self.inference_trajectory_smoothing_var,
                legacy and self.inference_joint_lowpass_var.get(), 3.0, float)
            gripper_lowpass_alpha = numeric_setting(self.inference_gripper_lowpass_alpha_var,
                self.inference_gripper_lowpass_var.get(), 0.5, float)
            joint_max_speed = numeric_setting(self.inference_joint_max_speed_var,
                ruckig or (legacy and self.inference_joint_speed_limit_var.get()), 0.60, float)
            joint_max_acceleration = numeric_setting(self.inference_joint_max_acceleration_var,
                ruckig or (legacy and self.inference_joint_acceleration_limit_var.get()), 3.0, float)
            joint_max_jerk = numeric_setting(self.inference_joint_max_jerk_var,
                (ruckig and self.inference_joint_jerk_limit_var.get())
                or (legacy and self.inference_joint_jerk_limit_var.get()), 20.0, float)
            joint_tracking_time = numeric_setting(self.inference_joint_tracking_time_var,
                legacy and self.inference_joint_tracking_var.get(), 0.25, float)
            joint_lookahead_rad = numeric_setting(self.inference_joint_lookahead_rad_var,
                legacy and self.inference_joint_lookahead_var.get(), 0.02, float)
            blend_steps = numeric_setting(self.inference_blend_steps_var,
                not self.inference_rtc_enabled_var.get() and self.inference_blend_enabled_var.get(), 3, int)
            gripper_hysteresis = numeric_setting(self.inference_gripper_hysteresis_var, endpoint_filter, 0.05, float)
            gripper_confirm_steps = numeric_setting(self.inference_gripper_confirm_steps_var, endpoint_filter, 2, int)
            gripper_lookahead_steps = numeric_setting(self.inference_gripper_lookahead_steps_var,
                self.inference_gripper_lookahead_var.get(), 30, int)
            ik_max_step = numeric_setting(self.inference_ik_max_step_var,
                self.inference_ik_rate_limit_var.get() and not ruckig, 0.02, float)
        except ValueError as exc:
            raise ValueError("Policy port, inference rate, and enabled numeric values must be valid") from exc
        manual_next_mode = (
            not self.inference_async_enabled_var.get()
            and not self.inference_auto_next_var.get()
        )
        if manual_next_mode:
            fd, trigger_path = tempfile.mkstemp(
                prefix="bimanual-vla-manual-trigger-", suffix=".txt"
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write("0")
            self.inference_manual_trigger_path = pathlib.Path(trigger_path)
        else:
            self.inference_manual_trigger_path = None
        command = build_inference_bridge_command(
            python_executable=sys.executable,
            module_name=RTC_CLIENT_MODULE,
            host="127.0.0.1" if local_act else self.inference_host_var.get(),
            port=port,
            hz=hz,
            control_hz=control_hz,
            inference_trigger_mode=trigger_mode,
            inference_trigger_step=trigger_step,
            arm_mode=self.arm_mode,
            arm_side=self.arm_side,
            can=self.can_var.get(),
            left_can=self.left_can_var.get(),
            right_can=self.right_can_var.get(),
            cam_high_device=self.high_var.get(),
            cam_wrist_device=self.wrist_var.get(),
            camera_fps=self.camera_fps,
            cam_left_wrist_device=self.left_wrist_var.get(),
            cam_right_wrist_device=self.right_wrist_var.get(),
            instruction="Local ACT" if local_act else self.instruction_var.get(),
            allow_execution=bool(self.inference_allow_execution_var.get()),
            mit_mode_enabled=bool(self.inference_mit_mode_var.get()),
            send_policy_telemetry=not local_act and bool(self.inference_send_policy_telemetry_var.get()),
            preresize_policy_images=bool(self.inference_preresize_policy_images_var.get()),
            camera_preview=bool(self.inference_camera_preview_var.get()),
            rtc_enabled=bool(self.inference_rtc_enabled_var.get()),
            rtc_inference_delay_steps=rtc_delay,
            rtc_execution_horizon=rtc_horizon,
            rtc_max_guidance_weight=rtc_weight,
            rtc_prefix_attention_schedule=(
                self.inference_rtc_schedule_var.get().strip().lower()
                if self.inference_rtc_enabled_var.get() else "linear"
            ),
            rtc_client_blend_steps=rtc_blend_steps,
            async_inference=bool(self.inference_async_enabled_var.get()),
            sync_wait_steps=sync_wait_steps,
            lowpass_filter_enabled=bool(self.inference_lowpass_filter_enabled_var.get()),
            trajectory_smoothing_hz=trajectory_smoothing_hz,
            gripper_lowpass_alpha=gripper_lowpass_alpha,
            trajectory_shaping_enabled=self.inference_trajectory_shaping_var.get(),
            servo_backend=self.inference_servo_backend_var.get(),
            eef_control_mode=self.inference_eef_control_mode_var.get(),
            servo_hz=servo_hz,
            pose_trajectory_enabled=self.inference_pose_trajectory_var.get(),
            pose_trajectory_settings={name: float(value.get()) for name, value in self.inference_pose_settings.items()},
            joint_lowpass_enabled=self.inference_joint_lowpass_var.get(),
            joint_tracking_enabled=self.inference_joint_tracking_var.get(),
            joint_speed_limit_enabled=self.inference_joint_speed_limit_var.get(),
            joint_acceleration_limit_enabled=self.inference_joint_acceleration_limit_var.get(),
            joint_spike_suppression_enabled=self.inference_joint_spike_suppression_var.get(),
            joint_chunk_smoothing_enabled=self.inference_joint_chunk_smoothing_var.get(),
            joint_jerk_limit_enabled=self.inference_joint_jerk_limit_var.get(),
            joint_lookahead_enabled=self.inference_joint_lookahead_var.get(),
            joint_max_speed_rad_s=joint_max_speed,
            joint_max_acceleration_rad_s2=joint_max_acceleration,
            joint_max_jerk_rad_s3=joint_max_jerk,
            joint_tracking_time_constant_s=joint_tracking_time,
            joint_lookahead_rad=joint_lookahead_rad,
            blend_enabled=not self.inference_rtc_enabled_var.get() and self.inference_blend_enabled_var.get(),
            blend_steps=blend_steps,
            blend_profile=(
                self.inference_blend_profile_var.get().strip().lower()
                if (not self.inference_rtc_enabled_var.get() and self.inference_blend_enabled_var.get())
                else "smootherstep"
            ),
            rtc_client_blend_enabled=False,
            gripper_lowpass_enabled=self.inference_gripper_lowpass_var.get(),
            gripper_endpoint_filter_enabled=self.inference_gripper_endpoint_var.get(),
            gripper_hysteresis=gripper_hysteresis,
            gripper_confirm_steps=gripper_confirm_steps,
            gripper_open_lookahead_enabled=self.inference_gripper_lookahead_var.get(),
            gripper_open_lookahead_steps=gripper_lookahead_steps,
            **{name: float(value.get()) for name, value in self.inference_eef_goal_vars.items()},
            ik_rate_limit_enabled=self.inference_ik_rate_limit_var.get(),
            ik_max_joint_step_rad=ik_max_step,
            auto_next_inference=bool(self.inference_auto_next_var.get()),
            manual_trigger_file=(
                str(self.inference_manual_trigger_path)
                if self.inference_manual_trigger_path is not None
                else None
            ),
        )
        command += ["--record-root", str(self.record_root_dir)]
        # Automatic shutdown return uses the measured session-start pose.
        # The fixed home file is used only by an explicit Return action.
        endpoint = f"{self.inference_host_var.get().strip()}:{port}"
        if local_act:
            from .desktop import act_command
            command, endpoint = act_command(command, self.act_path_var.get(),
                                            self.act_device_var.get(), self.arm_mode)
        if getattr(self, "recap_enabled_var", None) is not None and self.recap_enabled_var.get():
            if self.inference_eef_control_mode_var.get() != "local_ik_joint" or not ruckig:
                raise ValueError("VR RECAP requires local_ik_joint and Ruckig for policy control; manual control bypasses Ruckig")
        if self.recap_directory is not None:
            self.recap_directory.cleanup()
        self.recap_directory = tempfile.TemporaryDirectory(prefix="bimanual-inference-control-")
        self.recap_session_id = uuid.uuid4().hex
        self.recap_pending_id = None
        self.inference_control_owner = "unknown"
        command += ["--recap-control-dir", self.recap_directory.name,
                    "--recap-session-id", self.recap_session_id]
        if self.recap_enabled_var.get():
            command += ["--recap-vr-enabled",
                        "--recap-quest-model-dir", self.quest_model_dir_var.get().strip(),
                        "--recap-adb-serial", self.quest_adb_serial_var.get().strip()]
        if self.inference_async_enabled_var.get() and trigger_mode == "chunk_step":
            return command, f"{endpoint} @ chunk step {trigger_step}, control {control_hz:g} Hz"
        return command, f"{endpoint} @ {hz:g} Hz"

    def start_inference(self) -> None:
        if CollectorGUI._rua_active(self):
            return
        if getattr(self, "_device_dirty", False):
            self.open_device_settings()
            messagebox.showwarning("Unsaved devices", "Apply or reset device changes first.")
            return
        if self._dataset_task_running():
            messagebox.showwarning("Cannot start inference", "Wait for the data conversion/upload task to finish.")
            return
        if self._replay_running():
            messagebox.showwarning("Cannot start inference", "Stop hardware replay first.")
            return
        if self._inference_running():
            return
        if self.recording or self.piper is not None:
            messagebox.showwarning(
                "Cannot start inference",
                "Disconnect collection devices and finish any episode first.",
            )
            return
        if self._can_activation_running():
            messagebox.showwarning("Cannot start inference", "Wait for CAN activation to finish.")
            return
        try:
            command, endpoint = self._validate_inference_settings()
        except (ValueError, OSError) as exc:
            messagebox.showerror("Invalid inference settings", str(exc))
            return
        try:
            device_check = check_devices(
                purpose="deployment",
                arm_mode=self.arm_mode,
                arm_side=self.arm_side,
                arms=arm_role_request(
                    self.arm_mode, self.arm_side,
                    single=self.can_var.get().strip(),
                    left=self.left_can_var.get().strip(),
                    right=self.right_can_var.get().strip(),
                ),
                cameras=camera_role_request(
                    self.arm_mode, self.arm_side,
                    overhead=self.high_var.get().strip(),
                    wrist=self.wrist_var.get().strip(),
                    left_wrist=self.left_wrist_var.get().strip(),
                    right_wrist=self.right_wrist_var.get().strip(),
                ),
                resolver=self.rlsok_resolver_var.get(),
            )
        except DeviceCheckRejected as exc:
            if self.inference_manual_trigger_path is not None:
                self.inference_manual_trigger_path.unlink(missing_ok=True)
                self.inference_manual_trigger_path = None
            self.inference_status_var.set(str(exc))
            messagebox.showerror("Device check rejected", f"{exc}\nOpen Device settings to review the mapping.")
            return
        command.extend(("--rlsok-resolver", self.rlsok_resolver_var.get().strip()))
        self._save_gui_preferences()
        fd, pose_path = tempfile.mkstemp(prefix="bimanual-return-", suffix=".json")
        os.close(fd)
        pathlib.Path(pose_path).unlink()
        self.inference_return_pose_path = pathlib.Path(pose_path)
        command += ["--initial-pose-file", pose_path]
        self.inference_session_command = list(command)
        self.inference_return_only = False
        self._launch_inference_process(command, endpoint, device_check=device_check)

    def _launch_inference_process(self, command, endpoint, *, device_check=None):
        if CollectorGUI._rua_active(self):
            return
        if not CollectorGUI._release_idle_quest_for(self, "Cannot start inference"):
            self.inference_return_only = False
            return
        if self.inference_log_widget is not None:
            self.inference_log_widget.configure(state="normal")
            self.inference_log_widget.delete("1.0", "end")
            self.inference_log_widget.configure(state="disabled")
        self._append_inference_log("$ " + " ".join(command))
        self.inference_stop_requested = False
        if hasattr(self, "camera_wall"):
            for slot in self.preview_labels:
                self._set_preview_message(slot, "Connecting camera" if "--camera-preview" in command
                                          else "Preview disabled")
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        env.pop("BIMANUAL_VLA_LOCAL_ACT_CHECKPOINT", None)
        if "--local-act-checkpoint" in command and command[0] != sys.executable:
            prefix = pathlib.Path(command[0]).parent.parent
            for key, folder in (("PATH", "bin"), ("LD_LIBRARY_PATH", "lib")):
                env[key] = os.pathsep.join(filter(None, (str(prefix / folder), env.get(key))))
        child = None
        try:
            if "--camera-preview" in command and hasattr(self, "camera_wall"):
                from .preview_channel import ENV_KEY
                self.preview_channel, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
                self.preview_channel.setblocking(False)
                self.preview_seen.clear()
                self.preview_started = time.monotonic()
                env[ENV_KEY] = str(child.fileno())
            self.inference_process = subprocess.Popen(
                command,
                cwd=str(PROJECT_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
                env=env,
                pass_fds=(child.fileno(),) if child else (),
            )
        except OSError as exc:
            if child:
                self.preview_channel.close()
                self.preview_channel = None
            self.inference_process = None
            self.inference_return_only = False
            CollectorGUI._resume_idle_quest(self)
            messagebox.showerror("Cannot start inference", str(exc))
            return
        finally:
            if child:
                child.close()
        process = self.inference_process
        checked = " · RLSOK UNCHANGED (saved setup)" if device_check is not None else ""
        self.inference_status_var.set(f"Inference running · {endpoint}{checked}")
        self.inference_pid_var.set(f"PID {process.pid}")

        def reader() -> None:
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    self.messages.put(("inference_log", line.rstrip("\n")))
            finally:
                return_code = process.wait()
                self.messages.put(("inference_done", return_code, self.inference_stop_requested))

        self.inference_process_thread = threading.Thread(
            target=reader,
            name="inference-log-reader",
            daemon=True,
        )
        self.inference_process_thread.start()
        self._set_connection_config_enabled(False)
        self._update_mode_controls()

    def return_inference_to_initial(self) -> None:
        if CollectorGUI._rua_active(self):
            return
        if self._replay_running():
            messagebox.showwarning("Cannot return", "Stop hardware replay first.")
            return
        if self.inference_stop_requested or self.inference_return_only:
            return
        if self.recording or self.piper is not None or self._can_activation_running():
            messagebox.showwarning("Cannot return", "Disconnect collection devices and wait for CAN activation first.")
            return
        if self._inference_running():
            self.inference_restart_requested = False
            # Stop/settle the session first, then perform the separate explicit
            # fixed-home return after the bridge releases its CAN handles.
            self.inference_return_after_stop = True
            self.stop_inference()
            self.inference_status_var.set("Stopping inference before returning to saved home...")
            return
        try:
            if not return_pose_matches_inference_config(
                RETURN_POSE_PATH, arm_mode=self.arm_mode, arm_side=self.arm_side,
                can=self.can_var.get(), left_can=self.left_can_var.get(), right_can=self.right_can_var.get()):
                raise ValueError("No saved home matches the current arms and CAN bindings")
            if self.inference_session_command:
                command = list(self.inference_session_command)
            else:
                command, _ = self._validate_inference_settings()
        except (ValueError, OSError) as exc:
            messagebox.showerror("Cannot return", str(exc))
            return
        self.inference_return_only = True
        self._launch_inference_process(build_return_home_command(command, RETURN_POSE_PATH), "Return to saved home")

    def stop_inference(self) -> None:
        if self.inference_stop_requested:
            return
        process = self.inference_process
        if process is None or process.poll() is not None:
            self._finish_inference(process.returncode if process is not None else 0, True)
            return
        self.inference_stop_requested = True
        self.inference_status_var.set("Stopping inference...")
        self._append_inference_log(f"[GUI stop requested: SIGINT to client PID {process.pid}]")
        if self.inference_stop_button is not None:
            self.inference_stop_button.configure(state="disabled")
        try:
            # Let the actuator owner brake and reap its compute workers.
            # Interrupting IK workers simultaneously can break its cleanup.
            process.send_signal(signal.SIGINT)
        except OSError as exc:
            self.inference_stop_requested = False
            self.inference_status_var.set(f"Stop signal failed: {exc}")
            if self.inference_stop_button is not None:
                self.inference_stop_button.configure(state="normal")
            self._append_inference_log(f"[Stop signal failed: {exc}]")

    def trigger_next_inference(self) -> None:
        path = self.inference_manual_trigger_path
        if (path is None or not self._inference_running()
                or self.inference_control_owner not in (None, "policy")):
            return
        try:
            path.write_text(str(time.time()), encoding="utf-8")
        except OSError as exc:
            self.status_var.set(f"Could not trigger next inference: {exc}")

    def _upload_recap_dataset(self):
        if self._inference_running() or self.recording or self._dataset_task_running():
            messagebox.showinfo("RECAP upload", "Stop inference, recording, and data tasks first.")
            return
        from tkinter import filedialog
        source = filedialog.askdirectory(parent=self.root, title="Select an exported RECAP dataset",
            initialdir=self.prepared_lerobot_path or str(self.dataset_root_dir))
        if not source:
            return
        try:
            source = pathlib.Path(source)
            info = json.loads((source / "meta/info.json").read_text())
            if info.get("recap", {}).get("version") != 1:
                raise ValueError("This directory is not an exported RECAP dataset")
            token = self.dataset_token_var.get().strip()
            if len(token) < 20:
                self.open_dataset_tools()
                raise ValueError("Configure the Dashboard address and token in data tools before uploading")
            offset = info.get("arm_base_offset") or self._dataset_arm_base_offset("upload")
            command = build_dataset_tool_command(python_executable=sys.executable,
                module_name=DATA_UPLOAD_MODULE, source_dir=source, dataset_name=source.name,
                fps=None, action="upload", server=self.dataset_server_var.get(),
                workers=int(self.dataset_workers_var.get()), install_mode="install", arm_base_offset=offset,
                allow_incomplete_gripper_coverage=self.dataset_allow_gripper_var.get())
            command += ["--dataset-origin", "real"]
            environment = os.environ.copy()
            environment["BIMANUAL_VLA_SERVER_TOKEN"] = token
        except (OSError, ValueError) as exc:
            messagebox.showerror("RECAP upload", str(exc))
            return
        self._launch_dataset_command(command, "RECAP upload", environment)

    def _export_recap_runs(self):
        if self._inference_running() or self.recording or self._dataset_task_running():
            messagebox.showinfo("RECAP export", "Stop inference and recording, and wait for data tasks to finish.")
            return
        from bimanual_vla.collection.recap_gui import choose_export
        selected = choose_export(self.root,
            self.record_root_dir,
            self.dataset_root_dir)
        if selected is None:
            return
        runs, destination = selected
        command = [sys.executable, "-m", "bimanual_vla.data.recap_export", *map(str, runs),
                   "--output", str(destination)]
        try:
            offset = self._dataset_arm_base_offset("prepare")
        except ValueError as exc:
            messagebox.showerror("RECAP export", str(exc))
            return
        if offset is not None:
            command += ["--arm-base-offset", *map(str, offset)]
        self.prepared_lerobot_path = None
        self._launch_dataset_command(command, "RECAP export", os.environ.copy(), prepared_path=destination)

    def _request_recap(self, command):
        if not self._inference_running() or self.recap_directory is None or self.recap_pending_id:
            return
        from bimanual_vla.deployment.recap import atomic_json
        self.recap_pending_id = uuid.uuid4().hex
        atomic_json(pathlib.Path(self.recap_directory.name) / "request.json",
                    dict(session_id=self.recap_session_id, id=self.recap_pending_id, command=command))
        if self.inference_pause_button is not None:
            self.inference_pause_button.configure(state="disabled")
        status_text = {
            "pause": "Pausing inference and settling the arm...",
            "resume": "Resuming policy from a fresh observation...",
            "takeover": "Waiting for the controller to complete the handoff...",
        }.get(command, "Updating RECAP session...")
        self.recap_status_var.set(status_text)
        for button in self.recap_buttons.values():
            button.configure(state="disabled")

    def toggle_inference_pause(self):
        if self.inference_control_owner == "policy":
            self._request_recap("pause")
        elif self.inference_control_owner == "paused":
            self._request_recap("resume")

    def _on_recap_enabled(self):
        """Keep the launch-time RECAP switch explicit and explain its scope."""
        if not self.recap_enabled_var.get():
            self.recap_status_var.set("RECAP disabled")
            return
        if self._inference_running():
            self.recap_status_var.set(
                "RECAP was not enabled when inference started; stop and restart inference"
            )
            return
        if not self.quest_adb_serial_var.get().strip():
            self.recap_status_var.set("Connect VR and select an ADB serial before starting inference")
        else:
            self.recap_status_var.set("RECAP enabled; start inference to open the VR controller")

    def _set_recap_device_status(self, status: dict | None = None) -> None:
        status = status or {}
        headset = str(status.get("vr_connection") or "disconnected")
        tracking = status.get("controller_tracking") or {}
        left = str(tracking.get("left") or "unavailable")
        right = str(tracking.get("right") or "unavailable")
        if hasattr(self, "recap_vr_connection_var"):
            self.recap_vr_connection_var.set(f"Headset: {headset}")
            self.recap_left_controller_var.set(f"Left controller: {left}")
            self.recap_right_controller_var.set(f"Right controller: {right}")

    def _poll_recap(self):
        if not self._inference_running():
            self.inference_control_owner = None
            if self.inference_pause_button is not None:
                self.inference_pause_button.configure(text="Pause inference", state="disabled")
            if CollectorGUI._idle_quest_busy(self):
                self._poll_idle_quest()
                return
            # There is no deployment-owned stream while inference is idle.
            # Discovering an authorized headset must not depend on status.json.
            for button in getattr(self, "recap_buttons", {}).values():
                button.configure(state="disabled")
            selected = self.quest_adb_serial_var.get().strip()
            cached = getattr(self, "_recap_adb_status", None)
            if (cached is not None and cached[0] == selected
                    and time.monotonic() - cached[1] < 8):
                self._set_recap_device_status(cached[2])
            else:
                self._set_recap_device_status({
                    "vr_connection": "checking ADB",
                    "controller_tracking": {"left": "not monitored (inference idle)",
                                            "right": "not monitored (inference idle)"},
                })
            if (self.recap_enabled_var.get()
                    and not getattr(self, "_quest_scan_busy", False)
                    and time.monotonic() - getattr(self, "_recap_adb_scan_at", 0) >= 3):
                self._recap_adb_scan_at = time.monotonic()
                self._refresh_quest_devices()
            return
        if getattr(self, "recap_directory", None) is None:
            if self.inference_pause_button is not None:
                self.inference_pause_button.configure(state="disabled")
            self._set_recap_device_status({"vr_connection": "starting RECAP"})
            if self._inference_running() and self.recap_enabled_var.get():
                self.recap_status_var.set(
                    "RECAP controller is not running; restart inference with VR takeover recording enabled"
                )
            return
        try:
            status = json.loads((pathlib.Path(self.recap_directory.name) / "status.json").read_text())
        except (OSError, ValueError):
            self.inference_control_owner = "unknown"
            if self.inference_pause_button is not None:
                self.inference_pause_button.configure(state="disabled")
            self._set_recap_device_status({"vr_connection": "waiting for RECAP status"})
            return
        if status.get("session_id") != self.recap_session_id:
            self.inference_control_owner = "unknown"
            if self.inference_pause_button is not None:
                self.inference_pause_button.configure(state="disabled")
            return
        if time.time() - status.get("timestamp", 0) >= 2:
            status = {**status, "vr_connection": "RECAP status stale",
                      "controller_tracking": {"left": "unknown", "right": "unknown"}}
        self._set_recap_device_status(status)
        if status.get("request_id") == self.recap_pending_id:
            self.recap_pending_id = None
        status_fresh = time.time() - status.get("timestamp", 0) < 2
        active_session = (self._inference_running() and not self.inference_return_only
                          and not self.recap_pending_id and status_fresh
                          and not status.get("error") and not status.get("finished"))
        available = active_session and status.get("ready", False)
        control_available = active_session and status.get(
            "control_ready", status.get("ready", False)
        )
        owner = status.get("owner")
        self.inference_control_owner = owner
        if self.inference_pause_button is not None:
            pause_label = {
                "paused": "Resume inference",
                "human": "Policy paused for VR",
            }.get(owner, "Pause inference")
            pause_enabled = control_available and owner in ("policy", "paused")
            self.inference_pause_button.configure(
                text=pause_label, state="normal" if pause_enabled else "disabled"
            )
        if self.inference_next_button is not None:
            manual_mode = (not self.inference_async_enabled_var.get()
                           and not self.inference_auto_next_var.get())
            self.inference_next_button.configure(
                state="normal" if available and owner == "policy" and manual_mode else "disabled"
            )
        waiting_text = None
        if not status.get("ready", False) and not self.recap_pending_id:
            vr_status = status.get("vr_status") or "waiting for the first policy command"
            waiting_text = f"RECAP waiting: {vr_status}"
        recap_available = available and self.recap_enabled_var.get()
        for command, button in self.recap_buttons.items():
            if command == "takeover":
                enabled = (
                    recap_available
                    and bool(status.get("vr_available", True))
                    and owner in ("policy", "paused")
                )
            elif command == "resume":
                enabled = recap_available and (
                    owner == "paused"
                    or (owner == "human" and bool(status.get("vr_available", True)))
                )
            else:
                enabled = recap_available
            button.configure(state="normal" if enabled else "disabled")
        if not self.recap_pending_id:
            self.recap_status_var.set("RECAP disabled" if not self.recap_enabled_var.get() else (
                waiting_text or f"Owner: {owner} | Outcome: {status.get('outcome')} | "
                f"{status.get('error') or status.get('vr_status', '')}"
            ))

    def _finish_inference(self, return_code: int | None, requested: bool) -> None:
        if getattr(self, "preview_channel", None) is not None:
            self.preview_channel.close()
            self.preview_channel = None
            self.preview_seen.clear()
        if hasattr(self, "camera_wall") and self.app_mode == "inference":
            for slot in self.preview_labels:
                self._set_preview_message(slot, "Preview starts with inference")
        process = getattr(self, "inference_process", None)
        if process is not None and process.poll() is not None:
            from bimanual_vla.deployment.process_control import close_owned_process_group
            close_owned_process_group(process, grace_s=0.)
        restart_requested = self.inference_restart_requested
        return_after_stop = getattr(self, "inference_return_after_stop", False)
        self.inference_return_after_stop = False
        was_return_only = self.inference_return_only
        self.inference_return_only = False
        self.inference_process = None
        self.inference_process_thread = None
        self.inference_stop_requested = False
        self.inference_control_owner = None
        self.recap_pending_id = None
        if self.inference_pause_button is not None:
            self.inference_pause_button.configure(text="Pause inference", state="disabled")
        self.inference_restart_requested = False
        self.inference_pid_var.set("No inference process")
        if self.inference_manual_trigger_path is not None:
            try:
                self.inference_manual_trigger_path.unlink(missing_ok=True)
            except OSError:
                pass
            self.inference_manual_trigger_path = None
        if return_code == 0:
            self.inference_status_var.set("Inference idle")
        else:
            self.inference_status_var.set(f"Inference exited with code {return_code}")
        if was_return_only:
            self.inference_status_var.set("Returned to saved home" if return_code == 0 else "Return failed; see log")
        self._set_connection_config_enabled(True)
        self._update_mode_controls()
        if return_code == 0 and not was_return_only:
            CollectorGUI._label_stopped_recap(self)
        if return_code == 0 and return_after_stop:
            self.root.after(250, self.return_inference_to_initial)
        elif return_code == 0 and restart_requested:
            self.root.after(250, self.start_inference)
        elif return_code == 0 and getattr(self, "_idle_quest_wanted", False):
            CollectorGUI._resume_idle_quest(self)
        elif return_code != 0:
            if getattr(self, "_idle_quest_wanted", False):
                self.recap_status_var.set("Inference failed; idle VR not reconnected — click Connect VR")
            self._idle_quest_wanted = False

    def _label_stopped_recap(self):
        directory = getattr(self, "recap_directory", None)
        if directory is None:
            return
        try:
            status = json.loads((pathlib.Path(directory.name) / "status.json").read_text())
        except (OSError, ValueError):
            return
        if (status.get("session_id") != self.recap_session_id or not status.get("finished")
                or not status.get("label_requested") or status.get("error")):
            return
        from bimanual_vla.collection.recap_gui import choose_rollout_outcome
        try:
            outcome = choose_rollout_outcome(self.root, status.get("recording") or "",
                                              show_error=messagebox.showerror)
        except (OSError, ValueError) as exc:
            self.recap_status_var.set(f"Cannot label stopped rollout: {exc}")
            messagebox.showerror("Cannot label stopped rollout", str(exc))
            return
        if outcome:
            self.recap_status_var.set(f"Rollout saved: {outcome}")

    def _finish_can_activation(
        self,
        success: bool,
        payload: dict[str, dict[str, object]] | str,
    ) -> None:
        self.can_activation_thread = None
        self._set_connection_config_enabled(True)
        self.connect_button.configure(state="normal")
        if self.inference_connect_button is not None:
            self.inference_connect_button.configure(state="normal")
        self.activate_can_button.configure(state="normal")
        if self.inference_activate_can_button is not None:
            self.inference_activate_can_button.configure(state="normal")
        self._update_mode_controls()
        if success:
            CollectorGUI._resume_idle_quest(self)
        else:
            CollectorGUI._abandon_idle_quest(self, "CAN activation failed")
        if success:
            assert isinstance(payload, dict)
            summary = ", ".join(f"{name}=UP" for name in payload)
            detail = ", ".join(
                f"{name}=UP/{status['bitrate']} ({status['bus_info']})"
                for name, status in payload.items()
            )
            self.status_var.set(f"CAN ready: {summary}")
            messagebox.showinfo("CAN activated", detail)
            return
        message = str(payload)
        self.status_var.set(f"CAN activation failed: {message}")
        messagebox.showerror("CAN activation failed", message)

    def _refresh_quest_devices(self):
        if self._quest_scan_busy:
            return
        self._quest_scan_busy = True
        for button in (getattr(self, "quest_refresh_button", None),
                       getattr(self, "inference_vr_connect_button", None)):
            if button is not None:
                button.configure(state='disabled')
        self.quest_device_status_var.set('Scanning ADB devices...')
        def worker():
            from bimanual_vla.collection.quest.devices import discover_devices
            try:
                self.messages.put(('quest_devices', discover_devices(), None))
            except Exception as exc:
                self.messages.put(('quest_devices', [], str(exc)))
        threading.Thread(target=worker, name='quest-device-scan', daemon=True).start()

    def _finish_quest_devices(self, devices, error):
        from bimanual_vla.collection.quest.devices import select_serial
        self._quest_scan_busy = False
        # Cache the actual ADB result for the idle RECAP panel. Controller
        # tracking is only monitored by the deployment process during inference.
        requested = self.quest_adb_serial_var.get().strip()
        matched = next((d for d in devices if d.serial == requested), None)
        if not requested:
            ready = [d for d in devices if d.state == "device"]
            matched = ready[0] if len(ready) == 1 else None
        connection = ("scan failed" if error else
                      "connected (ADB)" if matched is not None and matched.state == "device" else
                      matched.state if matched is not None else "disconnected")
        self._recap_adb_status = (matched.serial if matched else requested, time.monotonic(), {
            "vr_connection": connection,
            "controller_tracking": {"left": "not monitored (inference idle)",
                                    "right": "not monitored (inference idle)"},
        })
        for button in (getattr(self, "quest_refresh_button", None),
                       getattr(self, "inference_vr_connect_button", None)):
            if button is not None:
                button.configure(state='normal')
        serials = tuple(d.serial for d in devices)
        for entry in getattr(self, "_quest_serial_entries", ()):
            entry.configure(values=serials)
        if error:
            self.quest_device_status_var.set(error)
            return
        try:
            # Read the field now, not when scanning began: preserve user edits.
            serial = getattr(self, "device_pending", {}).get("ADB serial", self.quest_adb_serial_var)
            selected = select_serial(devices, serial.get())
            if (serial.get() == self.quest_adb_serial_var.get() and self.piper is None
                    and not self._inference_running() and not self._replay_running()
                    and not CollectorGUI._idle_quest_busy(self)):
                self.quest_adb_serial_var.set(selected)
            device = next(d for d in devices if d.serial == selected)
            self.quest_device_status_var.set(f'Device: {device.model or "ADB device"} · {selected}')
        except RuntimeError as exc:
            self.quest_device_status_var.set(str(exc))

    def _connect_quest(self):
        """Toggle idle teleoperation; inference owns VR while it is running."""
        if CollectorGUI._rua_active(self):
            return
        if self._inference_running():
            self.quest_device_status_var.set("Inference owns the VR connection")
            return
        if CollectorGUI._idle_quest_busy(self):
            self._idle_quest_wanted = False
            self._stop_idle_quest()
            return
        if getattr(self, "_device_dirty", False):
            self.open_device_settings()
            return
        self._idle_quest_wanted = True
        self.recap_enabled_var.set(True)
        self._start_idle_quest()
        if not CollectorGUI._idle_quest_busy(self):
            # A click that cannot connect now must not reconnect later by itself.
            self._idle_quest_wanted = False

    def _idle_quest_busy(self):
        return (getattr(self, "_idle_quest", None) is not None
                or getattr(self, "_idle_quest_connecting", False))

    def _idle_quest_engaged(self):
        """True while Y/B is held and idle VR, not the panel, commands an arm."""
        session = getattr(self, "_idle_quest", None)
        if session is None:
            return False
        try:
            return bool(session.engaged())
        except Exception:
            return True  # unknown clutch state: fail safe, treat VR as the owner

    def _idle_quest_locks_panel(self):
        """Connecting, Y/B held or a release fault: panel hardware actions stay locked."""
        return (bool(getattr(self, "_idle_quest_connecting", False))
                or bool(getattr(self, "_idle_quest_fault", None))
                or CollectorGUI._idle_quest_engaged(self))

    def _idle_quest_release_refusal(self):
        """Close standby idle VR before another hardware owner, keeping the reconnect wish.

        Returns None once no idle VR writer owns the arms. Otherwise returns
        (reason, already_reported): refused while connecting or while Y/B is
        held, or the writer failed to stop (already shown by _stop_idle_quest).
        """
        if not CollectorGUI._idle_quest_busy(self):
            return None
        if getattr(self, "_idle_quest_connecting", False):
            return "Wait for the VR connection to finish first.", False
        if CollectorGUI._idle_quest_engaged(self):
            return "Release Y/B first: VR is currently moving the arm.", False
        wanted = getattr(self, "_idle_quest_wanted", False)
        if not self._stop_idle_quest():
            return "Idle VR could not release the arms.", True
        self._idle_quest_wanted = wanted
        if wanted:
            self.recap_status_var.set("Idle VR paused for a panel action; reconnects when it finishes")
        return None

    def _release_idle_quest_for(self, title):
        """Dialog form of _idle_quest_release_refusal; True once the arms are free."""
        refusal = CollectorGUI._idle_quest_release_refusal(self)
        if refusal is None:
            return True
        reason, reported = refusal
        if not reported:
            messagebox.showwarning(title, reason)
        return False

    def _resume_idle_quest(self):
        """Reconnect idle VR once a panel action has freed the hardware, if still wanted."""
        if getattr(self, "_idle_quest_wanted", False):
            self.root.after(250, self._start_idle_quest)

    def _hold_idle_quest_for_dialog(self, dialog):
        """Keep idle VR released while a hardware dialog is open; resume once the last one closes."""
        holds = getattr(self, "_idle_quest_holds", None)
        if holds is None:
            holds = self._idle_quest_holds = set()
        holds.add(dialog)

        def on_destroy(event):
            # <Destroy> also fires for every child widget of the Toplevel.
            if event.widget is not dialog:
                return
            holds.discard(dialog)
            if not holds:
                CollectorGUI._resume_idle_quest(self)

        dialog.bind("<Destroy>", on_destroy, add="+")

    def _abandon_idle_quest(self, why):
        """A panel action did not finish normally: drop the reconnect wish and say so."""
        if getattr(self, "_idle_quest_wanted", False):
            self._idle_quest_wanted = False
            self.recap_status_var.set(f"{why}; idle VR not reconnected — click Connect VR")

    def _replay_activity_changed(self, active):
        self._set_connection_config_enabled(not active and self.piper is None)
        if active:
            return
        # Only a fully completed replay hands the arms back to idle VR; a manual
        # stop or any failure leaves VR disconnected until Connect VR is clicked.
        dialog = getattr(self, "replay_dialog", None)
        if getattr(dialog, "outcome", None) == "completed":
            CollectorGUI._resume_idle_quest(self)
        else:
            CollectorGUI._abandon_idle_quest(self, "Replay did not complete")
        self._update_mode_controls()

    def _start_idle_quest(self):
        if (not self._idle_quest_wanted or self._inference_running()
                or CollectorGUI._idle_quest_busy(self)):
            return
        if self.app_mode != "inference":
            self._idle_quest_wanted = False
            return
        if (self.piper is not None or self.recording or self._replay_running()
                or self._can_activation_running() or getattr(self, "_idle_quest_holds", None)):
            # Keep the wish: the owner that took the hardware resumes idle VR when done.
            self.recap_status_var.set("Idle VR waiting: another hardware owner is active")
            return
        from bimanual_vla.deployment.idle_quest import IdleQuestSession
        self._idle_quest = IdleQuestSession(
            arms=arm_role_request(self.arm_mode, self.arm_side, single=self.can_var.get().strip(),
                                  left=self.left_can_var.get().strip(), right=self.right_can_var.get().strip()),
            cameras=camera_role_request(self.arm_mode, self.arm_side, overhead=self.high_var.get().strip(),
                                        wrist=self.wrist_var.get().strip(),
                                        left_wrist=self.left_wrist_var.get().strip(),
                                        right_wrist=self.right_wrist_var.get().strip()),
            arm_mode=self.arm_mode, arm_side=self.arm_side,
            model_dir=self.quest_model_dir_var.get().strip(), serial=self.quest_adb_serial_var.get().strip(),
            resolver=self.rlsok_resolver_var.get().strip(),
            mit_mode=bool(self.inference_mit_mode_var.get()))
        self._idle_quest_connecting = True
        self._idle_quest_fault = None
        self.recap_status_var.set("Connecting idle VR; release Y/B and A")
        self._set_connection_config_enabled(False)
        session = self._idle_quest
        def worker():
            error = None
            try:
                session.start()
            except Exception as exc:
                error = str(exc)
            self.messages.put(("idle_quest_connected", error))
        threading.Thread(target=worker, name="idle-quest-connect", daemon=True).start()

    def _finish_idle_quest(self, error):
        self._idle_quest_connecting = False
        if error is not None:
            self._idle_quest_wanted = False
            self._stop_idle_quest()
            self.recap_status_var.set(f"Idle VR connection failed: {error}")
            return
        self.quest_adb_serial_var.set(self._idle_quest.controller.reader.serial)
        self.quest_device_status_var.set("VR connected for idle teleoperation")
        self.recap_status_var.set("Idle VR ready: hold Y/B to move; press A for saved home")
        self._update_mode_controls()

    def _stop_idle_quest(self):
        if self._idle_quest_connecting:
            messagebox.showwarning("VR connecting", "Wait for the VR connection to finish before changing control ownership.")
            return False
        try:
            if self._idle_quest is not None:
                self._idle_quest.close()
        except Exception as exc:
            self._idle_quest_fault = str(exc)
            self._idle_quest_wanted = False
            self.recap_status_var.set(f"Cannot release idle VR: {exc}")
            messagebox.showerror("VR still owns hardware", str(exc))
            return False
        self._idle_quest = None
        self._idle_quest_fault = None
        self._idle_quest_engaged_shown = None
        self._set_recap_device_status()
        self.recap_status_var.set("Idle VR disconnected")
        self._set_connection_config_enabled(True)
        return True

    def _poll_idle_quest(self):
        for button in self.recap_buttons.values():
            button.configure(state="disabled")
        if self._idle_quest_connecting:
            self._set_recap_device_status({"vr_connection": "connecting idle VR"})
            return
        if self._idle_quest_fault:
            self._set_recap_device_status({"vr_connection": "idle VR fault; disconnect required"})
            return
        try:
            session = self._idle_quest
            session.controller.check()
            self._set_recap_device_status(session.connection_status())
            engaged = CollectorGUI._idle_quest_engaged(self)
            if engaged != getattr(self, "_idle_quest_engaged_shown", None):
                # Y/B pressed or released: lock or unlock the panel accordingly.
                self._idle_quest_engaged_shown = engaged
                self._set_connection_config_enabled(True)
                self._update_mode_controls()
            if engaged:
                self.recap_status_var.set(f"Idle VR: {session.controller.status}")
            else:
                self.recap_status_var.set(
                    f"Idle VR standby: panel available; hold Y/B to take over · {session.controller.status}")
            while True:
                try:
                    action = session.controller.ui_actions.get_nowait()
                except queue.Empty:
                    break
                if action == "return_saved_home":
                    self.return_inference_to_initial()
                    break
        except Exception as exc:
            self._idle_quest_wanted = False
            self._stop_idle_quest()
            self.recap_status_var.set(f"Idle VR stopped: {exc}")

    def toggle_connection(self):
        if CollectorGUI._rua_active(self):
            return
        if getattr(self, "_device_dirty", False):
            self.open_device_settings()
            messagebox.showwarning("Unsaved devices", "Apply or reset device changes first.")
            return
        if self._replay_running():
            messagebox.showwarning("Replay active", "Stop hardware replay before changing devices.")
            return
        if self._can_activation_running():
            messagebox.showwarning("CAN activation", "Wait for CAN activation to finish")
            return
        if self.piper is not None:
            self.disconnect()
            return
        try:
            fps = int(self.fps_var.get())
            camera_fps = int(self.camera_fps_var.get())
            if fps <= 0:
                raise ValueError("Collection rate must be positive")
            if camera_fps <= 0:
                raise ValueError("Camera source rate must be positive")
            if fps > camera_fps:
                raise ValueError("Collection rate cannot exceed camera source rate")
            self.capture_fps = fps
            self.camera_fps = camera_fps
            # After input validation: standby idle VR hands over the arms/cameras.
            # It reconnects on disconnect(); a failed connect drops the wish below.
            if not CollectorGUI._release_idle_quest_for(self, "VR active"):
                return
            self.status_var.set("Connecting devices...")
            self.activate_can_button.configure(state="disabled")
            self.root.update_idletasks()
            self.session = CollectionSession(
                CollectionConfig(
                    can_name=self.can_var.get().strip(),
                    cam_high_device=self.high_var.get().strip(),
                    cam_wrist_device=self.wrist_var.get().strip(),
                    capture_fps=fps,
                    camera_fps=camera_fps,
                    output_dir=self.out_dir,
                    schema=self.schema,
                    record_both=self.schema_var.get() == "both",
                    arm_mode=self.arm_mode,
                    arm_side=self.arm_side,
                    left_can_name=self.left_can_var.get().strip(),
                    right_can_name=self.right_can_var.get().strip(),
                    cam_left_wrist_device=self.left_wrist_var.get().strip(),
                    cam_right_wrist_device=self.right_wrist_var.get().strip(),
                    rlsok_resolver=self.rlsok_resolver_var.get().strip(),
                    control_source=self.collection_control_source_var.get(),
                    quest_model_dir=self.quest_model_dir_var.get().strip(),
                    quest_adb_serial=self.quest_adb_serial_var.get().strip(),
                )
            )
            checks = self.session.connect()
            self.piper = self.session.piper
            self.cameras = self.session.cameras
            self.episode_index = self.session.episode_index
            with self.data_lock:
                self.latest_images = {}
                self.latest_qpos = None
                self.latest_state = None
            self.capture_stop = threading.Event()
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            for key, info in checks.items():
                video_device = str(info.get("video_device") or info.get("configured_device") or "?")
                slot = self.preview_key_to_slot.get(key)
                if slot is not None:
                    self.preview_title_labels[slot].configure(
                        text=f"{self._camera_role_title(key)}\n{video_device}"
                    )
            checked = " · RLSOK UNCHANGED (saved setup)" if self.session.device_resolution is not None else ""
            self.status_var.set(f"Ready: next episode {self.episode_index:04d}{checked}")
            self._set_connection_config_enabled(False)
            self.connect_button.configure(text="Disconnect devices")
            self.activate_can_button.configure(state="disabled")
            self._update_start_button()
        except Exception as exc:
            prefix = "Device check rejected" if isinstance(exc, DeviceCheckRejected) else "Connection failed"
            self.status_var.set(f"{prefix}: {exc}")
            self._cleanup_devices()
            self._set_connection_config_enabled(True)
            self.activate_can_button.configure(state="normal")
            CollectorGUI._abandon_idle_quest(self, "Device connection failed")
            if isinstance(exc, DeviceCheckRejected):
                messagebox.showerror(
                    "Device check rejected",
                    f"{exc}\nOpen Device settings to review the mapping.",
                )
            else:
                messagebox.showerror("Connection failed", str(exc))

    def _handle_space_key(self, event: tk.Event) -> str | None:
        """Capture Space before focused selector/button class bindings."""
        if event.widget.winfo_toplevel()._w != self.root._w:
            return None
        widget_class = str(event.widget.winfo_class())
        if widget_class in {
            "Entry",
            "TEntry",
            "Text",
            "Spinbox",
            "TSpinbox",
        }:
            # Preserve spaces inside any explicitly editable field.
            return None
        self._space_pressed = True
        return "break"

    def _run_space_action(self) -> None:
        self._space_action_pending = False
        if self.recording:
            self.stop_episode()
        elif self.session is not None and self.session.state is SessionState.READY:
            self.start_episode()
        elif self.session is None:
            self.status_var.set("Press Space after connecting devices to start an episode")
        else:
            self.status_var.set(
                f"Cannot start an episode while session is {self.session.state.value}"
            )

    def _handle_space_release(self, event: tk.Event) -> str | None:
        if event.widget.winfo_toplevel()._w != self.root._w:
            return None
        if str(event.widget.winfo_class()) in {
            "Entry",
            "TEntry",
            "Text",
            "Spinbox",
            "TSpinbox",
        }:
            return None
        pressed = self._space_pressed
        self._space_pressed = False
        if pressed and not self._space_action_pending:
            self._space_action_pending = True
            self.root.after_idle(self._run_space_action)
        return "break"

    def _install_space_shortcut(self) -> None:
        """Run the collection shortcut before focused widget class bindings."""
        shortcut_tag = "CollectorSpaceShortcut"
        self.root.bind_class(shortcut_tag, "<KeyPress-space>", self._handle_space_key)
        self.root.bind_class(shortcut_tag, "<KeyPress-KP_Space>", self._handle_space_key)
        self.root.bind_class(shortcut_tag, "<KeyRelease-space>", self._handle_space_release)
        self.root.bind_class(shortcut_tag, "<KeyRelease-KP_Space>", self._handle_space_release)

        def add_tag(widget: tk.Misc) -> None:
            tags = widget.bindtags()
            if shortcut_tag not in tags:
                widget.bindtags((shortcut_tag, *tags))
            for child in widget.winfo_children():
                add_tag(child)

        add_tag(self.root)
        self.root.bind_class(
            "TButton",
            "<ButtonRelease-1>",
            self._clear_main_button_focus,
            add="+",
        )
        self.root.bind_class(
            "TCheckbutton",
            "<ButtonRelease-1>",
            self._clear_main_button_focus,
            add="+",
        )

    def _clear_main_button_focus(self, event: tk.Event) -> None:
        """Remove mouse focus rings without stealing focus from dialogs."""
        # Handle case where event.widget might be a string instead of a widget object
        try:
            widget = event.widget if not isinstance(event.widget, str) else self.root.nametowidget(event.widget)
            if widget.winfo_toplevel()._w != self.root._w:
                return
        except (AttributeError, KeyError, tk.TclError):
            return

        def clear_if_main_still_focused() -> None:
            focused = self.root.focus_get()
            if focused is None or focused.winfo_toplevel()._w == self.root._w:
                self.root.focus_set()

        self.root.after_idle(clear_if_main_still_focused)

    def start_episode(self):
        if getattr(self, '_pending_collection_reset', None) is not None:
            self.status_var.set('Save the current episode and finish resetting first')
            return
        if self._replay_running():
            messagebox.showwarning("Cannot collect", "Stop hardware replay before starting an episode.")
            return
        if self.session is None or self.recording:
            return
        with self.data_lock:
            qpos = None if self.latest_qpos is None else self.latest_qpos.copy()
        if qpos is None:
            messagebox.showwarning(
                "Cannot start collection",
                "No robot state feedback received yet; wait a few seconds and try again.",
            )
            return
        task_name = self.task_var.get().strip()
        instruction = self.instruction_var.get().strip() or task_name.replace("_", " ")
        try:
            with self.data_lock:
                label = self.session.start_episode(task_name, instruction)
                self.recording = True
        except Exception as exc:
            messagebox.showerror("Cannot start episode", str(exc))
            return
        self.task_var.set(label.task_name)
        self.instruction_var.set(label.instruction)
        self._update_task_summary()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.dataset_name_entry.configure(state="disabled")
        self.edit_dataset_button.configure(state="disabled")
        self.swap_camera_button.configure(state="disabled")
        self.status_var.set(f"Recording episode {self.episode_index:04d}")
        self.progress_var.set("Frames: 0")
        self._update_dataset_action_buttons()

    def _quest_emergency_stop(self):
        self._pending_collection_reset = None
        if self.session is not None and self.session.quest_controller is not None:
            try:
                self.session.quest_controller.emergency_stop()
            except Exception as exc:
                logging.exception("VR emergency stop failed")
                self.status_var.set(f"VR EMERGENCY STOP FAILED: {exc}; use the hardware stop")
                return
            self.status_var.set("VR emergency stop requested; reconnect required")

    def _request_collection_reset(self, source):
        if self.session is None or self.session.quest_controller is None:
            return
        if self._replay_running() or self._inference_running():
            self.status_var.set('Stop replay and inference before returning home')
            return
        controller = self.session.quest_controller
        if controller.resetting:
            return
        try:
            joints = None
            if source == 'saved':
                if not return_pose_matches_inference_config(RETURN_POSE_PATH,
                        arm_mode=self.arm_mode, arm_side=self.arm_side, can=self.can_var.get(),
                        left_can=self.left_can_var.get(), right_can=self.right_can_var.get()):
                    raise ValueError('No saved home matches the current arms and CAN bindings; save a home pose in Settings')
                saved = json.loads(RETURN_POSE_PATH.read_text())
                q = np.asarray(saved['qpos'], dtype=float)
                joints = {s: q[i*7:i*7+6].copy() for i,s in enumerate(controller.clutches)}
            # The tuple distinguishes the initial-pose request (None) from no request.
            self._pending_collection_reset = (joints,)
            if self.recording:
                self.stop_episode()
                self.status_var.set('Recording stopped; save or discard this episode before returning home')
            elif self.session.state is SessionState.REVIEW:
                self.status_var.set('Save or discard this episode before returning home')
            else:
                self._execute_pending_collection_reset()
        except Exception as exc:
            self._pending_collection_reset = None
            self.status_var.set(f'Cannot return home: {exc}')

    def _execute_pending_collection_reset(self):
        pending = self._pending_collection_reset
        if pending is None or self.session is None or self.session.state is not SessionState.READY:
            return
        self._pending_collection_reset = None
        try:
            self.session.request_quest_reset(pending[0])
            self._update_start_button()
            self.status_var.set('Returning home; gripper target unchanged. Release Y/B before re-engaging.')
        except Exception as exc:
            self.status_var.set(f'Cannot return home: {exc}')

    def _save_collection_reset_pose(self):
        if self.session is None or self.session.quest_controller is None:
            return
        controller = self.session.quest_controller
        if (self.session.state is not SessionState.READY or controller.resetting
                or any(c.active for c in controller.clutches.values())):
            self.status_var.set('Finish and save this episode, then release Y/B before saving a home pose')
            return
        try:
            from bimanual_vla.deployment.recap import atomic_json
            measured = controller.snapshot_feedback()
            qpos = np.concatenate([np.r_[q[:6].astype(float), float(q[6])*.07] for q in measured.values()])
            RETURN_POSE_PATH.parent.mkdir(parents=True, exist_ok=True)
            if RETURN_POSE_PATH.exists():
                backup = RETURN_POSE_PATH.with_name(f"return_pose.before_save_{uuid.uuid4().hex}.json")
                shutil.copy2(RETURN_POSE_PATH, backup)
            atomic_json(RETURN_POSE_PATH, dict(qpos=qpos.tolist(), arm_mode=self.arm_mode,
                arm_side=self.arm_side, can=self.can_var.get(), left_can=self.left_can_var.get(),
                right_can=self.right_can_var.get(), safe_to_return=False))
            self.status_var.set('Saved home pose to return_pose.json')
        except Exception as exc:
            self.status_var.set(f'Could not save home pose: {exc}')

    def _poll_quest_actions(self):
        controller = self.session.quest_controller if self.session is not None else None
        available = controller is not None and controller.error is None and not controller.resetting
        self.quest_reset_button.configure(state='normal' if available else 'disabled')
        self.quest_save_pose_button.configure(state='normal' if available and not self.recording else 'disabled')
        if controller is None:
            self._pending_collection_reset = None
            return
        while True:
            try:
                action = controller.ui_actions.get_nowait()
            except queue.Empty:
                break
            if action == 'toggle_record' and not controller.resetting:
                if self.recording:
                    self.stop_episode()
                elif self.session.state is SessionState.READY:
                    self.start_episode()
                else:
                    self.status_var.set('Review this episode: save as success/failure or discard')
            elif action == 'reset_initial':
                self._request_collection_reset('initial')
            elif action == 'reset_done':
                self.status_var.set('Return complete; release Y/B before re-engaging')
                self._update_start_button()
        self._execute_pending_collection_reset()

    def _update_quest_input(self):
        """Read only the existing thread-safe snapshot; no ADB or CAN I/O."""
        controller = self.session.quest_controller if self.session is not None else None
        sample = None
        status = "VR collection disconnected"
        if controller is not None:
            reader = controller.reader
            try:
                sample = reader.snapshot()
                status = f"No fresh data (timeout {reader.max_age_s * 1000:.0f} ms)"
            except RuntimeError as exc:
                status = f"VR input error: {exc}"
        if sample is not None:
            age = max(0., time.monotonic() - sample.received_monotonic)
            status = f"Receiving | age {age * 1000:.0f} ms"
        self.quest_input_status_var.set(status)
        for side, label, hand, keys in (("left", "Left", "l", ("X", "Y")),
                                        ("right", "Right", "r", ("A", "B"))):
            if sample is None:
                text = f"{label}: tracking -- | buttons -- | trigger --"
            else:
                tracking = "OK" if hand in sample.poses else "LOST"
                buttons = "  ".join(
                    f"{key}:{'DOWN' if sample.buttons[key] else 'up'}"
                    if key in sample.buttons else f"{key}:--" for key in keys)
                trigger = sample.buttons.get(side + "Trig")
                value = f"{trigger[0]:.3f}" if trigger else "--"
                text = f"{label}: {tracking} | {buttons} | trigger {value}"
            self.quest_hand_vars[side].set(text)

    def _capture_loop(self):
        assert self.capture_stop is not None
        fps = self.capture_fps
        dt = 1.0 / fps
        try:
            while not self.capture_stop.is_set():
                t0 = time.monotonic()
                with self.data_lock:
                    if self.session is None:
                        return
                    sample = self.session.capture_once()
                    state = np.asarray(sample.state).copy()
                    qpos = np.asarray(sample.joint_qpos).copy()
                    self.latest_images = {
                        key: np.asarray(value).copy() for key, value in sample.images.items()
                    }
                    self.latest_state = state
                    self.latest_qpos = qpos
                    is_recording = self.recording
                    count = self.session.frame_count if is_recording else 0
                if is_recording:
                    self.messages.put(("progress", count))
                if self.session is not None and self.session.quest_controller is not None:
                    self.messages.put(("quest_status", self.session.quest_controller.status))
                camera_paced = (fps == self.camera_fps and self.session is not None
                                and hasattr(self.session.cameras, "read_next"))
                delay = 0 if camera_paced else dt - (time.monotonic() - t0)
                if delay > 0:
                    time.sleep(delay)
        except Exception as exc:
            self.messages.put(("error", str(exc)))

    def stop_episode(self):
        if not self.recording:
            return
        with self.data_lock:
            self.session.stop_episode()
            self.recording = False
        self.stop_button.configure(state="disabled")
        self.status_var.set("Stopping and preparing to save the current episode...")
        self.root.after(100, self._finish_stop)

    def _finish_stop(self):
        self._update_start_button()
        self._update_dataset_action_buttons()
        self.dataset_name_entry.configure(state="readonly")
        self.edit_dataset_button.configure(state="normal")
        self.swap_camera_button.configure(state="normal")
        if self.session is None or self.session.frame_count == 0:
            if self.session is not None and self.session.state is SessionState.REVIEW:
                self.session.discard_episode()
            self.status_var.set("Episode is empty; nothing was saved")
            return
        self._ask_label_and_save()

    def _ask_label_and_save(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("Label current episode")
        dialog.transient(self.root)
        dialog.grab_set()
        ttk.Label(
            dialog,
            text=f"Episode {self.episode_index:04d} | {self.session.frame_count} frames",
        ).pack(padx=20, pady=15)
        buttons = ttk.Frame(dialog)
        buttons.pack(pady=(0, 15))

        def finish(choice):
            if choice == "discard":
                self.session.discard_episode()
                dialog.destroy()
                self.status_var.set("Current episode discarded")
                self._update_start_button()
                return
            instruction = self.instruction_var.get().strip() or self.task_var.get().replace("_", " ")
            try:
                path, stats = self.session.save_episode(
                    success=(choice == "success"),
                    task_name=self.task_var.get().strip(),
                    instruction=instruction,
                )
            except Exception as exc:
                messagebox.showerror("Episode validation failed", str(exc), parent=dialog)
                return
            self.episode_index = self.session.episode_index
            dialog.destroy()
            self.status_var.set(f"Saved {path.name} ({stats.actual_fps:.1f} FPS)")
            self.refresh_files()
            self._update_start_button()

        ttk.Button(buttons, text="Save as success", command=lambda: finish("success")).pack(
            side="left", padx=5
        )
        ttk.Button(buttons, text="Save as failure", command=lambda: finish("failure")).pack(
            side="left", padx=5
        )
        ttk.Button(buttons, text="Discard", command=lambda: finish("discard")).pack(
            side="left", padx=5
        )

    def _update_telemetry(self, state: np.ndarray | None) -> None:
        rows = format_arm_state_rows(
            state,
            schema=self.schema,
            arm_mode=self.arm_mode,
            arm_side=self.arm_side,
        )
        visible_sides = set()
        for side, values in rows:
            visible_sides.add(side)
            self.arm_state_vars[side].set("  ".join(f"{value:+.4f}" for value in values))
        for side in self.arm_state_vars:
            if side not in visible_sides:
                self.arm_state_vars[side].set("Waiting for data")

    def _poll_inference_preview(self):
        from .preview_channel import receive

        images = receive(self.preview_channel)
        now = time.monotonic()
        for key in images:
            slot = self.preview_key_to_slot.get(key)
            if slot is not None:
                self.preview_seen[slot] = now
        if images:
            self._show_preview(images)
        for slot in set(self.preview_key_to_slot.values()):
            if slot not in self.preview_seen:
                if now - self.preview_started > 8:
                    self._set_preview_message(slot, "No preview frames received")
                    self.preview_seen[slot] = None
                continue
            seen = self.preview_seen[slot]
            if seen is not None and now - seen > 2:
                self._set_preview_message(slot, "Signal lost")
                self.preview_seen[slot] = None

    def _poll_messages(self):
        if getattr(self, "preview_channel", None) is not None:
            self._poll_inference_preview()

        self._poll_recap()
        self._poll_quest_actions()
        self._update_quest_input()
        with self.data_lock:
            preview = {key: value.copy() for key, value in self.latest_images.items()}
            state = None if self.latest_state is None else self.latest_state.copy()
            is_recording = self.recording
        if preview and getattr(self, "preview_channel", None) is None:
            self._show_preview(preview)
        self._update_telemetry(state)
        if self.piper is not None and not is_recording:
            self._update_start_button()

        try:
            while True:
                kind, *payload = self.messages.get_nowait()
                if kind == "progress":
                    self.progress_var.set(f"Recorded frames: {payload[0]}")
                elif kind == "quest_status":
                    self.quest_status_var.set(payload[0])
                elif kind == "quest_devices":
                    self._finish_quest_devices(payload[0], payload[1])
                elif kind == "idle_quest_connected":
                    self._finish_idle_quest(payload[0])
                elif kind == "error":
                    self.status_var.set(f"Collection error: {payload[0]}")
                    if self.recording:
                        self.stop_episode()
                    messagebox.showerror("Collection error", payload[0])
                elif kind == "can_activation_done":
                    self._finish_can_activation(True, payload[0])
                elif kind == "can_activation_error":
                    self._finish_can_activation(False, payload[0])
                elif kind == "can_recovery_done":
                    self._can_recovery_busy = False
                    statuses = payload[0]
                    self.status_var.set(
                        "CAN hot-plug recovery complete: "
                        + ", ".join(f"{name}=UP" for name in statuses)
                    )
                elif kind == "can_recovery_error":
                    self._can_recovery_busy = False
                    message = str(payload[0])
                    if message != self._can_recovery_last_error:
                        self._can_recovery_last_error = message
                        self.status_var.set(f"CAN hot-plug recovery pending: {message}")
                elif kind == "dataset_log":
                    line = payload[0]
                    self._append_dataset_log(line)
                    if line.startswith("PREPARED_LEROBOT_PATH="):
                        prepared = line.split("=", 1)[1]
                        self.prepared_lerobot_path = prepared
                        self.status_var.set(f"Prepared LeRobot dataset: {prepared}")
                elif kind == "dataset_done":
                    self._finish_dataset_task(
                        payload[0],
                        int(payload[1]),
                        payload[2],
                    )
                elif kind == "inference_log":
                    self._append_inference_log(str(payload[0]))
                elif kind == "inference_done":
                    self._append_inference_log(
                        f"[bridge exited with code {payload[0]}]"
                    )
                    self._finish_inference(int(payload[0]), bool(payload[1]))
        except queue.Empty:
            pass
        self._update_dataset_action_buttons()
        self._update_mode_controls()
        self.root.after(100, self._poll_messages)

    def _show_preview(self, images: dict[str, np.ndarray]):
        if Image is not None and ImageTk is not None:
            for key, frame in images.items():
                slot = self.preview_key_to_slot.get(key)
                label = None if slot is None else self.preview_labels.get(slot)
                if label is None:
                    continue
                source_aspect = CAMERA_PREVIEW_ASPECT
                if getattr(self, "preview_channel", None) is not None:
                    source_aspect = frame.shape[1] / frame.shape[0]
                elif self.cameras is not None:
                    source_aspects = getattr(self.cameras, "source_aspects", {})
                    source_aspect = source_aspects.get(key, source_aspect)
                    if getattr(self.cameras, "resize_mode", "pad") == "stretch":
                        source_aspect = 1.0
                target_w = max(1, label.winfo_width())
                target_h = max(1, label.winfo_height())
                rgb = letterbox_preview_frame(
                    frame,
                    target_hw=(target_h, target_w),
                    source_aspect=source_aspect,
                    resize_mode=getattr(self.cameras, "resize_mode", "pad"),
                )
                if rgb is None:
                    continue
                image = Image.fromarray(rgb, mode="RGB")
                photo = ImageTk.PhotoImage(image=image)
                label.coords(self.preview_image_items[slot], 0, 0)
                label.itemconfigure(self.preview_image_items[slot], image=photo)
                label.itemconfigure(self.preview_text_items[slot], state="hidden")
                self.preview_photos[slot] = photo
            return

        # Minimal-install fallback.  The normal project environment includes
        # Pillow, so this path is only used when Tk cannot embed PhotoImage.
        for key, frame in images.items():
            slot = self.preview_key_to_slot.get(key)
            if slot is None:
                continue
            source_aspect = CAMERA_PREVIEW_ASPECT
            if self.cameras is not None:
                source_aspects = getattr(self.cameras, "source_aspects", {})
                source_aspect = source_aspects.get(key, source_aspect)
                if getattr(self.cameras, "resize_mode", "pad") == "stretch":
                    source_aspect = 1.0
            label = self.preview_labels.get(slot)
            target_w = max(1, 640 if label is None else label.winfo_width())
            target_h = max(1, 360 if label is None else label.winfo_height())
            rgb = letterbox_preview_frame(
                frame,
                target_hw=(target_h, target_w),
                source_aspect=source_aspect,
                resize_mode=getattr(self.cameras, "resize_mode", "pad"),
            )
            if rgb is None:
                continue
            image = cv2.cvtColor(rgb.astype(np.uint8, copy=False), cv2.COLOR_RGB2BGR)
            title = key.replace("_", " ")
            cv2.putText(
                image,
                title,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(title, image)
        cv2.waitKey(1)

    def delete_selected_episodes(self):
        if self.recording:
            messagebox.showwarning("Cannot delete data", "Stop the current episode first")
            return
        if self._dataset_task_running():
            messagebox.showwarning(
                "Cannot delete data",
                "Wait for the current conversion or upload task to finish",
            )
            return
        selections = self.listbox.selection()
        if not selections:
            messagebox.showinfo("Delete data", "Select one or more episodes first")
            return
        paths = [self.episode_paths[item_id] for item_id in selections]
        preview = "\n".join(path.name for path in paths[:12])
        if len(paths) > 12:
            preview += f"\n... and {len(paths) - 12} more"
        confirmed = ask_english_yes_no(
            self.root,
            "Delete selected data",
            f"Move {len(paths)} selected episode(s) to the recoverable .trash folder?\n\n{preview}",
        )
        if not confirmed:
            return
        try:
            moved = move_episodes_to_trash(self.out_dir, paths)
        except Exception as exc:
            messagebox.showerror("Delete failed", str(exc))
            return
        self.refresh_files()
        self.episode_index = next_episode_index(self.out_dir)
        if self.session is not None:
            self.session.episode_index = self.episode_index
        trash_dir = moved[0].parent
        self.status_var.set(
            f"Moved {len(moved)} episode(s) to {trash_dir}; next episode: {self.episode_index:04d}"
        )

    def open_dataset_tools(self):
        if self.dataset_tools_window is not None:
            try:
                if self.dataset_tools_window.winfo_exists():
                    self.dataset_tools_window.deiconify()
                    self.dataset_tools_window.lift()
                    return
            except tk.TclError:
                pass
        if not self.dataset_name_var.get().strip():
            self.dataset_name_var.set(self.out_dir.name)

        dialog = tk.Toplevel(self.root)
        dialog.title("Dataset conversion and upload")
        dialog.geometry("820x680")
        dialog.minsize(680, 560)
        self.dataset_tools_window = dialog
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(2, weight=1)

        form = ttk.LabelFrame(dialog, text="NPZ to LeRobot / server upload", padding=12)
        form.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 8))
        form.columnconfigure(1, weight=1)
        self.dataset_source_var.set(str(self.out_dir.resolve()))
        rows = (
            ("NPZ source", self.dataset_source_var, "readonly"),
            ("Dataset name", self.dataset_name_var, "readonly"),
            ("Server URL", self.dataset_server_var, "normal"),
            ("Server token", self.dataset_token_var, "token"),
            ("Upload workers", self.dataset_workers_var, "normal"),
        )
        for row, (label, variable, mode) in enumerate(rows):
            ttk.Label(form, text=label, width=18).grid(row=row, column=0, sticky="w", pady=4)
            entry = ttk.Entry(
                form,
                textvariable=variable,
                show="*" if mode == "token" else "",
                state="readonly" if mode == "readonly" else "normal",
            )
            entry.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=4)

        ttk.Label(form, text="Right base - left base (m)", width=18).grid(row=5, column=0, sticky="w", pady=4)
        offset_frame = ttk.Frame(form)
        offset_frame.grid(row=5, column=1, sticky="ew", padx=(8, 0), pady=4)
        for label, variable in (("X", self.arm_base_offset_x_var), ("Y", self.arm_base_offset_y_var), ("Z", self.arm_base_offset_z_var)):
            ttk.Label(offset_frame, text=label).pack(side="left", padx=(0, 3))
            ttk.Entry(offset_frame, textvariable=variable, width=9).pack(side="left", padx=(0, 10))
        ttk.Label(
            form,
            text="Required for bimanual upload; positive X means the right base is to the right of the left base.",
        ).grid(row=6, column=1, sticky="w", padx=(8, 0), pady=(0, 4))

        ttk.Checkbutton(
            form,
            text="Remember upload token on this computer",
            variable=self.remember_upload_token_var,
            takefocus=False,
        ).grid(row=7, column=1, sticky="w", padx=(8, 0), pady=(2, 6))
        ttk.Label(form, text="Install mode", width=18).grid(row=8, column=0, sticky="w", pady=4)
        ttk.Combobox(
            form,
            textvariable=self.dataset_install_mode_var,
            values=("merge", "install", "overwrite"),
            state="readonly",
        ).grid(row=8, column=1, sticky="ew", padx=(8, 0), pady=4)
        ttk.Label(form, text="Training representation", width=18).grid(row=9, column=0, sticky="w", pady=4)
        ttk.Combobox(form, textvariable=self.dataset_schema_var,
                     values=("joint", "delivery", "As recorded"), state="readonly").grid(
                         row=9, column=1, sticky="ew", padx=(8, 0), pady=4)
        ttk.Label(form, text="joint: joint angles; delivery: end-effector pose. Each uses its own dataset suffix.").grid(
            row=10, column=0, columnspan=2, sticky="w")
        options = ttk.Frame(form)
        options.grid(row=11, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Checkbutton(
            options,
            text="Allow incomplete gripper coverage",
            variable=self.dataset_allow_gripper_var,
        ).pack(side="left", padx=(0, 14))
        ttk.Checkbutton(
            options,
            text="Rebuild conversion/archive cache",
            variable=self.dataset_rebuild_var,
        ).pack(side="left")

        actions = ttk.Frame(dialog)
        actions.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)
        prepare_button = ttk.Button(
            actions,
            text="Convert NPZ to LeRobot",
            command=lambda: self._start_dataset_task("prepare"),
        )
        prepare_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        upload_button = ttk.Button(
            actions,
            text="Convert if needed and upload",
            command=lambda: self._start_dataset_task("upload"),
        )
        upload_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.dataset_action_buttons = [prepare_button, upload_button]

        log_frame = ttk.LabelFrame(dialog, text="Progress", padding=8)
        log_frame.grid(row=2, column=0, sticky="nsew", padx=12, pady=(0, 12))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        log = tk.Text(log_frame, wrap="word", font=(self.ui_font, -14), state="disabled")
        log.grid(row=0, column=0, sticky="nsew")
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=log.yview)
        log_scroll.grid(row=0, column=1, sticky="ns")
        log.configure(yscrollcommand=log_scroll.set)
        self.dataset_log_widget = log
        self._append_dataset_log(
            "Conversion uses successful ep_*.npz files and stores a reusable LeRobot cache.\n"
            "Upload archive parts are transport chunks; their count is not the episode count.\n"
        )
        self._update_dataset_action_buttons()
        self._disable_button_focus(dialog)

        def close_dialog():
            self._save_gui_preferences()
            self.dataset_log_widget = None
            self.dataset_action_buttons = []
            self.dataset_tools_window = None
            dialog.destroy()

        dialog.protocol("WM_DELETE_WINDOW", close_dialog)

    def _append_dataset_log(self, text: str) -> None:
        widget = self.dataset_log_widget
        if widget is None:
            return
        try:
            if not widget.winfo_exists():
                return
            widget.configure(state="normal")
            widget.insert(tk.END, text if text.endswith("\n") else text + "\n")
            widget.see(tk.END)
            widget.configure(state="disabled")
        except tk.TclError:
            self.dataset_log_widget = None

    def _start_dataset_task(self, action: str) -> None:
        if self.recording:
            messagebox.showwarning("Dataset task", "Stop the current episode first")
            return
        if self._dataset_task_running():
            messagebox.showinfo("Dataset task", "A conversion or upload task is already running")
            return
        try:
            source = self.out_dir.resolve()
            if not any(source.glob("ep_*.npz")):
                raise ValueError(f"no ep_*.npz files found in {source}")
            fps = None  # Read recorded FPS, including existing 20 Hz datasets.
            workers = int(self.dataset_workers_var.get())
            command = build_dataset_tool_command(
                python_executable=sys.executable,
                module_name=DATA_UPLOAD_MODULE,
                source_dir=source,
                dataset_name=self.dataset_name_var.get(),
                fps=fps,
                action=action,
                server=self.dataset_server_var.get(),
                workers=workers,
                install_mode=self.dataset_install_mode_var.get(),
                allow_incomplete_gripper_coverage=self.dataset_allow_gripper_var.get(),
                rebuild=self.dataset_rebuild_var.get(),
                arm_base_offset=self._dataset_arm_base_offset(action),
                target_schema={"joint": JOINT_SCHEMA, "delivery": DELIVERY_SCHEMA, "As recorded": None}[self.dataset_schema_var.get()],
            )
            environment = os.environ.copy()
            if action == "upload":
                token = self.dataset_token_var.get().strip()
                if len(token) < 20:
                    raise ValueError("enter the server token (at least 20 characters)")
                environment["BIMANUAL_VLA_SERVER_TOKEN"] = token
                self._save_gui_preferences()
        except (OSError, ValueError) as exc:
            messagebox.showerror("Dataset task configuration", str(exc))
            return

        label = "LeRobot conversion" if action == "prepare" else "dataset upload"
        if action == "prepare":
            self.prepared_lerobot_path = None
        self.dataset_task_name = label
        self.status_var.set(f"Running {label}...")
        self._append_dataset_log(f"\n[{time.strftime('%H:%M:%S')}] Starting {label}")
        source_episode_count = sum(
            1
            for path in (*source.glob("ep_*.npz"), *source.glob("episode_*.npz"))
            if path.is_file()
        )
        if action == "upload":
            install_mode = self.dataset_install_mode_var.get()
            mode_hint = {
                "merge": "merge keeps existing server data and appends this episode; the server count may increase",
                "overwrite": "overwrite replaces the dataset with the same name on the server",
                "install": "install only allows a dataset name that does not already exist",
            }.get(install_mode, install_mode)
            self._append_dataset_log(
                f"Source NPZ episodes: {source_episode_count}; upload mode: {install_mode}\n"
                f"{mode_hint}. Archive parts are transfer fragments, not episode counts."
            )
        else:
            self._append_dataset_log(f"Source NPZ episodes: {source_episode_count}")

        self._launch_dataset_command(command, label, environment)

    def _launch_dataset_command(self, command, label, environment, *, prepared_path=None):
        self.dataset_task_name = label
        self.status_var.set(f"Running {label}...")

        def worker():
            error: str | None = None
            return_code = -1
            try:
                process = subprocess.Popen(
                    command,
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=environment,
                )
                self.dataset_task_process = process
                assert process.stdout is not None
                for line in process.stdout:
                    self.messages.put(("dataset_log", line.rstrip("\n")))
                return_code = process.wait()
                if return_code == 0 and prepared_path is not None:
                    self.messages.put(("dataset_log", f"PREPARED_LEROBOT_PATH={prepared_path}"))
            except Exception as exc:
                error = str(exc)
            finally:
                self.messages.put(("dataset_done", label, return_code, error))

        self.dataset_task_thread = threading.Thread(target=worker, daemon=True)
        self.dataset_task_thread.start()
        self._update_start_button()
        self._update_dataset_action_buttons()

    def _dataset_arm_base_offset(self, action: str) -> tuple[float, float, float] | None:
        values = (
            self.arm_base_offset_x_var.get().strip(),
            self.arm_base_offset_y_var.get().strip(),
            self.arm_base_offset_z_var.get().strip(),
        )
        if not any(values):
            if action == "upload" and self.arm_mode_var.get() == BIMANUAL:
                raise ValueError("bimanual upload requires right base - left base X/Y/Z in metres")
            return None
        if not all(values):
            raise ValueError("enter all three arm base offset values: X, Y, and Z")
        offset = normalize_arm_base_offset(tuple(float(value) for value in values), required=True)
        self.gui_preferences["arm_base_offset_x_m"] = values[0]
        self.gui_preferences["arm_base_offset_y_m"] = values[1]
        self.gui_preferences["arm_base_offset_z_m"] = values[2]
        return offset

    def _finish_dataset_task(self, label: str, return_code: int, error: str | None) -> None:
        self.dataset_task_process = None
        self.dataset_task_thread = None
        self.dataset_task_name = None
        if error is not None:
            message = f"{label} failed: {error}"
        elif return_code != 0:
            message = f"{label} failed with exit code {return_code}; see progress log"
        elif label in {"LeRobot conversion", "RECAP export"} and self.prepared_lerobot_path:
            message = f"{label} completed: {self.prepared_lerobot_path}"
        else:
            message = f"{label} completed successfully"
        self.status_var.set(message)
        self._append_dataset_log(f"[{time.strftime('%H:%M:%S')}] {message}")
        if error is not None or return_code != 0:
            messagebox.showerror("Dataset task failed", message)
        else:
            messagebox.showinfo("Dataset task complete", message)
        self._update_start_button()
        self._update_dataset_action_buttons()

    def refresh_files(self):
        for item_id in self.listbox.get_children():
            self.listbox.delete(item_id)
        self.episode_paths.clear()
        directory = self.out_dir
        if not directory.exists():
            self.dataset_stats_var.set(
                f"{self.dataset_name_var.get().strip()}  |  No episodes"
            )
            return
        dataset_name = self.dataset_name_var.get().strip()
        for path in sorted(directory.glob("ep_*.npz")):
            values = episode_list_values(path, dataset_name)
            item_id = self.listbox.insert("", "end", values=values)
            self.episode_paths[item_id] = path.resolve()
        summary = summarize_dataset_directory(directory)
        invalid = f" | invalid {summary['invalid']}" if summary["invalid"] else ""
        self.dataset_stats_var.set(
            f"{dataset_name}  |  {summary['episodes']} episodes  |  "
            f"{summary['frames']} frames  |  {summary['success']} success  |  "
            f"{summary['failure']} failure{invalid}"
        )

    def _replay_inference_defaults(self):
        """Snapshot effective execution settings without starting inference."""
        mode = getattr(self, "inference_eef_control_mode_var", None)
        if mode is not None and mode.get() == "piper_eef":
            raise ValueError("Dataset replay uses local IK; select local_ik_joint before opening replay")
        from bimanual_vla.collection.replay import ReplayConfig
        defaults = ReplayConfig()
        backend = self.inference_servo_backend_var.get() if self.inference_trajectory_shaping_var.get() else 'off'
        if backend not in ('ruckig', 'off'):
            raise ValueError('Replay supports inference settings with Ruckig or shaping disabled; legacy backend is unsupported')
        ruckig = backend == 'ruckig'
        control_hz = float(self.inference_control_hz_var.get())
        values = {}
        for name, variable in (
            ('max_joint_speed', self.inference_joint_max_speed_var),
            ('max_joint_acceleration', self.inference_joint_max_acceleration_var),
            ('max_joint_jerk', self.inference_joint_max_jerk_var),
        ):
            values[name] = float(variable.get()) if ruckig else getattr(defaults, name)
        pose_enabled = ruckig and self.inference_pose_trajectory_var.get()
        pose = (PoseTrajectoryConfig(**{k: float(v.get()) for k, v in self.inference_pose_settings.items()})
                if pose_enabled else PoseTrajectoryConfig())
        ik_enabled_var = getattr(self, 'inference_ik_rate_limit_var', None)
        ik_step_var = getattr(self, 'inference_ik_max_step_var', None)
        # Keep the inference switch even when Ruckig currently ignores it;
        # replay may turn joint smoothing off in its own dialog.
        ik_rate_limit = bool(ik_enabled_var.get()) if ik_enabled_var is not None else True
        ik_step = (float(ik_step_var.get()) if ik_step_var is not None and ik_rate_limit
                   else defaults.ik_max_joint_step_rad)
        return replace(defaults, control_hz=control_hz,
            speed_pct=DEFAULT_INFERENCE_SPEED_PCT,
            hz=float(self.inference_servo_hz_var.get()) if ruckig else control_hz,
            joint_smoothing=ruckig, eef_smoothing=pose_enabled, pose=pose,
            ik_rate_limit=ik_rate_limit, ik_max_joint_step_rad=ik_step, **values)

    def replay_selected(self):
        if CollectorGUI._rua_active(self):
            return
        from bimanual_vla.collection.replay_gui import ReplayDialog
        selection = self.listbox.selection()
        if not selection:
            messagebox.showinfo("Replay", "Select an episode first")
            return
        existing = getattr(self, "replay_dialog", None)
        if existing is not None and existing.window.winfo_exists():
            existing.window.lift()
            return
        path = self.episode_paths[selection[0]]

        def selectors(episode):
            result = {"left": self.left_can_var.get().strip(), "right": self.right_can_var.get().strip()}
            if self.arm_mode_var.get() == SINGLE_ARM and episode.sides == (self.arm_side_var.get(),):
                result[episode.sides[0]] = self.can_var.get().strip()
            return result

        def blocking_reason():
            if CollectorGUI._rua_active(self):
                return "Leave Remote RUA before starting hardware replay."
            if self.recording:
                return "Stop and save the current episode before hardware replay."
            if self._inference_running() or self._can_activation_running():
                return "Stop inference/return and wait for CAN activation before hardware replay."
            # Last: standby idle VR is released here and resumes only after a
            # completed replay; connecting or Y/B held refuses the replay.
            refusal = CollectorGUI._idle_quest_release_refusal(self)
            return "" if refusal is None else refusal[0]

        try:
            defaults = self._replay_inference_defaults()
        except ValueError as exc:
            messagebox.showerror('Replay settings', str(exc))
            return
        try:
            smoothed_hz = float(self.inference_servo_hz_var.get())
            if not math.isfinite(smoothed_hz) or smoothed_hz <= 0:
                smoothed_hz = DEFAULT_SERVO_HZ
        except ValueError:
            smoothed_hz = DEFAULT_SERVO_HZ
        self.replay_dialog = ReplayDialog(self.root, path, defaults=defaults, smoothed_hz=smoothed_hz,
            preview=lambda: self._preview_episode(path), selectors=selectors, blocking_reason=blocking_reason,
            activity_changed=lambda active: CollectorGUI._replay_activity_changed(self, active))

    def preview_selected(self):
        selection = self.listbox.selection()
        if not selection:
            messagebox.showinfo("Replay", "Select an episode first")
            return
        path = self.episode_paths[selection[0]]
        self._preview_episode(path)

    def _preview_episode(self, path):
        subprocess.Popen(
            [sys.executable, "-m", EPISODE_VIEWER_MODULE, str(path)],
            cwd=str(PROJECT_ROOT),
        )

    def _cleanup_devices(self):
        if self.capture_stop is not None:
            self.capture_stop.set()
        if self.capture_thread is not None and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)
        self.capture_thread = None
        self.capture_stop = None
        if self.cameras is not None:
            self.cameras = None
        if self.session is not None:
            self.session.disconnect(discard_review=True)
        self.session = None
        self.piper = None
        with self.data_lock:
            self.latest_images = {}
            self.latest_qpos = None
            self.latest_state = None
        self.preview_photos.clear()
        for slot in self.preview_labels:
            self._set_preview_message(slot, "Waiting for camera...")
        # Some headless/minimal OpenCV builds do not include GUI backends.
        # Cleanup must still complete so the Exit button can destroy Tk.
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    def disconnect(self):
        if self._replay_running():
            messagebox.showwarning("Cannot disconnect", "Stop hardware replay first.")
            return
        if self._can_activation_running():
            messagebox.showwarning("Cannot disconnect", "Wait for CAN activation to finish")
            return
        if self.recording:
            messagebox.showwarning("Cannot disconnect", "Stop the current episode first")
            return
        self._cleanup_devices()
        self.connect_button.configure(text="Connect devices")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="disabled")
        self.activate_can_button.configure(state="normal")
        self._set_connection_config_enabled(True)
        self._configure_mode_ui()
        self.status_var.set("Disconnected")
        # Collection devices released the hardware: hand it back to idle VR if wanted.
        CollectorGUI._resume_idle_quest(self)

    def close(self):
        if hasattr(self, "rua_panel") and self.rua_panel.stop_event is not None:
            self.rua_panel.cancel()
            return
        self._idle_quest_wanted = False
        if CollectorGUI._idle_quest_busy(self):
            if not self._stop_idle_quest():
                return
        if self._replay_running():
            self.replay_dialog.stop()
            messagebox.showinfo("Stopping replay", "Wait for hardware replay to stop before exiting.")
            return
        self._save_gui_preferences()
        if self._can_activation_running():
            messagebox.showwarning(
                "CAN activation",
                "Wait for CAN activation to finish before exiting.",
            )
            return
        if self._dataset_task_running():
            if not messagebox.askyesno(
                "Exit",
                "A dataset conversion/upload task is still running. Stop it and exit?",
            ):
                return
            process = self.dataset_task_process
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    process.kill()
            if self.dataset_task_thread is not None:
                self.dataset_task_thread.join(timeout=3.0)
        if self.inference_process is not None:
            process = self.inference_process
            self.stop_inference()
            if process is not None:
                from bimanual_vla.deployment.process_control import close_owned_process_group
                if close_owned_process_group(process):
                    self._append_inference_log(
                        "[Client process group forcibly terminated; robot stop is unverified]")
        if self.recording:
            if not messagebox.askyesno("Exit", "The current episode has not been saved. Exit anyway?"):
                return
            with self.data_lock:
                if self.session is not None and self.session.state is SessionState.RECORDING:
                    self.session.stop_episode()
                self.recording = False
        if hasattr(self, "rua_panel"):
            if self.rua_panel.busy:
                messagebox.showinfo("RUA busy", "Wait for the current request before closing.")
                return
            self.rua_panel.leave()
        self._cleanup_devices()
        self.root.destroy()


def main():
    root = tk.Tk()
    CollectorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
