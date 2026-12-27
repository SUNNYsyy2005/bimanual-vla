"""Desktop runtime selection and passive diagnostics. No robot connections."""
import os
from pathlib import Path
import subprocess
import sys


def hardware_summary():
    devices = Path("/sys/class/net")
    buses = []
    for entry in sorted(devices.glob("*")):
        try:
            if (entry / "type").read_text().strip() == "280":
                up = int((entry / "flags").read_text(), 0) & 1
                buses.append(f"{entry.name} {'up' if up else 'down'}")
        except (ValueError, OSError):
            continue
    video = len(list(Path("/dev").glob("video[0-9]*")))
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            timeout=3, text=True, stderr=subprocess.DEVNULL).strip().replace("\n", " · ")
    except (OSError, subprocess.SubprocessError):
        gpu = ""
    return f"CAN: {', '.join(buses) or 'none'}   ·   Video nodes: {video}   ·   {gpu or 'NVIDIA unavailable'}"


def act_command(command, checkpoint, device, arm_mode):
    """Route only the inference subprocess to the optional ACT runtime."""
    from bimanual_vla.training.act_contract import checkpoint_directory, checkpoint_metadata
    if arm_mode != "bimanual":
        raise ValueError("Local ACT requires bimanual mode.")
    executable = os.environ.get("BIMANUAL_VLA_ACT_PYTHON")
    if not executable:
        prefix = Path(sys.prefix)
        sibling = prefix.parent / "dual_arm/bin/python"
        executable = str(sibling) if prefix.name == "quest_collection" and sibling.is_file() else sys.executable
    if not Path(executable).is_file() or not os.access(executable, os.X_OK):
        raise ValueError("Install bimanual-vla-act to use local ACT.")
    if device not in ("cuda", "cpu"):
        raise ValueError("Choose cuda or cpu for ACT.")
    if not checkpoint.strip():
        raise ValueError("Choose the ACT pretrained_model directory.")
    path = checkpoint_directory(Path(checkpoint.strip()))
    checkpoint_metadata(path)
    args = [executable, *command[1:]]
    if "--rtc-enabled" in args:
        args[args.index("--rtc-enabled")] = "--no-rtc-enabled"
    args.extend(["--output-mode", "joint", "--local-act-checkpoint", str(path),
                 "--local-act-device", device])
    return args, f"Local ACT · {device} · {path.parent.name}"
