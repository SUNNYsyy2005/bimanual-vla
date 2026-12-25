"""Offline checks for desktop policy selection. No CAN or cameras are opened."""
import subprocess
import sys

import pytest

from bimanual_vla.collection.desktop import act_command, hardware_summary
from tests.test_act_support import dataset_contract, make_checkpoint, write_dataset


def test_local_act_requires_installed_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("BIMANUAL_VLA_ACT_PYTHON", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="Install bimanual-vla-act"):
        act_command(["python"], "checkpoint", "cuda", "bimanual")


def test_act_checkpoint_and_existing_safety_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("BIMANUAL_VLA_ACT_PYTHON", sys.executable)
    write_dataset(tmp_path / "data")
    step = tmp_path / "my experiment" / "000050"
    weights = step / "pretrained_model"
    make_checkpoint(weights, dataset_contract(tmp_path / "data", 50))
    original = ["python", "-m", "bimanual_vla.deployment.client", "--rtc-enabled"]
    args, endpoint = act_command(original, str(step), "cuda", "bimanual")
    assert original[-1] == "--rtc-enabled"
    assert args[0] == sys.executable and "--no-rtc-enabled" in args
    assert "--allow-execution" not in args
    assert args[args.index("--local-act-checkpoint") + 1] == str(weights)
    assert args[args.index("--output-mode") + 1] == "joint"
    assert "cuda" in endpoint


@pytest.mark.parametrize("side,dev,path", [
    ("single", "cuda", "model"), ("bimanual", "bad", "model"), ("bimanual", "cpu", "")])
def test_reject_invalid_local_act(side, dev, path):
    with pytest.raises(ValueError):
        act_command(["python"], path, dev, side)


def test_missing_driver_is_nonfatal(monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("no nvidia-smi")
    monkeypatch.setattr(subprocess, "check_output", unavailable)
    assert "NVIDIA unavailable" in hardware_summary()
