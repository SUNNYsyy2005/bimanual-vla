#!/usr/bin/env python3
"""Archive completed cluster checkpoints and return the final checkpoint.

This process runs on the 4x4090 Dashboard host.  All large file operations on
H100/H200 are submitted as CPU-only Slurm jobs.  A source checkpoint is only
removed after it has been copied and validated, and the final source step is
removed only after ``checkpoint_sync_runner`` has installed and verified it on
the local 4090 host.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import textwrap
from typing import Any

try:
    from . import checkpoint_sync_runner, remote_checkpoints, slurm_job_runner
except ImportError:
    import checkpoint_sync_runner
    import remote_checkpoints
    import slurm_job_runner


APP_DIR = Path(__file__).resolve().parent


def encoded(value: Any) -> str:
    return base64.urlsafe_b64encode(
        json.dumps(value, ensure_ascii=False).encode("utf-8")
    ).decode("ascii")


def checkpoint_location(target: dict[str, Any], config_name: str, experiment: str) -> dict[str, Any]:
    """Build the location shape expected by checkpoint_sync_runner."""
    location = dict(target)
    access_mode = str(location.get("access_mode") or "")
    location["kind"] = "slurm_only" if access_mode == "slurm_only" else "ssh"
    location["dataset_root"] = str(
        PurePosixPath(str(target["checkpoint_base_dir"]).rstrip("/"))
        / config_name
        / experiment
    )
    return location


def select_final_checkpoint(target: dict[str, Any], config_name: str, experiment: str) -> dict[str, Any]:
    rows = remote_checkpoints.probe(target)
    candidates = [
        row for row in rows
        if row.get("config_name") == config_name
        and row.get("experiment") == experiment
        and isinstance(row.get("step"), int)
    ]
    if not candidates:
        raise RuntimeError(
            f"no complete checkpoint found for {config_name}/{experiment} on "
            f"{target.get('name') or target.get('label') or 'cluster target'}"
        )
    return max(candidates, key=lambda row: (int(row["step"]), float(row.get("mtime", 0))))


def archive_code(source_root: str, archive_root: str, final_step: int) -> str:
    """Return the source-node script that moves non-final complete steps."""
    return textwrap.dedent(
        f"""
        import json, os, shutil, uuid
        from pathlib import Path

        source = Path({source_root!r})
        archive = Path({archive_root!r})
        final_step = int({int(final_step)})
        if not source.is_dir():
            raise SystemExit(f"checkpoint experiment directory is missing: {{source}}")
        archive.mkdir(parents=True, exist_ok=True)

        def complete(path):
            return (
                path.is_dir()
                and (path / "_CHECKPOINT_METADATA").is_file()
                and (path / "params" / "_METADATA").is_file()
            )

        moved = []
        for item in sorted(source.iterdir(), key=lambda value: int(value.name) if value.name.isdigit() else -1):
            if not item.name.isdigit() or not complete(item) or int(item.name) == final_step:
                continue
            destination = archive / item.name
            if destination.exists():
                if not complete(destination):
                    raise RuntimeError(f"incomplete archived checkpoint: {{destination}}")
                shutil.rmtree(item)
                moved.append({{"step": int(item.name), "already_archived": True}})
                continue
            temporary = archive / f".{{item.name}}.incoming-{{uuid.uuid4().hex}}"
            shutil.copytree(item, temporary, symlinks=False)
            if not complete(temporary):
                shutil.rmtree(temporary, ignore_errors=True)
                raise RuntimeError(f"archive validation failed: {{temporary}}")
            os.replace(temporary, destination)
            shutil.rmtree(item)
            moved.append({{"step": int(destination.name), "already_archived": False}})
        print(json.dumps({{"source": str(source), "archive": str(archive), "final_step": final_step, "moved": moved}}), flush=True)
        """
    ).strip()


def run_slurm_cpu_job(target: dict[str, Any], code: str, *, label: str, job_name: str) -> None:
    job_target = dict(target)
    job_target.update({
        "gpu_count": 0,
        "cpus_per_task": int(target.get("archive_cpus_per_task", 4)),
        "mem": target.get("archive_mem", "16G"),
        "time": target.get("archive_time", "04:00:00"),
    })
    command = [
        str(target.get("openpi_python") or target.get("inventory_python") or sys.executable),
        "-c", code,
    ]
    runner = [
        sys.executable,
        str(APP_DIR / "slurm_job_runner.py"),
        "--target-json", encoded(job_target),
        "--commands-json", encoded([command]),
        "--command-labels-json", encoded([label]),
        "--job-name", job_name,
        "--poll-interval", "10",
    ]
    result = subprocess.run(runner, text=True)
    if result.returncode:
        raise RuntimeError(f"Slurm {label} job failed with return code {result.returncode}")


def remove_source_final(target: dict[str, Any], source_path: str) -> None:
    code = """
from pathlib import Path
import shutil
path = Path(%r)
if not path.name.isdigit():
    raise SystemExit("refusing to remove non-checkpoint path: %%s" %% path)
if not path.exists():
    print("[dashboard] source final checkpoint already absent %%s" %% path, flush=True)
    raise SystemExit(0)
if not path.is_dir():
    raise SystemExit("refusing to remove non-checkpoint path: %%s" %% path)
if not (path / "_CHECKPOINT_METADATA").is_file() or not (path / "params" / "_METADATA").is_file():
    raise SystemExit("refusing to remove incomplete checkpoint: %%s" %% path)
shutil.rmtree(path)
print("[dashboard] removed source final checkpoint %%s" %% path, flush=True)
""" % source_path
    run_slurm_cpu_job(
        target, code, label="remove_final_checkpoint",
        job_name=f"checkpoint_cleanup_{Path(source_path).name}",
    )


def sync_final(request: dict[str, Any], row: dict[str, Any], source: dict[str, Any], target: dict[str, Any]) -> None:
    step = int(row["step"])
    contract = row.get("action_contract") or {}
    if not contract:
        raise RuntimeError("final checkpoint has no action contract marker")
    source_location = checkpoint_location(source, request["config_name"], request["exp_name"])
    target_location = dict(target)
    target_location["dataset_root"] = str(
        PurePosixPath(str(target["checkpoint_base_dir"]).rstrip("/"))
        / request["config_name"]
        / request["exp_name"]
    )
    source_location["nas_dataset_staging_root"] = (
        request.get("checkpoint_staging_root")
        or request.get("intermediate_root")
        or request.get("nas_checkpoint_staging_root")
        or source.get("nas_checkpoint_staging_root")
        or source.get("nas_dataset_staging_root")
    )
    marker_path = str(
        PurePosixPath(str(target["checkpoint_base_dir"]).rstrip("/"))
        / request["config_name"]
        / ".policy_action_conventions"
        / f"{request['exp_name']}.json"
    )
    payload = {
        "source": source_location,
        "target": target_location,
        "step": step,
        "contract": contract,
        "marker_path": marker_path,
        "parallelism": int(request.get("parallelism", 4)),
    }
    result = subprocess.run(
        [sys.executable, str(APP_DIR / "checkpoint_sync_runner.py"),
         "--request-json", encoded(payload)],
        text=True,
    )
    if result.returncode:
        raise RuntimeError(f"final checkpoint sync failed with return code {result.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request-json", required=True)
    args = parser.parse_args()
    request = json.loads(base64.urlsafe_b64decode(args.request_json.encode()).decode("utf-8"))
    source = dict(request["source"])
    target = dict(request["target"])
    config_name = str(request["config_name"])
    experiment = str(request["exp_name"])
    row = select_final_checkpoint(source, config_name, experiment)
    final_step = int(row["step"])

    source_root = str(
        PurePosixPath(str(source["checkpoint_base_dir"]).rstrip("/"))
        / config_name
        / experiment
    )
    archive_root = str(
        PurePosixPath(str(request["intermediate_root"]).rstrip("/"))
        / config_name
        / experiment
    )
    run_slurm_cpu_job(
        source,
        archive_code(source_root, archive_root, final_step),
        label="archive_intermediate_checkpoints",
        job_name=f"checkpoint_archive_{experiment[:40]}",
    )
    sync_final(request, row, source, target)
    if bool(request.get("delete_remote_final", True)):
        remove_source_final(source, str(PurePosixPath(source_root) / str(final_step)))
    print(json.dumps({"final_step": final_step, "intermediate_root": archive_root}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
