"""Train LeRobot ACT on a canonical local Piper dataset."""
from __future__ import annotations

import argparse
from copy import copy
import fcntl
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from bimanual_vla.training.act_contract import (
    CAMERAS, METADATA, checkpoint_metadata, dataset_contract,
)


def train(args: argparse.Namespace) -> None:
    if version("lerobot") != "0.3.3":
        raise RuntimeError("ACT training requires LeRobot 0.3.3 for v2.1 datasets")
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TRAIN_CONFIG_NAME, TrainPipelineConfig
    from lerobot.datasets.factory import IMAGENET_STATS
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.scripts import train as trainer
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("ACT training requested CUDA, but no CUDA device is available")
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    contract = dataset_contract(dataset, args.chunk_size)
    saved = sorted(
        (path for path in (output / "checkpoints").glob("[0-9]*")
         if path.name.isdecimal()
         and (path / "pretrained_model" / METADATA).is_file()
         and (path / "pretrained_model" / "model.safetensors").is_file()
         and (path / "training_state" / "training_step.json").is_file()),
        key=lambda path: int(path.name),
    )
    argv = [sys.argv[0]]
    mode = args.mode
    if mode == "new" and int(os.environ.get("SLURM_RESTART_COUNT", "0")) > 0:
        mode = "auto"
    if output.exists():
        if mode == "new" or not saved:
            raise FileExistsError(f"ACT output exists without a usable resume request: {output}")
        latest = saved[-1]
        weights = latest / "pretrained_model"
        existing = checkpoint_metadata(weights)
        if any(existing.get(key) != value for key, value in contract.items()):
            raise ValueError("ACT resume dataset, time or action contract differs from the checkpoint")
        resume_config = weights / TRAIN_CONFIG_NAME
        cfg = TrainPipelineConfig.from_pretrained(resume_config, local_files_only=True)
        if Path(cfg.dataset.root).resolve() != dataset or Path(cfg.output_dir).resolve() != output:
            raise ValueError("ACT resume must use the original dataset and output paths")
        if cfg.batch_size != args.batch_size:
            raise ValueError(f"ACT resume requires the original batch size {cfg.batch_size}")
        if args.steps < int(latest.name):
            raise ValueError("ACT target steps cannot be below the saved training step")
        if args.steps == int(latest.name):
            print(f"ACT already completed {args.steps} steps: {weights}", flush=True)
            return
        cfg.resume = True
        cfg.steps = args.steps
        cfg.save_freq = args.save_interval
        cfg.num_workers = args.workers
        cfg.policy.device = args.device
        cfg.policy.pretrained_backbone_weights = None
        argv.append(f"--config_path={resume_config}")
    else:
        if mode == "resume":
            raise FileNotFoundError(f"No ACT run to resume: {output}")
        cfg = TrainPipelineConfig(
            dataset=DatasetConfig(
                repo_id=dataset.name, root=str(dataset), video_backend="pyav",
            ),
            policy=ACTConfig(
                device=args.device,
                chunk_size=args.chunk_size,
                n_action_steps=args.chunk_size,
                pretrained_backbone_weights=(
                    None if args.random_backbone else "ResNet18_Weights.IMAGENET1K_V1"
                ),
                push_to_hub=False,
            ),
            output_dir=output,
            job_name=output.name,
            num_workers=args.workers,
            batch_size=args.batch_size,
            seed=args.seed,
            steps=args.steps,
            save_freq=args.save_interval,
            log_freq=min(100, args.steps),
            eval_freq=0,
        )

    # Canonical Piper datasets may store only state/action statistics. The
    # upstream factory expects every camera to already have a stats entry.
    cfg.dataset.use_imagenet_stats = False
    native_dataset = trainer.make_dataset

    def make_dataset(config):
        data = native_dataset(config)
        for key in data.meta.camera_keys:
            data.meta.stats[key] = {
                stat: torch.tensor(value, dtype=torch.float32)
                for stat, value in IMAGENET_STATS.items()
            }
        return data

    native_policy = trainer.make_policy

    def make_policy(*, cfg, ds_meta):
        # Piper timestamps and other recording columns are not policy features.
        keys = ("observation.state", "action", *(f"observation.images.{key}" for key in CAMERAS))
        metadata = copy(ds_meta)
        metadata.info = dict(ds_meta.info, features={key: ds_meta.features[key] for key in keys})
        return native_policy(cfg=cfg, ds_meta=metadata)

    native_save = trainer.save_checkpoint
    native_update = trainer.update_policy

    def update_policy(tracker, *args, **kwargs):
        tracker, result = native_update(tracker, *args, **kwargs)
        step = tracker.steps + 1
        if step % cfg.log_freq == 0 or step == cfg.steps:
            print(
                f"Step {step}: loss={tracker.loss.avg:.6g}, grad_norm={tracker.grad_norm.avg:.6g}",
                flush=True,
            )
        return tracker, result

    def save_checkpoint(path, step, config, policy, optimizer, scheduler):
        path.parent.mkdir(parents=True, exist_ok=True)
        # Only publish a step once weights, optimizer state and the inference
        # contract have all been written, including on Slurm requeue.
        with TemporaryDirectory(dir=path.parent, prefix=".saving-") as temp:
            staging = Path(temp) / path.name
            native_save(staging, step, config, policy, optimizer, scheduler)
            (staging / "pretrained_model" / METADATA).write_text(
                json.dumps(dict(contract, step=step), ensure_ascii=False, indent=2) + "\n"
            )
            staging.rename(path)
        published = args.output.expanduser().absolute() / "checkpoints" / path.name / "pretrained_model"
        print(f"ACT checkpoint step {step}: {published}", flush=True)

    original_argv = sys.argv
    sys.argv = argv
    trainer.make_dataset = make_dataset
    trainer.make_policy = make_policy
    trainer.save_checkpoint = save_checkpoint
    trainer.update_policy = update_policy
    try:
        trainer.train(cfg)
    finally:
        trainer.make_dataset = native_dataset
        trainer.make_policy = native_policy
        trainer.save_checkpoint = native_save
        trainer.update_policy = native_update
        sys.argv = original_argv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Local LeRobot v2.1 dataset directory")
    parser.add_argument("--output", required=True, type=Path, help="ACT experiment directory")
    parser.add_argument("--mode", choices=("new", "auto", "resume"), default="auto")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-backbone", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.save_interval, args.chunk_size) <= 0 or args.workers < 0:
        parser.error("steps, batch size, save interval and chunk size must be positive; workers may be zero")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{output.name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"An ACT trainer already owns {output}") from exc
        train(args)


if __name__ == "__main__":
    main()
