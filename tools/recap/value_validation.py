"""Prepare and audit a value-only RECAP experiment (run on an allocated GPU).

Uses RLinf's native value training entry point, datasets, processor and model.
The source dataset stays read-only; all returns are written to private views.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
import yaml

from server_4090.recap_pipeline import input_fingerprint, stage_split
from bimanual_vla.data.recap import RecapEpisode


TAG = "value_validation"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    # Optional chunk diagnostics add fields only to eligible rows.
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare(root, spec):
    source = Path(spec["dataset"])
    train, heldout = spec["train_episodes"], spec["heldout_episodes"]
    if not train or not heldout or set(train) & set(heldout):
        raise ValueError("Expected nonempty, disjoint episode splits")
    if len(set(train + heldout)) != len(train + heldout):
        raise ValueError("Duplicate episode IDs")
    identity = dict(spec, fingerprint=input_fingerprint(source, train + heldout))
    identity_path = root / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("Existing experiment identity differs")
        return
    for split, episodes in (("train", train), ("heldout", heldout)):
        stage_split(source, root / split, episodes)
        outcomes = set()
        for new in range(len(episodes)):
            t = pq.read_table(root / split / f"data/chunk-000/episode_{new:06d}.parquet")
            outcomes.add(bool(t["is_success"][-1].as_py()))
        if outcomes != {False, True}:
            raise ValueError("Each split must contain both successes and failures")
    config_dir = root / "configs"
    config_dir.mkdir(exist_ok=True)
    upstream = Path(os.environ["REPO_PATH"])
    base = upstream / "examples/offline_rl/config"
    returns = yaml.safe_load((base / "recap_compute_returns.yaml").read_text())
    returns["data"].update(tag=TAG, failure_reward=spec["failure_reward"], gamma=1., num_workers=4,
                           train_data_paths=[dict(dataset_path=str(root / s), type="rollout")
                                             for s in ("train", "heldout")])
    (config_dir / "returns.yaml").write_text(yaml.safe_dump(returns))
    subprocess.run([sys.executable, str(upstream / "examples/offline_rl/advantage_labeling/recap/process/compute_returns.py"),
                    "--config-path", str(config_dir), "--config-name", "returns"], check=True)
    targets = pq.read_table(root / "train/meta" / f"returns_{TAG}.parquet")["return"].to_numpy()
    observed_min = float(targets.min())
    scale_mode = spec.get("return_scale_mode", "observed_train_min")
    if scale_mode == "failure_plus_train_max_length":
        lengths = [len(pq.read_table(p, columns=["frame_index"]))
                   for p in sorted((root / "train/data").glob("*/*.parquet"))]
        return_min = float(spec["failure_reward"] - max(lengths) + 1)
    elif scale_mode == "observed_train_min":
        return_min = observed_min
    else:
        raise ValueError(f"Unknown return scale mode: {scale_mode}")
    return_max = 0.
    for split in ("train", "heldout"):
        values = pq.read_table(root / split / "meta" / f"returns_{TAG}.parquet")["return"].to_numpy()
        if values.min() < return_min or values.max() > return_max:
            raise ValueError(f"{split} returns exceed declared support; do not silently clip targets")
    # Fit both baselines exclusively to training labels. Elapsed-frame regression
    # has no images and uses no heldout outcome, length or future information.
    frames = pq.read_table(root / "train/meta" / f"returns_{TAG}.parquet")["frame_index"].to_numpy()
    coefficients = np.polyfit(frames, targets / abs(return_min), 1)
    write_json(root / "normalization.json", dict(return_min=return_min, return_max=return_max,
               mode=scale_mode, observed_train_min=observed_min,
               scale=abs(return_min), training_mean=float(targets.mean() / abs(return_min)),
               elapsed_frame_coefficients=coefficients.tolist(),
               scope=("train only; failure penalty plus maximum training episode length bounds return magnitude"
                      if scale_mode == "failure_plus_train_max_length" else
                      "train episodes only; normalized value = raw return / abs(train minimum)")))
    cfg = yaml.safe_load((base / "recap_value_model_sft.yaml").read_text())
    cfg["cluster"]["component_placement"] = {"actor,env,rollout": spec.get("actor_placement", "0")}
    cfg["runner"].update(max_steps=spec["steps"], max_epochs=-1,
                         val_check_interval=spec["checkpoint_interval"], save_interval=spec["checkpoint_interval"])
    cfg["runner"]["logger"].update(log_path=str(root / "value"), experiment_name="piper_value_validation")
    cfg["data"].update(tag=TAG, action_dim=14, action_horizon=50,
                       robot_type="piper_bimanual", model_type="pi05", do_augment=False,
                       return_min=return_min, return_max=return_max,
                       train_num_workers=spec.get("train_workers", 4), eval_num_workers=0, prefetch_factor=2,
                       train_data_paths=[dict(dataset_path=str(root / "train"), type="rollout", weight=1.,
                                              robot_type="piper_bimanual", model_type="pi05")],
                       eval_data_paths=[])
    cfg["actor"].update(micro_batch_size=spec["micro_batch_size"], global_batch_size=spec["batch_size"], seed=spec["seed"])
    cfg["actor"]["model"].update(siglip_path=spec["siglip"], gemma3_path=spec["gemma"],
        tokenizer_path=spec["gemma"], action_dim=14, action_horizon=50, critic_expert_variant="gemma_1m",
        freeze_vision_encoder=False, freeze_vlm=False, precision=spec.get("parameter_precision", "bf16"))
    if "compute_precision" in spec:
        cfg["actor"]["fsdp_config"]["mixed_precision"] = dict.fromkeys(
            ("param_dtype", "reduce_dtype", "buffer_dtype"), spec["compute_precision"])
    cfg["actor"]["optim"].update(lr_warmup_steps=spec.get("warmup_steps", 50), total_training_steps=spec["steps"])
    (config_dir / "value.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    write_json(identity_path, identity)
    print("Prepared value-only experiment", identity, flush=True)


def device_tree(value, device):
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: device_tree(v, device) for k, v in value.items()}
    return value


def metrics(target, prediction):
    target, prediction = np.asarray(target), np.asarray(prediction)
    if target.ndim != 1 or prediction.shape != target.shape or not len(target):
        raise ValueError("Expected nonempty, aligned one-dimensional targets and predictions")
    if not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError("Non-finite targets or predictions")
    error = prediction - target
    variance = float(np.sum((target - target.mean()) ** 2))
    return dict(n=len(target), mae=float(abs(error).mean()), rmse=float(np.sqrt(np.mean(error ** 2))),
                r2=float(1 - np.sum(error ** 2) / variance) if variance else None,
                bias=float(error.mean()))


def checkpoint_diagnostics(rows):
    """Balance outcomes explicitly; terminal calibration is a separate metric."""
    values, terminals = [], []
    groups = {}
    for success in (True, False):
        subset = [r for r in rows if r["success"] == success]
        end = [r for r in subset if r["frame"] == r["length"] - 1]
        if not subset or not end:
            raise ValueError("Both outcomes and their terminal frames are required")
        error = metrics([r["target"] for r in subset], [r["prediction"] for r in subset])
        terminal_error = metrics([r["target"] for r in end], [r["prediction"] for r in end])
        values.append(error["mae"]); terminals.append(terminal_error["mae"])
        groups["success" if success else "failure"] = dict(value=error, terminal=terminal_error,
            terminal_prediction=float(np.mean([r["prediction"] for r in end])),
            terminal_target=float(np.mean([r["target"] for r in end])))
    gap = groups["success"]["terminal_prediction"] - groups["failure"]["terminal_prediction"]
    target_gap = groups["success"]["terminal_target"] - groups["failure"]["terminal_target"]
    return dict(outcomes=groups, balanced_value_mae=float(np.mean(values)),
                balanced_terminal_mae=float(np.mean(terminals)), terminal_gap=gap, terminal_target_gap=target_gap,
                terminal_gap_ratio=gap / target_gap if target_gap else None,
                balanced_selection_score=float((np.mean(values) + np.mean(terminals)) / 2))


def attach_advantages(rows, horizon):
    """Exact n-step TD residual; Monte Carlo targets supply rewards, not a quality label."""
    lookup = {(r["episode"], r["frame"]): r for r in rows}
    for row in rows:
        following = row["frame"] + horizon
        if following >= row["length"]:
            reward, next_value = row["target"], 0.
        else:
            next_row = lookup.get((row["episode"], following))
            if next_row is None:
                if row["primary"] or row["chunk_admissible"]:
                    raise ValueError("Missing exact next-state prediction for an audited chunk")
                continue
            reward, next_value = row["target"] - next_row["target"], next_row["prediction"]
        row.update(advantage=reward + next_value - row["prediction"], reward_sum=reward,
                   value_next=next_value, next_frame=following if following < row["length"] else None)
    return rows


def evaluate(root, spec, quick=False):
    import torch
    from hydra import compose, initialize_config_dir
    from torch.utils.data import DataLoader, Subset
    from rlinf.data.datasets.recap.value_dataset import ValueDataset
    from rlinf.models.embodiment.value_model.recap import get_model
    from rlinf.models.embodiment.value_model.recap.data_collator import ValueDataCollator
    from rlinf.models.embodiment.value_model.recap.processing import ValueProcessor

    normalization = json.loads((root / "normalization.json").read_text())
    scale = normalization["scale"]
    with initialize_config_dir(version_base="1.1", config_dir=str(root / "configs")):
        cfg = compose(config_name="value")
    torch.manual_seed(42)
    model = get_model(cfg.actor.model).cuda().eval()
    if spec.get("compute_precision") == "bf16":
        model = model.bfloat16()
    processor = ValueProcessor(max_token_len=200, tokenizer_name_or_path=spec["gemma"], do_augment=False)
    collator = ValueDataCollator(processor=processor, train=False)
    datasets, metadata, indices = {}, {}, {}
    horizon = spec.get("advantage_horizon", 0)
    cache_forward_errors = []
    for split in ("train", "heldout"):
        datasets[split] = ValueDataset(dataset_path=str(root / split), robot_type="piper_bimanual", model_type="pi05",
            action_dim=14, action_horizon=50, tag=TAG, return_min=normalization["return_min"],
            return_max=normalization["return_max"])
        metadata[split], indices[split] = [], []
        offset = 0
        episodes = spec["train_episodes" if split == "train" else "heldout_episodes"]
        for new, original in enumerate(episodes):
            table = pq.read_table(root / split / f"data/chunk-000/episode_{new:06d}.parquet")
            # Uniform sampling covers the entire episode, including its terminal.
            count = min(len(table), 24 if quick else max(24, (len(table) + 14) // 15))
            primary = set(np.unique(np.linspace(0, len(table) - 1, count).round().astype(int)).tolist())
            with np.load(Path(spec["dataset"]) / f"meta/recap/episode_{original:06d}.npz", allow_pickle=False) as a:
                annotation = RecapEpisode.from_payload(a)
                intervention = annotation.intervention
                admissible = set(annotation.chunk_starts(horizon).tolist()) if horizon else set()
                required = primary | admissible
                selected = sorted(required | {f + horizon for f in required if horizon and f + horizon < len(table)})
                if horizon and split == "train":
                    # Upstream's quantile is fitted to every training frame,
                    # before the policy loader rejects incomplete action chunks.
                    selected = list(range(len(table)))
                for frame in selected:
                    metadata[split].append(dict(episode=original, frame=int(frame), length=len(table),
                        success=bool(table["is_success"][-1].as_py()), human=bool(intervention[frame]),
                        primary=frame in primary, chunk_admissible=frame in admissible,
                        owner=str(annotation.owner[frame]), epoch=int(annotation.epoch[frame])))
            indices[split].extend((offset + np.asarray(selected)).tolist())
            offset += len(table)

    def predict(split):
        loader = DataLoader(Subset(datasets[split], indices[split]), batch_size=8, shuffle=False,
                            num_workers=4, collate_fn=collator)
        predictions, targets, modes, deviations = [], [], [], []
        with torch.inference_mode():
            for batch in loader:
                batch = device_tree(batch, "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = model(observation=batch["observation"], target_values=batch["target_values"])
                    if not predictions:
                        cached = model.predict(batch["observation"]).predicted_values
                        difference = float((cached.float() - result.predicted_values.float()).abs().max())
                        cache_forward_errors.append(difference)
                        if difference > .02:
                            raise ValueError("Value inference cache and training forward disagree")
                predictions.extend(result.predicted_values.float().cpu().tolist())
                targets.extend(batch["target_values"].cpu().tolist())
                probs, atoms = result.probs.float(), result.atoms.float()
                modes.extend(atoms[probs.argmax(-1)].cpu().tolist())
                deviations.extend(torch.sqrt((probs * (atoms[None, :] - result.predicted_values[:, None]) ** 2).sum(-1)).cpu().tolist())
        rows = [dict(meta, target=float(t), prediction=float(p), prediction_mode=float(m), prediction_std=float(d))
                for meta, t, p, m, d in zip(metadata[split], targets, predictions, modes, deviations, strict=True)]
        return attach_advantages(rows, horizon) if horizon else rows

    checkpoints = sorted((root / "value/piper_value_validation/checkpoints").glob("global_step_*/actor/model_state_dict/full_weights.pt"),
                         key=lambda p: int(p.parents[2].name.split("_")[-1]))
    if not checkpoints:
        raise FileNotFoundError("No saved value checkpoint")
    scores = []
    for path in checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state, strict=True)
        del state
        rows = predict("heldout")
        primary_rows = [r for r in rows if r["primary"]]
        score = metrics([r["target"] for r in primary_rows], [r["prediction"] for r in primary_rows])
        step = int(path.parents[2].name.split("_")[-1])
        scores.append(dict(step=step, checkpoint=str(path), **score, **checkpoint_diagnostics(primary_rows)))
        write_json(root / f"heldout_step_{step}.json", rows)
        print("Value checkpoint validation", scores[-1], flush=True)
    selection_key = "balanced_selection_score" if spec.get("selection") == "balanced_value_and_terminal_mae" else "mae"
    best = min(scores, key=lambda s: s[selection_key])
    model.load_state_dict(torch.load(best["checkpoint"], map_location="cpu", weights_only=False), strict=True)
    audit_rows = predict("train") + json.loads((root / f"heldout_step_{best['step']}.json").read_text())
    for row in audit_rows:
        row["split"] = "train" if row["episode"] in spec["train_episodes"] else "heldout"
        row["target_raw"] = row["target"] * scale
        row["prediction_raw"] = row["prediction"] * scale
    if horizon:
        chunks = [r for r in audit_rows if r["chunk_admissible"]]
        training_advantages = [r["advantage"] for r in audit_rows if r["split"] == "train"]
        threshold = float(np.quantile(training_advantages, .7))
        for row in chunks:
            row["advantage_positive"] = row["advantage"] >= threshold
            row["human_condition_override"] = row["human"]
        stability = None
        if len(scores) >= 2:
            prior = json.loads((root / f"heldout_step_{scores[-2]['step']}.json").read_text())
            recent = json.loads((root / f"heldout_step_{scores[-1]['step']}.json").read_text())
            a = {(r["episode"], r["frame"]): r["advantage"] for r in prior if r["chunk_admissible"]}
            b = {(r["episode"], r["frame"]): r["advantage"] for r in recent if r["chunk_admissible"]}
            common = sorted(a.keys() & b.keys())
            if common:
                stability = dict(steps=[scores[-2]["step"], scores[-1]["step"]], n=len(common),
                    zero_sign_agreement=float(np.mean([(a[k] >= 0) == (b[k] >= 0) for k in common])),
                    selected_threshold_agreement=float(np.mean([(a[k] >= threshold) == (b[k] >= threshold) for k in common])))
        write_json(root / "chunk_advantages.json", chunks)
        write_csv(root / "chunk_advantages.csv", chunks)
        write_json(root / "advantage_summary.json", dict(horizon=horizon, threshold=threshold,
            threshold_scope="All training frames, matching upstream quantile; no heldout values in quantile",
            threshold_count=len(training_advantages),
            last_two_checkpoint_label_stability=stability,
            per_owner_outcome={f"{split}/{outcome}/{owner}": dict(n=len(part),
                mean=float(np.mean([r["advantage"] for r in part])),
                median=float(np.median([r["advantage"] for r in part])),
                positive_fraction=float(np.mean([r["advantage_positive"] for r in part])))
                for split in ("train", "heldout") for outcome in ("success", "failure") for owner in ("policy", "human")
                if (part := [r for r in chunks if r["split"] == split and
                             r["success"] == (outcome == "success") and r["owner"] == owner])},
            chunk_counts={split: sum(r["split"] == split for r in chunks) for split in ("train", "heldout")},
            limitations="TD residuals have no independent action-quality ground truth. Human interventions are not automatically good-quality verification labels."))
    rows = [r for r in audit_rows if r["primary"]]
    write_json(root / "predictions.json", rows)
    write_json(root / "inference_audit.json", dict(cache_forward_max_abs_error=max(cache_forward_errors)))
    finalize(root, spec)


def finalize(root, spec):
    """Render CPU-only reports from completed predictions without repeating inference."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    normalization = json.loads((root / "normalization.json").read_text())
    rows = json.loads((root / "predictions.json").read_text())
    write_csv(root / "predictions.csv", rows)
    chunks_path = root / "chunk_advantages.json"
    if chunks_path.exists():
        write_csv(root / "chunk_advantages.csv", json.loads(chunks_path.read_text()))
    scores = []
    for path in sorted(root.glob("heldout_step_*.json"), key=lambda p: int(p.stem.split("_")[-1])):
        primary_rows = [r for r in json.loads(path.read_text()) if r["primary"]]
        step = int(path.stem.split("_")[-1])
        scores.append(dict(step=step,
            checkpoint=str(root / f"value/piper_value_validation/checkpoints/global_step_{step}/actor/model_state_dict/full_weights.pt"),
            **metrics([r["target"] for r in primary_rows], [r["prediction"] for r in primary_rows]),
            **checkpoint_diagnostics(primary_rows)))
    selection_key = "balanced_selection_score" if spec.get("selection") == "balanced_value_and_terminal_mae" else "mae"
    best = min(scores, key=lambda s: s[selection_key])
    heldout = [r for r in rows if r["split"] == "heldout"]
    cached = { (r["episode"], r["frame"]): r["prediction"] for r in json.loads((root / f"heldout_step_{best['step']}.json").read_text()) }
    if any(cached.get((r["episode"], r["frame"])) != r["prediction"] for r in heldout):
        raise ValueError("Saved predictions do not match the selected checkpoint")
    audit_path = root / "inference_audit.json"
    inference_audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    groups = {}
    for split in ("train", "heldout"):
        selected = [r for r in rows if r["split"] == split]
        target = [r["target"] for r in selected]
        groups[split] = dict(model=metrics(target, [r["prediction"] for r in selected]),
            constant_baseline=metrics(target, np.full(len(target), normalization["training_mean"])),
            elapsed_frame_baseline=metrics(target, np.clip(np.polyval(normalization["elapsed_frame_coefficients"],
                                             [r["frame"] for r in selected]), -1, 0)))
    events = {}
    event_records = {}
    nonfinite_diagnostics = {}
    for path in (root / "value").rglob("events.out.tfevents.*"):
        accumulator = EventAccumulator(str(path), size_guidance={"scalars": 0}); accumulator.Reload()
        for tag in accumulator.Tags()["scalars"]:
            values = accumulator.Scalars(tag)
            bad = sum(not np.isfinite(e.value) for e in values)
            if bad and any(key in tag for key in ("loss", "grad_norm", "predicted_value_mean")):
                raise ValueError(f"Non-finite core training metric: {tag}")
            if bad:
                nonfinite_diagnostics[tag] = nonfinite_diagnostics.get(tag, 0) + bad
            for event in values:
                if not np.isfinite(event.value):
                    continue
                records = event_records.setdefault(tag, {})
                previous = records.get(event.step)
                if previous is None or event.wall_time >= previous[0]:
                    records[event.step] = (event.wall_time, float(event.value))
    events = {tag: [[int(step), value] for step, (_, value) in sorted(records.items())]
              for tag, records in event_records.items()}
    write_json(root / "training_metrics.json", events)
    write_json(root / "validation_summary.json", dict(selected_checkpoint=best, checkpoints=scores,
        groups=groups, normalization=normalization, nonfinite_diagnostics=nonfinite_diagnostics,
        checkpoint_loading="strict=True for every evaluated checkpoint",
        per_episode={str(episode): dict(split=next(r["split"] for r in rows if r["episode"] == episode),
            success=next(r["success"] for r in rows if r["episode"] == episode),
            **metrics([r["target"] for r in rows if r["episode"] == episode],
                      [r["prediction"] for r in rows if r["episode"] == episode]))
                     for episode in sorted({r["episode"] for r in rows})},
        selection=f"Lowest heldout {selection_key}; heldout is validation, not an untouched test set",
        calibration=checkpoint_diagnostics([r for r in rows if r["split"] == "heldout"]),
        inference_forward_cache_max_abs_error=inference_audit.get("cache_forward_max_abs_error"),
        training_metric_merge="Latest wall-time value per tag and step after checkpoint resume",
        limitations=["19 episodes, only 3 failures; validation has only 1 failure",
                     "Frame errors are correlated; do not treat sampled frames as independent trials",
                     "Original RECAP value inputs are RGB images and task text; no outcome or frame index input",
                     "Return predicts continuation under mixed policy/human collection, not unassisted policy success",
                     "No policy finetuning or robot execution performed"]))
    print("Value validation complete", groups, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "evaluate", "finalize"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.root = args.root.resolve()
    spec = json.loads((args.root / "spec.json").read_text())
    if args.phase == "prepare":
        prepare(args.root, spec)
    elif args.phase == "evaluate":
        evaluate(args.root, spec, args.quick)
    else:
        finalize(args.root, spec)


if __name__ == "__main__":
    main()
