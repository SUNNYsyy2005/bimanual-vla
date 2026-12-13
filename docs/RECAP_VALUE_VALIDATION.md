# Value-only RECAP validation

This workflow trains RLinf's RECAP value model and produces an offline review.
It does not train a policy or connect to robot hardware. Dataset sources remain
read-only; return sidecars and reindexed train/validation views live in a separate
experiment directory.

The first real-data pilot uses `recap_pick_place_20261105`: 19 episodes, 16 success
and 3 failure. Episodes `[2, 8, 15, 18]` are held out for validation. The other 15
episodes are used for training. Splitting whole episodes prevents adjacent-frame
leakage; this small, related collection does not establish generalization to new
scenes or tasks.

## Run

Use the dedicated Conda environment documented in [the environment guide](../tools/recap/README.md).
The upstream snapshot is pinned to `061c4cce80bbab998ef90585475d3f51290a2dfa`,
with the checked Piper adapters from `scripts/setup_recap_backend.py`.
The pilot explicitly selects PyAV for video decoding in its private source copy,
because the installed TorchCodec cannot find its FFmpeg shared libraries.

Prepare `spec.json` in a new experiment directory, recording the source dataset,
disjoint episode IDs, model asset paths, training steps, checkpoint interval,
micro/global batch sizes, failure reward and seed. Keep this file and the actual
resolved Hydra configuration alongside the results.

Inside a GPU allocation, with `REPO_PATH` pointing to that private upstream source
and both it and this repository on `PYTHONPATH`:

```bash
python -m tools.recap.value_validation prepare --root "$VALIDATION_ROOT"
python "$REPO_PATH/examples/offline_rl/advantage_labeling/recap/train_value.py" \
  --config-path "$VALIDATION_ROOT/configs" --config-name value
python -m tools.recap.value_validation evaluate --root "$VALIDATION_ROOT"
```

On the H100/H200 cluster, submit these commands with `sbatch`, using `srun` inside
the script. The first pilot requests one H100 and runs 600 optimizer steps with a
global batch of 16, saving every 200 steps. It initializes from the real SigLIP2
and Gemma3 weights, without resuming the earlier synthetic-data checkpoint.

Download the resulting JSON/CSV files and render the review locally:

```bash
python -m tools.recap.render_value_review \
  --root output/recap_value_validation_20261106 \
  --dataset datasets/recap_exports_20261106/recap_pick_place_20261105 \
  --merge-report datasets/recap_exports_20261106/merge_report.json
```

Open `review/index.html`. It includes video seeking linked to the value curve,
human-control shading, heldout plots, and training curves. Sampled predictions
are also available in `predictions.csv`. The default evaluation samples each
complete episode approximately twice per second and includes both endpoints;
it is not a full-frame evaluation.

## Interpretation

The target is the observed remaining return: -1 per recorded frame, terminal
success reward 0 and terminal failure reward -300. Normalize by the absolute
minimum return in the **training** split; apply that same scale to validation.
Higher values mean better expected remaining return, not a success probability.
A long successful continuation can have a lower value than a short failed one.

The native value inputs are three RGB views and the instruction. Neither the
episode outcome nor frame index enters the model. Human corrections retain the
actual episode outcome for value targets. Forcing interventions positive belongs
to later policy conditioning; it does not turn their value targets into success.

Native RLinf `train/mae` measures distance to the most likely categorical bin.
The validation MAE in this report instead measures the error of the expected
categorical value used during inference; compare these metrics with care.

Compare heldout prediction error with the training-mean constant and a linear
elapsed-frame baseline, both fitted only on training labels. Check per-episode
curves as well as aggregates, especially the heldout failure and transitions into
and out of human control. Frame samples are correlated and are not independent
success/failure trials.

The checkpoint with lowest validation MAE is selected from the saved checkpoints.
Those same heldout episodes are therefore **validation**, not an untouched final
test. Only one heldout failure is available. Values describe continuation under
the policy/human mixture used during collection, so they cannot directly prove
unassisted policy success or identify every incorrect action.

## Second-round diagnostic

For this small dataset, use **one GPU by default**. The second run was initially
allocated four H100s to reduce latency; this was excessive for the dataset size.
After the operator raised the issue, that job was cancelled and the complete
step-1000 checkpoint was resumed on one H100, initially targeting step 1500.
The original 2500-step specification is a maximum budget, not a claim that all
2500 steps were executed. Record the actual jobs and stopping step in
`execution_stages.json`. Changing world size changes sample order; do not claim
bitwise equivalence to uninterrupted training.

The second round uses failure reward -3000, above the maximum training episode
length of 1902 frames. The normalized support is derived from the failure penalty
plus that maximum training length: raw returns in `[-4901, 0]` map into `[-1, 0]`.
This is a train-only bound, rather than a range inferred from heldout outcomes.
Check both splits against it to prevent silent clipping. The second round also
uses FP32 training parameters/optimizer state with BF16 compute, keeping global
batch 32 across the change from four GPUs to one.

Checkpoint selection weights outcome-balanced whole-trajectory value MAE and
outcome-balanced terminal MAE equally. Checkpoint selection still uses the same
four validation episodes, not an independent test set. Report terminal predicted
separation divided by target separation; raw normalized MAEs across rounds with
different rewards and normalization are not directly comparable.

The extended audit evaluates exact `t+50` states and terminal bootstrapping for
50-step TD advantages. It evaluates every training frame to fit the same
top-30-percent quantile rule as upstream, then displays complete admitted chunks.
Chunks crossing a handoff, an invalid command, or a control gap are excluded
from the policy-chunk review. The exported `chunk_advantages.csv` is a diagnostic;
it does not install new policy-training labels in the source dataset.

An exact observed-return predictor would have zero TD residual even on a failed
trajectory. Consequently, observed returns do not supply independent ground
truth for the sign of action advantage, and intervention flags do not prove a
correction was good. Review suspected bad actions and recovery segments against
video before interpreting the advantages as suitable policy supervision.

Use `--previous-root output/recap_value_validation_20261106` when rendering round
two to include the terminal-calibration comparison. The report includes the
categorical value's mean, mode and standard deviation; the mean is the value
actually used for RECAP inference.

Round two stopped at 1500 steps and did not establish improved failure calibration.
The interactive review and raw reports are generated under
`output/recap_value_validation_round2_20261106` when that experiment output is
available. All GPUs were released; no extension was launched.

If GPU inference has completed and `predictions.json`, checkpoint predictions and
TensorBoard events are already saved, recover reporting without rerunning GPU
work:

```bash
python -m tools.recap.value_validation finalize --root "$VALIDATION_ROOT"
```

This phase only reads saved predictions and logs and writes reports. Optional CSV
fields use the union of row keys. A missing persisted cache-equivalence maximum
is reported as null, rather than inferred or fabricated during recovery.
