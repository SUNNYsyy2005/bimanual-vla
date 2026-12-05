# ACT training and local inference

ACT uses the standard LeRobot action chunking model. This integration supports
one task per checkpoint, three RGB cameras, and absolute 14D bimanual joint
targets with opening fractions for both grippers. It uses LeRobot v2.1 data
such as `mix1129_perfect_incomplete_dagger_20261204`. ACT uses the target
alignment already recorded in the dataset. The model takes images and joints
as input, so the client's instruction field does not change its task.

## Environment

Use a dedicated Conda environment with Python 3.10 or 3.11 and LeRobot
`0.3.3`. Install the repository's normal client dependencies if this is the
client environment. For an RTX 5060, install a PyTorch build with `sm_120`
support. For example:

```bash
conda create -n bimanual-act python=3.11
conda activate bimanual-act
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install lerobot==0.3.3
```

Before using CUDA, confirm `torch.cuda.get_arch_list()` includes `sm_120`
on an RTX 5060. A CUDA build for another GPU may work on training machines.
Training uses the torchvision ImageNet ResNet-18 initialization by default.
Cache it on the training target or use `--random-backbone` for an offline
random initialization. Inference reads all weights and normalization buffers
from the checkpoint.

## Train

For Dashboard submission, set `act_python` to the absolute path to the ACT
Conda interpreter. Use the top-level setting for the standalone 4×4090
machine or the setting under `cluster_targets.<target>` for Slurm. A Slurm
target also needs its existing `dashboard_repo` checkout updated to this
version and the dataset staged using the Dashboard dataset sync action. The
ACT form is in the real-robot Dashboard's training page and submits one GPU.
ACT uses the stored state and action statistics and ImageNet camera
normalization. It does not require an OpenPI norm task.

Inside a Slurm allocation, or on a standalone GPU workstation, the equivalent
command is:

```bash
python -m bimanual_vla.training.act \
  --dataset /path/to/lerobot/mix1129_perfect_incomplete_dagger_20261204 \
  --output /path/to/checkpoints/act/folding-box \
  --mode new --steps 30000 --batch-size 8 --chunk-size 50 --save-interval 1000
```

Run the command via `srun` inside the job script on a Slurm target. Checkpoints
are published after both training state and inference weights are written. Use
`--mode resume` with the same dataset, output, batch size and chunk size to continue from
the latest saved step. `--steps` is the total training target. The Dashboard
shows training logs and the paths of saved checkpoints.

## Run on the client's GPU

Copy the selected `checkpoints/<step>/pretrained_model` directory to the
client. From the repository root, start the client in the ACT Conda
environment:

```bash
python -m bimanual_vla.deployment.client \
  --arm-mode bimanual --arm-side both --output-mode joint \
  --hardware-config /path/to/hardware.json \
  --local-act-checkpoint /path/on/client/to/pretrained_model --local-act-device cuda
```

You can set the checkpoint in `BIMANUAL_VLA_LOCAL_ACT_CHECKPOINT` and the
device in `BIMANUAL_VLA_LOCAL_ACT_DEVICE`. The client validates the checkpoint
contract and uses its existing camera, action queue and execution checks.
The command above leaves motion disabled. Use the usual explicit
`--allow-execution` after verifying actions in shadow mode. A policy
server is unnecessary for this mode.
