<div align="center">

# Bimanual VLA

**Piper robot learning · remote VLA policies · local ACT inference · Robot-Use Agent research**

<p>
  <a href="https://github.com/SUNNYsyy2005/bimanual-vla/stargazers"><img alt="GitHub Stars" src="https://img.shields.io/github/stars/SUNNYsyy2005/bimanual-vla?style=flat&logo=github&color=yellow" /></a>
  <a href="https://github.com/SUNNYsyy2005/bimanual-vla/releases/tag/v2.0.0"><img alt="Release v2.0.0" src="https://img.shields.io/badge/Release-v2.0.0-08796f" /></a>
  <a href="https://github.com/SUNNYsyy2005/bimanual-vla/blob/master/LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-D22128.svg" /></a>
  <a href="https://github.com/SUNNYsyy2005/bimanual-vla/blob/master/docs/INSTALLATION.md"><img alt="Python" src="https://img.shields.io/badge/Python-3.10%20%2F%203.11-3776AB?logo=python&logoColor=white" /></a>
  <a href="https://github.com/SUNNYsyy2005/bimanual-vla/blob/master/docs/INSTALLATION.md"><img alt="Ubuntu" src="https://img.shields.io/badge/Ubuntu-22.04-E95420?logo=ubuntu&logoColor=white" /></a>
  <a href="https://github.com/huggingface/lerobot"><img alt="LeRobot dataset v2.1" src="https://img.shields.io/badge/LeRobot%20dataset-v2.1-FFD21E" /></a>
  <a href="https://github.com/Physical-Intelligence/openpi"><img alt="OpenPI" src="https://img.shields.io/badge/OpenPI-pi0%20%7C%20pi0.5-6C5CE7" /></a>
  <a href="#real-robot-deployment"><img alt="RTC" src="https://img.shields.io/badge/Deployment-RTC_%2B_Ruckig-2E8B57" /></a>
</p>

<p>
  <a href="https://github.com/SUNNYsyy2005/bimanual-vla/releases/tag/v2.0.0"><strong>v2.0.0 packages</strong></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/SUNNYsyy2005/pi05_pick_place_clean_joint_20261025_12k_rtc12_20261206/resolve/main/media/pick-place-real-robot-20261210.mp4"><strong>Video Demo</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/SUNNYsyy2005/bimanual-vla/blob/master/docs/README.md"><strong>Documentation</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/SUNNYsyy2005/bimanual-vla/wiki"><strong>Wiki Guide</strong></a> &nbsp;·&nbsp;
  <a href="#released-models-and-datasets"><strong>Models & Datasets</strong></a> &nbsp;·&nbsp;
  <a href="#installation"><strong>Installation</strong></a> &nbsp;·&nbsp;
  <a href="#robot-use-agent-research"><strong>RUA research</strong></a>
</p>

<a href="https://huggingface.co/SUNNYsyy2005/pi05_pick_place_clean_joint_20261025_12k_rtc12_20261206/resolve/main/media/pick-place-real-robot-20261210.mp4">
  <img src="assets/demo.gif" width="720" alt="Real-robot Piper bimanual pick-and-place demonstration">
</a>
<br>
<sub>🎬 Real-robot pick-and-place with the December 2026 checkpoints · (4× speed) · <a href="https://huggingface.co/SUNNYsyy2005/pi05_pick_place_clean_joint_20261025_12k_rtc12_20261206/resolve/main/media/pick-place-real-robot-20261210.mp4">Watch original speed →</a></sub>

</div>

---

<details>
<summary><strong>📑 Table of Contents</strong></summary>

- [Overview](#overview)
- [Highlights](#highlights)
- [System Overview](#system-overview)
- [Robot-Use Agent Research](#robot-use-agent-research)
- [Hardware Setup](#hardware-setup)
- [Installation](#installation)
- [Data Collection](#data-collection)
- [Dataset Pipeline](#dataset-pipeline)
- [VLA Training](#vla-training)
- [Local ACT Inference](#local-act-inference)
- [Real-Robot Deployment](#real-robot-deployment)
- [Released Models and Datasets](#released-models-and-datasets)
- [Dashboard](#dashboard)
- [Project Layout](#project-layout)
- [Documentation](#documentation)
- [Testing](#testing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

</details>

## Overview

Bimanual VLA began with **vision-language-action (VLA)** policies that turn
camera views, robot state and a language instruction into motion on Piper arms.
We now also study **Robot-Use Agents (RUA)**. Our research asks how an agent
can use perception and motion tools to plan a task, check its progress and
recover when an action fails.

Choose a workflow based on what you want the robot to learn or what you want
to test.

| Goal | Workflow | Where it runs |
|---|---|---|
| Learn an instruction-conditioned task | [OpenPI π0 / π0.5](#vla-training) with joint or end-effector targets | A policy server sends action chunks to a single-arm or bimanual client |
| Repeat a specific two-arm task locally | [LeRobot ACT](#local-act-inference) with three RGB views and 14D joint targets | The robot workstation loads a checkpoint and runs inference locally |
| Explore tool-based planning | [Fast-RUA research](#robot-use-agent-research) with recorded or synthetic observations | A separate branch previews actions offline, without sending CAN commands |

The [v2.0.0 desktop packages](#installation) target Ubuntu 22.04 on amd64. See the [release notes](docs/releases/v2.0.0.md) for installation and validation details.
For the source workflow, start with the [installation guide](docs/INSTALLATION.md).

## Highlights

- **Robot console.** Configure devices once, collect or replay demonstrations,
  preview wrist and overhead cameras during inference, and review synchronized
  recordings in the analysis view.
- **Teleoperation and intervention.** Collect with leader arms or Quest VR.
  VR RECAP lets an operator take over and resume a policy while recording
  intervention boundaries and outcome labels.
- **Training and evaluation.** Export validated LeRobot v2.1 datasets, fine-tune
  OpenPI policies, train ACT, and manage simulation RL runs with RLinf. The
  Dashboard tracks dataset copies, jobs, metrics, checkpoints and evaluation videos.
- **Shared execution checks.** The client validates the action contract,
  observation freshness, motion limits and operator authorization before
  issuing commands. Compatible remote policies can use real-time chunking (RTC).

<details>
<summary><strong>What was validated on hardware?</strong></summary>

The v1.0.0 real-robot tests covered joint and end-effector policy execution.
On November 6, 2026, the operator confirmed that the previously observed
jitter had been resolved in the tested configuration. See the
[v1.0.0 release notes](docs/releases/v1.0.0.md) for the scope and known issues,
including initialization after hardware zero recalibration. The video above
shows the December 2026 π0.5 pick-and-place run. These results apply to the
tested policies and hardware settings. ACT and the RUA research branch have
separate validation requirements.

</details>

## System Overview

![Piper demonstrations feed remote OpenPI and local ACT policies. Both paths share a robot client. The Fast-RUA research branch previews tool calls offline.](assets/architecture_v2.svg)

The Dashboard manages data and jobs across the robot workstation, policy server
and optional Slurm cluster. During execution, the robot client owns the hardware
connection. It can receive action chunks over WebSocket or compute them locally
from an ACT checkpoint.

## Robot-Use Agent Research

We are investigating how a **Robot-Use Agent** can use perception tools,
inspect the results of an action and decide what to do next. The experimental
`feat/rua` branch connects the [Fast-RUA](https://github.com/roboterax/Fast-RUA)
Python interface to a Piper adapter. Its offline preview accepts a 20D
bimanual end-effector observation and calibrated base and tool transforms.
For example, a relative `robot.goto("left", by=[0, 0, 0.02])` call updates
the virtual pose and records a 14D action relative to the preceding state.

The preview uses ideal endpoints. It cannot establish physical reachability,
collision clearance or grasp success. **SAM 3 perception and closed-loop agent
planning remain research goals.** The Ubuntu packages do not enable agent
control of the robot.

## Hardware Setup

### Robot and Sensors

| Component | Configuration |
|---|---|
| Robot | Piper robotic arm, single-arm or bimanual |
| Kinematics | 6 revolute joints per arm plus gripper |
| End effector | Piper gripper, approximately `0.00-0.07 m` opening range |
| Control | Piper SDK over SocketCAN at `1 Mbit/s` |
| Overhead camera | Intel RealSense D435i, third-person RGB view |
| Wrist cameras | Intel RealSense D405, one RGB view per active wrist |
| Collection rate | Configurable; GUI defaults to `30 FPS`, teleoperation CLI to `20 FPS` |
| Policy / command rate | Default `20 Hz` reference updates and `100 Hz` Ruckig command publication |

### Compute

| Role | Typical Platform | Responsibility |
|---|---|---|
| Robot workstation | Ubuntu 22.04, x86_64 | CAN control, camera capture, GUI, remote policy client and optional local ACT inference |
| Policy & Dashboard server | NVIDIA RTX 4090 workstation | Multi-node data management, Policy inference, telemetry |
| Training cluster | NVIDIA H100 / H200 with Slurm | Multi-GPU fine-tuning and evaluation |

> ROS, ROS2, gRPC, and EtherCAT are not required by the current stack.

## Installation

### Ubuntu desktop packages

Use the [v2.0.0 GitHub Release](https://github.com/SUNNYsyy2005/bimanual-vla/releases/tag/v2.0.0)
for Ubuntu 22.04 amd64. The console includes its own Python runtime, Piper SDK
and RealSense libraries. You can collect data and use a remote policy without
installing the ACT package or a local NVIDIA driver.

| Package | Purpose |
|---|---|
| `bimanual-vla_2.0.0_amd64.deb` | Robot console, capture, replay, analysis and remote inference |
| `bimanual-vla-act_2.0.0_amd64.deb` | Optional local ACT runtime with LeRobot, PyTorch and CUDA user-space libraries |

For ACT, put `join-act.sh`, `SHA256SUMS` and both
`bimanual-vla-act_2.0.0_amd64.deb.part-00` and
`bimanual-vla-act_2.0.0_amd64.deb.part-01` in one directory. Run
`bash join-act.sh` there to reconstruct the ACT package. See the
[Ubuntu packaging guide](packaging/ubuntu/README.md) for installation and checks.

The host provides SocketCAN, USB permissions and the NVIDIA driver for CUDA
inference. Keep model weights outside the application directory. Quest
teleoperation also requires the headset setup described below.

**Windows scope.** The [experimental Windows viewer](packaging/windows/)
supports offline playback of NPZ episodes. Use Ubuntu for robot control and ACT inference.

### Source setup

The shell examples below assume a source checkout and the corresponding
environment. For the desktop packages, launch the console from the application menu.

```bash
git clone https://github.com/SUNNYsyy2005/bimanual-vla.git
cd bimanual-vla

conda create -n dual_arm python=3.10.20 -y
conda activate dual_arm
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

bin/bimanual-vla --help
```

System packages, SocketCAN activation, RealSense selection, OpenPI setup,
Dashboard configuration, Slurm, verification, and troubleshooting are covered
in the [complete installation guide](docs/INSTALLATION.md).

## Data Collection

<p align="center">
  <img src="assets/collection_gui.png" width="100%" alt="Piper collection GUI with overhead and wrist camera views">
</p>

The collection application provides device discovery, live multi-camera
preview, task metadata, robot feedback, episode controls, replay, and direct
conversion/upload. It supports single-arm and bimanual collection, master/slave
teleoperation, Quest VR control, overhead plus wrist RGB streams, and
success/failure labeling.

```bash
# Launch the GUI
conda activate dual_arm
bash start_gui.sh

# Or use CLI for bimanual teleoperation
bin/bimanual-vla teleop-bimanual --record --schema joint
```

See the [GUI operation guide](docs/collection/GUI_OPERATION_GUIDE.md) and
[data collection guide](docs/collection/DATA_COLLECTION_GUIDE.md) before
connecting hardware.

<details>
<summary><strong>🎮 Quest VR Teleoperation</strong></summary>

Quest teleoperation uses the official Quest APK, ADB, the Quest project IK
solver, and the existing Piper `JointCtrl` connection. It does not require ROS
or a second robot-control process. Install the APK, enable Quest Developer Mode
and USB debugging, connect the headset by USB, and verify that `adb devices`
shows an authorized device.

In the collection GUI, choose `quest_vr` as the control source, select the ADB
serial, and connect the robot devices. Hold left `Y` or right `B` to engage an
arm; release the clutch to hold the current pose and press again to re-anchor.
The trigger controls gripper opening (`1 - trigger`). The GUI's VR input panel
shows tracking, button, and trigger values.

See the [Quest collection guide](docs/QUEST_COLLECTION.md) for the complete
setup and safety requirements.

</details>

<details>
<summary><strong>🕹️ VR RECAP Policy Interventions</strong></summary>

RECAP is enabled in the Model inference page with **Record human takeovers**.
The policy must use the canonical v3 `delivery` contract with local IK and the
Ruckig execution backend.

After the policy has connected and published its first command, control can be
switched:

- Click **Take over** in the RECAP panel, or press left-hand `X` once;
- Control the robot with the normal `Y`/`B` clutches and trigger;
- Click **Resume policy**, or release and press left-hand `X` once again.

After stopping inference, choose **Success**, **Failure**, or **Abort** before
starting the next run. Raw deployment recordings retain the full timeline for
audit. `recap-export` removes invalid handoff/hold intervals from the trainable
episode while preserving segment boundaries:

```bash
bin/bimanual-vla recap-export \
  deployment_runs/RUN_SUCCESS deployment_runs/RUN_FAILURE \
  --output datasets/recap_round_01 --fps 30
```

See the [RECAP guide](docs/RECAP.md) for export, upload, RLinf value/advantage
stages, and the required safety and labeling rules.

</details>

<details>
<summary><strong>🔄 Episode Preview and Hardware Replay</strong></summary>

<p align="center">
  <img src="assets/episode_replay.png" width="100%" alt="Episode replay controls with synchronized camera playback">
</p>

Recorded episodes support synchronized camera playback and supervised hardware
replay with joint or EEF commands. See the
[episode replay guide](docs/collection/EPISODE_HARDWARE_REPLAY.md).

</details>

## Dataset Pipeline

```text
Raw NPZ Episodes  ->  Contract Validation  ->  LeRobot v2.1
       ->  Dataset Inspection / Merge  ->  OpenPI or ACT Training
```

Each episode combines RGB observations, robot state, actions, language
instructions, and metadata. Supported v3 action contracts:

| Mode | Schema | Observation | Raw Action | Model Action |
|---|---|---:|---:|---:|
| Single arm | Joint | 7D | 7D | 7D |
| Bimanual | Joint | 14D | 14D | 14D |
| Single arm | Delivery | 10D | 10D | 7D |
| Bimanual | Delivery | 20D | 20D | 14D |

```bash
# Validate raw episodes
bin/bimanual-vla data-validate --input-dir episodes_piper_v21 --target-fps 20

# Export to LeRobot v2.1
bin/bimanual-vla data-export \
  --input-dir episodes_piper_v21 \
  --repo-id piper/piper_v1 \
  --root lerobot_datasets/piper_v1 --fps 20

# Validate the exported dataset
bin/bimanual-vla data-check lerobot_datasets/piper_v1
```

The authoritative field definitions are documented in the
[Piper data contract](docs/collection/PIPER_DATA_CONTRACT.md).

<details>
<summary><strong>📊 Client-side Trajectory and End-Effector Analysis</strong></summary>

<p align="center">
  <img src="assets/data_analysis.png" width="100%" alt="Joint trajectory analysis with predicted, measured, and executed signals">
  <img src="assets/eef_analysis.png" width="100%" alt="Left and right end-effector trajectories in the client analysis view">
</p>

The data-processing tab compares available measured, predicted, and sent
trajectories, marks chunk transitions, and visualizes both arms' EEF paths.

</details>

## VLA Training

The Dashboard offers two workflows for VLA training.

| Mode | Backend | Workflow |
|---|---|---|
| **SFT** | OpenPI `pi0` / `pi0.5` + LeRobot demonstrations | Normalization, train/test splits, configurable fine-tuning, FSDP, checkpointing, held-out evaluation |
| **RL** | RLinf + simulation environments | Launch profiles, rollout/training metrics, checkpoint management, evaluation videos |

```yaml
Input:
  Images: overhead RGB + wrist RGB views
  State: joint 7D/14D or end-effector 10D/20D
  Language: natural-language task instruction

Output:
  Action chunk: 50 x 7D or 50 x 14D
  Execution target: schema-dependent decoded action with safety checks
```

For SFT, the backend integrates OpenPI `pi0` and `pi0.5` with independently
configurable action-expert, language-model, and vision-encoder tuning. The
π0.5 path also supports training-time RTC prefix conditioning. FSDP can
distribute supported runs across multiple GPUs; H100/H200 jobs are submitted
through Slurm.

Download an OpenPI base checkpoint:

```bash
python -m scripts.models.download_openpi_checkpoint \
  --checkpoint gs://openpi-assets/checkpoints/pi05_base \
  --source auto --workers 16 --chunks-per-file 16
```

> **Note:** Training and Policy serving use a separate OpenPI Python 3.11
> environment. Follow the [installation guide](docs/INSTALLATION.md#9-openpi-policy-and-training-server)
> for the pinned upstream revision and server configuration.

## Local ACT Inference

[Action Chunking with Transformers (ACT)](docs/deployment/ACT.md) predicts
absolute joint and gripper targets. Each checkpoint controls one task,
regardless of the text in the instruction field.

1. Train on a compatible bimanual joint dataset with overhead, left wrist
   and right wrist RGB views. The real-robot Dashboard needs an `act_python`
   interpreter configured on the training target. See [ACT training and
   resume](docs/deployment/ACT.md#train) for the CLI and Dashboard settings.
2. Copy the complete `checkpoints/<step>/pretrained_model` directory to the
   robot workstation. Preserve the configuration, weights and action contract.
3. In **Model inference**, select bimanual operation, enable **Local ACT**,
   choose the checkpoint directory and select the device. Use CPU mode for
   offline checks. Leave **Allow execution** off while verifying observations
   and predicted actions.

ACT runs in the client without a separate policy server or model-side RTC.
See the [local CLI example](docs/deployment/ACT.md#run-on-the-clients-gpu)
for the equivalent command.

## Real-Robot Deployment

<p align="center">
  <img src="assets/inference_gui.png" width="100%" alt="Client inference GUI with RTC, reference planner, and device controls">
</p>

```text
Robot Workstation                         Policy Server
-----------------                        -----------------
RGB cameras + Piper state  --WebSocket->  OpenPI pi0 / pi0.5
RTC session and timing      --WebSocket->  Model-side RTC
Action queue + safety       <-WebSocket-- Timestamped action chunk
        |
        +-->  Reference updates --> Ruckig --> Validated Piper commands
```

For a **remote OpenPI policy**, start the Dashboard and policy service on the
inference server. Run the robot client in **shadow mode** first.

```bash
export BIMANUAL_VLA_POLICY_HOST="<policy-server-host>"

bin/bimanual-vla rtc-client \
  --host "$BIMANUAL_VLA_POLICY_HOST" \
  --port 8000 \
  --arm-mode bimanual \
  --arm-side both \
  --left-can serial:LEFT_CAN_SERIAL \
  --right-can serial:RIGHT_CAN_SERIAL \
  --cam-high-device serial:OVERHEAD_CAMERA_SERIAL \
  --cam-left-wrist-device serial:LEFT_WRIST_CAMERA_SERIAL \
  --cam-right-wrist-device serial:RIGHT_WRIST_CAMERA_SERIAL \
  --instruction "pick up the cube" \
  --hz 4 \
  --control-hz 20 \
  --rtc-enabled
```

> [!CAUTION]
> Real motion requires the local `--allow-execution` flag and valid robot,
> observation, and Policy state. Stale inputs, a contract mismatch, or a failed
> safety check block execution or trigger the configured hold/braking behavior.

<details>
<summary><strong>⚙️ Inference Timing and Execution Controls</strong></summary>

Policy inference, model action timing, reference updates, and actuator command
publication have separate clocks. Reference updates default to `--control-hz 20`;
the Ruckig backend publishes at `--servo-hz 100` by default. Model action timing
comes from Policy metadata (30 Hz for the released pick-and-place checkpoints)
unless explicitly overridden with `--action-hz`. The client supports two
inference scheduling modes:

- `--inference-trigger-mode periodic` (default): attempt a new inference at
  `--hz` (default 4 Hz), with at most one request in flight.
- `--inference-trigger-mode chunk_step --inference-trigger-step 10`: launch
  the next request when the accepted chunk reaches the specified source step.

The execution path includes configurable joint trajectory shaping and safety
interlocks:

- `--trajectory-shaping` selects the **Ruckig** reference planner by default,
  with velocity, acceleration, jerk, tracking-error, and joint-position limits.
  Use `--servo-backend legacy` for the older low-pass/tracking pipeline or
  `--no-trajectory-shaping` for controlled comparisons.
- Ruckig chunk target smoothing is enabled by default and can be disabled with
  `--no-trajectory-chunk-smoothing`. The separate gripper low-pass can be
  disabled with `--no-gripper-lowpass`.
- `--pose-trajectory` optionally shapes EEF pose references before IK and is
  disabled by default. It requires the Ruckig backend.
- `--blend-profile smootherstep` controls the optional action-boundary blend.
- `--gripper-open-lookahead-steps` can anticipate opening while keeping
  gripper filtering and safety checks active.
- `--reject-external-control-streams` guards against simultaneous
  high-rate Piper control; `--auto-return` is enabled by default for a
  monitored return to the startup pose on normal shutdown.

**Important:** smoothing and motion limits trade tracking responsiveness for
command continuity. Aggressive filtering or lookahead can cause lag or
overshoot; disabling shaping can expose high-frequency joint jitter. Validate
settings in shadow mode and then in a supervised, low-risk hardware test before
normal deployment.

See the [RTC deployment guide](docs/deployment/RTC_CLIENT_GUIDE.md) for
parameters, diagnostic definitions, and safety prerequisites.

</details>

## Released Models and Datasets

The latest π0.5 checkpoints used for real-robot runs on 2026-12-10 are
available on Hugging Face in joint-space and end-effector-space formats:

| Representation | Dataset | Model Weights |
|---|---|---|
| Joint space — 14D | [pick_place_clean_joint_20261025](https://huggingface.co/datasets/SUNNYsyy2005/pick_place_clean_joint_20261025) | [π0.5 joint · 12k · RTC 12](https://huggingface.co/SUNNYsyy2005/pi05_pick_place_clean_joint_20261025_12k_rtc12_20261206) |
| End-effector (`delivery`) — 20D | [pick_place_clean_delivery_20261025](https://huggingface.co/datasets/SUNNYsyy2005/pick_place_clean_delivery_20261025) | [π0.5 EEF · 20k · repaired EMA](https://huggingface.co/SUNNYsyy2005/pi05_pick_place_clean_delivery_20261025_20k_ema_frozen_repaired_20261111) |

Each source dataset contains **90 episodes / 69,905 frames at 30 FPS**, with
overhead and left/right wrist RGB views in LeRobot v2.1 format. The EEF checkpoint
uses its original 81/9 train/held-out split and full vision/action-expert plus
language-model LoRA fine-tuning. The joint 12k checkpoint used all 90 episodes,
with full vision, language-model, and action-expert fine-tuning (no language-model
LoRA) and RTC delays up to 12 steps. These are different training runs.

## Dashboard

<p align="center">
  <img src="assets/dashboard.png" width="100%" alt="Dashboard with synchronized three-camera episode preview and editing">
</p>

The Dashboard is the project's **data and experiment management platform**.
Collection workstations upload demonstrations through the GUI, CLI, or REST API;
the web interface tracks their locations and moves the required datasets and
checkpoints between local storage, inference workstations, and configured
H100/H200 Slurm targets.

<details>
<summary><strong>📋 Dashboard Capabilities</strong></summary>

| Capability | Workflow |
|---|---|
| Multi-node data catalog | Group dataset copies by ID, inspect per-node locations and counts, filter real/simulation sources, and synchronize datasets to a training target |
| Dataset preparation | Resumable uploads, episode and camera previews, metadata editing, merge/trim tools, time-alignment inspection, and persistent train/test splits |
| Training | Submit OpenPI, ACT and configured RLinf jobs, inspect GPU resources and follow task logs, loss or reward curves and evaluation metrics |
| Checkpoint management | Browse local and remote checkpoints, retain action contracts and normalization assets, and synchronize trained weights to the inference server |
| Deployment and review | Manage Policy processes, inspect live telemetry and trajectories, and browse/synchronize simulation evaluation videos |
| Storage and node settings | Configure data/checkpoint roots and extension nodes for the available workstation and cluster infrastructure |

Real-robot and simulation Dashboards use separate service configurations and
source filters while sharing the underlying management code. The platform
exposes the same operations through an authenticated
[REST API](server_4090/API_USAGE.md) for scripted workflows.

</details>

<details>
<summary><strong>📂 Multi-node Dataset Catalog</strong></summary>

<p align="center">
  <img src="assets/dashboard_datasets.png" width="100%" alt="Dashboard dataset catalog showing storage locations, synchronization targets, and action contracts">
</p>

</details>

See [Dashboard operations](server_4090/README.md) and the
[simulation workflow guide](server_4090/SIMULATION_DASHBOARD.md).

## Project Layout

```text
.
|-- assets/                    # README images and demos
|-- bin/bimanual-vla          # Unified command entry point
|-- bimanual_vla/
|   |-- collection/           # GUI, cameras, teleoperation, robot sessions
|   |-- data/                 # Contracts, validation, export, upload, analysis
|   |-- deployment/           # RTC client, Ruckig, Policy adapters, safety
|   `-- training/             # OpenPI fine-tuning, RTC sampling and ACT training
|-- packaging/ubuntu/         # Desktop and optional ACT packages
|-- server_4090/              # Dashboard backend, frontend, Policy services
|-- docs/                     # Installation, collection, and deployment guides
|-- scripts/                  # Model, maintenance, analysis, and smoke tools
|-- jobs/                     # Slurm and analysis jobs
|-- tests/                    # Automated test suite
`-- requirements.txt          # Robot workstation dependencies
```

## Documentation

| Topic | Guide |
|---|---|
| Desktop packages | [Ubuntu console and ACT installation](packaging/ubuntu/README.md) |
| ACT | [Training, checkpoints and local inference](docs/deployment/ACT.md) |
| Installation and hardware | [Installation](docs/INSTALLATION.md) |
| Collection GUI | [GUI operation guide](docs/collection/GUI_OPERATION_GUIDE.md) |
| Data collection | [Data collection guide](docs/collection/DATA_COLLECTION_GUIDE.md) |
| Dataset fields and semantics | [Piper data contract](docs/collection/PIPER_DATA_CONTRACT.md) |
| 7D/10D action design | [OpenPI action design](docs/collection/PI05_PIPER_7D_10D_DATA_ACTION_DESIGN.md) |
| Real-robot inference | [RTC client guide](docs/deployment/RTC_CLIENT_GUIDE.md) |
| RLSOK device review | [RLSOK integration guide](docs/rlsok/README.md) |
| Dashboard backend | [Dashboard operations](server_4090/README.md) |
| Dashboard API | [API reference](server_4090/API_USAGE.md) |
| Simulation workflows | [Simulation Dashboard](server_4090/SIMULATION_DASHBOARD.md) |

## Testing

```bash
python -m unittest discover -s tests -v
python -m pytest -q tests/test_act_support.py
```

Hardware and Policy smoke tests are available under `scripts/smoke/`. Run them
only in the matching robot or inference-server environment.

## License

The original source code and documentation in this repository are available under
the **[Apache License 2.0](LICENSE)**, except where otherwise indicated.

- **Commercial use, modification and redistribution are permitted**, subject to
  the terms of the license, including required attribution and preservation of
  relevant license and notice files.
- This repository incorporates or adapts work from other projects. See
  [NOTICE](NOTICE) and any third-party license notices.
- **Model checkpoints and datasets hosted outside this repository** are subject
  to their respective model and dataset cards and licenses.

## Acknowledgements

This project builds on [OpenPI](https://github.com/Physical-Intelligence/openpi),
[LeRobot](https://github.com/huggingface/lerobot), and the Piper robot SDK.
Our agent research uses the [Fast-RUA](https://github.com/roboterax/Fast-RUA)
tool interface.

---

<div align="center">
  <sub>If you find this project useful, please consider giving it a ⭐</sub>
</div>
