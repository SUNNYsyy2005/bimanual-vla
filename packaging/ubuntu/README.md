# Bimanual VLA 2.0 for Ubuntu

Use the [v2.0.0 release](https://github.com/SUNNYsyy2005/bimanual-vla/releases/tag/v2.0.0) on Ubuntu 22.04 Desktop, x86-64. The application includes its own Python runtime, Piper SDK 0.6.1, python-can, RealSense bindings, OpenCV, Tk, Pinocchio, CasADi, Quest robot description and Ruckig. The optional ACT package adds LeRobot 0.3.3, PyTorch and CUDA 12.8 user-space libraries. Neither package installs a kernel module, graphics driver or robot policy checkpoint.

## Install

1. Download `bimanual-vla_2.0.0_amd64.deb` and `SHA256SUMS`. Verify the file in the download directory with the command below. Open the deb in the system package installer and authorize installation. Standard Ubuntu desktop libraries and a working graphics session are required. No Conda or pip setup is needed.
2. For local ACT inference, put both `.part-00` and `.part-01` files, `join-act.sh` and `SHA256SUMS` in one directory. Run `bash join-act.sh`. The script checks each part and the combined package. Open the resulting `bimanual-vla-act_2.0.0_amd64.deb` after installing the matching main package. Keep about 20 GiB free for downloads, assembly and installation.
3. Open **Bimanual VLA** from Applications. Run `bimanual-vla --check` in a terminal to check the bundled libraries and device visibility. The status bar reports visible CAN interfaces, video device nodes and NVIDIA driver information. Video nodes can outnumber physical cameras.

```bash
grep '  bimanual-vla_2.0.0_amd64.deb$' SHA256SUMS | sha256sum --check -
```

## Using a robot

The main app supports collection, analysis, recorded episode playback and a remote policy client without an NVIDIA GPU. For local ACT, select **Model inference → Local ACT**, choose the checkpoint's `pretrained_model` directory and select CUDA or CPU. ACT uses both arms, three RGB views and joint actions. Model-side RTC and VR RECAP are disabled or rejected in ACT mode. A compatible host NVIDIA driver is required for CUDA. CPU mode is for offline checks and may miss real-time deadlines. Verify in shadow mode with **Allow execution** off before considering motion.

Hardware-specific setup remains on the workstation. Configure SocketCAN, USB permissions, camera identities and the Quest headset app as appropriate. A machine-specific [device resolver](../../docs/rlsok/DEVICE_RESOLVER_GUI_GLUE.md) may be needed. See [installation](../../docs/INSTALLATION.md) and [ACT checkpoints](../../docs/deployment/ACT.md). No personal credentials, CAN mappings or demonstration datasets are supplied.

The app uses `/opt/bimanual-vla`, `~/.config/bimanual-vla` and `$XDG_DATA_HOME/bimanual-vla` (default `~/.local/share/bimanual-vla`). Existing saved data paths take precedence. Remove the ACT package before removing the main package. User data is separate.

## Build from a reviewed workstation

Use clean Conda prefixes with Python 3.10. Prepare the main runtime from `environment-quest-collection.yml` including platform-tools and the Quest assets described in the installation guide. Prepare a second environment containing the robot client dependencies, LeRobot 0.3.3 and matching PyTorch / torchvision CUDA builds. Review third-party licenses and both prefixes before distributing. The packer includes their runtime files. Keep credentials and private files out of these build environments.

Run `packaging/ubuntu/build.sh` with conda-pack 0.8.1 available in the build interpreter. Set `CONDA_HOME`, `BASE_ENV`, `ACT_PREFIX`, `PIPER_DESCRIPTION` and `OUTPUT_DIR` as needed. Only new staging directories should be used for clean builds. The script uses dpkg-deb with root-owned archive entries and requires no installation privileges. Check the installed application using `bimanual-vla --check`.

Run `packaging/ubuntu/release-assets.sh OUTPUT_DIRECTORY` after both builds to create the ACT parts, join script and SHA256SUMS. If a Windows viewer is present it is also included in the checksum list.
