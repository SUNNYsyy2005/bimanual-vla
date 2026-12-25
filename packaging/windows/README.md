# Bimanual VLA Viewer for Windows x64

Double-click `Bimanual-VLA-Viewer.exe` to choose a local `.npz` episode, or drag one file onto the executable. Press **Space** to pause or resume during playback and **Q** or **Esc** to close. The viewer uses the same camera ordering and image layout as the Linux [episode viewer](../../bimanual_vla/data/viewer.py). It loads the episode into memory.

This is a standalone offline viewer. It requires no Python installation, GPU or connection to a robot. Use the [Ubuntu packages](../ubuntu/README.md) for live acquisition, hardware control and policy inference. The Windows build does not include SocketCAN or the Piper hardware drivers.

## Build on Windows

From a Miniconda PowerShell prompt in the repository root, run the following commands.

```powershell
conda create --name viewer --override-channels -c conda-forge python=3.11 tk pip -y
conda activate viewer
python -m pip install --only-binary=:all: -r packaging/windows/requirements.txt
./packaging/windows/build.ps1
```

The build creates `dist/Bimanual-VLA-Viewer.exe` and `dist/SHA256SUMS.txt`. Before writing the checksum the script runs the packaged executable with `--self-test`. This loads a synthetic three-camera episode, renders the panel with OpenCV and creates a Tk image. No recording, device or network access is needed for the test.

The [Windows workflow](../../.github/workflows/windows-client.yml) runs on a pushed v2.0.0 tag or by manual dispatch. Its downloadable artifact is named `bimanual-vla-viewer-windows-x64`. Publishing a release remains a separate step.
