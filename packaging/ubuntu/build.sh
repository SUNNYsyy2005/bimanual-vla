#!/bin/bash
# Use dedicated, reviewed Python 3.10 environments, never an ambient project checkout.
set -eo pipefail
cd "$(dirname "$0")/../.."
source "${CONDA_HOME:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${BASE_ENV:-quest_collection}"
base_env=$CONDA_PREFIX
act_env=${ACT_PREFIX:-"$(conda info --base)/envs/dual_arm"}
version=2.0.0
dest=${OUTPUT_DIR:-"$HOME/Downloads/Bimanual-VLA-$version"}
work=${BUILD_DIR:-$(mktemp -d)}
assets=${PIPER_DESCRIPTION:-"$HOME/.cache/bimanual-vla/questVR_ws/src/Piper_ros/src/piper_description"}
mkdir -p "$dest"
echo "Stage: $work"
for kind in act base; do
    [[ -z "${ONLY:-}" || "$ONLY" = "$kind" ]] || continue
    pkg=bimanual-vla
    src=$base_env
    description="Piper robot console with acquisition, replay, Quest and remote inference"
    deps="libc6 (>= 2.35), libgl1, libglib2.0-0, libx11-6, libusb-1.0-0, libxext6, libxrender1"
    if [[ "$kind" = act ]]; then
        src=$act_env
        pkg=bimanual-vla-act
        description="Offline ACT inference runtime with LeRobot and PyTorch CUDA"
        deps="bimanual-vla (= $version)"
    fi
    root="$work/$kind"
    app="$root/opt/bimanual-vla"
    docs="$root/usr/share/doc/$pkg"
    mkdir -p "$app" "$docs" "$root/DEBIAN"
    if [[ "${REUSE_RUNTIME:-0}" != 1 ]]; then
        python packaging/ubuntu/runtime.py "$src" "$app/$kind" "/opt/bimanual-vla/$kind"
    fi
    test -x "$app/$kind/bin/python"
    test -f "$app/$kind/lib/python3.10/site-packages/piper_sdk/__init__.py"
    cp LICENSE "$docs/copyright"
    cp NOTICE "$docs/"
    "$src/bin/python" -m pip list --format=freeze --disable-pip-version-check > "$docs/runtime-versions.txt"
    if [[ "$kind" = base ]]; then
        mkdir -p "$root/usr/bin" "$root/usr/share/applications" "$root/usr/share/icons/hicolor/scalable/apps"
        install -m755 packaging/ubuntu/launch "$root/usr/bin/bimanual-vla"
        install -m644 packaging/ubuntu/bimanual-vla.desktop "$root/usr/share/applications/"
        install -m644 packaging/ubuntu/bimanual-vla.svg "$root/usr/share/icons/hicolor/scalable/apps/"
        git ls-files -z bimanual_vla | tar --null -T - -cf - | tar -xf - -C "$app"
        cp -r "$assets" "$app/piper_description"
        cp "$assets/../../LICENSE" "$docs/Piper_ros-LICENSE"
        cp packaging/ubuntu/README.md "$docs/"
    fi
    # Never follow links out of a runtime or modify the source Conda environment.
    find "$root" -type d -exec chmod 755 {} +
    find "$root" -type f -executable -exec chmod 755 {} +
    find "$root" -type f ! -executable -exec chmod 644 {} +
    if find "$root" \( -name 'libcuda.so*' -o -name 'libnvidia*.so*' -o -name '*.ko' -o -name 'aau_token' -o -name 'server.env' -o -name '.netrc' \) -print -quit | grep -q .; then
        echo "Rejected driver or private file" >&2
        exit 1
    fi
    cat > "$root/DEBIAN/control" <<EOF
Package: $pkg
Version: $version
Architecture: amd64
Maintainer: Bimanual VLA Project <maintainer@localhost>
Section: science
Priority: optional
Installed-Size: $(du -sk "$root" | cut -f1)
Depends: $deps
Description: $description
EOF
    dpkg-deb --root-owner-group -Zzstd -z5 --build "$root" "$dest/${pkg}_${version}_amd64.deb"
done
(cd "$dest" && sha256sum bimanual-vla*_"$version"_amd64.deb > SHA256SUMS)
