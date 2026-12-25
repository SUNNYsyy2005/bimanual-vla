#!/bin/bash
# Prepare assets locally. Each GitHub Release asset must be smaller than 2 GiB.
set -euo pipefail
dir=${1:-"$HOME/Downloads/Bimanual-VLA-2.0.0"}
install -m 755 "$(dirname "$0")/join-act.sh" "$dir/"
cd "$dir"
act=bimanual-vla-act_2.0.0_amd64.deb
base=bimanual-vla_2.0.0_amd64.deb
for file in "$base" "$act"; do
    [[ "$(dpkg-deb -f "$file" Version)" == 2.0.0 ]]
    [[ "$(dpkg-deb -f "$file" Architecture)" == amd64 ]]
done
size=$(stat -c %s "$act")
(( size > 1800*1024*1024 && size <= 3600*1024*1024 ))
split -b 1800M -d "$act" "$act.part-"
assets=("$base" "$act" "$act.part-00" "$act.part-01" join-act.sh)
if [[ -f Bimanual-VLA-Viewer.exe ]]; then
    assets+=(Bimanual-VLA-Viewer.exe)
fi
sha256sum "${assets[@]}" > SHA256SUMS
