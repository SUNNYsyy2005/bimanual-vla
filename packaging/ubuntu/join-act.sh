#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
deb=bimanual-vla-act_2.0.0_amd64.deb
check_file() {
    local sum
    sum=$(awk -v name="$1" '$2==name {print $1}' SHA256SUMS)
    [[ "$sum" =~ ^[0-9a-f]{64}$ ]] || { echo "Missing or invalid checksum for $1" >&2; return 1; }
    printf '%s  %s\n' "$sum" "$2" | sha256sum --check -
}
if [[ -e "$deb" ]]; then
    check_file "$deb" "$deb"
    exit 0
fi
for part in "$deb".part-{00,01}; do check_file "$part" "$part"; done
tmp=$(mktemp "./$deb.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
cat "$deb".part-{00,01} > "$tmp"
check_file "$deb" "$tmp"
chmod 644 "$tmp"
mv -n -- "$tmp" "$deb"
echo "Ready: $deb"
