#!/usr/bin/env bash
# Standalone 4090 server only. No dashboard restart or GPU allocation.
set -eo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
if [[ ! -x "$HOME/miniconda3/envs/rua_serve/bin/python" ]]; then
    conda create -y -n rua_serve python=3.12 pip
fi
conda activate rua_serve
python -m pip install --index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple vllm==0.19.0
python -m pip check
mkdir -p "$HOME/rua-dashboard"
if [[ -n "${1:-}" ]]; then
    python "$(dirname "$0")/rua_models.py" "$1"
fi
