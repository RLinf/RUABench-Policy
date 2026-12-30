#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
: "${RUABENCH_DATASET:?Set RUABENCH_DATASET to the prepared dataset directory}"
python_bin="${PYTHON_BIN:-python3}"
lowdim_python="${LOWDIM_PYTHON_BIN:-$python_bin}"
export PYTHONPATH="$repo_root:$repo_root/ruabench_training:$script_dir${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$lowdim_python" -u "$script_dir/lowdim.py"
"$python_bin" -m gr00t.data.stats --dataset-path "$RUABENCH_DATASET" --embodiment-tag NEW_EMBODIMENT --modality-config-path "$script_dir/../franka_relative.py"
"$python_bin" "$script_dir/audit.py"
