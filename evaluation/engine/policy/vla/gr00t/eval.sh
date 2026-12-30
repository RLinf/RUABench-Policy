#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${RUABENCH_GPU:-0}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export RUABENCH_CPU_THREADS="${RUABENCH_CPU_THREADS:-4}"
export OMP_NUM_THREADS="$RUABENCH_CPU_THREADS" OPENBLAS_NUM_THREADS="$RUABENCH_CPU_THREADS"
export MKL_NUM_THREADS="$RUABENCH_CPU_THREADS" PXR_WORK_THREAD_LIMIT="$RUABENCH_CPU_THREADS"
export RUABENCH_KIT_CACHE="${RUABENCH_KIT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/ruabench/gr00t/gpu-${RUABENCH_GPU:-0}}"
export RUABENCH_COLLECTION_STARTUP_TIMEOUT_S="${RUABENCH_COLLECTION_STARTUP_TIMEOUT_S:-900}"
python="${RUABENCH_PYTHON:-python}"
export RUABENCH_COLLECTION_STARTED_S
RUABENCH_COLLECTION_STARTED_S=$("$python" -c 'import time; print(time.monotonic())')
cd "$repo"
launcher=()
if [[ -n "${RUABENCH_LAUNCHER:-}" ]]; then launcher+=("$RUABENCH_LAUNCHER"); fi
default_mode=(--mode realtime)
for arg in "$@"; do
    case "$arg" in --mode|--mode=*) default_mode=(); break ;; esac
done
# Each released action targets 50 ms of simulation time.
command=("$python" -u -m ruabench run --device cpu --scene warehouse "${default_mode[@]+"${default_mode[@]}"}" "$@"
    --policy-factory policy.vla.gr00t.single_arm:build_policy --camera --control-hz 20 --camera-hz 20)
printf 'GR00T native command' >&2
printf ' %q' "${command[@]}" >&2
printf '\n' >&2
exec "${launcher[@]+"${launcher[@]}"}" "${command[@]}"
