#!/usr/bin/env bash
set -euo pipefail
p="${RUABENCH_PROJECT:-/path/to/project}"
cd "${GR00T_REPO:-$p/codes/Isaac-GR00T}"
a="${RUABENCH_TRAINING_DIR:-$PWD/ruabench_training}"
d="${RUABENCH_MVP_DATA:-$p/runs/gr00t-n17-franka-relative-mvp/W-U01}"
r="${RUABENCH_MVP_RUN:-$p/runs/gr00t-n17-franka-relative-mvp}"
export PATH="$p/envs/gr00t-n17/bin:$PATH" PYTHONPATH="$PWD:$a${PYTHONPATH:+:$PYTHONPATH}" HF_HOME="${HF_HOME:-$p/models/gr00t-hf-cache}" HF_HUB_OFFLINE=1
fflibs="${FFMPEG_LIB_DIR:-$p/envs/gr00t-ffmpeg/lib}"
export LD_LIBRARY_PATH="/usr/local/cuda/compat:$fflibs:$fflibs/pulseaudio:$fflibs/lapack:$fflibs/blas:${LD_LIBRARY_PATH:-}"
export GROOT_HF_LOCAL_FIRST=1 GROOT_PATCH_MISTRAL=1 WANDB_MODE=disabled OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
