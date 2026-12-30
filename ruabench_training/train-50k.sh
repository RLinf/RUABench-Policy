#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/.."
: "${GR00T_MODEL:?Set the local base model directory}"
: "${RUABENCH_DATASET:?Set the prepared dataset directory}"
: "${GR00T_OUTPUT:?Set the output directory}"
: "${MASTER_ADDR:?Set the rank 0 node address}"
: "${NODE_RANK:?Set 0 or 1 on the two nodes}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-disabled}"
torchrun --nnodes=2 --node-rank="$NODE_RANK" --nproc-per-node=8 \
    --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29548}" \
    -m gr00t.experiment.launch_finetune \
    --base-model-path "$GR00T_MODEL" \
    --dataset-path "$RUABENCH_DATASET" \
    --embodiment-tag NEW_EMBODIMENT --modality-config-path "$here/franka_relative.py" \
    --num-gpus 16 --global-batch-size 512 --gradient-accumulation-steps 1 \
    --max-steps 50000 --warmup-ratio 0.05 --learning-rate 0.0001 --weight-decay 0.00001 \
    --no-use-percentiles --dataloader-num-workers 8 --save-steps 5000 --save-total-limit 12 \
    --output-dir "$GR00T_OUTPUT"
