#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
cd "$repo"

if [[ "${1:-}" == --help ]]; then
    exec "${PYTHON_BIN:-python3}" -m gr00t.experiment.launch_finetune --help
fi

print_only=0
if [[ "${1:-}" == --print-command ]]; then
    print_only=1
    shift
fi
if (($#)); then
    echo "Usage: train-100k.sh [--print-command | --help]" >&2
    exit 2
fi

: "${GR00T_MODEL:?Set GR00T_MODEL to the local base model directory}"
: "${RUABENCH_DATASET:?Set RUABENCH_DATASET to the prepared 32-task refresh dataset directory}"
: "${GR00T_OUTPUT:?Set GR00T_OUTPUT to the training output directory}"

python_bin="${PYTHON_BIN:-python3}"
nodes="${NNODES:-4}"
local_gpus="${GPUS_PER_NODE:-8}"
global_batch_size="${GLOBAL_BATCH_SIZE:-640}"
accumulation="${GRADIENT_ACCUMULATION_STEPS:-1}"
max_steps="${MAX_STEPS:-100000}"
learning_rate="${LEARNING_RATE:-0.0001}"
warmup_ratio="${WARMUP_RATIO:-0.05}"
weight_decay="${WEIGHT_DECAY:-0.00001}"
dataloader_workers="${DATALOADER_NUM_WORKERS:-8}"
save_steps="${SAVE_STEPS:-5000}"
save_total_limit="${SAVE_TOTAL_LIMIT:-100}"

for value in "$nodes" "$local_gpus" "$global_batch_size" "$accumulation" "$max_steps" "$dataloader_workers" "$save_steps" "$save_total_limit"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer, got: $value" >&2; exit 2; }
done

world_size=$((nodes * local_gpus))
if ((global_batch_size % world_size != 0)); then
    echo "GLOBAL_BATCH_SIZE ($global_batch_size) must be divisible by world size ($world_size)." >&2
    exit 2
fi

distributed=(--nnodes "$nodes" --nproc-per-node "$local_gpus")
if ((nodes == 1)); then
    distributed+=(--standalone)
else
    : "${MASTER_ADDR:?Set MASTER_ADDR to the rank 0 node address for multi-node training}"
    : "${NODE_RANK:?Set NODE_RANK (0..$((nodes - 1))) for multi-node training}"
    distributed+=(
        --node-rank "$NODE_RANK"
        --master-addr "$MASTER_ADDR"
        --master-port "${MASTER_PORT:-29632}"
    )
fi

args=(
    --base-model-path "$GR00T_MODEL"
    --dataset-path "$RUABENCH_DATASET"
    --embodiment-tag NEW_EMBODIMENT
    --modality-config-path "$here/franka_relative.py"
    --num-gpus "$world_size"
    --global-batch-size "$global_batch_size"
    --gradient-accumulation-steps "$accumulation"
    --max-steps "$max_steps"
    --warmup-ratio "$warmup_ratio"
    --learning-rate "$learning_rate"
    --weight-decay "$weight_decay"
    --no-use-percentiles
    --dataloader-num-workers "$dataloader_workers"
    --save-steps "$save_steps"
    --save-total-limit "$save_total_limit"
    --output-dir "$GR00T_OUTPUT"
)

if [[ "${RESUME_FROM_CHECKPOINT:-0}" == 1 ]]; then
    args+=(--resume-from-checkpoint)
fi

command=("$python_bin" -m torch.distributed.run "${distributed[@]}" -m gr00t.experiment.launch_finetune "${args[@]}")

if ((print_only)); then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi

[[ -d "$GR00T_MODEL" ]] || { echo "Base model directory missing: $GR00T_MODEL" >&2; exit 2; }
for file in info.json modality.json stats.json relative_stats.json; do
    [[ -s "$RUABENCH_DATASET/meta/$file" ]] || { echo "Missing $RUABENCH_DATASET/meta/$file" >&2; exit 2; }
done

export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

exec "${command[@]}"
