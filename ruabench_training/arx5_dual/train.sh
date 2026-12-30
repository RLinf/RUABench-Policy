#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-python3}"

if [[ "${1:-}" == --help ]]; then
    exec "$python_bin" -m gr00t.experiment.launch_finetune --help
fi

print_only=0
if [[ "${1:-}" == --print-command ]]; then
    print_only=1
    shift
fi
if (($#)); then
    echo "Usage: train.sh [--print-command | --help]" >&2
    exit 2
fi

base_model="${BASE_MODEL_PATH:-${GR00T_MODEL:-}}"
dataset_path="${DATASET_PATH:-${RUABENCH_DATASET:-}}"
output_dir="${OUTPUT_DIR:-${GR00T_OUTPUT:-}}"

: "${base_model:?Set BASE_MODEL_PATH (or GR00T_MODEL) to the local GR00T-N1.7-3B base model directory}"
: "${dataset_path:?Set DATASET_PATH (or RUABENCH_DATASET) to the converted dual-arm ARX5 mixed dataset}"
: "${output_dir:?Set OUTPUT_DIR (or GR00T_OUTPUT) to the training output directory}"

# Defaults match the formal 16-GPU B640 run (2 nodes x 8 GPUs, microbatch 40, 100k steps, saves every 5k).
# For 32-GPU B640 training, override: NNODES=4 GPUS_PER_NODE=8 (microbatch 20).
nodes="${NNODES:-2}"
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
    : "${NODE_RANK:?Set NODE_RANK (0..$((nodes - 1))) for multi-node training}"
    : "${MASTER_ADDR:?Set MASTER_ADDR for multi-node training}"
    distributed+=(
        --node-rank "$NODE_RANK"
        --master-addr "$MASTER_ADDR"
        --master-port "${MASTER_PORT:-29552}"
    )
fi

args=(
    --base-model-path "$base_model"
    --dataset-path "$dataset_path"
    --embodiment-tag NEW_EMBODIMENT
    --modality-config-path "$script_dir/dual_config.py"
    --num-gpus "$world_size"
    --global-batch-size "$global_batch_size"
    --gradient-accumulation-steps "$accumulation"
    --max-steps "$max_steps"
    --learning-rate "$learning_rate"
    --warmup-ratio "$warmup_ratio"
    --weight-decay "$weight_decay"
    --no-use-percentiles
    --dataloader-num-workers "$dataloader_workers"
    --save-steps "$save_steps"
    --save-total-limit "$save_total_limit"
    --output-dir "$output_dir"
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

[[ -d "$base_model" ]] || { echo "Base model directory missing: $base_model" >&2; exit 2; }
for file in info.json modality.json stats.json relative_stats.json; do
    [[ -s "$dataset_path/meta/$file" ]] || { echo "Missing $dataset_path/meta/$file" >&2; exit 2; }
done

export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

exec "${command[@]}"
