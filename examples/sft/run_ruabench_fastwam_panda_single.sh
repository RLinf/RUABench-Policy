#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
rlinf_root="$(cd "$script_dir/../.." && pwd)"
case "${1:-}" in
    --smoke) mode=smoke; shift ;;
    --train) mode=train; shift ;;
    *) echo "Usage: $0 --smoke|--train [Hydra overrides...]" >&2; exit 2 ;;
esac

: "${RUABENCH_SINGLE_DATA_ROOT:?Set the root of the 32-task Panda LeRobot dataset}"
: "${RUABENCH_SINGLE_FASTWAM_ARTIFACTS:?Set the prepared FastWAM artifact directory}"
: "${RUABENCH_SINGLE_ACTION_DIT_PATH:?Set the official-format Wan-derived 8-DoF ActionDiT backbone}"
: "${RUABENCH_SINGLE_RUN_DIR:?Use a new output directory for this run}"
: "${RUABENCH_FASTWAM_ROOT:?Set the FastWAM source checkout path}"
: "${DIFFSYNTH_MODEL_BASE_PATH:?Set the directory for the Wan base weights}"
: "${HF_DATASETS_CACHE:?Set the Arrow cache on training storage}"
test -d "$RUABENCH_SINGLE_DATA_ROOT"
test -d "$RUABENCH_SINGLE_FASTWAM_ARTIFACTS/text"
test -r "$RUABENCH_SINGLE_FASTWAM_ARTIFACTS/dataset_stats.json"
test -r "$RUABENCH_SINGLE_ACTION_DIT_PATH"
test -r "$RUABENCH_FASTWAM_ROOT/configs/ruabench_fsdp2_probe.yaml"
test -d "$DIFFSYNTH_MODEL_BASE_PATH"

export RUABENCH_ACTION_DIT_PATH="${RUABENCH_ACTION_DIT_PATH:-$RUABENCH_SINGLE_ACTION_DIT_PATH}"
export EMBODIED_PATH="$script_dir"
export PYTHONPATH="$RUABENCH_FASTWAM_ROOT/src:$rlinf_root${PYTHONPATH:+:$PYTHONPATH}"
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export RAY_USAGE_STATS_ENABLED=0

python_bin="${FASTWAM_PYTHON:-python}"
cfg=(--config-name ruabench_fastwam_panda_single)
cd "$rlinf_root"

if [[ "$mode" == smoke ]]; then
    : "${RUABENCH_SMOKE_EPISODES:?Set the verified subset of training episodes for the smoke test}"
    test -r "$RUABENCH_SMOKE_EPISODES"
    "$python_bin" -c 'import torch; assert torch.cuda.device_count() == 8'
    export FASTWAM_BENCH_STEPS=10
    export FASTWAM_BENCH_STEP_LOG="$RUABENCH_SINGLE_RUN_DIR/steps.jsonl"
    exec "$python_bin" -u "$script_dir/ruabench_fastwam_probe.py" "${cfg[@]}" \
        cluster.num_nodes=1 actor.micro_batch_size=2 actor.global_batch_size=16 \
        data.num_workers=2 runner.max_epochs=1 runner.max_steps=10 \
        runner.save_interval=-1 runner.val_check_interval=-1 "$@"
fi

unset RUABENCH_SMOKE_EPISODES
exec "$python_bin" -u "$script_dir/train_vla_sft.py" "${cfg[@]}" "$@"
