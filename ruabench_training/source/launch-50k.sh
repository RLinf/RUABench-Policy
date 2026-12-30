#!/usr/bin/env bash
set -Eeuo pipefail
umask 027
project="${RUABENCH_PROJECT:-/path/to/project}"
run=$(cd "$(dirname "$0")" && pwd -P)
rank=${MLP_ROLE_INDEX:?}
[[ ${MLP_WORKER_NUM:?} == 2 && $rank =~ ^[01]$ ]]
export PATH="$project/runs/gr00t-n17-mixed/bin:$PATH"
socket=gr00t-formal
session=train
if [[ ${1:-entry} == entry ]]; then
    if [[ -n "${NODE_INIT_SCRIPT:-}" ]]; then
        bash "$NODE_INIT_SCRIPT" >"$run/node-$rank.ip" 2>"$run/init-$rank.log" &
        init_pid=$!
        trap 'kill "$init_pid" 2>/dev/null || true' EXIT
    elif [[ ! -s "$run/node-$rank.ip" ]]; then
        hostname -I | awk '{print $1}' >"$run/node-$rank.ip"
    fi
    tmux -L "$socket" new-session -d -s "$session" "bash '$run/launch-50k.sh' train >'$run/node-$rank.log' 2>&1"
    while [[ ! -s "$run/node-$rank.exit" ]]; do
        tmux -L "$socket" has-session -t "$session" 2>/dev/null || { [[ -s "$run/node-$rank.exit" ]] && break; exit 1; }
        sleep 5
    done
    exit "$(cat "$run/node-$rank.exit")"
fi
finish(){
    rc=$?
    printf '%s\n' "$rc" >"$run/node-$rank.exit.tmp"
    mv "$run/node-$rank.exit.tmp" "$run/node-$rank.exit"
}
trap finish EXIT
for ((i=0;i<180;i++)); do
    [[ -s "$run/node-0.ip" && -s "$run/node-$rank.ip" ]] && break
    sleep 2
done
read -r master <"$run/node-0.ip"
read -r ip <"$run/node-$rank.ip"
[[ $master =~ ^[0-9.]+$ && $ip =~ ^[0-9.]+$ ]]
printf 'node=%s rank=%s ip=%s master=%s\n' "$(hostname)" "$rank" "$ip" "$master"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader
ray="${RAY_BIN:-ray}"
export RAY_USAGE_STATS_ENABLED=0
if [[ $rank == 0 ]]; then
    "$ray" start --head --node-ip-address="$ip" --port=6379 --num-cpus=1 --num-gpus=0 --object-store-memory=100000000 --include-dashboard=false >"$run/ray-$rank.log" 2>&1
    touch "$run/ray.ready"
else
    for ((i=0;i<180;i++));do [[ -e "$run/ray.ready" ]] && break; sleep 2;done
    "$ray" start --address="$master:6379" --node-ip-address="$ip" --num-cpus=1 --num-gpus=0 --object-store-memory=100000000 >"$run/ray-$rank.log" 2>&1
fi
if [[ -n "${ENV_SETUP_SCRIPT:-}" ]]; then
    source "$ENV_SETUP_SCRIPT"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 NO_ALBUMENTATIONS_UPDATE=1
export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_EXTENSIONS_DIR=/tmp/groot-extensions
python -c 'import torch; assert torch.cuda.device_count()==8; print(torch.__version__,torch.ones(1,device="cuda").item())'
torchrun --nnodes=2 --node-rank="$rank" --nproc-per-node=8 --master-addr="$master" --master-port=29548 \
    -m gr00t.experiment.launch_finetune \
    --base-model-path "${GR00T_MODEL:-$project/models/GR00T-N1.7-3B}" \
    --dataset-path "${RUABENCH_DATASET:-$project/datasets/lerobot/ruabench-gr00t-n17-v21-mixed}" \
    --embodiment-tag NEW_EMBODIMENT --modality-config-path "${MODALITY_CONFIG_PATH:-$project/codes/Gr00t/ruabench_training/franka_relative.py}" \
    --num-gpus 16 --global-batch-size 512 --gradient-accumulation-steps 1 \
    --max-steps 50000 --warmup-ratio 0.05 --learning-rate 0.0001 --weight-decay 0.00001 \
    --no-use-percentiles --dataloader-num-workers 8 --save-steps 5000 --save-total-limit 12 \
    --output-dir "$run/train"
