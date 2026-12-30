#!/usr/bin/env bash
set -Eeuo pipefail

# Run once per node, with ranks 0 and 1 and the same shared RUABENCH_PROBE_OUTPUT.
# RUABENCH_FASTWAM_ROOT points to the RUABench training branch of FastWAM.

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rlinf_root="$(cd "$script_dir/../.." && pwd)"
rank="${1:-}"
if [[ "${2:-}" == --dry-run ]]; then
    dry_run=true
else
    dry_run=false
fi
if [[ ! "$rank" =~ ^[01]$ || $# -gt 2 || ( $# -eq 2 && "$dry_run" == false ) ]]; then
    echo "Usage: $0 <node-rank: 0 or 1> [--dry-run]" >&2
    exit 2
fi

: "${RUABENCH_FASTWAM_ROOT:?Set the FastWAM checkout path}"
: "${RUABENCH_DATA_ROOT:?Set the root containing the 32 LeRobot task directories}"
: "${RUABENCH_FASTWAM_ARTIFACTS:?Set the directory containing dataset_stats.json and text/}"
: "${RUABENCH_ACTION_DIT_PATH:?Set the 8-D ActionDiT checkpoint path}"
: "${DIFFSYNTH_MODEL_BASE_PATH:?Set the local model weights directory}"
: "${RUABENCH_PROBE_OUTPUT:?Set the same new shared output directory on both nodes}"
run_id="$(basename "$RUABENCH_PROBE_OUTPUT")"
if [[ "$RUABENCH_PROBE_OUTPUT" != /* || ! "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo "RUABENCH_PROBE_OUTPUT must be an absolute path with a run name." >&2
    exit 2
fi
ray_port="${RUABENCH_RAY_PORT:-29760}"
if [[ ! "$ray_port" =~ ^[1-9][0-9]{0,4}$ ]] || (( ray_port > 65535 )); then
    echo "Invalid RUABENCH_RAY_PORT." >&2
    exit 2
fi

session="ruabench-fastwam-$run_id-$rank"
export EMBODIED_PATH="$script_dir"
export PYTHONPATH="$RUABENCH_FASTWAM_ROOT/src:$rlinf_root${PYTHONPATH:+:$PYTHONPATH}"
export TZ=UTC RAY_USAGE_STATS_ENABLED=0
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$RUABENCH_FASTWAM_ARTIFACTS/hf/datasets}"
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export FASTWAM_BENCH_STEP_LOG="$RUABENCH_PROBE_OUTPUT/steps.jsonl" FASTWAM_BENCH_STEPS=100
python_bin="${FASTWAM_PYTHON:-python}"
train=("$python_bin" -u "$script_dir/ruabench_fastwam_probe.py" --config-name ruabench_fastwam_fsdp2_probe)
if [[ "$dry_run" == true ]]; then
    printf 'Ray port=%s rank=%s GPUs/node=8 optimizer steps=100\n' "$ray_port" "$rank"
    printf '%q ' "${train[@]}"
    printf '\n'
    exit
fi

python_bin="$(command -v "$python_bin")"
train[0]="$python_bin"
test -d "$RUABENCH_DATA_ROOT"
test -d "$RUABENCH_FASTWAM_ARTIFACTS/text"
test -r "$RUABENCH_FASTWAM_ARTIFACTS/dataset_stats.json"
test -r "$RUABENCH_ACTION_DIT_PATH"
test -d "$DIFFSYNTH_MODEL_BASE_PATH"
test -r "$RUABENCH_FASTWAM_ROOT/configs/ruabench_fsdp2_probe.yaml"
command -v tmux >/dev/null
command -v timeout >/dev/null
"$python_bin" - <<'PY'
import torch
from fastwam.models.wan22.fastwam import FastWAM
from rlinf.models.embodiment.fastwam.fastwam_policy import FastWAMPolicy

assert torch.cuda.device_count() == 8, "Expected 8 visible GPUs per node"
assert FastWAMPolicy._encode_video_latents is FastWAM._encode_video_latents
PY

out="$RUABENCH_PROBE_OUTPUT"
mkdir -p "$out"
if ! mkdir "$out/rank-$rank"; then
    echo "Rank $rank has already used $out. Select a new shared output directory." >&2
    exit 1
fi
exec > >(tee -a "$out/bootstrap-node-$rank.log") 2>&1
ray_started=false
train_started=false
monitor=""
finish() {
    rc=$?
    if [[ -n "$monitor" ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
    fi
    if [[ "$train_started" == true ]]; then
        tmux kill-session -t "=$session-train" 2>/dev/null || true
    fi
    if [[ "$ray_started" == true ]]; then
        tmux kill-session -t "=$session-ray" 2>/dev/null || true
    fi
    printf '%s\n' "$rc" >"$out/rank-$rank/exit"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

iface="${RUABENCH_NET_IFACE:-$(ip -4 -o route show default | awk '{for (i=1;i<NF;i++) if ($i=="dev"){print $(i+1);exit}}')}"
node_ip="$(ip -4 -o addr show dev "$iface" scope global | awk '{split($4,a,"/");print a[1];exit}')"
test -n "$node_ip"
printf '%s\n' "$node_ip" >"$out/rank-$rank/ip.tmp"
mv "$out/rank-$rank/ip.tmp" "$out/rank-$rank/ip"
timeout 180 bash -c 'until [[ -s "$1/rank-0/ip" && -s "$1/rank-1/ip" ]]; do sleep 2; done' bash "$out"
read -r master <"$out/rank-0/ip"
read -r peer <"$out/rank-1/ip"
if [[ "$rank" == 1 ]]; then
    route_peer="$master"
else
    route_peer="$peer"
fi
export NCCL_SOCKET_IFNAME="$(ip route get "$route_peer" | awk '{for (i=1;i<NF;i++) if ($i=="dev"){print $(i+1);exit}}')"
test -n "$NCCL_SOCKET_IFNAME"
export GLOO_SOCKET_IFNAME="$NCCL_SOCKET_IFNAME" NCCL_DEBUG=WARN
export RAY_ADDRESS="$master:$ray_port" CLUSTER_NAMESPACE=RLinf

cpu_budget="$(nproc)"
cpu_budget=$(( cpu_budget < 80 ? cpu_budget : 80 ))
# Pass current values explicitly when a tmux server already exists on the node.
runtime_env=(env)
for key in PATH PYTHONPATH LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES EMBODIED_PATH \
    RUABENCH_FASTWAM_ROOT RUABENCH_DATA_ROOT RUABENCH_FASTWAM_ARTIFACTS RUABENCH_ACTION_DIT_PATH RUABENCH_PROBE_OUTPUT \
    HF_DATASETS_CACHE HF_DATASETS_OFFLINE HF_HUB_OFFLINE DIFFSYNTH_MODEL_BASE_PATH DIFFSYNTH_SKIP_DOWNLOAD \
    NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_DEBUG RAY_ADDRESS CLUSTER_NAMESPACE RAY_USAGE_STATS_ENABLED \
    OMP_NUM_THREADS OPENBLAS_NUM_THREADS TORCHINDUCTOR_COMPILE_THREADS FASTWAM_BENCH_STEP_LOG FASTWAM_BENCH_STEPS TZ; do
    if [[ -n "${!key+x}" ]]; then
        runtime_env+=("$key=${!key}")
    fi
done
# Keep the Ray socket path short and identical across both nodes.
run_hash="$(printf '%s' "$RUABENCH_PROBE_OUTPUT" | cksum | awk '{print $1}')"
ray_tmp="/tmp/fw-$run_hash"
ray_flags=(--node-ip-address="$node_ip" --num-gpus=8 --num-cpus="$cpu_budget" --object-store-memory=2147483648 --temp-dir="$ray_tmp" --disable-usage-stats --block)
if [[ "$rank" == 0 ]]; then
    ray_flags+=(--head --port="$ray_port" --include-dashboard=false)
else
    timeout 120 bash -c 'until (echo >"/dev/tcp/$1/$2") 2>/dev/null; do sleep 2; done' bash "$master" "$ray_port"
    ray_flags+=(--address="$RAY_ADDRESS")
fi
printf -v ray_command '%q ' "${runtime_env[@]}" "$python_bin" -u -c 'from ray.scripts.scripts import main; main()' start "${ray_flags[@]}"
printf -v ray_log '%q' "$out/ray-node-$rank.log"
tmux new-session -d -s "$session-ray" bash -c "exec $ray_command >$ray_log 2>&1"
ray_started=true
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -lms 250 >"$out/gpu-node-$rank.csv" &
monitor=$!

if [[ "$rank" == 0 ]]; then
    timeout 75 bash -c 'until [[ -S "$1/session_latest/sockets/raylet" ]]; do sleep 1; done' bash "$ray_tmp"
    timeout 120 "$python_bin" -u - "$master" "$peer" <<'PY'
import os
import sys
import time

import ray

master, peer = sys.argv[1:]
ray.init(address=os.environ["RAY_ADDRESS"], _node_ip_address=master, logging_level="ERROR")
for _ in range(55):
    nodes = [
        (node["NodeManagerAddress"], int(node["Resources"].get("GPU", 0)))
        for node in ray.nodes()
        if node["Alive"]
    ]
    if sorted(nodes) == sorted([(master, 8), (peer, 8)]):
        break
    time.sleep(2)
else:
    raise RuntimeError(f"Expected two 8-GPU Ray nodes, got {nodes}")
ray.shutdown()
PY
    printf -v train_command '%q ' "${runtime_env[@]}" timeout --kill-after=20s 960s "${train[@]}"
    printf -v train_log '%q' "$out/train.log"
    printf -v train_exit '%q' "$out/train-exit"
    printf -v train_exit_tmp '%q' "$out/train-exit.tmp"
    tmux new-session -d -s "$session-train" -c "$rlinf_root" bash -c \
        "$train_command >$train_log 2>&1; printf '%s\\n' \$? >$train_exit_tmp && mv $train_exit_tmp $train_exit"
    train_started=true
    while [[ ! -s "$out/train-exit" ]]; do
        if ! tmux has-session -t "=$session-train" 2>/dev/null && [[ ! -s "$out/train-exit" ]]; then
            echo "Training session exited without writing a status." >&2
            exit 1
        fi
        sleep 1
    done
else
    timeout 1150 bash -c 'until [[ -s "$1/train-exit" || -s "$1/rank-0/exit" ]]; do sleep 2; done' bash "$out"
    if [[ ! -s "$out/train-exit" ]]; then
        echo "Rank 0 exited before training reported a status." >&2
        exit 1
    fi
fi
read -r status <"$out/train-exit"
exit "$status"
