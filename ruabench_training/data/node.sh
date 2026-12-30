#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
p="${RUABENCH_PROJECT:-/path/to/project}"
rr="${RUABENCH_PREP_RUN:-$p/runs/gr00t-n17-mixed}"
task="${1:?Usage: node.sh TASK_ID [entry|work]}"
phase="${2:-entry}"
node="$(hostname)"
log="$rr/nodes/$task/$node"
mkdir -p "$log"
if [[ "$phase" == entry ]]; then
  if [[ -n "${NODE_INIT_SCRIPT:-}" ]]; then
    bash "$NODE_INIT_SCRIPT" & sshpid=$!
    trap 'kill -TERM "$sshpid" 2>/dev/null || true' EXIT
  fi
  export TMUX_TMPDIR=/tmp
  if ! command -v tmux >/dev/null; then export PATH="$rr/bin:$PATH"; fi
  command -v tmux >/dev/null
  tmux new-session -d -s groot-video "bash '$script_dir/node.sh' '$task' work >'$log/worker.log' 2>&1; echo \$? >'$log/exit-code'"
  while [[ ! -s "$log/exit-code" ]]; do sleep 5; done
  exit "$(cat "$log/exit-code")"
fi
if [[ -n "${ENV_SETUP_SCRIPT:-}" ]]; then
  source "$ENV_SETUP_SCRIPT"
fi
ray_bin="${RAY_BIN:-ray}"
python_bin="${PYTHON_BIN:-python3}"
export PYTHONPATH="$repo_root:$repo_root/ruabench_training:$script_dir${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAY_USAGE_STATS_ENABLED=0
cd "$rr"
"$ray_bin" start --head --node-ip-address=127.0.0.1 --port=6379 --num-cpus=16 --num-gpus=0 --object-store-memory=200000000 --include-dashboard=false --disable-usage-stats
trap '"$ray_bin" stop --force >/dev/null 2>&1 || true' EXIT
"$python_bin" -u "$script_dir/video.py" "$task" 127.0.0.1:6379
