#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${RUABENCH_DUAL_DATASET:?Set RUABENCH_DUAL_DATASET to the mixed output dataset directory containing manifest.jsonl}"

task="${1:?Usage: run_conversion_node.sh TASK_ID}"
[[ "$task" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Invalid task ID: $task" >&2; exit 2; }
[[ -s "$RUABENCH_DUAL_DATASET/manifest.jsonl" ]] || {
    echo "Missing $RUABENCH_DUAL_DATASET/manifest.jsonl (run convert_task.sh --freeze first)" >&2
    exit 2
}

mkdir -p "$RUABENCH_DUAL_DATASET/locks" "$RUABENCH_DUAL_DATASET/worker-logs"
exec 9>"$RUABENCH_DUAL_DATASET/locks/$task.lock"
flock -n 9

host="$(hostname -s 2>/dev/null || hostname)"
log="$RUABENCH_DUAL_DATASET/worker-logs/$task-$host"
exec > >(tee -a "$log.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$log.exit"; exit "$rc"' EXIT

cpus="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo unknown)"
printf 'host=%s task=%s cpus=%s\n' "$host" "$task" "$cpus"
bash "$script_dir/convert_task.sh" --output "$RUABENCH_DUAL_DATASET" --task "$task"
