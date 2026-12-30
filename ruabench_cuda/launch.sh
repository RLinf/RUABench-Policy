#!/usr/bin/env bash
# All visible GPUs per node; EXPECTED_GPUS counts the whole allocation.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$DEX_SFT_ROOT"
: "${EXPECTED_GPUS:?Set EXPECTED_GPUS to the number allocated for the formal job}"
: "${DATA_CACHE:?Set DATA_CACHE to the prepared formal dataset directory}"
: "${EXPECT_TASKS_FILE:?Set EXPECT_TASKS_FILE to a JSON list of the intended training task IDs}"
: "${TRAIN_STEPS:?Set TRAIN_STEPS after auditing the frame counts and budget}"
: "${RUN_NAME:?Set a unique RUN_NAME for this model}"
OUTPUT_ROOT=${OUTPUT_ROOT:-$DEX_SFT_ROOT/outputs}
nnodes=${NNODES:-1}
node_rank=${NODE_RANK:-0}
if (( nnodes < 1 || EXPECTED_GPUS % nnodes != 0 || node_rank < 0 || node_rank >= nnodes )); then
    echo "Invalid node topology" >&2; exit 2
fi
local_gpus=$((EXPECTED_GPUS / nnodes))
if (( nnodes == 1 )); then
    rendezvous=(--standalone)
else
    : "${MASTER_ADDR:?Set the rank-zero host address}" "${MASTER_PORT:?Set the shared rendezvous port}" "${RDZV_ID:?Set a unique rendezvous id}"
    rendezvous=(--nnodes="$nnodes" --node-rank="$node_rank" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --rdzv-id="$RDZV_ID" --rdzv-conf=timeout=300)
    [[ "${MICROBATCH:-1}" != auto ]] || { echo 'Multinode requires an explicit microbatch' >&2; exit 2; }
fi
mkdir -p "$OUTPUT_ROOT"
audit=$(mktemp "$OUTPUT_ROOT/launch.XXXXXXXX")
{
    date -u
    nvidia-smi -L
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-(unset)}"
    printf 'world_size=%s node_rank=%s ranks=%s..%s placement=DDP-ZeRO1 output=%s/%s\n' "$EXPECTED_GPUS" "$node_rank" "$((node_rank*local_gpus))" "$(((node_rank+1)*local_gpus-1))" "$OUTPUT_ROOT" "$RUN_NAME"
    "$DEX_PYTHON" - "$EXPECTED_GPUS" "$DATA_CACHE" "$EXPECT_TASKS_FILE" "$OUTPUT_ROOT/$RUN_NAME" "$local_gpus" "$@" <<'PY'
import json, sys, torch
from pathlib import Path
from ruabench_cuda.data import CachedData
world = int(sys.argv[1])
if torch.cuda.device_count() != int(sys.argv[5]) or world < 2:
    raise SystemExit(f'Expected {sys.argv[5]} local GPUs, visible {torch.cuda.device_count()}')
data = CachedData(sys.argv[2])
tasks = json.loads(Path(sys.argv[3]).read_text())
if data.ready['diagnostic'] or not tasks or set(tasks) != set(data.ready['train_frames']):
    raise SystemExit('Dataset is diagnostic or training task set differs from requested scope')
run = Path(sys.argv[4])
if '--resume' in sys.argv[6:]:
    checkpoint = Path(json.loads((run/'latest.json').read_text())['path'])
    contract = json.loads((checkpoint/'contract.json').read_text())
    if contract['world_size'] != world or contract['dataset'] != data.ready:
        raise SystemExit('Resume checkpoint world size or dataset differs')
    print('resume', checkpoint, 'saved ranks', contract['world_size'])
elif run.exists():
    raise SystemExit(f'Output already exists: {run}')
else:
    print('fresh initialization; no rank-sharded optimizer to restore')
print('training frames per task',data.ready['train_frames'])
PY
} | tee "$audit"
if [[ "${MICROBATCH:-1}" == auto ]]; then
    if [[ " $* " == *" --resume "* ]]; then
        MICROBATCH=$("$DEX_PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1]))["microbatch"])' "$OUTPUT_ROOT/$RUN_NAME/run.json")
    else
        probe_log="${audit}.throughput.log"
        results="${audit}.throughput.jsonl"
        measure() {
            "$DEX_PYTHON" -m torch.distributed.run --standalone --max-restarts=0 --nproc-per-node="$EXPECTED_GPUS" \
                ruabench_cuda/measure_throughput.py --data "$DATA_CACHE" --results "$results" --candidates "$@" > "$probe_log" 2>&1
        }
        if ! measure 16 32; then
            if ! grep -q 'DEX_MICROBATCH_CUDA_OOM' "$probe_log"; then cat "$probe_log" >&2; exit 1; fi
            if [[ ! -s "$results" ]]; then
                probe_log="${audit}.smaller-throughput.log"
                measure 8 || { cat "$probe_log" >&2; exit 1; }
            fi
        fi
        MICROBATCH=$("$DEX_PYTHON" ruabench_cuda/measure_throughput.py --select --results "$results")
        cat "$results" | tee -a "$audit"
    fi
    echo "Selected microbatch=$MICROBATCH, accumulation=$((128 / EXPECTED_GPUS / MICROBATCH))" | tee -a "$audit"
fi
exec "$DEX_PYTHON" -m torch.distributed.run "${rendezvous[@]}" --max-restarts=0 --nproc-per-node="$local_gpus" \
    ruabench_cuda/train.py --data "$DATA_CACHE" --output-root "$OUTPUT_ROOT" --name "$RUN_NAME" \
    --microbatch "${MICROBATCH:-1}" --steps "$TRAIN_STEPS" --stop-after "${STOP_AFTER:-$TRAIN_STEPS}" "$@"
