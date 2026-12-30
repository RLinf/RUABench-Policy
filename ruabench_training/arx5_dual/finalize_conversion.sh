#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
dataset="${1:-${RUABENCH_DUAL_DATASET:-}}"
: "${dataset:?Usage: finalize_conversion.sh [DATASET_PATH] (or set RUABENCH_DUAL_DATASET)}"

python_bin="${PYTHON_BIN:-python3}"
export PYTHONPATH="$repo_root:$script_dir${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NO_ALBUMENTATIONS_UPDATE=1

"$python_bin" - "$dataset" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
jobs = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines() if line.strip()]
if not jobs:
    raise SystemExit("manifest.jsonl is empty")

missing = []
for job in jobs:
    idx = job["id"]
    chunk = f"chunk-{idx // 1000:03d}"
    episode = f"episode_{idx:06d}"
    receipt = root / "receipts" / job["task"] / f"{idx:06d}.json"
    table = root / "data" / chunk / f"{episode}.parquet"
    if not receipt.is_file() or not table.is_file():
        missing.append(idx)
        continue
    result = json.loads(receipt.read_text())
    assert result["id"] == idx and result["frames"] == job["n"]
    assert result["finger"] == job["finger"]
    assert set(result["cams"]) == {"front", "left_wrist", "right_wrist"}
    for camera, metrics in result["cams"].items():
        video_path = root / "videos" / chunk / f"observation.images.{camera}" / f"{episode}.mp4"
        assert video_path.stat().st_size == metrics["bytes"] and metrics["worst_mae"] <= 8.0

if missing:
    raise SystemExit(f"{len(missing)} episodes still missing. First IDs: {missing[:12]}")

total_frames = sum(job["n"] for job in jobs)
tasks = len({job["task"] for job in jobs})
print(f"Verified receipts, parquets, and 3-view videos: tasks={tasks} episodes={len(jobs)} frames={total_frames}")
PY

"$python_bin" -m gr00t.data.stats \
    --dataset-path "$dataset" \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path "$script_dir/dual_config.py"

"$python_bin" - "$dataset" <<'PY'
import json
from pathlib import Path
import sys

import numpy as np
from dual_config import CAMERAS, GROUPS, TAG, config
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.state_action.state_action_processor import StateActionProcessor

root = Path(sys.argv[1])
loader = LeRobotEpisodeLoader(root, config)
processor = StateActionProcessor(
    {TAG.value: config},
    {TAG.value: loader.get_dataset_statistics()},
    use_relative_action=True,
    use_percentiles=False,
)
origins = [json.loads(line) for line in (root / "episode_sources.jsonl").read_text().splitlines() if line.strip()]
assert len(loader) == len(origins)

samples = {}
for origin in origins:
    samples.setdefault((origin["task_id"], origin.get("scene")), origin)

report = []
for origin in samples.values():
    index = origin["episode_index"]
    frame = origin["frames"] - 16
    df = loader.load_episode(index, lambda _: np.array([frame]))
    step = extract_step_data(df, frame, config, TAG)
    assert step.text == origin["training_instruction"]
    assert all(np.asarray(step.images[camera][0]).shape == (480, 640, 3) for camera in CAMERAS)
    assert np.concatenate([step.actions[key] for key in GROUPS], axis=1).shape == (16, 14)
    restored = processor.unapply_action(
        processor.apply_action(step.actions, TAG.value, step.states),
        TAG.value,
        step.states,
    )
    max_error = max(float(np.max(np.abs(step.actions[key] - restored[key]))) for key in GROUPS)
    assert max_error <= 1e-5, (index, max_error)
    report.append(
        {
            "episode": index,
            "task": origin["task_id"],
            "scene": origin.get("scene"),
            "max_error": max_error,
        }
    )

out = root / "loader-verification.json"
tmp = out.with_suffix(".tmp")
tmp.write_text(json.dumps(report, indent=2) + "\n")
tmp.replace(out)
print(f"Official loader verified {len(report)} task/scene samples across {len({s['task'] for s in report})} tasks.")
PY
