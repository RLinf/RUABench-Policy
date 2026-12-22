"""Build task-local numeric tables for the pinned trainers and reuse the original videos."""

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from infra.artifacts import write_json
from infra.dataset import BODIES, selected_episodes
from infra.lerobot import check_video, lines, metadata, read_table, verify_episode
from shared.gripper import hdf5_video


def _write_lines(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _table(source, index, label, offset):
    import numpy as np
    import pyarrow as pa

    n = source.num_rows
    return pa.table(
        {
            "state": source["observation.state"],
            "actions": source["action"],
            "timestamp": source["timestamp"],
            "frame_index": source["frame_index"],
            "episode_index": np.full(n, index, dtype=np.int64),
            "index": np.arange(offset, offset + n, dtype=np.int64),
            "task_index": np.full(n, label, dtype=np.int64),
        }
    )


def _stats(stats, fields, table):
    """Reuse sensor statistics and recompute only the three renumbered index columns."""
    result = {
        target: stats[key]
        for target, key in fields.items()
        if target not in ("episode_index", "index", "task_index")
    }
    for key in ("episode_index", "index", "task_index"):
        x = table[key].to_numpy()
        result[key] = {
            "min": [int(x.min())],
            "max": [int(x.max())],
            "count": [len(x)],
            "mean": [float(x.mean())],
            "std": [float(x.std())],
        }
    return result


def _link_video(source, dest, frames, recording):
    import av

    with av.open(str(source)) as container:
        check_video(container.streams.video[0], source, frames, recording)
        stats = hdf5_video.video_stats(container) if recording else None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(source.resolve(strict=True))
    return stats


def _write_task(raw, root, body, info, stats, rows):
    import pyarrow.parquet as pq

    meta = root / "meta"
    meta.mkdir(parents=True)
    fields = {
        "state": "observation.state",
        "actions": "action",
        **{name: f"observation.images.{cam}" for name, cam in body.CAMERAS.items()},
        **{name: name for name in ("timestamp", "frame_index", "episode_index", "index", "task_index")},
    }
    features = {name: info["features"][key] for name, key in fields.items()}
    chunks = info["chunks_size"]
    labels, episodes, origins, local_stats = {}, [], [], []
    offset = 0
    for i, row in enumerate(rows):
        if "parquet" in row:
            text = row["instruction"]
            source = read_table(raw, row, len(body.JOINTS))
            sensors = stats[row["episode_index"]]
        else:
            text, source, sensors = hdf5_video.read_table(raw, row, body)
        n = source.num_rows
        label = labels.setdefault(text, len(labels))
        table = _table(source, i, label, offset)
        ids = {"episode_index": i, "episode_chunk": i // chunks}
        target = root / info["data_path"].format(**ids)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, target)
        stat = target.stat()
        videos = {}
        for column, cam in body.CAMERAS.items():
            video = info["video_path"].format(**ids, video_key=column)
            sampled = _link_video(raw / row["videos"][cam], root / video, n, row.get("format"))
            if sampled is not None:
                sensors[fields[column]] = sampled
            videos[column] = video
        origins.append(
            {
                "source": row.get("parquet", f"{row['path']}/trajectory.hdf5"),
                "source_index": row.get("episode_index"),
                "source_files": row["files"],
                "table_stat": [stat.st_size, stat.st_mtime_ns],
                "source_episode": row["episode"],
                "task_id": row["task"],
                "scene": row["scene"],
                "seed": row["seed"],
                "episode_index": i,
                "task_index": label,
                "frames": n,
                "training_instruction": text,
                "videos": videos,
            }
        )
        episodes.append({"episode_index": i, "tasks": [text], "length": n})
        local_stats.append({"episode_index": i, "stats": _stats(sensors, fields, table)})
        offset += n
    count = len(rows)
    write_json(
        meta / "info.json",
        dict(
            info,
            robot_type=body.ROBOT,
            features=features,
            total_episodes=count,
            total_tasks=len(labels),
            total_frames=offset,
            total_videos=count * len(body.CAMERAS),
            total_chunks=(count + chunks - 1) // chunks,
            splits={"train": f"0:{count}"},
        ),
    )
    _write_lines(meta / "tasks.jsonl", ({"task": text, "task_index": i} for text, i in labels.items()))
    _write_lines(meta / "episodes.jsonl", episodes)
    _write_lines(meta / "episodes_stats.jsonl", local_stats)
    _write_lines(root / "episode_sources.jsonl", origins)


def verify_sources(root, body, info, source, origins):
    raw = Path(source["root"])
    for i, (row, origin) in enumerate(zip(source["selection"], origins, strict=True)):
        videos = {column: row["videos"][cam] for column, cam in body.CAMERAS.items()}
        paths = verify_episode(
            root, info, i, raw, videos, files=row["files"], table_stat=origin.get("table_stat")
        )
        if origin.get("source_index") != row.get("episode_index") or origin.get("videos") != paths:
            raise ValueError(f"Video source mismatch at {root}, episode {i}")
        if "instruction" in row and row["instruction"] != origin["training_instruction"]:
            raise ValueError(f"Inconsistent recorded instruction at {root}, episode {i}")


def prepare(raw, selection, output, embodiment):
    body = BODIES[embodiment]
    tasks = defaultdict(list)
    for row, _ in selected_episodes(selection):
        tasks[row["task"]].append(row)
    if not tasks:
        raise ValueError("No gripper trajectories selected")
    first = next(iter(tasks.values()))[0]
    if "parquet" in first:
        info = metadata(raw, body)
        wanted = {row["episode_index"] for rows in tasks.values() for row in rows}
        stats = {
            item["episode_index"]: item["stats"]
            for item in lines(raw / "meta/episodes_stats.jsonl")
            if item["episode_index"] in wanted
        }
        if stats.keys() != wanted:
            raise ValueError("Missing per-episode statistics for the selected recordings")
    else:
        info = hdf5_video.metadata(body, first["format"])
        stats = {}
    output.mkdir(parents=True, exist_ok=True)
    for task, rows in tasks.items():
        dest = output / task
        source = {"root": str(raw.resolve()), "selection": rows}
        if dest.exists():
            marker = dest / "selection.json"
            if not marker.is_file() or json.loads(marker.read_text()) != source:
                raise FileExistsError(f"Existing {dest} has different sources. Choose a new cache directory.")
            cached = json.loads((dest / "meta/info.json").read_text())
            verify_sources(dest, body, cached, source, lines(dest / "episode_sources.jsonl"))
            print(f"Reusing {dest} ({len(rows)} episodes)", flush=True)
            continue
        with tempfile.TemporaryDirectory(dir=output) as scratch:
            root = Path(scratch) / task
            _write_task(raw, root, body, info, stats, rows)
            write_json(root / "selection.json", source)
            root.rename(dest)
        print(f"Prepared {dest} ({len(rows)} episodes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embodiment", choices=[k for k, v in BODIES.items() if v.prepare_lerobot])
    for name in ("raw", "episodes", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.raw, args.episodes, args.output, args.embodiment)
