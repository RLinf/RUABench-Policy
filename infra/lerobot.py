"""Select RUABench LeRobot v2.1 recordings by their original task, scene and seed."""

import json
import os
import re
from collections import Counter
from pathlib import Path

from . import snapshot
from .dataset import BODIES, EPISODE, LAYOUTS

LAYOUT = LAYOUTS["lerobot-v21"]
METADATA = ("info.json", "tasks.jsonl", "episodes.jsonl", "episode_sources.jsonl", "episodes_stats.jsonl")
PIXEL_FORMAT = {"hdf5-lossless": "gbrp", "hdf5-light": "yuv420p"}


def video_feature(recording):
    """Describe a published HDF5 camera in the LeRobot v2.1 metadata."""
    video = {
        "video.fps": 20.0,
        "video.codec": "h264",
        "video.pix_fmt": PIXEL_FORMAT[recording],
        "video.is_depth_map": False,
        "has_audio": False,
    }
    return {
        "dtype": "video",
        "shape": [480, 640, 3],
        "names": ["height", "width", "channel"],
        "info": {**video, "video.height": 480, "video.width": 640, "video.channels": 3},
        "video_info": video,
    }


def check_video(stream, source, frames, recording=None):
    if stream.frames != frames or stream.average_rate != 20 or (stream.width, stream.height) != (640, 480):
        raise ValueError(f"Expected {frames} synchronized 640x480 frames at 20 Hz: {source}")
    if recording and (stream.codec_context.name != "h264" or stream.pix_fmt != PIXEL_FORMAT[recording]):
        raise ValueError(f"Expected {recording} video with {PIXEL_FORMAT[recording]} pixels: {source}")


def lines(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def metadata(root, body):
    info = json.loads((root / "meta/info.json").read_text())
    if (info["codebase_version"], info["fps"], info["robot_type"]) != ("v2.1", 20, body.EMBODIMENT):
        raise ValueError(f"Expected 20 Hz LeRobot v2.1 for {body.EMBODIMENT}: {root}")
    features = info["features"]
    for key in ("observation.state", "action"):
        field = features[key]
        if (
            field["dtype"] != "float32"
            or field["shape"] != [len(body.JOINTS)]
            or field["names"] != body.JOINTS
        ):
            raise ValueError(f"Unexpected joint layout for {key}: {root}")
    for camera in body.CAMERAS.values():
        feature = features.get(f"observation.images.{camera}", {})
        if feature.get("dtype") != "video" or feature.get("shape") != [480, 640, 3]:
            raise ValueError(f"Missing or invalid video feature {camera}: {root}")
    return info


def _path(pattern, index, chunk_size, camera=None):
    path = pattern.format(
        episode_index=index, episode_chunk=index // chunk_size, video_key=f"observation.images.{camera}"
    )
    if (
        Path(path).is_absolute()
        or ".." in Path(path).parts
        or not path.startswith("videos/" if camera else "data/")
    ):
        raise ValueError(f"Invalid LeRobot file path: {path}")
    return path


def verify_episode(root, info, index, source, videos, *, files=None, table_stat=None):
    """Locate the cached table and match each view to its source after renumbering."""
    ids = {"episode_index": index, "episode_chunk": index // info["chunks_size"]}
    table = root / info["data_path"].format(**ids)
    stat = table.stat()
    if table_stat is not None and table_stat != [stat.st_size, stat.st_mtime_ns]:
        raise ValueError(f"Cached table changed: {table}")
    paths = {}
    for key, path in videos.items():
        name = info["video_path"].format(**ids, video_key=key)
        video = root / name
        stat = (source / path).stat()
        expected = files.get(path) if files else None
        if isinstance(expected, list) and expected != [stat.st_size, stat.st_mtime_ns]:
            raise ValueError(f"Source video changed: {source / path}")
        if not os.path.samestat(video.stat(), stat):
            raise ValueError(f"Video source mismatch for {video}. Expected {source / path}")
        paths[key] = name
    return paths


def recordings(root, body):
    """Keep language IDs distinct from benchmark task IDs."""
    info = metadata(root, body)
    meta = root / "meta"
    prompts = {}
    for row in lines(meta / "tasks.jsonl"):
        if row["task_index"] in prompts:
            raise ValueError(f"Duplicate task index in {meta}/tasks.jsonl")
        prompts[row["task_index"]] = row["task"]
    episodes = {}
    for row in lines(meta / "episodes.jsonl"):
        if row["episode_index"] in episodes:
            raise ValueError(f"Duplicate episode index in {meta}/episodes.jsonl")
        episodes[row["episode_index"]] = row
    seen = set()
    paths = set()
    for source in lines(meta / "episode_sources.jsonl"):
        task, scene, name = (source[k] for k in ("task_id", "scene", "episode_name"))
        rel = f"{task}/{scene}/{name}"
        match = EPISODE.fullmatch(name)
        if not match or not re.fullmatch(r"[A-Z0-9-]+", task) or not re.fullmatch(r"[a-z_]+", scene):
            raise ValueError(f"Invalid source path: {rel}")
        episode, seed = match.groups()
        i, label, n = (source[k] for k in ("episode_index", "task_index", "length"))
        text = source["instruction"]
        item = episodes.get(i, {})
        if (
            i in seen
            or rel in paths
            or not 0 <= i < info["total_episodes"]
            or int(seed) != source["seed"]
            or source.get("outcome", "success") != "success"
            or item.get("length") != n
            or n <= 0
            or item.get("tasks") != [text]
            or prompts.get(label) != text
            or not text.strip()
            or text.strip().startswith("__PENDING__")
        ):
            raise ValueError(f"Inconsistent LeRobot episode or instruction at {rel} (index {i})")
        seen.add(i)
        paths.add(rel)
        yield {
            "path": rel,
            "task": task,
            "scene": scene,
            "episode": episode,
            "seed": seed,
            "episode_index": i,
            "task_index": label,
            "instruction": text,
            "length": n,
            "parquet": _path(info["data_path"], i, info["chunks_size"]),
            "videos": {
                cam: _path(info["video_path"], i, info["chunks_size"], cam) for cam in body.CAMERAS.values()
            },
        }
    if len(seen) != info["total_episodes"] or seen != episodes.keys():
        raise ValueError(f"Incomplete LeRobot episode index: {root}")


def select(root, body, tasks, reference, *, local=False, release=None, scene=None, seed=None, limit=None):
    counts = Counter()
    selected = []
    pending = set(release.get("pending", ())) if release else set()
    known = set(release["files"]).union(release.get("local_files", ())) if release else set()
    for row in recordings(root, body):
        task = row["task"]
        if (tasks and task not in tasks) or (reference and row["path"] != reference):
            continue
        if (scene and scene != row["scene"]) or (seed is not None and seed != row["seed"]):
            continue
        if limit and counts[task] >= limit:
            continue
        if row["episode_index"] in pending:
            raise ValueError(f"Incomplete download for {task}. Rerun infra.download with --task {task}.")
        if local and not (root / row["parquet"]).is_file():
            if row["parquet"] in known:
                raise FileNotFoundError(root / row["parquet"])
            continue
        selected.append(row)
        counts[task] += 1
    missing = set(tasks or ()) - counts.keys()
    if not selected or missing:
        raise ValueError(
            f"No matching LeRobot recordings for {reference or sorted(missing) or 'this selection'}"
        )
    return selected


def local_selection(root, args):
    release = snapshot.read_release(root, LAYOUT)
    if release:
        for name in METADATA:
            snapshot.check_size(root / "meta" / name, release["files"][f"meta/{name}"])
    rows = select(
        root,
        BODIES[args.embodiment],
        args.task,
        args.reference,
        local=True,
        release=release,
        scene=args.scene,
        seed=args.seed,
        limit=args.limit or (1 if args.smoke else None),
    )
    return snapshot.bind_files(root, rows, release)


def read_table(root, row, width):
    """Check the original row IDs before assigning indices in a training subset."""
    import numpy as np
    import pyarrow.parquet as pq

    path = root / row["parquet"]
    table = pq.read_table(path)
    n = row["length"]
    if (
        table.num_rows != n
        or not np.array_equal(table["frame_index"].to_numpy(), np.arange(n))
        or not np.all(table["episode_index"].to_numpy() == row["episode_index"])
        or not np.all(table["task_index"].to_numpy() == row["task_index"])
        or not np.array_equal(table["next.done"].to_numpy(), np.arange(n) == n - 1)
        or not np.allclose(table["timestamp"].to_numpy(), np.arange(n) / 20, atol=1e-4, rtol=0)
    ):
        raise ValueError(f"Inconsistent episode, task, timestamps or frame count: {path}")
    for key in ("observation.state", "action"):
        values = np.stack(table[key].to_numpy())
        if values.shape != (n, width) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key}: {path}")
    return table
