"""Select RUABench LeRobot v2.1 recordings by their original task, scene and seed."""

import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .artifacts import write_json
from .dataset import BODIES, DATASET, EPISODE, REVISION, body_root

LAYOUT = "data-lerobot-v2.1"
METADATA = ("info.json", "tasks.jsonl", "episodes.jsonl", "episode_sources.jsonl", "episodes_stats.jsonl")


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


def verify_videos(root, info, index, sources):
    """Match each cached view to its source after episode and camera renumbering."""
    paths = {}
    for key, source in sources.items():
        name = info["video_path"].format(
            episode_index=index, episode_chunk=index // info["chunks_size"], video_key=key
        )
        video = root / name
        if not video.is_file() or not video.samefile(source):
            raise ValueError(f"Video source mismatch for {video}. Expected {source}")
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


def _manifest(root):
    return root.parent / f"{root.name}.json"


def _episode_files(row):
    return (row["parquet"], *row["videos"].values())


def _check(path, expected):
    # Hub metadata may be stored in Git rather than LFS.
    digest = hashlib.sha256()
    if len(expected) == 40:
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, lambda: digest).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path}")


def _cache_files(root):
    """Cover generated tables and their labels. Linked MP4s are checked against the source separately."""
    files = list((root / "data").rglob("*.parquet"))
    files.extend((root / "meta").glob("*.jsonl"))
    for name in ("meta/info.json", "meta/modality.json", "episode_sources.jsonl", "selection.json"):
        if (root / name).is_file():
            files.append(root / name)
    return {path.relative_to(root).as_posix(): path for path in files}


def write_cache_checksums(root):
    checksums = {}
    for name, path in sorted(_cache_files(root).items()):
        with path.open("rb") as stream:
            checksums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(root / "checksums.json", checksums)


def verify_cache(root):
    marker = root / "checksums.json"
    if not marker.is_file():
        raise ValueError(f"Missing cache checksums in {root}. Prepare a fresh cache.")
    expected = json.loads(marker.read_text())
    files = _cache_files(root)
    changed = expected.keys() ^ files.keys()
    if changed:
        raise ValueError(f"Missing or unexpected cache file: {root / min(changed)}")
    for name, path in files.items():
        _check(path, expected[name])


def local_selection(root, args):
    manifest = _manifest(root)
    release = json.loads(manifest.read_text()) if manifest.is_file() else None
    local_files = set(release.get("local_files", ())) if release else set()
    if release is not None:
        if release["dataset"] != DATASET or release["layout"] != LAYOUT:
            raise ValueError(f"Wrong dataset in {manifest}")
        if not release["files"]:
            raise ValueError(f"Incomplete download for {root}. Rerun infra.download.")
        for name in METADATA:
            _check(root / "meta" / name, release["files"][f"meta/{name}"])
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
    for row in rows:
        row["files"] = {}
        for name in _episode_files(row):
            path = root / name
            expected = release["files"].get(name) if release else None
            if expected:
                _check(path, expected)
            # Preserve the identity recorded by workspaces prepared before the first download.
            if not release or name in local_files:
                stat = path.stat()
                row["files"][name] = [stat.st_size, stat.st_mtime_ns]
            elif expected:
                row["files"][name] = expected
                row["revision"] = release["revision"]
            else:
                raise ValueError(f"Missing release checksum for {name}")
    return rows


def download(args):
    body = BODIES[args.embodiment]
    prefix = f"{LAYOUT}/{body.FOLDER}"
    reference = body.SMOKE_EPISODE if args.smoke else None
    if args.task and not all(re.fullmatch(r"[A-Z0-9-]+", task) for task in args.task):
        raise ValueError("Expected a task ID such as C-TR-01")
    if args.dry_run:
        print(DATASET, REVISION, prefix, reference or " ".join(args.task or ["all"]))
        return
    if not args.data:
        raise ValueError("Use --data or set RUA_DATA")
    root = body_root(args.data, args.embodiment, LAYOUT)
    if root.parent.name != LAYOUT:
        raise ValueError(f"Use a snapshot root or a folder under {LAYOUT}/")
    import fcntl

    # The manifest is replaced atomically, so lock a stable sibling for the entire update.
    root.parent.mkdir(parents=True, exist_ok=True)
    with _manifest(root).with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _download(root, body, prefix, args.task, reference)


def _download(root, body, prefix, tasks, reference):
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    revision = api.dataset_info(DATASET, revision=REVISION, expand=["sha"]).sha
    repo = {"repo_id": DATASET, "repo_type": "dataset", "revision": revision}
    manifest = _manifest(root)
    meta = [f"meta/{name}" for name in METADATA]
    if manifest.exists():
        release = json.loads(manifest.read_text())
        if (release["dataset"], release["revision"], release["layout"]) != (DATASET, revision, LAYOUT):
            raise ValueError(f"Snapshot changed. Use a fresh RUA_DATA directory instead of {root}")
    else:
        release = {"dataset": DATASET, "revision": revision, "layout": LAYOUT, "files": {}}
        if root.is_dir() and any(root.iterdir()):
            # Check the existing metadata against the pinned release before publishing a manifest.
            if not all((root / name).is_file() for name in meta):
                raise ValueError(f"Incomplete metadata under {root}. Use a fresh RUA_DATA directory.")
            release["local_files"] = meta + sorted(
                path.relative_to(root).as_posix()
                for pattern in ("data/**/*.parquet", "videos/**/*.mp4")
                for path in root.glob(pattern)
                if path.is_file()
            )
        else:
            write_json(manifest, release)
    files = release["files"]
    local_files = set(release.get("local_files", ()))

    def fetch(file):
        name = file.path.removeprefix(prefix + "/")
        digest = file.lfs.sha256 if file.lfs else file.blob_id
        if name in local_files and (root / name).is_file():
            path = root / name
        else:
            path = Path(hf_hub_download(**repo, filename=file.path, local_dir=root.parent.parent))
        if name in local_files or name in meta:
            _check(path, digest)
        if path.stat().st_size != file.size:
            raise ValueError(f"Incomplete download: {file.path}")
        return name, digest

    def fetch_paths(names):
        for start in range(0, len(names), 100):
            paths = [f"{prefix}/{name}" for name in names[start : start + 100]]
            entries = api.get_paths_info(**repo, paths=paths)
            missing = set(paths) - {entry.path for entry in entries}
            if missing:
                raise ValueError(f"Missing file in release: {min(missing)}")
            files.update(pool.map(fetch, entries))

    with ThreadPoolExecutor(max_workers=4) as pool:
        fetch_paths(meta)
        selected = select(root, body, tasks, reference)
        # Record the whole request before any episode can appear as a standalone local subset.
        pending = set(release.pop("pending", ()))
        known = local_files.union(files)
        pending.update(row["episode_index"] for row in selected if not known.issuperset(_episode_files(row)))
        write_json(manifest, {**release, "pending": sorted(pending)})
        fetch_paths([name for row in selected for name in _episode_files(row)])
    pending.difference_update(row["episode_index"] for row in selected)
    if pending:
        release["pending"] = sorted(pending)
    write_json(manifest, release)
    print(f"Downloaded {len(selected)} LeRobot episodes to {root}")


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
