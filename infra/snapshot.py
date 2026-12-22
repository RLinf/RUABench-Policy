"""Pin downloads and bind selected recordings to their numeric files and MP4s."""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .artifacts import write_json
from .dataset import BODIES, DATASET, EPISODE, LAYOUTS, REVISION, body_root, select


def _manifest(root):
    return root.parent / f"{root.name}.json"


def read_release(root, layout):
    manifest = _manifest(root)
    if not manifest.is_file():
        return None
    release = json.loads(manifest.read_text())
    if release["dataset"] != DATASET or release["layout"] != layout:
        raise ValueError(f"Wrong dataset in {manifest}")
    if not release["files"] and not release.get("pending") and not release.get("local_files"):
        raise ValueError(f"Incomplete download for {root}. Rerun infra.download.")
    return release


def check(path, expected):
    # Small HDF5 files and metadata can be regular Git blobs.
    digest = hashlib.sha256()
    if len(expected) == 40:
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, lambda: digest).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path}")


def _episode_files(row):
    return (row.get("parquet", f"{row['path']}/trajectory.hdf5"), *row["videos"].values())


def bind_files(root, rows, release):
    local_files = set(release.get("local_files", ())) if release else set()
    for row in rows:
        row["files"] = {}
        for name in _episode_files(row):
            path = root / name
            expected = release["files"].get(name) if release else None
            if expected:
                check(path, expected)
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


def video_selection(root, args):
    body = BODIES[args.embodiment]
    release = read_release(root, LAYOUTS[args.format])
    pending = set(release.get("pending", ())) if release else set()
    known = set(pending)
    if release:
        known.update(Path(name).parent.as_posix() for name in release["files"])
        known.update(Path(name).parent.as_posix() for name in release.get("local_files", ()))
    rows = select(
        root,
        args.task,
        args.scene,
        args.seed,
        args.limit or (1 if args.smoke else None),
        args.reference,
        known=known,
    )
    for row in rows:
        if row["path"] in pending:
            raise ValueError(f"Incomplete download for {row['path']}. Rerun infra.download.")
        row["format"] = args.format
        row["videos"] = {
            "agentview" if name == "external.mp4" else Path(name).stem: f"{row['path']}/{name}"
            for name in body.INPUT_FILES
            if name.endswith(".mp4")
        }
    return bind_files(root, rows, release)


def _video_files(api, repo, prefix, body, tasks, reference):
    """List only requested subtrees and require complete camera sets before starting a transfer."""
    from huggingface_hub.errors import EntryNotFoundError

    selected = {}
    for path in dict.fromkeys([reference] if reference else tasks or [""]):
        folder = f"{prefix}/{path}".rstrip("/")
        found = {}
        try:
            for file in api.list_repo_tree(**repo, path_in_repo=folder, recursive=True):
                name = file.path.removeprefix(prefix + "/")
                rel, _, filename = name.rpartition("/")
                if filename not in body.INPUT_FILES:
                    continue
                parts = Path(rel).parts
                if (
                    not file.path.startswith(folder + "/")
                    or len(parts) != 3
                    or ".." in parts
                    or not EPISODE.fullmatch(parts[-1])
                ):
                    raise ValueError(f"Invalid episode in release: {file.path}")
                found.setdefault(rel, {})[filename] = file
        except EntryNotFoundError:
            raise ValueError(f"Missing file or task in release for {folder}") from None
        if not found:
            raise ValueError(f"No trajectories in release for {folder}")
        for rel, files in found.items():
            missing = set(body.INPUT_FILES) - files.keys()
            if missing:
                raise ValueError(f"Missing {min(missing)} in {prefix}/{rel}")
            selected[rel] = {f"{rel}/{name}": file for name, file in files.items()}
    return selected


def download(args):
    layout = LAYOUTS[args.format]
    body = BODIES[args.embodiment]
    reference = body.SMOKE_EPISODE if args.smoke else None
    if args.task and not all(re.fullmatch(r"[A-Z0-9-]+", task) for task in args.task):
        raise ValueError("Expected a task ID such as C-TR-01")
    if args.dry_run:
        print(DATASET, REVISION, f"{layout}/{body.FOLDER}", reference or " ".join(args.task or ["all"]))
        return
    if not args.data:
        raise ValueError("Use --data or set RUA_DATA")
    root = body_root(args.data, args.embodiment, layout)
    if not root.parent.match(layout):
        raise ValueError(f"Use a snapshot root or a folder under {layout}/")
    import fcntl

    # The manifest is replaced atomically, so lock a stable sibling for the entire update.
    root.parent.mkdir(parents=True, exist_ok=True)
    with _manifest(root).with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _download(root, body, layout, args.task, reference)


def _download(root, body, layout, tasks, reference):
    from huggingface_hub import HfApi, hf_hub_download

    from . import lerobot

    prefix = f"{layout}/{body.FOLDER}"
    # Hub filenames already include the layout and robot folder.
    local_dir = root.parents[len(Path(layout).parts)]
    api = HfApi()
    revision = api.dataset_info(DATASET, revision=REVISION, expand=["sha"]).sha
    repo = {"repo_id": DATASET, "repo_type": "dataset", "revision": revision}
    manifest = _manifest(root)
    meta = [f"meta/{name}" for name in lerobot.METADATA] if layout == lerobot.LAYOUT else []
    patterns = (
        ("data/**/*.parquet", "videos/**/*.mp4") if meta else tuple(f"*/*/*/{f}" for f in body.INPUT_FILES)
    )
    if manifest.exists():
        release = json.loads(manifest.read_text())
        if (release["dataset"], release["revision"], release["layout"]) != (DATASET, revision, layout):
            raise ValueError(f"Snapshot changed. Use a fresh RUA_DATA directory instead of {root}")
    else:
        release = {"dataset": DATASET, "revision": revision, "layout": layout, "files": {}}
        if root.is_dir() and any(root.iterdir()):
            # Check the existing metadata against the pinned release before publishing a manifest.
            if not all((root / name).is_file() for name in meta):
                raise ValueError(f"Incomplete metadata under {root}. Use a fresh RUA_DATA directory.")
            release["local_files"] = meta + sorted(
                path.relative_to(root).as_posix()
                for pattern in patterns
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
            path = Path(hf_hub_download(**repo, filename=file.path, local_dir=local_dir))
        if name in local_files or name in meta:
            check(path, digest)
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
        if meta:
            fetch_paths(meta)
            rows = lerobot.select(root, body, tasks, reference)
            selected = {row["episode_index"]: _episode_files(row) for row in rows}
        else:
            selected = _video_files(api, repo, prefix, body, tasks, reference)
        # Record the whole request before any episode can appear as a standalone local subset.
        pending = set(release.pop("pending", ()))
        known = local_files.union(files)
        pending.update(key for key, names in selected.items() if not known.issuperset(names))
        write_json(manifest, {**release, "pending": sorted(pending)})
        if meta:
            fetch_paths([name for names in selected.values() for name in names])
        else:
            files.update(
                pool.map(fetch, (file for episode in selected.values() for file in episode.values()))
            )
    pending.difference_update(selected)
    if pending:
        release["pending"] = sorted(pending)
    write_json(manifest, release)
    print(f"Downloaded {len(selected)} episode(s) to {root}")
