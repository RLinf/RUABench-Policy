"""Pin downloads and bind selected recordings to their numeric files and MP4s."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .artifacts import write_json
from .dataset import BODIES, DATASET, EPISODE, HDF5_REVISION, LAYOUTS, REVISION, body_root


def _manifest(root, layout):
    folder = root.parent.parent if layout == LAYOUTS["hdf5"] else root.parent
    return folder / f"{root.name}.json"


def read_release(root, layout, *, downloading=False):
    manifest = _manifest(root, layout)
    if not manifest.is_file():
        return None
    release = json.loads(manifest.read_text())
    if release.get("dataset") != DATASET or release.get("layout", "data") != layout:
        raise ValueError(f"Wrong dataset in {manifest}")
    if layout == LAYOUTS["hdf5"]:
        # Older HDF5 manifests used full Hub paths and sometimes recorded the branch name.
        prefix = f"{layout}/{root.name}/"
        release["files"] = {name.removeprefix(prefix): size for name, size in release["files"].items()}
        if release["revision"] != HDF5_REVISION:
            # Only attribute new downloads to the pinned release.
            release["local_files"] = sorted(set(release.get("local_files", ())).union(release["files"]))
            release["revision"] = HDF5_REVISION
    if not downloading and layout == LAYOUTS["lerobot-v21"]:
        from .lerobot import METADATA

        if any(f"meta/{name}" not in release["files"] for name in METADATA):
            raise ValueError(f"Incomplete metadata for {root}. Rerun infra.download.")
    if not downloading and not (release["files"] or release.get("pending") or release.get("local_files")):
        raise ValueError(f"Incomplete download for {root}. Rerun infra.download.")
    return release


def check_size(path, expected):
    stat = path.stat()
    # Legacy manifests only have a digest. The Hub supplies byte counts on the next download.
    if not stat.st_size or (isinstance(expected, int) and stat.st_size != expected):
        raise ValueError(f"File size mismatch for {path}")
    return stat


def _episode_files(row):
    return (row["parquet"], *row["videos"].values())


def bind_files(root, rows, release, episode_files=_episode_files):
    local_files = set(release.get("local_files", ())) if release else set()
    for row in rows:
        row["files"] = {}
        for name in episode_files(row):
            expected = release["files"].get(name) if release else None
            if release and name not in local_files:
                if expected is None:
                    raise ValueError(f"Missing file in release manifest: {name}")
                row["revision"] = release["revision"]
            stat = check_size(root / name, expected)
            row["files"][name] = [stat.st_size, stat.st_mtime_ns]
    return rows


def _hdf5_files(api, repo, prefix, body, tasks, reference):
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
    if args.task and not all(re.fullmatch(r"[A-Z0-9_-]+", task) for task in args.task):
        raise ValueError("Expected a task ID such as C-TR-01")
    root = body_root(args.data, args.embodiment, layout) if args.data else None
    if args.dry_run:
        prefix = f"{layout}/{body.FOLDER}"
        if args.format == "hdf5":
            paths = [reference] if reference else args.task or [""]
            print(
                DATASET, HDF5_REVISION, *(f"{prefix}/{path}".rstrip("/") + "/*" for path in paths), sep="\n"
            )
        else:
            release = read_release(root, layout, downloading=True) if root else None
            revision = release["revision"] if release else REVISION
            print(DATASET, revision, prefix, reference or " ".join(args.task or ["all"]))
        return
    if root is None:
        raise ValueError("Use --data or set RUA_DATA")
    if not root.parent.match(layout):
        raise ValueError(f"Use a snapshot root or a folder under {layout}/")
    import fcntl

    # The manifest is replaced atomically, so lock a stable sibling for the entire update.
    root.parent.mkdir(parents=True, exist_ok=True)
    with _manifest(root, layout).with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _download(root, body, layout, args.task, reference)


def _release(api, root, layout, body, meta):
    release = read_release(root, layout, downloading=True)
    if release:
        return release
    revision = HDF5_REVISION
    if layout != LAYOUTS["hdf5"]:
        revision = api.dataset_info(DATASET, revision=REVISION, expand=["sha"]).sha
    release = {"dataset": DATASET, "revision": revision, "layout": layout, "files": {}}
    if root.is_dir() and any(root.iterdir()):
        patterns = (
            ("data/**/*.parquet", "videos/**/*.mp4")
            if meta
            else tuple(f"*/*/*/{f}" for f in body.INPUT_FILES)
        )
        release["local_files"] = [name for name in meta if (root / name).is_file()] + sorted(
            path.relative_to(root).as_posix()
            for pattern in patterns
            for path in root.glob(pattern)
            if path.is_file()
        )
    # An interrupted metadata transfer must not look like an independent local snapshot.
    write_json(_manifest(root, layout), release)
    return release


def _download(root, body, layout, tasks, reference):
    from huggingface_hub import HfApi, hf_hub_download

    from . import lerobot

    prefix = f"{layout}/{body.FOLDER}"
    # Hub filenames already include the layout and robot folder.
    local_dir = root.parents[len(Path(layout).parts)]
    api = HfApi()
    manifest = _manifest(root, layout)
    meta = [f"meta/{name}" for name in lerobot.METADATA] if layout == lerobot.LAYOUT else []
    release = _release(api, root, layout, body, meta)
    repo = {"repo_id": DATASET, "repo_type": "dataset", "revision": release["revision"]}
    files = release["files"]
    local_files = set(release.get("local_files", ()))

    def fetch(file):
        name = file.path.removeprefix(prefix + "/")
        if name in local_files and (root / name).is_file():
            path = root / name
        else:
            path = Path(hf_hub_download(**repo, filename=file.path, local_dir=local_dir))
        check_size(path, file.size)
        return name, file.size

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
            selected = _hdf5_files(api, repo, prefix, body, tasks, reference)
        # Record the whole request before any episode can appear as a standalone local subset.
        pending = set(release.pop("pending", ()))
        pending.update(selected)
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
