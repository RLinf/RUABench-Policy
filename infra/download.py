"""Download a reference episode, selected tasks or one full embodiment."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import snapshot
from .artifacts import write_json
from .dataset import (
    BODIES,
    DATASET,
    FOLDERS,
    HDF5_REVISION,
    SMOKE_EPISODES,
    add_format,
    body_root,
    hdf5_release,
    input_format,
)


def patterns(body, tasks, smoke):
    prefix = f"data/{FOLDERS[body]}"
    if smoke:
        return [f"{prefix}/{SMOKE_EPISODES[body]}/*"]
    if any(not t or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in t) for t in tasks):
        raise ValueError("Expected a task ID such as C-TR-01")
    return [f"{prefix}/{task}/*" for task in tasks]


def fetch(root, body, include):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, GatedRepoError

    manifest = root / f"{FOLDERS[body]}.json"
    rows = {}
    if manifest.exists():
        release = hdf5_release(manifest)
        if release["revision"] != HDF5_REVISION:
            raise ValueError(f"Snapshot changed. Use a fresh RUA_DATA directory instead of {root}")
        rows = release["files"]
    inputs = tuple("/" + name for name in BODIES[body].INPUT_FILES)
    repo = {"repo_id": DATASET, "repo_type": "dataset", "revision": HDF5_REVISION}
    api = HfApi()

    def download(file):
        target = hf_hub_download(**repo, filename=file.path, local_dir=root)
        if Path(target).stat().st_size != file.size or not file.lfs:
            raise ValueError(f"Incomplete download or missing release checksum for {file.path}")
        return file.path, file.lfs.sha256

    # Query only the selected subtrees, even on the first download of a single episode.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for pattern in dict.fromkeys(include):
            try:
                tree = api.list_repo_tree(**repo, path_in_repo=pattern.removesuffix("/*"), recursive=True)
                files = [f for f in tree if f.path.endswith(inputs)]
                if not any(f.path.endswith("/trajectory.hdf5") for f in files):
                    raise SystemExit(f"No trajectories in release for {pattern}")
                rows.update(pool.map(download, files))
            except GatedRepoError:
                raise SystemExit(
                    f"Request dataset access at https://huggingface.co/datasets/{DATASET} and run hf auth login."
                ) from None
            except EntryNotFoundError:
                raise SystemExit(f"Missing file or task in release for {pattern}") from None
    write_json(manifest, {"dataset": DATASET, "revision": HDF5_REVISION, "files": rows})
    print(f"Recorded {len(rows)} file checksums in {manifest}")


def main():
    p = argparse.ArgumentParser(prog="python -m infra.download", description=__doc__, allow_abbrev=False)
    p.add_argument("embodiment", choices=FOLDERS)
    p.add_argument("--data", type=Path, default=os.getenv("RUA_DATA"), help="snapshot destination")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="all recordings for this embodiment")
    group.add_argument("--smoke", action="store_true", help="only the reference episode for this embodiment")
    group.add_argument("--task", action="append", help="all scenes for a task ID (repeatable)")
    p.add_argument("--dry-run", action="store_true")
    add_format(p)
    args = p.parse_args()
    args.format = input_format(p, args.format)
    if args.format != "hdf5":
        try:
            return snapshot.download(args)
        except (ValueError, OSError) as exc:
            p.error(str(exc))
    if args.all:
        selected = [f"data/{FOLDERS[args.embodiment]}/*"]
    else:
        try:
            selected = patterns(args.embodiment, args.task, args.smoke)
        except ValueError as exc:
            p.error(str(exc))
    if args.dry_run:
        print(DATASET, HDF5_REVISION, *selected, sep="\n")
        return
    if not args.data:
        p.error("Use --data or set RUA_DATA")
    directory = body_root(args.data, args.embodiment)
    if directory.parent.name != "data":
        p.error("Downloads require a snapshot root, its data/ directory or data/<embodiment-folder>")
    try:
        fetch(directory.parent.parent, args.embodiment, selected)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
