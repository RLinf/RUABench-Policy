"""Download one reference episode or selected tasks from a fixed RUABench release."""

import argparse
import os
from pathlib import Path

from .artifacts import write_json
from .dataset import DATASET, FOLDERS, REVISION, SMOKE_TASKS, body_root, input_files, release_files


def patterns(body, tasks, smoke):
    prefix = f"data/{FOLDERS[body]}"
    if smoke:
        task, scene = SMOKE_TASKS[body]
        folder = "seed_000000" if body == "dual_arx5_gripper" else "episode_000001_seed_000000"
        return [f"{prefix}/{task}/{scene}/{folder}/*"]
    if any(not t or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in t) for t in tasks):
        raise ValueError("Expected a task ID such as C-TR-01")
    return [f"{prefix}/{task}/*" for task in tasks]


def fetch(root, body, include):
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import GatedRepoError

    manifest = root / f"{FOLDERS[body]}.json"
    rows = release_files(manifest) if manifest.exists() else {}
    inputs = tuple("/" + name for name in input_files(body))
    repo = {"repo_id": DATASET, "repo_type": "dataset", "revision": REVISION}
    api = HfApi()
    try:
        snapshot_download(**repo, allow_patterns=include, local_dir=root, max_workers=4)
        for pattern in include:
            tree = api.list_repo_tree(**repo, path_in_repo=pattern.removesuffix("/*"), recursive=True)
            files = [f for f in tree if f.path.endswith(inputs)]
            if not any(f.path.endswith("/trajectory.hdf5") for f in files):
                raise ValueError(f"No trajectories in release for {pattern}")
            for f in files:
                if (root / f.path).stat().st_size != f.size or not f.lfs:
                    raise ValueError(f"Incomplete download or missing release checksum for {f.path}")
                rows[f.path] = f.lfs.sha256
    except GatedRepoError:
        raise SystemExit(
            f"Request dataset access at https://huggingface.co/datasets/{DATASET} and run hf auth login."
        ) from None
    write_json(manifest, {"dataset": DATASET, "revision": REVISION, "files": rows})
    print(f"Recorded {len(rows)} file checksums in {manifest}")


def main():
    p = argparse.ArgumentParser(prog="python -m rua_policy.download", description=__doc__)
    p.add_argument("embodiment", choices=FOLDERS)
    p.add_argument("--data", type=Path, default=os.getenv("RUA_DATA"), help="snapshot destination")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true", help="only the reference episode for this embodiment")
    group.add_argument("--task", action="append", help="all scenes for a task ID (repeatable)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    selected = patterns(args.embodiment, args.task, args.smoke)
    if args.dry_run:
        print(DATASET, REVISION, *selected, sep="\n")
        return
    if not args.data:
        p.error("Use --data or set RUA_DATA")
    root = body_root(args.data, args.embodiment).parent.parent
    fetch(root, args.embodiment, selected)


if __name__ == "__main__":
    main()
