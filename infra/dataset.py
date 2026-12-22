"""Select published trajectories and bind each workspace to its input files."""

import hashlib
import json
import os
import re
from pathlib import Path

from dual_arx5_gripper import data as arx5
from fr3_sharpa import data as wave01
from panda_gripper import data as panda

BODIES = {body.__package__: body for body in (panda, arx5, wave01)}
DATASET = "RLinf/RUABench"
REVISION = "main"
# The original recordings were removed when the video releases moved under data/.
HDF5_REVISION = "9e2ee2ae2046d79d08cd3eb7724f62dfe2aee7cc"
EPISODE = re.compile(r"(?:episode_(\d+)_)?seed_(\d+)")
FOLDERS = {name: body.FOLDER for name, body in BODIES.items()}
SMOKE_EPISODES = {name: body.SMOKE_EPISODE for name, body in BODIES.items()}
LAYOUTS = {
    "lerobot-v21": "data/RUABench_lerobot_v21_video",
    "hdf5-lossless": "data/RUABench_hdf5_video",
    "hdf5-light": "data/RUABench_hdf5_video_compressed",
    "hdf5": "data",
}
FORMATS = tuple(LAYOUTS)


def add_format(parser):
    parser.add_argument(
        "--format",
        choices=FORMATS,
        help="published recording format (default: lerobot-v21)",
    )


def input_format(parser, value):
    """Apply the environment default only when selecting new input data."""
    value = value or os.getenv("RUA_DATA_FORMAT", "lerobot-v21")
    if value not in FORMATS:
        parser.error(f"RUA_DATA_FORMAT must be one of {', '.join(FORMATS)}")
    return value


def body_root(path, body, layout="data"):
    path = Path(path).expanduser().resolve()
    name = FOLDERS[body]
    if path.name == name:
        return path
    layout = Path(layout)
    if path.name == layout.name:
        return path / name
    if path.name == "data":
        layout = layout.relative_to("data")
    return path / layout / name


def select(raw, tasks, scene, seed, limit, reference=None, *, known=()):
    records = []
    counts = {}
    pattern = reference or "*/*/*"
    paths = {file.parent.relative_to(raw) for file in raw.glob(f"{pattern}/trajectory.hdf5")}
    # Include missing or interrupted downloads before applying the per-task limit.
    paths.update(Path(name) for name in known if not reference or name == reference)
    for rel in sorted(paths):
        task, location, name = rel.parts
        if (tasks and task not in tasks) or (scene and location != scene):
            continue
        match = EPISODE.fullmatch(name)
        if not match:
            raise ValueError(f"Unrecognised trajectory directory {rel}")
        episode, digits = match.groups()
        if seed is not None and digits != seed:
            continue
        if limit and counts.get(task, 0) >= limit:
            continue
        records.append(
            {"path": rel.as_posix(), "task": task, "scene": location, "seed": digits, "episode": episode}
        )
        counts[task] = counts.get(task, 0) + 1
    if reference and not records:
        raise ValueError(
            f"Missing reference episode {raw / reference}. Download it with --smoke or select --task."
        )
    missing = set(tasks) - counts.keys()
    if not records or missing:
        raise ValueError(f"No matching trajectory.hdf5 under {raw} for {sorted(missing) or 'this selection'}")
    return records


def selected_episodes(path):
    """Read the saved order and keep the original identifiers attached to each row."""
    seen = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rel = Path(row["path"])
        match = EPISODE.fullmatch(rel.name)
        if (
            not match
            or rel.is_absolute()
            or ".." in rel.parts
            or len(rel.parts) != 3
            or rel.parts[:2] != (row["task"], row["scene"])
            or rel in seen
        ):
            raise ValueError(f"Invalid or duplicate episode path: {rel}")
        seen.add(rel)
        episode, seed = match.groups()
        if row["seed"] != seed or row.get("episode") != episode:
            raise ValueError(f"Manifest identifiers disagree with {rel}")
        yield row, rel


def hdf5_release(manifest):
    release = json.loads(manifest.read_text())
    # Older local snapshots recorded the branch name instead of the resolved commit.
    if release.get("revision") not in (REVISION, HDF5_REVISION) or release.get("dataset") != DATASET:
        raise ValueError(f"{manifest} does not describe the original {DATASET} release.")
    return release


def _verify_episode(raw, row, body, release):
    """The gripper converter hashes the trajectory itself when it builds the cache."""
    checksums = {}
    files = release["files"]
    for filename in body.INPUT_FILES:
        name = f"data/{raw.name}/{row['path']}/{filename}"
        if name not in files:
            raise ValueError(f"Missing {name} in {raw.name}.json")
        checksums[filename] = files[name]
        if body.prepare_lerobot and filename == "trajectory.hdf5":
            continue
        with (raw / row["path"] / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != files[name]:
                raise ValueError(f"SHA-256 mismatch for {name}")
    row.update(dataset=DATASET, revision=release["revision"], sha256=checksums)


def prepare_selection(ctx, args):
    if ctx.format == "lerobot-v21":
        from .lerobot import local_selection

        rows = local_selection(ctx.raw, args)
    elif ctx.format == "hdf5":
        rows = hdf5_selection(ctx.raw, args)
    else:
        from .snapshot import video_selection

        rows = video_selection(ctx.raw, args)
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    if ctx.episodes.exists() and ctx.episodes.read_text() != text:
        raise ValueError("Selection differs from the saved run. Choose a new --output.")
    ctx.episodes.write_text(text)
    return tuple(dict.fromkeys(row["task"] for row in rows))


def hdf5_selection(raw, args):
    rows = select(
        raw, args.task, args.scene, args.seed, args.limit or (1 if args.smoke else None), args.reference
    )
    manifest = raw.parent.parent / f"{raw.name}.json"
    if manifest.exists():
        release = hdf5_release(manifest)
        for row in rows:
            _verify_episode(raw, row, BODIES[args.embodiment], release)
    return rows
