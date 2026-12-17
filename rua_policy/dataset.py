"""Select published trajectories by directory. Content validation belongs to each converter."""

import hashlib
import json
import re
from pathlib import Path

DATASET = "RLinf/RUABench"
REVISION = "9ce114c78024c1b47702dbff50fa52e2c0382135"
EPISODE = re.compile(r"(?:episode_(\d+)_)?seed_(\d+)")
FOLDERS = {
    "panda_gripper": "single-arm-panda",
    "dual_arx5_gripper": "dual-arm-arx5",
    "fr3_sharpa": "single-arm-sharpa",
}
SMOKE_EPISODES = {
    "panda_gripper": "C-TR-01/warehouse/episode_000001_seed_000000",
    "dual_arx5_gripper": "B-COFFEE-01/home/seed_000000",
    "fr3_sharpa": "W-U08/warehouse/episode_000001_seed_000000",
}


def input_files(body):
    wrists = ("wrist_left.mp4", "wrist_right.mp4") if body == "dual_arx5_gripper" else ("wrist.mp4",)
    return ("trajectory.hdf5", "external.mp4", *wrists)


def body_root(path, body):
    path = Path(path).expanduser().resolve()
    name = FOLDERS[body]
    if path.name == name:
        return path
    return (path if path.name == "data" else path / "data") / name


def select(raw, tasks, scene, seed, limit, reference=None):
    records = []
    counts = {}
    pattern = reference or "*/*/*"
    for file in sorted(raw.glob(f"{pattern}/trajectory.hdf5")):
        rel = file.parent.relative_to(raw)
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


def release_files(manifest):
    release = json.loads(manifest.read_text())
    if release.get("revision") != REVISION or release.get("dataset") != DATASET:
        raise ValueError(f"{manifest} does not describe {DATASET} at {REVISION}")
    return release["files"]


def prepare_selection(ctx, args):
    rows = select(
        ctx.raw, args.task, args.scene, args.seed, args.limit or (1 if ctx.smoke else None), args.reference
    )
    manifest = ctx.raw.parent.parent / f"{ctx.raw.name}.json"
    if manifest.exists():
        release = release_files(manifest)
        for row in rows:
            checksums = {}
            for filename in input_files(ctx.embodiment):
                name = f"data/{ctx.raw.name}/{row['path']}/{filename}"
                if name not in release:
                    raise ValueError(f"Missing {name} in {manifest}")
                checksums[filename] = release[name]
                # The gripper converter already hashes every source for its LeRobot manifest.
                if ctx.embodiment == "fr3_sharpa" or filename != "trajectory.hdf5":
                    with (ctx.raw / row["path"] / filename).open("rb") as f:
                        if hashlib.file_digest(f, "sha256").hexdigest() != release[name]:
                            raise ValueError(f"SHA-256 mismatch for {name}")
            row.update(dataset=DATASET, revision=REVISION, sha256=checksums)
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    if ctx.episodes.exists() and ctx.episodes.read_text() != text:
        raise ValueError("Selection differs from the saved run. Choose a new --output.")
    ctx.episodes.write_text(text)
    return tuple(dict.fromkeys(row["task"] for row in rows))
