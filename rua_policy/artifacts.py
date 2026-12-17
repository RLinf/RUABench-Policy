"""Shared run artifacts, checkpoint hand-off, and LeRobot gripper inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def launch(ctx, source):
    """Run each stage in its upstream Python environment."""
    root = Path(__file__).resolve().parents[1]
    repo = ctx.repo(source)
    runtime = "rlinf" if source == "fastwam" and ctx.stage == "train" else source
    path = [repo / "src" if source in ("openpi", "fastwam") else repo, root]
    command = [
        ctx.python(runtime),
        "-m",
        f"rua_policy.{source}",
        ctx.stage,
        "--recipe",
        str(ctx.recipe),
        "--work",
        str(ctx.work),
        "--lerobot",
        str(ctx.lerobot),
        "--repo",
        str(repo),
        "--tasks",
        *ctx.tasks,
    ]
    if source == "fastwam":
        path.append(repo / "scripts")
        if ctx.stage == "train":
            rlinf = ctx.repo("rlinf")
            command += ["--rlinf", str(rlinf)]
            path.append(rlinf)
    if ctx.smoke:
        command.append("--smoke")
    if ctx.checkpoint:
        command += ["--checkpoint", str(ctx.checkpoint)]
    env = {"PYTHONPATH": os.pathsep.join(map(str, path)), "PYTHONDONTWRITEBYTECODE": "1"}
    ctx.exec(command, cwd=root, env=env)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "train", "export", "infer"))
    for option in ("recipe", "work", "lerobot", "repo"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--rlinf", type=Path)
    parser.add_argument("--tasks", nargs="*", default=[])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    job = parser.parse_args()
    job.cfg = json.loads(job.recipe.read_text())
    job.work.mkdir(parents=True, exist_ok=True)
    return job


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def joint_names(robot):
    if robot == "panda":
        return [f"panda_joint{i}" for i in range(1, 8)] + ["finger_gap_m"]
    if robot != "arx5_dual":
        raise ValueError(f"Unknown gripper layout {robot}")
    names = [f"joint{i}" for i in range(1, 7)] + ["finger_gap_m"]
    return [f"{side}/{name}" for side in ("left", "right") for name in names]


def episodes(job):
    """Resolve task-local IDs and reject mismatched labels before mixing datasets."""
    panda = job.cfg["embodiment"] == "panda_gripper"
    joints = joint_names("panda" if panda else "arx5_dual")
    if not job.tasks or len(set(job.tasks)) != len(job.tasks):
        raise ValueError("Expected a nonempty list of distinct tasks")
    for task in job.tasks:
        root = job.lerobot / task
        meta = root / "meta"
        info = json.loads((meta / "info.json").read_text())
        if (info["codebase_version"], info["fps"], info["robot_type"]) != (
            "v2.1",
            20,
            "panda" if panda else "arx5_dual",
        ):
            raise ValueError(f"Wrong LeRobot version, frame rate or robot for {task}")
        for key in ("state", "actions"):
            feature = info["features"][key]
            if (
                feature["names"] != joints
                or feature["dtype"] != "float32"
                or feature["shape"] != [len(joints)]
            ):
                raise ValueError(f"Invalid {task} {key} joint order, dtype or dimension")
        labels = {r["task_index"]: r["task"] for r in _lines(meta / "tasks.jsonl")}
        origins = _lines(root / "episode_sources.jsonl")
        rows = _lines(meta / "episodes.jsonl")
        if (
            not origins
            or len(origins) != info["total_episodes"]
            or sum(r["frames"] for r in origins) != info["total_frames"]
        ):
            raise ValueError(f"Inconsistent {task} episode/frame counts")
        for i, (origin, row) in enumerate(zip(origins, rows, strict=True)):
            text = origin["training_instruction"]
            if (
                origin["task_id"] != task
                or row["episode_index"] != i
                or origin["episode_index"] != i
                or row["length"] != origin["frames"]
                or row["tasks"] != [text]
                or labels.get(origin["task_index"]) != text
                or not text.strip()
                or text.strip().startswith("__PENDING__")
            ):
                raise ValueError(f"Inconsistent episode metadata or training instruction at {task}/{i}")
            file = root / info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i)
            yield origin, file


def manifest(job, rows):
    """Bind preparation to the selected data, including episode order and instructions."""
    digest = hashlib.sha256()
    for origin, file in rows:
        stat = file.stat()
        digest.update(
            json.dumps([origin, str(file), stat.st_size, stat.st_mtime_ns], sort_keys=True).encode()
        )
    return {"tasks": list(job.tasks), "episodes": len(rows), "input_fingerprint": digest.hexdigest()}


def observation(job):
    """Read the first recorded frame, state and instruction for native inference."""
    import io

    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    origin, file = next(episodes(job))
    cameras = job.cfg["cameras"]
    row = next(
        pq.ParquetFile(file).iter_batches(batch_size=1, columns=["state", *cameras.values()])
    ).to_pylist()[0]
    state = np.asarray(row["state"], dtype=np.float32)
    if state.shape != (job.cfg["action_dim"],) or not np.isfinite(state).all():
        raise ValueError(f"Invalid state in {file}")
    obs = {
        "episode_id": f"{origin['task_id']}/{origin['episode_index']}",
        "state": state,
        "prompt": origin["training_instruction"],
    }
    for name, column in cameras.items():
        with Image.open(io.BytesIO(row[column]["bytes"])) as frame:
            if frame.size != (640, 480):
                raise ValueError(f"Expected 640x480 image for {column}")
            obs[name] = np.asarray(frame.convert("RGB"))
    return obs


def identity(job):
    return {"model": job.cfg["model"], "embodiment": job.cfg["embodiment"], "smoke": job.smoke}


def trained(job, path, steps):
    if not path.is_dir():
        raise FileNotFoundError(f"Training finished without producing {path}")
    write_json(
        job.work / "trained.json", {**identity(job), "checkpoint": str(path.resolve()), "steps": steps}
    )


def checkpoint(job):
    """Default to this run's exact artifact. Never guess based on directory ordering."""
    if job.checkpoint:
        path = job.checkpoint.expanduser().absolute()
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    record = job.work / ("trained.json" if job.stage == "export" else "export.json")
    data = json.loads(record.read_text())
    if any(data[k] != v for k, v in identity(job).items()):
        raise ValueError(f"Run mismatch in {record}")
    return Path(data["checkpoint"]).resolve(strict=True)


def gr00t_files(path):
    """Resolve a GR00T checkpoint without following shard names outside its directory."""
    names = {"config.json", "processor_config.json", "statistics.json", "embodiment_id.json"}
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text()).get("weight_map", {}).values())
        if not shards or any(Path(name).name != name or not name.endswith(".safetensors") for name in shards):
            raise ValueError(f"Invalid model shard names in {index}")
        names.update(shards | {index.name})
    else:
        names.add("model.safetensors")
    files = [path / name for name in sorted(names)]
    for file in files:
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"Missing or empty checkpoint file: {file}")
    return files


def export(job, path, files):
    """Both models already save inference-ready weights. Index them without copying."""
    digest = hashlib.sha256()
    size = 0
    for file in sorted(files):
        digest.update(str(file.relative_to(path)).encode() + b"\0")
        with file.open("rb") as stream:
            while block := stream.read(8 * 1024 * 1024):
                digest.update(block)
                size += len(block)
    if not size:
        raise ValueError("No checkpoint files found")
    data = {**identity(job), "checkpoint": str(path), "sha256": digest.hexdigest(), "bytes": size}
    if not job.checkpoint:
        data["steps"] = json.loads((job.work / "trained.json").read_text())["steps"]
    write_json(job.work / "export.json", data)
    print(f"Indexed {path} in {job.work / 'export.json'}")


def predict(job, path, backend):
    obs = observation(job)
    write_prediction(job, path, episode=obs["episode_id"], prompt=obs["prompt"], **backend(obs))


def write_prediction(job, path, *, episode, prompt, actions, model_inference_s, **details):
    """Validate the absolute target chunk before publishing the same result format for every model."""
    import numpy as np

    actions = np.asarray(actions)
    shape = (job.cfg["horizon"], job.cfg["action_dim"])
    if actions.shape != shape or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite absolute actions with shape {shape}, got {actions.shape}")
    write_json(
        job.work / "inference.json",
        {
            **identity(job),
            "checkpoint": str(path),
            "episode": episode,
            "prompt": prompt,
            "shape": shape,
            "execute_steps": job.cfg["inference"]["execute_steps"],
            "actions": actions.tolist(),
            "model_inference_s": model_inference_s,
            **details,
        },
    )
    print(f"Predicted {shape} actions for {episode} with {path}")
