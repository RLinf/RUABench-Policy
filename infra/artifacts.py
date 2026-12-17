"""Track stages, index checkpoints and save predictions."""

import hashlib
import json
from pathlib import Path


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def identity(job):
    return {"model": job.cfg["model"], "embodiment": job.cfg["embodiment"], "smoke": job.smoke}


def prepared(directory, selection, *, allow_metadata=False):
    """Check the saved data selection before loading model weights."""
    record = json.loads((directory / "prepared.json").read_text())
    inputs = {key: record.get(key) for key in selection} if allow_metadata else record
    if inputs != selection:
        raise ValueError("Training inputs changed. Run prepare again in a fresh work directory.")
    return record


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
    stage, name = ("train", "trained.json") if job.stage == "export" else ("export", "export.json")
    record = job.work / name
    if not record.is_file():
        raise FileNotFoundError(f"Run {stage} first under {job.work} or pass --checkpoint")
    data = json.loads(record.read_text())
    if any(data[k] != v for k, v in identity(job).items()):
        raise ValueError(f"Run mismatch in {record}")
    return Path(data["checkpoint"]).resolve(strict=True)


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
