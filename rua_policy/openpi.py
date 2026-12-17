"""RUABench gripper recipes for the pinned OpenPI JAX trainer and native inference."""

import json
import logging
import os
import runpy
import time
from dataclasses import replace

from . import artifacts as shared


def run(ctx):
    shared.launch(ctx, "openpi")


def configure(job, base):
    """Use the exact same tasks, transforms and asset ID for stats and training."""
    profile = job.cfg["train"].copy()
    if job.smoke:
        profile.update(job.cfg["smoke"])
    # Host topology belongs to the distributed launcher, not TrainConfig.
    profile.pop("nodes")
    profile.pop("gpus_per_node")
    profile["lr_schedule"] = replace(
        base.lr_schedule,
        warmup_steps=profile.pop("warmup_steps"),
        peak_lr=profile.pop("peak_lr"),
        decay_steps=profile.pop("decay_steps"),
        decay_lr=profile.pop("min_lr"),
    )
    profile["optimizer"] = replace(
        base.optimizer,
        weight_decay=profile.pop("weight_decay"),
        clip_gradient_norm=profile.pop("clip_grad"),
    )
    asset_id = base.data.assets.asset_id or base.data.repo_id
    if asset_id != job.cfg["asset_id"] or base.model.action_horizon != job.cfg["horizon"]:
        raise ValueError("OpenPI upstream recipe and recipe.json disagree")
    return replace(
        base,
        data=replace(base.data, task_ids=tuple(job.tasks), dataset_root=str(job.lerobot)),
        assets_base_dir=str(job.work / "assets"),
        checkpoint_base_dir=str(job.work / "checkpoints"),
        exp_name="smoke" if job.smoke else "train",
        wandb_enabled=False,
        **profile,
    )


def prepare(job, config):
    import numpy as np
    from openpi.training import data_loader
    from openpi.training.rbench import stats

    selected = shared.manifest(job, list(shared.episodes(job)))
    stats.compute(config)
    data = config.data.create(config.assets_dirs, config.model)
    data.validate_training_inputs()
    loader = data_loader.create_torch_dataset(data, config.model.action_horizon, config.model)
    samples = data_loader.transform_dataset(loader, data)
    # Validate one complete padded sample per task, including tokenizer and camera transforms.
    offset = 0
    for part in loader.datasets:
        sample = samples[offset]
        expected = (config.model.action_horizon, config.model.action_dim)
        if sample["actions"].shape != expected or not np.isfinite(sample["actions"]).all():
            raise ValueError(f"Invalid OpenPI action block at row {offset}")
        offset += len(part)
    shared.write_json(job.work / "prepared.json", selected)


def training_rank(job):
    """Validate the launch before the trainer initializes JAX on all hosts."""
    profile = job.cfg["smoke" if job.smoke else "train"]
    nodes = profile.get("nodes", 1)
    devices = profile.get("gpus_per_node", 1)
    if nodes == 1 and os.getenv("OPENPI_JAX_COORDINATOR"):
        raise ValueError("Unset OPENPI_JAX_COORDINATOR for single-host OpenPI training")
    if nodes > 1 and not os.getenv("OPENPI_JAX_COORDINATOR"):
        raise ValueError("Set OPENPI_JAX_COORDINATOR=host:port for multi-host OpenPI training")
    if int(os.getenv("OPENPI_JAX_PROCESS_COUNT", "1")) != nodes:
        raise ValueError(f"Expected OPENPI_JAX_PROCESS_COUNT={nodes} for this recipe")
    rank = int(os.getenv("OPENPI_JAX_PROCESS_ID", "0" if nodes == 1 else "-1"))
    if not 0 <= rank < nodes:
        raise ValueError(f"Set OPENPI_JAX_PROCESS_ID to a rank between 0 and {nodes - 1}")
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is not None and len([d for d in visible.split(",") if d.strip()]) != devices:
        raise ValueError(f"Expected {devices} visible GPUs per host. Check CUDA_VISIBLE_DEVICES.")
    return rank


def train(job, config):
    rank = training_rank(job)
    selected = shared.manifest(job, list(shared.episodes(job)))
    if selected != json.loads((job.work / "prepared.json").read_text()):
        raise ValueError("Selected data changed. Run prepare again in a fresh work directory.")
    logging.basicConfig(level=logging.INFO)
    runpy.run_path(str(job.repo / "scripts/train.py"))["main"](config)
    if rank == 0:
        # This trainer indexes saves by the zero-based loop index, not optimizer_step.
        path = config.checkpoint_dir / str(config.num_train_steps - 1)
        shared.trained(job, path, config.num_train_steps)


def infer(job, path):
    import numpy as np
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config

    # A fresh JAX policy starts at seed zero for this single observation.
    policy = create_trained_policy(get_config(job.cfg["config"]), path)

    def backend(obs):
        if job.cfg["embodiment"] == "panda_gripper":
            payload = {
                "observation/image": obs["main_rgb"],
                "observation/wrist_image": obs["wrist_rgb"],
                "observation/state": obs["state"],
                "prompt": obs["prompt"],
            }
        else:
            payload = {
                "images": {col: np.moveaxis(obs[view], -1, 0) for view, col in job.cfg["cameras"].items()},
                "state": obs["state"],
                "prompt": obs["prompt"],
            }
        started = time.monotonic()
        actions = np.asarray(policy.infer(payload)["actions"])
        return {"actions": actions, "model_inference_s": time.monotonic() - started}

    return shared.predict(job, path, backend)


def main(job):
    if job.stage in ("prepare", "train"):
        from openpi.training.config import get_config

        config = configure(job, get_config(job.cfg["config"]))
        return (prepare if job.stage == "prepare" else train)(job, config)

    path = shared.checkpoint(job)
    stats = path / "assets" / job.cfg["asset_id"] / "norm_stats.json"
    params = path / "params"
    if not stats.is_file() or not params.is_dir():
        raise ValueError(f"Missing JAX params or {stats}")
    if (path / "model.safetensors").exists():
        raise ValueError("A PyTorch checkpoint would override the indexed JAX parameters")
    if job.stage == "export":
        import numpy as np

        groups = json.loads(stats.read_text())["norm_stats"]
        for group in ("state", "actions"):
            for key in ("mean", "std", "q01", "q99"):
                value = np.asarray(groups[group][key], dtype=float)
                if value.shape != (job.cfg["action_dim"],) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid OpenPI {group} {key} in {stats}")
        weights = [p for p in params.rglob("*") if p.is_file()]
        required = [params / "_METADATA", params / "manifest.ocdbt"]
        shards = [p for p in weights if p.parent.name == "d"]
        if not shards or any(not p.is_file() or not p.stat().st_size for p in [*required, *shards]):
            raise ValueError(f"Incomplete Orbax parameter directory at {params}")
        return shared.export(job, path, [stats, *weights])

    return infer(job, path)


if __name__ == "__main__":
    main(shared.arguments())
