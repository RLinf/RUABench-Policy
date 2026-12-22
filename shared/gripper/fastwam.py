"""FastWAM training with RLinf FSDP2 and offline inference on recorded observations."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path

from infra import artifacts, sources
from shared.gripper import data as gripper_data
from shared.gripper import fastwam_prepare


def launch(ctx):
    repo = ctx.repo("fastwam")
    paths = [repo / "src", sources.ROOT, repo / "scripts"]
    options = {"lerobot": ctx.lerobot, "repo": repo, "tasks": ctx.tasks}
    runtime = "fastwam"
    if ctx.stage == "train":
        runtime = "rlinf"
        options["rlinf"] = ctx.repo("rlinf")
        paths.append(options["rlinf"])
    ctx.launch(runtime, paths=paths, **options)


def scale_smoke(profile, count, env):
    profile.update(nodes=1, gpus_per_node=count)
    env["FASTWAM_GPUS"] = str(count)


def _environment(job):
    """Configure the FastWAM worker before it imports upstream libraries."""
    if job.stage != "export":
        root = Path(os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", "")).expanduser().resolve()
        if not (root / "Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth").is_file():
            raise FileNotFoundError("Set DIFFSYNTH_MODEL_BASE_PATH to the parent of Wan-AI/Wan2.2-TI2V-5B/")
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(root)
    os.environ.pop(f"{fastwam_prepare.namespace(job.repo).upper()}_SMOKE_EPISODES", None)
    os.environ.update(
        DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_CACHE=str(job.work / "arrow_cache"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )


def prepare(job):
    _environment(job)
    if any((job.work / f).exists() for f in ("trained.json", "export.json")):
        raise FileExistsError("Choose a fresh output directory to preserve existing checkpoint statistics.")
    fastwam_prepare.prepare(job)


def training_config(job):
    return f"{fastwam_prepare.namespace(job.repo)}_{job.cfg['training_config']}"


def train_args(job, backbone, arm):
    """Launch real SFT in both profiles. The upstream smoke probe disables saves."""
    datasets = [str(job.lerobot / task) for task in job.tasks]
    train = job.cfg["train"]
    profile = job.cfg["smoke"] if job.smoke else train
    micro = profile["micro_batch_size"]
    command = [
        sys.executable,
        "-u",
        str(job.rlinf / "examples/sft/train_vla_sft.py"),
        "--config-name",
        training_config(job),
        "data.train_data_paths=" + json.dumps(datasets, ensure_ascii=False),
        "actor.model.fastwam.config_dir=" + json.dumps(str(job.work), ensure_ascii=False),
        "actor.model.fastwam.config_name=resolved-config",
        "actor.model.fastwam.overrides=[]",
        "data.text_embedding_cache_dir=" + json.dumps(str(job.work / "text_cache"), ensure_ascii=False),
        f"cluster.num_nodes={profile['nodes']}",
        f"actor.micro_batch_size={micro}",
        f"actor.optim.lr={train['learning_rate']}",
        f"actor.optim.lr_warmup_steps_ratio={train['warmup_ratio']}",
        f"actor.optim.weight_decay={train['weight_decay']}",
        f"actor.optim.clip_grad={train['clip_grad']}",
        "runner.require_optimizer_step=true",
        "hydra.run.dir=" + json.dumps(str(job.work), ensure_ascii=False),
    ]
    if job.smoke:
        # RLinf assigns physical GPU IDs to workers and replaces CUDA_VISIBLE_DEVICES.
        devices = os.getenv("CUDA_VISIBLE_DEVICES")
        visible = [int(v) for v in devices.split(",")] if devices is not None else []
        count = int(os.getenv("FASTWAM_GPUS", len(visible) or profile["gpus_per_node"]))
        if count < 1 or (visible and count > len(visible)) or len(set(visible)) != len(visible):
            raise ValueError("FASTWAM_GPUS must fit within the allocated devices")
        selected = sorted(visible[:count]) if visible else list(range(count))
        if selected[0] < 0:
            raise ValueError("Select numeric GPU IDs for FastWAM training")
        placement = ",".join(map(str, selected))
        steps = profile["steps"]
        command.extend(
            [
                "cluster.component_placement.actor=" + json.dumps(placement),
                f"actor.global_batch_size={count * micro}",
                "actor.fsdp_config.gradient_checkpointing=true",
                # Gather one linear layer at a time instead of all 6B parameters on each smoke GPU.
                "+actor.fsdp_config.wrap_policy.module_classes_to_wrap=[Linear]",
                "data.num_workers=0",
                "runner.max_epochs=-1",
                f"runner.max_steps={steps}",
                f"runner.save_interval={steps}",
            ]
        )
    else:
        command.extend(
            [
                f"actor.global_batch_size={train['global_batch_size']}",
                f"runner.max_epochs={train['max_epochs']}",
                f"runner.save_interval={train['save_interval']}",
            ]
        )
    prefix = fastwam_prepare.namespace(job.repo).upper()
    env = {
        "EMBODIED_PATH": str(job.rlinf / "examples/sft"),
        f"{prefix}_FASTWAM_ROOT": str(job.repo),
        f"{prefix}_{arm}_DATA_ROOT": str(job.lerobot),
        f"{prefix}_{arm}_FASTWAM_ARTIFACTS": str(job.work),
        f"{prefix}_{arm}_ACTION_DIT_PATH": str(backbone),
        f"{prefix}_{arm}_RUN_DIR": str(job.work / "train"),
        "RAY_USAGE_STATS_ENABLED": "0",
    }
    return command, env


def dcp_directory(path):
    if path.name != "dcp_checkpoint":
        path = path / "actor/dcp_checkpoint"
    if not (path / ".metadata").is_file() or not any(path.glob("*.distcp")):
        raise FileNotFoundError(f"Expected FSDP2 metadata and checkpoint shards under {path}")
    return path


def train(job, *, arm):
    _environment(job)
    selection = {**artifacts.identity(job), **gripper_data.manifest(job, gripper_data.episodes(job))}
    prepared = artifacts.prepared(job.work, selection, allow_metadata=True)
    destination = job.work / "train" / training_config(job) / "checkpoints"
    if destination.exists():
        raise FileExistsError(f"Refusing to mix training runs in {destination}")
    command, env = train_args(job, Path(prepared["backbone"]).resolve(strict=True), arm)
    # Smoke jobs must neither attach to an existing cluster nor replace its address file.
    session = tempfile.TemporaryDirectory(dir=os.getenv("RAY_TMPDIR")) if job.smoke else nullcontext()
    with session as directory:
        if job.smoke:
            env.update(RAY_ADDRESS="local", RAY_TMPDIR=directory)
        subprocess.run(command, cwd=job.work, env={**os.environ, **env}, check=True)
    steps = [int(p.name.removeprefix("global_step_")) for p in destination.glob("global_step_*")]
    if not steps or (job.smoke and max(steps) != job.cfg["smoke"]["steps"]):
        raise RuntimeError(f"Expected a completed RLinf checkpoint in {destination}")
    dcp = dcp_directory(destination / f"global_step_{max(steps)}")
    artifacts.trained(job, dcp, max(steps))


def export(job):
    _environment(job)
    adapter = import_module(f"{fastwam_prepare.namespace(job.repo)}_infer")

    dcp = dcp_directory(artifacts.checkpoint(job))
    step = dcp.parents[1].name
    checkpoint = job.work.resolve() / f"fastwam_{step}.pt"
    adapter.export_checkpoint(dcp, checkpoint)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    artifacts.write_json(
        job.work / "export.json",
        {
            **artifacts.identity(job),
            "checkpoint": str(checkpoint),
            "dcp": str(dcp),
            "steps": int(step.removeprefix("global_step_")) if step.startswith("global_step_") else None,
            "sha256": digest.hexdigest(),
            "bytes": checkpoint.stat().st_size,
        },
    )


def infer(job):
    _environment(job)
    path = artifacts.checkpoint(job)
    if not path.is_file() or path.suffix != ".pt":
        raise ValueError("Use the exported FastWAM .pt file for infer.")

    import numpy as np

    adapter = import_module(f"{fastwam_prepare.namespace(job.repo)}_infer")

    episode = next(gripper_data.episodes(job))
    origin, parquet = episode
    actions = job.work / "actions.npy"
    settings = job.cfg["inference"]
    seed = int(os.environ.get("FASTWAM_INFERENCE_SEED", settings["default_seed"]))
    args = [
        "infer",
        "--checkpoint",
        str(path),
        "--seed",
        str(seed),
        "--denoise-steps",
        str(settings["denoise_steps"]),
        "--output",
        str(actions),
    ]
    if "videos" in origin:
        obs = gripper_data.observation(job, episode)
        sample = job.work / "sample.npz"
        images = {column: obs[key] for key, column in job.cfg["cameras"].items()}
        np.savez(sample, state=obs["state"], instruction=obs["prompt"], **images)
        args.extend(["--observation", str(sample)])
    else:
        tasks = job.lerobot / origin["task_id"] / "meta/tasks.jsonl"
        args.extend(["--episode", str(parquet), "--tasks", str(tasks)])
    # The pinned verifier compares the tensors, frozen VAE and both action chunks at zero tolerance.
    source = job.work / "export.json"
    exported = json.loads(source.read_text()) if source.exists() else {}
    parity = exported.get("checkpoint") == str(path)
    started = time.perf_counter()
    if parity:
        args.extend(["--dcp", str(dcp_directory(Path(exported["dcp"])))])
    else:
        cache = fastwam_prepare.inference_cache(job, path, origin["training_instruction"])
        args.extend(["--text-cache", str(cache)])
    adapter.main(args)
    elapsed = time.perf_counter() - started
    artifacts.write_prediction(
        job,
        path,
        episode=f"{origin['task_id']}/{origin['episode_index']}",
        prompt=origin["training_instruction"],
        actions=np.load(actions, allow_pickle=False),
        model_inference_s=elapsed,
        inference_seed=seed,
        exported_weights_match_dcp=True if parity else None,
    )
