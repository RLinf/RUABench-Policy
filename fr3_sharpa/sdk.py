"""Shared FR3 + Wave01 launch, SDK packaging and single-observation replay."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import chdir, contextmanager
from pathlib import Path
from typing import NamedTuple

from rua_policy import artifacts, sources

from . import data


def launch(ctx):
    pi = ctx.model == "pi05"
    paths = [sources.ROOT]
    options = {}
    if ctx.stage in ("prepare", "train"):
        options["episodes"] = ctx.episodes
    if ctx.stage == "prepare":
        options["raw"] = ctx.raw
    if ctx.stage != "infer":
        dex = options["dex"] = ctx.repo("dexhand")
        if pi:
            source = ctx.repo("dexjoco")
            paths.extend([source, source / "training/egopi"])
            if ctx.stage == "prepare":
                paths.append(dex)
            else:
                options.update(dexjoco=source, rlinf=ctx.repo("wave_rlinf"))
        else:
            options["gr00t"] = ctx.repo("wave_gr00t")
            paths.extend([options["gr00t"], dex / "gr00t_book"])
    ctx.launch("dexhand" if pi else "wave_gr00t", paths=paths, **options)


def scale_smoke(profile, count, env):
    profile.update(nodes=1, gpus_per_node=count, global_batch=count)
    env.update(NNODES="1", RUA_WAVE_GPUS_PER_NODE=str(count))


def required(name):
    if not os.environ.get(name):
        raise ValueError(f"Set {name} to the local resource directory. See fr3_sharpa/README.md.")
    return Path(os.environ[name]).expanduser().resolve(strict=True)


def python(*args, cwd, **env):
    subprocess.run(
        [sys.executable, *map(str, args)],
        cwd=cwd,
        check=True,
        env={**os.environ, **{k: str(v) for k, v in env.items()}},
    )


class TrainingPlan(NamedTuple):
    launch: list[str]
    rank: int
    world: int
    profile: dict
    stop: int
    save_from: int
    save_every: int


def training_plan(job):
    """Check the prepared selection and build the two models' common torchrun arguments."""
    record = json.loads((job.work / "prepared.json").read_text())
    if any(record[k] != v for k, v in data.selection(job).items()):
        raise ValueError("Prepared run does not match this training profile")
    train_cfg = job.cfg["train"]
    profile = job.cfg["smoke"] if job.smoke else train_cfg
    nodes = int(os.getenv("NNODES", profile["nodes"]))
    local = int(os.getenv("RUA_WAVE_GPUS_PER_NODE", profile["gpus_per_node"]))
    if nodes > 1:
        missing = [key for key in ("NODE_RANK", "MASTER_ADDR", "MASTER_PORT") if not os.getenv(key)]
        if missing:
            raise ValueError(f"Set {', '.join(missing)} for multi-node Wave01 training")
    rank = int(os.getenv("NODE_RANK", "0"))
    world = local * nodes
    batch = profile["global_batch"]
    stop = profile["steps"] if job.smoke else train_cfg.get("stop_after", train_cfg["training_steps"])
    interval = stop if job.smoke else train_cfg["save_every"]
    start = stop if job.smoke else train_cfg["save_from"]
    if local < 1 or not 0 <= rank < nodes:
        raise ValueError("Expected positive GPU count and 0 <= NODE_RANK < NNODES")
    if batch < 1 or batch % world:
        raise ValueError(f"global_batch={batch} must be positive and divisible by {world} GPUs")
    launch = ["-m", "torch.distributed.run", "--max-restarts=0", f"--nproc-per-node={local}"]
    if nodes > 1:
        launch += [
            f"--nnodes={nodes}",
            f"--node-rank={rank}",
            f"--master-addr={os.environ['MASTER_ADDR']}",
            f"--master-port={os.environ['MASTER_PORT']}",
        ]
    else:
        launch += ["--standalone"]
    return TrainingPlan(launch, rank, world, profile, stop, start, interval)


def record_training(job, checkpoint, expected, completed):
    if completed != expected:
        raise ValueError(f"Expected {expected} optimizer updates, found {completed}")
    artifacts.trained(job, checkpoint, expected)


def link(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(source.resolve(strict=True))


def pi_code(job, root, *scripts):
    # The upstream code locates resources relative to the real path of __file__.
    package = root / "rbench_cuda"
    package.mkdir()
    for name in ("data.py", "joints.json", *scripts):
        shutil.copyfile(job.dex / "rbench_cuda" / name, package / name)
    link(job.dexjoco, root / "DexJoCo-X")
    link(job.rlinf, root / "RLinf")


def link_cosmos(source, root):
    rel = Path("nvidia/Cosmos-Reason2-2B")
    bundled = source / rel
    link(bundled if bundled.is_dir() else required("RUA_WAVE_COSMOS"), root / rel)


@contextmanager
def package(job, source, files):
    """Stage the SDK in a temporary directory, then index the linked weights."""
    destination = job.work / "sdk" / source.name
    destination.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=job.work) as tmp:
        root = Path(tmp) / "model"
        root.mkdir()
        yield root
        for file in files:
            link(file, root / file.name)
        root.rename(destination)
    artifacts.export(job, destination, [destination / file.name for file in files])


@contextmanager
def runtime(job, framework):
    """Import the native policy with the same relative paths as the exported SDK."""
    path = artifacts.checkpoint(job)
    original = sys.path.copy()
    with chdir(path):
        sys.path[:0] = [str(path / framework), str(path)]
        try:
            yield path
        finally:
            sys.path[:] = original


def predict(job, path, policy, joints):
    import numpy as np
    import torch

    names = json.loads(joints.read_text())
    if len(set(names)) != len(names) or len(names) != job.cfg["action_dim"]:
        raise ValueError("Wave01 checkpoint joint list disagrees with recipe.json")

    with np.load(job.work / "data/sample.npz") as sample:
        native = sample["joints"].tolist()
        state = sample["state"][[native.index(j) for j in names]]
        external = sample["external"]
        wrist = sample["wrist"]
        prompt = str(sample["prompt"])
        episode_id = str(sample["path"])
        seed = int(sample["seed"])

    model = policy(path)
    # Match RUABench's first request, after model initialization has consumed RNG state.
    torch.manual_seed(seed)
    np.random.seed(seed)
    started = time.perf_counter()
    actions = np.asarray(model.predict(state, external, wrist, prompt), dtype=np.float32)
    elapsed = time.perf_counter() - started

    artifacts.write_prediction(
        job,
        path,
        episode=episode_id,
        prompt=prompt,
        actions=actions,
        model_inference_s=elapsed,
        inference_seed=seed,
    )
