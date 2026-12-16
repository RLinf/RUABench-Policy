"""Connect the two FR3 + Wave01 recipes to DexHand training, export and native inference."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import chdir
from pathlib import Path

from . import artifacts


def run(ctx):
    root = Path(__file__).resolve().parents[1]
    pi = ctx.model == "pi05"
    paths = [root]
    cmd = [
        ctx.python("dexhand" if pi else "wave_gr00t"),
        "-m",
        "rua_policy.wave01",
        ctx.stage,
        "--recipe",
        ctx.recipe / "recipe.json",
        "--work",
        ctx.work,
    ]
    if ctx.stage in ("prepare", "train"):
        cmd += ["--episodes", ctx.episodes]
    if ctx.stage == "prepare":
        cmd += ["--raw", ctx.raw]
    if ctx.stage in ("prepare", "train", "export"):
        dex = ctx.repo("dexhand")
        cmd += ["--dex", dex]
        if pi:
            source = ctx.repo("dexjoco")
            paths.extend([source, source / "training/egopi"])
            if ctx.stage == "prepare":
                paths.append(dex)
            else:
                cmd += ["--dexjoco", source, "--rlinf", ctx.repo("wave_rlinf")]
        else:
            source = ctx.repo("wave_gr00t")
            cmd += ["--gr00t", source]
            paths.extend([source, dex / "gr00t_book"])
    if ctx.smoke:
        cmd.append("--smoke")
    if ctx.checkpoint:
        cmd += ["--checkpoint", ctx.checkpoint]
    env = {"PYTHONPATH": os.pathsep.join(map(str, paths)), "PYTHONDONTWRITEBYTECODE": "1"}
    ctx.exec(list(map(str, cmd)), cwd=root, env=env)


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


def selection(job):
    return {
        **artifacts.identity(job),
        "selection_sha256": hashlib.sha256(job.episodes.read_bytes()).hexdigest(),
    }


def prepare(job):
    from . import wave01_data

    selected = selection(job)
    if job.data.exists():
        raise FileExistsError(f"Use a fresh work directory: {job.data} exists")
    with tempfile.TemporaryDirectory(dir=job.work) as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        wave01_data.prepare(job.raw, job.episodes, job.dex, stage, job.cfg["model"])
        release = stage / "assets/datasets/RUABench-Dexhand-clean"
        cache = stage / "cache"
        if job.pi:
            python(
                "-m",
                "rbench_cuda.prepare",
                "--raw",
                release / "dataset",
                "--manifest",
                stage / "episodes.json",
                "--out",
                cache,
                cwd=job.dex,
            )
            python("-m", "rbench_cuda.multitask.check_data", cache, release, cwd=job.dex)
        else:
            env = {
                "cwd": job.dex,
                "WS": stage,
                "RUA_JOINT_CACHE": cache,
                "RUA_LEROBOT_OUT": stage / "lerobot",
                "RUA_TASK": "all-eight",
            }
            python("gr00t_book/prepare.py", **env)
            python(
                "-m",
                "gr00t.data.stats",
                "--dataset-path",
                stage / "lerobot",
                "--embodiment-tag",
                "NEW_EMBODIMENT",
                "--modality-config-path",
                job.dex / "gr00t_book/wave01_config.py",
                **env,
            )
            python("gr00t_book/check_adapter.py", **env)
        summary = json.loads((release / "manifest.json").read_text())
        stage.rename(job.data)
    artifacts.write_json(job.work / "prepared.json", {**selected, **summary})


def link(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(source.resolve(strict=True))


def _pi_tokenizer(source):
    if not os.environ.get("RUA_WAVE_PI05_BASE") and source is not None:
        for candidate in (
            source / "paligemma_tokenizer.model",
            source / "validation/base/paligemma_tokenizer.model",
        ):
            if candidate.is_file():
                return candidate
    return required("RUA_WAVE_PI05_BASE") / "paligemma_tokenizer.model"


def pi_sdk(job, root, training=False, source=None):
    # The upstream code resolves resources relative to the real path of __file__.
    # Copy small entry points to this private work tree and link external resources.
    package = root / "rbench_cuda"
    package.mkdir()
    files = ["data.py", "joints.json", *(["train.py", "masked_view.py"] if training else ["infer.py"])]
    for name in files:
        shutil.copyfile(job.dex / "rbench_cuda" / name, package / name)
    link(job.dexjoco, root / "DexJoCo-X")
    link(job.rlinf, root / "RLinf")
    rel = Path("validation/base")
    base = required("RUA_WAVE_PI05_BASE") if training else None
    tokenizer = base / "paligemma_tokenizer.model" if base else _pi_tokenizer(source)
    link(tokenizer, root / rel / "paligemma_tokenizer.model")
    if training and os.getenv("RUA_WAVE_PI05_WARM_START") == "1":
        if not job.smoke:
            raise ValueError("Wave01 pi05 warm-start is only supported for --smoke")
        contract = json.loads((base / "contract.json").read_text())
        tokenizer_hash = hashlib.sha256((base / "paligemma_tokenizer.model").read_bytes()).hexdigest()
        if (
            contract["schema"] != "rbench_fr3_wave_absolute_joint_v1"
            or contract["joints"] != json.loads((package / "joints.json").read_text())
            or contract["tokenizer_sha256"] != tokenizer_hash
        ):
            raise ValueError("Incompatible Wave01 pi05 initialization contract")
        # Upstream verifies this digest against the linked file before loading weights.
        link(base / "model.safetensors", root / rel / "pi05_base_rlinf.safetensors")
        (root / rel / "weights.sha256").write_text(contract["checkpoint_sha256"])
        if int(os.getenv("NODE_RANK", "0")) == 0:
            artifacts.write_json(
                job.work / "initialization.json",
                {"source": str(base), "training_steps": contract["training_steps"], "mode": "warm_start"},
            )
    elif training:
        link(base / "pi05_base_rlinf.safetensors", root / rel / "pi05_base_rlinf.safetensors")
        link(job.dex / rel / "weights.sha256", root / rel / "weights.sha256")


def train(job):
    record = json.loads((job.work / "prepared.json").read_text())
    if any(record[k] != v for k, v in selection(job).items()):
        raise ValueError("Prepared run does not match this training profile")
    with tempfile.TemporaryDirectory(dir=job.work) as temp:
        _launch_train(job, Path(temp))


def _launch_train(job, root):
    cfg = job.cfg
    train_cfg = cfg["train"]
    smoke_cfg = cfg["smoke"]
    nodes = int(os.getenv("NNODES", str(smoke_cfg["nodes"] if job.smoke else train_cfg["nodes"])))
    rank = int(os.getenv("NODE_RANK", "0"))
    local = int(
        os.getenv(
            "RUA_WAVE_GPUS_PER_NODE",
            str(smoke_cfg["gpus_per_node"] if job.smoke else train_cfg["gpus_per_node"]),
        )
    )
    world = local * nodes
    stop = smoke_cfg["steps"] if job.smoke else train_cfg.get("stop_after", train_cfg["training_steps"])
    batch = world if job.smoke else train_cfg["global_batch"]
    interval = stop if job.smoke else train_cfg["save_every"]
    start = stop if job.smoke else train_cfg["save_from"]
    if not (local > 0 and 0 <= rank < nodes and batch % world == 0):
        raise ValueError("Invalid node rank or GPU allocation for the configured global batch")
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
    target = job.work / "training"
    if job.pi:
        if world < 2 and not job.smoke:
            raise ValueError("Full Wave01 pi05 training requires at least two GPUs")
        pi_sdk(job, root, training=True)
        micro = (
            smoke_cfg["microbatch"]
            if job.smoke
            else int(os.getenv("RUA_WAVE_MICROBATCH", str(train_cfg["microbatch"])))
        )
        args = [
            root / "rbench_cuda/train.py",
            "--data",
            job.data / "cache",
            "--output-root",
            job.work,
            "--name",
            target.name,
            "--steps",
            train_cfg["training_steps"],
            "--stop-after",
            stop,
            "--microbatch",
            micro,
            "--global-batch",
            batch,
            "--peak-lr",
            train_cfg["learning_rate"],
            "--save-from",
            start,
            "--save-every",
            interval,
            "--rotate-optimizer",
        ]
        if job.smoke and world == 1:
            # Upstream's one-GPU mode still runs forward/backward, AdamW and a full save.
            args.append("--diagnostic")
        if not job.smoke:
            args.append("--probe-masked-view")
        checkpoint = target / f"checkpoint_{stop:06d}"
    else:
        link(required("RUA_WAVE_COSMOS"), root / "nvidia/Cosmos-Reason2-2B")
        args = [
            job.dex / "gr00t_book/stop_after.py",
            "--stop-after",
            stop,
            "--save-from",
            start,
            *train_cfg["train_options"],
            "--base-model-path",
            required("RUA_WAVE_GR00T_BASE"),
            "--dataset-path",
            job.data / "lerobot",
            "--embodiment-tag",
            "NEW_EMBODIMENT",
            "--modality-config-path",
            job.dex / "gr00t_book/wave01_config.py",
            "--num-gpus",
            world,
            "--global-batch-size",
            batch,
            "--max-steps",
            train_cfg["training_steps"],
            "--learning-rate",
            train_cfg["learning_rate"],
            "--dataloader-num-workers",
            smoke_cfg["num_workers"] if job.smoke else train_cfg["num_workers"],
            "--save-steps",
            interval,
            "--output-dir",
            target,
        ]
        checkpoint = target / f"checkpoint-{stop}"
    python(*launch, *args, cwd=root)
    if rank == 0:
        artifacts.trained(job, checkpoint, stop)


def gr00t_sdk(job, source, root):
    for name in ("infer.py", "wave01_config.py"):
        link(job.dex / "gr00t_book" / name, root / name)
    link(job.dex / "rbench_cuda/joints.json", root / "joints.json")
    link(job.gr00t, root / "Isaac-GR00T")
    link(required("RUA_WAVE_COSMOS"), root / "nvidia/Cosmos-Reason2-2B")
    index = source / "model.safetensors.index.json"
    names = {"config.json", "processor_config.json", "statistics.json", "embodiment_id.json"}
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(Path(name).name != name or not name.endswith(".safetensors") for name in shards):
            raise ValueError(f"Invalid model shard names in {index}")
        names.update(shards | {index.name})
    else:
        names.add("model.safetensors")
    return names


def export(job):
    source = artifacts.checkpoint(job)
    destination = job.work / "sdk" / source.name
    destination.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=job.work) as tmp:
        root = Path(tmp) / "model"
        root.mkdir()
        if job.pi:
            pi_sdk(job, root, source=source)
            names = {"contract.json", "model.safetensors"}
        else:
            names = gr00t_sdk(job, source, root)
        for name in names:
            if not (source / name).is_file() or not (source / name).stat().st_size:
                raise ValueError(f"Missing or empty checkpoint file: {source / name}")
            link(source / name, root / name)
        root.rename(destination)
    artifacts.export(job, destination, [destination / name for name in names])


def infer(job):
    import numpy as np
    import torch

    path = artifacts.checkpoint(job)
    names = json.loads((path / ("rbench_cuda/joints.json" if job.pi else "joints.json")).read_text())
    execute_steps = job.cfg["inference"]["execute_steps"]
    if len(set(names)) != len(names) or len(names) != job.cfg["action_dim"]:
        raise ValueError("Wave01 checkpoint joint list disagrees with recipe.json")

    with np.load(job.data / "sample.npz") as sample:
        native = sample["joints"].tolist()
        state = sample["state"][[native.index(j) for j in names]]
        external = sample["external"]
        wrist = sample["wrist"]
        prompt = str(sample["prompt"])
        episode_id = str(sample["path"])
        seed = int(sample["seed"])

    with chdir(path):
        if job.pi:
            sys.path[:0] = [str(path / "DexJoCo-X"), str(path)]
            from rbench_cuda.infer import JointPolicy

            model = JointPolicy(path)
        else:
            sys.path[:0] = [str(path / "Isaac-GR00T"), str(path)]
            from infer import WavePolicy

            model = WavePolicy(path)

        # Match RUABench's first request, after model initialization has consumed RNG state.
        torch.manual_seed(seed)
        np.random.seed(seed)
        started = time.perf_counter()
        actions = np.asarray(model.predict(state, external, wrist, prompt), dtype=np.float32)
        elapsed = time.perf_counter() - started

    expected = (job.cfg["horizon"], job.cfg["action_dim"])
    if actions.shape != expected or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite Wave01 actions with shape {expected}, got {actions.shape}")
    artifacts.write_json(
        job.work / "inference.json",
        {
            **artifacts.identity(job),
            "episode": episode_id,
            "inference_seed": seed,
            "prompt": prompt,
            "checkpoint": str(path),
            "shape": list(actions.shape),
            "actions": actions.tolist(),
            "model_inference_s": elapsed,
            "execute_steps": execute_steps,
        },
    )
    print(f"Predicted {expected} actions for {episode_id} with {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "train", "export", "infer"))
    for key in ("recipe", "work", "dex", "raw", "episodes", "gr00t", "dexjoco", "rlinf", "checkpoint"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--smoke", action="store_true")
    job = parser.parse_args()
    job.cfg = json.loads(job.recipe.read_text())
    job.pi = job.cfg["model"] == "pi05"
    job.work.mkdir(parents=True, exist_ok=True)
    job.data = job.work / "data"
    {"prepare": prepare, "train": train, "export": export, "infer": infer}[job.stage](job)
