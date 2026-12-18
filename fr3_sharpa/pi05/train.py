"""Prepare the Wave01 joint and RGB cache and launch DexHand's PyTorch π0.5 trainer."""

import ast
import hashlib
import json
import os
import tempfile
from pathlib import Path

from fr3_sharpa import data
from fr3_sharpa import sdk as backend
from infra import artifacts


def prepare(job):
    package = data.cuda_package(job.dex).name
    with data.staging(job) as stage:
        release = stage / data.RELEASE
        cache = stage / "cache"
        backend.python(
            "-m",
            f"{package}.prepare",
            "--raw",
            release / "dataset",
            "--manifest",
            stage / "episodes.json",
            "--out",
            cache,
            cwd=job.dex,
        )
        backend.python("-m", f"{package}.multitask.check_data", cache, release, cwd=job.dex)


def initialize(job, root):
    """Use converted base parameters, or a verified SFT warm start for smoke training."""
    package = backend.pi_code(job, root, "train.py", "masked_view.py")
    base = backend.required("RUA_WAVE_PI05_BASE")
    target = root / "validation/base"
    tokenizer = base / "paligemma_tokenizer.model"
    backend.link(tokenizer, target / tokenizer.name)
    if os.getenv("RUA_WAVE_PI05_WARM_START") != "1":
        backend.link(base / "pi05_base_rlinf.safetensors", target / "pi05_base_rlinf.safetensors")
        backend.link(job.dex / "validation/base/weights.sha256", target / "weights.sha256")
        return package

    if not job.smoke:
        raise ValueError("Wave01 pi05 warm-start is only supported for --smoke")
    contract = json.loads((base / "contract.json").read_text())
    adapter = (package / "data.py").read_bytes()
    (schema,) = (
        ast.literal_eval(node.value)
        for node in ast.parse(adapter).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SCHEMA" for t in node.targets)
    )
    if (
        not isinstance(schema, str)
        or not schema.endswith("_fr3_wave_absolute_joint_v1")
        or contract["schema"] != schema
        or contract["adapter_sha256"] != hashlib.sha256(adapter).hexdigest()
        or contract["joints"] != json.loads((package / "joints.json").read_text())
        or contract["tokenizer_sha256"] != hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    ):
        raise ValueError("Incompatible Wave01 pi05 initialization contract")
    # Upstream verifies the digest against the linked file before loading weights.
    backend.link(base / "model.safetensors", target / "pi05_base_rlinf.safetensors")
    (target / "weights.sha256").write_text(contract["checkpoint_sha256"])
    if int(os.getenv("NODE_RANK", "0")) == 0:
        artifacts.write_json(
            job.work / "initialization.json",
            {"source": str(base), "training_steps": contract["training_steps"], "mode": "warm_start"},
        )
    return package


def train(job):
    plan = backend.training_plan(job)
    if plan.world < 2 and not job.smoke:
        raise ValueError("Full Wave01 pi05 training requires at least two GPUs")
    batch = plan.profile["global_batch"]
    micro = plan.profile["microbatch"]
    if not job.smoke:
        micro = int(os.getenv("RUA_WAVE_MICROBATCH", micro))
    if micro < 1 or batch % (plan.world * micro):
        raise ValueError("Wave01 pi05 global_batch must be divisible by GPU count × microbatch")
    if plan.world == 1 and batch != micro:
        raise ValueError("Single-GPU pi05 diagnostic training requires global_batch == microbatch")

    cfg = job.cfg["train"]
    target = job.work / "training"
    with tempfile.TemporaryDirectory(dir=job.work) as temp:
        root = Path(temp)
        package = initialize(job, root)
        args = [
            package / "train.py",
            "--data",
            job.work / "data/cache",
            "--output-root",
            job.work,
            "--name",
            target.name,
            "--steps",
            cfg["training_steps"],
            "--stop-after",
            plan.stop,
            "--microbatch",
            micro,
            "--global-batch",
            batch,
            "--peak-lr",
            cfg["learning_rate"],
            "--save-from",
            plan.save_from,
            "--save-every",
            plan.save_every,
            "--rotate-optimizer",
        ]
        if job.smoke and plan.world == 1:
            args.append("--diagnostic")
        if not job.smoke:
            args.append("--probe-masked-view")
        backend.python(*plan.launch, *args, cwd=root)
    if plan.rank == 0:
        checkpoint = target / f"checkpoint_{plan.stop:06d}"
        completed = json.loads((target / "TRAINING_COMPLETE.json").read_text())["completed_updates"]
        backend.record_training(job, checkpoint, plan.stop, completed)


if __name__ == "__main__":
    from infra.__main__ import main

    main(target=__spec__.name)
