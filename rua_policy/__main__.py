"""Run an embodiment-first RUABench policy training and inference recipe."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import dataset, sources
from .runner import STAGES, Run


def parse(argv=None, *, target=None):
    p = argparse.ArgumentParser(prog=f"python -m {target or 'rua_policy'}", description=__doc__)
    stage = None
    if target:
        embodiment, model, stage = target.split(".")
        action = "Train" if stage == "train" else "Run inference with"
        p.description = f"{action} {embodiment}/{model} using its prepared workspace."
        p.set_defaults(
            embodiment=embodiment,
            model=model,
            stage=stage,
            data=None,
            task=[],
            scene=None,
            seed=None,
            limit=None,
            data_only=False,
            checkpoint=None,
            smoke_gpus=None,
            lerobot_dir=None,
        )
    else:
        p.add_argument("embodiment", choices=dataset.BODIES)
        p.add_argument("model", help="model directory in the selected embodiment")
        p.add_argument(
            "stage",
            choices=(*STAGES, "run"),
            help="run executes prepare, train, export and infer sequentially",
        )
        p.add_argument(
            "--task",
            action="append",
            default=[],
            help="training task ID (repeatable). Defaults to the reference smoke task when --smoke is set",
        )
        p.add_argument("--scene", help="restrict training examples to this scene")
        p.add_argument("--seed", help="exact training seed digits including leading zeros")
        p.add_argument("--limit", type=int, help="maximum episodes per training task")
        p.add_argument(
            "--data-only",
            action="store_true",
            help="prepare gripper observations for existing weights without building training artifacts",
        )
        p.add_argument(
            "--data",
            type=Path,
            default=os.getenv("RUA_DATA"),
            help="HF snapshot root, data/ or embodiment directory",
        )
    p.add_argument(
        "--output", type=Path, default=Path("runs"), help="parent for smoke|full/<embodiment>/<model>"
    )
    if not target or dataset.BODIES[embodiment].prepare_lerobot:
        p.add_argument(
            "--lerobot-dir",
            type=Path,
            help="shared task-local LeRobot v2.1 cache for gripper models (defaults to <work>/lerobot)",
        )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="use the smoke workspace and short training schedule",
    )
    if stage != "infer":
        p.add_argument(
            "--smoke-gpus",
            type=int,
            metavar="N",
            help="use N visible GPUs on one host with one sample per GPU for smoke training",
        )
    if stage != "train":
        p.add_argument("--checkpoint", type=Path, help="explicit weights for export or infer")
    p.add_argument(
        "--dry-run", action="store_true", help="preview commands without reading data or running frameworks"
    )
    args = p.parse_args(argv)
    if (
        not args.model.isidentifier()
        or not (sources.ROOT / args.embodiment / args.model / "recipe.json").is_file()
    ):
        p.error(f"No {args.model} recipe for {args.embodiment}")
    if args.smoke_gpus is not None:
        if not args.smoke or args.stage not in ("train", "run") or args.smoke_gpus < 1:
            p.error("Use --smoke-gpus N with --smoke and train or run, with N >= 1")
        visible = os.getenv("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            ids = [gpu.strip() for gpu in visible.split(",")]
            if "" in ids or len(ids) != args.smoke_gpus or len(set(ids)) != len(ids):
                p.error("CUDA_VISIBLE_DEVICES must list exactly --smoke-gpus distinct devices")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    gripper = dataset.BODIES[args.embodiment].prepare_lerobot is not None
    if args.lerobot_dir and not gripper:
        p.error("--lerobot-dir applies to gripper embodiments only")
    if gripper and not args.lerobot_dir and os.getenv("RUA_LEROBOT_DIR"):
        args.lerobot_dir = Path(os.environ["RUA_LEROBOT_DIR"])
    if args.checkpoint and args.stage not in ("export", "infer"):
        p.error("Use --checkpoint only for export or infer")
    if args.data_only and (args.stage != "prepare" or not gripper):
        p.error("Use --data-only with prepare on a gripper embodiment")
    args.reference = None
    if args.stage in ("prepare", "run"):
        if not args.data and not args.dry_run:
            p.error("Set RUA_DATA or pass --data pointing at the local RUABench snapshot")
        if args.smoke and not args.task:
            episode = dataset.SMOKE_EPISODES[args.embodiment]
            args.task = [episode.split("/")[0]]
            if not (args.scene or args.seed is not None or args.limit):
                args.reference = episode
    elif args.task or args.scene or args.seed is not None or args.limit:
        p.error("Select data during prepare or run. Later stages use the saved selection.")
    return args


def main(argv=None, *, target=None):
    args = parse(argv, target=target)
    try:
        Run(args).execute(args)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"rua_policy: {exc}")


if __name__ == "__main__":
    main()
