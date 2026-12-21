"""Run an embodiment-first RUABench policy training and inference recipe."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import dataset, sources
from .runner import STAGES, Run


def _parser(target):
    """Expose only relevant flags for a model's train or infer entry point."""
    p = argparse.ArgumentParser(prog=f"python -m {target or 'infra'}", description=__doc__)
    stage = None
    if target:
        body, model, stage = target.split(".")
        action = "Train" if stage == "train" else "Run inference with"
        p.description = f"{action} {body}/{model} using its prepared workspace."
        p.set_defaults(embodiment=body, model=model, stage=stage, checkpoint=None, smoke_gpus=None)
        p.set_defaults(
            data=None, task=[], scene=None, seed=None, limit=None, data_only=False, lerobot_dir=None
        )
    else:
        p.add_argument("embodiment", choices=dataset.BODIES)
        p.add_argument("model", help="model directory in the selected embodiment")
        p.add_argument("stage", choices=(*STAGES, "run"), help="run executes all four stages in order")
        p.add_argument("--data", type=Path, default=os.getenv("RUA_DATA"), help="local dataset root")
        p.add_argument("--task", action="append", default=[], help="task ID (repeatable)")
        p.add_argument("--scene", help="select one scene")
        p.add_argument("--seed", help="exact seed digits including leading zeros")
        p.add_argument("--limit", type=int, help="maximum episodes per task")
        p.add_argument("--data-only", action="store_true", help="prepare gripper data for released weights")
    dataset.add_format(p)
    if not target or dataset.BODIES[body].prepare_lerobot:
        p.add_argument("--lerobot-dir", type=Path, help="shared LeRobot v2.1 cache for one gripper dataset")
    if stage != "infer":
        p.add_argument("--smoke-gpus", type=int, metavar="N", help="smoke train with one sample per GPU")
    if stage != "train":
        p.add_argument("--checkpoint", type=Path, help="existing weights for export or inference")
    p.add_argument("--output", type=Path, default=Path("runs"), help="output root (default runs/)")
    p.add_argument("--smoke", action="store_true", help="use the reference episode and short schedule")
    p.add_argument("--dry-run", action="store_true", help="preview commands without data or GPU access")
    return p


def parse(argv=None, *, target=None):
    p = _parser(target)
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
    body = dataset.BODIES[args.embodiment]
    gripper = body.prepare_lerobot is not None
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
        args.format = dataset.input_format(p, args.format)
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
        sys.exit(f"infra: {exc}")


if __name__ == "__main__":
    main()
