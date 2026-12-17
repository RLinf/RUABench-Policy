"""Run an embodiment-first RUABench policy training and inference recipe."""

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path

from . import dataset, fastwam, gr00t, gripper_data, openpi, sources, wave01
from .artifacts import write_json

STAGES = ("prepare", "train", "export", "infer")


def parse(argv=None):
    p = argparse.ArgumentParser(prog="python -m rua_policy", description=__doc__)
    p.add_argument("embodiment", choices=dataset.FOLDERS)
    p.add_argument("model", choices=("pi05", "gr00t", "fastwam"))
    p.add_argument(
        "stage",
        choices=(*STAGES, "run"),
        help="run executes prepare, train, export and infer sequentially",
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
    p.add_argument(
        "--lerobot-dir",
        type=Path,
        help="shared task-local LeRobot v2.1 cache for gripper models (defaults to <work>/lerobot)",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="reference episode by default, one per task with filters, and a short training schedule",
    )
    p.add_argument(
        "--smoke-gpus",
        type=int,
        metavar="N",
        help="use N visible GPUs on one host with one sample per GPU for smoke training",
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
    p.add_argument("--checkpoint", type=Path, help="explicit weights for export or infer")
    p.add_argument(
        "--data-only",
        action="store_true",
        help="prepare gripper observations for existing weights without building training artifacts",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="preview commands without reading data or running frameworks"
    )
    args = p.parse_args(argv)
    if not (sources.ROOT / args.embodiment / args.model / "recipe.json").is_file():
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
    if args.lerobot_dir and args.embodiment == "fr3_sharpa":
        p.error("--lerobot-dir applies to gripper embodiments only")
    if args.embodiment != "fr3_sharpa" and not args.lerobot_dir and os.getenv("RUA_LEROBOT_DIR"):
        args.lerobot_dir = Path(os.environ["RUA_LEROBOT_DIR"])
    if args.checkpoint and args.stage not in ("export", "infer"):
        p.error("Use --checkpoint only for export or infer")
    if args.data_only and (args.stage != "prepare" or args.embodiment == "fr3_sharpa"):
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


class Run:
    def __init__(self, args):
        self.embodiment, self.model = args.embodiment, args.model
        self.smoke, self.dry_run = args.smoke, args.dry_run
        self.recipe = sources.ROOT / self.embodiment / self.model / "recipe.json"
        self.cfg = json.loads(self.recipe.read_text())
        if (self.cfg["embodiment"], self.cfg["model"]) != (self.embodiment, self.model):
            raise ValueError(f"Mismatched recipe at {self.recipe}")
        # HF snapshots link each file to a blob. Keep the checkpoint's sibling files discoverable.
        self.checkpoint = args.checkpoint.expanduser().absolute() if args.checkpoint else None
        self.work = (
            args.output.expanduser().resolve()
            / ("smoke" if self.smoke else "full")
            / self.embodiment
            / self.model
        )
        self.episodes = self.work / "episodes.jsonl"
        self._explicit_lerobot = args.lerobot_dir.expanduser().resolve() if args.lerobot_dir else None
        self.lerobot = self._explicit_lerobot or (self.work / "lerobot")
        self.raw = dataset.body_root(args.data or "RUABench", self.embodiment)
        self.tasks = tuple(args.task)
        self.stage = args.stage
        self.train_env = {}
        grippers = {"pi05": openpi, "gr00t": gr00t, "fastwam": fastwam}
        self.adapter = wave01 if self.embodiment == "fr3_sharpa" else grippers[self.model]

    def repo(self, name):
        return sources.repo(name) if self.dry_run else sources.verify(name)

    @staticmethod
    def python(name):
        return os.getenv(f"RUA_{name.upper()}_PYTHON", sys.executable)

    def exec(self, cmd, *, cwd, env=None):
        command = shlex.join(cmd)
        print(f"[{self.stage}] {command}", flush=True)
        if self.dry_run:
            return
        log_name = self.stage
        if self.stage == "train":
            rank_key = "OPENPI_JAX_PROCESS_ID" if self.adapter is openpi else "NODE_RANK"
            if rank_key in os.environ:
                log_name += f".{int(os.environ[rank_key])}"
        log_path = self.work / f"{log_name}.log"
        print(f"Log: {log_path}", flush=True)
        with log_path.open("a", encoding="utf-8") as log:
            print(command, file=log, flush=True)
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env={**os.environ, **(env or {}), **(self.train_env if self.stage == "train" else {})},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            if proc.returncode:
                with log_path.open("rb") as stream:
                    stream.seek(max(0, log_path.stat().st_size - 2048))
                    detail = stream.read().decode("utf-8", errors="replace").strip().splitlines()[-1]
                raise RuntimeError(f"{self.stage} exited with {proc.returncode}. {detail}\nSee {log_path}")

    def prepare(self, args):
        if not self.dry_run:
            self.tasks = dataset.prepare_selection(self, args)
        if self.embodiment != "fr3_sharpa":
            gripper_data.run(self)
        if not args.data_only:
            self.adapter.run(self)
        if not self.dry_run:
            info = {
                "raw": str(self.raw),
                "lerobot": str(self.lerobot),
                "tasks": self.tasks,
                "data_only": args.data_only,
                "recipe": self.cfg,
                "host": platform.node(),
                "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
            }
            write_json(self.work / "input.json", info)

    def scale_smoke(self, count):
        """Scale only the training profile. Preserve the recorded selection and full recipe."""
        profile = self.cfg["smoke"].copy()
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            self.train_env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, range(count)))
        if self.adapter is gr00t:
            profile.update(NNODES=1, GPUS_PER_NODE=count, GLOBAL_BATCH_SIZE=count)
        else:
            profile.update(nodes=1, gpus_per_node=count)
            if self.adapter is openpi:
                profile.update(batch_size=count, fsdp_devices=count)
            elif self.adapter is wave01:
                profile.update(global_batch=count)
                self.train_env.update(NNODES="1", RUA_WAVE_GPUS_PER_NODE=str(count))
            else:
                self.train_env["FASTWAM_GPUS"] = str(count)
        print(f"Smoke training on {count} GPU(s) with one sample per device")
        self.recipe = self.work / "train-recipe.json"
        if not self.dry_run:
            write_json(self.recipe, {**self.cfg, "smoke": profile})

    def execute(self, args):
        if not self.dry_run:
            if args.stage == "run" and self.work.exists() and any(self.work.iterdir()):
                raise FileExistsError(f"Use a fresh --output for run. Found existing files in {self.work}")
            self.work.mkdir(parents=True, exist_ok=True)
            saved = self.work / "input.json"
            if saved.exists():
                info = json.loads(saved.read_text())
                if args.stage == "train" and (self.work / "trained.json").exists():
                    raise FileExistsError(f"Training already completed in {self.work}. Use a fresh --output.")
                if args.stage == "train" and info.get("data_only"):
                    raise ValueError("Run prepare without --data-only before training")
                saved_lerobot = Path(info["lerobot"])
                if (
                    info["recipe"] != self.cfg
                    or (args.stage == "prepare" and info["raw"] != str(self.raw))
                    or (self._explicit_lerobot and self._explicit_lerobot != saved_lerobot)
                ):
                    raise ValueError("Recipe, dataset root or LeRobot path changed. Use a fresh --output.")
                self.lerobot = saved_lerobot
                self.tasks = tuple(info["tasks"])
            elif args.stage in ("train", "infer"):
                raise ValueError(f"Run prepare first under {self.work}")
        stages = STAGES if args.stage == "run" else (args.stage,)
        for self.stage in stages:
            if self.stage == "prepare":
                self.prepare(args)
            else:
                if self.stage == "train" and args.smoke_gpus:
                    self.scale_smoke(args.smoke_gpus)
                self.adapter.run(self)


def main(argv=None):
    args = parse(argv)
    try:
        Run(args).execute(args)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"rua_policy: {exc}")


if __name__ == "__main__":
    main()
