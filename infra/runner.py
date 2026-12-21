"""Run a recipe in the launcher, data converter and model environments."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from importlib import import_module
from pathlib import Path

from . import dataset, lerobot, sources
from .artifacts import write_json

STAGES = ("prepare", "train", "export", "infer")


def stage_module(cfg, stage):
    name = "infer" if stage in ("export", "infer") else "train"
    return import_module(f"{cfg['embodiment']}.{cfg['model']}.{name}")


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
        self.lerobot = args.lerobot_dir.expanduser().resolve() if args.lerobot_dir else self.work / "lerobot"
        self.format = args.format or "lerobot-v21"
        layout = lerobot.LAYOUT if self.format == "lerobot-v21" else "data"
        self.raw = dataset.body_root(args.data or "ruabench", self.embodiment, layout)
        self.tasks = tuple(args.task)
        self.stage = args.stage
        self.train_env = {}
        self.backend = stage_module(self.cfg, self.stage).backend

    def repo(self, name):
        return sources.repo(name) if self.dry_run else sources.verify(name)

    @staticmethod
    def python(name):
        return os.getenv(f"RUA_{name.upper()}_PYTHON", sys.executable)

    def launch(self, runtime, *, paths, **options):
        """Run one stage in its isolated interpreter, with the local package visible."""
        cmd = [self.python(runtime), "-m", "infra.runner", self.stage]
        cmd.extend(["--recipe", self.recipe, "--work", self.work])
        for name, value in options.items():
            cmd.append("--" + name)
            cmd.extend(value if name == "tasks" else [value])
        if self.smoke:
            cmd.append("--smoke")
        if self.checkpoint:
            cmd.extend(["--checkpoint", self.checkpoint])
        self.exec(list(map(str, cmd)), cwd=sources.ROOT, env={"PYTHONPATH": os.pathsep.join(map(str, paths))})

    def exec(self, cmd, *, cwd, env=None):
        command = shlex.join(cmd)
        print(f"[{self.stage}] {command}", flush=True)
        if self.dry_run:
            return
        env = {"PYTHONDONTWRITEBYTECODE": "1", **(env or {})}
        log_name = self.stage
        if self.stage == "train":
            env.update(self.train_env)
            rank = os.getenv(getattr(self.backend, "RANK_ENV", "NODE_RANK"))
            if rank is not None:
                log_name += f".{int(rank)}"
        log_path = self.work / f"{log_name}.log"
        print(f"Log: {log_path}", flush=True)
        with log_path.open("a", encoding="utf-8") as log:
            print(command, file=log, flush=True)
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env={**os.environ, **env},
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
        prepare_lerobot = dataset.BODIES[self.embodiment].prepare_lerobot
        if prepare_lerobot:
            prepare_lerobot(self)
        if not args.data_only:
            self.backend.launch(self)
        if not self.dry_run:
            info = {
                "raw": str(self.raw),
                "format": self.format,
                "lerobot": str(self.lerobot),
                "tasks": self.tasks,
                "data_only": args.data_only,
                "recipe": self.cfg,
                "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
            }
            write_json(self.work / "input.json", info)

    def scale_smoke(self, count):
        """Scale only the training profile. Preserve the recorded selection and full recipe."""
        profile = self.cfg["smoke"].copy()
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            self.train_env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, range(count)))
        self.backend.scale_smoke(profile, count, self.train_env)
        print(f"Smoke training on {count} GPU(s) with one sample per device")
        self.recipe = self.work / "train-recipe.json"
        if not self.dry_run:
            write_json(self.recipe, {**self.cfg, "smoke": profile})

    def open_workspace(self, args):
        self.work.mkdir(parents=True, exist_ok=True)
        if self.stage == "run" and any(self.work.iterdir()):
            raise FileExistsError(f"Use a fresh --output for run. Found existing files in {self.work}")
        saved = self.work / "input.json"
        if not saved.exists():
            if self.stage in ("train", "infer"):
                raise ValueError(f"Run prepare first under {self.work}")
            return
        info = json.loads(saved.read_text())
        saved_format = info.get("format", "hdf5")
        if (self.stage == "prepare" or args.format) and self.format != saved_format:
            raise ValueError("Input format differs from the saved run. Choose a fresh --output.")
        self.format = saved_format
        if self.stage != "prepare" and "raw" in info:
            self.raw = Path(info["raw"])
        if self.stage == "train":
            if (self.work / "trained.json").exists():
                raise FileExistsError(f"Training already completed in {self.work}. Use a fresh --output.")
            if info.get("data_only"):
                raise ValueError("Run prepare without --data-only before training")
        cache = Path(info["lerobot"])
        if (
            info["recipe"] != self.cfg
            or (self.stage == "prepare" and info["raw"] != str(self.raw))
            or (args.lerobot_dir and cache != self.lerobot)
        ):
            raise ValueError("Recipe, dataset root or LeRobot path changed. Use a fresh --output.")
        self.lerobot = cache
        self.tasks = tuple(info["tasks"])

    def execute(self, args):
        if not self.dry_run:
            self.open_workspace(args)
        stages = STAGES if args.stage == "run" else (args.stage,)
        for self.stage in stages:
            if self.stage == "prepare":
                self.prepare(args)
            else:
                if self.stage == "train" and args.smoke_gpus:
                    self.scale_smoke(args.smoke_gpus)
                self.backend.launch(self)


def worker():
    """Execute the requested stage inside its framework interpreter."""
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    for key in ("checkpoint", "raw", "episodes", "repo", "lerobot", "dex", "dexjoco", "rlinf", "gr00t"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--tasks", nargs="*", default=[])
    parser.add_argument("--smoke", action="store_true")
    job = parser.parse_args()
    job.cfg = json.loads(job.recipe.read_text())
    module = stage_module(job.cfg, job.stage)
    getattr(module, job.stage)(job)


if __name__ == "__main__":
    worker()
