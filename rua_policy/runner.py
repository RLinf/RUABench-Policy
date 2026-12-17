"""Run a recipe in the launcher, data converter and model environments."""

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
from importlib import import_module
from pathlib import Path

from . import dataset, sources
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
        self._explicit_lerobot = args.lerobot_dir.expanduser().resolve() if args.lerobot_dir else None
        self.lerobot = self._explicit_lerobot or (self.work / "lerobot")
        self.raw = dataset.body_root(args.data or "RUABench", self.embodiment)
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
        cmd = [
            self.python(runtime),
            "-m",
            "rua_policy.runner",
            self.stage,
            "--recipe",
            self.recipe,
            "--work",
            self.work,
        ]
        for name, value in options.items():
            cmd.append("--" + name)
            cmd.extend(value if name == "tasks" else [value])
        if self.smoke:
            cmd.append("--smoke")
        if self.checkpoint:
            cmd.extend(["--checkpoint", self.checkpoint])
        env = {
            "PYTHONPATH": os.pathsep.join(map(str, paths)),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self.exec(list(map(str, cmd)), cwd=sources.ROOT, env=env)

    def exec(self, cmd, *, cwd, env=None):
        command = shlex.join(cmd)
        print(f"[{self.stage}] {command}", flush=True)
        if self.dry_run:
            return
        log_name = self.stage
        if self.stage == "train":
            rank_key = getattr(self.backend, "RANK_ENV", "NODE_RANK")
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
        prepare_lerobot = dataset.BODIES[self.embodiment].prepare_lerobot
        if prepare_lerobot:
            prepare_lerobot(self)
        if not args.data_only:
            self.backend.launch(self)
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
        self.backend.scale_smoke(profile, count, self.train_env)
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
