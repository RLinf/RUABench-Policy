"""Build and run native evaluation commands for task and seed matrices."""

import argparse
import json
import sys
from itertools import product
from pathlib import Path


def run_batch(directory, *, with_modes=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", required=True)
    if with_modes:
        parser.add_argument(
            "--modes", "--mode", nargs="+", choices=["realtime", "offline"], default=["realtime"]
        )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--scene", choices=["warehouse", "laboratory", "home"], default="warehouse")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    native_args = args.native_args
    if native_args[:1] == ["--"]:
        native_args = native_args[1:]
    owned = {"--task", "--seed", "--scene", "--output"}
    if with_modes:
        owned.add("--mode")
    if any(value.split("=", 1)[0] in owned for value in native_args):
        fields = (
            "task, mode, seed, scene or output" if with_modes else "task, seed, scene or output"
        )
        parser.error(f"Native arguments cannot override {fields}")

    catalogue_path = next(
        (
            parent / "ruabench/task/catalogue.json"
            for parent in directory.resolve().parents
            if (parent / "ruabench/task/catalogue.json").is_file()
        ),
        None,
    )
    if catalogue_path is None:
        parser.error(f"RUABench task catalogue not found above {directory}")
    repo = catalogue_path.parents[2]
    catalogue = json.loads(catalogue_path.read_text())
    known = {task["task_id"] for task in catalogue}
    if set(args.tasks) - known:
        parser.error(f"Unknown tasks: {sorted(set(args.tasks) - known)}")

    modes = dict.fromkeys(args.modes) if with_modes else (None,)
    commands = []
    for task, mode, seed in product(dict.fromkeys(args.tasks), modes, dict.fromkeys(args.seeds)):
        output = args.output.resolve()
        mode_args = []
        if mode is not None:
            output /= mode
            mode_args = ["--mode", mode]
        output = output / task / args.scene / f"seed-{seed}"
        if output.exists() and any(output.iterdir()):
            parser.error(f"Output already contains data: {output}")
        commands.append(
            [
                str(directory / "eval.sh"),
                *native_args,
                *mode_args,
                "--task",
                task,
                "--scene",
                args.scene,
                "--seed",
                str(seed),
                "--output",
                str(output),
            ]
        )
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return

    sys.path.insert(0, str(repo))
    from ruabench.runner.evaluation.run.batch import run_policy_commands

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "launches.jsonl").open("a") as log:
        run_policy_commands(commands, log)
