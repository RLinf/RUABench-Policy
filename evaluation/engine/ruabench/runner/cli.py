"""Installed task inventory and native episode CLI entry points."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

from ruabench.core.clock import DIFFICULTY_CHOICES, resolve_difficulty_settings
from ruabench.core.config import get_task_registry, read_yaml, resource_root_path
from ruabench.env.session import SimulationSession, configure_warp_cache
from ruabench.runner import arguments
from ruabench.runner import config as runtime_config
from ruabench.runner.evaluation.metrics.usage import METHOD_KINDS as METHOD_KINDS

_registry = get_task_registry()
TASK_IDS = _registry.TASK_IDS
public_task_id = _registry.public_task_id
tasks = _registry.tasks


def task_instruction(task_id, task_type):
    """Resolve instance-based descriptions without starting the simulator."""
    instruction = getattr(task_type, "instruction", None)
    if not isinstance(instruction, str):
        config = runtime_config.resolve_episode(task_id)
        instruction = task_type(config.task).instruction
    if not isinstance(instruction, str):
        raise TypeError(f"{task_id} instruction must be text")
    return instruction


def load_index():
    folder = resource_root_path() / "assets/catalog"
    manifest = read_yaml(folder / "index.yaml")
    if manifest.get("schema") != "ruabench.asset_index_manifest.v1":
        raise ValueError("Unsupported asset index manifest")
    entries = []
    identities = set()
    for category, info in manifest["categories"].items():
        path = (folder / info["file"]).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Category file must be inside the asset index")
        document = read_yaml(path)
        if (
            document.get("schema") != "ruabench.asset_index.v1"
            or document.get("category") != category
        ):
            raise ValueError("Invalid asset category: " + category)
        if len(document["entries"]) != info["entries"]:
            raise ValueError("Asset category count mismatch: " + category)
        for row in document["entries"]:
            if row["id"] in identities:
                raise ValueError("Duplicate asset index ID: " + row["id"])
            identities.add(row["id"])
            entries.append({"category": category, **row})
    return manifest, entries


def asset_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", help="semantic category, e.g. containers or robots")
    parser.add_argument("--id", help="exact browsing ID, e.g. native:isaac/panda")
    parser.add_argument("--json", action="store_true", help="emit entries as JSON")
    args = parser.parse_args(argv)
    try:
        manifest, rows = load_index()
        if args.category:
            if args.category not in manifest["categories"]:
                raise ValueError(
                    "Unknown category; choose from " + ", ".join(manifest["categories"])
                )
            rows = [r for r in rows if r["category"] == args.category]
        if args.id:
            rows = [r for r in rows if r["id"] == args.id]
            if not rows:
                raise ValueError("Unknown asset index ID in the selected category: " + args.id)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(rows, indent=2))
    elif args.category or args.id:
        for row in rows:
            print(f"{row['id']}  [{row['representation']}]  {row['source']}")
            if args.id:
                print(json.dumps(row, indent=2))
    else:
        for category, info in manifest["categories"].items():
            print(f"{category:16} {info['entries']:3} entries")
        package = manifest["warehouse_package"]
        print(
            f"Current warehouse package: {package['asset_versions']} selected versions (including component/style variants)."
        )
        print(
            "Use --category NAME or --id ID to inspect entries; add --json for complete metadata."
        )
    return 0


def episode_parser() -> argparse.ArgumentParser:
    return arguments.episode_parser(
        method_kinds=METHOD_KINDS, difficulty_choices=DIFFICULTY_CHOICES
    )


def cli_overrides(args, *, physics_hz):
    return arguments.cli_overrides(
        args, physics_hz=physics_hz, resolve_difficulty=resolve_difficulty_settings
    )


def parse_episode_args(argv: Sequence[str] | None = None):
    return arguments.parse_episode_args(
        argv, parser=episode_parser(), resolve_episode=runtime_config.resolve_episode
    )


def run_main(argv=None, *, session=None, prepare_only=False) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = arguments.episode_parser(
        method_kinds=METHOD_KINDS, difficulty_choices=DIFFICULTY_CHOICES
    )
    config, check_only = arguments.parse_episode_args(
        argv, parser=parser, resolve_episode=runtime_config.resolve_episode
    )
    run, policy = config.run, config.policy
    if (session is not None or prepare_only) and (run.num_envs != 1 or policy.kind == "vla"):
        raise ValueError("collection session reuse requires a single environment without a VLA")
    environment = config.environment
    if run.record_hdf5 or config.save_replay:
        if not config.save_replay and (
            run.num_envs != 1 or policy.kind != "expert" or run.mode != "offline"
        ):
            raise ValueError("HDF5 collection requires one offline expert environment per process")
        if run.record_hdf5 and (
            not environment.camera.enabled or not environment.camera.wrist.enabled
        ):
            raise ValueError("HDF5 collection requires both camera views enabled")
        if not check_only and importlib.util.find_spec("h5py") is None:
            raise RuntimeError(
                "HDF5 collection requires the dataset extra: uv pip install '.[dataset]'"
            )

    save_only = "--resolve-only" in argv
    if check_only and not save_only:
        print(json.dumps(config.as_dict(), indent=2))
        return 0
    output = Path(run.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise SystemExit(f"output directory must be empty: {output}")
    resolved = output / "resolved_config.json"
    if save_only:
        output.mkdir(parents=True, exist_ok=False)
        config.write(output / "resolved.yaml")
        result = json.dumps(config.as_dict(), indent=2)
        resolved.write_text(result + "\n", encoding="utf-8")
        print(result)
        return 0
    owns_session = session is None
    session = SimulationSession() if owns_session else session
    session.exit_code = 1
    try:
        configure_warp_cache()
        if policy.kind == "expert" and config.task_id == "DX-TEA-01" and not prepare_only:
            from ruabench.experts.tasks.dex_tableware_runner import run as run_dex_expert

            if run.num_envs != 1 or run.mode != "offline":
                raise ValueError("the dexterous tableware expert requires one offline environment")
            session.exit_code = run_dex_expert(config, session)
            return session.exit_code
        result = (
            session.run_environment(config, source_factory=policy.factory)
            if policy.kind == "vla"
            else session.run_environment(
                config, prepare_only=prepare_only, record_readiness=not owns_session or prepare_only
            )
        )
        if not resolved.exists():
            resolved.write_text(json.dumps(config.as_dict(), indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        session.exit_code = (
            0
            if prepare_only
            or (result["valid"] and (owns_session or result["outcome"] == "success"))
            else 2
            if result["valid"]
            else 1
        )
        return session.exit_code
    except Exception:
        output.mkdir(parents=True, exist_ok=True)
        if not (output / "resolved.yaml").exists():
            config.write(output / "resolved.yaml")
        if not resolved.exists():
            resolved.write_text(json.dumps(config.as_dict(), indent=2) + "\n", encoding="utf-8")
        failure = traceback.format_exc()
        (output / "failure.txt").write_text(failure, encoding="utf-8")
        print(failure, flush=True)
        raise
    finally:
        if owns_session:
            session.close()


def main(argv: Sequence[str] | None = None) -> int:
    argv_list = list(argv) if argv is not None else sys.argv[1:]
    if argv_list and argv_list[0] == "metrics":
        from ruabench.runner.evaluation.report.summary import main as metrics_main

        metrics_main(argv_list[1:])
        return 0
    if argv_list and argv_list[0] == "assets":
        return asset_main(argv_list[1:])
    if argv_list and argv_list[0] == "replay-dataset":
        from ruabench.runner.recording.action_replay import main as replay_main

        return replay_main(argv_list[1:])
    if argv_list and argv_list[0] == "run":
        return run_main(argv_list[1:])
    if argv_list and argv_list[0] == "eval":
        from ruabench.runner.evaluation import main as evaluate

        return evaluate(argv_list[1:])
    if argv_list and argv_list[0] == "replay":
        completed = subprocess.run(
            [sys.executable, "-m", "ruabench.runner.recording.replay", *argv_list[1:]], check=False
        )
        return completed.returncode
    parser = argparse.ArgumentParser(prog="ruabench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("metrics", help="summarize native trial metrics against a manifest")
    commands.add_parser("assets", help="browse asset categories and source references")
    commands.add_parser(
        "replay-dataset", help="validate a captured episode through the 20 Hz action API"
    )
    commands.add_parser("eval", help="evaluate a VLA or RPent agent offline or realtime")
    commands.add_parser("replay", help="replay recorded controls in Isaac")
    inventory = commands.add_parser("list", help="list installed tasks")
    inventory.add_argument("--json", action="store_true")
    commands.add_parser(
        "run",
        help="run one native Isaac episode",
        epilog=(
            "Use --task 'task 01' and --check-config to preview. "
            "Explicit flags override YAML. Full options: python -m ruabench.runner --help."
        ),
    )
    args, extras = parser.parse_known_args(argv_list)
    if args.command == "list":
        if extras:
            parser.error(f"unknown arguments: {' '.join(extras)}")
        found = tasks()
        rows = [
            {
                "task_id": public_task_id(task_id),
                "config_id": task_id,
                "instruction": task_instruction(task_id, found[task_id]),
            }
            for task_id in [
                *filter(found.__contains__, TASK_IDS),
                *sorted(set(found) - set(TASK_IDS)),
            ]
        ]
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for row in rows:
                print(f"{row['task_id']}: {row['instruction']}")
        return 0
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
