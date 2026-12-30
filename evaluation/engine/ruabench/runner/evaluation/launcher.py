"""Launch a policy against a native task, frozen layout, or evaluation suite."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .policy_spec import POLICY_KINDS, load_policy_spec, load_spec_from_module
from .run.batch import add_suite_arguments, run_suite
from .run.episode import build_controller_command, build_worker_command, episode_arguments

_RESERVED_FLAGS = {
    "--",
    "--expert",
    "--no-expert",
    "--policy-factory",
    "--robot",
    "--timing-mode",
    "--output-dir",
    "--env-endpoint",
    "--env-id",
    "--evaluation-method-kind",
}


def _parse_source(argv):
    prefix = argparse.ArgumentParser(prog="ruabench eval", description=__doc__, add_help=False)
    prefix.add_argument("--spec", metavar="MODULE")
    prefix.add_argument("kind", nargs="?", choices=POLICY_KINDS)
    prefix.add_argument("policy", nargs="?")
    if not argv or argv[0] in {"-h", "--help"}:
        prefix.print_help()
        print("Provide KIND POLICY or --spec MODULE, followed by --task, --layout, or --suite.")
        return prefix, None, []
    if argv[0] == "--spec" or argv[0].startswith("--spec="):
        n = 2 if argv[0] == "--spec" else 1
        source = prefix.parse_args(argv[:n])
        return prefix, load_spec_from_module(source.spec), argv[n:]
    source = prefix.parse_args(argv[:2])
    if not source.policy:
        prefix.error("provide a policy name or --spec MODULE")
    return prefix, load_policy_spec(source.kind, source.policy), argv[2:]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        parser, spec, options = _parse_source(argv)
    except (ImportError, ValueError) as error:
        argparse.ArgumentParser(prog="ruabench eval").error(str(error))
    if spec is None:
        return 0
    parser = argparse.ArgumentParser(
        prog=f"ruabench eval {spec.kind} {spec.name}", description=__doc__, allow_abbrev=False
    )
    parser.add_argument(
        "--rpent-bin" if spec.name == "rpent" else "--controller-bin", dest="rpent_bin"
    )
    is_suite = any(arg == "--suite" or arg.startswith("--suite=") for arg in options)
    if is_suite:
        parser.add_argument(
            "--suite", type=Path, required=True, help="local suite or pinned HF revision"
        )
        parser.add_argument("--speeds", help="comma-separated suite speed tiers")
        add_suite_arguments(parser)
    else:
        identity = parser.add_mutually_exclusive_group(required=True)
        identity.add_argument("--task", help="native task ID")
        identity.add_argument("--layout", type=Path, help="frozen evaluation layout")
        parser.add_argument("--embodiment", help="worker entry to use instead of layout detection")
        parser.add_argument("--scene", choices=("warehouse", "laboratory", "home"))
        parser.add_argument("--seed", type=int)
        parser.add_argument("--mode", choices=("offline", "realtime"))
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--save-replay", action="store_true")
        parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args(options)
    if blocked := next((arg for arg in extra if arg.split("=", 1)[0] in _RESERVED_FLAGS), None):
        parser.error(f"{blocked} is controlled by ruabench eval")
    try:
        if is_suite:
            return run_suite(spec, args, extra=extra)
        if args.layout is not None and (args.scene is not None or args.seed is not None):
            parser.error("--layout already specifies the scene and seed")
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            parser.error(f"output directory must be empty: {args.output}")
        mode = args.mode
        if mode is None and not any(arg.split("=", 1)[0] == "--difficulty" for arg in extra):
            mode = "offline"
        episode = dict(
            layout=args.layout,
            task=args.task,
            seed=args.seed or 0,
            scene=args.scene,
            save_replay=args.save_replay,
        )
        if spec.kind == "agent":
            command = build_controller_command(
                spec,
                episode=episode_arguments(**episode),
                output=args.output,
                mode=mode,
                extra=extra,
                controller_bin=args.rpent_bin,
            )
        else:
            command = build_worker_command(
                spec,
                output=args.output,
                embodiment=args.embodiment,
                mode=mode,
                extra=extra,
                **episode,
            )
        if args.dry_run:
            print(json.dumps(command))
            return 0
        return subprocess.run(command, check=False).returncode
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
