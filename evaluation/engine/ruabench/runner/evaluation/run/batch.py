"""Plan, execute, resume, and verify fixed-layout evaluation suites."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ruabench.runner.evaluation.metrics.anytime import verify_progress
from ruabench.runner.evaluation.metrics.episode_metrics import write_json_atomic
from ruabench.runner.evaluation.policy_spec import PolicySpec, resolve_entry
from ruabench.runner.evaluation.report.summary import summarize_results
from ruabench.runner.evaluation.report.validation import (
    batch_result,
    read_batch_attempts,
    read_result_object,
    retryable_attempt,
    settle_attempts,
    validate_trial_result,
    verify_progress_receipt,
    verify_replay,
    verify_saved_replay,
    verify_task_log,
)

from .episode import build_controller_command, build_worker_command
from .layouts import (
    ALL_SCENES,
    ASSET_REPO,
    DEFAULT_LAYOUT_REVISION,
    HERE,
    build_identity,
    check_layout,
    git_head_commit,
    identity_matches,
    load_layout_source,
    member,
    read_json,
    resolve_assets,
    revision,
    select_trials,
    sha256_bytes,
    trial_id,
)
from .speeds import resolve_tier

FIXED_RUNTIME: dict[str, Any] = {
    "startup_timeout_s": 900,
    "cpu_threads": 4,
    "camera_hz": 20,
}


@contextmanager
def trial_lock(trial: Path):
    trial.parent.mkdir(parents=True, exist_ok=True)
    with trial.with_suffix(".lock").open("w", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def probe_endpoint(
    spec: PolicySpec,
    endpoint: str,
    *,
    timeout_s: float = 10.0,
    expected_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify the remote VLA inference server is reachable and matches the policy protocol."""
    url = endpoint.rstrip("/") + spec.probe_path
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"{spec.name} server probe failed at {url}; start the server or check --endpoint: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(f"unexpected {spec.name} probe payload from {url}")
    expected_protocol = (expected_metadata or {}).get("protocol", spec.protocol)
    if expected_protocol is not None and payload.get("protocol") != expected_protocol:
        raise ValueError(
            f"{spec.name} server at {url} reported protocol {payload.get('protocol')!r}, "
            f"expected {expected_protocol!r}"
        )
    if expected_metadata and any(payload.get(k) != v for k, v in expected_metadata.items()):
        raise ValueError(f"{spec.name} server at {url} does not match the policy contract")
    return payload


def _trial_env(
    *,
    spec: PolicySpec,
    endpoint: str | None,
    assets: Path,
    gpu: int,
    kit_cache: Path | None,
    cpu_threads: int,
    startup_timeout_s: int,
    contract: Path | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["RUABENCH_USD_ASSETS"] = str(assets)
    if spec.endpoint_env and endpoint is not None:
        env[spec.endpoint_env] = endpoint
    if spec.contract_env and contract is not None:
        env[spec.contract_env] = str(contract.resolve())
    if kit_cache is not None:
        kit_cache.mkdir(parents=True, exist_ok=True)
        env["RUABENCH_KIT_CACHE"] = str(kit_cache.resolve())
    env["RUABENCH_CPU_THREADS"] = str(cpu_threads)
    env["OMP_NUM_THREADS"] = str(cpu_threads)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PXR_WORK_THREAD_LIMIT"] = str(cpu_threads)
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    env["ACCEPT_EULA"] = "Y"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["RUABENCH_COLLECTION_STARTED_S"] = str(time.monotonic())
    env["RUABENCH_COLLECTION_STARTUP_TIMEOUT_S"] = str(startup_timeout_s)
    existing_py = env.get("PYTHONPATH", "")
    repo_str = str(HERE)
    env["PYTHONPATH"] = f"{repo_str}:{existing_py}" if existing_py else repo_str
    return env


def run_realtime_batch(output, seeds, launch, *, allow_retry=True):
    """Call launch(output, seeds) and score only native per-environment results.

    The caller supplies an identical task, scene, policy and evaluation budget
    for each invocation. Each launch creates a fresh native environment and
    fresh policy sessions for the requested seeds.
    """
    seeds = tuple(seeds)
    if (
        not seeds
        or any(
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or seed < 0
            for seed in seeds
        )
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Expected a nonempty list of unique nonnegative integer seeds")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(output.iterdir()):
            raise ValueError(f"Output already contains data: {output}")
        seen_ids = set()
        first = read_batch_attempts(output, seeds, launch(output, seeds), seen_ids, 1)
        retry_seeds = tuple(
            seed for seed in seeds if allow_retry and retryable_attempt(first[seed])
        )
        retry = {}
        if retry_seeds:
            retry_output = output / "retry-1"
            retry_output.mkdir()
            retry = read_batch_attempts(
                retry_output, retry_seeds, launch(retry_output, retry_seeds), seen_ids, 2
            )
        episodes = [
            settle_attempts(seed, [first[seed], retry[seed]] if seed in retry else [first[seed]])
            for seed in seeds
        ]
        result = batch_result(episodes)
        write_json_atomic(output / "realtime_attempts.json", result)
        return result
    finally:
        os.close(fd)


def _policy_mode(command):
    mode = "realtime"
    for index, value in enumerate(command[:-1]):
        if value == "--mode":
            mode = command[index + 1]
        elif value.startswith("--mode="):
            mode = value.split("=", 1)[1]
    return mode


def _policy_config(command):
    # The policy wrapper resolves CLI and runtime YAML precedence without starting the simulator.
    return json.loads(subprocess.check_output([*command, "--check-config"], text=True))


def run_policy_commands(commands, log):
    """Check the effective seed plan before launching the first episode in a suite."""
    plans = []
    seen = set()
    for command in commands:
        config = None
        if _policy_mode(command) == "realtime":
            config = _policy_config(command)
            task, scene = config["task"]["id"], config["environment"]["scene"]["kind"]
            method = config["run"].get("evaluation_method") or command[0]
            for seed in config["run"]["seeds"]:
                condition = (method, task, scene, seed)
                if condition in seen:
                    raise ValueError(
                        f"Overlapping realtime seed {seed} for {task}/{scene}. "
                        "Choose non-overlapping batch start seeds for this environment count."
                    )
                seen.add(condition)
        plans.append((command, config))
    for command, config in plans:
        run_policy_command(command, log, config=config)


def run_policy_command(command, log, *, config=None):
    """Preserve the policy batch launch ledger as well as the retry settlement."""
    output = Path(command[-1])
    if _policy_mode(command) != "realtime":
        returncode = subprocess.run(command, check=False).returncode
        result_path = output / "env_0/result.json"
        result, error = read_result_object(result_path)
        record = {"command": command, "returncode": returncode, "result_path": str(result_path)}
        if error is None:
            for key in ("valid", "outcome", "infrastructure_error", "task_result"):
                record[key] = result.get(key)
        else:
            record[error] = True
        log.write(json.dumps(record) + "\n")
        log.flush()
        return

    if config is None:
        config = _policy_config(command)
    seeds = tuple(config["run"]["seeds"])
    commands = {}

    def launch(path, attempt_seeds):
        flags = list(command[:-2])  # Both policy batch entry points append --output PATH.
        if attempt_seeds != seeds:
            # Native runtime.seeds can be nonconsecutive. Keep the original shared HDR when
            # the former env_0 is absent, along with the initial run's other runtime settings.
            runtime = dict(
                config["run"],
                seed=attempt_seeds[0],
                seeds=list(attempt_seeds),
                num_envs=len(attempt_seeds),
            )
            retry_config = output / "retry-1-runtime.yaml"
            write_json_atomic(retry_config, runtime)
            index = flags.index("--seed")
            del flags[index : index + 2]
            flags.extend(("--runtime-config", str(retry_config)))
            flags.extend(("--hdr", config["environment"]["rendering"]["background"]["texture"]))
        attempt_command = [*flags, "--output", str(path)]
        commands[str(path)] = attempt_command
        return subprocess.run(attempt_command, check=False).returncode

    result = run_realtime_batch(output, seeds, launch)
    for episode in result["episodes"]:
        for attempt in episode["attempts"]:
            record = {"command": commands[attempt["output"]], **attempt}
            if attempt.get("result_error") == "result_missing":
                record["result_missing"] = True
            log.write(json.dumps(record) + "\n")
    log.flush()


def add_suite_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--tier",
        "--difficulty",
        dest="tier",
        help=(
            "evaluation tier: offline, or 3 online speed tiers: "
            "relaxed/0.125x (0.125x), easy/0.25x (0.25x), realtime/hard/1x (1.0x); "
            "medium/middle/0.5x (0.5x) is also accepted"
        ),
    )
    parser.add_argument(
        "--embodiment",
        help="layout manifest name under embodiments/ (default: panda_gripper)",
    )
    parser.add_argument(
        "--layout-revision",
        type=revision,
        help="pinned layout dataset revision (required for remote bimanual layouts)",
    )
    parser.add_argument(
        "--local-layouts",
        type=Path,
        help="optional pre-downloaded RUABench layouts snapshot directory (skips HF download)",
    )
    parser.add_argument(
        "--asset-root",
        type=Path,
        help="optional pre-downloaded RUABench assets directory (skips HF asset download)",
    )
    parser.add_argument("--cache", type=Path, help="shared HF download cache directory")
    parser.add_argument(
        "--output", "--results", dest="results", type=Path, help="evaluation results root directory"
    )
    parser.add_argument("--endpoint", help="policy endpoint (overrides policy env var)")
    parser.add_argument(
        "--checkpoint",
        help="checkpoint identifier recorded in started.json, episode_metrics.json, and summary.json",
    )
    parser.add_argument("--method", help="evaluation method label override")
    parser.add_argument(
        "--contract",
        "--pi05-contract",
        type=Path,
        help="optional model contract YAML",
    )
    parser.add_argument("--gpu", type=int, help="physical GPU index for Isaac RTX rendering")
    parser.add_argument(
        "--env-python",
        type=Path,
        default=Path(sys.executable),
        help="Isaac/RUABench Python interpreter used to execute ruabench.runner",
    )
    parser.add_argument(
        "--planner-python",
        type=Path,
        help="optional cuRobo interpreter (only needed by EE-space VLAs that call IK)",
    )
    parser.add_argument(
        "--planner-cache",
        type=Path,
        help="optional cuRobo Warp cache directory (only needed with --planner-python)",
    )
    parser.add_argument(
        "--kit-cache", type=Path, help="isolated per-GPU Kit shader cache directory"
    )
    parser.add_argument(
        "--tasks", dest="task", action="append", default=[], help="task ID filter (repeatable)"
    )
    parser.add_argument(
        "--scope",
        type=Path,
        help="optional JSON array of task IDs to filter and track coverage against",
    )
    parser.add_argument(
        "--scene",
        action="append",
        choices=ALL_SCENES,
        default=[],
        help="scene filter (repeatable; default: all 3 scenes)",
    )
    parser.add_argument(
        "--layout-index",
        action="append",
        type=int,
        default=[],
        help="layout index filter 0..4 (repeatable; default: all 5 indices)",
    )
    parser.add_argument("--shard", type=int, default=0, help="zero-based worker shard index")
    parser.add_argument("--shards", type=int, default=1, help="total worker shard count")
    parser.add_argument("--limit", type=int, help="maximum number of trials to select")
    parser.add_argument(
        "--startup-timeout-s",
        type=int,
        default=FIXED_RUNTIME["startup_timeout_s"],
        help="Kit startup frame timeout injected via RUABENCH_COLLECTION_STARTUP_TIMEOUT_S",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=FIXED_RUNTIME["cpu_threads"],
        help="PhysX/render/OMP CPU thread cap",
    )
    parser.add_argument(
        "--save-replay",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="record a reconstructible replay (default on for online tiers)",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="record failed trials into failed_trials.tsv and continue remaining trials",
    )
    parser.add_argument(
        "--skip-endpoint-probe",
        action="store_true",
        help="skip preflight HTTP probe (only for --check-config dry runs)",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--dry-run", action="store_true", help="print commands without launching")
    actions.add_argument("--run", action="store_true", help="execute selected trials")
    actions.add_argument(
        "--check-config",
        action="store_true",
        help="run native ruabench.runner --check-config preflight on selected trials",
    )
    actions.add_argument(
        "--summary",
        action="store_true",
        help="aggregate completed trials into <results>/<tier>/summary.json",
    )


def run_suite(spec: PolicySpec, args: argparse.Namespace, *, extra=()) -> int:
    if args.suite is not None:
        if args.suite.is_dir():
            if args.local_layouts is not None:
                raise ValueError("--suite and --local-layouts cannot both specify a directory")
            args.local_layouts = args.suite
        else:
            if args.layout_revision is not None:
                raise ValueError("--suite and --layout-revision cannot both specify a revision")
            args.layout_revision = revision(str(args.suite))
    tiers = [resolve_tier(value) for value in (args.speeds or args.tier or "offline").split(",")]
    if len({tier["difficulty"] for tier in tiers}) != len(tiers):
        raise ValueError("duplicate evaluation speed")
    failures = 0
    for tier in tiers:
        options = argparse.Namespace(**vars(args))
        failures += _run_tier(spec, options, tier, extra)
    return 1 if failures else 0


def _run_tier(spec, args, tier, extra):
    if args.save_replay is None:
        args.save_replay = tier["mode"] == "realtime"
    if args.local_layouts is None and args.cache is None:
        raise ValueError("provide a local --suite directory or --cache for remote layouts")

    embodiment = args.embodiment or "panda_gripper"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", embodiment):
        raise ValueError("--embodiment must be a single manifest directory name")
    factory = resolve_entry(spec, embodiment) if spec.kind != "agent" else None
    if args.layout_revision is None:
        if embodiment != "panda_gripper" and args.local_layouts is None:
            raise ValueError("remote non-Panda layouts require a pinned revision")
        if embodiment == "panda_gripper":
            args.layout_revision = DEFAULT_LAYOUT_REVISION
    contract_path = args.contract or (
        Path(value) if spec.contract_env and (value := os.environ.get(spec.contract_env)) else None
    )
    if contract_path is None and embodiment != "panda_gripper":
        contract_path = spec.default_contract
    expected_metadata = (
        spec.load_contract(contract_path)
        if spec.load_contract and (contract_path is not None or spec.default_contract is None)
        else {}
    )
    contract_metadata = (
        expected_metadata
        if "contract" in expected_metadata and embodiment != "panda_gripper"
        else None
    )
    if (
        contract_metadata
        and (args.run or args.summary)
        and not args.checkpoint
        and not spec.default_checkpoint
    ):
        raise ValueError("--checkpoint is required to identify the dual-arm weights")
    method = args.method or f"{spec.kind}/{spec.name}/{tier['tag']}-v1"
    checkpoint = args.checkpoint or _checkpoint_id(spec, contract_metadata)
    endpoint = (
        args.endpoint
        or (os.environ.get(spec.endpoint_env) if spec.endpoint_env else None)
        or spec.default_endpoint
    )

    tasks = list(args.task)
    if args.scope is not None:
        scope_tasks = read_json(args.scope)
        if not isinstance(scope_tasks, list) or not all(isinstance(t, str) for t in scope_tasks):
            raise ValueError("--scope must contain a JSON array of task ID strings")
        tasks = list(dict.fromkeys([*tasks, *scope_tasks]))

    version_doc, manifest_path, table, fetch = load_layout_source(
        local_layouts=args.local_layouts,
        embodiment=embodiment,
        layout_revision=args.layout_revision,
        cache=args.cache,
    )
    asset_info = version_doc["assets"]
    if (asset_info["repository"], asset_info["asset_root"], asset_info["fallback_to_main"]) != (
        ASSET_REPO,
        "assets",
        False,
    ):
        raise ValueError(f"unexpected paired asset repository in version.json: {asset_info}")
    asset_revision = revision(asset_info["revision"])
    release = version_doc.get("release")
    manifest_sha = sha256_bytes(manifest_path.read_bytes())

    rows, missing_tasks = select_trials(
        table,
        embodiment=embodiment,
        tasks=tasks,
        scenes=args.scene,
        layout_indices=args.layout_index,
        shard=args.shard,
        shards=args.shards,
        limit=args.limit,
    )
    controller_commit = git_head_commit(HERE)
    layout_rev_recorded = (
        None
        if args.local_layouts is not None
        and not (args.local_layouts / ".layouts_revision").is_file()
        else args.layout_revision
    )
    if args.local_layouts is not None and (args.local_layouts / ".layouts_revision").is_file():
        layout_rev_recorded = (
            (args.local_layouts / ".layouts_revision").read_text(encoding="utf-8").strip()
        )

    controller_bin = getattr(args, "rpent_bin", None) if spec.kind == "agent" else None
    tier_root = args.results.resolve() / tier["difficulty"] if args.results is not None else None
    coverage = {
        "policy": spec.name,
        **({"pi05_contract": contract_metadata["contract"]} if contract_metadata else {}),
        **({"extra_args": list(extra)} if extra else {}),
        **({"controller_bin": controller_bin} if controller_bin is not None else {}),
        "layout_runtime": {},
        "planned_physics_profiles": {"frozen": len(rows), "realtime_v1": 0},
        "difficulty": tier["difficulty"],
        "mode": tier["mode"],
        "time_scale": tier["time_scale"],
        "method": method,
        "checkpoint": checkpoint,
        "release": release,
        "layout_revision": layout_rev_recorded,
        "asset_revision": asset_revision,
        "manifest_sha256": manifest_sha,
        "selected_trials": len(rows),
        "selected_tasks": sorted({r["task"] for r in rows}),
        "selected_scenes": sorted({r["scene"] for r in rows}),
        "missing_tasks": missing_tasks,
        "shard": args.shard,
        "shards": args.shards,
        "limit": args.limit,
    }
    if not args.dry_run:
        print(json.dumps(coverage, indent=2), flush=True)
    if tier_root is not None and not (args.summary or args.dry_run):
        tier_root.mkdir(parents=True, exist_ok=True)
        scope_id = sha256_bytes(json.dumps(coverage, sort_keys=True).encode("utf-8"))[:16]
        write_json_atomic(tier_root / f"coverage-{scope_id}.json", coverage)

    if args.summary:
        if tier_root is None:
            raise ValueError("--summary requires --results")
        summary_path = summarize_results(
            rows,
            tier_root=tier_root,
            policy=spec.name,
            tier=tier,
            method=method,
            checkpoint=checkpoint,
            controller_commit=controller_commit,
            layout_revision=layout_rev_recorded,
            asset_revision=asset_revision,
            manifest_sha256=manifest_sha,
            release=release,
            factory=factory,
            method_kind=spec.kind,
            require_model_timing=spec.reports_model_timing,
            matches_identity=lambda row, recorded: identity_matches(
                recorded,
                build_identity(
                    row,
                    spec=spec,
                    factory=factory,
                    tier=tier,
                    method=method,
                    checkpoint=checkpoint,
                    controller_commit=controller_commit,
                    layout_revision=layout_rev_recorded,
                    asset_revision=asset_revision,
                    manifest_sha256=manifest_sha,
                    release=release,
                    contract_metadata=contract_metadata,
                    extra_args=extra,
                    controller_bin=controller_bin,
                ),
            ),
        )
        print(summary_path, flush=True)
        return 0

    if not (args.run or args.check_config or args.dry_run):
        return 0
    if not rows:
        raise ValueError("no matching trials selected")
    if tier_root is None:
        raise ValueError("suite execution and dry-run require --output")
    if args.gpu is None and not args.dry_run:
        raise ValueError("suite execution requires --gpu")

    def command_for(layout, trial):
        if spec.kind == "agent":
            if args.check_config:
                raise ValueError("--check-config is only supported by worker-driven suites")
            episode = [
                "--layout",
                str(layout),
                "--difficulty",
                tier["difficulty"],
                "--evaluation-method",
                method,
                "--env-python",
                str(args.env_python),
            ]
            if args.save_replay:
                episode.append("--save-replay")
            return build_controller_command(
                spec,
                episode=episode,
                output=trial,
                mode=None,
                extra=extra,
                controller_bin=args.rpent_bin,
            )
        return build_worker_command(
            spec,
            env_python=args.env_python,
            layout=layout,
            trial=trial,
            embodiment=embodiment,
            tier=tier,
            gpu=args.gpu,
            method=method,
            checkpoint=checkpoint,
            planner_python=args.planner_python,
            planner_cache=args.planner_cache,
            save_replay=args.save_replay,
            check_config=args.check_config,
            extra=extra,
        )

    def trials():
        for row in rows:
            layout = fetch(f"embodiments/{embodiment}/{row['path']}")
            check_layout(layout, row, contract_metadata=contract_metadata)
            yield row, layout, member(tier_root, trial_id(row))

    if args.dry_run:
        print(json.dumps([command_for(layout, trial) for _, layout, trial in trials()], indent=2))
        return 0

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if args.gpu < 0 or (visible and str(args.gpu) not in visible.split(",")):
        raise ValueError(
            f"physical GPU {args.gpu} is not visible (CUDA_VISIBLE_DEVICES={visible!r})"
        )

    assets = resolve_assets(
        asset_root=args.asset_root, asset_revision=asset_revision, cache=args.cache
    )
    server_metadata = None
    if endpoint and spec.probe_path and (args.run or not args.skip_endpoint_probe):
        server_metadata = probe_endpoint(spec, endpoint, expected_metadata=expected_metadata)
        if args.run and contract_metadata and server_metadata.get("backend") == "mock":
            raise ValueError("a mock endpoint cannot produce a formal evaluation result")

    def env_for_trial():
        return _trial_env(
            spec=spec,
            endpoint=endpoint,
            assets=assets,
            gpu=args.gpu,
            kit_cache=args.kit_cache,
            cpu_threads=args.cpu_threads,
            startup_timeout_s=args.startup_timeout_s,
            contract=contract_path,
        )

    if args.check_config:
        for row, layout, trial in trials():
            subprocess.run(command_for(layout, trial), cwd=HERE, env=env_for_trial(), check=True)
            print(
                f"PREFLIGHT_OK {trial_id(row)} layout_index={row.get('layout_index')} "
                f"{tier['mode']} {tier['difficulty']} {tier['time_scale']}",
                flush=True,
            )
        return 0

    failures = 0
    failed_log = tier_root / "failed_trials.tsv"
    for row, layout, trial in trials():
        tid = trial_id(row)
        ident = build_identity(
            row,
            spec=spec,
            factory=factory,
            tier=tier,
            method=method,
            checkpoint=checkpoint,
            controller_commit=controller_commit,
            layout_revision=layout_rev_recorded,
            asset_revision=asset_revision,
            manifest_sha256=manifest_sha,
            release=release,
            contract_metadata=contract_metadata,
            extra_args=extra,
            controller_bin=controller_bin,
        )
        with trial_lock(trial):
            done = trial / "completed.json"
            if done.is_file() and identity_matches(read_json(done), ident):
                recorded = read_json(done)
                metrics = validate_trial_result(
                    trial, row, tier=tier, method=method, method_kind=spec.kind
                )
                if recorded.get("task_log_version") in (1, 2):
                    verify_task_log(trial, metrics, require_model_timing=spec.reports_model_timing)
                verify_progress_receipt(recorded, metrics, tier)
                if args.save_replay:
                    verify_saved_replay(trial, row, recorded.get("replay"))
                print(f"SKIP_COMPLETED {tid} ({tier['difficulty']})", flush=True)
                continue
            if done.is_file():
                raise ValueError(f"changed evaluation inputs for completed trial: {trial}")
            if trial.is_dir():
                if not any(
                    (trial / name).is_file() for name in ("started.json", "incomplete.json")
                ):
                    raise ValueError(f"existing trial directory has no resume receipt: {trial}")
                # Preserve interrupted runs and their logs before starting a fresh episode.
                trial.rename(trial.with_name(f"{trial.name}.incomplete-{time.time_ns()}"))
            trial.mkdir(exist_ok=False)
            cmd = command_for(layout, trial)
            write_json_atomic(
                trial / "started.json",
                {
                    **ident,
                    "argv": cmd,
                    "endpoint": endpoint,
                    "server_metadata": server_metadata,
                    "host": socket.gethostname(),
                    "gpu": args.gpu,
                    "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            )
            try:
                print(f"RUN {tid} ({tier['difficulty']}) :: {shlex.join(cmd)}", flush=True)
                with (trial / "console.log").open("w", encoding="utf-8") as log:
                    subprocess.run(
                        cmd,
                        cwd=HERE,
                        env=env_for_trial(),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                metrics = validate_trial_result(
                    trial, row, tier=tier, method=method, method_kind=spec.kind
                )
                if spec.kind != "agent":
                    verify_task_log(trial, metrics, require_model_timing=spec.reports_model_timing)
                frozen_run = read_json(layout)["resolved"].get("run", {})
                if any(
                    metrics["budget"].get(k) != frozen_run[k]
                    for k in ("max_sim_time_s", "max_env_steps")
                    if frozen_run.get(k) is not None
                ):
                    raise ValueError(f"AT-Score budget differs from fixed layout: {trial}")
                replay = None
                if args.save_replay:
                    from ruabench.runner.config import resolve_episode

                    env_dir = trial / "environment"
                    config = resolve_episode(
                        {
                            "layout": env_dir / "eval_layout.json",
                            "expert": False,
                            "mode": "offline",
                            "output": env_dir,
                        }
                    )
                    replay = verify_replay(
                        trial,
                        row,
                        metrics,
                        config=config,
                        source_controller="agent" if spec.kind == "agent" else "vla",
                    )

                write_json_atomic(
                    done,
                    {
                        **ident,
                        "replay": replay,
                        **({"task_log_version": 2} if spec.kind != "agent" else {}),
                        "anytime_progress_sha256": (
                            verify_progress(metrics, tier)
                            if spec.kind != "agent" or "anytime_progress" in metrics
                            else None
                        ),
                        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    },
                )
                score = (metrics.get("task_score") or {}).get("total")
                print(
                    f"DONE {tid} ({tier['difficulty']}) status={metrics['status']} score={score}",
                    flush=True,
                )
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
                diagnostics: dict[str, Any] = {
                    "trial_id": tid,
                    "error": str(exc),
                    "failed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                env0_res = trial / "environment" / "env_0" / "result.json"
                if env0_res.is_file():
                    rep = read_json(env0_res)
                    diagnostics.update(
                        valid=rep.get("valid"),
                        outcome=rep.get("outcome"),
                        infrastructure_error=rep.get("infrastructure_error"),
                        infrastructure_reason=rep.get("infrastructure_reason"),
                    )
                for ep_path in sorted(
                    (trial / "environment" / "env_0" / "episodes").glob("*/episode_metrics.json")
                ):
                    ep = read_json(ep_path)
                    diagnostics.update(
                        metrics=str(ep_path.relative_to(trial)),
                        status=ep.get("status"),
                        stop_reason=ep.get("stop_reason"),
                    )
                write_json_atomic(trial / "incomplete.json", diagnostics)
                failures += 1
                with failed_log.open("a", encoding="utf-8") as f:
                    f.write(f"{diagnostics['failed_utc']}\t{tid}\t{tier['difficulty']}\t{exc}\n")
                if not args.continue_on_error:
                    raise
                print(f"FAILED {tid} ({tier['difficulty']}): {exc}", flush=True)

    return 1 if failures else 0


def _checkpoint_id(spec, contract_metadata):
    if spec.default_checkpoint:
        return spec.default_checkpoint
    if not contract_metadata and spec.default_model_repo and spec.default_model_subpath:
        revision_suffix = f"@{spec.default_model_revision}" if spec.default_model_revision else ""
        return f"{spec.default_model_repo}{revision_suffix}:{spec.default_model_subpath}"
    return spec.name
