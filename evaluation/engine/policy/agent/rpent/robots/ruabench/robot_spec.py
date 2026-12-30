"""Official RPent registration for owned or borrowed RUABench environments."""

import argparse
import json
import math
import shlex
from dataclasses import asdict, fields
from pathlib import Path

from robots.ruabench.evaluation import write_controller_metrics
from robots.ruabench.prompts.code_policy import code_system_prompt
from robots.ruabench.prompts.system import TIMING, system_prompt, uses_bimanual_prompt
from robots.ruabench.prompts.user import user_prompt
from rpent.evaluation import write_json_atomic
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.utils.rpc import make_rpc_client, wait_for_ready


def get_robot_spec():
    bundle_fields = {f.name for f in fields(PromptBundle)}
    spec_fields = {f.name for f in fields(RobotSpec)}
    bundle_kwargs = {"system": system_prompt, "user": user_prompt}
    if "code_system" in bundle_fields:
        bundle_kwargs["code_system"] = code_system_prompt
    spec_kwargs = {
        "name": "ruabench",
        "prompts": PromptBundle(**bundle_kwargs),
        "add_cli_args": _add_cli_args,
        "validate_args": _validate_args,
        "parse_config": _parse_config,
        "init_runtime": _init_runtime,
        "prepare_memory": _prepare_memory,
        "finalize_run": _finalize_run,
    }
    if "supports_no_am" in spec_fields:
        spec_kwargs["supports_no_am"] = True
    return RobotSpec(**spec_kwargs)


_DIFFICULTY_PRESETS = {
    "offline": ("offline", None),
    "relaxed": ("realtime", 0.125),
    "easy": ("realtime", 0.25),
    "medium": ("realtime", 0.5),
    "realtime": ("realtime", 1.0),
}
_DIFFICULTY_ALIASES = {"middle": "medium", "hard": "realtime"}
_DIFFICULTY_CHOICES = (
    "offline",
    "relaxed",
    "easy",
    "medium",
    "middle",
    "realtime",
    "hard",
    "custom",
)


def _normalize_difficulty(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            "--difficulty must be one of offline, relaxed, easy, medium (alias: middle), "
            "realtime (alias: hard), or custom"
        )
    key = value.strip().lower()
    canonical = _DIFFICULTY_ALIASES.get(key, key)
    if canonical in _DIFFICULTY_PRESETS or canonical == "custom":
        return canonical
    raise ValueError(
        f"unknown difficulty preset {value!r}; choose from offline, relaxed, easy, "
        "medium (alias: middle), realtime (alias: hard), or custom"
    )


def _infer_difficulty(mode, time_scale):
    if mode == "offline":
        return "offline"
    scale = 1.0 if time_scale is None else float(time_scale)
    for name, (preset_mode, preset_scale) in _DIFFICULTY_PRESETS.items():
        if preset_mode == "realtime" and preset_scale is not None:
            if math.isclose(scale, preset_scale, rel_tol=1e-6, abs_tol=1e-9):
                return name
    return "custom"


def _add_cli_args(parser, use_dashboard):
    # RUABench full-run budget; keep the native task deadline independent.
    parser.set_defaults(max_turns=100, planner_timeout_s=4800)
    parser.add_argument(
        "--env-endpoint",
        help="Borrow an existing RUABench endpoint; otherwise start an owned environment",
    )
    parser.add_argument("--evaluation-method", help="Method ID in the unified evaluation manifest")
    parser.add_argument("--task", help="Native task ID for an automatically started environment")
    parser.add_argument("--config", type=Path, help="Native task YAML for owned startup")
    parser.add_argument("--layout", type=Path, help="Start from a frozen evaluation layout")
    parser.add_argument("--scene", choices=("warehouse", "laboratory", "home"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timing-mode", choices=tuple(TIMING))
    parser.add_argument(
        "--difficulty",
        choices=_DIFFICULTY_CHOICES,
        default=None,
        help=(
            "Difficulty preset: offline, relaxed (1/8x), easy (1/4x), "
            "medium/middle (1/2x), realtime/hard (1x), or custom (requires --time-scale)"
        ),
    )
    parser.add_argument(
        "--time-scale",
        type=float,
        default=None,
        help="Simulation speed in (0, 1] for realtime mode",
    )
    parser.add_argument(
        "--save-replay",
        action="store_true",
        help="Record an owned offline or realtime episode for replay",
    )
    parser.add_argument(
        "--tactile-feedback",
        action="store_true",
        help="Enable experimental Tier 1 fingertip/palm contact force feedback in robot_state",
    )
    parser.add_argument(
        "--env-id", type=int, default=0, help="Environment slot in a borrowed group"
    )
    parser.add_argument("--env-python", help="Python with RUABench, Isaac and RPent installed")
    parser.add_argument("--env-args", default="", help="Quoted additional native episode flags")
    parser.add_argument("--startup-timeout-s", type=float, default=900)
    parser.add_argument("--shutdown-timeout-s", type=float, default=120)


def _metadata_time_scale(metadata, mode):
    if mode == "offline":
        return None
    difficulty = metadata.get("difficulty")
    if isinstance(difficulty, dict) and difficulty.get("time_scale") is not None:
        return float(difficulty["time_scale"])
    return 1.0


def _validate_args(args):
    layout = getattr(args, "layout", None)
    endpoint = getattr(args, "env_endpoint", None)
    task = getattr(args, "task", None)
    config_path = getattr(args, "config", None)
    if not (endpoint or task or config_path or layout):
        raise ValueError(
            "supply --task, --config or --layout for startup, or --env-endpoint to borrow"
        )
    if task is not None and config_path is not None:
        raise ValueError("use either --task or --config for owned startup")
    if layout is not None and any(
        getattr(args, name, None) is not None
        for name in ("task", "config", "scene", "seed", "env_endpoint")
    ):
        raise ValueError("--layout already defines the task, scene and seed for owned startup")
    env_id = getattr(args, "env_id", 0)
    if env_id.__class__ is not int or env_id < 0:
        raise ValueError("--env-id must be nonnegative")
    if env_id and not getattr(args, "env_endpoint", None):
        raise ValueError("--env-id selects a borrowed environment; use --env-endpoint")
    if getattr(args, "seed", None) is not None and args.seed < 0:
        raise ValueError("--seed must be nonnegative")
    time_scale = getattr(args, "time_scale", None)
    difficulty = _normalize_difficulty(getattr(args, "difficulty", None))
    timing_mode = getattr(args, "timing_mode", None)
    if time_scale is not None:
        if (
            time_scale.__class__ not in (int, float)
            or not math.isfinite(time_scale)
            or not 0 < time_scale <= 1.0
        ):
            raise ValueError("--time-scale must be finite and in (0, 1]")
        if timing_mode == "offline" and abs(time_scale - 1.0) > 1e-12:
            raise ValueError("--time-scale != 1.0 is only valid in realtime mode")
    if difficulty == "custom":
        if timing_mode == "offline":
            raise ValueError("--difficulty custom is only valid in realtime mode")
        if time_scale is None and not getattr(args, "env_endpoint", None):
            raise ValueError("--difficulty custom requires an explicit --time-scale in (0, 1]")
    elif difficulty is not None:
        preset_mode, preset_scale = _DIFFICULTY_PRESETS[difficulty]
        if timing_mode is not None and timing_mode != preset_mode:
            raise ValueError(f"--difficulty {difficulty} requires --timing-mode {preset_mode}")
        if time_scale is not None:
            expected_scale = 1.0 if preset_scale is None else preset_scale
            if abs(float(time_scale) - expected_scale) > 1e-9:
                raise ValueError(
                    f"--difficulty {difficulty} fixes time_scale={expected_scale:g}; "
                    "use --difficulty custom for a custom --time-scale"
                )
    if getattr(args, "save_replay", False) and endpoint:
        raise ValueError("--save-replay requires owned startup")
    for name in ("startup_timeout_s", "shutdown_timeout_s"):
        value = getattr(args, name, 900 if name == "startup_timeout_s" else 120)
        if not 0 < value < float("inf"):
            raise ValueError(f"--{name.replace('_', '-')} must be positive and finite")
    if getattr(args, "env_endpoint", None) and any(
        getattr(args, name, None) is not None
        for name in ("task", "config", "scene", "seed", "env_python")
    ):
        raise ValueError(
            "task/config/scene/seed/env-python are launch options; endpoint is already configured"
        )
    if getattr(args, "env_endpoint", None) and getattr(args, "env_args", ""):
        raise ValueError("--env-args cannot modify a borrowed environment")


def _parse_config(args):
    _validate_args(args)
    if args.planner == "flash" or args.explore:
        raise ValueError(
            "RUABench currently supports single-episode evaluation, not Flash or exploration"
        )
    output = Path(args.output_dir or "outputs/rpent-ruabench").resolve()
    config = RunConfig(
        recipe_tag="ruabench",
        output_dir=output,
        prompt_vars={},
        task_desc={
            "environment": "ruabench",
            "endpoint": args.env_endpoint,
            "env_id": getattr(args, "env_id", 0),
            "evaluation_method": getattr(args, "evaluation_method", None),
        },
    )

    if getattr(args, "policy_mode", "tools") == "code":
        _configure_episode(args, config)
    return config


def _prepare_memory(args, config):
    # No implicit HF task-skill download or test-time memory carryover.
    config.prompt_vars["memory_dir"] = str(config.output_dir / "memory")
    _configure_episode(args, config)


def _robot_uses_bimanual_prompt(robot):
    if len(robot.get("robots") or robot.get("arms") or ()) > 1:
        return True
    return (
        robot.get("supports_gripper_width") is False
        or bool(robot.get("hand_joint_names"))
        or robot.get("end_effector_type") == "dexterous_hand"
        or any(
            "sharpa" in str(robot.get(key, "")).lower()
            for key in ("profile", "robot_profile", "robot_name", "robot_id")
        )
    )


def metadata_uses_bimanual(metadata):
    """Use the same strategy for a borrowed episode and direct toolkit callers."""
    return bool(metadata.get("tactile_feedback")) or any(
        _robot_uses_bimanual_prompt(robot)
        for robot in (metadata, metadata.get("robot") or {}, metadata.get("action_spec") or {})
    )


def _resolve_robot_config_path(robot_config: Path) -> Path:
    from ruabench.core.config import CONFIG_DIR

    return robot_config if robot_config.is_absolute() else CONFIG_DIR.parents[1] / robot_config


def _env_args_robot_override(args):
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--robot-config", type=Path)
    launch, _ = options.parse_known_args(shlex.split(getattr(args, "env_args", "") or ""))
    if launch.robot_config is None:
        return None
    from ruabench.core.config import CONFIG_DIR, merge, read_document

    return merge(
        read_document(CONFIG_DIR / "robot.yaml"),
        read_document(_resolve_robot_config_path(launch.robot_config)),
    )


def _owned_task_defaults(args):
    """Read only robot and simulation declarations, without resolving scene assets."""
    from ruabench.core.config import CONFIG_DIR, config_default_path, merge, read_document
    from ruabench.task.registry import task_config_path
    from ruabench.task.shared.configuration import read_task_layers

    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--variant")
    options.add_argument("--robot-config", type=Path)
    launch, _ = options.parse_known_args(shlex.split(getattr(args, "env_args", "") or ""))
    task = getattr(args, "task", None)
    source = getattr(args, "config", None)
    if source is None:
        source = task if str(task).endswith((".yaml", ".yml")) else task_config_path(task)
    task_id, selections, overrides = task, {}, {}
    for owner, layer in read_task_layers(Path(source).resolve(), variant=launch.variant):
        for name in ("robot", "simulation"):
            if name in layer.get("defaults", {}):
                selections[name] = config_default_path(name, layer["defaults"][name], owner)
        overrides = merge(overrides, layer.get("overrides", {}))
        task_id = layer.get("task_id", task_id)

    if launch.robot_config is not None:
        selections["robot"] = _resolve_robot_config_path(launch.robot_config)
    groups = {}
    for name in ("robot", "simulation"):
        base = CONFIG_DIR / f"{name}.yaml"
        config = read_document(base)
        if name in selections:
            config = merge(config, read_document(selections[name]))
        groups[name] = merge(config, overrides.get(name, {}))
    return task_id, groups


def _configure_episode(args, config):
    # RPent renders prompts before init_runtime and skips prepare_memory in code mode.
    requested_scale = getattr(args, "time_scale", None)
    requested_difficulty = _normalize_difficulty(getattr(args, "difficulty", None))
    owned_environment = {}
    if getattr(args, "env_endpoint", None):
        _, metadata = _connect(args.env_endpoint, getattr(args, "env_id", 0))
        mode = metadata.get("mode")
        requested = getattr(args, "timing_mode", None)
        if requested is not None and requested != mode:
            raise ValueError("requested timing mode does not match borrowed environment")
        config.task_desc.update(task_id=metadata.get("task_id"), seed=metadata.get("seed"))
    else:
        metadata = None
        if requested_difficulty in _DIFFICULTY_PRESETS:
            mode = _DIFFICULTY_PRESETS[requested_difficulty][0]
        elif requested_difficulty == "custom":
            mode = "realtime"
        else:
            mode = getattr(args, "timing_mode", None) or "realtime"
        layout_path = getattr(args, "layout", None)
        if layout_path is not None:
            layout = json.loads(layout_path.read_text(encoding="utf-8"))
            args._ruabench_layout_identity = layout["task_id"], layout["source_seed"]
            owned_environment = dict(layout["resolved"]["environment"])
            robot_override = _env_args_robot_override(args)
            if robot_override is not None:
                owned_environment["robot"] = robot_override
            config.task_desc.update(
                task_id=layout["task_id"],
                scene=layout["resolved"]["environment"]["scene"]["kind"],
                seed=layout["source_seed"],
                layout_id=layout["layout_id"],
            )
        else:
            task_id, owned_environment = _owned_task_defaults(args)
            args._ruabench_owned_identity = task_id, getattr(args, "seed", None) or 0
            config.task_desc.update(task_id=task_id, seed=args._ruabench_owned_identity[1])
            if getattr(args, "scene", None) is not None:
                config.task_desc["scene"] = args.scene
    if mode not in TIMING:
        raise ValueError("RUABench environment must report mode offline or realtime")
    if metadata is not None:
        effective_scale = _metadata_time_scale(metadata, mode)
        server_preset = (metadata.get("difficulty") or {}).get("preset")
        effective_preset = (
            _normalize_difficulty(server_preset)
            if isinstance(server_preset, str)
            else _infer_difficulty(mode, effective_scale)
        )
        if requested_difficulty == "custom":
            if mode != "realtime":
                raise ValueError("requested difficulty does not match borrowed environment")
        elif requested_difficulty is not None:
            preset_mode, preset_scale = _DIFFICULTY_PRESETS[requested_difficulty]
            if mode != preset_mode or (
                preset_scale is not None
                and (effective_scale is None or abs(effective_scale - preset_scale) > 1e-9)
            ):
                raise ValueError("requested difficulty does not match borrowed environment")
        if requested_scale is not None:
            if mode == "offline":
                if abs(requested_scale - 1.0) > 1e-12:
                    raise ValueError("--time-scale != 1.0 is only valid in realtime mode")
            elif effective_scale is None or abs(float(requested_scale) - effective_scale) > 1e-9:
                raise ValueError("requested time scale does not match borrowed environment")
    elif requested_difficulty in _DIFFICULTY_PRESETS:
        effective_scale = _DIFFICULTY_PRESETS[requested_difficulty][1]
        effective_preset = requested_difficulty
    elif requested_difficulty == "custom":
        effective_scale = float(requested_scale)
        effective_preset = "custom"
    elif mode == "offline":
        if requested_scale is not None and abs(requested_scale - 1.0) > 1e-12:
            raise ValueError("--time-scale != 1.0 is only valid in realtime mode")
        effective_scale = None
        effective_preset = "offline"
    else:
        effective_scale = 1.0 if requested_scale is None else float(requested_scale)
        effective_preset = _infer_difficulty(mode, effective_scale)
    tactile_enabled = bool(
        metadata.get("tactile_feedback", False)
        if metadata is not None
        else getattr(args, "tactile_feedback", False)
        or owned_environment.get("simulation", {}).get("tactile_feedback", False)
    )
    if metadata is not None and getattr(args, "tactile_feedback", False) and not tactile_enabled:
        raise ValueError("borrowed RUABench environment has tactile feedback disabled")
    config.prompt_vars["timing_mode"] = mode
    config.prompt_vars["tactile_feedback"] = tactile_enabled
    bimanual = (
        metadata_uses_bimanual(metadata)
        if metadata is not None
        else tactile_enabled or _robot_uses_bimanual_prompt(owned_environment.get("robot") or {})
    )
    config.prompt_vars["prompt_profile"] = "bimanual" if bimanual else "single"
    config.task_desc["timing_mode"] = mode
    config.task_desc["time_scale"] = effective_scale
    config.task_desc["difficulty"] = {
        "schema": "ruabench.difficulty.v1",
        "preset": effective_preset,
        "timing_mode": mode,
        "time_scale": effective_scale,
    }
    config.task_desc["tactile_feedback"] = tactile_enabled
    args._ruabench_prompt_mode = mode
    args._ruabench_tactile_feedback = tactile_enabled
    args._ruabench_time_scale = effective_scale
    args._ruabench_difficulty = effective_preset


def _connect(endpoint, env_id=0):
    rpc = make_rpc_client(endpoint)
    wait_for_ready(rpc, timeout_s=300)
    return rpc, rpc.call("env.get_env_meta", kwargs={"env_id": env_id}, timeout_s=900)


def _init_runtime(args, output_dir, dashboard_events, components):
    if components is not None:
        raise ValueError("RUABench Dashboard lifecycle is not supported yet")

    def validate(metadata):
        mode = getattr(args, "_ruabench_prompt_mode", None)
        if metadata.get("mode") != mode:
            raise ValueError("RUABench environment timing mode changed after prompt preparation")
        expected_tactile = getattr(args, "_ruabench_tactile_feedback", False)
        if bool(metadata.get("tactile_feedback", False)) != expected_tactile:
            raise ValueError("RUABench tactile feedback changed after prompt preparation")
        expected_scale = getattr(args, "_ruabench_time_scale", None if mode == "offline" else 1.0)
        actual_scale = _metadata_time_scale(metadata, mode)
        if (expected_scale is None) != (actual_scale is None) or (
            expected_scale is not None
            and actual_scale is not None
            and abs(expected_scale - actual_scale) > 1e-9
        ):
            raise ValueError("RUABench environment time scale changed after prompt preparation")
        if not getattr(args, "env_endpoint", None):
            expected = (
                getattr(args, "_ruabench_layout_identity", None)
                or getattr(args, "_ruabench_owned_identity", None)
                or (getattr(args, "task", None), getattr(args, "seed", None) or 0)
            )
            if (metadata.get("task_id"), metadata.get("seed")) != expected:
                raise ValueError(
                    "RUABench environment task or seed differs from launch configuration"
                )

    if not getattr(args, "env_endpoint", None):
        from robots.ruabench.environment.runtime import start_environment

        return start_environment(args, output_dir, dashboard_events, validate)
    rpc, metadata = _connect(args.env_endpoint, getattr(args, "env_id", 0))
    validate(metadata)
    return [], {"rpc": rpc, "metadata": metadata}


def get_toolkit(*, runtime_kwargs, dashboard_events, config):
    from robots.ruabench.environment.env_client import RUABenchEnvClient

    metadata = runtime_kwargs["metadata"]
    variables = config.prompt_vars
    bimanual = (
        (uses_bimanual_prompt(variables) or metadata_uses_bimanual(metadata))
        if "prompt_profile" in variables
        else metadata_uses_bimanual(metadata)
    )
    code = variables.get("policy_mode") == "code"
    if bimanual:
        from robots.ruabench.tools.toolkit_bimanual import BimanualPyRuaToolkit, BimanualToolkit

        toolkit_class = BimanualPyRuaToolkit if code else BimanualToolkit
    else:
        from robots.ruabench.tools.toolkit_single import SingleArmPyRuaToolkit, SingleArmToolkit

        toolkit_class = SingleArmPyRuaToolkit if code else SingleArmToolkit
    return toolkit_class(
        env=RUABenchEnvClient(runtime_kwargs["rpc"], metadata),
        dashboard_events=dashboard_events,
        memory=MemoryManager(
            root=config.prompt_vars.get("memory_dir", str(config.output_dir / "memory"))
        ),
        output_dir=config.output_dir,
    )


def _finalize_run(context):
    record = asdict(context)
    record["output_dir"] = str(context.output_dir)
    reports = sorted(Path(context.output_dir).glob("trajectories/*/codex-compat.json"))
    if reports:
        # Retain the official importer's original diagnostic alongside the repair.
        record["stats"] = {
            **record["stats"],
            "ruabench_codex_compat": [json.loads(path.read_text()) for path in reports],
        }
    metrics_path = write_controller_metrics(context)
    if metrics_path is not None:
        status = json.loads(metrics_path.read_text())["status"]
        record["environment_success"] = (
            status == "success" if status in {"success", "failure"} else None
        )
    elif context.task_desc.get("endpoint") and context.environment_metrics.get("episode_id"):
        record["environment_success"] = None
    return write_json_atomic(context.output_dir / "ruabench-result.json", record)
