"""Run frequencies, wall-clock validity rules, and episode configuration resolution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property
from math import isfinite
from pathlib import Path
from random import Random

import numpy as np
import yaml
from omegaconf import DictConfig, ListConfig, OmegaConf

from ruabench.core import config as core_config
from ruabench.core.config import get_task_declarations, get_task_registry, sample_lighting
from ruabench.env.world import IsaacWorld

_registry = get_task_registry()
TASK_IDS = _registry.TASK_IDS
create_task = _registry.create_task
resolve_task_id = _registry.resolve_task_id
runtime_task_config = _registry.runtime_task_config
task_config_path = _registry.task_config_path
declarations = get_task_declarations()

CONFIG_GROUPS = core_config.CONFIG_GROUPS
CONFIG_DEFAULTS = core_config.CONFIG_DEFAULTS
CONFIG_DIR = core_config.CONFIG_DIR
GROUP_DEFAULT_FILES = core_config.GROUP_DEFAULT_FILES
group_default_path = core_config.group_default_path
PATH_FIELDS = core_config.PATH_FIELDS


class RunMode(StrEnum):
    OFFLINE = "offline"
    REALTIME = "realtime"


def offline_vla(mode, factory):
    """Only the native GR00T worker opts into synchronous offline chunks."""
    return mode == RunMode.OFFLINE and factory in {
        "policy.gr00t.client:create",
        "policy.vla.gr00t.single_arm:build_policy",
        "policy.vla.gr00t.single_arm:create",
    }


def validate_vla_mode(mode, factory, *, camera_enabled):
    # All factories use the shared interactive lifecycle in owner run().
    if mode not in (RunMode.REALTIME, RunMode.OFFLINE):
        raise ValueError("VLA requires offline or realtime mode")
    if not camera_enabled:
        raise ValueError("VLA requires an enabled camera")


@dataclass(frozen=True)
class RunConfig:
    physics_hz: int = 200
    control_hz: int = 20
    camera_hz: int = 20
    max_lag_s: float = 0.25
    max_sim_time_s: float = 30.0
    mode: RunMode = RunMode.OFFLINE
    time_scale: float = 1.0
    difficulty: str | None = None
    max_env_steps: int | None = None
    finish_expert_after_success: bool = False
    initial_settle_s: float = 1.0
    realtime_overrun_grace_s: float = 0.25

    def __post_init__(self) -> None:
        if not isinstance(self.finish_expert_after_success, (bool, np.bool_)):
            raise ValueError("finish_expert_after_success must be boolean")
        if (
            isinstance(self.physics_hz, (bool, np.bool_))
            or not isinstance(self.physics_hz, (int, np.integer))
            or self.physics_hz <= 0
        ):
            raise ValueError("physics_hz must be a positive integer")
        from ruabench.core.clock import difficulty_metadata, validate_time_scale
        from ruabench.env.simulation import settling_steps

        scale = validate_time_scale(self.time_scale, mode=str(self.mode))
        object.__setattr__(self, "time_scale", scale)
        if self.difficulty is not None:
            meta = difficulty_metadata(
                mode=str(self.mode), time_scale=scale, preset=self.difficulty
            )
            object.__setattr__(self, "difficulty", meta["preset"])
        settling_steps(self.initial_settle_s, self.physics_dt)
        steps = self.max_env_steps
        if steps is None:
            steps = round(self.max_sim_time_s * self.physics_hz)
        if (
            isinstance(steps, (bool, np.bool_))
            or not isinstance(steps, (int, np.integer))
            or steps < 1
        ):
            raise ValueError("max_env_steps must be a positive integer")
        object.__setattr__(self, "max_env_steps", steps)
        object.__setattr__(self, "max_sim_time_s", steps / self.physics_hz)
        if min(self.physics_hz, self.control_hz, self.camera_hz) <= 0:
            raise ValueError("frequencies must be positive")
        if self.physics_hz % self.control_hz or self.physics_hz % self.camera_hz:
            raise ValueError("control and camera frequencies must divide physics_hz")
        if not isfinite(self.realtime_overrun_grace_s) or self.realtime_overrun_grace_s < 0:
            raise ValueError("realtime_overrun_grace_s must be nonnegative and finite")
        if self.max_lag_s <= 0 or self.max_sim_time_s <= 0:
            raise ValueError("time limits must be positive")

    @property
    def physics_dt(self) -> float:
        return 1.0 / self.physics_hz

    @property
    def control_steps(self) -> int:
        return self.physics_hz // self.control_hz

    @property
    def camera_steps(self) -> int:
        return self.physics_hz // self.camera_hz

    @classmethod
    def from_config(cls, config, world) -> RunConfig:
        return cls(
            physics_hz=world.simulation.physics_hz,
            initial_settle_s=world.simulation.get("initial_settle_s", 1.0),
            camera_hz=world.camera.frequency_hz,
            control_hz=config.control_hz,
            max_lag_s=config.max_lag_s,
            realtime_overrun_grace_s=config.get("realtime_overrun_grace_s", 0.25),
            max_sim_time_s=config.max_sim_time_s,
            max_env_steps=config.get("max_env_steps"),
            mode=RunMode(config.mode),
            time_scale=config.get("time_scale", 1.0),
            difficulty=config.get("difficulty"),
            finish_expert_after_success=config.get("finish_expert_after_success", False),
        )


def resolve_step_budget(layers, physics_hz):
    """Last explicit budget wins; seconds remain accepted for older configs."""
    steps = None
    if (
        isinstance(physics_hz, (bool, np.bool_))
        or not isinstance(physics_hz, (int, np.integer))
        or physics_hz <= 0
    ):
        raise ValueError("physics_hz must be a positive integer")
    for layer in layers:
        count, seconds = layer.get("max_env_steps"), layer.get("max_sim_time_s")
        if count is not None:
            if (
                isinstance(count, (bool, np.bool_))
                or not isinstance(count, (int, np.integer))
                or count <= 0
            ):
                raise ValueError("max_env_steps must be a positive integer")
            if seconds is not None and (
                isinstance(seconds, (bool, np.bool_))
                or not isinstance(seconds, (int, float, np.integer, np.floating))
                or not isfinite(seconds)
                or abs(seconds * physics_hz - count) > 1e-6
            ):
                raise ValueError("conflicting max_env_steps and max_sim_time_s")
            steps = count
        elif seconds is not None:
            if (
                isinstance(seconds, (bool, np.bool_))
                or not isinstance(seconds, (int, float, np.integer, np.floating))
                or not isfinite(seconds)
                or seconds <= 0
            ):
                raise ValueError("max_sim_time_s must be positive and finite")
            steps = round(seconds * physics_hz)
    if steps is None or steps < 1:
        raise ValueError("episode budget must cover at least one environment step")
    return steps


@dataclass(frozen=True)
class EpisodeConfig:
    run: DictConfig
    environment: DictConfig
    task: DictConfig
    policy: DictConfig
    source: Path | None = None
    task_id: str = "C-TR-01"
    expert: dict = field(default_factory=lambda: {"type": "pick_place"})
    config_sources: tuple[dict, ...] = ()

    task_groups: dict = field(kw_only=True)
    environments: tuple[EpisodeConfig, ...] = field(default=(), kw_only=True)

    resolution_args: dict | None = field(default=None, kw_only=True, repr=False, compare=False)
    save_layout: bool = field(default=False, kw_only=True)
    save_replay: bool = field(default=False, kw_only=True)
    replay_controller: str = field(default="expert", kw_only=True)
    layout: dict | None = field(default=None, kw_only=True, repr=False, compare=False)
    layout_source: bytes | None = field(default=None, kw_only=True, repr=False, compare=False)

    @cached_property
    def runtime_task(self):
        """Share the prepared immutable settings across task instances for this episode config."""
        return runtime_task_config(self.task)

    def resample(self, seed):
        """Resolve a new episode through the same asset, appearance and expert selection path."""
        if self.resolution_args is None:
            return self
        sampled = _resolve_episode(
            self.resolution_args,
            parallel=True,
            episode_seed=seed,
            background_seed=self.environment.rendering.background.seed,
            background_texture=self.environment.rendering.background.texture,
        )
        run = OmegaConf.merge(self.run, {"seed": seed, "seeds": [seed], "num_envs": 1})
        OmegaConf.set_struct(run, True)
        OmegaConf.set_readonly(run, True)
        return replace(sampled, run=run)

    def as_dict(self) -> dict:
        data = {
            "run": OmegaConf.to_container(self.run, resolve=True),
            "environment": OmegaConf.to_container(self.environment, resolve=True),
            "task": {"id": self.task_id, **self.task_groups},
            "policy": OmegaConf.to_container(self.policy, resolve=True),
            "expert": self.expert,
            "config_sources": self.config_sources,
        }
        data["environment"].pop("output_dir")
        if self.layout is not None:
            data["layout_id"] = self.layout["layout_id"]
            data["physics_profile"] = "frozen"
        if self.environments:
            data["environments"] = [config.as_dict() for config in self.environments]
        return json.loads(json.dumps(data, default=str, allow_nan=False))

    def write(self, path: Path) -> None:
        path.write_text(
            yaml.safe_dump(self.as_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8"
        )


def prepare_paths(data, group, owner, sources=None):
    return declarations.prepare_paths(
        data, group, owner, sources, prepare_layer=prepare_task_layer, path_fields=PATH_FIELDS
    )


def prepare_task_layer(values, owner, sources=None):
    return core_config.prepare_task_layer(values, owner, sources, prepare_paths=prepare_paths)


def load_task_definition(path: Path, sources: list | None = None, variant=None) -> dict:
    return core_config.load_task_definition(
        path, sources, variant, prepare_layer=prepare_task_layer
    )


def _cli_overrides(args, *, physics_hz):
    from ruabench.core.clock import resolve_difficulty_settings
    from ruabench.runner import arguments

    return arguments.cli_overrides(
        args, physics_hz=physics_hz, resolve_difficulty=resolve_difficulty_settings
    )


def _check_inputs(objects):
    from ruabench.core.clock import difficulty_metadata, validate_time_scale
    from ruabench.env.camera import CameraUtils
    from ruabench.runner.evaluation.metrics.usage import resolve_method_kind

    core_config.check_inputs(
        objects,
        resolve_method_kind=resolve_method_kind,
        validate_render_phase=CameraUtils.validate_render_phase,
        validate_time_scale=validate_time_scale,
        difficulty_metadata=difficulty_metadata,
    )


def resolve_episode(
    args: dict | str, *, parallel: bool = False, interactive: bool = False, **overrides
) -> EpisodeConfig:
    args = {**({"task": args} if isinstance(args, str) else args), **overrides}
    save_replay = args.get("save_replay", False)
    if save_replay and args.get("save_layout"):
        raise ValueError("--save-replay cannot be combined with --save-layout")
    if save_replay and args.get("hdf5") is False:
        raise ValueError("--save-replay requires a single environment and HDF5")
    if "layout" in args:
        config = _resolve_layout(args, parallel=parallel)
    else:
        config = _resolve_episode(args, parallel=parallel)
    if save_replay:
        controller = config.policy.kind
        if interactive and controller == "none":
            controller = "agent"
        if config.run.num_envs != 1 or config.run.mode not in {"offline", "realtime"}:
            raise ValueError("--save-replay requires one offline or realtime environment")
        if config.run.mode == "realtime" and args.get("hdf5") is True:
            raise ValueError(
                "--mode realtime --save-replay records a lightweight control trace without "
                "synchronous --hdf5 image capture; use `ruabench replay --export-hdf5` after the run"
            )
        if controller not in {"expert", "vla", "agent"}:
            raise ValueError("--save-replay requires an expert, VLA, or interactive agent")
        import importlib.util

        from ruabench.env.robot.profiles import get_robot_profile

        has_named_arm_hdf5 = (
            importlib.util.find_spec("ruabench.runner.recording.hdf5_named_arms") is not None
        )
        multi_arm = bool(config.environment.robot.get("robots"))
        profile = get_robot_profile(config.environment.robot.get("profile", "panda"))
        supports_sync_hdf5 = (
            not multi_arm and profile.supports_gripper_width
        ) or has_named_arm_hdf5
        if config.run.mode == "offline" and not supports_sync_hdf5 and args.get("hdf5") is True:
            raise ValueError(
                "synchronous --hdf5 offline capture is not supported for this robot profile; "
                "omit --hdf5 to record a lightweight replay_trace.hdf5"
            )
        camera = config.environment.camera
        has_camera_views = camera.enabled and camera.wrist.enabled
        explicit_hdf5 = args.get("hdf5") is True or getattr(config.run, "record_hdf5", False)
        if config.run.mode == "offline" and explicit_hdf5 and not has_camera_views:
            raise ValueError(
                "synchronous --hdf5 with --save-replay requires both camera views enabled"
            )
        record_hdf5 = config.run.mode == "offline" and supports_sync_hdf5 and has_camera_views
        run = OmegaConf.merge(config.run, {"record_hdf5": record_hdf5})
        OmegaConf.set_struct(run, True)
        OmegaConf.set_readonly(run, True)
        config = replace(config, run=run, save_replay=True, replay_controller=controller)
    if "layout" in args:
        return config
    if args.get("save_layout"):
        if parallel or config.run.num_envs != 1 or config.policy.kind != "expert":
            raise ValueError("--save-layout requires one environment with the expert")
        return replace(config, save_layout=True)
    if config.run.num_envs == 1:
        return config
    first_run = OmegaConf.create(OmegaConf.to_container(config.run, resolve=True))
    first_run.num_envs, first_run.seeds = 1, [config.run.seed]
    OmegaConf.set_struct(first_run, True)
    OmegaConf.set_readonly(first_run, True)
    environments = (replace(config, run=first_run),) + tuple(
        _resolve_episode(
            args,
            parallel=True,
            episode_seed=seed,
            background_texture=config.environment.rendering.background.texture,
            background_seed=config.run.seed,
        )
        for seed in config.run.seeds[1:]
    )
    return replace(config, environments=environments)


def _validate_policy(policy, run, env):
    if policy.kind not in {"expert", "none", "vla"} or policy.delay_s < 0:
        raise ValueError("policy requires expert/none/vla and nonnegative delay_s")
    if policy.kind == "vla":
        factory = policy.factory
        if (
            not isinstance(factory, str)
            or len(factory.split(":")) != 2
            or not all(
                part and all(word.isidentifier() for word in part.split("."))
                for part in factory.split(":")
            )
        ):
            raise ValueError("VLA factory must be module:function")
        validate_vla_mode(run.mode, factory, camera_enabled=env.camera.enabled)
    elif policy.factory is not None:
        raise ValueError("policy.factory is only used by kind: vla")
    if policy.delay_s:
        raise ValueError("policy.delay_s must be zero; the legacy process-policy entry was removed")


def _resolve_layout(args, *, parallel):
    from ruabench.runner.evaluation.metrics.usage import resolve_method_kind
    from ruabench.runner.recording.eval_layout import LayoutMismatch, read, write_differences

    evaluation_options = ("evaluation_method", "evaluation_method_kind", "evaluation_checkpoint")
    allowed = {
        *evaluation_options,
        "layout",
        "task",
        "check_config",
        "resolve_only",
        "output",
        "mode",
        "time_scale",
        "difficulty",
        "control_hz",
        "expert",
        "policy_factory",
        "planner_python",
        "planner_cache",
        "gpu_id",
        "save_replay",
        "hdf5",
        "expert_position_only",
        "robot_config",
        "camera_config",
        "tactile_feedback",
        "depth",
    }
    if parallel or set(args) - allowed:
        flags = ", ".join("--" + name.replace("_", "-") for name in sorted(set(args) - allowed))
        raise ValueError(
            f"--layout requires a single frozen environment; incompatible options: {flags}"
        )
    path = Path(args["layout"]).resolve()
    try:
        loaded = read(path, include_source=args.get("save_replay", False))
        layout, layout_source = loaded if args.get("save_replay") else (loaded, None)
    except LayoutMismatch as error:
        if not args.get("check_config") and not args.get("resolve_only"):
            default = Path.cwd() / "outputs" / (error.layout_id or f"{path.stem}-rejected")
            output = Path(args.get("output", default)).resolve()
            if not output.exists() or (output.is_dir() and not any(output.iterdir())):
                write_differences(output, error.differences)
        raise
    task_id = layout["task_id"]
    if "task" in args and resolve_task_id(args["task"]) != task_id:
        raise ValueError(f"--layout belongs to {task_id}")
    saved = layout["resolved"]
    env = OmegaConf.create(saved["environment"])
    run = OmegaConf.create(saved["run"])
    if run.num_envs != 1 or run.seed != layout["source_seed"] or list(run.seeds) != [run.seed]:
        raise ValueError("layout has an inconsistent environment count or source seed")
    output = Path(args.get("output", Path.cwd() / "outputs" / layout["layout_id"])).resolve()
    run.output = env.output_dir = str(output)
    run.record_hdf5 = args.get("hdf5", False)
    for option in evaluation_options:
        run[option] = args.get(option)
    overrides = _cli_overrides(args, physics_hz=env.simulation.physics_hz)
    if {"difficulty", "mode", "time_scale"} & set(args):
        from ruabench.core.clock import resolve_difficulty_layers

        base_runtime = {
            "mode": run.get("mode", "offline"),
            "time_scale": run.get("time_scale", 1.0),
            "difficulty": run.get("difficulty"),
        }
        cli_runtime = {
            key: overrides["runtime"][key]
            for key in ("difficulty", "mode", "time_scale")
            if key in overrides["runtime"]
        }
        resolved_mode, resolved_scale, resolved_preset = resolve_difficulty_layers(
            [base_runtime, cli_runtime]
        )
        run.mode = resolved_mode
        run.time_scale = resolved_scale
        run.difficulty = resolved_preset
    if "control_hz" in args:
        run.control_hz = args["control_hz"]
        eval_hz = env.simulation.get("eval_hz")
        if (
            not isinstance(eval_hz, (bool, np.bool_))
            and isinstance(eval_hz, (int, np.integer))
            and not isinstance(run.control_hz, (bool, np.bool_))
            and isinstance(run.control_hz, (int, np.integer))
            and run.control_hz > 0
            and env.simulation.physics_hz % run.control_hz == 0
            and (eval_hz % run.control_hz != 0 or env.simulation.physics_hz % eval_hz != 0)
        ):
            env.simulation.eval_hz = next(
                (
                    hz
                    for hz in range(run.control_hz, env.simulation.physics_hz + 1, run.control_hz)
                    if env.simulation.physics_hz % hz == 0 and hz >= eval_hz
                ),
                run.control_hz,
            )
    if "expert_position_only" in args:
        run.expert_position_only = args["expert_position_only"]
    if "tactile_feedback" in args:
        env.simulation.tactile_feedback = bool(args["tactile_feedback"])
    if "depth" in args:
        env.camera.depth = bool(args["depth"])
    robot_overrides = prepare_paths(overrides["robot"], "robot", Path.cwd() / "cli")
    cross_embodiment = False
    if args.get("robot_config") is not None:
        from ruabench.core.config import read_document
        from ruabench.env.robot.profiles import get_robot_profile

        sources = []
        default_robot_path = (CONFIG_DIR / "robots/panda/single.yaml").resolve()
        chosen_robot_path = Path(args["robot_config"]).resolve()
        base_robot = prepare_paths(OmegaConf.load(default_robot_path), "robot", default_robot_path)
        chosen_robot = prepare_paths(OmegaConf.load(chosen_robot_path), "robot", chosen_robot_path)
        merged_robot = OmegaConf.merge(base_robot, chosen_robot)
        if merged_robot.get("motion") is not None:
            motion_defaults = read_document(CONFIG_DIR / "curobo.yaml", sources)
            merged_robot.motion = OmegaConf.merge(motion_defaults, merged_robot.motion)
        env.robot = OmegaConf.merge(merged_robot, robot_overrides)
        profile = get_robot_profile(env.robot.get("profile", "panda"))
        planner_model = env.robot.get("planner_model", profile.planner_model)
        if "gpu_id" in args and planner_model is not None and env.robot.get("motion") is not None:
            env.robot.motion.device = (
                f"cuda:{overrides['rendering'].get('gpu_id', env.rendering.gpu_id)}"
            )
        cam_cfg_path = args.get("camera_config") or env.robot.get("camera_config")
        if cam_cfg_path:
            cam_path = Path(cam_cfg_path).resolve()
            env.camera = OmegaConf.merge(
                env.camera, prepare_paths(OmegaConf.load(cam_path), "camera", cam_path)
            )
        OmegaConf.resolve(env.robot)
        OmegaConf.resolve(env.camera)
        cross_embodiment = env.robot.get("profile", "panda") != saved["environment"]["robot"].get(
            "profile", "panda"
        )
    else:
        env.robot = OmegaConf.merge(env.robot, robot_overrides)
        if args.get("camera_config") is not None:
            cam_path = Path(args["camera_config"]).resolve()
            env.camera = OmegaConf.merge(
                env.camera, prepare_paths(OmegaConf.load(cam_path), "camera", cam_path)
            )
    env.rendering = OmegaConf.merge(env.rendering, overrides["rendering"])
    policy = OmegaConf.create(
        {"kind": "expert", "factory": None, "delay_s": 0, **overrides["policy"]}
    )
    if args.get("robot_config") is not None:
        from ruabench.env.robot.profiles import get_robot_profile

        profile = get_robot_profile(env.robot.get("profile", "panda"))
        if policy.kind == "expert" and not profile.supports_task_expert:
            if args.get("expert") is True:
                raise ValueError(f"{profile.name} has no task expert; use external joint control")
            policy.kind = "none"
    if policy.kind == "vla" and not args.get("planner_python"):
        if env.robot.get("motion") is not None:
            env.robot.motion.device = None
        for arm in env.robot.get("robots") or ():
            if arm.get("motion") is not None:
                arm.motion.device = None
    run.finish_expert_after_success = bool(
        run.finish_expert_after_success and policy.kind == "expert"
    )
    _validate_policy(policy, run, env)
    resolve_method_kind(run.evaluation_method_kind, factory=policy.factory)
    runtime_task_payload = dict(layout["runtime_task"])
    if cross_embodiment:
        from ruabench.env import robot as robot_mod

        non_robot_entities = [
            e for e in runtime_task_payload.get("entities", []) if e.get("role") != "robot"
        ]
        runtime_task_payload["entities"] = [
            robot_mod.RobotManager.entity_config(env.robot),
            *non_robot_entities,
        ]
        layout = {**layout, "_cross_embodiment": True}
    task_config = OmegaConf.create(runtime_task_payload)
    create_task(task_id, task_config).validate_config()
    IsaacWorld.validate_config(env, run, task_config)
    for config in (env, run, policy, task_config):
        OmegaConf.set_struct(config, True)
        OmegaConf.set_readonly(config, True)
    groups = {key: value for key, value in saved["task"].items() if key != "id"}
    return EpisodeConfig(
        run,
        env,
        task_config,
        policy,
        task_config_path(task_id),
        task_id,
        saved["expert"],
        tuple(saved["config_sources"]),
        task_groups=groups,
        layout=layout,
        layout_source=layout_source,
    )


def _apply_robot_profile(objects, args, sources):
    """Select embodiment capabilities without changing task configuration."""
    from ruabench.core.config import read_document
    from ruabench.env.robot.profiles import get_robot_profile

    profile = get_robot_profile(objects.robot.get("profile", "panda"))
    if not (objects.robot.get("usd_path") or objects.robot.get("panda_usd")):
        raise ValueError("robot configuration requires usd_path")
    if objects.policy.kind == "expert" and not profile.supports_task_expert:
        if args.get("expert") is True:
            raise ValueError(f"{profile.name} has no task expert; use external joint control")
        objects.policy.kind = "none"
    camera_path = objects.robot.get("camera_config")
    if camera_path and not args.get("camera_config"):
        objects.camera = OmegaConf.merge(objects.camera, read_document(camera_path, sources))
    return profile


def _resolve_episode(
    args: dict, *, parallel=False, episode_seed=None, background_seed=None, background_texture=None
) -> EpisodeConfig:
    from ruabench.core.config import keys, read_document
    from ruabench.env import robot
    from ruabench.env.camera import CameraUtils
    from ruabench.env.scene.assets import expand_entity
    from ruabench.env.scene.scene_manager import resolve_scene_assets
    from ruabench.experts.sequence import validate_recipe

    load_group = core_config.group_loader()

    args = dict(args)
    if {"num_envs", "seeds"}.intersection(args):
        raise ValueError("Configure runtime.num_envs and runtime.seeds in YAML")
    if "task_config" in args:
        raise ValueError("--task-config was removed; use task YAML")
    if "task" in args and str(args["task"]).endswith((".yaml", ".yml")):
        if "config" in args:
            raise ValueError("Use either --task YAML or --config, not both")
        args["config"] = args.pop("task")
    if "task" in args:
        args["task"] = resolve_task_id(args["task"])
    if "config" not in args and "task" not in args:
        raise ValueError("Specify --task or --config")
    source = Path(args["config"]).resolve() if "config" in args else task_config_path(args["task"])
    source, selected_variant = core_config.task_source(source, args.get("variant"))
    sources = []
    definition = load_task_definition(source, sources, selected_variant)

    def selection_seed():
        runtime_path = args.get("runtime_config") or definition.get("defaults", {}).get(
            "runtime", CONFIG_DIR / "runtime.yaml"
        )
        settings = OmegaConf.merge(
            load_group(CONFIG_DIR / "runtime.yaml"),
            load_group(runtime_path),
            definition.get("overrides", {}).get("runtime", {}),
            ({"seed": args["seed"]} if "seed" in args else {}),
        )
        if episode_seed is not None:
            return episode_seed
        return settings.seeds[0] if settings.seeds else settings.seed

    rng = Random(selection_seed())
    choices = definition.get("randomization", {}).pop("asset_variants", None)
    if choices and args.get("variant") is None:
        variant = rng.choice(choices)
        sources.clear()
        definition = load_task_definition(source, sources, variant)
        definition.get("randomization", {}).pop("asset_variants", None)

    selection = None
    if definition.get("asset_pool") is not None or args.get("asset_combination") is not None:
        definition, selection = declarations.select_combination(
            definition,
            selection_seed(),
            sources,
            args.get("asset_combination"),
            rng=rng,
            prepare_layer=prepare_task_layer,
        )
    placement = None
    if args.get("device_config") is not None or "device_group" in args:
        _, placements = core_config.device_placements(
            args.get("device_config"), expert=False, sources=sources
        )
        group = args.get("device_group", 0)
        if (
            isinstance(group, (bool, np.bool_))
            or not isinstance(group, (int, np.integer))
            or not 0 <= group < len(placements)
        ):
            raise ValueError("device group is outside configured placements")
        placement = placements[group]
    selected = definition.get("defaults", {})
    keys(selected, set(), set(CONFIG_DEFAULTS), context="config selections")
    task_id, expert_data = definition["task_id"], definition["expert"]
    objects = {}
    rendering_pool_overrides = []
    cli = _cli_overrides({k: v for k, v in args.items() if k != "steps"}, physics_hz=None)
    runtime_defaults = (CONFIG_DIR / "runtime.yaml").resolve()
    runtime_chosen = (
        Path(args["runtime_config"]).resolve()
        if args.get("runtime_config") is not None
        else (Path(selected["runtime"]).resolve() if "runtime" in selected else runtime_defaults)
    )
    effective_mode = OmegaConf.merge(
        load_group(runtime_defaults),
        load_group(runtime_chosen),
        definition.get("overrides", {}).get("runtime", {}),
        cli.get("runtime", {}),
    ).mode
    eval_hz_explicit = "eval_hz" in definition.get("overrides", {}).get(
        "simulation", {}
    ) or "eval_hz" in cli.get("simulation", {})
    for name in CONFIG_GROUPS:
        base_paths = core_config.group_paths(
            name, selected, args, config_dir=CONFIG_DIR, mode=effective_mode
        )
        layers = core_config.load_group_layers(
            name, base_paths, sources, load=load_group, prepare_paths=prepare_paths
        )
        if name == "simulation" and len(layers) > 1 and "eval_hz" in layers[-1]:
            eval_hz_explicit = True
        values = definition.get("overrides", {}).get(name, {})
        if name == "rendering":
            render_fields = set(layers[0].settings)
            rendering_pool_overrides = [
                layer.get("appearance", {}) for layer in (*layers[1:], values, cli.get(name, {}))
            ]
        for nested in ("physx", "settings"):
            if nested in values and values[nested] is None:
                values = {k: v for k, v in values.items() if k != nested}
        if name == "runtime":
            merged = OmegaConf.merge(*layers, values, cli.get(name, {}))
            if (
                isinstance(merged.num_envs, (bool, np.bool_))
                or not isinstance(merged.num_envs, (int, np.integer))
                or merged.num_envs < 1
            ):
                raise ValueError("runtime.num_envs must be a positive integer")
            if parallel or merged.num_envs > 1:
                layers[0].parallel_physics_threads = (
                    8 if objects["simulation"].device == "cpu" else 2
                )
        objects[name] = OmegaConf.merge(
            *layers, values, prepare_paths(cli.get(name, {}), name, Path.cwd() / "cli.yaml")
        )
        if name == "runtime":
            from ruabench.core.clock import resolve_difficulty_layers

            runtime_layers = [*layers, values, cli.get(name, {})]
            steps = resolve_step_budget(runtime_layers, objects["simulation"].physics_hz)
            objects[name].max_env_steps = steps
            objects[name].max_sim_time_s = steps / objects["simulation"].physics_hz
            resolved_mode, resolved_scale, resolved_preset = resolve_difficulty_layers(
                runtime_layers
            )
            objects[name].mode = resolved_mode
            objects[name].time_scale = resolved_scale
            objects[name].difficulty = resolved_preset
        if name == "simulation":
            if placement is not None:
                gpu = placement["physics_gpu"]
                objects[name].device = "cpu" if gpu is None else f"cuda:{gpu}"
            cli = _cli_overrides(args, physics_hz=objects[name].physics_hz)
        if name == "rendering":
            if placement is not None:
                objects[name].gpu_id = placement["render_gpu"]
                if "render_pool" in placement:
                    objects[name].render_pool = placement["render_pool"]
    for config in objects.values():
        OmegaConf.resolve(config)
    eval_hz = objects["simulation"].get("eval_hz")
    physics_hz = objects["simulation"].physics_hz
    control_hz = objects["runtime"].control_hz
    if (
        not eval_hz_explicit
        and not isinstance(eval_hz, (bool, np.bool_))
        and isinstance(eval_hz, (int, np.integer))
        and not isinstance(physics_hz, (bool, np.bool_))
        and isinstance(physics_hz, (int, np.integer))
        and not isinstance(control_hz, (bool, np.bool_))
        and isinstance(control_hz, (int, np.integer))
        and control_hz > 0
        and physics_hz % control_hz == 0
        and (eval_hz % control_hz != 0 or physics_hz % eval_hz != 0)
    ):
        objects["simulation"].eval_hz = next(
            (
                hz
                for hz in range(control_hz, physics_hz + 1, control_hz)
                if physics_hz % hz == 0 and hz >= eval_hz
            ),
            control_hz,
        )
    objects = OmegaConf.create(objects)
    from ruabench.env.simulation import SimulationSettings

    SimulationSettings.solver_batch_size(objects)
    profile = _apply_robot_profile(objects, args, sources)
    if objects.robot.get("motion") is not None:
        path = CONFIG_DIR / "curobo.yaml"
        motion_defaults = read_document(path, sources)
        objects.robot.motion = OmegaConf.merge(motion_defaults, objects.robot.motion)
    if objects.robot.get("motion") is None:
        raise ValueError(
            "robot.motion is required; legacy control snapshots must be migrated to cuRobo"
        )
    if "osc_hz" in objects.robot:
        raise ValueError("osc_hz has been removed; use joint_control_hz")
    if objects.robot.motion.device is None:
        if args.get("enable_planner"):
            objects.robot.motion.device = motion_defaults["device"]
        elif profile.planner_model is None:
            # Preserve the direct-control profile when only a render GPU is selected.
            objects.robot.planner_model = None
    planner_model = objects.robot.get("planner_model", profile.planner_model)
    if "gpu_id" in args and planner_model is not None:
        objects.robot.motion.device = f"cuda:{objects.rendering.gpu_id}"
    if placement is not None:
        model_gpu = placement["model_gpu"]
        if objects.policy.kind == "expert" and model_gpu is None:
            raise ValueError("devices.model requires a GPU when the expert is enabled")
        objects.robot.motion.device = (
            f"cuda:{model_gpu}" if model_gpu is not None and planner_model is not None else None
        )
    if objects.robot.motion.device is not None and planner_model is None:
        raise ValueError(
            "planning requires a robot planner_model; configure one or use direct joint control"
        )
    from ruabench.env.planner.curobo import validate_motion_config

    validate_motion_config(
        OmegaConf.to_container(objects.robot.motion, resolve=True),
        require_device=objects.policy.kind == "expert",
    )
    if episode_seed is not None:
        objects.runtime.seed = episode_seed
        objects.runtime.seeds = [episode_seed]
        objects.runtime.num_envs = 1
    count, seed = objects.runtime.num_envs, objects.runtime.seed
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("runtime.seed must be a nonnegative integer")
    if objects.runtime.seeds is None:
        objects.runtime.seeds = list(range(seed, seed + count))
    elif "seed" in args and episode_seed is None:
        raise ValueError("--seed cannot override an explicit runtime.seeds list; edit the YAML")
    seeds = objects.runtime.seeds
    if (
        not isinstance(seeds, (list, ListConfig))
        or len(seeds) != count
        or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < 0
            for value in seeds
        )
    ):
        raise ValueError("runtime.seeds must contain one nonnegative integer per environment")
    objects.runtime.seed = seeds[0]
    objects.rendering.appearance.seed = seeds[0]
    objects.rendering.background.seed = seeds[0] if background_seed is None else background_seed
    if args.get("hdr") is not None:
        objects.rendering.background.random = False
        objects.rendering.background.texture = objects.rendering.hdr
    _check_inputs(objects)
    unknown = set(objects.rendering.settings) - render_fields
    if unknown:
        raise ValueError(f"Unknown render options: {sorted(unknown)}")
    light_scales = sample_lighting(
        definition.get("lighting"),
        objects.runtime.seed,
        len(objects.rendering.fill_lights),
        rng=rng,
    )
    if light_scales is not None:
        objects.rendering.light_scales = light_scales
    from ruabench.env.scene.scene_manager import sample_appearance, sample_background

    objects.scene = resolve_scene_assets(objects.scene, sources=sources)
    room = objects.scene.get("room") or {}
    scene_pools = objects.rendering.appearance.pop("scene_pools", {})
    pools = OmegaConf.merge(
        objects.rendering.appearance.get("pools") or {},
        scene_pools.get(objects.scene.kind, room.get("appearance_pools", {})),
    )
    for appearance in rendering_pool_overrides:
        if "pools" in appearance:
            value = appearance["pools"]
            pools = None if value is None else OmegaConf.merge(pools or {}, value)
    objects.rendering.appearance.pools = pools
    objects.rendering.appearance.selection = sample_appearance(
        objects.rendering.appearance, seeds[0], rng=rng
    )
    if background_texture is None:
        background_texture = sample_background(
            objects.rendering, rng=Random(objects.rendering.background.seed)
        )["texture"]
    objects.rendering.background.texture = background_texture
    if objects.scene.get("room"):
        appearance = objects.rendering.appearance
        targets = room.get("appearance_targets")
        if targets is None:
            from ruabench.env.scene.scene_manager import load_material_candidates

            _, catalog = load_material_candidates(appearance)
            targets = {role: catalog["targets"][role] for role in ("wall", "floor")}
        appearance.targets = {
            **appearance.get("targets", {}),
            **{
                role: ["/RoomBackground/Asset/" + path.lstrip("/") for path in paths]
                for role, paths in targets.items()
            },
        }
        appearance.wall_projection = room.get("appearance_wall_projection")
    camera = objects.camera
    if camera.target_m is not None:
        camera.orientation_wxyz = CameraUtils.resolve_orientation(
            camera.position_m, camera.target_m, camera.up_vector, camera.orientation_wxyz
        )
    if objects.runtime.output is None:
        objects.runtime.output = str((Path.cwd() / "outputs" / task_id.lower()).resolve())
    run_config, policy_config = objects.runtime, objects.policy
    if run_config.parallel_physics_threads < 2:
        raise ValueError("runtime.parallel_physics_threads must be at least 2")
    if run_config.parallel_planners < 1:
        raise ValueError("runtime.parallel_planners must be a positive integer")
    env_config = IsaacWorld.compose_config(objects, run_config.output)
    task = {
        "parameters": definition.get("parameters", {}),
        "randomization": definition.get("randomization", {}),
        "entities": [
            *robot.RobotManager.entity_configs(env_config.robot),
            *OmegaConf.to_container(env_config.scene.entities, resolve=True),
            *(
                expand_entity(e, source, read_document, sources)
                for e in definition.get("entities", [])
            ),
        ],
    }
    if selection is not None:
        task["asset_selection"] = selection
    env_config.scene.entities = []
    if "task" in args and args["task"] != task_id:
        raise ValueError("--task cannot change the task defined by --config")
    if task_id not in TASK_IDS:
        raise ValueError(f"unknown task: {task_id}")
    if "timeout_s" in task["parameters"]:
        raise ValueError("task timeout is defined by runtime.max_sim_time_s")
    params = {**task["parameters"], **task["randomization"], "entities": task["entities"]}
    if definition.get("asset_overrides"):
        task["asset_overrides"] = definition["asset_overrides"]
        params["asset_overrides"] = definition["asset_overrides"]
    for index, name in enumerate(("pickup_jitter_x", "pickup_jitter_y")):
        if name in args:
            jitter = list(params["pickup_jitter_m"])
            jitter[index] = args[name]
            params["pickup_jitter_m"] = jitter
            task["randomization"]["pickup_jitter_m"] = jitter
    params["timeout_s"] = run_config.max_sim_time_s
    params["_random_state"] = {"seed": run_config.seed, "state": rng.getstate()}
    task_config = OmegaConf.create(params)
    task_instance = create_task(task_id, task_config)
    task_instance.validate_config()
    task_instance.sample_episode(run_config.seed)
    entities = task_instance.scene_spec().entities
    from ruabench.env.scene.assets import AssetResolver

    AssetResolver().validate(entities)
    try:
        validate_expert = task_instance.validate_expert_recipe
    except AttributeError:
        # Lightweight task doubles may omit the optional hook.
        validate_expert = None
    if validate_expert is None:
        validate_expert = validate_recipe
    expert = (
        None
        if policy_config.kind != "expert"
        and expert_data
        and not expert_data.get("steps")
        and expert_data.get("policy")
        else validate_expert(expert_data, {e.entity_id: e for e in entities})
    )
    _validate_policy(policy_config, run_config, env_config)
    IsaacWorld.validate_config(env_config, run_config, task_config)
    core_config.validate_recording(env_config.camera)
    if not env_config.simulation.contact_sensor:
        raise ValueError("planned skills require contact sensors")
    for final_config in (run_config, env_config, policy_config, task_config):
        OmegaConf.set_struct(final_config, True)
        OmegaConf.set_readonly(final_config, True)
    return EpisodeConfig(
        run_config,
        env_config,
        task_config,
        policy_config,
        source,
        task_id,
        expert,
        tuple(sources),
        task_groups=task,
        resolution_args=dict(args),
    )


core_config.register_episode_resolver(resolve_episode)
