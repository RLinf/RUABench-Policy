"""Read and validate physics-step replay traces."""

import importlib.util
import json
import math
from dataclasses import dataclass, field
from importlib import import_module
from math import isclose
from pathlib import Path

import numpy as np

from ruabench.runner.recording.control_trace import (
    DEFAULT_MAX_ARM_QPOS_ERROR_RAD,
    DEFAULT_MAX_ENTITY_ORI_ERROR_DEG,
    DEFAULT_MAX_ENTITY_POS_ERROR_M,
    DEFAULT_MAX_FINGER_GAP_ERROR_M,
    DEFAULT_MAX_HAND_QPOS_ERROR_RAD,
    REPLAY_TRACE_FILENAME,
    REPLAY_TRACE_SCHEMA,
    REPLAY_TRACE_SCHEMA_V1,
    extract_entity_poses,
    extract_qpos,
    parse_arm_specs,
    world_robots,
)


def result_fields(report):
    task = report.get("task_result") or {}
    return {
        "outcome": report["outcome"],
        "status": task.get("status"),
        "reason": task.get("reason"),
        "score": task.get("score"),
        "sim_time_s": report["sim_time_s"],
    }


def resolve_trace_path(directory):
    directory = Path(directory)
    candidates = (
        directory / "episode.hdf5",
        directory / "trajectory.hdf5",
        directory / REPLAY_TRACE_FILENAME,
    )
    existing = [path for path in candidates if path.is_file()]
    if len(existing) > 1:
        names = " and ".join(path.name for path in existing)
        raise ValueError(f"directory contains both {names}; ambiguous replay source")
    if existing:
        return existing[0]
    if any(path.with_suffix(".hdf5.partial").is_file() for path in candidates):
        raise ValueError("an unfinished HDF5 recording cannot be replayed")
    return candidates[0]


def resolve_eval_decimation(attrs, *, controller, physics_hz):
    raw = attrs.get("effective_eval_decimation")
    if controller == "expert" or raw is None:
        return 1
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
        raise ValueError("HDF5 effective_eval_decimation must be a positive integer")
    decimation = int(raw)
    if decimation < 1 or physics_hz % decimation != 0:
        raise ValueError("HDF5 effective_eval_decimation must positively divide physics_hz")
    return decimation


@dataclass
class ReplayTrace:
    layout_id: str
    physics_hz: int
    targets: np.ndarray
    velocities: np.ndarray
    effort: np.ndarray
    tools: dict
    source: dict
    action_source_stopped_step: int | None = None
    allow_joint_abs_outside_limits: bool = False
    finish_expert_after_success: bool = False
    source_controller: str = "expert"
    source_mode: str = "offline"
    source_schema: str = "ruabench.expert.hdf5.v1"
    arms: tuple = ()
    arm_efforts: np.ndarray | None = None
    hand_efforts: np.ndarray | None = None
    eval_decimation: int = 1
    reference_steps: np.ndarray | None = None
    reference_entity_names: tuple[str, ...] = ()
    reference_qpos: np.ndarray | None = None
    reference_entity_positions: np.ndarray | None = None
    reference_entity_orientations: np.ndarray | None = None
    max_arm_qpos_error_rad: float = DEFAULT_MAX_ARM_QPOS_ERROR_RAD
    max_hand_qpos_error_rad: float = DEFAULT_MAX_HAND_QPOS_ERROR_RAD
    max_finger_gap_error_m: float = DEFAULT_MAX_FINGER_GAP_ERROR_M
    max_entity_pos_error_m: float = DEFAULT_MAX_ENTITY_POS_ERROR_M
    max_entity_ori_error_deg: float = DEFAULT_MAX_ENTITY_ORI_ERROR_DEG
    export_hdf5: bool = False
    source_layout_bytes: bytes | None = None
    _reference_index: dict[int, int] = field(default_factory=dict, init=False, repr=False)
    _checked_reference_steps: set[int] = field(default_factory=set, init=False, repr=False)
    _observed_arm_qpos_err_rad: float = field(default=0.0, init=False, repr=False)
    _observed_hand_qpos_err_rad: float = field(default=0.0, init=False, repr=False)
    _observed_finger_gap_err_m: float = field(default=0.0, init=False, repr=False)
    _observed_entity_pos_err_m: float = field(default=0.0, init=False, repr=False)
    _worst_entity_pos: dict | None = field(default=None, init=False, repr=False)
    _observed_entity_ori_err_deg: float = field(default=0.0, init=False, repr=False)
    _worst_entity_ori: dict | None = field(default=None, init=False, repr=False)
    _has_parallel_gripper: bool = field(default=True, init=False, repr=False)
    _has_dexterous_hand: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.reference_steps is not None:
            self._reference_index = {
                int(step): index for index, step in enumerate(self.reference_steps.tolist())
            }
        if self.arms:
            self._has_parallel_gripper = any(width for *_, width in self.arms)
            self._has_dexterous_hand = any(not width for *_, width in self.arms)

    @property
    def steps(self):
        return len(self.targets)

    @classmethod
    def read(
        cls,
        directory,
        config,
        *,
        export_hdf5=False,
        source_layout_bytes=None,
        max_arm_qpos_error_rad=DEFAULT_MAX_ARM_QPOS_ERROR_RAD,
        max_hand_qpos_error_rad=DEFAULT_MAX_HAND_QPOS_ERROR_RAD,
        max_finger_gap_error_m=DEFAULT_MAX_FINGER_GAP_ERROR_M,
        max_entity_pos_error_m=DEFAULT_MAX_ENTITY_POS_ERROR_M,
        max_entity_ori_error_deg=DEFAULT_MAX_ENTITY_ORI_ERROR_DEG,
    ):
        import h5py

        from ruabench.env.robot.profiles import get_robot_profile

        for label, value in (
            ("max_arm_qpos_error_rad", max_arm_qpos_error_rad),
            ("max_hand_qpos_error_rad", max_hand_qpos_error_rad),
            ("max_finger_gap_error_m", max_finger_gap_error_m),
            ("max_entity_pos_error_m", max_entity_pos_error_m),
            ("max_entity_ori_error_deg", max_entity_ori_error_deg),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{label} must be finite and nonnegative")

        path = resolve_trace_path(directory)
        with h5py.File(path, "r") as file:
            attrs = file.attrs
            if (
                attrs.get("physics_profile", "frozen") != "frozen"
                or json.loads(attrs.get("physics_profile_overrides_json", "[]")) != []
            ):
                raise ValueError("replay requires frozen physics without overrides")
            layout_id = config.layout["layout_id"]
            schema = attrs.get("schema")
            supported_schemas = {
                "ruabench.expert.hdf5.v1",
                REPLAY_TRACE_SCHEMA_V1,
                REPLAY_TRACE_SCHEMA,
            }
            if schema not in supported_schemas or not (
                attrs.get("complete") and attrs.get("valid")
            ):
                raise ValueError("replay requires a complete, valid HDF5 recording")
            if (
                attrs.get("layout_id") != layout_id
                or attrs.get("task_id") != config.task_id
                or attrs.get("seed") != config.run.seed
            ):
                raise ValueError("HDF5 recording does not match the evaluation layout")
            physics_hz = config.environment.simulation.physics_hz
            if attrs.get("physics_hz") != physics_hz:
                raise ValueError("HDF5 physics frequency does not match the evaluation layout")
            report = json.loads(attrs["result_json"])
            steps = report.get("physics_steps")
            if (
                report.get("layout_id") != layout_id
                or isinstance(steps, (bool, np.bool_))
                or not isinstance(steps, (int, np.integer))
                or not 0 <= steps <= config.run.max_env_steps
                or not report.get("valid")
                or not isclose(report["sim_time_s"], steps / physics_hz, abs_tol=1e-8, rel_tol=0)
            ):
                raise ValueError("HDF5 episode result has inconsistent layout or step count")

            arm_efforts = None
            hand_efforts = None
            if schema == REPLAY_TRACE_SCHEMA:
                names = json.loads(attrs["joint_names_json"])
                arms = parse_arm_specs(
                    json.loads(attrs["arm_names_json"]),
                    json.loads(attrs["arm_specs_json"]),
                    names,
                    config.layout,
                )
                arm_width = sum(len(joints) for _, joints, _, _ in arms)
                hand_width = sum(len(hands) for _, _, hands, _ in arms)
                times = numeric(file, "control/timestamp", (steps,))
                targets = numeric(file, "control/action", (steps, len(names)))
                velocity = numeric(file, "control/arm_velocity_target_rad_s", (steps, arm_width))
                effort_ds = file.get("control/gripper_closing_effort_n")
                expected_effort_shape = (
                    (steps,)
                    if len(arms) == 1 and effort_ds is not None and effort_ds.ndim == 1
                    else (steps, len(arms))
                )
                effort = numeric(file, "control/gripper_closing_effort_n", expected_effort_shape)
                if "control/arm_effort_target_nm" in file:
                    arm_efforts = numeric(file, "control/arm_effort_target_nm", (steps, arm_width))
                if hand_width and "control/hand_effort_target_nm" in file:
                    hand_efforts = numeric(
                        file, "control/hand_effort_target_nm", (steps, hand_width)
                    )
                if not np.allclose(times * physics_hz, np.arange(steps), atol=1e-6, rtol=0):
                    raise ValueError(
                        "HDF5 control timestamps must cover consecutive physics steps from zero"
                    )
                if np.any(effort < 0):
                    raise ValueError("HDF5 contains invalid gripper targets")
                col = 0
                for _, joints, hands, width in arms:
                    arm_end = col + len(joints)
                    if width:
                        if np.any(targets[:, arm_end] < 0):
                            raise ValueError("HDF5 contains invalid gripper targets")
                        col = arm_end + 1
                    else:
                        col = arm_end + len(hands)
            else:
                profile = get_robot_profile(config.environment.robot.get("profile", "panda"))
                names = [*profile.arm_joint_names, "finger_gap_m"]
                if (
                    not profile.supports_gripper_width
                    or json.loads(attrs["joint_names_json"]) != names
                ):
                    raise ValueError("HDF5 joint names do not match the replay robot")
                arms = (("robot", tuple(profile.arm_joint_names), (), True),)
                times = numeric(file, "control/timestamp", (steps,))
                targets = numeric(file, "control/action", (steps, len(names)))
                velocity = numeric(
                    file, "control/arm_velocity_target_rad_s", (steps, len(names) - 1)
                )
                effort = numeric(file, "control/gripper_closing_effort_n", (steps,))
                if not np.allclose(times * physics_hz, np.arange(steps), atol=1e-6, rtol=0):
                    raise ValueError(
                        "HDF5 control timestamps must cover consecutive physics steps from zero"
                    )
                if np.any(
                    (targets[:, -1] < 0) | (targets[:, -1] > profile.gripper_max_width_m)
                ) or np.any((effort < 0) | (effort > 20)):
                    raise ValueError("HDF5 contains invalid gripper targets")

            entities = {entity["entity_id"] for entity in config.layout["scene"]["entities"]}
            tools = read_tools(file, steps, entities)
            reference = read_reference(
                file,
                steps,
                entities,
                qpos_width=len(names),
                required=(schema in {REPLAY_TRACE_SCHEMA_V1, REPLAY_TRACE_SCHEMA}),
            )
            stop_step = attrs.get("action_source_stopped_step")
            if stop_step is not None and (
                not isinstance(stop_step, (int, np.integer)) or not 0 <= stop_step <= steps
            ):
                raise ValueError("HDF5 action-source stop step falls outside the recorded episode")
            controller = str(attrs.get("controller", "expert"))
            recorded_run = report.get("resolved_config", {}).get("run", {})
            recording_mode = str(attrs.get("recording_mode") or recorded_run.get("mode", "offline"))
            eval_decimation = resolve_eval_decimation(
                attrs, controller=controller, physics_hz=physics_hz
            )
        return cls(
            layout_id,
            physics_hz,
            targets,
            velocity,
            effort,
            tools,
            result_fields(report),
            int(stop_step) if stop_step is not None else None,
            allow_joint_abs_outside_limits=controller == "vla",
            finish_expert_after_success=(
                controller == "expert" and recorded_run.get("finish_expert_after_success", False)
            ),
            source_controller=controller,
            source_mode=recording_mode,
            source_schema=str(schema),
            arms=arms,
            arm_efforts=arm_efforts,
            hand_efforts=hand_efforts,
            eval_decimation=eval_decimation,
            reference_steps=reference["steps"] if reference is not None else None,
            reference_entity_names=reference["entity_names"] if reference is not None else (),
            reference_qpos=reference["qpos"] if reference is not None else None,
            reference_entity_positions=reference["entity_positions"]
            if reference is not None
            else None,
            reference_entity_orientations=(
                reference["entity_orientations"] if reference is not None else None
            ),
            max_arm_qpos_error_rad=float(max_arm_qpos_error_rad),
            max_hand_qpos_error_rad=float(max_hand_qpos_error_rad),
            max_finger_gap_error_m=float(max_finger_gap_error_m),
            max_entity_pos_error_m=float(max_entity_pos_error_m),
            max_entity_ori_error_deg=float(max_entity_ori_error_deg),
            export_hdf5=bool(export_hdf5),
            source_layout_bytes=source_layout_bytes,
        )

    def _resolve_world_robots(self, world):
        robots = world_robots(world)
        if len(self.arms) == 1 and len(robots) == 1:
            return {self.arms[0][0]: next(iter(robots.values()))}
        if set(robots) != {name for name, *_ in self.arms}:
            raise ValueError("recorded arms do not match the initialized environment")
        return robots

    def apply(self, step, world):
        if not self.arms:
            robot = world.robot
            record = self.targets[step].tolist()
            robot.set_validated_arm_trajectory(
                record[:-1],
                self.velocities[step].tolist(),
                enforce_joint_limits=not self.allow_joint_abs_outside_limits,
            )
            robot.set_gripper(record[-1])
            robot.set_gripper_closing_effort(float(self.effort[step]))
            for entity, speed, duration in self.tools.get(step, ()):
                world.command_tool(entity, speed, duration)
            return

        robots = self._resolve_world_robots(world)
        pos_col = vel_col = hand_eff_col = 0
        forces = np.atleast_1d(self.effort[step])
        for index, (name, joints, hands, width) in enumerate(self.arms):
            robot = robots[name]
            robot_parallel = bool(getattr(robot, "supports_gripper_width", True))
            if (
                (hasattr(robot, "joint_names") and tuple(robot.joint_names) != joints)
                or robot_parallel != width
                or (
                    not width
                    and hasattr(robot, "hand_joint_names")
                    and tuple(robot.hand_joint_names) != hands
                )
            ):
                raise ValueError(f"recorded joints do not match arm {name!r}")
            arm_end = pos_col + len(joints)
            hand_end = arm_end + (1 if width else len(hands))
            vel_end = vel_col + len(joints)
            robot.set_validated_arm_trajectory(
                self.targets[step, pos_col:arm_end].tolist(),
                self.velocities[step, vel_col:vel_end].tolist(),
                enforce_joint_limits=not self.allow_joint_abs_outside_limits,
            )
            if self.arm_efforts is not None and hasattr(robot, "set_arm_efforts"):
                robot.set_arm_efforts(self.arm_efforts[step, vel_col:vel_end])
            if width:
                robot.set_gripper(float(self.targets[step, arm_end]))
                robot.set_gripper_closing_effort(float(forces[index]))
            else:
                if float(forces[index]) != 0.0:
                    raise ValueError(f"invalid parallel-gripper force on dexterous arm {name!r}")
                robot.set_hand_positions(self.targets[step, arm_end:hand_end].tolist(), hands)
                if self.hand_efforts is not None and hasattr(robot, "set_hand_efforts"):
                    hand_eff_end = hand_eff_col + len(hands)
                    robot.set_hand_efforts(self.hand_efforts[step, hand_eff_col:hand_eff_end])
                hand_eff_col += len(hands)
            pos_col, vel_col = hand_end, vel_end
        for entity, speed, duration in self.tools.get(step, ()):
            world.command_tool(entity, speed, duration)

    def observe_step(self, step, world, state):
        """Compare live replayed robot qpos and entity poses against recorded reference truth."""
        index = self._reference_index.get(int(step))
        if index is None:
            return
        qpos = extract_qpos(world, state)
        ref_qpos = self.reference_qpos[index]
        if not self.arms:
            arm_err = float(np.max(np.abs(qpos[:7] - ref_qpos[:7])))
            finger_err = float(abs(float(qpos[7]) - float(ref_qpos[7])))
            if arm_err > self._observed_arm_qpos_err_rad:
                self._observed_arm_qpos_err_rad = arm_err
            if finger_err > self._observed_finger_gap_err_m:
                self._observed_finger_gap_err_m = finger_err
        else:
            col = 0
            for _, joints, hands, width in self.arms:
                arm_end = col + len(joints)
                arm_err = float(np.max(np.abs(qpos[col:arm_end] - ref_qpos[col:arm_end])))
                if arm_err > self._observed_arm_qpos_err_rad:
                    self._observed_arm_qpos_err_rad = arm_err
                if width:
                    finger_err = float(abs(float(qpos[arm_end]) - float(ref_qpos[arm_end])))
                    if finger_err > self._observed_finger_gap_err_m:
                        self._observed_finger_gap_err_m = finger_err
                    col = arm_end + 1
                else:
                    hand_end = arm_end + len(hands)
                    hand_err = float(
                        np.max(np.abs(qpos[arm_end:hand_end] - ref_qpos[arm_end:hand_end]))
                    )
                    if hand_err > self._observed_hand_qpos_err_rad:
                        self._observed_hand_qpos_err_rad = hand_err
                    col = hand_end
        if self.reference_entity_names:
            _, positions, orientations = extract_entity_poses(state, self.reference_entity_names)
            pos_errs = np.linalg.norm(positions - self.reference_entity_positions[index], axis=1)
            worst_pos_idx = int(np.argmax(pos_errs))
            worst_pos_val = float(pos_errs[worst_pos_idx])
            if worst_pos_val > self._observed_entity_pos_err_m or self._worst_entity_pos is None:
                if worst_pos_val >= self._observed_entity_pos_err_m:
                    self._observed_entity_pos_err_m = worst_pos_val
                    self._worst_entity_pos = {
                        "entity_id": self.reference_entity_names[worst_pos_idx],
                        "step": int(step),
                    }
            if self.reference_entity_orientations is not None:
                dots = np.clip(
                    np.abs(
                        np.sum(orientations * self.reference_entity_orientations[index], axis=1)
                    ),
                    0.0,
                    1.0,
                )
                ori_errs = np.degrees(2.0 * np.arccos(dots))
                worst_ori_idx = int(np.argmax(ori_errs))
                worst_ori_val = float(ori_errs[worst_ori_idx])
                if (
                    worst_ori_val > self._observed_entity_ori_err_deg
                    or self._worst_entity_ori is None
                ):
                    if worst_ori_val >= self._observed_entity_ori_err_deg:
                        self._observed_entity_ori_err_deg = worst_ori_val
                        self._worst_entity_ori = {
                            "entity_id": self.reference_entity_names[worst_ori_idx],
                            "step": int(step),
                        }
        self._checked_reference_steps.add(int(step))

    def reference_report(self):
        if self.reference_steps is None:
            return None
        failures = []
        expected = len(self.reference_steps)
        checked = len(self._checked_reference_steps)
        if checked != expected:
            failures.append("reference_checkpoints")
        if self._observed_arm_qpos_err_rad > self.max_arm_qpos_error_rad:
            failures.append("reference_qpos")
        if (
            self._has_parallel_gripper
            and self._observed_finger_gap_err_m > self.max_finger_gap_error_m
        ):
            failures.append("reference_finger_gap")
        if (
            self._has_dexterous_hand
            and self._observed_hand_qpos_err_rad > self.max_hand_qpos_error_rad
        ):
            failures.append("reference_hand_qpos")
        if self._observed_entity_pos_err_m > self.max_entity_pos_error_m:
            failures.append("reference_entity_position")
        if (
            self.reference_entity_orientations is not None
            and self._observed_entity_ori_err_deg > self.max_entity_ori_error_deg
        ):
            failures.append("reference_entity_orientation")
        return {
            "checked_steps": checked,
            "expected_steps": expected,
            "entity_count": len(self.reference_entity_names),
            "max_arm_qpos_error_rad": self._observed_arm_qpos_err_rad,
            "max_hand_qpos_error_rad": (
                self._observed_hand_qpos_err_rad if self._has_dexterous_hand else None
            ),
            "max_finger_gap_error_m": self._observed_finger_gap_err_m,
            "max_entity_position_error_m": self._observed_entity_pos_err_m,
            "worst_entity_position": self._worst_entity_pos,
            "max_entity_orientation_error_deg": (
                self._observed_entity_ori_err_deg
                if self.reference_entity_orientations is not None
                else None
            ),
            "worst_entity_orientation": (
                self._worst_entity_ori if self.reference_entity_orientations is not None else None
            ),
            "tolerances": {
                "arm_qpos_rad": self.max_arm_qpos_error_rad,
                "hand_qpos_rad": self.max_hand_qpos_error_rad,
                "finger_gap_m": self.max_finger_gap_error_m,
                "entity_position_m": self.max_entity_pos_error_m,
                "entity_orientation_deg": self.max_entity_ori_error_deg,
            },
            "passed": not failures,
            "failures": failures,
        }

    def comparison(self, report, applied_steps):
        # Startup can fail before the runtime creates an environment to report.
        playback = result_fields(report) if "outcome" in report else None
        differences = []
        reference = self.reference_report()
        if playback is not None:
            differences = [
                name
                for name in ("outcome", "status", "reason", "score")
                if playback[name] != self.source[name]
            ]
            if abs(playback["sim_time_s"] - self.source["sim_time_s"]) > 1 / self.physics_hz + 1e-9:
                differences.append("sim_time_s")
            if applied_steps != self.steps:
                differences.append("control_steps")
            if reference is not None:
                differences.extend(reference["failures"])
        result = {
            "layout_id": self.layout_id,
            "source_schema": self.source_schema,
            "source_mode": self.source_mode,
            "source_controller": self.source_controller,
            "eval_decimation": self.eval_decimation,
            "source": self.source,
            "playback": playback,
            "recorded_steps": self.steps,
            "applied_steps": applied_steps,
            "matches": report["valid"] and playback is not None and not differences,
            "differences": differences,
        }
        if reference is not None:
            result["reference_verification"] = reference
        return result


def numeric(file, name, shape):
    dataset = file.get(name)
    if dataset is None or dataset.shape != shape or dataset.dtype.kind not in "iuf":
        raise ValueError(f"HDF5 replay requires {name} with shape {shape}")
    values = dataset[:]
    if not np.isfinite(values).all():
        raise ValueError(f"HDF5 dataset {name} contains non-finite values")
    return values


def read_tools(file, steps, entities):
    group = file.get("control/tools")
    if group is None:
        return {}
    count = len(group["step"])
    indices = numeric(group, "step", (count,))
    names = group["entity_id"].asstr()[:]
    speeds = numeric(group, "speed_m_s", (count,))
    durations = numeric(group, "duration_s", (count,))
    if (
        indices.dtype.kind not in "iu"
        or names.shape != (count,)
        or np.any((indices < 0) | (indices >= steps))
        or np.any(durations <= 0)
        or any(name not in entities for name in names)
    ):
        raise ValueError("invalid tool commands in HDF5 replay")
    commands = {}
    for index, name, speed, duration in zip(indices, names, speeds, durations):
        commands.setdefault(int(index), []).append((name, float(speed), float(duration)))
    return commands


def read_reference(file, steps, entities, *, qpos_width=8, required):
    group = file.get("reference")
    if group is None:
        if required:
            raise ValueError("replay trace requires reference checkpoints")
        return None
    if "step" not in group:
        raise ValueError("HDF5 reference group requires step dataset")
    count = len(group["step"])
    if required and count < 1:
        raise ValueError("replay trace requires at least one reference checkpoint")
    indices = numeric(group, "step", (count,))
    if (
        indices.dtype.kind not in "iu"
        or np.any((indices < 0) | (indices > steps))
        or (count > 1 and np.any(np.diff(indices) <= 0))
    ):
        raise ValueError("HDF5 reference steps must strictly increase within the episode")
    qpos = numeric(group, "qpos", (count, qpos_width))
    entity_names = tuple(json.loads(file.attrs.get("reference_entity_names_json", "[]")))
    if any(name not in entities for name in entity_names):
        raise ValueError("HDF5 reference entities do not match the evaluation layout")
    positions = numeric(group, "entity_positions", (count, len(entity_names), 3))
    orientations = None
    if "entity_orientations_wxyz" in group:
        orientations = numeric(group, "entity_orientations_wxyz", (count, len(entity_names), 4))
    return {
        "steps": indices,
        "entity_names": entity_names,
        "qpos": qpos,
        "entity_positions": positions,
        "entity_orientations": orientations,
    }


def read_trace(directory, config, **kwargs):
    import h5py

    path = resolve_trace_path(directory)
    with h5py.File(path, "r") as file:
        schema = file.attrs.get("schema")
        if schema == "ruabench.expert.hdf5.v2" and (
            file.attrs.get("physics_profile", "frozen") != "frozen"
            or json.loads(file.attrs.get("physics_profile_overrides_json", "[]")) != []
        ):
            raise ValueError("replay requires frozen physics without overrides")
    if schema == "ruabench.expert.hdf5.v2":
        if importlib.util.find_spec("ruabench.runner.recording.replay_named_arms") is None:
            raise ValueError(
                "named-arm expert HDF5 replay requires ruabench.runner.recording.replay_named_arms"
            )
        named_arms = import_module("ruabench.runner.recording.replay_named_arms")
        return named_arms.NamedArmReplayTrace.read(directory, config)
    return ReplayTrace.read(directory, config, **kwargs)
