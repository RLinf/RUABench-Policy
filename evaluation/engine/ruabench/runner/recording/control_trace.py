"""Universal zero-overhead control-trace recording for single-arm, dual-arm, and dexterous replay."""

import json
from pathlib import Path

import numpy as np

REPLAY_TRACE_FILENAME = "replay_trace.hdf5"
REPLAY_TRACE_SCHEMA_V1 = "ruabench.replay.trace.v1"
REPLAY_TRACE_SCHEMA = "ruabench.replay.trace.v2"

DEFAULT_MAX_ARM_QPOS_ERROR_RAD = 0.01
DEFAULT_MAX_HAND_QPOS_ERROR_RAD = 0.01
DEFAULT_MAX_FINGER_GAP_ERROR_M = 0.002
DEFAULT_MAX_ENTITY_POS_ERROR_M = 0.005
DEFAULT_MAX_ENTITY_ORI_ERROR_DEG = 2.0


def to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def world_robots(world_or_robot):
    """Return an ordered mapping of arm_id -> RobotManager for single- or multi-arm worlds."""
    robots = getattr(world_or_robot, "robots", None)
    if robots:
        return dict(robots)
    robot = getattr(world_or_robot, "robot", world_or_robot)
    return {str(getattr(robot, "robot_id", "robot")): robot}


def validate_robot(robot):
    """Validate that a robot exposes either a parallel gripper or named dexterous hand joints."""
    arm_ids = getattr(robot, "arm_ids", ())
    if not arm_ids:
        raise ValueError("replay trace requires controlled arm joints")
    if bool(getattr(robot, "supports_gripper_width", True)):
        if len(robot.finger_ids) in (1, 2):
            return
        raise ValueError("parallel-gripper replay trace requires one or two gripper joints")
    names = tuple(getattr(robot, "hand_joint_names", ()))
    if not names or len(names) != len(robot.finger_ids) or len(set(names)) != len(names):
        raise ValueError("dexterous replay trace requires ordered, named hand joints")


def arm_spec_for_robot(robot):
    validate_robot(robot)
    parallel = bool(getattr(robot, "supports_gripper_width", True))
    hand_names = [] if parallel else list(robot.hand_joint_names)
    return {
        "arm_joint_names": list(robot.joint_names),
        "hand_joint_names": hand_names,
        "gripper_width": parallel,
    }


def joint_columns_for_arms(arm_specs):
    """Match NamedArmHDF5Recorder column naming across single- and multi-arm layouts."""
    multi = len(arm_specs) > 1
    columns = []
    for arm_id, spec in arm_specs.items():
        hand_cols = ("finger_gap_m",) if spec["gripper_width"] else tuple(spec["hand_joint_names"])
        arm_cols = (*spec["arm_joint_names"], *hand_cols)
        if multi:
            columns.extend(f"{arm_id}/{name}" for name in arm_cols)
        else:
            columns.extend(arm_cols)
    return columns


def parse_arm_specs(arm_names, arm_specs, joint_names, layout):
    """Validate recorded arm specifications against joint columns and frozen evaluation layout."""
    if not arm_names or len(arm_names) != len(set(arm_names)) or set(arm_names) != set(arm_specs):
        raise ValueError("HDF5 arm names and specifications disagree")
    extras = (layout.get("physics") or {}).get("extra_robots", {})
    if len(arm_names) != 1 + len(extras):
        raise ValueError("replay layout does not describe all recorded arms")
    if len(arm_names) > 1 and not set(extras) <= set(arm_names):
        raise ValueError("replay layout extra_robots disagree with recorded arm names")
    ordered_specs = {}
    arms = []
    for name in arm_names:
        spec = arm_specs[name]
        arm = tuple(spec["arm_joint_names"])
        hands = tuple(spec["hand_joint_names"])
        width = spec["gripper_width"]
        if not arm or not isinstance(width, (bool, np.bool_)) or bool(hands) == width:
            raise ValueError(f"invalid replay joint specification for {name!r}")
        if len(set(arm)) != len(arm) or len(set(hands)) != len(hands):
            raise ValueError(f"duplicate joint names in replay specification for {name!r}")
        ordered_specs[name] = {
            "arm_joint_names": list(arm),
            "hand_joint_names": list(hands),
            "gripper_width": width,
        }
        arms.append((name, arm, hands, width))
    expected_columns = joint_columns_for_arms(ordered_specs)
    if expected_columns != list(joint_names) or len(set(expected_columns)) != len(expected_columns):
        raise ValueError("replay action columns disagree with recorded arm specifications")
    return tuple(arms)


def extract_robot_target(robot):
    """Extract per-arm commanded targets: arm radians + finger gap (m) or hand radians."""
    validate_robot(robot)
    target = to_numpy(robot.position_target)[0]
    if bool(getattr(robot, "supports_gripper_width", True)):
        if hasattr(robot, "recorded_gripper_target_m"):
            hand = [float(robot.recorded_gripper_target_m())]
        else:
            hand = [float(target[list(robot.finger_ids)].sum())]
    else:
        hand = target[list(robot.finger_ids)]
    values = np.asarray([*target[list(robot.arm_ids)], *hand], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("replay trace requires finite arm and hand targets")
    return values


def extract_qpos(world_or_robot, state):
    """Extract measured qpos across all arms (arm rad + finger gap m or hand joint rad)."""
    robots = world_robots(world_or_robot)
    arm_states = state.get("robots")
    if not arm_states:
        if len(robots) != 1:
            raise ValueError("multi-arm state is missing per-arm 'robots' measurements")
        arm_states = {next(iter(robots)): state["robot"]}
    qpos = []
    for arm_id, robot in robots.items():
        validate_robot(robot)
        measured = arm_states[arm_id]
        q = np.asarray(measured["joint_pos"])
        if bool(getattr(robot, "supports_gripper_width", True)):
            hand = [measured["finger_gap"]]
        else:
            hand = q[list(robot.finger_ids)]
        qpos.extend([*q[list(robot.arm_ids)], *hand])
    values = np.asarray(qpos, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("invalid HDF5 robot state")
    return values


def extract_entity_poses(state, entity_names=None):
    """Extract sorted local-frame entity positions (M, 3) and unit WXYZ orientations (M, 4)."""
    entities = state.get("entities") or {}
    if entity_names is None:
        names = sorted(
            name
            for name, info in entities.items()
            if isinstance(info, dict) and "position" in info and len(info["position"]) == 3
        )
    else:
        names = list(entity_names)
    positions = np.empty((len(names), 3), dtype=np.float32)
    orientations = np.empty((len(names), 4), dtype=np.float32)
    for index, name in enumerate(names):
        info = entities.get(name)
        if not isinstance(info, dict) or "position" not in info or len(info["position"]) != 3:
            raise ValueError(f"missing reference entity position for {name!r}")
        pos = np.asarray(info["position"], dtype=np.float32)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError(f"non-finite reference entity position for {name!r}")
        positions[index] = pos
        ori = info.get("orientation_wxyz")
        if ori is not None and len(ori) == 4:
            quat = np.asarray(ori, dtype=np.float32)
            norm = float(np.linalg.norm(quat))
            if not np.isfinite(quat).all() or norm < 1e-6:
                raise ValueError(f"invalid reference entity orientation for {name!r}")
            orientations[index] = quat / norm
        else:
            orientations[index] = (1.0, 0.0, 0.0, 0.0)
    return names, positions, orientations


class ControlTraceRecorder:
    """Zero-overhead in-memory control and reference-truth recorder for replayable episodes.

    Supports single-arm parallel grippers (Panda), single-arm dexterous hands (fr3_sharpa),
    dual-arm parallel grippers / shears (dual_arx5, dual_panda), and dual-arm dexterous
    hands (dual_arx5_sharpa). Buffers 200 Hz control targets and camera-rate measured qpos +
    entity poses strictly in RAM while the episode runs—no renderer drain, no image
    compression, and no HDF5 disk I/O during timed stepping. Writes ``replay_trace.hdf5``
    atomically only inside ``finalize(report)``.
    """

    def __init__(self, directory, config, *, effective_eval_decimation=None):
        self.path = Path(directory) / REPLAY_TRACE_FILENAME
        self.partial = self.path.with_suffix(".hdf5.partial")
        if self.path.exists() or self.partial.exists():
            raise FileExistsError(self.path)
        self.config = config
        self.save_replay = True
        self.controller = getattr(config, "replay_controller", "expert")
        self.recording_mode = getattr(config.run, "mode", "realtime")
        self.fps = float(config.environment.camera.frequency_hz)
        self.physics_hz = int(config.environment.simulation.physics_hz)
        raw_eval_hz = getattr(config.environment.simulation, "eval_hz", self.physics_hz)
        self.eval_hz = int(self.physics_hz if raw_eval_hz is None else raw_eval_hz)
        if effective_eval_decimation is None:
            effective_eval_decimation = (
                1 if self.controller == "expert" else max(1, self.physics_hz // self.eval_hz)
            )
        self.effective_eval_decimation = int(effective_eval_decimation)
        self.joint_control_hz = int(config.environment.robot.joint_control_hz)
        self.resolved_config_json = json.dumps(config.as_dict(), ensure_ascii=False)
        self.arm_names = None
        self.arm_specs = None
        self.joint_names = None
        self._action_width = 0
        self._arm_width = 0
        self._hand_effort_width = 0
        self.initial_settle_steps = 0
        self.action_source_stopped_step = None
        self.control_steps = 0
        self.timestamps = []
        self.actions = []
        self.gripper_efforts = []
        self.arm_velocities = []
        self.arm_efforts = None
        self.hand_efforts = None
        self.tools = []
        self.reference_entity_names = None
        self.reference_steps = []
        self.reference_timestamps = []
        self.reference_qpos = []
        self.reference_entity_positions = []
        self.reference_entity_orientations = []
        self.closed = False

    def _bind_arms(self, world_or_robot):
        robots = world_robots(world_or_robot)
        arm_names = tuple(robots)
        if self.arm_names is not None:
            if arm_names != self.arm_names:
                raise ValueError("controlled robot arms changed during recording")
            return robots
        arm_specs = {arm_id: arm_spec_for_robot(robot) for arm_id, robot in robots.items()}
        self.arm_names = arm_names
        self.arm_specs = arm_specs
        self.joint_names = joint_columns_for_arms(arm_specs)
        self._action_width = len(self.joint_names)
        self._arm_width = sum(len(spec["arm_joint_names"]) for spec in arm_specs.values())
        self._hand_effort_width = sum(len(spec["hand_joint_names"]) for spec in arm_specs.values())
        return robots

    def _fallback_arm_metadata(self):
        if self.arm_names is not None:
            return
        from ruabench.env.robot.profiles import get_robot_profile

        robot_cfg = self.config.environment.robot
        profile = get_robot_profile(getattr(robot_cfg, "profile", "panda"))
        parallel = bool(profile.supports_gripper_width)
        hand_names = [] if parallel else list(profile.hand_joint_names)
        self.arm_names = ("robot",)
        self.arm_specs = {
            "robot": {
                "arm_joint_names": list(profile.arm_joint_names),
                "hand_joint_names": hand_names,
                "gripper_width": parallel,
            }
        }
        self.joint_names = joint_columns_for_arms(self.arm_specs)
        self._action_width = len(self.joint_names)
        self._arm_width = len(profile.arm_joint_names)
        self._hand_effort_width = len(hand_names)

    def command(self, world_or_robot, sim_time_s):
        if self.closed:
            raise RuntimeError("control trace recorder is closed")
        robots = self._bind_arms(world_or_robot)
        targets = []
        velocities = []
        grip_efforts = []
        arm_effort_parts = []
        hand_effort_parts = []
        has_nonzero_arm_effort = False
        has_nonzero_hand_effort = False
        for robot in robots.values():
            targets.append(extract_robot_target(robot))
            vel = robot.articulation.data.joint_vel_target[robot.env_index, list(robot.arm_ids)]
            velocities.append(np.asarray(to_numpy(vel), dtype=np.float32).copy())
            parallel = bool(getattr(robot, "supports_gripper_width", True))
            grip_efforts.append(float(robot.gripper_closing_effort_n) if parallel else 0.0)
            effort_target = getattr(robot, "effort_target", None)
            if effort_target is not None:
                effort_row = np.asarray(to_numpy(effort_target)[0], dtype=np.float32)
                arm_eff = effort_row[list(robot.arm_ids)].copy()
                if np.any(arm_eff != 0.0):
                    has_nonzero_arm_effort = True
                arm_effort_parts.append(arm_eff)
                if not parallel:
                    hand_eff = effort_row[list(robot.finger_ids)].copy()
                    if np.any(hand_eff != 0.0):
                        has_nonzero_hand_effort = True
                    hand_effort_parts.append(hand_eff)
            else:
                arm_effort_parts.append(np.zeros(len(robot.arm_ids), dtype=np.float32))
                if not parallel:
                    hand_effort_parts.append(np.zeros(len(robot.finger_ids), dtype=np.float32))
        action = targets[0] if len(targets) == 1 else np.concatenate(targets)
        velocity = velocities[0] if len(velocities) == 1 else np.concatenate(velocities)
        self.timestamps.append(float(sim_time_s))
        self.actions.append(action)
        self.gripper_efforts.append(np.asarray(grip_efforts, dtype=np.float32))
        self.arm_velocities.append(velocity)
        if self.arm_efforts is not None or has_nonzero_arm_effort:
            if self.arm_efforts is None:
                zero = np.zeros(self._arm_width, dtype=np.float32)
                self.arm_efforts = [zero.copy() for _ in range(self.control_steps)]
            self.arm_efforts.append(
                arm_effort_parts[0]
                if len(arm_effort_parts) == 1
                else np.concatenate(arm_effort_parts)
            )
        if self._hand_effort_width and (self.hand_efforts is not None or has_nonzero_hand_effort):
            if self.hand_efforts is None:
                zero = np.zeros(self._hand_effort_width, dtype=np.float32)
                self.hand_efforts = [zero.copy() for _ in range(self.control_steps)]
            self.hand_efforts.append(
                hand_effort_parts[0]
                if len(hand_effort_parts) == 1
                else np.concatenate(hand_effort_parts)
            )
        self.control_steps += 1

    def tool(self, step, entity_id, speed_m_s, duration_s):
        if not self.closed:
            self.tools.append((int(step), str(entity_id), float(speed_m_s), float(duration_s)))

    def capture_reference(self, step, world, state):
        if self.closed:
            raise RuntimeError("control trace recorder is closed")
        step = int(step)
        if self.reference_steps and self.reference_steps[-1] == step:
            return
        if self.reference_steps and step < self.reference_steps[-1]:
            raise ValueError("reference checkpoint steps must strictly increase")
        self._bind_arms(world)
        if not self.reference_steps:
            self.initial_settle_steps = int(getattr(world, "initial_settle_steps", 0))
        qpos = extract_qpos(world, state)
        names, positions, orientations = extract_entity_poses(state, self.reference_entity_names)
        if self.reference_entity_names is None:
            self.reference_entity_names = names
        self.reference_steps.append(step)
        self.reference_timestamps.append(step / self.physics_hz)
        self.reference_qpos.append(qpos)
        self.reference_entity_positions.append(positions)
        self.reference_entity_orientations.append(orientations)

    def _write_file(self, *, complete, report=None):
        import h5py

        self._fallback_arm_metadata()
        self.partial.parent.mkdir(parents=True, exist_ok=True)
        has_hand_joints = any(not spec["gripper_width"] for spec in self.arm_specs.values())
        state_semantics = (
            "measured arm and dexterous hand joint radians; parallel-gripper widths in metres"
            if has_hand_joints
            else "measured arm joint radians + full finger gap meters"
        )
        with h5py.File(self.partial, "w") as file:
            file.attrs.update(
                schema=REPLAY_TRACE_SCHEMA,
                complete=bool(complete),
                recording_mode=self.recording_mode,
                controller=self.controller,
                physics_profile="frozen",
                physics_profile_overrides_json="[]",
                fps=self.fps,
                physics_hz=self.physics_hz,
                eval_hz=self.eval_hz,
                effective_eval_decimation=self.effective_eval_decimation,
                joint_control_hz=self.joint_control_hz,
                initial_settle_steps=self.initial_settle_steps,
                initial_settle_s=self.initial_settle_steps / self.physics_hz,
                arm_names_json=json.dumps(list(self.arm_names)),
                arm_specs_json=json.dumps(self.arm_specs),
                joint_names_json=json.dumps(self.joint_names),
                reference_entity_names_json=json.dumps(self.reference_entity_names or []),
                state_semantics=state_semantics,
                action_semantics="per-physics-step arm, gripper/hand, and optional effort targets",
                resolved_config_json=self.resolved_config_json,
                training_eligible=False,
            )
            if self.action_source_stopped_step is not None:
                file.attrs["action_source_stopped_step"] = int(self.action_source_stopped_step)
            if report is not None:
                file.attrs.update(
                    layout_id=report["layout_id"],
                    task_id=report["task_id"],
                    valid=bool(report["valid"]),
                    outcome=report["outcome"],
                    success=bool(report["valid"] and report["outcome"] == "success"),
                    instruction=report["instruction"],
                    seed=int(report["seed"]),
                    result_json=json.dumps(report, ensure_ascii=False),
                )
            control = file.create_group("control")
            arm_count = len(self.arm_names)
            if self.control_steps:
                control.create_dataset(
                    "timestamp", data=np.asarray(self.timestamps, dtype=np.float64)
                )
                control.create_dataset("action", data=np.asarray(self.actions, dtype=np.float32))
                control.create_dataset(
                    "gripper_closing_effort_n",
                    data=np.asarray(self.gripper_efforts, dtype=np.float32),
                )
                control.create_dataset(
                    "arm_velocity_target_rad_s",
                    data=np.asarray(self.arm_velocities, dtype=np.float32),
                )
                if self.arm_efforts is not None:
                    control.create_dataset(
                        "arm_effort_target_nm",
                        data=np.asarray(self.arm_efforts, dtype=np.float32),
                    )
                if self.hand_efforts is not None:
                    control.create_dataset(
                        "hand_effort_target_nm",
                        data=np.asarray(self.hand_efforts, dtype=np.float32),
                    )
            else:
                control.create_dataset("timestamp", shape=(0,), dtype=np.float64)
                control.create_dataset("action", shape=(0, self._action_width), dtype=np.float32)
                control.create_dataset(
                    "gripper_closing_effort_n", shape=(0, arm_count), dtype=np.float32
                )
                control.create_dataset(
                    "arm_velocity_target_rad_s", shape=(0, self._arm_width), dtype=np.float32
                )
            tools = [command for command in self.tools if command[0] < self.control_steps]
            if tools:
                steps, entities, speeds, durations = zip(*tools)
                group = control.create_group("tools")
                group.create_dataset("step", data=steps, dtype=np.int64)
                group.create_dataset("entity_id", data=entities, dtype=h5py.string_dtype())
                group.create_dataset("speed_m_s", data=speeds, dtype=np.float64)
                group.create_dataset("duration_s", data=durations, dtype=np.float64)
            reference = file.create_group("reference")
            entity_count = len(self.reference_entity_names or ())
            if self.reference_steps:
                reference.create_dataset(
                    "step", data=np.asarray(self.reference_steps, dtype=np.int64)
                )
                reference.create_dataset(
                    "timestamp", data=np.asarray(self.reference_timestamps, dtype=np.float64)
                )
                reference.create_dataset(
                    "qpos", data=np.asarray(self.reference_qpos, dtype=np.float32)
                )
                reference.create_dataset(
                    "entity_positions",
                    data=np.asarray(self.reference_entity_positions, dtype=np.float32),
                )
                reference.create_dataset(
                    "entity_orientations_wxyz",
                    data=np.asarray(self.reference_entity_orientations, dtype=np.float32),
                )
            else:
                reference.create_dataset("step", shape=(0,), dtype=np.int64)
                reference.create_dataset("timestamp", shape=(0,), dtype=np.float64)
                reference.create_dataset("qpos", shape=(0, self._action_width), dtype=np.float32)
                reference.create_dataset(
                    "entity_positions", shape=(0, entity_count, 3), dtype=np.float32
                )
                reference.create_dataset(
                    "entity_orientations_wxyz", shape=(0, entity_count, 4), dtype=np.float32
                )
            file.flush()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._write_file(complete=False)

    def finalize(self, report):
        if self.closed:
            return
        self.closed = True
        self._write_file(complete=True, report=report)
        self.partial.rename(self.path)
