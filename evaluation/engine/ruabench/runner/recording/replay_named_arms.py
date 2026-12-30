"""Physics-step replay for the named-arm HDF5 schema."""

import json
from dataclasses import dataclass
from math import isclose

import numpy as np

from ruabench.runner.recording.hdf5 import NAMED_ARMS_SCHEMA
from ruabench.runner.recording.trace_io import (
    ReplayTrace,
    numeric,
    read_tools,
    resolve_eval_decimation,
    resolve_trace_path,
    result_fields,
)


@dataclass
class NamedArmReplayTrace(ReplayTrace):
    arms: tuple = ()
    arm_efforts: np.ndarray | None = None

    @classmethod
    def read(cls, directory, config):
        import h5py

        path = resolve_trace_path(directory)
        with h5py.File(path, "r") as file:
            attrs = file.attrs
            layout_id = config.layout["layout_id"]
            schema = attrs.get("schema")
            if schema != NAMED_ARMS_SCHEMA or not (attrs.get("complete") and attrs.get("valid")):
                raise ValueError("replay requires a complete, valid HDF5 recording")
            if (
                attrs.get("layout_id") != layout_id
                or attrs.get("task_id") != config.task_id
                or attrs.get("seed") != config.run.seed
            ):
                raise ValueError("HDF5 recording does not match the evaluation layout")
            names = json.loads(attrs["joint_names_json"])
            arms = _named_arms(attrs, names, config.layout)
            velocity_width = sum(len(joints) for _, joints, _, _ in arms)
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
            times = numeric(file, "control/timestamp", (steps,))
            targets = numeric(file, "control/action", (steps, len(names)))
            velocity = numeric(file, "control/arm_velocity_target_rad_s", (steps, velocity_width))
            arm_efforts = (
                numeric(file, "control/arm_effort_target_nm", (steps, velocity_width))
                if "control/arm_effort_target_nm" in file
                else None
            )
            effort_shape = (steps, len(arms)) if len(arms) > 1 else (steps,)
            effort = numeric(file, "control/gripper_closing_effort_n", effort_shape)
            if not np.allclose(times * physics_hz, np.arange(steps), atol=1e-6, rtol=0):
                raise ValueError(
                    "HDF5 control timestamps must cover consecutive physics steps from zero"
                )
            if np.any(effort < 0):
                raise ValueError("HDF5 contains invalid gripper targets")
            entities = {entity["entity_id"] for entity in config.layout["scene"]["entities"]}
            tools = read_tools(file, steps, entities)
            stop_step = attrs.get("action_source_stopped_step")
            if stop_step is not None and (
                not isinstance(stop_step, (int, np.integer)) or not 0 <= stop_step <= steps
            ):
                raise ValueError("HDF5 action-source stop step falls outside the recorded episode")
            controller = attrs.get("controller", "expert")
            recorded_run = report.get("resolved_config", {}).get("run", {})
            effective_eval_decimation = attrs.get("effective_eval_decimation")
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
            source_controller=str(controller),
            source_mode=str(recorded_run.get("mode", "offline")),
            source_schema=NAMED_ARMS_SCHEMA,
            eval_decimation=resolve_eval_decimation(
                {"effective_eval_decimation": effective_eval_decimation},
                controller=controller,
                physics_hz=physics_hz,
            ),
            finish_expert_after_success=(
                controller == "expert" and recorded_run.get("finish_expert_after_success", False)
            ),
            arms=arms,
            arm_efforts=arm_efforts,
        )

    def apply(self, step, world):
        robots = getattr(world, "robots", {})
        if set(robots) != {name for name, _, _, _ in self.arms}:
            raise ValueError("Recorded arms do not match the initialized environment")
        position_column = velocity_column = 0
        forces = np.atleast_1d(self.effort[step])
        for index, (name, joints, hands, width) in enumerate(self.arms):
            robot = robots[name]
            if (
                tuple(robot.joint_names) != joints
                or robot.supports_gripper_width != width
                or (not width and tuple(robot.hand_joint_names) != hands)
            ):
                raise ValueError(f"Recorded joints do not match arm {name}")
            arm_end = position_column + len(joints)
            hand_end = arm_end + (1 if width else len(hands))
            velocity_end = velocity_column + len(joints)
            robot.set_validated_arm_trajectory(
                self.targets[step, position_column:arm_end].tolist(),
                self.velocities[step, velocity_column:velocity_end].tolist(),
                enforce_joint_limits=not self.allow_joint_abs_outside_limits,
            )
            if self.arm_efforts is not None:
                robot.set_arm_efforts(self.arm_efforts[step, velocity_column:velocity_end])
            if width:
                robot.set_gripper(float(self.targets[step, arm_end]))
                robot.set_gripper_closing_effort(float(forces[index]))
            else:
                if forces[index] != 0:
                    raise ValueError(f"Invalid parallel-gripper force on dexterous arm {name}")
                robot.set_hand_positions(self.targets[step, arm_end:hand_end].tolist(), hands)
            position_column, velocity_column = hand_end, velocity_end
        for entity, speed, duration in self.tools.get(step, ()):
            world.command_tool(entity, speed, duration)


def _named_arms(attrs, names, layout):
    arm_names = json.loads(attrs["arm_names_json"])
    specs = json.loads(attrs["arm_specs_json"])
    if len(arm_names) != len(set(arm_names)) or set(arm_names) != set(specs):
        raise ValueError("HDF5 arm names and specifications disagree")
    extras = layout["physics"].get("extra_robots", {})
    if len(arm_names) != 1 + len(extras) or not set(extras) <= set(arm_names):
        raise ValueError("Replay layout does not describe all recorded arms")
    arms, columns = [], []
    for name in arm_names:
        spec = specs[name]
        arm = tuple(spec["arm_joint_names"])
        hands = tuple(spec["hand_joint_names"])
        width = spec["gripper_width"]
        if not arm or not isinstance(width, (bool, np.bool_)) or bool(hands) == width:
            raise ValueError(f"Invalid replay joint specification for {name}")
        arm_columns = (*arm, *(("finger_gap_m",) if width else hands))
        columns.extend(f"{name}/{joint}" if len(arm_names) > 1 else joint for joint in arm_columns)
        arms.append((name, arm, hands, width))
    if columns != names or len(set(columns)) != len(columns):
        raise ValueError("Replay action columns disagree with the arm specifications")
    return tuple(arms)
