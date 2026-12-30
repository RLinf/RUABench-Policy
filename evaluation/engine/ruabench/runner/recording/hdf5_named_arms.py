"""HDF5 capture for named manipulators with independently timed action labels."""

import json

import numpy as np

from ruabench.runner.recording.hdf5 import NAMED_ARMS_SCHEMA, HDF5Recorder


class NamedArmHDF5Recorder(HDF5Recorder):
    """Record flattened named joints, named wrists and the last applied window target."""

    def __init__(self, directory, config):
        self._open(directory, config)
        self.file.attrs.update(schema=NAMED_ARMS_SCHEMA, control_hz=int(config.run.control_hz))
        self.last_command = None
        self.control_shape = None

    @classmethod
    def target(cls, robot):
        cls.validate_robot(robot)
        target = cls._array(robot.position_target)[0]
        hand = target[list(robot.finger_ids)]
        if getattr(robot, "supports_gripper_width", True):
            if hasattr(robot, "recorded_gripper_target_m"):
                hand = [robot.recorded_gripper_target_m()]
            else:
                hand = [hand.sum()]
        values = np.asarray([*target[list(robot.arm_ids)], *hand], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("HDF5 requires finite arm and hand targets")
        return values

    @staticmethod
    def validate_robot(robot):
        if not robot.arm_ids:
            raise ValueError("HDF5 requires controlled arm joints")
        if getattr(robot, "supports_gripper_width", True):
            if len(robot.finger_ids) in (1, 2):
                return
            raise ValueError("Expert HDF5 requires one or two parallel-gripper joints")
        names = tuple(getattr(robot, "hand_joint_names", ()))
        if not names or len(names) != len(robot.finger_ids) or len(set(names)) != len(names):
            raise ValueError("Expert HDF5 requires ordered, named dexterous hand joints")

    @staticmethod
    def _robots(world):
        robots = getattr(world, "robots", None)
        if robots:
            return robots
        robot = getattr(world, "robot", world)
        return {getattr(robot, "robot_id", "panda"): robot}

    def _targets(self, world):
        robots = tuple(self._robots(world).values())
        if len(robots) == 1:
            return self.target(robots[0]), robots[0].gripper_closing_effort_n
        return (
            np.concatenate([self.target(robot) for robot in robots]),
            np.asarray([robot.gripper_closing_effort_n for robot in robots], dtype=np.float32),
        )

    def command(self, world, sim_time_s):
        self.last_command = (sim_time_s, *self._targets(world))
        command = self.last_command
        if self.save_replay:
            robots = self._robots(world).values()
            velocity = np.concatenate(
                [
                    self._array(robot.articulation.data.joint_vel_target)[
                        robot.env_index, list(robot.arm_ids)
                    ]
                    for robot in robots
                ]
            ).astype(np.float32)
            efforts = np.concatenate(
                [
                    self._array(robot.effort_target)[0, list(robot.arm_ids)]
                    if hasattr(robot, "effort_target")
                    else np.zeros(len(robot.arm_ids))
                    for robot in robots
                ]
            ).astype(np.float32)
            command += (velocity, efforts)
        self.commands.append(command)
        self.control_steps += 1
        if len(self.commands) >= 256:
            self._flush_commands()

    def _flush_commands(self):
        if not self.commands:
            return
        fields = [
            ("timestamp", np.float64),
            ("action", np.float32),
            ("gripper_closing_effort_n", np.float32),
        ]
        if self.save_replay:
            fields.extend(
                (
                    ("arm_velocity_target_rad_s", np.float32),
                    ("arm_effort_target_nm", np.float32),
                )
            )
        for index, (name, dtype) in enumerate(fields):
            values = np.asarray([row[index] for row in self.commands], dtype=dtype)
            key = "control/" + name
            if key not in self.file:
                self.file.create_dataset(
                    key,
                    shape=(0, *values.shape[1:]),
                    maxshape=(None, *values.shape[1:]),
                    chunks=(256, *values.shape[1:]),
                    dtype=dtype,
                )
            data = self.file[key]
            count = len(data)
            data.resize(count + len(values), axis=0)
            data[count:] = values
        self.commands.clear()

    def capture(self, world, state, sim_time_s, main, wrist):
        if self.closed:
            raise RuntimeError("HDF5 writer is closed")
        if self.pending is None:
            targets, efforts = self._targets(world)
            self.control_shape = (targets.shape, np.shape(efforts))
            settle_steps = getattr(world, "initial_settle_steps", 0)
            self.file.attrs["initial_settle_steps"] = settle_steps
            self.file.attrs["initial_settle_s"] = settle_steps / self.file.attrs["physics_hz"]
        if wrist is None or (isinstance(wrist, dict) and not wrist):
            raise ValueError("HDF5 collection requires synchronized agentview and wrist RGB")
        wrist_views = wrist if isinstance(wrist, dict) else {"wrist": wrist}
        if self.pending is None and "wrist" not in wrist_views:
            self.file.attrs["primary_wrist_view"] = next(iter(wrist_views))
        images = {}
        for name, image in (("agentview", main), *wrist_views.items()):
            pixels = np.asarray(image)
            if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] < 3:
                raise ValueError("HDF5 images must be HxWx3/4 uint8")
            images[f"observations/images/{name}"] = pixels[..., :3].copy()
        robots = self._robots(world)
        arm_names = tuple(robots)
        arm_states = state.get("robots") or {arm_names[0]: state["robot"]}
        qpos = []
        joint_names = []
        arm_specs = {}
        for name, robot in robots.items():
            self.validate_robot(robot)
            measured = arm_states[name]
            q = np.asarray(measured["joint_pos"])
            parallel = getattr(robot, "supports_gripper_width", True)
            hand_names = ["finger_gap_m"] if parallel else list(robot.hand_joint_names)
            hand = [measured["finger_gap"]] if parallel else q[list(robot.finger_ids)]
            qpos.extend([*q[list(robot.arm_ids)], *hand])
            names = [*robot.joint_names, *hand_names]
            arm_specs[name] = {
                "arm_joint_names": list(robot.joint_names),
                "hand_joint_names": [] if parallel else hand_names,
                "gripper_width": parallel,
            }
            if len(arm_names) > 1:
                names = [f"{name}/{joint_name}" for joint_name in names]
            joint_names.extend(names)
        qpos = np.asarray(qpos, dtype=np.float32)
        if qpos.shape != (len(joint_names),) or not np.isfinite(qpos).all():
            raise ValueError("invalid HDF5 robot state")
        observation = {**images, "observations/qpos": qpos, "timestamp": np.float64(sim_time_s)}
        if self.pending is None:
            self.file.attrs["joint_names_json"] = json.dumps(joint_names)
            self.file.attrs["arm_specs_json"] = json.dumps(arm_specs)
            has_hand_joints = any(not spec["gripper_width"] for spec in arm_specs.values())
            self.file.attrs["arm_names_json"] = json.dumps(arm_names)
            if has_hand_joints:
                self.file.attrs["state_semantics"] = (
                    "measured arm and dexterous hand joint radians; parallel-gripper widths in metres"
                )
        if self.pending is not None:
            duration = sim_time_s - self.last_time
            if duration <= 0:
                raise ValueError("HDF5 capture timestamps must increase")
            if self.last_command is None or not self.last_time <= self.last_command[0] < sim_time_s:
                raise ValueError("HDF5 action window has no recorded physics command")
            command_time, targets, efforts = self.last_command
            for key, value in self.pending.items():
                self._append(key, value)
            self._append("action", targets)
            self._append("action_timestamp", np.float64(command_time))
            self._append("action_gripper_closing_effort_n", np.asarray(efforts, dtype=np.float32))
            self._append("next_timestamp", np.float64(sim_time_s))
            self._append("transition_duration", np.float64(duration))
            self._append("done", np.bool_(False))
            self.rows += 1
        self.pending, self.last_time = observation, sim_time_s

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._flush_commands()
            if self.save_replay and not self.control_steps and self.control_shape is not None:
                control = self.file.create_group("control")
                targets, effort = self.control_shape
                specs = json.loads(self.file.attrs["arm_specs_json"])
                arm_width = sum(len(arm["arm_joint_names"]) for arm in specs.values())
                control.create_dataset("timestamp", shape=(0,), dtype=np.float64)
                control.create_dataset("action", shape=(0, *targets), dtype=np.float32)
                control.create_dataset(
                    "gripper_closing_effort_n", shape=(0, *effort), dtype=np.float32
                )
                control.create_dataset(
                    "arm_velocity_target_rad_s", shape=(0, arm_width), dtype=np.float32
                )
                control.create_dataset(
                    "arm_effort_target_nm", shape=(0, arm_width), dtype=np.float32
                )
            tools = [command for command in self.tools if command[0] < self.control_steps]
            if tools:
                import h5py

                steps, entities, speeds, durations = zip(*tools)
                group = self.file.create_group("control/tools")
                group.create_dataset("step", data=steps, dtype=np.int64)
                group.create_dataset("entity_id", data=entities, dtype=h5py.string_dtype())
                group.create_dataset("speed_m_s", data=speeds, dtype=np.float64)
                group.create_dataset("duration_s", data=durations, dtype=np.float64)
            if self.pending is not None:
                for key, value in self.pending.items():
                    self.file.create_dataset("final_observation/" + key, data=value)
                primary = self.file.attrs.get("primary_wrist_view")
                if primary:
                    for prefix in ("", "final_observation/"):
                        group = self.file.get(prefix + "observations/images")
                        if group is not None:
                            group["wrist"] = group[primary]
            self.file.flush()
        finally:
            self.file.close()
