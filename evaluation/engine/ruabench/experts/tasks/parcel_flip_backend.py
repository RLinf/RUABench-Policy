"""Connect the label-up expert to the shared ARX5 implementation and native recording."""

import time
from dataclasses import replace
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from ruabench.core.types import EEGoal, Pose
from ruabench.runner.environment import RUABenchEnvironment
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.shared.parcel_flip import TASK_TCP_IN_LINK6
from ruabench.task.shared.parcel_flip import task_state as task_state


def planner_description(robot, output_dir):
    description = robot.description()
    source = Path(description["planner_model"])
    model = yaml.safe_load(source.read_text())
    kinematics = model["robot_cfg"]["kinematics"]
    # This coarse sphere pair is replaced by native triangle checks before any
    # joint chunk is submitted; it is not left unchecked.
    ignored = kinematics.setdefault("self_collision_ignore", {}).setdefault("link3", [])
    if "link6" not in ignored:
        ignored.append("link6")
    for field in ("asset_root_path", "urdf_path", "collision_spheres"):
        value = kinematics.get(field)
        if isinstance(value, str) and not Path(value).is_absolute():
            kinematics[field] = str((source.parent / value).resolve())
    destination = output_dir / "robot-planner.yml"
    destination.write_text(yaml.safe_dump(model, sort_keys=False))
    return {**description, "planner_model": str(destination)}


# Existing native adapters may import this name; the public environment now supplies the same state.
LabelUpEnvironment = RUABenchEnvironment


class ARX5LabelUpBackend:
    """Reuse the native owner loop; prepare both IK goals before submitting joints.

    Offline, one environment. No kinematic attachment or pose writes to the parcel.
    """

    environment_type = RUABenchEnvironment

    def __init__(self, *, config, output_dir, session=None):
        if len(config.run.seeds) != 1 or config.run.mode != "offline":
            raise ValueError("the label-up adapter currently uses one offline environment")
        self.config = replace(config, run=OmegaConf.merge(config.run, {"output": str(output_dir)}))
        self.env = None
        self.session = session
        self.workers = {}
        self.wrist_checks = {}
        self.command_id = 0
        self.closed = False

    def reset(self, *, seed):
        if self.env is not None:
            raise RuntimeError("create a new adapter for another native episode")
        from ruabench.env.planner.curobo import ProcessIK
        from ruabench.env.session import SimulationSession

        from .parcel_wrist_collision import WristCollisionCheck

        self.env = self.environment_type(
            self.session or SimulationSession(), self.config, action_mode="joint_abs"
        )
        if self.session is not None:
            self.session.environment_run = self.env
        self.env._manual = True
        self.env.expert_enabled = False
        observation, _ = self.env.reset(seeds=[seed])
        self.slot = self.env.slots[0]
        if observation["images"]:
            from PIL import Image

            view = next(iter(observation["images"].values()))
            Image.fromarray(view["rgb"][0]).save(self.slot.output / "workcell.png")
        if set(self.slot.world.robots) != {"left", "right"}:
            raise ValueError("the native scene must load both ARX5 arms")
        motion = OmegaConf.to_container(self.config.environment.robot.motion, resolve=True)
        # The wrist has equivalent IK branches. Preserve joint continuity rather
        # than accepting whichever candidate has the lowest pose cost this tick.
        motion["ik_return_seeds"] = motion["ik_seeds"]
        for name, robot in self.slot.world.robots.items():
            if robot.model["name"] != "arx5":
                raise ValueError("this task adapter expects the matching X5A model")
            self.wrist_checks[name] = WristCollisionCheck.from_robot(
                robot, self.slot.world.sim.stage
            )
            directory = self.slot.output / ("ik_" + name)
            directory.mkdir(exist_ok=True)
            description = planner_description(robot, directory)
            worker = self.workers[name] = ProcessIK(motion, description, directory)
            worker.start(current=robot.arm_positions())
        self.iterator = self.env._iterations()
        self.states = (self.slot.output / "bimanual_states.jsonl").open("w")
        self._record_state()
        return self.slot.state

    def robot_system_spec(self):
        return {
            "control_hz": self.config.run.control_hz,
            "arms": {
                name: {
                    "base_pose": robot.description()["base_pose"],
                    "gripper_width_range_m": [0, robot.gripper_max_width_m],
                }
                for name, robot in self.slot.world.robots.items()
            },
        }

    def _joint_chunk(self, chunk):
        if set(chunk["arms"]) != {"left", "right"}:
            raise ValueError("a common-object step requires both arms")
        self.command_id += 1
        for name, body in chunk["arms"].items():
            if body["kind"] != "ee_abs" or len(body["values"]) != 1 or len(body["values"][0]) != 1:
                raise ValueError("the task adapter accepts one ee_abs sample per arm")
            values = body["values"][0][0]
            base = Pose(**self.slot.world.robots[name].description()["base_pose"])
            target = base.compose(Pose(values[:3], values[3:]))
            link6_goal = target.compose(TASK_TCP_IN_LINK6.inverse())
            robot = self.slot.world.robots[name]
            self.workers[name].submit(
                self.command_id, EEGoal(name, link6_goal, robot.tool_frame), robot.arm_positions()
            )
        deadline = time.monotonic() + self.config.environment.robot.motion.goal_timeout_s
        solved = {}
        while len(solved) != 2:
            for name, worker in self.workers.items():
                if name in solved:
                    continue
                reply = worker.poll()
                if reply is None:
                    continue
                if reply.get("command_id") != self.command_id or not reply.get("success"):
                    raise RuntimeError(f"{name} IK failed: {reply.get('error', reply)}")
                solved[name] = reply["positions_rad"]
            if time.monotonic() >= deadline:
                raise TimeoutError("two-arm IK preparation timed out; no joint chunk submitted")
            if len(solved) != 2:
                self._wait_for_ik()
        for name, positions in solved.items():
            self.wrist_checks[name].validate_path(
                self.slot.world.robots[name].arm_positions(), positions
            )
        return {
            "arms": {
                name: {
                    "kind": "joint_abs",
                    "values": [[solved[name]]],
                    "gripper_width_m": body["gripper_width_m"],
                }
                for name, body in chunk["arms"].items()
            },
        }

    def _wait_for_ik(self):
        time.sleep(0.001)

    def chunk_step(self, chunk):
        if not self.slot.active:
            return self.slot.terminal_state
        joint_chunk = self._joint_chunk(chunk)
        keys, _ = self.env._submit_chunk(joint_chunk)
        key = keys[0]
        while self.slot.active and key in self.slot.actions.chunks:
            try:
                next(self.iterator)
            except StopIteration:
                break
            self._record_state()
            if self.slot.actions.error:
                raise RuntimeError(self.slot.actions.error)
        self.env._action_records.pop(key, None)
        return self.slot.state if self.slot.active else self.slot.terminal_state

    def native_result(self):
        if self.slot.active:
            return None
        if not self.slot.valid:
            raise RuntimeError(f"native episode invalid: {self.slot.outcome}")
        result = self.slot.result
        if result is None:
            return TaskResult(TaskStatus.FAILURE, self.slot.outcome)
        if result.status == TaskStatus.RUNNING:
            # Keep the observed score when the runner exhausts its budget.
            return replace(result, status=TaskStatus.FAILURE, reason=self.slot.outcome)
        return result

    def _record_state(self):
        import json

        state = self.slot.state
        self.states.write(
            json.dumps(
                {
                    "sim_time_s": state["sim_time_s"],
                    "robots": state["robots"],
                    "parcel": state["entities"]["parcel"],
                    "arm_contacts": state["arm_contacts"],
                }
            )
            + "\n"
        )

    def cancel(self):
        if self.env is not None:
            for slot in self.env.slots:
                if slot.actions is not None:
                    slot.actions.cancel()
            self.env.stop.set()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.wrist_checks and hasattr(self, "slot"):
                import json

                (self.slot.output / "wrist_collision_checks.json").write_text(
                    json.dumps(
                        {name: check.report() for name, check in self.wrist_checks.items()},
                        indent=2,
                    )
                    + "\n"
                )
        finally:
            try:
                for worker in self.workers.values():
                    worker.close()
            finally:
                try:
                    if hasattr(self, "states"):
                        self.states.close()
                finally:
                    if self.env is not None:
                        self.env.close()


def make_backend(*, config, output_dir):
    return ARX5LabelUpBackend(config=config, output_dir=output_dir)


def run_label_expert(session, config, backend_type, expert_type):
    from ruabench.experts.native_chunks import run_native_chunks
    from ruabench.task.registry import create_task

    def make_expert(backend):
        task = create_task(config.task_id, config.task)
        spec = backend.robot_system_spec()
        if set(spec["arms"]) != set(task.required_arm_ids):
            raise ValueError("label-up requires both configured arms")
        for arm in task.required_arm_ids:
            lower, upper = spec["arms"][arm]["gripper_width_range_m"]
            settings = task.config.expert
            if not lower <= settings.close_width_m < settings.open_width_m <= upper:
                raise ValueError(f"candidate grasp widths exceed {arm}'s gripper range")
        if spec["control_hz"] != config.run.control_hz:
            raise ValueError("task and robot must use the same control frequency")
        poses = {arm: Pose(**spec["arms"][arm]["base_pose"]) for arm in task.required_arm_ids}
        return task, expert_type(task, poses)

    return run_native_chunks(session, config, backend_type, make_expert)
