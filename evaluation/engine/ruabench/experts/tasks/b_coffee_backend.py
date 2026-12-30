"""Standalone task-local adapter for native coffee simulation and ordinary two-arm control."""

import json
import time
from dataclasses import replace
from math import ceil
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import yaml
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from ruabench.core.state import contact_forces_by_arm
from ruabench.core.types import EEGoal, Pose
from ruabench.env.planner.arm_actions import pending_chunk_ids
from ruabench.runner.environment import RUABenchEnvironment
from ruabench.task.base import TaskResult, TaskStatus

TASK_TCP_IN_LINK6 = Pose((0.145, 0, 0), (2**-0.5, 0, 2**-0.5, 0))


class WristCollisionCheck:
    """Check the X5A link3/link6 pair against its authored collision triangles."""

    def __init__(self, joint_frames, meshes):
        import fcl

        self.fcl = fcl
        self.joint_frames = joint_frames
        self.models = {}
        self.samples_checked = 0
        self.minimum_clearance_m = float("inf")
        self.maximum_target_delta_rad = 0.0
        for name in ("link3", "link6"):
            vertices, triangles = meshes[name]
            if not len(vertices) or not len(triangles):
                raise ValueError(f"missing native collision mesh for {name}")
            model = fcl.BVHModel()
            model.beginModel(len(vertices), len(triangles))
            model.addSubModel(
                np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=np.int32)
            )
            model.endModel()
            self.models[name] = model

    @classmethod
    def from_robot(cls, robot, stage):
        from pxr import Usd, UsdGeom, UsdPhysics

        source = Path(robot.model["planner_model"])
        kinematics = yaml.safe_load(source.read_text())["robot_cfg"]["kinematics"]
        urdf_path = Path(kinematics["urdf_path"])
        if not urdf_path.is_absolute():
            urdf_path = source.parent / urdf_path
        urdf = ElementTree.parse(urdf_path).getroot()
        frames = []
        for name in robot.joint_names:
            joint = urdf.find(f"joint[@name='{name}']")
            origin, axis = joint.find("origin"), joint.find("axis")
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler(
                "xyz", [float(v) for v in origin.get("rpy", "0 0 0").split()]
            ).as_matrix()
            transform[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            frames.append((transform, np.asarray([float(v) for v in axis.get("xyz").split()])))

        meshes = {}
        cache = UsdGeom.XformCache()
        for name in ("link3", "link6"):
            body = stage.GetPrimAtPath(robot.prim_path + "/" + name)
            vertices, triangles = [], []
            for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                parent = prim
                while parent and not parent.HasAPI(UsdPhysics.CollisionAPI):
                    parent = parent.GetParent()
                if not parent or parent.GetAttribute("physics:collisionEnabled").Get() is False:
                    continue
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                transform = (
                    cache.GetLocalToWorldTransform(prim)
                    * cache.GetLocalToWorldTransform(body).GetInverse()
                )
                local = (np.c_[points, np.ones(len(points))] @ np.asarray(transform))[:, :3]
                offset, cursor = len(vertices), 0
                vertices.extend(local)
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                for count in mesh.GetFaceVertexCountsAttr().Get():
                    face = indices[cursor : cursor + count]
                    cursor += count
                    for index in range(1, count - 1):
                        triangles.append(
                            [offset + face[0], offset + face[index], offset + face[index + 1]]
                        )
            meshes[name] = (vertices, triangles)
        return cls(frames, meshes)

    def transforms(self, positions):
        current, result = np.eye(4), {}
        for index, (position, (origin, axis)) in enumerate(
            zip(positions, self.joint_frames, strict=True), 1
        ):
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * position).as_matrix()
            current = current @ origin @ rotation
            if index in (3, 6):
                result[f"link{index}"] = current.copy()
        return result

    def validate_path(self, current, target):
        current, target = np.asarray(current, dtype=float), np.asarray(target, dtype=float)
        delta = float(np.max(np.abs(target - current)))
        self.maximum_target_delta_rad = max(self.maximum_target_delta_rad, delta)
        steps = max(1, ceil(delta / 0.025))
        for fraction in np.linspace(0, 1, steps + 1):
            transforms = self.transforms(current + fraction * (target - current))
            objects = []
            for name in ("link3", "link6"):
                transform = transforms[name]
                objects.append(
                    self.fcl.CollisionObject(
                        self.models[name], self.fcl.Transform(transform[:3, :3], transform[:3, 3])
                    )
                )
            if self.fcl.collide(*objects, self.fcl.CollisionRequest(), self.fcl.CollisionResult()):
                raise RuntimeError(
                    "native link3/link6 meshes collide along the requested joint chunk"
                )
            distance = self.fcl.distance(
                *objects, self.fcl.DistanceRequest(), self.fcl.DistanceResult()
            )
            self.minimum_clearance_m = min(self.minimum_clearance_m, distance)
            self.samples_checked += 1

    def report(self):
        return {
            "checked_pair": ["link3", "link6"],
            "backend": "python-fcl",
            "samples_checked": self.samples_checked,
            "maximum_target_delta_rad": self.maximum_target_delta_rad,
            "minimum_clearance_m": self.minimum_clearance_m if self.samples_checked else None,
        }


def planner_description(robot, output_dir):
    description = robot.description()
    source = Path(description["planner_model"])
    model = yaml.safe_load(source.read_text())
    kinematics = model["robot_cfg"]["kinematics"]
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


def task_state(state, descriptions):
    arms, contacts = {}, {}
    for name, description in descriptions.items():
        robot = state["robots"][name]
        tool = Pose(robot["hand_position"], robot["hand_quaternion"])
        tcp = tool.compose(TASK_TCP_IN_LINK6).relative_to(Pose(**description["base_pose"]))
        arms[name] = {
            "tcp_pose_base": {
                "position_m": tcp.position_m,
                "orientation_wxyz": tcp.orientation_wxyz,
            },
            "gripper_width_m": float(robot["finger_gap"]),
        }
        contacts[name] = {
            entity_id: by_arm[name]
            for entity_id, item in state["entities"].items()
            if name in (by_arm := contact_forces_by_arm(item))
        }
    return {**state, "robot_system": {"arms": arms}, "arm_contacts": contacts}


class CoffeeEnvironment(RUABenchEnvironment):
    def _augment_snapshot(self, slot):
        super()._augment_snapshot(slot)
        descriptions = {name: robot.description() for name, robot in slot.world.robots.items()}
        slot.state = task_state(slot.state, descriptions)


class ARX5CoffeeBackend:
    """Standalone native owner-loop adapter for the dual-ARX5 coffee task."""

    environment_type = CoffeeEnvironment

    def __init__(self, *, config, output_dir, session=None):
        if len(config.run.seeds) != 1 or config.run.mode != "offline":
            raise ValueError("the coffee adapter uses one offline environment")
        self.config = replace(config, run=OmegaConf.merge(config.run, {"output": str(output_dir)}))
        self.env = None
        self.session = session
        self.workers = {}
        self.wrist_checks = {}
        self.command_id = 0
        self.closed = False
        self.expert_phase = "reset"

    def set_expert_phase(self, phase):
        self.expert_phase = phase

    def reset(self, *, seed):
        if self.env is not None:
            raise RuntimeError("create a new adapter for another native episode")
        from ruabench.env.planner.curobo import ProcessIK
        from ruabench.env.session import SimulationSession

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

            for idx, (cam_name, view) in enumerate(observation["images"].items()):
                arr = view["rgb"][0] if isinstance(view, dict) else view[0]
                if idx == 0:
                    Image.fromarray(arr).save(self.slot.output / "workcell.png")
                Image.fromarray(arr).save(self.slot.output / f"view_{cam_name}.png")
        if set(self.slot.world.robots) != {"left", "right"}:
            raise ValueError("the native scene must load both ARX5 arms")
        motion = OmegaConf.to_container(self.config.environment.robot.motion, resolve=True)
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
            raise ValueError("a dual-arm step requires both arms")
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
                time.sleep(0.001)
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

    def chunk_step(self, chunk):
        if not self.slot.active:
            return self.slot.terminal_state
        joint_chunk = self._joint_chunk(chunk)
        keys, _ = self.env._submit_chunk(joint_chunk)
        key = keys[0]
        while self.slot.active and key in pending_chunk_ids(self.slot.actions):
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
        state = self.slot.state
        entities = {}
        for name, item in state["entities"].items():
            entities[name] = dict(item)
            if "appearance" in item:
                entities[name]["appearance"] = {
                    part: {key: value for key, value in values.items() if key != "mesh_points"}
                    for part, values in item["appearance"].items()
                }
        self.states.write(
            json.dumps(
                {
                    "sim_time_s": state["sim_time_s"],
                    "expert_phase": self.expert_phase,
                    "robots": state["robots"],
                    "entities": entities,
                    "contact_pairs": state.get("contact_pairs", ()),
                    "rays": state.get("rays", {}),
                    "coffee": self.slot.task.state_fields()["coffee"],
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
            if hasattr(self, "slot"):
                (self.slot.output / "coffee_events.json").write_text(
                    json.dumps(self.slot.task.events, indent=2) + "\n"
                )
                if self.wrist_checks:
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
    return ARX5CoffeeBackend(config=config, output_dir=output_dir)


def run_native_expert(session, config):
    from ruabench.experts.native_chunks import run_native_chunks
    from ruabench.experts.tasks.b_coffee import CoffeeExpert

    def make_expert(backend):
        task = backend.slot.task
        settings = backend.robot_system_spec()
        poses = {arm: Pose(**row["base_pose"]) for arm, row in settings["arms"].items()}
        return task, CoffeeExpert(task, poses)

    return run_native_chunks(session, config, ARX5CoffeeBackend, make_expert)
