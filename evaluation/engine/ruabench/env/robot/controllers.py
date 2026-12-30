"""Configure robot controllers and submit single- and named-arm actions."""

from __future__ import annotations

import os
from functools import partial
from uuid import uuid4

from ruabench.core.task_contract import task_contract
from ruabench.env.planner.arm_actions import ArmActions


def _refresh_motion(self, slot):
    if len(getattr(slot.world, "robots", ())) > 1:
        return self._named_refresh_motion(slot)
    from ruabench.env.planner.curobo import PlanningScene

    directory = slot.output / "episodes" / slot.episode_id
    directory.mkdir(parents=True, exist_ok=True)
    if slot.motion.scene is not None:
        slot.motion.scene = PlanningScene(
            slot.world,
            directory,
            compact_attachment_cover=slot.motion.config.get("compact_attachment_cover", False),
            geometry_cache=self.planning_geometry_cache,
        )
        slot.motion.planner.robot = slot.world.robot.description()
    if (ik := getattr(slot, "ik", None)) is not None:
        ik.robot = slot.world.robot.description()


def _named_refresh_motion(self, slot):
    from ruabench.env.planner.curobo import PlanningScene

    directory = slot.output / "episodes" / slot.episode_id
    directory.mkdir(parents=True, exist_ok=True)
    from ruabench.env.planner.arms import ArmMotion, ArmWorld

    executors = (
        slot.motion.executors
        if isinstance(slot.motion, ArmMotion)
        else {slot.world.robot.robot_id: slot.motion}
    )
    for arm_id, motion in executors.items():
        motion.robot = slot.world.robots[arm_id]
        if motion.scene is not None:
            motion.scene = PlanningScene(
                ArmWorld(slot.world, arm_id),
                directory / arm_id,
                robot_id=arm_id if task_contract(slot.task).peer_motion_guard is not None else None,
                compact_attachment_cover=motion.config.get("compact_attachment_cover", False),
                geometry_cache=self.planning_geometry_cache,
            )
            motion.planner.robot = motion.robot.description()
    for arm_id, ik in slot.iks.items():
        ik.robot = slot.world.robots[arm_id].description()


def action_spec(self):
    if self._client:
        return self._rpc("action_spec")
    if not self._initialized:
        raise RuntimeError("reset must precede action_spec")

    def describe(robot):
        hand_mode = self.action_mode.startswith("hand")
        if hand_mode and robot.supports_gripper_width:
            raise ValueError("hand action modes require independently controlled hand joints")
        names = tuple(robot.hand_joint_names if hand_mode else robot.joint_names)
        dimension = (
            len(names)
            if self.action_mode.startswith(("joint", "hand"))
            else 7
            if self.action_mode == "ee_abs"
            else 6
        )
        spec = {
            "kind": self.action_mode,
            "shape": (len(self.slots), dimension),
            "joint_names": names,
            "frame": "base",
            "quaternion_order": "wxyz",
            "control_hz": self.config.run.control_hz,
            "gripper_unit": "m",
            "delta_reference": "chunk_start",
        }
        if not robot.supports_gripper_width:
            del spec["gripper_unit"]
            spec.update(
                supports_gripper_width=False,
                arm_joint_names=tuple(robot.joint_names),
                arm_joint_limits=tuple(tuple(pair) for pair in robot.joint_limits),
                hand_joint_names=tuple(robot.hand_joint_names),
                hand_joint_units="rad",
                hand_joint_limits=tuple(tuple(pair) for pair in robot.hand_joint_limits),
                hand_shape=(len(self.slots), len(robot.hand_joint_names)),
            )
        return spec

    world = self.slots[0].world
    if len(getattr(world, "robots", {})) > 1:
        return {
            "arms": {
                arm_id: {
                    **describe(robot),
                    "robot_name": robot.model["name"],
                    "tool_frame": robot.tool_frame,
                    "gripper_width_range_m": (0.0, robot.gripper_max_width_m),
                }
                for arm_id, robot in world.robots.items()
            },
            "control_hz": self.config.run.control_hz,
        }
    return describe(world.robot)


def _finish_manual_actions(self):
    if not self._initialized or not self._manual:
        raise RuntimeError("reset must precede finish")
    for slot in self.slots:
        if slot.active:
            self.stop_action_source(slot)


def _submit_chunk(self, payload):
    import numpy as np

    from ruabench.env.planner.actions import RobotAction

    if not self._initialized or not self._manual:
        raise RuntimeError("reset must precede manual actions")
    payload = dict(payload) if isinstance(payload, dict) else {"values": payload}
    if "arms" in payload or len(getattr(self.slots[0].world, "robots", {})) > 1:
        return self._submit_arm_chunks(payload)
    if set(payload) - {
        "values",
        "gripper_width_m",
        "delta_reference",
        "hand_joint_names",
        "hand_positions_rad",
    }:
        raise ValueError("unknown action fields")
    values = np.asarray(payload["values"], dtype=float)
    if values.ndim != 3 or values.shape[0] != len(self.slots) or values.shape[1] < 1:
        raise ValueError("chunk values must have shape [N,T,D]")
    widths = payload.get("gripper_width_m")
    if widths is not None:
        widths = np.asarray(widths, dtype=float)
        if widths.shape != (*values.shape[:2], 1):
            raise ValueError("gripper widths must have shape [N,T,1]")
    hand = payload.get("hand_positions_rad")
    hand_names = payload.get("hand_joint_names")
    if hand is None and hand_names is not None:
        raise ValueError("hand joint names require hand positions")
    if hand is not None:
        hand = np.asarray(hand, dtype=float)
        if hand.ndim != 3 or hand.shape[:2] != values.shape[:2]:
            raise ValueError("hand positions must have shape [N,T,H]")
        if hand_names is not None and (
            not isinstance(hand_names, (list, tuple))
            or not all(isinstance(name, str) for name in hand_names)
        ):
            raise ValueError("hand joint names must be an ordered list of names")
    chunks = []
    period = 1 / self.config.run.control_hz
    for slot, row in zip(self.slots, values):
        if not slot.active:
            chunks.append(None)
            continue
        if slot.actions is None or not slot.actions.can_accept_chunk:
            raise RuntimeError("action controller unavailable or queue full")
        robot = slot.world.robot
        hand_mode = self.action_mode.startswith("hand")
        if (hand_mode or hand is not None) and robot.supports_gripper_width:
            raise ValueError("hand actions require independently controlled hand joints")
        items = []
        for j, value in enumerate(row):
            action = RobotAction(
                robot.robot_id,
                self.action_mode,
                tuple(value.tolist()),
                period,
                tuple(robot.hand_joint_names)
                if hand_mode
                else tuple(robot.joint_names)
                if self.action_mode.startswith("joint")
                else (),
                None if widths is None else float(widths[slot.index, j, 0]),
                hand_joint_names=(
                    tuple(robot.hand_joint_names if hand_names is None else hand_names)
                    if hand is not None
                    else ()
                ),
                hand_positions_rad=(
                    tuple(hand[slot.index, j].tolist()) if hand is not None else ()
                ),
            )
            items.append(action)
        reference = payload.get("delta_reference")
        if self.action_mode.endswith("delta") and len(items) > 1 and reference != "chunk_start":
            raise ValueError("multi-action deltas require delta_reference=chunk_start")
        if len(items) > slot.actions.max_chunk_actions:
            raise ValueError("chunk exceeds action buffer limit")
        chunk = {"actions": items, "delta_reference": reference}
        key = uuid4().hex
        resolved = slot.actions.validate_chunk(chunk, slot.world_state, chunk_id=key)
        chunks.append((key, reference, resolved))
    keys = []
    for slot, chunk in zip(self.slots, chunks):
        key = chunk[0] if chunk is not None else None
        if chunk is not None:
            _, reference, resolved = chunk
            slot.actions._enqueue_chunk(
                resolved, slot.world_state, chunk_id=key, delta_reference=reference
            )
        keys.append(key)
    return keys, values.shape[1]


def _submit_arm_chunks(self, payload):
    import numpy as np

    from ruabench.env.planner.actions import RobotAction

    if set(payload) - {"arms", "delta_reference"}:
        raise ValueError("unknown named-arm action fields")
    arms = payload.get("arms", {})
    if not isinstance(arms, dict) or not arms or set(arms) - self.slots[0].world.robots.keys():
        raise ValueError("actions must name configured arms")
    arm_fields = {
        "kind",
        "values",
        "gripper_width_m",
        "hand_positions_rad",
        "hand_positions",
    }
    if any(
        not isinstance(body, dict)
        or "values" not in body
        or set(body) - arm_fields
        or {"hand_positions_rad", "hand_positions"} <= body.keys()
        for body in arms.values()
    ):
        raise ValueError("invalid named-arm action fields or duplicate hand targets")
    arrays = {name: np.asarray(body["values"], dtype=float) for name, body in arms.items()}
    lengths = {a.shape[1] for a in arrays.values() if a.ndim == 3}
    if len(lengths) != 1 or any(
        a.ndim != 3 or a.shape[0] != len(self.slots) for a in arrays.values()
    ):
        raise ValueError("arm chunks require matching [N,T,D] shapes")
    count = next(iter(lengths))
    if count == 0:
        raise ValueError("arm chunks require at least one action")
    widths = {
        name: np.asarray(body["gripper_width_m"], dtype=float)
        for name, body in arms.items()
        if "gripper_width_m" in body
    }
    if any(w.shape != (len(self.slots), count, 1) for w in widths.values()):
        raise ValueError("gripper widths require [N,T,1]")
    hands = {}
    for name, body in arms.items():
        field = "hand_positions_rad" if "hand_positions_rad" in body else "hand_positions"
        if field not in body:
            continue
        robot = self.slots[0].world.robots[name]
        hand = np.asarray(body[field], dtype=float)
        expected_shape = (len(self.slots), count, len(robot.hand_joint_names))
        if robot.supports_gripper_width or hand.shape != expected_shape:
            raise ValueError("named hand targets require [N,T,H] and a dexterous hand")
        hands[name] = hand
    ready = []
    for slot in self.slots:
        if not slot.active:
            ready.append(None)
            continue
        chunk = {"arms": {}}
        for name, array in arrays.items():
            robot = slot.world.robots[name]
            kind = arms[name].get("kind", self.action_mode)
            hand = hands.get(name)
            hand_names = tuple(robot.hand_joint_names) if hand is not None else ()
            chunk["arms"][name] = {
                "actions": [
                    RobotAction(
                        name,
                        kind,
                        tuple(row.tolist()),
                        1 / self.config.run.control_hz,
                        tuple(robot.joint_names) if kind.startswith("joint") else (),
                        None if name not in widths else float(widths[name][slot.index, i, 0]),
                        hand_joint_names=hand_names,
                        hand_positions_rad=(
                            tuple(hand[slot.index, i].tolist()) if hand is not None else ()
                        ),
                    )
                    for i, row in enumerate(array[slot.index])
                ],
                "delta_reference": payload.get("delta_reference"),
            }
        key = uuid4().hex
        ready.append((key, slot.actions.validate_chunk(chunk, slot.world_state, chunk_id=key)))
    for slot, item in zip(self.slots, ready):
        if item is not None:
            slot.actions._enqueue_chunk(
                item[1],
                slot.world_state,
                chunk_id=item[0],
                delta_reference=payload.get("delta_reference"),
            )
    return [item[0] if item else None for item in ready], count


def build_action_controllers(self, *, emit=None, agent_process):
    if any(len(getattr(slot.world, "robots", ())) > 1 for slot in self.slots):
        return self._named_build_action_controllers(emit=emit)
    from omegaconf import OmegaConf

    settings = self.config.environment
    from ruabench.env.planner.actions import ActionController
    from ruabench.env.planner.curobo import ProcessIK

    emit_event = emit or self.event

    for slot in self.slots:
        motion_config = OmegaConf.to_container(settings.robot.motion, resolve=True)
        skip_ik = (
            os.environ.get(
                "RUABENCH_SKIP_UNUSED_IK", os.environ.get("RUABENCH_EXP_SKIP_UNUSED_IK", "1")
            )
            != "0"
            and self.config.policy.kind == "vla"
            and getattr(self, "action_mode", None) == "joint_abs"
        )
        ik = getattr(slot, "ik", None)
        if (
            not skip_ik
            and ik is None
            and motion_config["device"] is not None
            and (not self._manual or self.action_mode.startswith("ee"))
        ):
            ik = self.session.own(
                ProcessIK(
                    motion_config,
                    slot.world.robot.description(),
                    slot.output,
                )
            )
            ik.start(current=slot.world.robot.arm_positions())
            slot.ik = ik
        slot.actions = ActionController(
            slot.world.robot,
            slot.motion,
            control_hz=self.config.run.control_hz,
            ik=ik,
            fixed_action_period=self.command_bridge is None,
            # Streamed absolute targets stay continuous despite tracking lag.
            command_start=self.config.policy.kind == "vla",
            allow_joint_abs_outside_limits=(
                (self.factory is not None or self.command_bridge is not None)
                and self.config.policy.kind == "vla"
            ),
            emit=lambda event, s=slot: emit_event(s, **event),
        )
        if self.resource_meter is not None and ik is not None:
            self.resource_meter.pids.add(ik.process.pid)
    if self.factory is not None and not self._manual:
        metered_envs = tuple(slot.index for slot in self.slots if slot.metrics.ledger.enabled)
        self.agent = agent_process(len(self.slots), self.factory, metered_envs=metered_envs)
        if self.resource_meter is not None:
            self.resource_meter.pids.add(self.agent.pid)


def _named_build_action_controllers(self, *, emit=None, agent_process):
    from omegaconf import OmegaConf

    settings = self.config.environment
    from ruabench.env.planner.actions import ActionController
    from ruabench.env.planner.executor import MotionExecutor

    emit_event = emit or self.event
    vla = getattr(getattr(self.config, "policy", None), "kind", None) == "vla"
    eval_hz = (
        getattr(settings.simulation, "eval_hz", settings.simulation.physics_hz)
        or settings.simulation.physics_hz
    )
    settle_max_gap = max(0.02, 1.5 / eval_hz)
    for slot in self.slots:
        motion_config = OmegaConf.to_container(settings.robot.motion, resolve=True)
        controllers = {}
        multiple_arms = len(slot.world.robots) > 1
        for arm_id, robot in slot.world.robots.items():
            if hasattr(slot.motion, "executors"):
                motion = slot.motion.executors[arm_id]
            elif robot is slot.world.robot:
                motion = slot.motion
            else:
                motion = MotionExecutor(
                    robot, None, None, motion_config, settle_max_gap=settle_max_gap
                )
            ik = slot.iks.get(arm_id)
            needs_ik = self.action_mode.startswith("ee") or (not self._manual and not multiple_arms)
            start_ik = (
                partial(self._start_action_ik, slot, arm_id, motion_config)
                if motion_config["device"] is not None and motion_config.get("python")
                else None
            )
            if ik is None and needs_ik and start_ik is not None:
                ik = start_ik()
            emit_action = (
                (lambda event, s=slot, arm=arm_id: emit_event(s, **{**event, "arm_id": arm}))
                if multiple_arms
                else (lambda event, s=slot: emit_event(s, **event))
            )
            controllers[arm_id] = ActionController(
                robot,
                motion,
                control_hz=self.config.run.control_hz,
                ik=ik,
                start_ik=start_ik,
                fixed_action_period=self.command_bridge is None,
                command_start=not multiple_arms and vla,
                gripper_from_previous_target=multiple_arms,
                allow_joint_abs_outside_limits=(
                    (self.factory is not None or self.command_bridge is not None) and vla
                ),
                emit=emit_action,
            )
        slot.actions = (
            ArmActions(controllers) if multiple_arms else next(iter(controllers.values()))
        )
    if self.factory is not None and not self._manual:
        metered_envs = tuple(slot.index for slot in self.slots if slot.metrics.ledger.enabled)
        self.agent = agent_process(len(self.slots), self.factory, metered_envs=metered_envs)
        if self.resource_meter is not None:
            self.resource_meter.pids.add(self.agent.pid)


def _update_controls(self, dt, *, physics_dt=None, substeps=1):
    """Apply task devices and robot targets before the shared data write."""
    from ruabench.env.scene.scene_types import BodyWrenchCommand

    step_dt = dt / substeps if physics_dt is None else physics_dt
    batch = getattr(self.interactive_scene, "_ruabench_rigid_state", None)
    if batch is not None and hasattr(batch, "clear_substep_contacts"):
        batch.clear_substep_contacts()
    for slot in self.slots:
        slot.substep_wrenches = ()
        if slot.active:
            contract = task_contract(slot.task)
            update = contract.update_from_snapshot
            if update is None:
                update = slot.task.update
            slot.task._ruabench_decimated_substeps = substeps
            try:
                commands = update(slot.state, dt)
            finally:
                slot.task._ruabench_decimated_substeps = 1
            has_hook = contract.step_substep_forces is not None
            if substeps > 1 and has_hook and commands:
                filtered = tuple(cmd for cmd in commands if not isinstance(cmd, BodyWrenchCommand))
                if filtered:
                    slot.world.apply_devices(filtered)
            else:
                slot.world.apply_devices(commands)
                if substeps > 1 and commands:
                    slot.substep_wrenches = tuple(
                        (slot.world.scene.get(cmd.entity_id), cmd.force_n, cmd.torque_nm)
                        for cmd in commands
                        if isinstance(cmd, BodyWrenchCommand)
                    )
            control = contract.expert_control_robots
            if getattr(self, "expert_enabled", False) and control is not None:
                reason = control(slot.state, slot.world)
                if reason:
                    slot.expert.failure = reason
                    self._check_expert_failure(slot, slot.state["sim_time_s"])
        if hasattr(slot.world, "control_robots"):
            slot.world.control_robots(write=False)
        else:
            slot.world.robot.control(write=False)
        if slot.world.scene.contact_pairs is not None:
            slot.world.scene.contact_pairs.begin_step((self.steps + 1) * step_dt)


def apply_action(self, slot, payload):
    """Route one accepted reply to its environment's existing action or trajectory executor."""
    from ruabench.core.types import GripperGoal, JointTrajectory

    payload = dict(payload)
    if "actions" in payload or "arms" in payload:
        slot.actions.accept_chunk(
            payload,
            slot.world_state,
            chunk_id=f"{slot.episode_id}:{slot.request_id}",
        )
        return None, None
    if slot.actions and slot.actions.chunks:
        raise ValueError("cannot mix a trajectory with active action chunks")
    gripper = payload.pop("gripper_width_m", None)
    if gripper is not None:
        GripperGoal(slot.world.robot.robot_id, gripper)
        if gripper > slot.world.robot.gripper_max_width_m:
            raise ValueError("gripper exceeds native limit")
    trajectory = JointTrajectory(**payload)
    slot.motion.activate_trajectory(trajectory, slot.state)
    if gripper is not None:
        slot.world.robot.set_gripper(gripper)
    return trajectory, gripper
