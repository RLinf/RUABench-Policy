"""Build expert planners and route expert commands and failures."""

from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path

from ruabench.core.state import state_json
from ruabench.core.task_contract import TaskResult, TaskStatus, task_contract
from ruabench.experts.adapters import resolve_expert_adapter
from ruabench.experts.adapters.shared_single_arm import sequence_query_source
from ruabench.experts.sequence import SkillSequence
from ruabench.runner.recording.reporting import forfeited_expert_metrics


def _offline_manual_expert(self):
    return self._offline and self._manual and self.factory is None and self.command_bridge is None


def _expert_state_rows(self):
    if (
        not self._initialized
        or not self._offline_manual_expert()
        or os.environ.get("RUABENCH_OFFLINE_EXPERT_STATE") != "1"
    ):
        raise RuntimeError("measured state requires an offline scripted expert replay")
    return [state_json(slot.state) for slot in self.slots]


def build_experts(self):
    if any(len(getattr(slot.world, "robots", ())) > 1 for slot in self.slots):
        return self._named_build_experts()
    from omegaconf import OmegaConf

    from ruabench.env.planner.curobo import PlannerPool, PlanningGeometryCache, PlanningScene
    from ruabench.env.planner.executor import MotionExecutor

    config = OmegaConf.to_container(self.config.environment.robot.motion, resolve=True)
    if getattr(self.config.run, "expert_position_only", False):
        config["expert_velocity_feedforward"] = False
    renderer_role = (self.device_roles or {}).get("renderer") or {}
    planner_role = (self.device_roles or {}).get("planner") or {}
    render_id = (
        (renderer_role.get("pci_bus_id") or renderer_role.get("cuda_uuid") or "")
        .removeprefix("GPU-")
        .lower()
        if self.config.environment.camera.enabled
        else ""
    )
    planner_id = (
        (planner_role.get("pci_bus_id") or planner_role.get("cuda_uuid") or "")
        .removeprefix("GPU-")
        .lower()
    )
    self._shared_render_planner_gpu = bool(
        not self._offline and render_id and render_id == planner_id
    )
    effective_replicas = 1 if self._shared_render_planner_gpu else self.planner_replicas
    # Shared or retained workers may see a new scene under the realtime clock.
    self.planner_pool = PlannerPool(
        {
            **config,
            "_compact_mesh_cache": self._single_use_run and len(self.slots) == 1,
            "_shared_render_gpu": self._shared_render_planner_gpu,
        },
        replicas=effective_replicas,
        profile=self.profiled,
    )
    cache_dir = config.get("cache_dir")
    self.planning_geometry_cache = PlanningGeometryCache(
        self.output / "planning_geometry",
        persistent_directory=Path(cache_dir) / "planning_geometry" if cache_dir else None,
    )
    for slot in self.slots:
        scene = PlanningScene(
            slot.world,
            slot.output,
            compact_attachment_cover=config.get("compact_attachment_cover", False),
            geometry_cache=self.planning_geometry_cache,
        )
        handle = self.planner_pool.handle(slot.index, slot.world.robot.description(), slot.output)
        eval_hz = (
            getattr(
                self.config.environment.simulation,
                "eval_hz",
                self.config.environment.simulation.physics_hz,
            )
            or self.config.environment.simulation.physics_hz
        )
        slot.motion = MotionExecutor(
            slot.world.robot,
            handle,
            scene,
            config,
            emit=lambda event, s=slot: self.expert_event(s, event),
            settle_max_gap=max(0.02, 1.5 / eval_hz),
        )
        slot.motion._skip_joint_target_event = True
        handle.start(scene(slot.world_state), slot.world.robot.arm_positions())
        actual = handle.metadata["cuda_device_uuid"].removeprefix("GPU-").lower()
        expected = self.device_roles["planner"]["cuda_uuid"].removeprefix("GPU-").lower()
        if actual != expected:
            raise RuntimeError("planner initialized a different physical CUDA device")
        if self.resource_meter is not None:
            self.resource_meter.pids.add(handle.process.pid)
        adapter = resolve_expert_adapter(slot.task)
        slot.expert = SkillSequence(
            slot.config.expert, task=sequence_query_source(slot.task, adapter)
        )
        slot.expert.reset(slot.state)
        slot.expert_finished = False


def _named_build_experts(self):
    from omegaconf import OmegaConf

    from ruabench.env.planner.curobo import PlannerPool, PlanningGeometryCache, PlanningScene

    config = OmegaConf.to_container(self.config.environment.robot.motion, resolve=True)
    capabilities = resolve_expert_adapter(self.slots[0].task).capabilities()
    factory = capabilities.sequence_factory
    if factory is None:
        factory = SkillSequence
    if not getattr(factory, "requires_planner", True):
        for slot in self.slots:
            slot.motion = self._expert_motion(slot)
            self._reset_expert(slot)
            slot.expert_finished = False
        return
    renderer_role = (self.device_roles or {}).get("renderer") or {}
    planner_role = (self.device_roles or {}).get("planner") or {}
    render_id = (
        (renderer_role.get("pci_bus_id") or renderer_role.get("cuda_uuid") or "")
        .removeprefix("GPU-")
        .lower()
        if self.config.environment.camera.enabled
        else ""
    )
    planner_id = (
        (planner_role.get("pci_bus_id") or planner_role.get("cuda_uuid") or "")
        .removeprefix("GPU-")
        .lower()
    )
    self._shared_render_planner_gpu = bool(
        not self._offline and render_id and render_id == planner_id
    )
    effective_replicas = 1 if self._shared_render_planner_gpu else self.planner_replicas
    # Shared or retained workers may see a new scene under the realtime clock.
    self.planner_pool = PlannerPool(
        {
            **config,
            "_compact_mesh_cache": self._single_use_run and len(self.slots) == 1,
            "_shared_render_gpu": self._shared_render_planner_gpu,
            "_render_view_count": (
                len(self.renderer.view_names) if self.renderer is not None else 0
            ),
        },
        replicas=effective_replicas,
        profile=self.profiled,
        robots=(
            [arm.description() for arm in self.slots[0].world.robots.values()]
            if capabilities.peer_motion_guard is not None
            else None
        ),
    )
    cache_dir = config.get("cache_dir")
    self.planning_geometry_cache = PlanningGeometryCache(
        self.output / "planning_geometry",
        persistent_directory=Path(cache_dir) / "planning_geometry" if cache_dir else None,
    )
    from ruabench.core.state import for_arm
    from ruabench.env.planner.arms import ArmWorld

    for slot in self.slots:
        guard = resolve_expert_adapter(slot.task).capabilities().peer_motion_guard
        planners = {}
        for arm_index, (arm_id, robot) in enumerate(slot.world.robots.items()):
            arm_output = (
                slot.output if len(slot.world.robots) == 1 else slot.output / "arms" / arm_id
            )
            arm_output.mkdir(parents=True, exist_ok=True)
            scene = PlanningScene(
                ArmWorld(slot.world, arm_id),
                arm_output,
                robot_id=arm_id if guard is not None else None,
                compact_attachment_cover=config.get("compact_attachment_cover", False),
                geometry_cache=self.planning_geometry_cache,
            )
            handle = self.planner_pool.handle(
                slot.index * len(slot.world.robots) + arm_index,
                robot.description(),
                arm_output,
            )
            planners[arm_id] = (handle, scene)
            held = next(
                (
                    name
                    for name, item in slot.world_state["entities"].items()
                    if item.get("grasped_by") == arm_id
                    and item.get("grasped_source") == "bilateral_contact"
                ),
                None,
            )
            initial_scene = scene(
                for_arm(slot.world_state, arm_id),
                held=held,
                contacts=((held, robot.finger_links),) if held else (),
            )
            handle.start(initial_scene, robot.arm_positions())
            actual = handle.metadata["cuda_device_uuid"].removeprefix("GPU-").lower()
            expected = self.device_roles["planner"]["cuda_uuid"].removeprefix("GPU-").lower()
            if actual != expected:
                raise RuntimeError("planner initialized a different physical CUDA device")
            if self.resource_meter is not None:
                self.resource_meter.pids.add(handle.process.pid)
        slot.motion = self._expert_motion(slot, planners)
        self._reset_expert(slot)
        slot.expert_finished = False


def _expert_motion(self, slot, planners=None):
    from omegaconf import OmegaConf

    from ruabench.env.planner.arms import ArmMotion
    from ruabench.env.planner.executor import MotionExecutor

    config = OmegaConf.to_container(self.config.environment.robot.motion, resolve=True)
    if self.config.run.get("expert_position_only", False):
        config["expert_velocity_feedforward"] = False
    planners = planners or {}
    eval_hz = (
        getattr(
            self.config.environment.simulation,
            "eval_hz",
            self.config.environment.simulation.physics_hz,
        )
        or self.config.environment.simulation.physics_hz
    )
    settle_max_gap = max(0.02, 1.5 / eval_hz)
    executors = {
        name: MotionExecutor(
            robot,
            *planners.get(name, (None, None)),
            config,
            emit=lambda event, arm=name: self.expert_event(slot, {**event, "arm_id": arm}),
            settle_max_gap=settle_max_gap,
        )
        for name, robot in slot.world.robots.items()
    }
    for executor in executors.values():
        executor._skip_joint_target_event = True
    capabilities = resolve_expert_adapter(slot.task).capabilities()
    return ArmMotion(executors, recover_per_arm=capabilities.recover_per_arm)


def _reset_expert(slot):
    adapter = resolve_expert_adapter(slot.task)
    capabilities = adapter.capabilities()
    factory = capabilities.sequence_factory
    if factory is None:
        slot.expert = SkillSequence(
            slot.config.expert, task=sequence_query_source(slot.task, adapter)
        )
    else:
        slot.expert = factory(slot.config.expert, task=slot.task)
    slot.expert.reset(slot.state)
    prepare = getattr(slot.expert, "prepare_geometry", None)
    if prepare is not None:
        prepare(slot)
    guard = capabilities.peer_motion_guard
    if guard is not None:
        slot.expert.safety = guard(slot)
        slot.expert.pending = {}


def expert_event(self, slot, event):
    if event["type"] == "joint_target":
        return
    if event["type"] == "motion_planned":
        motion = (
            slot.motion.executors[event["arm_id"]]
            if hasattr(slot.motion, "executors")
            else slot.motion
        )
        reply = motion.planner.last_reply
        if "planner_returned_s" in reply:
            slot.delays.append(time.monotonic() - reply["planner_returned_s"])
            slot.inference_times.append(reply["planner_returned_s"] - reply["planner_started_s"])
    self.event(slot, **event)


def _advance_expert_motion(slot):
    if slot.motion.scene is not None:
        slot.motion.scene.observe_support_contacts(slot.world_state)
    slot.motion.update(slot.world_state)


def request_expert(self, slot, now):
    if len(getattr(getattr(slot, "world", None), "robots", ())) > 1:
        return self._named_request_expert(slot, now)
    from ruabench.core.types import EEGoal, Pose

    if not slot.active or slot.action_source_stopped:
        return
    self._advance_expert_motion(slot)
    if getattr(self, "expert_on_control_clock", False) and self.steps % self.control_steps:
        return
    if slot.expert_finished:
        return
    if (
        not getattr(self, "_offline", True)
        and slot.motion.status in ("planning", "executing")
        and not slot.motion.contact_arrived
        and self.eval_decimation < 4
        and (self.steps & 3) != 0
    ):
        return
    decision = slot.expert.step(slot.state, slot.motion.feedback(slot.world_state))
    if decision.gripper_closing_effort_n is not None and not getattr(
        getattr(getattr(self, "config", None), "run", None), "expert_position_only", False
    ):
        slot.motion.set_gripper_closing_effort(decision.gripper_closing_effort_n)
    if decision.action == "cancel":
        slot.motion.cancel(reason=decision.reason)
        self.event(slot, type="motion_cancelled", reason=decision.reason, sim_time_s=now)
    elif decision.action == "submit":
        if decision.gripper_width_m is not None:
            slot.motion.set_gripper(decision.gripper_width_m)
        if decision.goal is not None:
            goal = decision.goal
            if isinstance(goal, EEGoal):
                goal = replace(
                    goal,
                    pose=Pose(
                        tuple(a + b for a, b in zip(goal.pose.position_m, slot.offset)),
                        goal.pose.orientation_wxyz,
                    ),
                )
            slot.motion.submit(
                goal,
                slot.world_state,
                contacts=decision.contacts,
                held=decision.held,
                **(
                    {"arrival_time_s": decision.arrival_time_s}
                    if decision.arrival_time_s is not None
                    else {}
                ),
            )
    elif decision.action == "tool":
        entity_id, speed, duration = decision.tool_command
        slot.world.command_tool(entity_id, speed, duration)
        self.event(
            slot,
            type="tool_command",
            entity_id=entity_id,
            speed_m_s=speed,
            duration_s=duration,
            sim_time_s=now,
        )
    elif decision.action == "finish":
        slot.expert_finished = True
        if decision.reason:
            slot.expert.failure = decision.reason
        elif resolve_expert_adapter(slot.task).capabilities().run_to_task_terminal:
            self.stop_action_source(slot)
    self._check_expert_failure(slot, now)


def _named_request_expert(self, slot, now):
    if not slot.active or getattr(slot, "action_source_stopped", False):
        return
    self._advance_expert_motion(slot)
    if getattr(slot.motion, "recover_per_arm", False) and slot.motion.status == "failed":
        self._check_expert_failure(slot, now, observed=True)
        if not slot.active or getattr(slot, "action_source_stopped", False):
            return
    if bool(getattr(self, "expert_on_control_clock", False)) and self.steps % self.control_steps:
        return
    if slot.expert_finished:
        return
    if (
        len(slot.motion.executors) == 1
        and not getattr(self, "_offline", True)
        and slot.motion.status in ("planning", "executing")
        and not slot.motion.contact_arrived
        and self.eval_decimation < 4
        and (self.steps & 3) != 0
    ):
        return
    observed_failure = slot.motion.status == "failed"
    capabilities = resolve_expert_adapter(slot.task).capabilities()
    timed = capabilities.peer_motion_guard is not None
    if timed:
        pending = slot.expert.pending
        blocked_robot_ids = set(pending)
        if pending and all(m.status != "planning" for m in slot.motion.executors.values()):
            arm_id = next(iter(pending))
            self._dispatch_expert_command(slot, arm_id, pending.pop(arm_id), now)
        feedback = slot.motion.feedback(slot.world_state)
        decision = slot.expert.step(
            slot.state, feedback, robot_feedback=feedback, blocked_robot_ids=blocked_robot_ids
        )
    else:
        decision = slot.expert.step(slot.state, slot.motion.feedback(slot.world_state))
    commands = (
        decision.arms
        if decision.arms is not None
        else {slot.expert.active_arm_id or slot.world.robot.robot_id: decision}
    )
    slot.motion.validate_frame(commands)
    if decision.status == "failed" or slot.expert.failure:
        if not self.config.run.get("expert_position_only", False):
            for name, command in commands.items():
                if command.gripper_closing_effort_n is not None:
                    slot.motion.executors[name].set_gripper_closing_effort(
                        command.gripper_closing_effort_n
                    )
        slot.motion.cancel(reason=decision.reason or slot.expert.failure)
    else:
        for name, command in commands.items():
            if (
                timed
                and command.goal is not None
                and any(
                    m.status == "planning"
                    for peer, m in slot.motion.executors.items()
                    if peer != name
                )
            ):
                pending[name] = command
            else:
                self._dispatch_expert_command(slot, name, command, now)
    if decision.action == "finish":
        slot.expert_finished = True
        if decision.reason:
            slot.expert.failure = decision.reason
        elif capabilities.run_to_task_terminal:
            self.stop_action_source(slot)
    self._check_expert_failure(slot, now, observed=observed_failure)


def _dispatch_expert_command(self, slot, arm_id, decision, now):
    from ruabench.core.state import for_arm
    from ruabench.core.types import EEGoal, Pose

    motion = slot.motion.executors[arm_id]
    effort = (
        None
        if self.config.run.get("expert_position_only", False)
        else decision.gripper_closing_effort_n
    )
    if decision.action == "setpoint":
        motion.set_joint_target(decision.goal, now)
        if decision.gripper_width_m is not None:
            motion.set_gripper(decision.gripper_width_m)
        if effort is not None:
            motion.set_gripper_closing_effort(effort)
        return
    state = for_arm(slot.world_state, arm_id)
    if resolve_expert_adapter(slot.task).capabilities().peer_motion_guard is not None:
        from ruabench.experts.robot_state import robot_view

        state = robot_view(slot.world_state, arm_id)
        reservations = {}
        for peer, executor in slot.motion.executors.items():
            if peer != arm_id:
                robot = state["robots"][peer]
                positions = [
                    robot["joint_pos"][robot["joint_names"].index(j)]
                    for j in executor.robot.joint_names
                ]
                reservations[peer] = dict(
                    path_joint_positions=[positions],
                    source_status=executor.status,
                    command_id=executor.sequence,
                    margin_m=0.04,
                )
        state.update(_parallel_robots=list(slot.motion.executors), _peer_reservations=reservations)
    if effort is not None:
        motion.set_gripper_closing_effort(effort)
    if decision.action == "cancel":
        motion.cancel(reason=decision.reason)
        self.event(
            slot, type="motion_cancelled", reason=decision.reason, sim_time_s=now, arm_id=arm_id
        )
    elif decision.action == "submit":
        if decision.gripper_width_m is not None:
            motion.set_gripper(decision.gripper_width_m)
        if decision.goal is not None:
            goal = decision.goal
            if isinstance(goal, EEGoal):
                goal = replace(
                    goal,
                    pose=Pose(
                        tuple(a + b for a, b in zip(goal.pose.position_m, slot.offset)),
                        goal.pose.orientation_wxyz,
                    ),
                )
            motion.submit(
                goal,
                state,
                contacts=decision.contacts,
                held=decision.held,
                **(
                    {"arrival_time_s": decision.arrival_time_s}
                    if decision.arrival_time_s is not None
                    else {}
                ),
            )
    elif decision.action == "tool":
        entity_id, speed, duration = decision.tool_command
        slot.world.command_tool(entity_id, speed, duration)
        self.event(
            slot,
            type="tool_command",
            entity_id=entity_id,
            speed_m_s=speed,
            duration_s=duration,
            sim_time_s=now,
            arm_id=arm_id,
        )


def _check_expert_failure(self, slot, now, observed=False):
    if not getattr(slot, "active", True) or getattr(slot, "action_source_stopped", False):
        return
    # submit() can reject a plan before the next expert step. Clearing it
    # here makes the skill reissue the same goal forever. The slot is a
    # slotted object, so the latch lives on the environment.
    deferred = getattr(self, "_defer_motion_failure", None)
    if deferred is None:
        deferred = self._defer_motion_failure = set()
    key = id(slot)
    multi_arm = len(getattr(getattr(slot, "world", None), "robots", ())) > 1
    if multi_arm and slot.motion.status == "failed" and not slot.expert.failure and not observed:
        deferred.add(key)
        return
    if key in deferred and not observed:
        return
    deferred.discard(key)
    if slot.motion.status == "failed" and not slot.expert.failure:
        recover = getattr(slot.expert, "recover_motion_failure", None)
        retry = recover(slot.state, slot.motion.feedback(slot.world_state)) if recover else None
        if multi_arm and retry is not None and getattr(slot.motion, "recover_per_arm", False):
            commands = retry.arms
            if commands is None and retry.action == "cancel":
                arm = slot.expert.active_arm_id or slot.world.robot.robot_id
                commands = {arm: retry}
            if commands:
                slot.motion.validate_frame(commands)
                for arm, command in commands.items():
                    self._dispatch_expert_command(slot, arm, command, now)
                retry = None
        if retry is not None and retry.action == "cancel":
            cancel_failed = getattr(slot.motion, "cancel_failed", None)
            if (
                multi_arm
                and cancel_failed is not None
                and any(
                    executor.status == "failed"
                    for executor in getattr(slot.motion, "executors", {}).values()
                )
            ):
                cancel_failed(reason=retry.reason)
            else:
                cancelled = slot.motion.sequence
                slot.motion.cancel(reason=retry.reason)
                self.event(
                    slot,
                    type="motion_cancelled",
                    command_id=cancelled,
                    reason=retry.reason,
                    sim_time_s=now,
                )
    if slot.expert.failure or slot.motion.status == "failed":
        reason = slot.expert.failure or slot.motion.error
        self.event(slot, type="expert_failed", reason=reason, sim_time_s=now)
        if resolve_expert_adapter(slot.task).capabilities().run_to_task_terminal:
            slot.expert.failure = reason
            slot.expert_finished = True
            self.stop_action_source(slot)
            return

        outcome = "expert_failed"
        previous = (
            getattr(slot, "result", None)
            if task_contract(slot.task).retain_partial_score_on_expert_failure or multi_arm
            else None
        )
        # Ordinary success is final. Tasks that explicitly continue their
        # expert after success retain their existing final-verification rule.
        provisional = getattr(self, "finish_expert_after_success", False)
        if previous is not None and previous.status == TaskStatus.SUCCESS and not provisional:
            outcome = str(previous.status)
        elif task_contract(slot.task).expert_failure_is_task_failure:
            metrics = (
                dict(previous.metrics)
                if previous is not None
                else forfeited_expert_metrics(getattr(slot, "result", None))
            )
            score = previous.score if previous is not None else 0
            if score == 100:
                # A provisional success must lose completion credit on
                # expert failure. Retain only explicitly reported partials;
                # an unstructured 100 has no recoverable partial breakdown.
                completion = {"score_completion"}
                if multi_arm:
                    completion.update(("score_native", "score_completion_adjustment"))
                partials = {
                    key: value
                    for key, value in metrics.items()
                    if key.startswith("score_") and key not in completion
                }
                if (
                    all(value.__class__ is int and value >= 0 for value in partials.values())
                    and sum(partials.values()) < 100
                ):
                    score = sum(partials.values())
                else:
                    score = 0
                    metrics.update(dict.fromkeys(partials, 0))
                metrics["score_completion"] = 0
                if multi_arm:
                    metrics.update(dict.fromkeys(completion & metrics.keys(), 0))
                    for key in ("subtask_native", "subtask_completion"):
                        if key in metrics:
                            metrics[key] = False
            slot.result = TaskResult(
                TaskStatus.FAILURE,
                reason,
                metrics=metrics,
                score=score,
            )
        else:
            slot.result = slot.task.evaluate(slot.state)
            if slot.result.status != TaskStatus.RUNNING:
                outcome = str(slot.result.status)
        self.finish_slot(slot, outcome)


class ExpertPolicy:
    """Thin policy wrapper driving expert setup, stepping, events, and slot reset."""

    def __init__(self, env):
        self.env = env

    def build(self):
        return build_experts(self.env)

    def reset_slot(self, slot):
        return _reset_expert(slot)

    def step(self, slot, now):
        return request_expert(self.env, slot, now)

    def on_event(self, slot, event):
        return expert_event(self.env, slot, event)

    def offline_manual(self) -> bool:
        return bool(_offline_manual_expert(self.env))

    def state_rows(self):
        return _expert_state_rows(self.env)
