"""Drive physics, control scheduling, realtime guards and per-episode clocks."""

from __future__ import annotations

import gc
import math
import os
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ruabench.core.clock import RealtimeOverrun as RealtimeOverrun
from ruabench.core.clock import SimulationClock
from ruabench.core.task_contract import task_contract
from ruabench.env.planner.action_chunks import is_policy_finish
from ruabench.task.shared.scoring import task_score_weights


@dataclass
class _TimingSignal:
    warning_s: float
    grace_s: float
    reason: str
    peak_s: float = 0.0
    started_s: float | None = None
    intervals: list[dict] = field(default_factory=list)

    @property
    def hard_s(self):
        return self.warning_s + self.grace_s

    def remaining_grace_s(self, now_s):
        if self.started_s is None:
            return float("inf")
        return max(0.0, self.started_s + self.grace_s - now_s)

    def check(self, value_s, now_s):
        self.peak_s = max(self.peak_s, value_s)
        if value_s <= self.warning_s:
            if self.started_s is not None:
                self._end(now_s, "recovered")
            return
        if self.started_s is None:
            self.started_s = now_s
            self.intervals.append({"started_s": now_s, "peak_s": value_s})
        else:
            interval = self.intervals[-1]
            interval["peak_s"] = max(interval["peak_s"], value_s)
        if value_s > self.hard_s:
            self._end(now_s, "hard_limit")
            raise RealtimeOverrun(self.reason, value_s, self.hard_s)
        if self.remaining_grace_s(now_s) <= 0:
            duration_s = now_s - self.started_s
            self._end(now_s, "sustained_overrun")
            raise RealtimeOverrun(self.reason, duration_s, self.grace_s)

    def _end(self, now_s, outcome):
        self.intervals[-1].update(duration_s=now_s - self.started_s, outcome=outcome)
        self.started_s = None

    def report(self, epoch, now_s):
        incidents = []
        for interval in self.intervals:
            entry = interval.copy()
            started_s = entry.pop("started_s")
            entry["wall_offset_s"] = max(0.0, started_s - epoch)
            if "duration_s" not in entry:
                entry.update(duration_s=max(0.0, now_s - started_s), outcome="episode_ended")
            incidents.append(entry)
        return {
            "warning_s": self.warning_s,
            "hard_s": self.hard_s,
            "peak_s": self.peak_s,
            "incidents": incidents,
        }


class RealtimeGuard:
    def __init__(self, *, lag_warning_s, image_warning_s, grace_s):
        self.clock = _TimingSignal(lag_warning_s, grace_s, "realtime_clock_overrun")
        self.image = _TimingSignal(image_warning_s, grace_s, "realtime_image_timeout")
        self.grace_s = grace_s
        self.enabled = False

    @property
    def soft_lag_s(self):
        return self.clock.warning_s

    @property
    def soft_image_s(self):
        return self.image.warning_s

    @property
    def hard_lag_s(self):
        return self.clock.hard_s

    @property
    def hard_image_s(self):
        return self.image.hard_s

    def check_lag(self, lag_s, now_s):
        if self.enabled:
            self.clock.check(lag_s, now_s)

    def check_image(self, age_s, now_s):
        if self.enabled:
            self.image.check(age_s, now_s)

    def remaining_lag_grace_s(self, now_s):
        return self.clock.remaining_grace_s(now_s)

    def remaining_image_grace_s(self, now_s):
        return self.image.remaining_grace_s(now_s)

    def exclude_setup(self, duration_s):
        # The environment advances its pacing epoch by this same untimed duration.
        for signal in (self.clock, self.image):
            for incident in signal.intervals:
                incident["started_s"] += duration_s
            if signal.started_s is not None:
                signal.started_s += duration_s

    def clear_history(self):
        for signal in (self.clock, self.image):
            signal.started_s = None
            signal.intervals.clear()
            signal.peak_s = 0.0

    def image_ready(self, frame, now_s):
        return not self.enabled or (
            self.image.started_s is None
            and frame is not None
            and now_s - frame["snapshot_s"] <= self.image.warning_s
        )

    def report(self, epoch, now_s):
        return {
            "grace_s": self.grace_s,
            "clock": self.clock.report(epoch, now_s),
            "image": self.image.report(epoch, now_s),
        }


def _resolve_eval_decimation(self):
    physics_hz = self.config.environment.simulation.physics_hz
    raw_eval_hz = getattr(self.config.environment.simulation, "eval_hz", physics_hz)
    eval_hz = physics_hz if raw_eval_hz is None else raw_eval_hz
    tactile = getattr(self.config.environment.simulation, "tactile_feedback", False)
    decimation = 1 if tactile else max(1, physics_hz // eval_hz)
    self.eval_decimation = decimation
    self.effective_eval_decimation = 1 if getattr(self, "expert_enabled", False) else decimation
    return decimation


def _step_physics(self, dt, *, substeps=1):
    """Advance the shared simulation for `substeps` physics steps, then refresh state once."""
    batch = getattr(self.interactive_scene, "_ruabench_rigid_state", None)
    replay = getattr(self, "replay", None)
    recorder = getattr(self, "dataset_recorder", None)
    if recorder is None:
        recorder = self.replay_recorder
    # Resolve compatibility only once per batch, outside the inner physics steps.
    task_slots = (
        tuple((slot, task_contract(slot.task)) for slot in self.slots) if substeps > 1 else ()
    )
    for sub in range(substeps):
        if sub > 0:
            sub_now = self.steps * dt
            for slot in self.slots:
                if slot.active:
                    if replay is not None:
                        replay.apply(self.steps, slot.world)
                    elif (
                        slot.actions is not None
                        and (slot.actions.chunks or slot.actions.started)
                        and hasattr(slot.actions, "step_substep_targets")
                    ):
                        slot.actions.step_substep_targets(sub_now)
                    elif slot.motion is not None and hasattr(slot.motion, "step_joint_target"):
                        slot.motion.step_joint_target(sub_now)
                if hasattr(slot.world, "control_robots"):
                    slot.world.control_robots(write=False)
                else:
                    slot.world.robot.control(write=False)
        if substeps > 1:
            for slot, contract in task_slots:
                if not slot.active:
                    continue
                hook = contract.step_substep_forces
                if hook is not None:
                    if len(getattr(slot.world, "robots", ())) > 1:
                        slot.world.scene._ruabench_robots = slot.world.robots
                    hook(slot.world.scene, dt)
                elif sub > 0 and slot.substep_wrenches:
                    for obj, force_n, torque_nm in slot.substep_wrenches:
                        body = obj.body
                        if getattr(body, "_ruabench_refresh_batched_wrench_pose", False):
                            body.update(dt)
                        obj.apply_wrench(force_n, torque_nm)
        if recorder is not None:
            recorder.command(self.slots[0].world, self.steps * dt)
        self.interactive_scene.write_data_to_sim()
        if batch is not None and hasattr(batch, "invalidate_substep_cache"):
            batch.invalidate_substep_cache()
        self.sim.step(render=False)
        self.steps += 1
        if substeps > 1:
            if sub < substeps - 1:
                if batch is not None and hasattr(batch, "accumulate_substep_contacts"):
                    batch.accumulate_substep_contacts()
            elif (
                batch is not None
                and hasattr(batch, "populate_live_contacts")
                and any(
                    slot.active and contract.step_substep_events is not None
                    for slot, contract in task_slots
                )
            ):
                batch.populate_live_contacts()
            for slot, contract in task_slots:
                if not slot.active:
                    continue
                # A hook can read the just-completed step's collider pairs.
                event_hook = contract.step_substep_events
                if event_hook is not None:
                    event_hook(slot.world.scene, dt, (self.steps - slot.start_step) * dt)
                if sub < substeps - 1 and slot.world.scene.contact_pairs is not None:
                    advance = getattr(slot.world.scene.contact_pairs, "advance_substep", None)
                    if advance is not None:
                        advance((self.steps + 1) * dt, dt=dt)
    self._update_state(dt, process_dt=dt * substeps)
    for slot in self.slots:
        slot.world.steps = self.steps


def stop_action_source(self, slot):
    """Hold the current pose and grip while physics and judging continue."""
    if getattr(slot, "action_source_stopped", False):
        return
    slot.action_source_stopped = True
    recorder = getattr(self, "dataset_recorder", None) or getattr(self, "replay_recorder", None)
    if recorder is not None and recorder.save_replay:
        recorder.action_source_stopped_step = self.steps
    replay_recorder = getattr(self, "replay_recorder", None)
    if replay_recorder is not None:
        replay_recorder.action_source_stopped_step = self.steps
    slot.in_flight = False
    slot.pending = None
    if slot.actions is not None:
        slot.actions.cancel(preserve_grip=True)
    elif slot.motion is not None:
        slot.motion.cancel(reason="action_source_stopped")


def request(self, slot, now):
    if self.expert_enabled:
        return
    if self.agent is None:
        return
    if (
        getattr(slot, "action_source_stopped", False)
        or slot.in_flight
        or slot.pending
        or not slot.active
        or not self.visual_observation_ready()
        or (
            not slot.actions.ready_for_observation
            if slot.actions and (slot.actions.started or slot.actions.chunks)
            else slot.motion.status not in {"idle", "succeeded", "cancelled"}
        )
    ):
        return
    completed = slot.actions.completed_sim_time_s if slot.actions else None
    if completed is not None:
        episode_start = slot.start_step / self.config.environment.simulation.physics_hz
        if self.frame_time < episode_start + completed and self._offline_vla:
            # Publish the image already submitted at the end of this chunk
            # before sampling the state for the next one.
            self.renderer.drain(on_frame=self.record_frame)
            self.sync_render_frame()
        if self.frame_time < episode_start + completed:
            return
    request = self.policy_observation(slot, now)
    if self.agent.publish(request):
        slot.metrics.policy_requested(slot.request_id, now)
        slot.in_flight = True
        self.event(
            slot,
            type="inference_requested",
            request_id=slot.request_id,
            sim_time_s=now,
            captured_sim_time_s=self.frame_time,
            capture_started_s=self.camera.capture_started_s,
            capture_finished_s=self.camera.capture_finished_s,
        )


def _policy_factory(self):
    return self._policy_router.factory if self._policy_router is not None else self.factory


def _controller_name(self):
    if self._policy_router is not None:
        return "policy"
    if self.command_bridge is not None:
        return "interactive"
    if self.expert_enabled:
        return "expert"
    if self._manual:
        return "sdk"
    return "policy" if self.factory is not None else "none"


def receive(self):
    video_writer = getattr(self, "video_writer", None)
    on_control_tick = (
        self.renderer is not None or video_writer is not None
    ) and self.steps % self.control_steps == 0
    if video_writer is not None and (self._offline or on_control_tick):
        video_writer.poll()
    if self.renderer is not None:
        if self._offline:
            self.renderer.poll(check_age=False, on_frame=self.record_frame)
            self.sync_render_frame()
        elif self.renderer.pending or on_control_tick:
            if on_control_tick or (
                self.renderer.pending
                and (time.monotonic() - next(iter(self.renderer.pending.values()))) >= 0.016
            ):
                prev_received = self.renderer.received
                self.renderer.poll(on_frame=self.record_frame)
                if self.renderer.received != prev_received:
                    self.sync_render_frame()
    if self.command_bridge is not None:
        if self._policy_router is not None:
            self._policy_router.apply_metrics(self.slots)
        self.command_bridge.service(self)
        return
    if self.expert_enabled and self.planner_pool is not None:
        can_dispatch = True
        max_active = None
        if getattr(self, "_shared_render_planner_gpu", False) and self.renderer is not None:
            max_active = 1
            now_s = time.monotonic()
            pending = self.renderer.pending
            last_done_s = getattr(self.planner_pool, "_last_completed_s", 0.0)
            cooldown_ok = (now_s - last_done_s) >= 0.155
            # Serialize shared-GPU planner execution to 1 active solve at a time and require an
            # empty render queue before dispatching so in-flight frames always drain to 0 backlog.
            can_dispatch = cooldown_ok and len(pending) == 0
        for index, error in self.planner_pool.service(
            release=True, can_dispatch=can_dispatch, max_active=max_active
        ):
            slot = self.slots[index]
            if slot.active:
                self.event(slot, type="planner_error", error=error)
                self.finish_slot(slot, "agent_error", False)
        return
    if self.agent is None:
        return
    for reply in self.agent.poll():
        if reply["type"] == "worker_error":
            raise RuntimeError(reply["error"])
        i = reply.get("env_id")
        if (
            isinstance(i, (bool, np.bool_))
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < len(self.slots)
        ):
            continue
        slot = self.slots[i]
        if reply["episode_id"] == slot.episode_id:
            slot.metrics.policy_returned(reply)
        if (
            not slot.active
            or reply["episode_id"] != slot.episode_id
            or reply["request_id"] != slot.request_id
            or not slot.in_flight
        ):
            slot.rejected += 1
            continue
        slot.in_flight = False
        slot.inference_times.append(reply["returned_s"] - reply["inference_started_s"])
        if reply["type"] == "error":
            if reply.get("error_kind") == "initialization":
                slot.infrastructure_error = f"policy initialization: {reply['error']}"
                self.finish_slot(slot, "infrastructure_invalid", False)
            else:
                slot.metrics.method_failure = True
                self.finish_slot(slot, "agent_error", False)
            self.event(slot, **reply)
        elif is_policy_finish(reply.get("trajectory")):
            self.stop_action_source(slot)
            self.event(slot, type="policy_finished", request_id=slot.request_id)
        else:
            slot.pending = reply
            self.event(
                slot,
                type="inference_returned",
                request_id=slot.request_id,
                sim_time_s=slot.state["sim_time_s"],
                returned_s=reply["returned_s"],
                inference_started_s=reply["inference_started_s"],
            )


def _handle_action_error(self, slot):
    if self.command_bridge is None or not self.command_bridge.recover_action_error(self, slot):
        slot.metrics.method_failure = True
        self.finish_slot(slot, "agent_invalid_action", False)


def _wait_offline_inputs(self):
    planning_started = {}
    reply_deadline = (
        time.monotonic() + self._offline_vla_reply_timeout_s
        if getattr(self, "_offline_vla", False)
        else None
    )

    def end_pause(slot, key):
        started, event = planning_started.pop(key)
        self.event(
            slot,
            type="planning_pause_ended",
            **event,
            wall_time_s=time.monotonic() - started,
            motion_status=slot.motion.status,
            stopped=self.stop.is_set(),
        )

    try:
        while not self.stop.is_set():
            waiting = False
            self.receive()
            if self.planner_pool is not None:
                for index, error in self.planner_pool.service(release=True):
                    self.finish_slot(self.slots[index], "agent_error", False)
                    raise RuntimeError(error)
            for slot in self.slots:
                if not slot.active:
                    continue
                motion = slot.motion
                if motion.status == "planning":
                    key = (slot.index, motion.sequence)
                    if key not in planning_started:
                        wall_budget = float(
                            os.environ.get(
                                "RUABENCH_OFFLINE_PLANNING_TIMEOUT_S",
                                motion.config["goal_timeout_s"],
                            )
                        )
                        if not math.isfinite(wall_budget) or wall_budget <= 0:
                            raise ValueError(
                                "offline planning wall timeout must be positive and finite"
                            )
                        event = {
                            "command_id": motion.sequence,
                            "sim_time_s": slot.world_state["sim_time_s"],
                            "planning_wall_timeout_s": wall_budget,
                            "motion_sim_timeout_s": motion.config["goal_timeout_s"],
                        }
                        planning_started[key] = (time.monotonic(), event)
                        self.event(slot, type="planning_pause_started", **event)
                    started, event = planning_started[key]
                    if time.monotonic() - started >= event["planning_wall_timeout_s"]:
                        raise TimeoutError("offline planning wall-clock timeout")
                    motion.update(slot.world_state)
                    if motion.status != "planning":
                        end_pause(slot, key)
                    waiting |= motion.status == "planning"
                actions = slot.actions
                if actions is not None and actions.chunks:
                    actions.update(
                        slot.world_state, control_boundary=self.steps % self.control_steps == 0
                    )
                    if actions.error:
                        self._handle_action_error(slot)
                        if not slot.active:
                            continue
                    waiting |= actions.active is None and actions.pending is not None
                executing = motion.status in {"executing", "gripping"}
                if reply_deadline is not None and slot.in_flight and not slot.pending:
                    if time.monotonic() >= reply_deadline:
                        raise TimeoutError("offline VLA inference wall-clock timeout")
                    waiting = True
                else:
                    waiting |= slot.in_flight and not executing and not slot.pending
            if self.command_bridge is not None:
                waiting |= self.command_bridge.waiting_for_input(self)
            if not waiting:
                return
            self.stop.wait(0.001)
    finally:
        for key in list(planning_started):
            end_pause(self.slots[key[0]], key)


def _wait_for_control(self, deadline):
    """Keep receiving images while waiting, without advancing physics or releasing plans."""
    while not self.stop.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        if self.renderer is None:
            self.stop.wait(remaining)
            return
        wait = getattr(self.renderer, "wait_for_frame", None)
        if wait is None:
            wait = self.renderer.connection.poll
        if wait(remaining):
            self.renderer.poll(on_frame=self.record_frame)
            self.sync_render_frame()


def _evaluation_decimation(self):
    replay = getattr(self, "replay", None)
    if replay is not None:
        return replay.eval_decimation
    simulation = self.config.environment.simulation
    if getattr(simulation, "tactile_feedback", False):
        return 1
    return simulation.physics_hz // (getattr(simulation, "eval_hz", None) or simulation.physics_hz)


def _resolve_run_clock(self, run_cfg=None):
    if self.clock is not None:
        return self.clock
    if run_cfg is None:
        run_cfg = self.config.run
    default_mode = "offline" if self._offline else "realtime"
    mode = (
        run_cfg.get("mode", default_mode)
        if hasattr(run_cfg, "get")
        else getattr(run_cfg, "mode", default_mode)
    )
    time_scale = (
        run_cfg.get("time_scale", 1.0)
        if hasattr(run_cfg, "get")
        else getattr(run_cfg, "time_scale", 1.0)
    )
    preset = (
        run_cfg.get("difficulty")
        if hasattr(run_cfg, "get")
        else getattr(run_cfg, "difficulty", None)
    )
    clock = SimulationClock(mode=mode, time_scale=time_scale, preset=preset)
    if self._epoch is not None:
        clock.epoch = self._epoch
    return clock


def _finish_unavailable_agents(self):
    worker = self._policy_router.start() if self._policy_router is not None else self.agent
    for index, error in getattr(worker, "ready", {}).get("initialization_errors", {}).items():
        slot = self.slots[index]
        if slot.active:
            slot.infrastructure_error = f"policy initialization: {error}"
            slot.metrics.start = None
            self.finish_slot(slot, "infrastructure_invalid", False)


def _iterations(self, *, resume=False):
    if self.clock is None:
        self.clock = self._resolve_run_clock()
    # Collect SDK startup cycles, refresh initial images, then start episode timing.
    setup_started = time.monotonic()
    profiled = self.profiled
    started = time.perf_counter() if profiled else 0.0
    collected = gc.collect() if not resume else 0
    if self._manual and not self._owns_gc_freeze and not gc.get_freeze_count():
        gc.freeze()
        self._owns_gc_freeze = True
    if profiled:
        self.startup_gc = {"collected": collected, "elapsed_s": time.perf_counter() - started}
    if self.renderer is not None and not resume:
        for slot in self.slots:
            contract = task_contract(slot.task)
            if not contract.frame_processors:
                commands = contract.visual_commands_at_capture
                if commands is not None:
                    slot.world.apply_devices(commands(slot.state))
        frame_processors = self.render_frame_processors()
        self.renderer.wait_initial(
            self.render_poses(),
            visuals=self.render_visuals(),
            frame_processors=frame_processors,
        )
        self._mark_visuals_synced()
        self.sync_render_frame()
    self.initial_frames = self.frames.copy() if self.profiled and self.frames is not None else None
    if self.config.run.mode == "realtime" and gc.isenabled():
        # SDK startup/reset/close collect explicitly; keep cyclic scans outside timed stepping.
        gc.disable()
        self._owns_gc_pause = True
    self._finish_unavailable_agents()
    for slot in self.slots:
        if slot.active:
            slot.metrics.controller = self._controller_name()
    if not resume:
        if self.command_bridge is not None:
            self.command_bridge.prepare(self)
        world = getattr(self.slots[0], "world", None)
        timeout_s = 600.0 if len(getattr(world, "robots", {})) > 1 else 210.0
        self._sync_epoch_barrier("pre", timeout_s=timeout_s)
        self.clock.start()
        if self._manual:
            # The SDK caller may already have worked from its reset observation.
            self._exclude_setup_from_active_clocks(self.epoch - setup_started)
        for slot in self.slots:
            if slot.active and (not self._manual or slot.metrics.start is None):
                slot.metrics.start = self.epoch
    else:
        self._finish_setup(setup_started)
    self.frame_time = getattr(self, "frame_time", 0.0)
    self._resolve_eval_decimation()
    dt = 1 / self.config.environment.simulation.physics_hz
    tactile_feedback = getattr(self.config.environment.simulation, "tactile_feedback", False)
    guard = self._realtime_guard
    if guard is not None:
        guard.enabled = True
    max_steps = getattr(self.config.run, "max_env_steps", None)
    if max_steps is None:
        max_steps = round(self.config.run.max_sim_time_s / dt)
    offline = self.config.run.mode == "offline"
    replay = getattr(self, "replay", None)
    control = round(1 / (dt * self.config.run.control_hz))
    self.control_steps = control
    camera_steps = round(1 / (dt * self.config.environment.camera.frequency_hz))
    if not resume:
        self.steps = 0
    if profiled:
        for name in (
            "receive_s",
            "decision_s",
            "pace_wait_s",
            "iteration_s",
            "capture_step_s",
            "record_step_s",
            "other_s",
            "initial_requests_s",
        ):
            self.timings.setdefault(name, [])
    request_started = time.perf_counter() if profiled else 0.0
    for slot in self.slots:
        self.request(slot, 0.0)
    if profiled:
        self.timings["initial_requests_s"].append(time.perf_counter() - request_started)
    if (observe_step := getattr(replay, "observe_step", None)) is not None:
        observe_step(0, self.slots[0].world, self.slots[0].state)
    if replay is not None and replay.steps == 0:
        self.finish_slot(self.slots[0], "replay_source_end")
    task_slots = tuple((slot, task_contract(slot.task)) for slot in self.slots)
    while not self.stop.is_set() and any(s.active for s in self.slots):
        iteration_started = time.perf_counter() if profiled else 0.0
        receive_duration = decision_duration = wait_duration = 0.0
        capture_duration = record_duration = 0.0
        now = self.steps * dt
        started = time.perf_counter() if profiled else 0.0
        self.receive()
        if offline:
            if self._offline_vla and self.steps % control == 0:
                # Inference and its first action belong to the same simulation instant.
                for slot in self.slots:
                    self.request(slot, now)
            self._wait_offline_inputs()
        if profiled:
            receive_duration += time.perf_counter() - started
        started = time.perf_counter() if profiled else 0.0
        if not offline:
            self._wait_for_control(self.clock.deadline_for(now))
        if profiled:
            wait_duration = time.perf_counter() - started
        if self.steps % control == 0:
            started = time.perf_counter() if profiled else 0.0
            self.receive()
            if profiled:
                receive_duration += time.perf_counter() - started
            decision_started = time.perf_counter() if profiled else 0.0
            for slot in self.slots:
                if slot.episode_id in self.cancelled:
                    self.finish_slot(slot, "client_aborted")
                if slot.active and slot.pending:
                    reply, slot.pending = slot.pending, None
                    try:
                        trajectory, gripper = self.apply_action(slot, reply["trajectory"])
                    except (ValueError, TypeError, KeyError) as exc:
                        slot.metrics.method_failure = True
                        self.finish_slot(slot, "agent_invalid_action", False)
                        self.event(slot, type="agent_invalid_action", error=str(exc))
                        continue
                    slot.ages.append(time.monotonic() - reply["frame_capture_started_s"])
                    slot.delays.append(time.monotonic() - reply["returned_s"])
                    self.event(
                        slot,
                        type="action_chunk_received" if trajectory is None else "action_applied",
                        request_id=slot.request_id,
                        sim_time_s=now,
                        returned_s=reply["returned_s"],
                        observed_s=reply["observed_s"],
                        inference_started_s=reply["inference_started_s"],
                        observation_age_s=slot.ages[-1],
                        trajectory=asdict(trajectory) if trajectory is not None else None,
                        gripper_width_m=gripper,
                    )
                    slot.request_id += 1
                if slot.active and not self._offline_vla:
                    self.request(slot, now)
            if profiled:
                decision_duration = time.perf_counter() - decision_started
        if self.stop.is_set():
            return
        started = time.perf_counter() if profiled else 0.0
        for slot in self.slots:
            if slot.active:
                if replay is not None:
                    if replay.action_source_stopped_step == self.steps:
                        self.stop_action_source(slot)
                    replay.apply(self.steps, slot.world)
                    continue
                if self.expert_enabled:
                    self.request_expert(slot, now)
                    if not slot.active:
                        continue
                if slot.actions and (slot.actions.started or slot.actions.chunks):
                    # The post-physics update already prepared this sample's targets.
                    # Only control boundaries may activate another action before a step.
                    if self.steps % control == 0:
                        slot.actions.update(slot.world_state, control_boundary=True)
                    else:
                        slot.actions._prepare(slot.world_state)
                    if slot.actions.error:
                        self._handle_action_error(slot)
                elif not self.expert_enabled:
                    slot.motion.update(slot.state)
        if self.expert_enabled and offline:
            self._wait_offline_inputs()
            for slot in self.slots:
                if slot.active and (slot.expert.failure or slot.motion.status == "failed"):
                    self._check_expert_failure(slot, now)
        substeps = (
            getattr(replay, "eval_decimation", 1)
            if replay is not None
            else self.effective_eval_decimation
        )
        if substeps > 1:
            rem_ctrl = control - (self.steps % control)
            rem_cam = camera_steps - (self.steps % camera_steps)
            rem_max = min(
                (max_steps - (self.steps - slot.start_step) for slot in self.slots if slot.active),
                default=substeps,
            )
            limits = [substeps, rem_ctrl, rem_cam, rem_max]
            if replay is not None:
                limits.append(replay.steps - self.steps)
                stop_step = getattr(replay, "action_source_stopped_step", None)
                if stop_step is not None and stop_step > self.steps:
                    limits.append(stop_step - self.steps)
            substeps = max(1, min(limits))
        if self.expert_enabled:
            for slot, contract in task_slots:
                if slot.active and contract.peer_motion_guard is not None:
                    slot.expert.safety.advance(slot, dt * substeps)
                    if slot.expert.failure:
                        self._check_expert_failure(slot, now)
        if substeps > 1:
            self._update_controls(dt * substeps, physics_dt=dt, substeps=substeps)
        else:
            self._update_controls(dt)
        if self.stop.is_set() or not any(slot.active for slot in self.slots):
            return
        if profiled:
            self.timings["controller_update_s"].append(time.perf_counter() - started)
        started = time.perf_counter() if profiled else 0.0
        if substeps > 1:
            self._step_physics(dt, substeps=substeps)
        else:
            self._step_physics(dt)
        if profiled:
            self.timings["physics_s"].append(time.perf_counter() - started)
        started = time.perf_counter() if profiled else 0.0
        for slot, contract in task_slots:
            if not slot.active:
                continue
            at_limit = self.steps - slot.start_step >= max_steps
            run_to_terminal = contract.run_to_task_terminal
            task_deadline = at_limit and (run_to_terminal or slot.action_source_stopped)
            # Task predicates use the current pairs. Accumulated history is
            # copied when the episode is finished or archived.
            result = slot.result = self.snapshot_slot(
                slot, include_contact_history=False, evaluate=True
            )
            track_subtasks = getattr(slot.metrics, "track_subtasks", False)
            first_success = result.status == "success" and slot.first_success_s is None
            if track_subtasks or first_success:
                evaluated_wall = time.monotonic()
                if track_subtasks:
                    slot.metrics.observe_subtasks(
                        result,
                        slot.state["sim_time_s"],
                        evaluated_wall,
                        task_score_weights(slot.task),
                    )
                if first_success:
                    slot.first_success_s = (self.steps - slot.start_step) * dt
                    slot.metrics.first_success = evaluated_wall
            if slot.actions is not None and (
                slot.actions.active is not None
                or slot.actions.chunks
                or (tactile_feedback and getattr(slot.actions, "has_tactile_hold", False))
            ):
                slot.actions.update(slot.world_state, control_boundary=False)
                if slot.actions.error and self.command_bridge is not None and not task_deadline:
                    if result.status != "running":
                        self.finish_slot(slot, str(result.status))
                    else:
                        self._handle_action_error(slot)
            if task_deadline:
                result = slot.result = self._result_at_task_deadline(result)
            terminal = result.status != "running"
            if (
                result.status == "success"
                and not run_to_terminal
                and (
                    (
                        self.expert_enabled
                        and getattr(self, "finish_expert_after_success", False)
                        and not slot.expert_finished
                    )
                    or (
                        replay is not None
                        and replay.finish_expert_after_success
                        and self.steps < replay.steps
                    )
                )
            ):
                terminal = False
            if not terminal and at_limit:
                self.finish_slot(slot, "timeout")
            if terminal:
                self.finish_slot(slot, str(result.status))
                self.event(
                    slot,
                    type="task_finished",
                    sim_time_s=self.steps * dt,
                    result=asdict(result),
                )
            if replay is not None and slot.active and self.steps == replay.steps:
                self.finish_slot(slot, "replay_source_end")
            if replay is not None and hasattr(replay, "observe_step"):
                replay.observe_step(self.steps, slot.world, slot.state)
            if getattr(self, "replay_recorder", None) is not None and (
                self.steps % camera_steps == 0 or not slot.active
            ):
                self.replay_recorder.capture_reference(self.steps, slot.world, slot.state)
        if profiled:
            self.timings["snapshot_s"].append(time.perf_counter() - started)
        final_frame = len(self.slots) == 1 and not self.slots[0].active
        if self.renderer is not None and (self.steps % camera_steps == 0 or final_frame):
            started = time.perf_counter() if profiled else 0.0
            if offline:
                # Offline capture applies backpressure without consuming simulation time.
                self.renderer.drain(on_frame=self.record_frame)
                self.sync_render_frame()
            self.project_capture_visuals(dt)
            frame_processors = self.render_frame_processors()
            visuals_payload, pending_visual_revs = self._collect_render_visuals(incremental=True)
            capacity_deadline = None
            if not offline:
                # A full render queue and the step loop share the same pacing clock.
                next_step = self.steps if guard is not None and guard.grace_s else self.steps + 1
                capacity_deadline = self.clock.deadline_for(next_step * dt)
            self.renderer.submit(
                self.render_poses(),
                self.steps * dt,
                visuals=visuals_payload,
                frame_processors=frame_processors,
                capacity_deadline_s=capacity_deadline,
                on_frame=self.record_frame,
            )
            if pending_visual_revs is not None:
                self.renderer.record_visual_revisions(*pending_visual_revs)
            if self.dataset_recorder is not None:
                self.renderer.drain(on_frame=self.record_frame)
            self.sync_render_frame()
            if self.dataset_recorder is not None:
                self._capture_dataset_frame()
            if profiled:
                capture_duration = time.perf_counter() - started
                self.timings["capture_s"].append(capture_duration)
            started = time.perf_counter() if profiled else 0.0
            for slot in self.slots:
                if not slot.active and not (final_frame and self.dataset_recorder is not None):
                    continue
                truth = (
                    {"truth": {"robot": slot.state["robot"]}}
                    if self.dataset_recorder is not None
                    else {}
                )
                self.event(
                    slot,
                    type="state",
                    sim_time_s=self.steps * dt,
                    entity_positions={
                        name: data["position"] for name, data in slot.state["entities"].items()
                    },
                    joint_pos=slot.state["robot"]["joint_pos"],
                    lag_s=self.clock.lag_s(self.steps * dt),
                    **truth,
                )
            if profiled:
                record_duration = time.perf_counter() - started
                self.timings["record_s"].append(record_duration)
        if profiled:
            elapsed = time.perf_counter() - iteration_started
            accounted = (
                receive_duration
                + decision_duration
                + wait_duration
                + self.timings["controller_update_s"][-1]
                + self.timings["physics_s"][-1]
                + self.timings["snapshot_s"][-1]
                + capture_duration
                + record_duration
            )
            for name, value in (
                ("receive_s", receive_duration),
                ("decision_s", decision_duration),
                ("pace_wait_s", wait_duration),
                ("iteration_s", elapsed),
                ("capture_step_s", capture_duration),
                ("record_step_s", record_duration),
                ("other_s", elapsed - accounted),
            ):
                self.timings[name].append(value)
        tick_done = time.monotonic()
        lag = self.clock.lag_s(self.steps * dt, now_wall_s=tick_done)
        if not offline:
            self.max_lag_s = max(self.max_lag_s, lag)
        if profiled:
            self.timings["lag_s"].append(lag)
        if guard is not None and any(slot.active for slot in self.slots):
            guard.check_lag(lag, tick_done)
        yield
    self.wall_s = self.clock.elapsed_wall_s()


def _sync_epoch_barrier(phase: str, *, timeout_s: float = 180.0):
    bdir = os.environ.get("RUABENCH_EPOCH_BARRIER_DIR")
    cnt_s = os.environ.get("RUABENCH_EPOCH_BARRIER_COUNT")
    if not bdir or not cnt_s:
        return
    cnt = int(cnt_s)
    if cnt <= 1:
        return
    root = Path(bdir)
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{phase}_{os.getpid()}").write_text("1")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if (
            (root / "abort").exists()
            or len(list(root.glob(f"{phase}_*"))) >= cnt
            or (phase == "pre" and any(root.glob("post_*")))
        ):
            break
        time.sleep(0.015)


def loop(self):
    if self._iterator is None:
        self._iterator = self._iterations(resume=self.epoch is not None)
    for _ in self._iterator:
        pass
    self._iterator = None


def run(self, controller, *, finish_expert_after_success, _retain, resource_meter):
    if controller not in (None, "expert"):
        raise ValueError("run accepts the configured source or expert")
    self._single_use_run = not _retain
    self.finish_expert_after_success = finish_expert_after_success
    manual_handoff = self._manual
    use_expert = controller == "expert" or (
        controller is None
        and self.factory is None
        and self.command_bridge is None
        and self.config.policy.kind == "expert"
    )
    if controller == "expert" and (self.agent is not None or self.command_bridge is not None):
        raise RuntimeError("configured source is already active")
    self.expert_enabled = use_expert
    if not self._initialized:
        self.output.mkdir(parents=True, exist_ok=True)
        if any(self.output.iterdir()):
            raise ValueError("output directory must be empty")
        self.config.write(self.output / "resolved.yaml")
        self.resource_meter = resource_meter() if self.profiled else None
    elif use_expert:
        setup_started = time.monotonic()
        self.expert_enabled = True
        self.validate_devices()
        self._manual = False
        for slot in self.slots:
            if slot.actions is not None:
                slot.actions.cancel()
                slot.actions = None
            for ik in slot.iks.values():
                self.session.close_one(ik)
            slot.iks.clear()
        for slot in self.slots:
            self.snapshot_slot(slot)
        if self.planner_pool is None:
            self.build_experts()
        self._finish_setup(setup_started)
    started = time.monotonic()
    self.wall_s = 0.0
    scene_frozen = False
    try:
        if not self._initialized:
            self._initialize()
        elif self.factory is not None and self.agent is None:
            if self.renderer is None:
                raise ValueError("configured observations require an enabled RGB camera")
            setup_started = time.monotonic()
            for slot in self.slots:
                slot.actions.cancel()
            self._manual = False
            self.build_action_controllers()
            self._finish_setup(setup_started)
        self._manual = False
        if self._owns_gc_freeze or not gc.get_freeze_count():
            setup_started = time.monotonic()
            gc.collect()
            if not self._owns_gc_freeze or manual_handoff:
                # Retain the SDK graph across same-scene resets. Later
                # episode allocations remain collectable until close.
                gc.freeze()
                if _retain:
                    self._owns_gc_freeze = True
                scene_frozen = not self._owns_gc_freeze
            self._finish_setup(setup_started)
        if manual_handoff and self.renderer is not None:
            setup_started = time.monotonic()
            self.renderer.drain(on_frame=self.record_frame)
            frame_processors = self.render_frame_processors()
            self.renderer.wait_initial(
                self.render_poses(),
                sim_time_s=self.steps / self.config.environment.simulation.physics_hz,
                visuals=self.render_visuals(),
                frame_processors=frame_processors,
            )
            self._mark_visuals_synced()
            self.sync_render_frame()
            self._finish_setup(setup_started)
        self.loop()
    except RealtimeOverrun as exc:
        self._invalidate_overrun(exc)
        (self.output / "failure.txt").write_text(traceback.format_exc())
    except Exception as exc:
        self.invalidate_remaining(f"{type(exc).__name__}: {exc}")
        (self.output / "failure.txt").write_text(traceback.format_exc())
    finally:
        if self._realtime_guard is not None:
            self._realtime_guard.enabled = False
        if self.epoch is not None and not self.wall_s:
            self.wall_s = (
                self.clock.elapsed_wall_s()
                if self.clock is not None
                else time.monotonic() - self.epoch
            )
        if scene_frozen:
            gc.unfreeze()
        if _retain and self._policy_router is not None:
            self._finish_command_bridge()
        cleanup_errors = [] if _retain else self._cleanup()
    return self._write_report(started, cleanup_errors)


def _finish_command_bridge(self):
    try:
        self.command_bridge.finish(self)
    finally:
        if self._policy_router is not None:
            self._policy_router.close()
            self._policy_router.apply_metrics(self.slots)
