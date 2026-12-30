"""Finalize episode results, metrics and report files."""

from __future__ import annotations

import copy
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, replace

from ruabench.core.state import state_json
from ruabench.core.task_contract import TaskResult, TaskStatus
from ruabench.runner.evaluation.metrics.episode_metrics import (
    TASK_TERMINALS,
    EpisodeMetrics,
    task_score,
    write_json_atomic,
)
from ruabench.runner.evaluation.metrics.usage import resolve_method_kind
from ruabench.runner.recording.report import write_episode_result
from ruabench.task.shared.scoring import task_score_weights


def forfeited_expert_metrics(sample):
    """Settle a zero-credit expert abort without losing observed subtask evidence."""
    observed = task_score(sample)
    if not observed["points"]:
        return {}
    # Only observed component checks describe the last physics sample. Legacy
    # aggregate score aliases and task-specific diagnostics are not awarded points.
    metrics = {"score_completion_adjustment": 0}
    for name, value in observed["points"].items():
        metrics[f"before_expert_failure_{name}"] = value
        metrics[f"score_{name}"] = 0
    for prefix, checks in (("subtask_", "checks"), ("current_subtask_", "current_checks")):
        for name, passed in observed[checks].items():
            metrics[prefix + name] = passed
    return metrics


@dataclass(frozen=True)
class EpisodeResult:
    outcome: "str"
    valid: "bool"
    task_result: "TaskResult"
    physics_steps: "int"
    sim_time_s: "float"
    wall_time_s: "float"
    max_lag_s: "float"

    @property
    def rtf(self) -> "float":
        return self.sim_time_s / self.wall_time_s if self.wall_time_s else 0.0


def _archive_before_reset(self, slot):
    if slot.log is None:
        return
    directory = slot.output / "episodes" / slot.episode_id
    directory.mkdir(parents=True, exist_ok=True)
    final = slot.terminal_state or slot.state
    if "contact_pairs" in final and "contact_pair_history" not in final:
        final = {**final, **slot.world.contact_history()}
    (directory / "final_state.json").write_text(state_json(final))
    path = directory / "result.json"
    if slot.active:
        slot.metrics.stop = time.monotonic()
    self._save_metrics(slot, "reset" if slot.active else slot.outcome)
    if not path.exists():
        layout_id = self._publish_eval_layout(slot, directory)
        config = slot.config or self.config
        clock = self._resolve_run_clock(config.run)
        write_episode_result(
            path,
            slot.task,
            {
                "task_id": config.task_id,
                "episode_id": slot.episode_id,
                "seed": slot.seed,
                "outcome": slot.outcome if not slot.active else "reset",
                "valid": slot.valid,
                "reset_before_termination": slot.active,
                **({"layout_id": layout_id} if layout_id else {}),
                "mode": clock.mode,
                "difficulty": clock.difficulty(),
                "task_result": asdict(slot.result) if slot.result is not None else None,
                "sim_time_s": final.get("sim_time_s", 0),
                **(
                    slot.actions.joint_limit_statistics
                    if slot.actions is not None and slot.actions.allow_joint_abs_outside_limits
                    else {}
                ),
            },
        )


def _save_reset_sample(self, slot):
    if slot.log is None:
        return
    directory = slot.output / "episodes" / slot.episode_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "initial_state.json").write_text(state_json(slot.state))
    (directory / "sample.json").write_text(
        json.dumps(
            {
                "episode_id": slot.episode_id,
                "seed": slot.seed,
                "scene": asdict(slot.original),
            },
            indent=2,
        )
    )
    layout = slot.output / "layout.json"
    if layout.exists():
        (directory / "layout.json").write_bytes(layout.read_bytes())


def _capture_eval_layout(self, slot):
    config = slot.config
    layout = getattr(config, "layout", None)
    save = getattr(config, "save_layout", False) or getattr(config, "save_replay", False)
    if not (save or layout is not None):
        return
    from ruabench.runner.recording.eval_layout import (
        LayoutMismatch,
        capture,
        initial_record,
        replay_differences,
        write_differences,
    )

    record = initial_record(slot)
    if layout is None:
        slot.initial_layout = capture(slot, record)
        return
    differences = replay_differences(layout, record)
    if differences:
        write_differences(self.output, differences)
        raise LayoutMismatch(differences, layout_id=layout["layout_id"])


def _publish_eval_layout(slot, directory):
    config = getattr(slot, "config", None)
    layout = getattr(config, "layout", None)
    initial = getattr(slot, "initial_layout", None)
    if getattr(config, "save_replay", False):
        if not slot.valid or slot.active or slot.outcome == "client_aborted":
            return None
        from ruabench.runner.recording.eval_layout import FILENAME, write

        path = directory / FILENAME
        if layout is not None:
            path.write_bytes(config.layout_source)
            return layout["layout_id"]
        if initial is not None:
            write(path, initial)
            return initial["layout_id"]
        return None
    if layout is not None:
        return layout["layout_id"]
    if initial is None:
        return None
    from ruabench.runner.recording.eval_layout import FILENAME, publish

    if publish(
        directory / FILENAME,
        initial,
        valid=slot.valid and not slot.active,
        outcome=slot.outcome,
        success=slot.result is not None and slot.result.status == TaskStatus.SUCCESS,
    ):
        return initial["layout_id"]
    return None


def _info(self):
    import numpy as np

    physics_hz = self.config.environment.simulation.physics_hz

    return {
        "success": np.asarray(
            [s.result is not None and s.result.status == "success" for s in self.slots],
            dtype=bool,
        ),
        "score": np.asarray(
            [s.result.score if s.result is not None else 0 for s in self.slots],
            dtype=np.int64,
        ),
        "env_id": np.asarray([s.index for s in self.slots], dtype=np.int64),
        "episode_id": [s.episode_id for s in self.slots],
        "seed": np.asarray([s.seed for s in self.slots], dtype=np.int64),
        "reason": [
            s.result.reason if s.result is not None and s.result.reason else s.outcome
            for s in self.slots
        ],
        "metrics": [dict(s.result.metrics) if s.result is not None else {} for s in self.slots],
        "timestamps": {
            "state_sim_time_s": np.asarray(
                [
                    s.start_step / physics_hz + s.terminal_state["sim_time_s"]
                    if not s.active and "sim_time_s" in s.terminal_state
                    else self.steps / physics_hz
                    for s in self.slots
                ]
            ),
            "episode_sim_time_s": np.asarray(
                [
                    s.terminal_state["sim_time_s"]
                    if not s.active and "sim_time_s" in s.terminal_state
                    else (self.steps - s.start_step) / physics_hz
                    for s in self.slots
                ]
            ),
            "camera_sim_time_s": np.asarray(
                [
                    s.terminal_frame_time
                    if not s.active and s.terminal_frame_time is not None
                    else self.frame_time
                    for s in self.slots
                ]
            )
            if self.renderer is not None
            else None,
        },
    }


def _reward(self, success):
    import numpy as np

    reward = np.asarray(
        [value and not slot.reward_delivered for slot, value in zip(self.slots, success)],
        dtype=np.float32,
    )
    for slot, value in zip(self.slots, success):
        slot.reward_delivered |= bool(value)
    return reward


def record_model_usage(self, episode_id, **entry):
    """Attach normalized request/session usage to a specific SDK episode."""
    if self._client:
        return self._rpc("record_model_usage", episode_id=episode_id, **entry)
    for slot in self.slots:
        if slot.episode_id == episode_id:
            slot.metrics.ledger.record_usage(**entry)
            self._report_written = False
            return
    raise ValueError("unknown or reset episode_id")


def _new_episode_metrics(self, config):
    kind = self._method_kind(config)
    return EpisodeMetrics(
        method_kind=kind,
        track_subtasks=config.run.get("mode") == "realtime" or kind in {"vla", "wam"},
    )


def _method_kind(self, config):
    return resolve_method_kind(
        config.run.get("evaluation_method_kind"),
        method=config.run.get("evaluation_method"),
        factory=self._policy_factory(),
        controller=self._controller_name(),
    )


def _episode_metrics(self, slot, outcome, episode_instruction):
    config = slot.config or self.config
    controller = slot.metrics.controller or self._controller_name()
    if self._policy_router is not None:
        self._policy_router.apply_metrics(self.slots)
    factory = self._policy_factory()
    method = config.run.get("evaluation_method") or (
        factory if isinstance(factory, str) else controller
    )
    record = slot.metrics.record(
        episode_id=slot.episode_id,
        task=config.task_id,
        scene=config.environment.scene.kind,
        seed=slot.seed,
        method=method,
        controller=controller,
        instruction=episode_instruction(slot.task),
        budget={
            "max_env_steps": config.run.max_env_steps,
            "max_sim_time_s": config.run.max_sim_time_s,
            "mode": config.run.mode,
        },
        execution={
            "time_scale": self._resolve_run_clock(config.run).time_scale,
            "physics_hz": config.environment.simulation.physics_hz,
            "control_hz": config.run.control_hz,
            "camera_hz": config.environment.camera.frequency_hz,
            "max_lag_s": config.run.max_lag_s,
            "max_image_age_s": self._resolve_run_clock(config.run).image_age_budget_s(
                config.run.max_lag_s, config.run.get("max_image_age_s")
            ),
            **(
                {
                    "realtime_overrun_grace_s": self._realtime_guard.grace_s,
                    "background_texture": config.environment.rendering.background.texture,
                }
                if self._realtime_guard is not None
                else {}
            ),
            "num_envs": len(self.seeds),
        },
        result=slot.result,
        outcome=outcome,
        valid=slot.valid,
        weights=task_score_weights(slot.task),
        checkpoint=config.run.get("evaluation_checkpoint"),
        infrastructure_error=slot.infrastructure_error,
        observed=time.monotonic(),
    )
    if getattr(slot, "infrastructure_reason", None):
        record["infrastructure_reason"] = slot.infrastructure_reason
    return record


def _save_metrics(self, slot, outcome, summarize):
    path = slot.output / "episodes" / slot.episode_id / "episode_metrics.json"
    record = self._episode_metrics(slot, outcome)
    if slot.metrics.track_subtasks:
        record.setdefault("timing", {}).update(
            terminal_sim_s=(slot.terminal_state or {}).get("sim_time_s")
            if slot.metrics.stop is not None
            else None,
            success_sim_s=slot.first_success_s if record["native_verdict"] is True else None,
        )
    if slot.metrics.method_kind in {"vla", "wam"}:
        requests = list(slot.metrics.model_requests.values())
        wall = [
            r["model_request_wall_s"] for r in requests if r["model_request_wall_s"] is not None
        ]
        inference = [r["model_inference_s"] for r in requests if r["model_inference_s"] is not None]
        request_file = path.with_name("model_requests.json")
        write_json_atomic(request_file, {"episode_id": slot.episode_id, "requests": requests})
        record.setdefault("timing", {}).update(
            model_requests={
                "file": request_file.name,
                "requests": len(requests),
                "timed_requests": len(wall),
                "server_timed_requests": len(inference),
            },
            model_request_wall_s=summarize(wall),
            model_inference_s=summarize(inference),
        )
    write_json_atomic(path, record)
    return record


def finish_slot(self, slot, outcome, valid=True):
    if not slot.active:
        return
    stopped = time.monotonic()
    if (
        getattr(slot.metrics, "track_subtasks", False)
        and slot.result is not None
        and "sim_time_s" in (slot.state or {})
    ):
        slot.metrics.observe_subtasks(
            slot.result, slot.state["sim_time_s"], stopped, task_score_weights(slot.task)
        )
    guard = self._realtime_guard
    if (
        guard is not None
        and guard.enabled
        and slot.metrics.start is not None
        and slot.valid
        and not (slot.infrastructure_error or slot.infrastructure_reason)
        and (
            (valid and outcome in TASK_TERMINALS)
            or (
                not valid
                and slot.metrics.method_failure
                and outcome in {"agent_error", "agent_invalid_action"}
            )
        )
    ):
        # Certified method failures also carry a score, even with valid=False.
        # Once the last slot closes, the end-of-tick timing check skips the batch.
        sim_time_s = self.steps / self.config.environment.simulation.physics_hz
        guard.check_lag(self.clock.lag_s(sim_time_s, now_wall_s=stopped), stopped)
        if self.renderer is not None:
            self.renderer.check_image_age(check_age=True, measure_age=True)
    slot.metrics.stop = stopped
    planner = getattr(slot.motion, "planner", None)
    bridge = self.command_bridge
    if hasattr(bridge, "select"):
        bridge = bridge.select(slot.index)
    path_worker = getattr(getattr(bridge, "path_planner", None), "worker", None)
    # An unpublished pooled request is cancelled locally. Published solves
    # retain the transport receipt even if cancellation discards the action.
    for worker in (planner, getattr(slot, "ik", None), path_worker):
        receipt = getattr(worker, "completion_receipt", None)
        if receipt is not None:
            slot.metrics.plan_receipts += (receipt,)
            worker.completion_receipt = None
    slot.metrics.unconfirmed_plan = (
        getattr(slot.motion, "status", None) == "planning"
        and not hasattr(planner, "completion_receipt")
    ) or (
        getattr(getattr(bridge, "pending", None), "method", None) == "plan_path"
        and not hasattr(path_worker, "completion_receipt")
    )
    if slot.actions is not None:
        slot.actions.cancel()
    elif slot.motion is not None:
        slot.motion.cancel(reason="environment_finished")
    slot.pending = None
    slot.metrics.drained = time.monotonic()
    slot.active, slot.valid, slot.outcome = False, slot.valid and valid, outcome
    if self._manual and self._initialized:
        slot.terminal_proprio = self._slot_proprio(slot)
        if self.renderer is not None:
            slot.terminal_images = {
                view: self._view_observation(slot, view) for view in self.renderer.view_names
            }
            slot.terminal_frame_time = self.frame_time
    slot.terminal_state = copy.deepcopy(slot.state)
    if "contact_pairs" in slot.terminal_state and "contact_pair_history" not in slot.terminal_state:
        slot.terminal_state.update(slot.world.contact_history())
    # Startup failure has no episode epoch and consumes no episode wall time.
    if self.epoch is None:
        slot.terminal_wall_s = 0.0
    elif self.clock is not None:
        slot.terminal_wall_s = self.clock.elapsed_wall_s()
    else:
        slot.terminal_wall_s = time.monotonic() - self.epoch
    self.event(
        slot,
        type="environment_finished",
        outcome=outcome,
        valid=valid,
        sim_time_s=slot.terminal_state.get("sim_time_s", 0),
    )


def invalidate_remaining(self, error, *, reason=None):
    self.infrastructure_error = error
    self.infrastructure_reason = reason
    for slot in self.slots:
        if slot.active:
            slot.valid = False
            slot.infrastructure_error = error
            if reason is not None:
                slot.infrastructure_reason = reason


def _invalidate_overrun(self, error):
    self.invalidate_remaining(str(error), reason=error.reason)
    for slot in self.slots:
        if slot.active:
            self.finish_slot(slot, "infrastructure_invalid", False)


def _result_at_task_deadline(result):
    """Use the native verdict when the last budgeted sample is already terminal."""
    if result.status == TaskStatus.RUNNING:
        return replace(result, status=TaskStatus.FAILURE, reason="task_step_budget_exhausted")
    return result


def _record_readiness(self):
    from PIL import Image

    from ruabench.env.camera import CameraUtils

    slot = self.slots[0]
    images = {view: self.renderer.snapshot(0, view) for view in self.renderer.view_names}
    for name, pixels in images.items():
        if not CameraUtils.rgb_has_variation(pixels):
            raise RuntimeError(f"initial {name} observation has no image variation")
        Image.fromarray(pixels[..., :3]).save(self.output / f"first-{name}.png")
    ready = {
        "monotonic_s": time.monotonic(),
        "seed": slot.seed,
        "scene": self.config.environment.scene.kind,
        "sim_time_s": slot.state["sim_time_s"],
        "physics_hz": self.config.environment.simulation.physics_hz,
        "camera_hz": self.config.environment.camera.frequency_hz,
        "entities": {
            entity.entity_id: {
                "role": entity.role,
                "asset_id": entity.asset_id,
                "parameters": dict(entity.parameters),
            }
            for entity in slot.original.entities
        },
    }
    (self.output / "readiness.json").write_text(json.dumps(ready, default=str, indent=2))


def _stage_previews(self):
    if self.initial_frames is not None:
        # Initial frames are already owned; final frames borrow a renderer buffer.
        self._preview_frames = (self.initial_frames, self.frames.copy())


def _flush_previews(self):
    if self._preview_frames is None:
        return
    from PIL import Image

    initial, final = self._preview_frames
    for slot in self.slots:
        Image.fromarray(initial[slot.index]).save(slot.output / "initial.png")
        Image.fromarray(final[slot.index]).save(slot.output / "final.png")
    self._preview_frames = None


def _video_reports(slot):
    return {
        view: {
            "path": str(writer.path.relative_to(slot.output)),
            "frames": writer.count,
            "dropped": writer.dropped,
            "error": writer.error,
        }
        for view, writer in slot.recorders.items()
    }


def _write_report(self, started, cleanup_errors, *, task_language, episode_instruction, summarize):
    """Save measurements and per-environment results after the episode and resource cleanup."""
    if (
        self.infrastructure_error is None
        and self.renderer is not None
        and not self.renderer.closed
        and self.renderer.pending
    ):
        # Complete the stopped episode's frames before report or reset preparation can
        # leave already-rendered images waiting in the pipe. Keep every frame for recording.
        self.renderer.drain(on_frame=self.record_frame)
        self.sync_render_frame()
    self._report_started_at_s = started
    meter = self.resource_meter
    start_s = float("inf") if self.epoch is None else self.epoch
    end_s = start_s + self.wall_s
    clock = self._resolve_run_clock()
    sim_time_s = self.steps / self.config.environment.simulation.physics_hz
    difficulty = clock.difficulty()
    data = {
        "warmup_physics_steps": self.WARMUP_PHYSICS_STEPS,
        "initial_settle_steps": getattr(self, "initial_settle_steps", 0),
        "initial_settle_s": (
            getattr(self, "initial_settle_steps", 0) / self.config.environment.simulation.physics_hz
        ),
        "schema": "ruabench.parallel.v2",
        "parallel_renderer": "process",
        "render_gpu_requested": self.render_gpu,
        "split_device_inventory": self.gpu_inventory,
        "device_roles": self.device_roles,
        "parallel_physics_threads_requested": self.physics_threads,
        "parallel_physics_threads_actual": self.actual_physics_threads,
        "torch_threads_actual": getattr(self.session, "torch_threads_actual", None),
        "renderer_pid": self.renderer.pid if self.renderer else None,
        "render_cache_snapshot": self.renderer.cache_snapshot if self.renderer else None,
        "recording_pid": self.video_writer.pid if self.video_writer else None,
        "queue_priority": self.renderer.queue_priority if self.renderer else None,
        "device": self.config.environment.simulation.device,
        "num_envs": len(self.seeds),
        "task_id": self.config.task_id,
        "seeds": self.seeds,
        "valid": self.infrastructure_error is None and all(s.valid for s in self.slots),
        "tensor_device": self.tensor_device,
        "solver_batch_settings": getattr(self, "solver_settings", None),
        "gpu_dynamics_enabled": self.actual_gpu_dynamics,
        "broadphase": self.actual_broadphase,
        "infrastructure_error": self.infrastructure_error,
        "cleanup_errors": cleanup_errors,
        "physics_steps": self.steps,
        "max_env_steps": getattr(self.config.run, "max_env_steps", None),
        "mode": clock.mode,
        "difficulty": difficulty,
        "sim_time_s": sim_time_s,
        "wall_time_s": self.wall_s,
        "rtf": clock.rtf(sim_time_s, self.wall_s),
        "target_rtf": clock.target_rtf,
        "pace_ratio": clock.pace_ratio(sim_time_s, self.wall_s),
        "startup_and_execution_s": time.monotonic() - started,
        "reset_wall_time_s": getattr(self, "reset_wall_s", 0.0),
        "reset_timings_s": self.reset_timings if self.profiled else None,
        "planning_geometry": (
            {
                "collider_hits": self.planning_geometry_cache.hits,
                "collider_misses": self.planning_geometry_cache.misses,
                "mesh_exports": self.planning_geometry_cache.exports,
                "scenes": [
                    slot.motion.scene.timings
                    for slot in self.slots
                    if slot.motion is not None and slot.motion.scene is not None
                ],
            }
            if self.profiled and self.planning_geometry_cache is not None
            else None
        ),
        "setup_wall_time_s": self.setup_wall_s,
        "initialization_wall_time_s": getattr(self, "initialization_wall_s", None),
        "physics_hz": self.config.environment.simulation.physics_hz,
        "eval_hz": getattr(
            self.config.environment.simulation,
            "eval_hz",
            self.config.environment.simulation.physics_hz,
        ),
        "eval_decimation": getattr(self, "eval_decimation", 1),
        "control_hz": self.config.run.control_hz,
        "camera_hz": self.config.environment.camera.frequency_hz,
        "camera_views": list(self.renderer.view_names) if self.renderer else [],
        "camera_size": [
            self.config.environment.camera.width,
            self.config.environment.camera.height,
        ],
        "max_lag_s": self.max_lag_s,
        "realtime_timing": (
            self._realtime_guard.report(start_s, end_s)
            if self._realtime_guard is not None and self.epoch is not None
            else None
        ),
        "infrastructure_reason": self.infrastructure_reason,
        "max_lag_budget_s": self.config.run.max_lag_s,
        "image_age_budget_s": clock.image_age_budget_s(
            self.config.run.max_lag_s,
            self.config.run.get("max_image_age_s"),
        ),
        "image_age_over_500ms_count": (
            sum(age > 0.5 for age in self.renderer.image_ages_s) if self.renderer is not None else 0
        ),
        "image_age_s": (summarize(self.renderer.image_ages_s) if self.renderer is not None else {}),
        "max_pending_image_age_s": (
            self.renderer.max_pending_image_age_s if self.renderer is not None else None
        ),
        "profile_timing": self.profiled,
        "agents_pid": self.agent.pid if self.agent else None,
        "agent_runtime": self.agent.ready if self.agent else None,
        "parallel_expert": self.expert_enabled,
        "expert_decision_hz": (
            (
                self.config.run.control_hz
                if bool(getattr(self, "expert_on_control_clock", False))
                else self.config.environment.simulation.physics_hz
            )
            if self.expert_enabled
            else None
        ),
        "motion_target_sampling_hz": self.config.environment.simulation.physics_hz,
        "planner_pool": self.planner_pool.metadata if self.planner_pool else None,
        "simulation_pid": os.getpid(),
        "environments": [],
    }
    import importlib.metadata

    data["versions"] = {
        name: importlib.metadata.version(name) for name in ("isaacsim", "isaaclab", "torch")
    }
    if self.profiled:
        data.update(
            startup_gc=self.startup_gc,
            timings={k: summarize(v) for k, v in self.timings.items()},
            absolute_clock_error_s=summarize([abs(v) for v in self.timings["lag_s"]]),
            timed_resources=meter.summary(start_s=start_s, end_s=end_s),
            resources=meter.summary(),
        )
        (self.output / "resource_samples.json").write_text(json.dumps(meter.samples))
        if self.planner_pool is not None:
            (self.output / "planning-admission.json").write_text(
                json.dumps(self.planner_pool.records, indent=2)
            )
        (self.output / "clock_samples.json").write_text(
            json.dumps(
                {
                    "physics_dt_s": 1 / self.config.environment.simulation.physics_hz,
                    "wall_minus_sim_s": self.timings["lag_s"],
                    "physics_steps": self.steps,
                    # Persist existing measurements after cleanup; no extra timed-loop work.
                    # A failed step may leave one trailing sample in an earlier phase.
                    "phase_durations_s": {
                        name: values for name, values in self.timings.items() if name != "lag_s"
                    },
                    "phase_period_steps": {
                        name: round(
                            self.config.environment.simulation.physics_hz
                            / self.config.environment.camera.frequency_hz
                        )
                        if name in {"capture_s", "record_s"}
                        else 1
                        for name in self.timings
                        if name != "lag_s"
                    },
                }
            )
        )
    self._stage_previews()
    if self._closed:
        self._flush_previews()
    for slot in self.slots:
        language = task_language(slot.task)
        directory = slot.output / "episodes" / slot.episode_id
        directory.mkdir(parents=True, exist_ok=True)
        layout_id = self._publish_eval_layout(slot, directory)
        report = {
            **({"layout_id": layout_id} if layout_id else {}),
            **(
                {"eval_layout": "eval_layout.json"}
                if layout_id and (directory / "eval_layout.json").is_file()
                else {}
            ),
            **({"physics_profile": "frozen", "physics_profile_overrides": []} if layout_id else {}),
            "env_id": slot.index,
            "episode_id": slot.episode_id,
            "seed": slot.seed,
            "valid": slot.valid,
            "infrastructure_error": slot.infrastructure_error,
            "infrastructure_reason": getattr(slot, "infrastructure_reason", None),
            "outcome": "infrastructure_invalid" if slot.infrastructure_error else slot.outcome,
            "terminal_outcome": slot.outcome,
            "task_result": asdict(slot.result) if slot.result is not None else None,
            "rejected_replies": slot.rejected,
            **(
                slot.actions.joint_limit_statistics
                if slot.actions is not None and slot.actions.allow_joint_abs_outside_limits
                else {}
            ),
            "reply_to_action_s": summarize(slot.delays),
            "observation_age_s": summarize(slot.ages),
            "inference_s": summarize(slot.inference_times),
            "task_id": self.config.task_id,
            "mode": clock.mode,
            "difficulty": difficulty,
            "asset_selection": slot.config.task_groups.get("asset_selection")
            if slot.config
            else None,
            "scene_appearance": slot.world.scene.loader.data.get("appearance"),
            "initial_state": "initial_state.json",
            "final_state": "final_state.json",
            "sim_time_s": slot.terminal_state.get("sim_time_s", 0),
            "wall_time_s": slot.terminal_wall_s,
            "videos": self._video_reports(slot),
        }
        if slot.expert is not None:
            report["expert"] = {
                "phase": slot.expert.phase,
                "failure": slot.expert.failure,
                "motion": slot.motion.statistics(),
            }
        description = (
            ""
            if language.description == episode_instruction(slot.task)
            else f"\n\n{language.description}"
        )
        (slot.output / "task_description.md").write_text(
            f"# {slot.task.task_id}\n\n{episode_instruction(slot.task)}{description}\n",
            encoding="utf-8",
        )
        (slot.output / "final_state.json").write_text(state_json(slot.terminal_state))
        record = self._save_metrics(slot, slot.outcome)
        timing = record.get("timing") or {}
        if "model_requests" in timing:
            report["inference_s"] = timing.get("model_request_wall_s")
            report["model_inference_s"] = timing.get("model_inference_s")
        if self._realtime_guard is not None:
            report["final_score"] = record["task_score"]["total"]
        report = write_episode_result(
            slot.output / "result.json",
            slot.task,
            report,
            summary=data if len(self.slots) == 1 else None,
        )
        for name in ("initial_state.json", "layout.json"):
            source = slot.output / name
            if source.exists() and not (directory / name).exists():
                (directory / name).write_bytes(source.read_bytes())
        (directory / "final_state.json").write_text(state_json(slot.terminal_state))
        archived = copy.deepcopy(report)
        for video in archived["videos"].values():
            video["path"] = "../../" + video["path"]
        (directory / "result.json").write_text(json.dumps(archived, indent=2))
        if self._closed and self.command_bridge is not None:
            bridge = self.command_bridge
            if hasattr(bridge, "select"):
                bridge = bridge.select(slot.index)
            if hasattr(bridge, "publish_final_evaluation"):
                bridge.publish_final_evaluation(slot, record)
        data["environments"].append(report)
    if len(self.slots) == 1:
        slot = self.slots[0]
        episode = data["environments"][0]
        if "eval_layout" in episode:
            filename = episode["eval_layout"]
            source = slot.output / "episodes" / slot.episode_id / filename
            shutil.copy2(source, slot.output / filename)
            shutil.copy2(source, self.output / filename)
            data["eval_layout"] = filename
            data["physics_profile"] = episode["physics_profile"]
            data["physics_profile_overrides"] = episode["physics_profile_overrides"]
        video = episode["videos"].get("external")
        data.update(
            **({"layout_id": episode["layout_id"]} if "layout_id" in episode else {}),
            outcome=episode["outcome"],
            task_result=episode["task_result"],
            seed=slot.seed,
            resolved_config=self.config.as_dict(),
            simulation_device=data["device"],
            robot_tensor_device=data["tensor_device"],
            video=str(slot.output.relative_to(self.output) / video["path"]) if video else None,
            render_gpu_effective=(
                self.device_roles["renderer"]["rtx_gpu_index"]
                if self.renderer is not None and self.renderer.last is not None
                else None
            ),
        )
    if (replay := getattr(self, "replay", None)) is not None:
        data["replay"] = replay.comparison(data, self.steps)
    if self._closed and self.dataset_recorder is not None:
        recorder = self.dataset_recorder
        if replay is not None and replay.export_hdf5:
            verified = bool(data["valid"] and data["replay"]["matches"])
            data["hdf5"] = recorder.path.name if verified else recorder.partial.name
            data["replay"]["export_hdf5"] = {
                "requested": True,
                "verified": verified,
                "path": data["hdf5"],
            }
            if verified:
                if replay.source_layout_bytes is not None:
                    from ruabench.runner.recording.eval_layout import FILENAME

                    (self.output / FILENAME).write_bytes(replay.source_layout_bytes)
                    data["eval_layout"] = FILENAME
                data["layout_id"] = replay.layout_id
                self._link_episode_outputs(slot)
                recorder.replay_verified = True
                recorder.finalize(data)
            else:
                recorder.close()
        else:
            complete = not recorder.save_replay or (
                data["valid"] and data["outcome"] != "client_aborted" and "eval_layout" in data
            )
            data["hdf5"] = recorder.path.name if complete else recorder.partial.name
            self._link_episode_outputs(slot)
            if complete:
                recorder.finalize(data)
            else:
                recorder.close()
        self.dataset_recorder = None
    if self._closed and getattr(self, "replay_recorder", None) is not None:
        recorder = self.replay_recorder
        complete = bool(
            data["valid"] and data["outcome"] != "client_aborted" and "eval_layout" in data
        )
        filename = recorder.path.name if complete else recorder.partial.name
        data["replay_trace"] = filename
        data["hdf5"] = filename
        self._link_episode_outputs(slot)
        if complete:
            recorder.finalize(data)
        else:
            recorder.close()
        self.replay_recorder = None
    (self.output / "result.json").write_text(json.dumps(data, indent=2))
    self._report_written = True
    return data


def _link_episode_outputs(self, slot):
    video = slot.output / "video"
    primary = self.renderer._view_alias("wrist") if self.renderer is not None else "wrist"
    for name, source in (
        ("events.jsonl", slot.output / "events.jsonl"),
        ("review.mp4", video / "review.mp4"),
        ("wrist.mp4", video / f"{primary}.mp4"),
        *((path.name, path) for path in sorted(video.glob("wrist_*.mp4"))),
    ):
        target = self.output / name
        if source.is_file() and not target.exists():
            try:
                os.link(source, target)
            except OSError as error:
                import errno

                if error.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
                    raise
                target.symlink_to(os.path.relpath(source, target.parent))
