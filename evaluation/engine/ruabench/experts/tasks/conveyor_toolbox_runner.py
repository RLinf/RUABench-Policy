"""Native toolbox episode: collision checks, IK, measured observations and execution.

FCL, USD and Isaac imports remain inside the code paths that need them.
Importing this module does not construct a simulator or start an episode."""

import json as json
import re as re
import time as time
from contextlib import ExitStack as ExitStack
from copy import deepcopy as deepcopy
from dataclasses import asdict as asdict
from functools import lru_cache as lru_cache
from math import acos as acos
from math import ceil as ceil
from math import sin as sin
from pathlib import Path as Path
from types import SimpleNamespace as SimpleNamespace

import numpy as np
from omegaconf import OmegaConf as OmegaConf
from scipy.optimize import least_squares as least_squares
from scipy.spatial.transform import Rotation as Rotation

from ruabench.core.state import contact_forces_by_arm as contact_forces_by_arm
from ruabench.core.state import state_json as state_json
from ruabench.core.types import EEGoal as EEGoal
from ruabench.core.types import Pose as Pose
from ruabench.env.camera import CameraUtils as CameraUtils
from ruabench.env.planner.arm_actions import pending_chunk_ids as pending_chunk_ids
from ruabench.env.planner.geometry import rotation_distance as rotation_distance
from ruabench.env.planner.kinematics.urdf import load_urdf as load_urdf
from ruabench.experts.tasks import conveyor_toolbox_episode as _native_episode
from ruabench.experts.tasks.conveyor_toolbox_episode import (
    NativeToolboxEpisode as NativeToolboxEpisode,
)
from ruabench.experts.tasks.conveyor_toolbox_episode import (
    opening_direction_evidence as opening_direction_evidence,
)
from ruabench.experts.tasks.conveyor_toolbox_episode import (
    tracking_commands as tracking_commands,
)
from ruabench.runner.environment import EnvironmentSlot as EnvironmentSlot
from ruabench.runner.environment import RUABenchEnvironment as RUABenchEnvironment
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.task_families.conveyor_toolbox import (
    native_geometry as _native_geometry,
)
from ruabench.task.shared.task_families.conveyor_toolbox import (
    native_realtime as _native_realtime,
)
from ruabench.task.shared.task_families.conveyor_toolbox.bridge import (
    MissingCapability as MissingCapability,
)
from ruabench.task.shared.task_families.conveyor_toolbox.bridge import (
    NativeToolboxBridge as NativeToolboxBridge,
)
from ruabench.task.shared.task_families.conveyor_toolbox.bridge import (
    ToolboxRuntimeAdapter as ToolboxRuntimeAdapter,
)
from ruabench.task.shared.task_families.conveyor_toolbox.bridge import (
    measured_world_snapshot as measured_world_snapshot,
)
from ruabench.task.shared.task_families.conveyor_toolbox.bridge import numbers as numbers
from ruabench.task.shared.task_families.conveyor_toolbox.expert import (
    CalibratedToolboxTargets as CalibratedToolboxTargets,
)
from ruabench.task.shared.task_families.conveyor_toolbox.expert import (
    ExecutionReceipt as ExecutionReceipt,
)
from ruabench.task.shared.task_families.conveyor_toolbox.expert import (
    ToolboxCalibration as ToolboxCalibration,
)
from ruabench.task.shared.task_families.conveyor_toolbox.expert import (
    ToolboxDraftExpert as ToolboxDraftExpert,
)
from ruabench.task.shared.task_families.conveyor_toolbox.expert import WorldCommand as WorldCommand
from ruabench.task.shared.task_families.conveyor_toolbox.expert import entity_pose as entity_pose
from ruabench.task.shared.task_families.conveyor_toolbox.native import box_mesh as box_mesh
from ruabench.task.shared.task_families.conveyor_toolbox.native import (
    interpolated_pose as interpolated_pose,
)
from ruabench.task.shared.task_families.conveyor_toolbox.native import (
    permitted_delivery_contact as permitted_delivery_contact,
)
from ruabench.task.shared.task_families.conveyor_toolbox.native_geometry import (
    CoordinatedCollisionCheck as CoordinatedCollisionCheck,
)
from ruabench.task.shared.task_families.conveyor_toolbox.native_geometry import (
    refine_urdf_target as refine_urdf_target,
)
from ruabench.task.shared.task_families.conveyor_toolbox.native_geometry import (
    rotation as rotation,
)
from ruabench.task.shared.task_families.conveyor_toolbox.native_observations import (
    NativeToolboxObservations as NativeToolboxObservations,
)
from ruabench.task.shared.task_families.conveyor_toolbox.native_observations import (
    camera_mount_error as camera_mount_error,
)
from ruabench.task.shared.task_families.conveyor_toolbox.native_observations import (
    configure_drop_support_contacts as configure_drop_support_contacts,
)
from ruabench.task.shared.task_families.conveyor_toolbox.native_observations import (
    select_tool_display as select_tool_display,
)
from ruabench.task.shared.task_families.conveyor_toolbox.schema import (
    MEASUREMENT_SCHEMA as MEASUREMENT_SCHEMA,
)
from ruabench.task.shared.task_families.conveyor_toolbox.schema import holding_arms as holding_arms
from ruabench.task.shared.task_families.conveyor_toolbox.schema import lid_angle as lid_angle
from ruabench.task.shared.task_families.conveyor_toolbox.schema import (
    register_native_env_lookup as register_native_env_lookup,
)

_RunBoundary = _native_episode._RunBoundary
_ik_chain = _native_geometry._ik_chain
_VisualMeshRaycaster = _native_realtime._VisualMeshRaycaster
_RealtimeToolboxSlotObserver = _native_realtime._RealtimeToolboxSlotObserver


class ToolboxEnvironment(RUABenchEnvironment):
    """Single-world offline task with frame-synchronous instance masks on all three cameras."""

    in_process_camera_views = ("external", "left_wrist", "right_wrist")
    WARMUP_PHYSICS_STEPS = 0
    episode = None

    def _initialize(self):
        if (
            len(self.seeds) != 1
            or not self._offline
            or self.factory is not None
            or self.command_bridge is not None
        ):
            raise ValueError(
                "the toolbox environment supports one offline expert or unactuated episode"
            )
        if not self.config.environment.camera.enabled:
            raise ValueError("toolbox scoring requires RGB and instance masks; enable --camera")
        if self.collection_readiness:
            raise ValueError(
                "the toolbox environment does not implement retained collection sessions"
            )
        super()._initialize()

    def build(self):
        directory = self.output / "env_0"
        evidence = directory / "toolbox"
        evidence.mkdir(parents=True)
        self.episode = NativeToolboxEpisode.from_config(self.episode_configs[0], evidence)
        self.episode.build(self, self.tasks[0], directory)
        self.initial_settle_steps = self.episode.settle_steps
        # Both instance masks and expert decisions are sampled at control boundaries.
        self.camera_hz = self.expert_decision_hz = self.config.run.control_hz
        self.sim = self.episode.world.sim
        self.tensor_device = str(self.sim.device)
        self.gpu_physics = self.config.environment.simulation.device.startswith("cuda")
        self._verify_physics_settings()
        slot = self.slots[0]
        self._capture_eval_layout(slot)
        (directory / "initial_state.json").write_text(state_json(slot.state))

    def _dataset_videos(self, slot):
        primary = CameraUtils.primary_wrist_view(self.config.environment.camera)
        wrists = {
            f"wrist_{arm}": slot.recorders[f"{arm}_wrist"].path
            for arm in self.episode.wrist_cameras
        }
        return [
            ("review.mp4", slot.recorders["external"].path),
            ("wrist.mp4", wrists[primary]),
            *((f"{view}.mp4", path) for view, path in wrists.items()),
        ]

    def _archive_before_reset(self, slot):
        episode = self.episode
        episode.close()
        episode.save_report(observation_only=episode.expert is None)
        super()._archive_before_reset(slot)
        archive = slot.output / "episodes" / slot.episode_id
        report_path = archive / "result.json"
        report = json.loads(report_path.read_text())
        report["videos"] = self._video_reports(slot)
        report_path.write_text(json.dumps(report, indent=2))
        episode.output.rename(archive / "toolbox")
        slot.recorders.clear()
        episode.output.mkdir()
        episode.reset_progress()

    def _reset_task(self, slot):
        # The scene topology is fixed. Restore the hinged pair and both sampled tools
        # together, including their velocities, before settling or scoring.
        episode = self.episode
        episode.config, episode.task = slot.config, slot.task
        episode.observations.task = slot.task
        select_tool_display(slot.world.sim.stage, slot.task.sampled["requested_tool"])
        slot.world.steps = 0
        for entity in slot.original.entities:
            if entity.entity_id in episode.paths:
                slot.world.scene.set_initial_pose(
                    entity.entity_id, entity.position, entity.parameters["initial_orientation_wxyz"]
                )

    def _settle_worlds(self, slots):
        for slot in slots:
            slot.world.settle(self.episode.settle_steps)
            self.episode.start_measurements()

    def snapshot_slot(self, slot, *, include_contact_history=True, evaluate=False):
        slot.state = slot.world_state = self.episode.observations.read_task_state()
        return self.episode.task_result if evaluate else None

    def _save_reset_sample(self, slot):
        slot.result = self.episode.task_result
        if slot.result.status != TaskStatus.RUNNING:
            raise RuntimeError(f"invalid toolbox reset: {slot.result.reason}")
        super()._save_reset_sample(slot)

    def observe(self, *, _transport=False):
        observation = super().observe(_transport=_transport)
        images = self.episode.observations.last_rgbs
        observation["images"] = {
            view: {"rgb": images["head" if view == "external" else view][None, ...]}
            for view in self.in_process_camera_views
        }
        return observation

    def _info(self):
        info = super()._info()
        slot = self.slots[0]
        camera_time = self.episode.observations.visibility["time_s"]
        info["timestamps"]["camera_sim_time_s"] = np.asarray(
            [slot.start_step / slot.world.physics_hz + camera_time]
        )
        return info

    def _prepare_expert_handoff(self):
        # The native expert uses the same arm controllers as manual actions.
        self.slots[0].actions.cancel()
        self._iterator = None

    def _iterations(self, *, resume=False):
        episode, slot = self.episode, self.slots[0]
        limit = min(
            round(self.config.run.max_sim_time_s * episode.world.physics_hz),
            self.config.run.max_env_steps,
        )

        def boundary():
            if self.stop.is_set() or slot.episode_id in self.cancelled:
                return "client_aborted"
            if episode.world.steps >= limit:
                return "timeout"
            if self.replay is not None and episode.world.steps >= self.replay.steps:
                return "replay_source_end"
            return None

        episode.run_boundary = boundary
        if self.epoch is None:
            self.epoch = time.monotonic()
        try:
            if self.expert_enabled:
                episode.run_expert()
            else:
                while (
                    slot.active
                    and episode.task_result.status == TaskStatus.RUNNING
                    and not boundary()
                ):
                    episode.advance_period()
                    self.steps = slot.start_step + episode.world.steps
                    if episode.task_result.status == TaskStatus.RUNNING and not boundary():
                        yield
                    else:
                        break
        except _RunBoundary:
            pass
        finally:
            self.steps = slot.start_step + episode.world.steps

        result = episode.task_result
        if result.status != TaskStatus.RUNNING:
            outcome = result.status.value
        elif boundary():
            outcome = boundary()
        elif episode.expert and episode.expert.stop_reason:
            raise RuntimeError("toolbox expert stopped: " + episode.expert.stop_reason)
        else:
            raise RuntimeError("toolbox episode ended without a terminal result")
        if outcome == "success" and not episode.opened_away_measured:
            raise RuntimeError("success is missing measured lid opening towards the left arm")
        episode.close_videos()
        self.finish_slot(slot, outcome)

    def _cleanup(self):
        if self._closed:
            return []
        episode = self.episode
        errors = []
        if episode is not None:
            try:
                episode.close()
            except Exception as exc:
                errors.append(f"toolbox cleanup: {exc}")
            try:
                episode.save_report(
                    error=self.infrastructure_error or "; ".join(errors) or None,
                    observation_only=not self.expert_enabled,
                )
            except Exception as exc:
                errors.append(f"toolbox report: {exc}")
        if errors:
            self.invalidate_remaining("; ".join(errors))
        return errors + super()._cleanup()


class ToolboxRealtimeEnvironment(RUABenchEnvironment):
    """Multi-env & realtime compatible B-TOOLBOX-01 environment using RenderProcess + USD visual-mesh raycasting."""

    def _before_sim_reset(self):
        for slot in self.slots:
            ns = getattr(slot.world, "namespace", "/World") or "/World"
            select_tool_display(self.sim.stage, slot.task.sampled["requested_tool"], namespace=ns)
            drop_bindings = None
            if slot.task.config.get("drop_monitor") is not None:
                drop_bindings = configure_drop_support_contacts(slot.world, offset=slot.offset)
            slot.world._toolbox_drop_bindings = drop_bindings

    def _ensure_slot_toolbox_adapter(self, slot):
        observer = getattr(slot.world, "_toolbox_rt_observer", None)
        if observer is not None and observer.world is slot.world:
            observer.task = slot.task
            return observer
        source = Path(slot.world.get_robot("left").model["usd_path"]).parent
        metadata = json.loads((source / "metadata.json").read_text())
        grasp_offset = Pose(**metadata["grasp_frame_in_link6"])
        observer = _RealtimeToolboxSlotObserver(
            slot,
            self.config.environment.camera,
            grasp_offset=grasp_offset,
            drop_bindings=getattr(slot.world, "_toolbox_drop_bindings", None),
        )
        bridge = NativeToolboxBridge(
            slot.world,
            SimpleNamespace(chunk_step=lambda payload: None),
            setup_id="dual_arx5_toolbox",
            read_snapshot=lambda w=slot.world, s=slot: self._slot_bridge_snapshot(s, w),
            tool_offsets={
                name: (metadata["grasp_frame"], grasp_offset) for name in slot.world.robots
            },
        )

        def reset_scene(task, scene, _slot=slot, _obs=observer):
            ns = getattr(_slot.world, "namespace", "/World") or "/World"
            select_tool_display(_slot.world.sim.stage, task.sampled["requested_tool"], namespace=ns)
            for entity in _slot.original.entities:
                if entity.entity_id in _obs.paths:
                    scene.set_initial_pose(
                        entity.entity_id,
                        entity.position,
                        entity.parameters["initial_orientation_wxyz"],
                    )
            self.sim.forward()
            self._update_state(self.sim.get_physics_dt(), advance_process=False)
            _obs.invalidate_visibility()

        slot.world.scene.toolbox_runtime_adapter = ToolboxRuntimeAdapter(
            bridge,
            observations=observer,
            reset_scene=reset_scene,
        )
        slot.world._toolbox_rt_observer = observer
        return observer

    @staticmethod
    def _slot_bridge_snapshot(slot, world):
        snap = measured_world_snapshot(world)
        if slot.start_step:
            snap["sim_time_s"] -= slot.start_step / world.physics_hz
        return snap

    def _reset_task(self, slot):
        observer = self._ensure_slot_toolbox_adapter(slot)
        observer.invalidate_visibility()
        super()._reset_task(slot)

    def _augment_snapshot(self, slot):
        super()._augment_snapshot(slot)
        observer = self._ensure_slot_toolbox_adapter(slot)
        observer.augment_state(slot.state)


register_native_env_lookup(lambda: (ToolboxEnvironment, ToolboxRealtimeEnvironment))
