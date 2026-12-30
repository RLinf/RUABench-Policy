"""Pure, side-effect-free TaskEnv base class and TaskSlot lifecycle container."""

from __future__ import annotations

import copy
import gc
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from ruabench.core.config import get_task_registry
from ruabench.core.language import sample_episode_language
from ruabench.core.task_contract import copy_state_fields, task_contract
from ruabench.env.base_env import BaseEnv
from ruabench.env.observation import local_prim_path
from ruabench.env.observation import projection as observation_projection
from ruabench.env.robot import controllers as robot_controllers

__all__ = ["TaskEnv", "TaskSlot"]


@dataclass(slots=True)
class TaskSlot:
    """Own one environment slot's pure task, world, motion, control, and state."""

    index: int
    seed: int
    task: Any
    world: Any
    original: Any
    output: Path
    config: Any = field(default=None, kw_only=True)
    offset: tuple[float, float, float] = field(default=(0.0, 0.0, 0.0), kw_only=True)
    episode_id: str = field(default_factory=lambda: uuid4().hex, kw_only=True)
    active: bool = field(default=True, kw_only=True)
    valid: bool = field(default=True, kw_only=True)
    infrastructure_error: str | None = field(default=None, kw_only=True)
    infrastructure_reason: str | None = field(default=None, kw_only=True)
    outcome: str = field(default="timeout", kw_only=True)
    state: dict = field(default_factory=dict, kw_only=True)
    world_state: dict = field(default_factory=dict, kw_only=True)
    local_contact_pairs: dict[tuple[str, ...] | None, Any] = field(
        default_factory=dict, kw_only=True
    )
    motion: Any = field(default=None, kw_only=True)
    actions: Any = field(default=None, kw_only=True)
    iks: dict = field(default_factory=dict, kw_only=True)
    result: Any = field(default=None, kw_only=True)
    start_step: int = field(default=0, kw_only=True)
    substep_wrenches: tuple = field(default=(), kw_only=True)

    @property
    def ik(self):
        return self.iks.get("default")

    @ik.setter
    def ik(self, value):
        if value is None:
            self.iks.pop("default", None)
        else:
            self.iks["default"] = value


class TaskEnv(BaseEnv):
    """Pure task environment lifecycle: worlds, tasks, robot control, observations, and stepping."""

    command_bridge = None
    _client = False
    _manual = False
    expert_enabled = False
    resource_meter = None
    renderer = None
    device_roles = None
    gpu_inventory = None
    slots: list[Any]
    steps: int = 0

    def _offline_manual_expert(self) -> bool:
        return False

    def validate_devices(self):
        """Use the same visible CUDA/RTX mapping as ordinary session startup."""
        requested = {"renderer": self.render_gpu}
        pool = self.config.environment.rendering.get("render_pool", ())
        requested.update((f"renderer_{i}", worker.gpu) for i, worker in enumerate(pool[1:], 1))
        device = self.config.environment.simulation.device
        if device != "cpu":
            requested["physics"] = int(device.split(":")[1])
        motion_device = self.config.environment.robot.motion.device
        if self.expert_enabled or (
            (getattr(self, "factory", None) is not None or self.command_bridge is not None)
            and motion_device
        ):
            requested["planner"] = int(motion_device.split(":")[1])
        if self.device_roles is not None and all(
            role in self.device_roles and self.device_roles[role]["cuda_ordinal"] == ordinal
            for role, ordinal in requested.items()
        ):
            return
        self.gpu_inventory, self.device_roles = self.resolve_device_roles(requested)

    def _create_task(self, seed, config=None):
        config = self.config if config is None else config
        task = get_task_registry().create_task(config.task_id, config.runtime_task)
        if task_contract(task)._initial_episode_seed != seed:
            task.sample_episode(seed)
        return task

    def _build_world_batch(self, settings, *, spawn_cameras: bool = True):
        """Build the batched Isaac scene, verify PhysX ordering, and spawn cameras."""
        from ruabench.env.camera import CameraManager
        from ruabench.env.world import IsaacWorld

        self.interactive_scene = IsaacWorld.build_batch(
            [slot.world for slot in self.slots],
            [slot.original for slot in self.slots],
            shared_sim=self.sim,
        )
        self.robot_batch = self.interactive_scene.articulations["robot"]
        self.visual_objects = [
            obj for slot in self.slots for obj in slot.world.scene.objects.values()
        ]
        self.body_batches = [
            (body, [slot.world.scene.get(name) for slot in self.slots])
            for name, body in self.interactive_scene.rigid_objects.items()
            if all(name in slot.world.scene.objects for slot in self.slots)
        ]
        poses = []
        for slot in self.slots:
            slot.offset = slot.world.offset
            pose = dict(slot.world.scene.loader.data["camera"])
            pose.update(
                position=[a + b for a, b in zip(settings.camera.position_m, slot.offset)],
                orientation=list(settings.camera.orientation_wxyz),
                fovy=settings.camera.vertical_fov_degrees,
            )
            poses.append(pose)
        if spawn_cameras:
            self.camera = self.session.own(CameraManager(settings.camera))
            self.camera.spawn_batch(poses)
        self._before_sim_reset()
        self._disable_room_background_physics()
        self.sim.reset()
        self._verify_physics_settings()
        self._verify_batch_ordering()
        return poses

    def _verify_batch_ordering(self):
        """Verify PhysX batched body, contact, and robot prim paths match slot routing."""
        for shared, objects in self.body_batches:
            if len(shared.root_physx_view.prim_paths) != len(objects) or any(
                not path.startswith(obj.prim_path + "/") and path != obj.prim_path
                for path, obj in zip(shared.root_physx_view.prim_paths, objects)
            ):
                raise RuntimeError("batched body ordering does not match environment routing")
            sensor = objects[0].contact
            if sensor is not None and objects[0].contact_batch_size > 1:
                if list(sensor.body_physx_view.prim_paths) != list(
                    shared.root_physx_view.prim_paths
                ):
                    raise RuntimeError("batched contact ordering does not match rigid bodies")
                if sensor.contact_physx_view.filter_count != len(sensor.cfg.filter_prim_paths_expr):
                    raise RuntimeError("batched contact filter shape does not match named contacts")
        expected_paths = [s.world.robot.prim_path for s in self.slots]
        if list(self.robot_batch.root_physx_view.prim_paths) != expected_paths:
            raise RuntimeError("batched robot ordering does not match environment routing")
        for arm_id, arm0 in self.slots[0].world.robots.items():
            shared_art = arm0.articulation
            if shared_art is not None and all(
                arm_id in s.world.robots and s.world.robots[arm_id].articulation is shared_art
                for s in self.slots
            ):
                arm_paths = [s.world.robots[arm_id].prim_path for s in self.slots]
                if list(shared_art.root_physx_view.prim_paths) != arm_paths:
                    raise RuntimeError(
                        f"batched robot ordering for {arm_id} does not match environment routing"
                    )

    def _initialize_and_warmup_slots(self, settings, *, emit_factory=None):
        """Initialize robots/scenes, warm physics kernels, reset tasks, and settle worlds."""
        from omegaconf import OmegaConf

        from ruabench.env.planner.executor import MotionExecutor

        dt = self.sim.get_physics_dt()
        warmup_rng_states = {slot.index: slot.task.rng.getstate() for slot in self.slots}
        eval_hz = (
            getattr(settings.simulation, "eval_hz", settings.simulation.physics_hz)
            or settings.simulation.physics_hz
        )
        settle_max_gap = max(0.02, 1.5 / eval_hz)
        for slot in self.slots:
            world = slot.world
            world.initialize_robots(dt)
            world.scene.initialize(dt)
            world.reset()
            self._reset_task(slot)
            emit = emit_factory(slot) if emit_factory is not None else None
            slot.motion = MotionExecutor(
                world.robot,
                None,
                None,
                OmegaConf.to_container(settings.robot.motion, resolve=True),
                emit=emit,
                settle_max_gap=settle_max_gap,
            )
            self.snapshot_slot(slot)
        # Warm physics kernels before the timed episode, then restore the sampled state.
        for _ in range(self.WARMUP_PHYSICS_STEPS):
            for slot in self.slots:
                slot.world.control_robots(write=False)
            self.step_sim(render=False)
            self._update_state(dt)
        for slot in self.slots:
            slot.world.reset()
            slot.task.rng.setstate(warmup_rng_states[slot.index])
            self._reset_task(slot)
        self._settle_worlds(self.slots)
        if settings.simulation.get("tactile_feedback", False):
            for slot in self.slots:
                for robot in slot.world.robots.values():
                    robot.reset_tactile_peaks()
        for slot in self.slots:
            self.snapshot_slot(slot)
            self._project_reset_visuals(slot)

    def _rebuild_worlds(self, candidates, changed):
        was_frozen = getattr(self, "_owns_gc_freeze", False)
        if was_frozen:
            gc.unfreeze()
            self._owns_gc_freeze = False
        specs = [slot.original for slot in self.slots]
        for slot in self.slots:
            slot.world.scene.set_defer_visual_usd(False)
        for slot, task, spec, seed, config in candidates:
            specs[slot.index] = spec
        # Drop old view owners before the SDK rebinds the current topology.
        self.robot_batch = None
        self.body_batches = []
        self.visual_objects = []
        paths = self.rebuild_world_batch(
            [slot.world for slot in self.slots],
            specs,
            changed,
        )
        self.interactive_scene._ruabench_process_objects = None
        self._configure_solver()
        self.robot_batch = self.interactive_scene.articulations["robot"]
        self.visual_objects = [
            obj for slot in self.slots for obj in slot.world.scene.objects.values()
        ]
        self.body_batches = [
            (body, [slot.world.scene.get(name) for slot in self.slots])
            for name, body in self.interactive_scene.rigid_objects.items()
            if all(name in slot.world.scene.objects for slot in self.slots)
        ]
        if was_frozen:
            gc.collect()
            gc.freeze()
            self._owns_gc_freeze = True
        return paths

    def _gpu_reload_lock_tag(self):
        from ruabench.env.camera.render.material_reload import gpu_reload_lock_tag

        return gpu_reload_lock_tag(
            getattr(self, "config", None),
            getattr(self, "render_gpu", None),
            getattr(self, "device_roles", None),
        )

    def _sample_episode_language(self, task, seed):
        return sample_episode_language(task, seed)

    def _reset_background_clutter(self, task, context):
        """Restore sampled background clutter poses without importing task modules."""
        record = getattr(task, "sampled", {}).get("background_clutter", {})
        for item in record.get("objects", ()):
            context.set_initial_pose(
                item["entity_id"], item["position_m"], item["orientation_wxyz"]
            )

    def _reset_task(self, slot):
        from ruabench.env.scene.objects import SceneObject

        # Restore dynamic roots before task-specific initialization, including same-seed resets.
        for obj in slot.world.scene.objects.values():
            if obj.__class__ is SceneObject and obj.body is not None:
                obj.set_pose(
                    obj.spec.position,
                    obj.spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )
        context = SimpleNamespace(
            episode_id=slot.episode_id,
            robot_contact_metadata=(
                {
                    "contact_link_names": robot.finger_links,
                    "contact_link_groups": robot.contact_link_groups,
                }
                if (robot := getattr(slot.world, "robot", None)) is not None
                and getattr(robot, "contact_link_groups", None)
                else None
            ),
            entity_specs={
                entity.entity_id: (
                    replace(
                        entity,
                        prim_path=local_prim_path(
                            slot.world.scene.entity_specs[entity.entity_id].prim_path,
                            slot.world.namespace,
                        ),
                    )
                    if entity.entity_id in slot.world.scene.entity_specs
                    else entity
                )
                for entity in slot.original.entities
            },
            set_initial_pose=lambda name, pos, orientation=(1, 0, 0, 0): (
                slot.world.scene.set_initial_pose(
                    name,
                    tuple(a + b for a, b in zip(pos, slot.offset)),
                    orientation,
                )
            ),
            main_camera_path=(
                slot.world.namespace + "/Camera" if slot.world.config.camera.enabled else None
            ),
            main_camera_resolution=(
                slot.world.config.camera.width,
                slot.world.config.camera.height,
            ),
            wrist_camera_path=(
                slot.world.namespace + "/WristCamera"
                if slot.world.config.camera.wrist.enabled
                else None
            ),
            entity_prim_paths={
                name: entity.prim_path for name, entity in slot.world.scene.entity_specs.items()
            },
            get=slot.world.scene.get,
            select=slot.world.scene.select,
            reset_connections=lambda: slot.world.scene.reset_connections(),
            set_state_reader=lambda reader: slot.world.scene.set_state_reader(reader),
            toolbox_runtime_adapter=getattr(slot.world.scene, "toolbox_runtime_adapter", None),
        )
        slot.task.reset(context, slot.task.rng)
        slot.world.scene._substep_robot_contacts = context.robot_contact_metadata
        should_cast = task_contract(slot.task).should_cast_rays
        scene_mgr = slot.world.scene
        if (
            should_cast is not None
            and getattr(scene_mgr, "rays", None)
            and not getattr(scene_mgr, "_ruabench_lazy_rays_wrapped", False)
        ):
            orig_get_ray_results = scene_mgr.get_ray_results

            def _lazy_get_ray_results(entities=None, robot_state=None, *, ray_ids=None, lazy=False):
                if entities is not None and not should_cast(entities):
                    return {}
                return orig_get_ray_results(entities, robot_state, ray_ids=ray_ids, lazy=lazy)

            scene_mgr.get_ray_results = _lazy_get_ray_results
            scene_mgr._ruabench_lazy_rays_wrapped = True
        self._sample_episode_language(slot.task, slot.seed)
        self._reset_background_clutter(slot.task, context)
        batch = getattr(self.interactive_scene, "_ruabench_rigid_state", None)
        if batch is not None:
            batch.data = type(batch.data)(batch.view, batch.bodies[0].device)
            batch.refresh(0.0)

    @staticmethod
    def _project_reset_visuals(slot):
        commands = task_contract(slot.task).visual_commands_at_reset
        if commands is not None:
            slot.world.apply_devices(commands(slot.state))

    # --- Robot action controllers & IK ---
    _refresh_motion = robot_controllers._refresh_motion
    _named_refresh_motion = robot_controllers._named_refresh_motion
    action_spec = property(robot_controllers.action_spec)
    _finish_manual_actions = robot_controllers._finish_manual_actions
    _submit_chunk = robot_controllers._submit_chunk
    _submit_arm_chunks = robot_controllers._submit_arm_chunks
    _update_controls = robot_controllers._update_controls
    apply_action = robot_controllers.apply_action

    def build_action_controllers(self, *, emit=None, agent_process=None):
        return robot_controllers.build_action_controllers(
            self, emit=emit, agent_process=agent_process
        )

    def _named_build_action_controllers(self, *, emit=None, agent_process=None):
        return robot_controllers._named_build_action_controllers(
            self, emit=emit, agent_process=agent_process
        )

    def _start_action_ik(self, slot, arm_id, config):
        from ruabench.env.planner.curobo import (
            ProcessIK,
            SharedIKHandle,
            SharedIKWorker,
            model_identity,
        )

        robot = slot.world.robots[arm_id]
        desc = robot.description()
        if len(slot.world.robots) > 1:
            for existing in slot.iks.values():
                if (
                    isinstance(existing, SharedIKHandle)
                    and not existing.worker.closed
                    and model_identity(existing.robot)[1:] == model_identity(desc)[1:]
                ):
                    ik = self.session.own(existing.worker.handle(desc))
                    slot.iks[arm_id] = ik
                    return ik
            output = slot.output / arm_id
            output.mkdir(parents=True, exist_ok=True)
            worker = SharedIKWorker(config, desc, output)
            ik = self.session.own(worker.handle(desc))
            try:
                worker.start(current=robot.arm_positions())
            except (OSError, RuntimeError) as error:
                self.session.close_one(ik)
                raise RuntimeError(f"could not start IK for {arm_id}: {error}") from error
        else:
            output = slot.output
            output.mkdir(parents=True, exist_ok=True)
            ik = self.session.own(ProcessIK(config, desc, output))
            try:
                ik.start(current=robot.arm_positions())
            except (OSError, RuntimeError) as error:
                self.session.close_one(ik)
                raise RuntimeError(f"could not start IK for {arm_id}: {error}") from error
        slot.iks[arm_id] = ik
        if self.resource_meter is not None:
            self.resource_meter.pids.add(ik.process.pid)
        return ik

    # --- Observation projection & rendering ---
    world_state = observation_projection.world_state
    _slot_proprio = observation_projection._slot_proprio
    _robot_observation = observation_projection._robot_observation
    _view_observation = observation_projection._view_observation
    observation_spec = property(observation_projection.observation_spec)
    _build_renderer = observation_projection._build_renderer
    _update_state = observation_projection._update_state
    _augment_snapshot = observation_projection._augment_snapshot
    render_poses = observation_projection.render_poses
    _render_paths = observation_projection._render_paths
    project_capture_visuals = observation_projection.project_capture_visuals
    render_frame_processors = observation_projection.render_frame_processors
    _emit_visual_entries = staticmethod(observation_projection._emit_visual_entries)
    _mark_visuals_synced = observation_projection._mark_visuals_synced
    _collect_render_visuals = observation_projection._collect_render_visuals
    render_visuals = observation_projection.render_visuals
    sync_render_frame = observation_projection.sync_render_frame
    visual_observation_ready = observation_projection.visual_observation_ready
    _translate_local_contacts_and_rays = staticmethod(
        observation_projection._translate_local_contacts_and_rays
    )

    def step_physics(
        self,
        dt: float,
        *,
        physics_dt: float | None = None,
        substeps: int = 1,
        advance_process: bool = True,
        process_dt: float | None = None,
        render: bool = False,
    ) -> None:
        """Advance controls, physics, and state caches for one control interval."""
        step_dt = dt if physics_dt is None else physics_dt
        self._update_controls(dt, physics_dt=step_dt, substeps=substeps)
        for _ in range(substeps):
            self.step_sim(render=render)
            self.steps += 1
        self._update_state(
            step_dt,
            advance_process=advance_process,
            process_dt=dt if process_dt is None else process_dt,
        )

    def snapshot_slot(self, slot, *, include_contact_history=True, evaluate=False):
        contract = task_contract(slot.task)
        robots = getattr(slot.world, "robots", {})
        if hasattr(slot.world, "get_state_pair") and (
            len(robots) <= 1 or contract.use_paired_state_snapshot
        ):
            if getattr(slot.world, "_supports_local_only_state", False):
                world_state, local_state = slot.world.get_state_pair(
                    slot.offset,
                    include_contact_history=include_contact_history,
                    local_only=not self.expert_enabled,
                )
            else:
                world_state, local_state = slot.world.get_state_pair(
                    slot.offset, include_contact_history=include_contact_history
                )
            if len(robots) == 1:
                name = slot.world.robot.robot_id
                world_state["robots"] = {name: world_state["robot"]}
                local_state["robots"] = {name: local_state["robot"]}
            if slot.start_step:
                delta_t = slot.start_step / slot.world.physics_hz
                world_state["sim_time_s"] -= delta_t
                local_state["sim_time_s"] -= delta_t
            if self.expert_enabled:
                slot.world_state = world_state
            else:
                slot.world_state = {
                    "sim_time_s": world_state["sim_time_s"],
                    "robot": world_state["robot"],
                    "robots": world_state.get("robots", {}),
                }
            namespace = slot.world.namespace
            self._translate_local_contacts_and_rays(
                local_state,
                slot.offset,
                namespace,
                slot.local_contact_pairs,
                getattr(slot.world.scene.contact_pairs, "_sorted_pairs_ver", None),
            )
            slot.state = local_state
        else:
            if include_contact_history:
                state = slot.world.get_state()
            else:
                state = slot.world.get_state(include_contact_history=False)
            if slot.start_step:
                state["sim_time_s"] -= slot.start_step / slot.world.physics_hz
            slot.world_state = {
                "sim_time_s": state["sim_time_s"],
                "robot": dict(state["robot"]),
                "robots": {name: dict(row) for name, row in state.get("robots", {}).items()},
            }
            if self.expert_enabled:
                slot.world_state.update(state)
                slot.world_state["robots"] = {
                    name: dict(row) for name, row in state.get("robots", {}).items()
                }
                slot.world_state["robot"] = dict(state["robot"])
                slot.world_state["entities"] = {k: dict(v) for k, v in state["entities"].items()}
                if "rays" in state:
                    slot.world_state["rays"] = {
                        name: dict(ray) for name, ray in state["rays"].items()
                    }
            slot.state = self._local_state(
                state,
                slot.offset,
                owned=True,
                namespace=slot.world.namespace,
                contact_pair_cache=slot.local_contact_pairs if "contact_pairs" in state else None,
            )
            if any(slot.offset):
                for name, robot in slot.world.robots.items():
                    localize = getattr(robot, "localize_tool_state", None)
                    if localize is not None:
                        localize(slot.state["robots"][name], slot.offset)
                        if name == slot.world.robot.robot_id:
                            localize(slot.state["robot"], slot.offset)
        evaluate_first = evaluate and contract.evaluate_before_state_fields
        result = slot.task.evaluate(slot.state) if evaluate_first else None
        extra = slot.task.state_fields()
        if extra:
            if extra.keys() & slot.state.keys():
                raise ValueError("task state fields cannot overwrite world fields")
            slot.state.update(extra)
            if self.expert_enabled:
                cached_w_extra = contract._cached_world_extra
                if cached_w_extra is not None and cached_w_extra[0] is extra:
                    slot.world_state.update(cached_w_extra[1])
                else:
                    slot.world_state.update(copy_state_fields(extra))
        self._augment_snapshot(slot)
        if evaluate and not evaluate_first:
            result = slot.task.evaluate(slot.state)
        return result

    def evaluate_slot(self, slot, *, include_contact_history: bool = True):
        """Snapshot one slot and evaluate its task progress, recording slot.result."""
        result = self.snapshot_slot(
            slot,
            include_contact_history=include_contact_history,
            evaluate=True,
        )
        slot.result = result
        return result

    @staticmethod
    def _local_state(state, offset, *, owned=False, namespace=None, contact_pair_cache=None):
        from ruabench.env.scene.objects import translate_entity_state

        # Fresh world snapshots can be translated in place; external callers retain isolation.
        if not owned:
            state = copy.deepcopy(state)
        x, y, z = offset
        has_offset = bool(x or y or z)
        snapshots = (state["robot"], *state.get("robots", {}).values())
        for robot in {id(robot): robot for robot in snapshots}.values():
            if has_offset:
                for key in (
                    "hand_position",
                    "finger_mid_position",
                    "left_finger_position",
                    "right_finger_position",
                ):
                    if key in robot:
                        position = robot[key]
                        robot[key] = [position[0] - x, position[1] - y, position[2] - z]
            else:
                for key in (
                    "hand_position",
                    "finger_mid_position",
                    "left_finger_position",
                    "right_finger_position",
                ):
                    if key in robot and not isinstance(robot[key], list):
                        robot[key] = list(robot[key])
        state["entities"] = {
            name: translate_entity_state(entity, offset)
            for name, entity in state["entities"].items()
        }
        return TaskEnv._translate_local_contacts_and_rays(
            state, offset, namespace, contact_pair_cache
        )
