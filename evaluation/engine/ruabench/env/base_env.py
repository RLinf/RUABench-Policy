"""Pure simulation-session and world-lifecycle facade for RUABench environments."""

from __future__ import annotations

from typing import Any

import numpy as np

from ruabench.env.base import BaseWorld as BaseWorld
from ruabench.env.scene.backgrounds import (
    disable_room_background_physics as disable_room_background_physics,
)
from ruabench.env.session import CudaDevices as CudaDevices
from ruabench.env.session import SimulationSession as SimulationSession
from ruabench.env.simulation import SimulationSettings as SimulationSettings
from ruabench.env.simulation import settle_worlds as settle_worlds
from ruabench.env.simulation import verify_physics_settings as verify_physics_settings
from ruabench.env.world import IsaacWorld as IsaacWorld

__all__ = [
    "BaseEnv",
    "BaseWorld",
    "CudaDevices",
    "IsaacWorld",
    "SimulationSession",
    "SimulationSettings",
    "disable_room_background_physics",
    "settle_worlds",
    "verify_physics_settings",
]


class BaseEnv:
    """Facade unifying SimulationSession, IsaacWorld, SimulationSettings, and physics helpers."""

    WARMUP_PHYSICS_STEPS = 20
    GPU_BROADPHASE = "SAP"

    session: SimulationSession | None = None
    sim: Any = None
    interactive_scene: Any = None
    gpu_physics: bool = False
    physics_threads: int | None = None
    tensor_device: str | None = None
    solver_settings: Any = None
    initial_settle_steps: int = 0
    actual_gpu_dynamics: bool | None = None
    actual_physics_threads: int | None = None
    actual_broadphase: str | None = None

    def __init__(
        self,
        *,
        session: SimulationSession | None = None,
        sim: Any = None,
        interactive_scene: Any = None,
        gpu_physics: bool = False,
        physics_threads: int | None = None,
    ) -> None:
        self.session = session
        self.sim = sim
        self.interactive_scene = interactive_scene
        self.gpu_physics = gpu_physics
        self.physics_threads = physics_threads
        self._owns_session = False

    @classmethod
    def resolve_device_roles(cls, requested: dict[str, int]):
        """Resolve visible CUDA and RTX device roles using SimulationSession rules."""
        return CudaDevices.resolve_roles(requested)

    @classmethod
    def create_simulation_cfg(cls, settings, *, enable_queries=False, configure_renderer=True):
        """Build an Isaac SimulationCfg from environment settings."""
        return SimulationSettings.build(
            settings,
            enable_queries=enable_queries,
            configure_renderer=configure_renderer,
        )

    def create_simulation_context(
        self,
        settings,
        *,
        enable_queries: bool = False,
        configure_renderer: bool = False,
        gpu_physics: bool | None = None,
    ):
        """Construct the shared SimulationContext and configure GPU dynamics/broadphase."""
        from isaaclab.sim import SimulationContext
        from omegaconf import OmegaConf

        runtime_settings = OmegaConf.create(OmegaConf.to_container(settings, resolve=True))
        use_gpu = (
            settings.simulation.device.startswith("cuda")
            if gpu_physics is None
            else bool(gpu_physics)
        )
        self.gpu_physics = use_gpu
        if use_gpu:
            # Surface velocity needs host contact modification; keep DirectGPU off.
            runtime_settings.simulation.device = "cpu"
        self.sim = SimulationContext(
            self.create_simulation_cfg(
                runtime_settings,
                enable_queries=enable_queries,
                configure_renderer=configure_renderer,
            )
        )
        if use_gpu:
            physics = self.sim.get_physics_context()
            physics.enable_gpu_dynamics(True)
            # Small batches benefit from CPU collision candidate generation while
            # dynamics retain the requested GPU solver.
            physics.set_broadphase_type(self.GPU_BROADPHASE)
        self.tensor_device = str(self.sim.device)
        return self.sim, runtime_settings

    def create_world(self, env_config, *, session: SimulationSession | None = None) -> IsaacWorld:
        """Create an IsaacWorld and register ownership with the active SimulationSession."""
        owner = self.session if session is None else session
        world = IsaacWorld(env_config)
        return owner.own(world) if owner is not None else world

    def configure_solver(self, env_config=None):
        """Apply PhysX solver batch settings to the active SimulationContext."""
        config = self.config.environment if env_config is None else env_config
        self.solver_settings = SimulationSettings.apply_solver_settings(self.sim, config)
        return self.solver_settings

    def _configure_solver(self):
        return self.configure_solver()

    def verify_physics_settings(
        self,
        *,
        expected_physics_threads: int | None = None,
        expected_gpu_dynamics: bool | None = None,
        gpu_broadphase: str | None = None,
    ) -> dict[str, Any]:
        """Verify active PhysX solver, thread count, and broadphase against configuration."""
        if expected_physics_threads is None:
            expected_physics_threads = getattr(self.session, "effective_physics_threads", None)
            if isinstance(expected_physics_threads, (bool, np.bool_)) or not isinstance(
                expected_physics_threads, (int, np.integer)
            ):
                expected_physics_threads = self.physics_threads
        actual = verify_physics_settings(
            self.sim,
            expected_gpu_dynamics=(
                self.gpu_physics if expected_gpu_dynamics is None else expected_gpu_dynamics
            ),
            expected_physics_threads=expected_physics_threads,
            gpu_broadphase=self.GPU_BROADPHASE if gpu_broadphase is None else gpu_broadphase,
        )
        self.actual_gpu_dynamics = actual["actual_gpu_dynamics"]
        self.actual_physics_threads = actual["actual_physics_threads"]
        self.actual_broadphase = actual["actual_broadphase"]
        return actual

    def _verify_physics_settings(self):
        return self.verify_physics_settings()

    def disable_room_background_physics(self, namespaces=None) -> None:
        """Ensure visual-only RoomBackground scenery has authored physics attributes disabled."""
        if namespaces is None:
            namespaces = [slot.world.namespace for slot in getattr(self, "slots", ())]
        disable_room_background_physics(self.sim.stage, namespaces)

    def _disable_room_background_physics(self):
        self.disable_room_background_physics()

    def settle_worlds(self, worlds, all_worlds=None, *, update_state) -> int:
        """Apply the upstream reset settling interval without advancing task time."""
        self.initial_settle_steps = settle_worlds(
            self.sim,
            self.interactive_scene,
            worlds,
            all_worlds,
            update_state=update_state,
        )
        return self.initial_settle_steps

    def _settle_worlds(self, slots):
        """Apply the upstream reset settling interval without advancing task time."""
        return BaseEnv.settle_worlds(
            self,
            [slot.world for slot in slots],
            [slot.world for slot in self.slots],
            update_state=self._update_state,
        )

    def rebuild_world_batch(self, worlds, specs, changed):
        """Rebuild changed worlds in place inside the shared SimulationContext and scene."""
        return IsaacWorld.rebuild_batch(
            worlds,
            specs,
            changed,
            shared_sim=self.sim,
            scene=self.interactive_scene,
        )

    def step_sim(self, *, render: bool = False) -> None:
        """Write buffered scene commands and advance one physics simulation step."""
        self.interactive_scene.write_data_to_sim()
        self.sim.step(render=render)

    def _before_sim_reset(self):
        """Hook for task-specific pre-reset stage/sensor bindings."""

    def close_session(self) -> None:
        """Close a SimulationSession owned directly by this facade."""
        if getattr(self, "_owns_session", False) and self.session is not None:
            self.session.close()
            self._owns_session = False
