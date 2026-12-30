"""Bimanual and dexterous tools for native tools mode and PyRUA-Lean."""

from robots.ruabench.tools.primitives_bimanual import BimanualPrimitives
from robots.ruabench.tools.toolkit_base import BaseRUABenchPyRuaToolkit, BaseRUABenchToolkit


class BimanualToolkit(BaseRUABenchToolkit):
    def __init__(self, *, env, **kwargs):
        super().__init__(
            env=env,
            primitive_class=BimanualPrimitives,
            disabled_primitives=() if env.metadata.get("tactile_feedback") else ("grasp_hand",),
            **kwargs,
        )


class BimanualPyRuaToolkit(BaseRUABenchPyRuaToolkit, BimanualToolkit):
    """Return compact motion feedback with the requested arm's state."""

    def _primitive_payload(self, data, command, result):
        payload = super()._primitive_payload(data, command, result)
        robots = data.get("robots")
        arm_id = command.get("arm_id") or result.get("arm_id")
        if isinstance(robots, dict) and isinstance(arm_id, str):
            arm = robots.get(arm_id)
            if isinstance(arm, dict) and "state" in arm:
                payload["robot_state"] = arm["state"]
        if robots is not None:
            payload["robots"] = robots
        return payload
