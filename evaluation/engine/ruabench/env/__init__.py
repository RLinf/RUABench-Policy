"""Simulation environments, worlds, scenes, cameras, robots, planners, and observations."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ruabench.env.base_env import BaseEnv
    from ruabench.env.task_env import TaskEnv

__all__ = ["BaseEnv", "TaskEnv"]


def __getattr__(name: str):
    if name == "BaseEnv":
        from ruabench.env.base_env import BaseEnv

        globals()[name] = BaseEnv
        return BaseEnv
    if name == "TaskEnv":
        from ruabench.env.task_env import TaskEnv

        globals()[name] = TaskEnv
        return TaskEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
