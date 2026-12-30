"""Select an expert adapter for the live task instance."""

from collections.abc import Callable
from typing import Any

from ruabench.experts.adapters.protocol import ExpertAdapter
from ruabench.experts.adapters.shared_single_arm import TaskDelegatingExpertAdapter
from ruabench.experts.adapters.tasks import BUILTIN_ADAPTERS

_factories: dict[str, Callable[[Any], ExpertAdapter]] = dict(BUILTIN_ADAPTERS)


def register_expert_adapter(task_id: str, factory: Callable[[Any], ExpertAdapter]) -> None:
    """Register or replace the factory for a task ID."""
    _factories[task_id] = factory


def resolve_expert_adapter(task) -> ExpertAdapter:
    """Resolve by task ID, with a delegating fallback for unregistered tasks and stubs."""
    factory = _factories.get(getattr(task, "task_id", None), TaskDelegatingExpertAdapter)
    return factory(task)
