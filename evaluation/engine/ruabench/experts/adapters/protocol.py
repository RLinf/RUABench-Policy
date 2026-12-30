"""Task-specific expert queries and runtime capabilities."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ExpertCapabilities:
    recover_per_arm: bool = False
    run_to_task_terminal: bool = False
    peer_motion_guard: Callable[[Any], Any] | None = None
    control_robots: Callable[[Any, Any], str | None] | None = None
    sequence_factory: Callable[..., Any] | None = None
    validate_recipe: Callable[[Any, Any], Any] | None = None


class ExpertAdapter(Protocol):
    """Resolve expert queries without taking ownership of task or robot state."""

    def expert_step(self, step: Any, state: Any) -> Any: ...

    def expert_observe(self, state: Any, context: Any) -> None: ...

    def expert_condition(self, name: str, state: Any, context: Any, condition: Any) -> bool: ...

    def expert_targets(
        self, selector: str, state: Any, completed: Any, context: Any
    ) -> tuple[Any, bool]: ...

    def expert_target(self, name: str, state: Any, context: Any, step: Any) -> Any: ...

    def capabilities(self) -> ExpertCapabilities: ...
