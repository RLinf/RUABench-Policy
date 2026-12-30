"""Adapt scene ray queries without importing a physics backend."""

from collections.abc import Callable, Mapping
from typing import Any

from .protocol import SensorKind, SensorSpec


class RaycastSensor:
    def __init__(
        self,
        name: str,
        query: Callable[..., Any],
        *,
        ray_ids: tuple[str, ...] | None = None,
        lazy: bool = False,
    ) -> None:
        self.spec = SensorSpec(name, SensorKind.RAYCAST, observable_by_policy=False)
        self._query = query
        self._ray_ids = ray_ids
        self._lazy = lazy

    def read(self, context: Mapping[str, Any]) -> Any:
        """Pass world snapshot rows to the bound scene query, preserving lazy results."""
        return self._query(
            context["entities"], context["robot"], ray_ids=self._ray_ids, lazy=self._lazy
        )
