"""Adapters for policy proprioception and full simulation snapshots."""

from collections.abc import Callable
from typing import Any

from .protocol import SensorKind, SensorSpec


class ProprioSensor:
    def __init__(self, name: str, read_robot: Callable[[Any], Any]) -> None:
        """Wrap a reader that projects only robot joint, hand and end-effector readings."""
        self.spec = SensorSpec(name, SensorKind.PROPRIO)
        self.read = read_robot


class PrivilegedStateSensor:
    def __init__(self, name: str, read_world: Callable[[Any], dict[str, Any]]) -> None:
        """Wrap an existing full snapshot reader, including task and world fields."""
        self.spec = SensorSpec(name, SensorKind.PRIVILEGED_STATE, observable_by_policy=False)
        self.read = read_world
