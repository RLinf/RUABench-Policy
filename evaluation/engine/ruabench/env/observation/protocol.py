"""Simulator-independent sensor and observation contracts."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Protocol


class SensorKind(StrEnum):
    CAMERA = "camera"
    CONTACT = "contact"
    RAYCAST = "raycast"
    PROPRIO = "proprio"
    PRIVILEGED_STATE = "privileged_state"


@dataclass(frozen=True)
class SensorSpec:
    name: str
    kind: SensorKind
    observable_by_policy: bool = True
    rate_hz: float | None = None
    options: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


class Sensor(Protocol):
    spec: SensorSpec

    def read(self, context: Any) -> Any: ...


@dataclass(frozen=True)
class ObservationPacket:
    """Keep registered policy readings separate from simulator-only readings."""

    policy_obs: dict[str, Any]
    sim_state: dict[str, Any]
