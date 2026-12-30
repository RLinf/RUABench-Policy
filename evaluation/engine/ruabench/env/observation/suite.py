"""Read policy and simulator sensors without classifying them on each sample."""

from collections.abc import Sequence
from typing import Any

from .protocol import ObservationPacket, Sensor, SensorSpec


class SensorSuite:
    def __init__(self, sensors: Sequence[Sensor]) -> None:
        self._specs = tuple(sensor.spec for sensor in sensors)
        policy, privileged = [], []
        for sensor, spec in zip(sensors, self._specs, strict=True):
            (policy if spec.observable_by_policy else privileged).append(sensor)
        self._policy_sensors = tuple(policy)
        self._privileged_sensors = tuple(privileged)

    def read_policy(self, context: Any) -> dict[str, Any]:
        return {sensor.spec.name: sensor.read(context) for sensor in self._policy_sensors}

    def read_state(self, context: Any) -> dict[str, Any]:
        return {sensor.spec.name: sensor.read(context) for sensor in self._privileged_sensors}

    def read_packet(self, context: Any) -> ObservationPacket:
        return ObservationPacket(self.read_policy(context), self.read_state(context))

    def specs(self) -> tuple[SensorSpec, ...]:
        return self._specs
