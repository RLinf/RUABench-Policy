"""Adapters for simulator-only contact measurements."""

from collections.abc import Callable
from typing import Any

from .protocol import SensorKind, SensorSpec


class ContactSensor:
    def __init__(self, name: str, read_contacts: Callable[[Any], Any]) -> None:
        self.spec = SensorSpec(name, SensorKind.CONTACT, observable_by_policy=False)
        self.read = read_contacts

    @classmethod
    def shared_rows(cls, name: str):
        """Read batched filter and net force rows from a contact sensor context."""
        from ruabench.env.scene.objects import shared_contact_rows

        return cls(name, shared_contact_rows)

    @classmethod
    def arm_contacts(cls, name: str):
        """Read named arm contact summaries from a scene object context."""
        return cls(name, lambda scene_object: scene_object.read_substep_arm_contact_forces())
