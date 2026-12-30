"""Stable import surface for scene objects and their helpers."""

import sys
from types import ModuleType

from ruabench.env.scene.objects import state_extractors as object_state_extractors
from ruabench.env.scene.objects.contacts import grasped, shared_contact_rows
from ruabench.env.scene.objects.geometry import (
    RigidPoint,
    immutable_numeric_rows,
    rotation_matrix,
    translate_entity_state,
)
from ruabench.env.scene.objects.model import SceneObject
from ruabench.env.scene.objects.spawner import ObjectFactory
from ruabench.env.scene.objects.state_extractors import RigidStateBatch, read_shared_state
from ruabench.env.scene.objects.wrenches import apply_cpu_wrench, apply_cpu_wrench_fast

__all__ = [
    "ObjectFactory",
    "RigidPoint",
    "RigidStateBatch",
    "SceneObject",
    "apply_cpu_wrench",
    "apply_cpu_wrench_fast",
    "grasped",
    "immutable_numeric_rows",
    "read_shared_state",
    "rotation_matrix",
    "shared_contact_rows",
    "translate_entity_state",
]

# Legacy caller names for the duration of the split.
_apply_cpu_wrench = apply_cpu_wrench
_apply_cpu_wrench_fast = apply_cpu_wrench_fast
_grasped = grasped
_immutable_numeric_rows = immutable_numeric_rows
_rotation_matrix = rotation_matrix
_shared_contact_rows = shared_contact_rows
_translate_entity_state = translate_entity_state


class _ObjectsFacade(ModuleType):
    @property
    def _scene_rigid_object_type(self):
        return object_state_extractors.scene_rigid_object_type

    @_scene_rigid_object_type.setter
    def _scene_rigid_object_type(self, factory):
        # Legacy tests patch the facade. All constructors must see the same factory.
        object_state_extractors.scene_rigid_object_type = factory


sys.modules[__name__].__class__ = _ObjectsFacade
