"""Plain state dictionary utilities, per-arm views, contact fields, and prim paths."""

import json
from copy import deepcopy

_STATE_ATOMIC_TYPES = frozenset((str, int, float, bool, bytes, type(None)))


def copy_state_fields(value, memo=None):
    """Copy plain state containers, retaining deepcopy for all other object types."""
    kind = type(value)
    if kind in _STATE_ATOMIC_TYPES:
        return value
    if memo is None:
        memo = {}
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if kind is dict:
        result = {}
        memo[identity] = result
        for key, item in value.items():
            result[copy_state_fields(key, memo)] = copy_state_fields(item, memo)
        return result
    if kind is tuple:
        if not value or all(item.__class__ in _STATE_ATOMIC_TYPES for item in value):
            return value
        result = tuple(
            item if item.__class__ in _STATE_ATOMIC_TYPES else copy_state_fields(item, memo)
            for item in value
        )
        memo[identity] = result
        return result
    if kind is list:
        if not value or all(item.__class__ in _STATE_ATOMIC_TYPES for item in value):
            result = value.copy()
            memo[identity] = result
            return result
        result = []
        memo[identity] = result
        result.extend(
            item if item.__class__ in _STATE_ATOMIC_TYPES else copy_state_fields(item, memo)
            for item in value
        )
        return result
    return deepcopy(value, memo)


def contact_forces_by_arm(entity):
    """Read the common per-arm contact field, including older recordings."""
    for key in ("contact_force_by_arm_n", "contact_force_by_robot", "arm_contact_force_n"):
        if (forces := entity.get(key)) is not None:
            return forces
    return {}


def grasping_arm_ids(entity):
    """Read owners as a tuple, regardless of the legacy single-arm shape."""
    owners = entity.get("grasped_by_arms", entity.get("grasped_by"))
    return (owners,) if isinstance(owners, str) else tuple(owners or ())


def set_arm_contact_evidence(entity, forces):
    """Publish measured forces and bilateral owners in the named-arm schema."""
    entity["contact_force_by_arm_n"] = forces
    entity["grasped_by_arms"] = [
        arm for arm, row in forces.items() if min(row["left_finger_n"], row["right_finger_n"]) > 0.1
    ]


def for_arm(state, arm_id):
    if arm_id is None or not state.get("robots"):
        return state
    if arm_id not in state["robots"]:
        raise ValueError(f"unknown expert arm: {arm_id}")
    if len(state["robots"]) == 1:
        return {**state, "robot": state["robots"][arm_id]}
    entities = {}
    for name, entity in state.get("entities", {}).items():
        forces = contact_forces_by_arm(entity)
        if arm_id in forces:
            owners = grasping_arm_ids(entity)
            grasped = arm_id in owners
            entity = {
                **entity,
                "aggregate_contact_force_n": entity.get(
                    "aggregate_contact_force_n", entity.get("contact_force_n")
                ),
                "contact_force_n": forces[arm_id],
                "grasped_by_arms": entity.get("grasped_by_arms", owners),
                "grasped": grasped,
                "grasped_by": arm_id if grasped else None,
            }
        entities[name] = entity
    view = {**state, "robot": state["robots"][arm_id], "entities": entities}
    lanes = (state.get("free_loop") or {}).get("by_arm")
    if lanes is not None:
        view["free_loop"] = lanes.get(arm_id, {})
    return view


def for_shared_contact_condition(state):
    """Use world contacts and the legacy single-owner field in task predicates."""
    if len(state.get("robots", {})) <= 1:
        return state
    entities = {}
    for name, entity in state.get("entities", {}).items():
        shared = entity.copy()
        if "aggregate_contact_force_n" in entity:
            shared["contact_force_n"] = entity["aggregate_contact_force_n"]
        if "grasped_by_arms" in entity:
            owners = grasping_arm_ids(entity)
            shared["grasped_by"] = owners[0] if len(owners) == 1 else None
            shared["grasped"] = bool(owners)
        entities[name] = shared
    return {**state, "entities": entities}


def local_prim_path(path, namespace):
    """Use the task namespace for the same paths published in local state."""
    if not path:
        return path
    prefix = namespace + "/Static" if path.startswith(namespace + "/Static/") else namespace
    return "/World" + path[len(prefix) :] if path.startswith(prefix + "/") else path


def state_json(state):
    """Convert numeric arrays only at the episode archive boundary."""

    def encode(value):
        import numpy as np

        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        return json.JSONEncoder().default(value)

    return json.dumps(state, indent=2, default=encode)
