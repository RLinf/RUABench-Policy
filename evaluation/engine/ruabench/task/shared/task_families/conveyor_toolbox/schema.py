"""Measurement schema and geometry shared by toolbox rules and control."""

from importlib import import_module
from math import atan2

from ruabench.core.config import as_vec

MEASUREMENT_SCHEMA = "wty_toolbox.measurements.v2"
ARM_IDS = frozenset({"left", "right"})
TOOL_IDS = ("wrench", "pliers")


def local_position(item, box):
    """World point expressed in the measured toolbox frame."""
    delta = [item["position"][i] - box["position"][i] for i in range(3)]
    rotation = box["rotation"]
    return tuple(sum(rotation[j][i] * delta[j] for j in range(3)) for i in range(3))


def relative_extents(item, box):
    """Conservative rotated bounds, rather than a centre-only containment test."""
    rb, ri = box["rotation"], item["rotation"]
    relative = [[sum(rb[k][i] * ri[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return tuple(
        sum(abs(relative[i][j]) * item["half_size"][j] for j in range(3)) for i in range(3)
    )


def lid_angle(box, lid):
    rb, rl = box["rotation"], lid["rotation"]
    r02 = sum(rb[k][0] * rl[k][2] for k in range(3))
    r00 = sum(rb[k][0] * rl[k][0] for k in range(3))
    return atan2(r02, r00)


def _contacting_arms(measurements, entity_id, threshold, aggregate):
    result = set()
    contacts = measurements["finger_contacts_n"]
    for arm in ARM_IDS:
        try:
            pair = as_vec(contacts[arm][entity_id], 2, "finger forces")
            if min(pair) < 0:
                raise ValueError
        except ValueError:
            raise ValueError("finger forces must be two finite nonnegative values") from None
        if aggregate(pair) >= threshold:
            result.add(arm)
    return result


def holding_arms(measurements, entity_id, threshold):
    return _contacting_arms(measurements, entity_id, threshold, min)


def touching_arms(measurements, entity_id, threshold):
    return _contacting_arms(measurements, entity_id, threshold, max)


_native_env_lookup = None


def register_native_env_lookup(lookup):
    """Register the constructors from the native entrypoint."""
    global _native_env_lookup
    _native_env_lookup = lookup


def native_environments():
    """Resolve constructors at call time, including legacy monkeypatches."""
    if _native_env_lookup is None:
        import_module("ruabench.experts.tasks.conveyor_toolbox_runner")
    return _native_env_lookup()
