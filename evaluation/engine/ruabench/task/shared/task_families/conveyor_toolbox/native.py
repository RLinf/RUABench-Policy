"""Native collision geometry and bounded pose interpolation."""

from math import acos, sin

import numpy as np

from ruabench.core.types import Pose


def box_mesh(low, high):
    vertices = np.array(
        [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    )
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return vertices, [(a, b, c) for a, b, c, d in quads] + [(a, c, d) for a, b, c, d in quads]


def permitted_delivery_contact(tool_low, tool_high, pad_low, pad_high):
    """Narrow top-support permission, never a whole-scene collision exemption."""
    low, high, pl, ph = (
        np.asarray(x, dtype=float) for x in (tool_low, tool_high, pad_low, pad_high)
    )
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in (low, high, pl, ph)):
        raise ValueError("invalid support collision bounds")
    return bool(
        np.all(low[:2] >= pl[:2] + 0.01)
        and np.all(high[:2] <= ph[:2] - 0.01)
        and low[2] >= ph[2] - 0.001
        and low[2] <= ph[2] + 0.006
    )


def interpolated_pose(current, goal, position_step=0.005, angle_step=0.035, *, synchronized=False):
    p0, p1 = np.asarray(current.position_m), np.asarray(goal.position_m)
    q0, q1 = np.asarray(current.orientation_wxyz), np.asarray(goal.orientation_wxyz)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1 = -q1
        dot = -dot
    angle = acos(min(1, max(-1, dot)))
    position_alpha = min(1, position_step / max(float(np.linalg.norm(p1 - p0)), 1e-12))
    angle_alpha = min(1, angle_step / max(2 * angle, 1e-12))
    if synchronized:
        position_alpha = angle_alpha = min(position_alpha, angle_alpha)
    q = (
        (1 - angle_alpha) * q0 + angle_alpha * q1
        if angle < 1e-6
        else (sin((1 - angle_alpha) * angle) * q0 + sin(angle_alpha * angle) * q1) / sin(angle)
    )
    q /= np.linalg.norm(q)
    return Pose(tuple((p0 + position_alpha * (p1 - p0)).tolist()), tuple(q.tolist()))
