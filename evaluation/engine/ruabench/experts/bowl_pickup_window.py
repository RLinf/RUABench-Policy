"""Kinematic admission for same-side Panda conveyor picks; native planning checks the path."""

from functools import lru_cache
from math import pi

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=4096)
def reachable(hand_xyz, orientation):
    from ruabench.env.planner.kinematics.panda_collision import home, limits, transforms

    target = np.asarray(hand_xyz)
    rotation = Rotation.from_quat(orientation).as_matrix()
    bounds = np.asarray(limits).T

    def error(q):
        hand = transforms(q, np.eye(4))["panda_hand"]
        angle = Rotation.from_matrix(rotation @ hand[:3, :3].T).as_rotvec()
        return np.r_[hand[:3, 3] - target, 0.24 * angle]

    for initial in (
        home,
        [0.65, -0.4, -0.65, -2.1, 0.7, 1.7, 0.3],
        [-0.65, -0.4, 0.65, -2.1, -0.7, 1.7, 1.2],
    ):
        sol = least_squares(error, initial, bounds=bounds, max_nfev=75)
        if np.linalg.norm(sol.fun[:3]) < 0.004 and np.linalg.norm(sol.fun[3:]) < 0.006:
            return True
    return False


def pickup_window(state, arm, item, base, settings):
    body = state["entities"][item]
    anchor = np.array(body["grasp_position"], dtype=float)
    pos = body["position"]
    # The scheduler mirrors the rim anchor towards the picking arm.
    mirrored = (base[0] - pos[0]) * (anchor[0] - pos[0]) < 0
    if mirrored:
        anchor[:2] = 2 * np.asarray(pos[:2]) - anchor[:2]
    if abs(anchor[1] - base[1]) > 0.45:
        return False
    if "grasp_orientation_wxyz" in settings:
        w, x, y, z = settings["grasp_orientation_wxyz"]
        rot = Rotation.from_quat([x, y, z, w])
    else:
        rot = Rotation.from_euler("z", settings["gripper_yaw_rad"]) * Rotation.from_euler("x", pi)
    if mirrored:
        rot = Rotation.from_euler("z", pi) * rot
    finger = anchor + rot.apply(settings.get("grasp_tool_offset_m", (0, 0, 0)))
    finger[2] += settings.get("grasp_clearance_m", 0)
    # Use the measured TCP-to-finger distance instead of a nominal wrist height.
    robot = state["robots"][arm]
    offset = np.linalg.norm(np.subtract(robot["hand_position"], robot["finger_mid_position"]))
    tcp = finger - rot.apply([0, 0, offset]) - np.asarray(base)
    # Cache endpoints on a 1 cm grid. Measured poses go to the native planner.
    orientation = tuple(rot.as_quat())
    if not reachable(tuple(np.round(tcp, 2)), orientation):
        return None
    # Test the actual approach reference (rim height plus clearance).
    # Keep at least 10 cm above the rim for the open gripper.
    for clearance in (settings["approach_clearance_m"], 0.14, 0.10):
        hover = tcp.copy()
        hover[2] += clearance + anchor[2] - finger[2]
        if reachable(tuple(np.round(hover, 2)), orientation):
            return clearance
    return None
