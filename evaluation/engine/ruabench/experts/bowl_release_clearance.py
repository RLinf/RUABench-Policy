"""Conservative finger clearance above the supporting bowl's rim plane."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=1)
def finger_vertices():
    import trimesh

    from ruabench.env.planner.kinematics.panda_collision import content, model, transforms

    urdf_dir = (content / "assets" / model["urdf_path"]).parent
    mesh = trimesh.load(urdf_dir / "meshes/collision/finger.obj", process=False)
    # Each finger translates linearly along its slide. The minimum signed
    # distance to a plane over an opening is attained at an endpoint.
    frames = [transforms([0.0] * 7, np.eye(4), gap) for gap in (0.0, 1.0)]
    closed, slopes = [], []
    for side in ("left", "right"):
        vertices = mesh.vertices.copy()
        if side == "right":
            vertices[:, :2] *= -1
        ends = []
        for f in frames:
            tf = np.linalg.solve(f["panda_hand"], f["panda_" + side + "finger"])
            ends.append(vertices @ tf[:3, :3].T + tf[:3, 3])
        closed.append(ends[0])
        slopes.append(ends[1] - ends[0])
    return np.vstack(closed), np.vstack(slopes)


def opening_clearance(state, support, release_width):
    robot = state["robot"]
    normal = np.asarray(support["rotation"])[:, 2]
    hand = Rotation.from_quat(np.roll(robot["hand_quaternion"], -1)).as_matrix()
    direction = hand.T @ normal
    closed, slopes = finger_vertices()
    projections = closed @ direction
    shifts = slopes @ direction
    minimum = np.minimum(
        projections + shifts * robot["finger_gap"], projections + shifts * release_width
    ).min()
    return float(
        minimum
        + (np.asarray(robot["hand_position"]) - support["position"]) @ normal
        - 2 * support["half_size"][2]
    )
