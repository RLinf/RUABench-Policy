"""Pose and collision geometry for the two-arm banana task."""

import numpy as np
from scipy.spatial.transform import Rotation

from ruabench.core.types import Pose
from ruabench.env.planner.kinematics.panda_geometry import box_gaps, solve, sphere_gaps


def body(item):
    return Pose(tuple(item["position"]), tuple(item["orientation_wxyz"]))


def hand(robot):
    return Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"]))


def quaternion(rotation):
    return tuple(np.roll(rotation.as_quat(), 1).tolist())


def pose(xyz, rotation):
    return Pose(tuple(map(float, xyz)), quaternion(rotation))


def rot(p):
    return Rotation.from_quat(np.roll(p.orientation_wxyz, -1))


def joints(robot):
    return np.array(
        [robot["joint_pos"][robot["joint_names"].index(f"panda_joint{i}")] for i in range(1, 8)]
    )


def mix(a, b, f):
    return rot(a) * Rotation.from_rotvec((rot(a).inv() * rot(b)).as_rotvec() * f)


class RelayGeometry:
    def __init__(self, task, fixed, knife_vertices):
        from ruabench.env.planner.kinematics import panda_collision as model
        from ruabench.env.planner.kinematics.peer_planning import matrix

        self.model = model
        self.task = task
        self.bases = {arm: matrix(*spec) for arm, spec in task.arm_bases.items()}
        from scipy.spatial import ConvexHull

        points = np.asarray(knife_vertices)
        self.knife_vertices = points[ConvexHull(points).vertices]
        ignores = model.model["self_collision_ignore"]
        self.self_pairs = np.array(
            [
                [
                    i < j and a != b and a not in ignores.get(b, ()) and b not in ignores.get(a, ())
                    for j, b in enumerate(model.labels)
                ]
                for i, a in enumerate(model.labels)
            ]
        )
        self.fixed = fixed
        self.ignore = {}
        for arm in self.bases:
            mark = "/World/Robot" + ("A" if arm == "panda" else "B") + "Pedestal/"
            self.ignore[arm] = [i for i, key in enumerate(fixed) if key.startswith(mark)]

    def obstacles(self, e):
        boxes = list(self.fixed.values())
        for name, item in e.items():
            if (
                name in ("cutting_board", "knife_rack")
                or item.get("role") == "movable"
                and name != "knife"
            ):
                pos, half = np.asarray(item["position"]), np.asarray(item["extents"])
                boxes.append([pos - half, pos + half])
        return np.array(boxes)

    def joint(self, arm, target, guess, boxes, opening):
        p = np.asarray(target.position_m)
        q, err, angle = solve(
            self.model, self.bases[arm], np.zeros(3), p, rot(target).as_matrix(), guess
        )
        if err > 0.0035 or angle > 0.025:
            return None
        fk = self.model.transforms(q, self.bases[arm], opening)
        spheres = self.model.cover(fk)
        if np.any(sphere_gaps(spheres, spheres)[self.self_pairs] < 0):
            return None
        # Cull distant authored collider boxes only for this local broad-phase query.
        lo = np.min(spheres[:, :3] - spheres[:, 3, None], axis=0) - 0.003
        hi = np.max(spheres[:, :3] + spheres[:, 3, None], axis=0) + 0.003
        idx = np.flatnonzero(np.all(boxes[:, 1] >= lo, axis=1) & np.all(boxes[:, 0] <= hi, axis=1))
        if len(idx):
            gaps = box_gaps(spheres, boxes[idx])
            own = np.isin(idx, self.ignore[arm])
            gaps[np.ix_(self.model.labels == "panda_link0", own)] = np.inf
            if np.min(gaps) < 0.001:
                return None
        return q

    def tool_sweep(self, poses, boxes):
        for a, b in zip(poses, poses[1:]):
            travel = np.linalg.norm(np.asarray(a.position_m) - b.position_m)
            angle = (rot(a).inv() * rot(b)).magnitude()
            count = max(1, int(np.ceil((travel + 0.13 * angle) / 0.012)))
            for t in np.linspace(0, 1, count + 1):
                center = (1 - t) * np.asarray(a.position_m) + t * np.asarray(b.position_m)
                vertices = mix(a, b, t).apply(self.knife_vertices) + center
                lo, hi = vertices.min(axis=0), vertices.max(axis=0)
                # Actual named table contact at the terminal tip is allowed by the source place primitive.
                overlaps = np.minimum(hi, boxes[:, 1]) - np.maximum(lo, boxes[:, 0])
                if np.any(np.all(overlaps > 0.0001, axis=1)):
                    return False
        return True

    def turning_gap(self, arm, q, opening, e, tool):
        # Select the turning station outside the loaded bowl's approach corridor.
        # Admission/execution separately use measured time-parametrized occupancy.
        balls = self.model.cover(self.model.transforms(q, self.bases[arm], opening))
        points = rot(tool).apply(self.knife_vertices) + np.asarray(tool.position_m)
        centers = np.vstack((balls[:, :2], points[:, :2]))
        radii = np.r_[balls[:, 3], np.zeros(len(points))]
        bowl = np.asarray(e["plate"]["position"][:2])
        park = np.asarray(self.task.parking_xy)
        axis = park - bowl
        t = np.clip((centers - bowl) @ axis / max(axis @ axis, 1.0e-12), 0, 1)
        radius = max(e["plate"]["half_size"][:2])
        for name in ("banana_left", "banana_right"):
            obj = e[name]
            if obj.get("support_contact_n", {}).get("plate", 0) > 0.01:
                radius = max(
                    radius,
                    np.linalg.norm(np.asarray(obj["position"][:2]) - bowl)
                    + max(obj["extents"][:2]),
                )
        return float(
            np.min(np.linalg.norm(centers - bowl - t[:, None] * axis, axis=1) - radii - radius)
        )
