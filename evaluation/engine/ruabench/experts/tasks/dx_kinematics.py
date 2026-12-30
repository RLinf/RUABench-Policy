"""URDF kinematics shared by the dexterous experts."""

import math
import xml.etree.ElementTree as ET

import numpy as np

from ruabench.env.scene.assets import asset_root

ARM = [f"joint{i}" for i in range(1, 7)]
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HAND = (
    ["thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP"]
    + [f"{f}_{j}" for f in ("index", "middle", "ring") for j in ("MCP_FE", "MCP_AA", "PIP", "DIP")]
    + ["pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP"]
)
DISTAL = {
    "thumb": "thumb_IP",
    "index": "index_DIP",
    "middle": "middle_DIP",
    "ring": "ring_DIP",
    "pinky": "pinky_DIP",
}
FINGER_JOINTS = {
    "thumb": HAND[0:5],
    "index": HAND[5:9],
    "middle": HAND[9:13],
    "ring": HAND[13:17],
    "pinky": HAND[17:22],
}


def _floats(text):
    return [float(v) for v in text.split()]


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def axis_rotation(axis, angle):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = math.cos(angle), math.sin(angle)
    C = 1 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


def quat_to_matrix(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def rotation_log(R):
    """Axis-angle vector of a rotation matrix."""
    cos_angle = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    angle = math.acos(cos_angle)
    if angle < 1e-9:
        return np.zeros(3)
    if math.pi - angle < 1e-6:
        axis = np.sqrt(np.maximum(np.diag(R) + 1, 0) / 2)
        axis *= np.sign([R[2, 1] - R[1, 2] or 1, R[0, 2] - R[2, 0] or 1, R[1, 0] - R[0, 1] or 1])
        return axis * angle
    return (
        angle
        / (2 * math.sin(angle))
        * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    )


class SharpaKinematics:
    def __init__(self, side="right", path=None):
        self.side, self.prefix = side, f"{side}_"
        if path is None:
            path = (
                asset_root() / "models/robots/arx5_sharpa/v1" / f"arx5_sharpa_{side}_compact.urdf"
            )
        root = ET.parse(path).getroot()
        self.joints, self.children = {}, {}
        for j in root.findall("joint"):
            origin, axis, limit = j.find("origin"), j.find("axis"), j.find("limit")
            T = np.eye(4)
            if origin is not None:
                T[:3, :3] = rpy_matrix(*_floats(origin.get("rpy", "0 0 0")))
                T[:3, 3] = _floats(origin.get("xyz", "0 0 0"))
            record = {
                "type": j.get("type"),
                "parent": j.find("parent").get("link"),
                "child": j.find("child").get("link"),
                "origin": T,
                "axis": np.array(_floats(axis.get("xyz")) if axis is not None else [1.0, 0, 0]),
                "limit": (float(limit.get("lower")), float(limit.get("upper")))
                if limit is not None and limit.get("lower") is not None
                else None,
            }
            self.joints[j.get("name")] = record
            self.children.setdefault(record["parent"], []).append(j.get("name"))
        self.arm_limits = np.array([self.joints[n]["limit"] for n in ARM])
        self.hand_limits = np.array([self.joints[self.prefix + n]["limit"] for n in HAND])

    def fk(self, q, root="base_link"):
        """Poses (4x4) of every link below ``root`` for joint values ``q`` (name -> rad)."""
        poses, stack = {root: np.eye(4)}, [root]
        while stack:
            link = stack.pop()
            for name in self.children.get(link, ()):
                j = self.joints[name]
                T = poses[link] @ j["origin"]
                if j["type"] in ("revolute", "continuous") and name in q:
                    M = np.eye(4)
                    M[:3, :3] = axis_rotation(j["axis"], q[name])
                    T = T @ M
                poses[j["child"]] = T
                stack.append(j["child"])
        return poses

    def hand_q(self, values):
        return {self.prefix + n: float(v) for n, v in zip(HAND, values)}

    def clamp_hand(self, values, margin=1e-3):
        return np.clip(
            np.asarray(values, float),
            self.hand_limits[:, 0] + margin,
            self.hand_limits[:, 1] - margin,
        )

    def hand_points(self, hand_values, link="fingertip"):
        """Fingertip (or elastomer) positions in the link6 frame."""
        poses = self.fk(self.hand_q(hand_values), root="link6")
        return {f: poses[f"{self.prefix}{f}_{link}"][:3, 3].copy() for f in FINGERS}

    def finger_links(self, finger):
        """Joint names from link6 down to the finger's fingertip link."""
        if not hasattr(self, "_finger_paths"):
            self._finger_paths = {}
        if finger not in self._finger_paths:
            parent = {j["child"]: name for name, j in self.joints.items()}
            path, link = [], f"{self.prefix}{finger}_fingertip"
            while link != "link6":
                name = parent[link]
                path.append(name)
                link = self.joints[name]["parent"]
            self._finger_paths[finger] = path[::-1]
        return self._finger_paths[finger]

    def finger_fk(self, hand_values, finger):
        """(elastomer origin, fingertip origin) in link6 for one finger, walking only its chain."""
        q = self.hand_q(hand_values)
        T, base = np.eye(4), None
        for name in self.finger_links(finger):
            j = self.joints[name]
            T = T @ j["origin"]
            if j["type"] in ("revolute", "continuous") and name in q:
                M = np.eye(4)
                M[:3, :3] = axis_rotation(j["axis"], q[name])
                T = T @ M
            if j["child"].endswith("_elastomer"):
                base = T[:3, 3].copy()
        return base, T[:3, 3].copy()

    def pad(self, hand_values, finger, along=0.55, depth=0.007):
        """Distal pad centre, distal axis (toward the tip) and palmar normal in the link6 frame."""
        q = self.clamp_hand(hand_values)
        base, tip = self.finger_fk(q, finger)
        axis = (tip - base) / np.linalg.norm(tip - base)
        joint = HAND.index(DISTAL[finger])
        flexed = q.copy()
        sign = 1.0 if q[joint] + 0.05 <= self.hand_limits[joint, 1] else -1.0
        flexed[joint] += sign * 0.05
        palmar = sign * (self.finger_fk(flexed, finger)[1] - tip)
        palmar -= axis * float(np.dot(palmar, axis))
        palmar /= np.linalg.norm(palmar)
        return base + along * (tip - base) + depth * palmar, axis, palmar

    def pad_ik(
        self,
        finger,
        target,
        hand_values,
        facing=None,
        direction=None,
        weight=0.03,
        iterations=120,
        damping=0.01,
    ):
        """Put a finger's pad centre on ``target`` (link6 frame); optionally orient its palmar
        normal (``facing``) and/or distal axis (``direction``)."""
        index = [HAND.index(n) for n in FINGER_JOINTS[finger]]
        lo, hi = self.hand_limits[index, 0] + 1e-3, self.hand_limits[index, 1] - 1e-3
        q = self.clamp_hand(hand_values)
        target = np.asarray(target, float)

        def unit(v):
            return None if v is None else np.asarray(v, float) / np.linalg.norm(v)

        facing, direction = unit(facing), unit(direction)

        def residual(values):
            p, axis, palmar = self.pad(values, finger)
            r = [target - p]
            if facing is not None:
                r.append(weight * (facing - palmar))
            if direction is not None:
                r.append(weight * (direction - axis))
            return np.concatenate(r)

        for _ in range(iterations):
            e = residual(q)
            if np.linalg.norm(e[:3]) < 3e-4 and np.linalg.norm(e[3:]) < 3e-4:
                break
            J = np.zeros((len(e), len(index)))
            for k, i in enumerate(index):
                dq = q.copy()
                dq[i] += 1e-4
                J[:, k] = (e - residual(dq)) / 1e-4
            step = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(len(e)), e)
            q[index] = np.clip(q[index] + step, lo, hi)
        p, axis, palmar = self.pad(q, finger)
        angle = (
            0.0
            if facing is None
            else float(np.degrees(np.arccos(np.clip(np.dot(palmar, facing), -1, 1))))
        )
        return q, float(np.linalg.norm(target - p)), angle

    def thumb_seed(self, target, hand_values, facing, grid=6):
        """Coarse grid over the thumb joints to start pad_ik away from bad local minima."""
        best, q = None, self.clamp_hand(hand_values)
        lo, hi = self.hand_limits[:5, 0] + 1e-3, self.hand_limits[:5, 1] - 1e-3
        facing = np.asarray(facing, float) / np.linalg.norm(facing)
        for a in np.linspace(lo[0], hi[0], grid + 2):
            for b in np.linspace(lo[1], hi[1], 3):
                for c in np.linspace(lo[2], hi[2], grid):
                    for d in np.linspace(lo[4], hi[4], grid):
                        trial = q.copy()
                        trial[[0, 1, 2, 4]] = a, b, c, d
                        p, _, palmar = self.pad(trial, "thumb")
                        score = np.linalg.norm(p - target) + 0.01 * (
                            1 - float(np.dot(palmar, facing))
                        )
                        if best is None or score < best[0]:
                            best = (score, trial)
        return best[1]

    def link6(self, arm):
        """link6 pose in the arm base frame plus per-joint (position, axis) for the Jacobian."""
        T, frames = np.eye(4), []
        link = "base_link"
        for name in ARM:
            j = self.joints[name]
            assert j["parent"] == link, (name, link)
            T = T @ j["origin"]
            frames.append((T[:3, 3].copy(), T[:3, :3] @ j["axis"]))
            M = np.eye(4)
            M[:3, :3] = axis_rotation(j["axis"], arm[ARM.index(name)])
            T = T @ M
            link = j["child"]
        return T, frames

    @staticmethod
    def default_seeds():
        return [
            np.array(s, float)
            for s in (
                [0.0, 1.2, 1.2, 0.0, 0.0, 0.0],
                [0.0, 0.8, 0.6, 0.0, 0.0, 0.0],
                [0.0, 1.6, 1.8, -0.4, 0.0, 0.0],
                [0.3, 1.2, 1.2, 0.0, 0.3, 1.0],
                [-0.3, 1.2, 1.2, 0.0, -0.3, -1.0],
                [0.0, 1.4, 1.4, 0.6, 0.0, 1.5],
                [0.0, 1.4, 1.4, -0.6, 0.0, -1.5],
            )
        ]

    def ik(self, position, quat_wxyz, seeds=None, iterations=300, damping=0.02):
        """DLS IK for a link6 pose (arm base frame) within joint limits; best of several seeds."""
        target_p, target_R = np.asarray(position, float), quat_to_matrix(quat_wxyz)
        lo, hi = self.arm_limits[:, 0] + 1e-3, self.arm_limits[:, 1] - 1e-3
        seeds = seeds if seeds is not None else self.default_seeds()
        best = None
        for seed in seeds:
            q = np.clip(np.array(seed, float), lo, hi)
            for _ in range(iterations):
                T, frames = self.link6(q)
                error = np.concatenate([target_p - T[:3, 3], rotation_log(target_R @ T[:3, :3].T)])
                if np.linalg.norm(error[:3]) < 1e-5 and np.linalg.norm(error[3:]) < 1e-4:
                    break
                J = np.zeros((6, 6))
                for i, (p, a) in enumerate(frames):
                    J[:3, i] = np.cross(a, T[:3, 3] - p)
                    J[3:, i] = a
                step = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), error)
                q = np.clip(q + step, lo, hi)
            T, _ = self.link6(q)
            pos_err = float(np.linalg.norm(target_p - T[:3, 3]))
            rot_err = float(np.linalg.norm(rotation_log(target_R @ T[:3, :3].T)))
            score = pos_err + 0.05 * rot_err
            if best is None or score < best[3]:
                best = (q, pos_err, rot_err, score)
        return best[0], best[1], best[2]


def q_axis(axis, angle):
    s = math.sin(angle / 2)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.array([math.cos(angle / 2), *(a * s)])


def q_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )
