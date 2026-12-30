"""Solve nearby ARX5 tool poses using the deployed planner's URDF."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class ARXKinematics:
    def __init__(self, urdf: Path):
        joints = {j.get("name"): j for j in ElementTree.parse(urdf).getroot().findall("joint")}
        joints = [joints[f"joint{i}"] for i in range(1, 7)]

        def coordinates(joint, tag, attribute):
            return np.fromstring(joint.find(tag).get(attribute), sep=" ")

        self.offsets = [coordinates(j, "origin", "xyz") for j in joints]
        self.bases = [
            Rotation.from_euler("xyz", coordinates(j, "origin", "rpy")).as_matrix() for j in joints
        ]
        self.axes = [coordinates(j, "axis", "xyz") for j in joints]
        self.lower = np.array([float(j.find("limit").get("lower")) for j in joints])
        self.upper = np.array([float(j.find("limit").get("upper")) for j in joints])

    def forward(self, joints):
        point = np.zeros(3)
        rotation = np.eye(3)
        axes, origins = [], []
        for angle, offset, base, axis in zip(joints, self.offsets, self.bases, self.axes):
            point += rotation @ offset
            rotation = rotation @ base
            axes.append(rotation @ axis)
            origins.append(point.copy())
            rotation = rotation @ Rotation.from_rotvec(axis * angle).as_matrix()
        jacobian = np.vstack((np.cross(axes, point - origins).T, np.asarray(axes).T))
        return point, rotation, jacobian

    def solve(self, target, orientation, seed):
        scale = 0.15

        def error(joints):
            p, r, _ = self.forward(joints)
            return np.r_[p - target, scale * Rotation.from_matrix(r @ orientation.T).as_rotvec()]

        def differential(joints):
            _, _, jacobian = self.forward(joints)
            jacobian[3:] *= scale
            return jacobian

        eps = 5e-4
        lower, upper = self.lower + eps, self.upper - eps
        result = least_squares(
            error,
            np.clip(seed, lower, upper),
            jac=differential,
            bounds=(lower, upper),
            max_nfev=45,
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
        )
        return result.x, np.linalg.norm(result.fun[:3]), np.linalg.norm(result.fun[3:]) / scale
