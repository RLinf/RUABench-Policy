"""Check the X5A link3/link6 pair against its authored collision triangles.

The packaged sphere cover overlaps for this close wrist motion even where the
native meshes are separated. Only this pair uses FCL; the planner retains its
other self-collision checks and PhysX retains the full native collision model.
"""

from math import ceil
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


class WristCollisionCheck:
    def __init__(self, joint_frames, meshes):
        import fcl

        self.fcl = fcl
        self.joint_frames = joint_frames
        self.models = {}
        self.samples_checked = 0
        self.minimum_clearance_m = float("inf")
        self.maximum_target_delta_rad = 0.0
        for name in ("link3", "link6"):
            vertices, triangles = meshes[name]
            if not len(vertices) or not len(triangles):
                raise ValueError(f"missing native collision mesh for {name}")
            model = fcl.BVHModel()
            model.beginModel(len(vertices), len(triangles))
            model.addSubModel(
                np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=np.int32)
            )
            model.endModel()
            self.models[name] = model

    @classmethod
    def from_robot(cls, robot, stage):
        from pxr import Usd, UsdGeom, UsdPhysics

        source = Path(robot.model["planner_model"])
        kinematics = yaml.safe_load(source.read_text())["robot_cfg"]["kinematics"]
        urdf_path = Path(kinematics["urdf_path"])
        if not urdf_path.is_absolute():
            urdf_path = source.parent / urdf_path
        urdf = ElementTree.parse(urdf_path).getroot()
        frames = []
        for name in robot.joint_names:
            joint = urdf.find(f"joint[@name='{name}']")
            origin, axis = joint.find("origin"), joint.find("axis")
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler(
                "xyz", [float(v) for v in origin.get("rpy", "0 0 0").split()]
            ).as_matrix()
            transform[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            frames.append((transform, np.asarray([float(v) for v in axis.get("xyz").split()])))

        meshes = {}
        cache = UsdGeom.XformCache()
        for name in ("link3", "link6"):
            body = stage.GetPrimAtPath(robot.prim_path + "/" + name)
            vertices, triangles = [], []
            for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                parent = prim
                while parent and not parent.HasAPI(UsdPhysics.CollisionAPI):
                    parent = parent.GetParent()
                if not parent or parent.GetAttribute("physics:collisionEnabled").Get() is False:
                    continue
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                transform = (
                    cache.GetLocalToWorldTransform(prim)
                    * cache.GetLocalToWorldTransform(body).GetInverse()
                )
                local = (np.c_[points, np.ones(len(points))] @ np.asarray(transform))[:, :3]
                offset, cursor = len(vertices), 0
                vertices.extend(local)
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                for count in mesh.GetFaceVertexCountsAttr().Get():
                    face = indices[cursor : cursor + count]
                    cursor += count
                    for index in range(1, count - 1):
                        triangles.append(
                            [offset + face[0], offset + face[index], offset + face[index + 1]]
                        )
            meshes[name] = (vertices, triangles)
        return cls(frames, meshes)

    def transforms(self, positions):
        current, result = np.eye(4), {}
        for index, (position, (origin, axis)) in enumerate(
            zip(positions, self.joint_frames, strict=True), 1
        ):
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * position).as_matrix()
            current = current @ origin @ rotation
            if index in (3, 6):
                result[f"link{index}"] = current.copy()
        return result

    def validate_path(self, current, target):
        current, target = np.asarray(current, dtype=float), np.asarray(target, dtype=float)
        delta = float(np.max(np.abs(target - current)))
        self.maximum_target_delta_rad = max(self.maximum_target_delta_rad, delta)
        steps = max(1, ceil(delta / 0.025))
        for fraction in np.linspace(0, 1, steps + 1):
            transforms = self.transforms(current + fraction * (target - current))
            objects = []
            for name in ("link3", "link6"):
                transform = transforms[name]
                objects.append(
                    self.fcl.CollisionObject(
                        self.models[name], self.fcl.Transform(transform[:3, :3], transform[:3, 3])
                    )
                )
            if self.fcl.collide(*objects, self.fcl.CollisionRequest(), self.fcl.CollisionResult()):
                raise RuntimeError(
                    "native link3/link6 meshes collide along the requested joint chunk"
                )
            distance = self.fcl.distance(
                *objects, self.fcl.DistanceRequest(), self.fcl.DistanceResult()
            )
            self.minimum_clearance_m = min(self.minimum_clearance_m, distance)
            self.samples_checked += 1

    def report(self):
        return {
            "checked_pair": ["link3", "link6"],
            "backend": "python-fcl",
            "samples_checked": self.samples_checked,
            "maximum_target_delta_rad": self.maximum_target_delta_rad,
            "minimum_clearance_m": (self.minimum_clearance_m if self.samples_checked else None),
        }
