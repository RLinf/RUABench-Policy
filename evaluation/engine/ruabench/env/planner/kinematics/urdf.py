"""Cached URDF kinematics in physical units, independent of Isaac and cuRobo."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import cos, hypot, sin
from pathlib import Path

from ruabench.core.types import Pose, finite_tuple


def axis_pose(axis, angle):
    norm = hypot(*axis)
    if norm < 1e-12:
        raise ValueError("zero URDF joint axis")
    return Pose((0, 0, 0), (cos(angle / 2), *(v / norm * sin(angle / 2) for v in axis)))


@dataclass(frozen=True)
class URDFJoint:
    name: str
    kind: str
    parent: str
    child: str
    xyz: tuple
    rpy: tuple
    axis: tuple

    @cached_property
    def origin(self):
        roll, pitch, yaw = self.rpy
        rotation = axis_pose((0, 0, 1), yaw).compose(axis_pose((0, 1, 0), pitch))
        return Pose(self.xyz, rotation.compose(axis_pose((1, 0, 0), roll)).orientation_wxyz)


@dataclass(frozen=True, eq=False)
class URDFModel:
    root: str
    joints: tuple[URDFJoint, ...]

    def chain_to(self, link):
        """Return the root-to-link chain without requiring values for sibling joints."""
        chain = []
        for joint in reversed(self.joints):
            if joint.child == link:
                chain.append(joint)
                link = joint.parent
        if link != self.root or not chain:
            raise ValueError("tool frame has no URDF chain")
        return tuple(reversed(chain))

    def forward(self, positions):
        poses = {self.root: Pose((0, 0, 0))}
        for joint in self.joints:
            transform = joint.origin
            if joint.kind != "fixed":
                if joint.name not in positions:
                    raise ValueError(f"missing joint: {joint.name}")
                q = float(positions[joint.name])
                if joint.kind == "prismatic":
                    motion = Pose(tuple(v * q for v in joint.axis))
                else:
                    motion = axis_pose(joint.axis, q)
                transform = transform.compose(motion)
            poses[joint.child] = poses[joint.parent].compose(transform)
        return poses


def _vector(element, attribute, default):
    if element is None or attribute not in element.attrib:
        return default
    return finite_tuple(map(float, element.attrib[attribute].split()), 3)


@lru_cache(maxsize=32)
def _parse_urdf(path, version):
    robot = ET.parse(path).getroot()
    children = set()
    by_parent = {}
    for row in robot.findall("joint"):
        kind = row.attrib["type"]
        if kind not in {"fixed", "revolute", "continuous", "prismatic"}:
            raise ValueError(f"unsupported URDF joint type: {kind}")
        parent = row.find("parent").attrib["link"]
        child = row.find("child").attrib["link"]
        if child in children:
            raise ValueError(f"duplicate URDF child link: {child}")
        children.add(child)
        origin = row.find("origin")
        axis = (1.0, 0.0, 0.0)
        if kind != "fixed":
            axis = _vector(row.find("axis"), "xyz", axis)
            norm = hypot(*axis)
            if norm < 1e-12:
                raise ValueError(f"zero URDF joint axis: {row.attrib['name']}")
            axis = tuple(v / norm for v in axis)
        joint = URDFJoint(
            row.attrib["name"],
            kind,
            parent,
            child,
            _vector(origin, "xyz", (0.0, 0.0, 0.0)),
            _vector(origin, "rpy", (0.0, 0.0, 0.0)),
            axis,
        )
        by_parent.setdefault(parent, []).append(joint)

    links = {link.attrib["name"] for link in robot.findall("link")}
    roots = (links | by_parent.keys()) - children
    if len(roots) != 1:
        raise ValueError("URDF must have one connected root")
    root = roots.pop()
    ordered = []
    pending = list(reversed(by_parent.get(root, ())))
    while pending:
        joint = pending.pop()
        ordered.append(joint)
        pending.extend(reversed(by_parent.get(joint.child, ())))
    if len(ordered) != len(children):
        raise ValueError("disconnected or cyclic URDF")
    return URDFModel(root, tuple(ordered))


def load_urdf(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return _parse_urdf(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def urdf_fk(path, joints):
    return load_urdf(path).forward(joints)
