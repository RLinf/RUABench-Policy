"""Coordinated collision geometry and bounded URDF IK for the toolbox episode."""

from functools import lru_cache
from math import ceil
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ruabench.core.types import Pose
from ruabench.env.planner.kinematics.urdf import load_urdf

from .native import box_mesh, permitted_delivery_contact

# ========================================================================
# Coordinated native collision geometry and sampled path validation
# ========================================================================


def rotation(pose):
    w, x, y, z = pose.orientation_wxyz
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class CoordinatedCollisionCheck:
    """Check interpolated arms, moving scene bodies and carried objects.

    Joint L1 spacing is <= 0.002 rad across both arms; a 3 mm clearance margin
    is required for non-contact pairs. This is conservative sampled checking,
    not a claim of exact continuous collision detection or arbitrary dynamics.
    """

    margin_m = 0.003

    def __init__(self, world, grasp_offset):
        import fcl
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        self.fcl, self.world, self.offset = fcl, world, grasp_offset
        self.samples = self.pair_checks = self.rejections = 0
        self.last_collision = None
        self.minimum_clearance_m = float("inf")
        self.models, self.bounds, self.owners, self.initial = {}, {}, {}, {}
        self.urdfs, self.bases, self.ignore = {}, {}, {}
        roots = {}
        for name, arm in world.robots.items():
            self.urdfs[name] = Path(arm.model["usd_path"]).parent / "robot.urdf"
            self.bases[name] = Pose(**arm.description()["base_pose"])
            ignored = {frozenset(pair) for pair in arm.model.get("collision_exclusions", [])}
            ignored.update(
                frozenset((joint.parent, joint.child))
                for joint in load_urdf(self.urdfs[name]).joints
            )
            self.ignore[name] = ignored
            for link in arm.articulation.body_names:
                roots[arm.prim_path + "/" + link] = ("robot", name, link)
        for name, obj in world.scene.objects.items():
            if obj.body is not None or name == "delivery_pad":
                roots[obj.prim_path] = ("entity", name)
        cache = UsdGeom.XformCache()
        accumulated = {}
        self.geometry_approximations = {}
        for prim in Usd.PrimRange(world.sim.stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Gprim):
                continue
            ancestor = prim
            while ancestor and not ancestor.HasAPI(UsdPhysics.CollisionAPI):
                ancestor = ancestor.GetParent()
            if (
                not ancestor
                or UsdPhysics.CollisionAPI(ancestor).GetCollisionEnabledAttr().Get() is False
            ):
                continue
            path = str(prim.GetPath())
            body_path = next((p for p in roots if path == p or path.startswith(p + "/")), None)
            owner = roots[body_path] if body_path else ("static", path)
            # Robots combine native mesh pieces by rigid link. Environment and
            # task objects retain separate colliders so support-floor contact
            # cannot silently permit collision with a whole container wall.
            key = owner if owner[0] == "robot" else (*owner, path)
            body_transform = (
                cache.GetLocalToWorldTransform(world.sim.stage.GetPrimAtPath(body_path))
                if body_path
                else Gf.Matrix4d(1)
            )
            transform = cache.GetLocalToWorldTransform(prim) * body_transform.GetInverse()
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                points = mesh.GetPointsAttr().Get()
                vertices = np.asarray([tuple(transform.Transform(Gf.Vec3d(*p))) for p in points])
                triangles, cursor = [], 0
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                for count in mesh.GetFaceVertexCountsAttr().Get():
                    face = indices[cursor : cursor + count]
                    cursor += count
                    triangles.extend((face[0], face[i], face[i + 1]) for i in range(1, count - 1))
                approximation = UsdPhysics.MeshCollisionAPI(ancestor).GetApproximationAttr().Get()
                if approximation == "convexHull":
                    from scipy.spatial import ConvexHull

                    triangles = ConvexHull(vertices).simplices
                self.geometry_approximations[path] = str(approximation)
            else:
                # Conservative native primitive bounds in this rigid-body frame.
                bounds = UsdGeom.BBoxCache(
                    Usd.TimeCode.Default(), ["default", "render", "proxy"]
                ).ComputeUntransformedBound(prim)
                bounds.Transform(transform)
                aligned = bounds.ComputeAlignedRange()
                vertices, triangles = box_mesh(aligned.GetMin(), aligned.GetMax())
                self.geometry_approximations[path] = "conservative_primitive_box"
            if not len(vertices) or not len(triangles):
                continue
            v, t = accumulated.setdefault(key, ([], []))
            offset = len(v)
            v.extend(vertices)
            t.extend([[offset + int(i) for i in row] for row in triangles])
            self.owners[key] = owner
        for key, (vertices, triangles) in accumulated.items():
            vertices = np.asarray(vertices, dtype=float)
            model = fcl.BVHModel()
            model.beginModel(len(vertices), len(triangles))
            model.addSubModel(vertices, np.asarray(triangles, dtype=np.int32))
            model.endModel()
            self.models[key] = model
            low, high = vertices.min(0), vertices.max(0)
            self.bounds[key] = box_mesh(low, high)[0]
        if not all(any(k[:2] == ("robot", n) for k in self.models) for n in world.robots):
            raise RuntimeError("missing native robot collision geometry")
        # This task's workcell and pedestal are fixed for the episode. Cache
        # their immutable FCL objects, not any robot or task rigid body. Reusing
        # the identical transforms/bounds preserves all samples and pair tests.
        self.static_objects = {
            key: self._object(key, Pose((0, 0, 0)))
            for key, owner in self.owners.items()
            if owner[0] == "static"
        }

    def _object(self, key, pose):
        r, p = rotation(pose), np.asarray(pose.position_m)
        vertices = self.bounds[key] @ r.T + p
        return (
            self.fcl.CollisionObject(self.models[key], self.fcl.Transform(r, p)),
            vertices.min(0),
            vertices.max(0),
        )

    def validate(
        self,
        targets,
        widths,
        state,
        *,
        allowed_fingers=(),
        carried=None,
        allow_delivery_support=False,
    ):
        from ruabench.task.shared.task_families.conveyor_toolbox.expert import entity_pose

        carried = carried or {}
        current = {n: np.asarray(a.arm_positions()) for n, a in self.world.robots.items()}
        target = {
            n: np.asarray(targets.get(n, a.position_target[0, list(a.arm_ids)].cpu().tolist()))
            for n, a in self.world.robots.items()
        }
        total = sum(float(np.abs(target[n] - q).sum()) for n, q in current.items())
        if max(float(np.max(np.abs(target[n] - q))) for n, q in current.items()) > 0.10:
            raise RuntimeError("joint chunk exceeds conservative 0.10 rad limit")
        steps = max(1, ceil(total / 0.002))
        entity_poses = {
            n: entity_pose(row)
            for n, row in state["entities"].items()
            if n in {k[1] for k in self.models if k[0] == "entity"}
        }
        attachments = {}
        for name, arm_id in carried.items():
            arm = self.world.robots[arm_id]
            measured = state["robots"][arm_id]
            grasp = Pose(
                tuple(measured["hand_position"]), tuple(measured["hand_quaternion"])
            ).compose(self.offset)
            attachments[name] = (arm_id, entity_poses[name].relative_to(grasp))
        allowed = set(allowed_fingers)
        models = {name: load_urdf(path) for name, path in self.urdfs.items()}
        for alpha in np.linspace(0, 1, steps + 1):
            transforms = {}
            predicted_entities = dict(entity_poses)
            for name, arm in self.world.robots.items():
                q = dict(
                    zip(
                        arm.joint_names,
                        (current[name] + alpha * (target[name] - current[name])).tolist(),
                    )
                )
                measured = state["robots"][name]
                width = measured["finger_gap"] + alpha * (
                    widths.get(name, measured["finger_gap"]) - measured["finger_gap"]
                )
                q.update({finger: width / 2 for finger in arm.model["finger_joint_names"]})
                fk = models[name].forward(q)
                for link, pose in fk.items():
                    transforms[("robot", name, link)] = self.bases[name].compose(pose)
                for entity, (holder, offset) in attachments.items():
                    if holder == name:
                        predicted_entities[entity] = (
                            transforms[("robot", name, arm.tool_frame)]
                            .compose(self.offset)
                            .compose(offset)
                        )
            objects = {}
            for key, owner in self.owners.items():
                if key in self.static_objects:
                    objects[key] = self.static_objects[key]
                    continue
                pose = (
                    transforms[key]
                    if owner[0] == "robot"
                    else predicted_entities[owner[1]]
                    if owner[0] == "entity"
                    else Pose((0, 0, 0))
                )
                objects[key] = self._object(key, pose)
            keys = list(objects)
            lows = np.asarray([objects[k][1] for k in keys])
            highs = np.asarray([objects[k][2] for k in keys])
            for i, left in enumerate(keys):
                lo = self.owners[left]
                if lo[0] != "robot" and not (lo[0] == "entity" and lo[1] in carried):
                    continue
                # Vectorize the same conservative AABB broad phase. Detailed
                # native mesh collision/distance tests remain unchanged.
                candidates = np.flatnonzero(
                    np.all(highs[i] + self.margin_m >= lows, axis=1)
                    & np.all(highs + self.margin_m >= lows[i], axis=1)
                )
                for j in candidates:
                    right = keys[j]
                    if left == right:
                        continue
                    ro = self.owners[right]
                    if ro[0] == "robot" and j < i:
                        continue
                    if lo[0] == ro[0] == "robot":
                        if lo[1] == ro[1] and frozenset((lo[2], ro[2])) in self.ignore[lo[1]]:
                            continue
                    if lo[0] == "robot" and lo[2] == "base_link" and ro[0] == "static":
                        continue
                    if lo[0] == "entity" and ro[0] == "entity" and lo[1] == ro[1]:
                        continue
                    robot, other = (lo, ro) if lo[0] == "robot" else (ro, lo)
                    if robot[0] == "robot" and other[0] == "entity":
                        if (robot[1], other[1]) in allowed and robot[2] in self.world.robots[
                            robot[1]
                        ].finger_links:
                            continue
                    if lo[0] == "entity" and ro[0] == "entity":
                        if {lo[1], ro[1]} == {"lid", "toolbox"}:
                            continue  # native passive joint permits this pair
                        if (
                            lo[1] == "wrench"
                            and ro[1] == "toolbox"
                            and "floor" in str(right).lower()
                        ):
                            continue
                        if allow_delivery_support and lo[1] == "wrench" and ro[1] == "delivery_pad":
                            # Only the intentional top-face placement contact.
                            # All gripper/pad, arm/pad and side collisions remain.
                            tool_bounds = [
                                objects[k][1:]
                                for k in keys
                                if self.owners[k][:2] == ("entity", "wrench")
                            ]
                            tool_low = np.min([x[0] for x in tool_bounds], axis=0)
                            tool_high = np.max([x[1] for x in tool_bounds], axis=0)
                            pad_low, pad_high = objects[right][1:]
                            if permitted_delivery_contact(tool_low, tool_high, pad_low, pad_high):
                                continue
                    a, al, ah = objects[left]
                    b, bl, bh = objects[right]
                    if np.any(ah + self.margin_m < bl) or np.any(bh + self.margin_m < al):
                        continue
                    self.pair_checks += 1
                    collides = self.fcl.collide(
                        a, b, self.fcl.CollisionRequest(), self.fcl.CollisionResult()
                    )
                    distance = self.fcl.distance(
                        a, b, self.fcl.DistanceRequest(), self.fcl.DistanceResult()
                    )
                    self.minimum_clearance_m = min(self.minimum_clearance_m, float(distance))
                    if collides or distance < self.margin_m:
                        self.rejections += 1
                        self.last_collision = {
                            "a": left,
                            "b": right,
                            "alpha": float(alpha),
                            "distance_m": float(distance),
                        }
                        raise RuntimeError(
                            "planned collision/clearance: " + str(self.last_collision)
                        )
            self.samples += 1

    def report(self):
        return {
            "samples": self.samples,
            "pair_checks": self.pair_checks,
            "rejections": self.rejections,
            "last_collision": self.last_collision,
            "margin_m": self.margin_m,
            "minimum_clearance_m": self.minimum_clearance_m if self.pair_checks else None,
            "collider_count": len(self.models),
            "geometry_approximations": self.geometry_approximations,
        }


# ========================================================================
# Bounded URDF IK refinement; collision validation remains separate
# ========================================================================


@lru_cache(maxsize=16)
def _ik_chain(model, tool_frame):
    """Prepare numeric transforms once per parsed model and end-effector link."""
    return tuple(
        (
            joint.name,
            joint.kind,
            np.asarray(joint.xyz),
            Rotation.from_euler("xyz", joint.rpy).as_matrix(),
            np.asarray(joint.axis),
        )
        for joint in model.chain_to(tool_frame)
    )


def refine_urdf_target(
    urdf, joint_names, tool_frame, seed, goal_base, limits, *, other_joint_positions
):
    """Refine a cuRobo seed, then independently check actual FK tolerances.

    This small local solve is not obstacle-aware. The caller must validate the
    complete synchronized path against native colliders before execution.
    """
    lower, upper = np.asarray(limits, dtype=float).T
    initial = np.clip(np.asarray(seed, dtype=float), lower + 1e-8, upper - 1e-8)
    target_r = rotation(goal_base)
    chain = _ik_chain(load_urdf(urdf), tool_frame)

    def errors(q):
        joints = {**other_joint_positions, **dict(zip(joint_names, q))}
        p = np.zeros(3)
        r = np.eye(3)
        for name, kind, xyz, origin_r, axis in chain:
            p = p + r @ xyz
            r = r @ origin_r
            if kind in ("revolute", "continuous"):
                r = r @ Rotation.from_rotvec(axis * joints[name]).as_matrix()
            elif kind == "prismatic":
                p = p + r @ axis * joints[name]
            elif kind != "fixed":
                raise ValueError("unsupported URDF joint type")
        position = p - goal_base.position_m
        orientation = Rotation.from_matrix(target_r @ r.T).as_rotvec()
        return position, orientation

    def objective(q):
        p, r = errors(q)
        return np.concatenate((p, 0.2 * r))

    result = least_squares(
        objective,
        initial,
        bounds=(lower + 1e-8, upper - 1e-8),
        max_nfev=150,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    position, orientation = errors(result.x)
    audit = {
        "position_error_m": float(np.linalg.norm(position)),
        "orientation_error_rad": float(np.linalg.norm(orientation)),
        "evaluations": int(result.nfev),
        "solver_status": int(result.status),
    }
    if audit["position_error_m"] > 0.0003 or audit["orientation_error_rad"] > 0.003:
        raise RuntimeError("local URDF IK refinement did not converge: " + str(audit))
    return result.x.tolist(), audit
