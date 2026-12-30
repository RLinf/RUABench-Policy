"""World-frame Panda IK and collision geometry shared by cooperative experts."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot


def rotation(quat):
    return Rot.from_quat(np.roll(quat, -1)).as_matrix()


def collider_boxes(world, task):
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
    )
    roots = [
        world.scene.objects[e.entity_id].prim_path
        for e in task.definitions
        if e.role == "movable" and e.entity_id in world.scene.objects
    ]
    roots.extend(
        world.scene.objects[e.entity_id].prim_path + "/moving"
        for e in task.definitions
        if e.role == "mechanism" and e.entity_id in world.scene.objects
    )
    roots.extend(robot.prim_path for robot in world.robots.values())
    fixed = {}
    for prim in Usd.PrimRange.Stage(world.sim.stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if any(path == root or path.startswith(root + "/") for root in roots):
            continue
        if (
            prim.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
        ):
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not bounds.IsEmpty():
                fixed[path] = [list(bounds.GetMin()), list(bounds.GetMax())]
    return fixed


def box_gaps(s, b):
    d = np.maximum(b[None, :, 0, :] - s[:, None, :3], s[:, None, :3] - b[None, :, 1, :])
    return np.linalg.norm(np.maximum(d, 0), axis=2) + np.minimum(d.max(axis=2), 0) - s[:, None, 3]


def sphere_gaps(a, b):
    return np.linalg.norm(a[:, None, :3] - b[None, :, :3], axis=2) - a[:, None, 3] - b[None, :, 3]


def solve(model, base, finger_local, goal, rot, guess, *, nearby=False):
    hand = goal - rot @ finger_local

    def cost(q):
        h = model.transforms(q, base)["panda_hand"]
        return np.r_[h[:3, 3] - hand, 0.24 * Rot.from_matrix(h[:3, :3] @ rot.T).as_rotvec()]

    # Analytic world-frame joint axes and a numerical derivative only for SO(3) log.
    def jac(q):
        links = model.transforms(q, base)
        h = links["panda_hand"]
        axes = np.array([links[f"panda_link{i}"][:3, 2] for i in range(1, 8)])
        offsets = h[:3, 3] - np.array([links[f"panda_link{i}"][:3, 3] for i in range(1, 8)])
        error = Rot.from_matrix(h[:3, :3] @ rot.T)
        deriv = ((Rot.from_rotvec(axes * 1e-6) * error).as_rotvec() - error.as_rotvec()) / 1e-6
        return np.vstack((np.cross(axes, offsets).T, 0.24 * deriv.T))

    objective, derivative = cost, jac
    if nearby:
        # Select the redundant solution nearest the preceding sample.
        def objective(q):
            return np.r_[cost(q), 0.003 * (q - guess)]

        def derivative(q):
            return np.vstack((jac(q), 0.003 * np.eye(7)))

    q = least_squares(
        objective,
        np.clip(guess, model.lo + 1e-5, model.hi - 1e-5),
        jac=derivative,
        bounds=(model.lo, model.hi),
        max_nfev=85,
    ).x
    v = cost(q)
    return q, float(np.linalg.norm(v[:3])), float(np.linalg.norm(v[3:]) / 0.24)
