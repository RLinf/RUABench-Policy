"""Collision envelopes for the two concurrent Panda planners."""

from math import ceil, isfinite


def dense_remaining_path(current, trajectory=None, elapsed_s=0.0, max_joint_sum=0.02):
    points = [tuple(float(v) for v in current)]
    if trajectory is not None:
        points.extend(
            tuple(q) for t, q in zip(trajectory.times_s, trajectory.positions_rad) if t >= elapsed_s
        )
        if len(points) == 1:
            points.append(tuple(trajectory.positions_rad[-1]))
    dim = len(points[0])
    if any(len(q) != dim or not all(isfinite(v) for v in q) for q in points):
        raise ValueError("invalid peer joint reservation")
    dense = [points[0]]
    for a, b in zip(points, points[1:]):
        deltas = [y - x for x, y in zip(a, b)]
        count = max(1, ceil(sum(abs(d) for d in deltas) / max_joint_sum))
        if len(dense) + count > 20000:
            raise ValueError("peer reservation exceeds bounded sampling budget")
        if count == 1:
            dense.append(b)
        else:
            inv = 1.0 / count
            dense.extend(
                tuple(x + d * (i * inv) for x, d in zip(a, deltas)) for i in range(1, count + 1)
            )
    return dense


def peer_reservations(motions, state, robot_id):
    result = {}
    for rid, motion in motions.items():
        if rid == robot_id:
            continue
        robot = state["robots"][rid]
        names = robot["joint_names"]
        current = [robot["joint_pos"][names.index(j)] for j in motion.robot.joint_names]
        trajectory = motion.trajectory if motion.status == "executing" else None
        result[rid] = {
            "path_joint_positions": dense_remaining_path(
                current, trajectory, state["sim_time_s"] - getattr(motion, "trajectory_start_s", 0)
            ),
            "command_id": motion.sequence,
            "source_status": motion.status,
            "margin_m": 0.04,
        }
    return result


def swept_sphere_boxes(spheres, margin_m=0.04):
    """A box per collision sphere covers all sampled positions and radii."""
    import numpy as np

    a = np.asarray(spheres, dtype=float)
    if a.ndim != 3 or a.shape[-1] != 4 or not np.isfinite(a).all() or margin_m < 0:
        raise ValueError("invalid peer swept spheres")
    valid = a[:, :, 3] > 0
    any_valid = valid.any(axis=0)
    if not any_valid.any():
        return []
    valid_indices = np.flatnonzero(any_valid)
    a_sel = a[:, valid_indices]
    v_sel = valid[:, valid_indices, None]
    c = a_sel[:, :, :3]
    r = a_sel[:, :, 3:4]
    lo = np.min(np.where(v_sel, c - r, np.inf), axis=0) - margin_m
    hi = np.max(np.where(v_sel, c + r, -np.inf), axis=0) + margin_m
    centers = ((lo + hi) * 0.5).tolist()
    dims_list = (hi - lo).tolist()
    return [
        (int(idx), center, dims) for idx, center, dims in zip(valid_indices, centers, dims_list)
    ]


def _pose_apply_matrices(quats_wxyz):
    """Exact matrix representation of Pose.apply (unnormalized Rodrigues polynomial)."""
    import numpy as np

    q = np.asarray(quats_wxyz, dtype=np.float64).reshape(-1, 4)
    if not np.isfinite(q).all():
        raise ValueError("expected finite numeric values")
    norms = np.sqrt(np.sum(q * q, axis=1))
    if np.any(np.abs(norms - 1.0) > 1e-4):
        raise ValueError("quaternion must have unit norm")
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    wx, wy, wz = 2.0 * w * x, 2.0 * w * y, 2.0 * w * z
    xx, xy, xz = 2.0 * x * x, 2.0 * x * y, 2.0 * x * z
    yy, yz, zz = 2.0 * y * y, 2.0 * y * z, 2.0 * z * z
    out = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    out[:, 0, 0] = 1.0 - (yy + zz)
    out[:, 0, 1] = xy - wz
    out[:, 0, 2] = xz + wy
    out[:, 1, 0] = xy + wz
    out[:, 1, 1] = 1.0 - (xx + zz)
    out[:, 1, 2] = yz - wx
    out[:, 2, 0] = xz - wy
    out[:, 2, 1] = yz + wx
    out[:, 2, 2] = 1.0 - (xx + yy)
    return out


def add_peer_sweep(backend, description, name, state, planner, relative, sphere_links):
    import numpy as np
    from scipy.spatial.transform import Rotation

    other = backend.robots[name]
    points = state["path_joint_positions"]
    kinematics = planner.compute_kinematics(backend._joints([points], other["joint_names"]))
    spheres = kinematics.get_link_spheres().reshape(len(points), -1, 4).cpu().numpy().copy()
    rotation = Rotation.from_quat([*relative.orientation_wxyz[1:], relative.orientation_wxyz[0]])
    rel_pos = np.asarray(relative.position_m, dtype=np.float64)
    spheres[..., :3] = spheres[..., :3] @ rotation.as_matrix().T + rel_pos
    # The peer may open its fingers during this reservation. Cover both extremes.
    finger_cols = [
        index
        for index, link in sphere_links.items()
        if "finger" in link and index < spheres.shape[1]
    ]
    if finger_cols:
        sub = spheres[:, finger_cols, 3]
        spheres[:, finger_cols, 3] = np.where(sub > 0, sub + 0.04, sub)
    margin = state["margin_m"]
    world = description["world"].setdefault("cuboid", {})
    identities = description["obstacle_entities"]
    count = 0
    for index, center, dims in swept_sphere_boxes(spheres, margin):
        key = f"peer_sweep_{name}_{index}"
        world[key] = {"pose": [*center, 1, 0, 0, 0], "dims": dims}
        identities[key] = f"{name}/{sphere_links[index]}"
        count += 1
    if state.get("carried_covers"):
        poses = kinematics.tool_poses.get_link_pose(other["tool_frame"])
        positions = poses.position.reshape(-1, 3).cpu().numpy().astype(np.float64, copy=False)
        if not np.isfinite(positions).all():
            raise ValueError("expected finite numeric values")
        quaternions = poses.quaternion.reshape(-1, 4).cpu().numpy().astype(np.float64, copy=False)
        rel_pose_mat = _pose_apply_matrices(relative.orientation_wxyz)[0]
        tool_mats = _pose_apply_matrices(quaternions)
        # Compose relative.apply(transform.apply(s[:3])) identically across all T samples.
        world_mats = np.einsum("ij,tjk->tik", rel_pose_mat, tool_mats)
        world_pos = positions @ rel_pose_mat.T + rel_pos
        t_len = positions.shape[0]
        for entity, cover in state["carried_covers"].items():
            cover_arr = np.asarray(cover, dtype=np.float64)
            if cover_arr.ndim != 2 or cover_arr.shape[1] != 4:
                raise ValueError("invalid carried sphere cover")
            s_len = cover_arr.shape[0]
            rows = np.empty((t_len, s_len, 4), dtype=np.float64)
            # Coordinates start in the peer's measured tool frame.
            rows[:, :, :3] = (
                np.einsum("tij,sj->tsi", world_mats, cover_arr[:, :3]) + world_pos[:, None, :]
            )
            rows[:, :, 3] = cover_arr[None, :, 3]
            for index, center, dims in swept_sphere_boxes(rows, margin):
                key = f"peer_cargo_{name}_{entity}_{index}"
                world[key] = {"pose": [*center, 1, 0, 0, 0], "dims": dims}
                identities[key] = f"peer_payload/{name}/{entity}"
                count += 1
    description.setdefault("peer_reservations", {})[name] = {
        "samples": len(points),
        "command_id": state["command_id"],
        "source_status": state["source_status"],
        "obstacles": count,
        "carried_entities": list(state.get("carried_covers", {})),
        "margin_m": margin,
    }
