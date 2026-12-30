"""Check the same loaded route before admission and at measured closure."""

import numpy as np

from ruabench.core.state import grasping_arm_ids
from ruabench.env.planner.kinematics.peer_planning import interp
from ruabench.experts.tile_delivery import peer_boxes
from ruabench.experts.tile_geometry import box_gaps, rotation, solve


def loaded_exit(
    scheduler, state, arm, job, peer, peer_path, start_time, grasp_q, height, goal=None
):
    geom = scheduler.geometry
    model, base = geom.model, geom.bases[arm]
    robot = state["robots"][arm]
    name = job["object_id"]
    tile = state["entities"][name]
    size = np.asarray(tile["half_size"])
    width = robot["finger_gap"] if goal is not None else 2 * size[1]
    q = np.asarray(grasp_q)
    hand = model.transforms(q, base, width)["panda_hand"].copy()
    if goal is not None:
        hand[:3, 3] = robot["hand_position"]
        hand[:3, :3] = rotation(robot["hand_quaternion"])
    peer_q = interp(peer_path, [start_time])[0]
    robots = dict(state["robots"])
    robots[peer] = dict(robots[peer], joint_pos=peer_q.tolist())
    entities = dict(state["entities"])
    measured_peer = state["robots"][peer]
    peer_hand = model.transforms(peer_q, geom.bases[peer], measured_peer["finger_gap"])[
        "panda_hand"
    ]
    delta = peer_hand[:3, :3] @ rotation(measured_peer["hand_quaternion"]).T
    peer_loads = []
    for key, body in state["entities"].items():
        if peer not in grasping_arm_ids(body):
            continue
        rel = rotation(measured_peer["hand_quaternion"]).T @ (
            np.asarray(body["position"]) - measured_peer["hand_position"]
        )
        entities[key] = dict(
            body,
            position=(peer_hand[:3, 3] + peer_hand[:3, :3] @ rel).tolist(),
            rotation=(delta @ body["rotation"]).tolist(),
        )
        peer_loads.append((key, rel, float(np.linalg.norm(body["half_size"]))))
    forecast = dict(state, robots=robots, entities=entities)
    boxes = peer_boxes(geom, forecast, peer)
    _, _, clear, _, tool = geom.collision_context(forecast, arm, name, {})
    center = np.asarray(tile["position"])
    offset = hand[:3, :3].T @ (center - hand[:3, 3])
    body_rot = hand[:3, :3].T @ np.asarray(tile["rotation"])
    orient = rotation(goal.orientation_wxyz) if goal is not None else hand[:3, :3]
    high = np.array(goal.position_m) if goal is not None else hand[:3, 3].copy()
    if goal is None:
        high[2] = height - (orient @ tool)[2]
    out = high.copy()
    out[:2] += np.asarray(job["landing"]["xy"]) - (high + orient @ offset)[:2]
    start = hand[:3, 3]
    points = [q]
    times = [start_time]
    minimum = np.inf
    cover = np.asarray(geom.tile_covers[name])
    finger = np.char.find(model.labels.astype(str), "finger") >= 0
    floor = state["entities"]["table_support"]["floor_z"]
    # The rigid wrist/hand and payload at these endpoints do not depend on elbow IK.
    grasp_fk = model.transforms(q, base, width)
    fixed = np.isin(model.labels, ["panda_hand", "panda_leftfinger", "panda_rightfinger"])
    distal = model.cover(grasp_fk)[fixed].copy()
    distal[np.char.find(model.labels[fixed].astype(str), "finger") >= 0, 3] += 0.020
    nominal = grasp_fk["panda_hand"]
    distal[:, :3] = (distal[:, :3] - nominal[:3, 3]) @ nominal[:3, :3]
    local_cargo = cover.copy()
    local_cargo[:, :3] = cover[:, :3] @ body_rot.T + offset
    local = np.vstack((distal, local_cargo))
    for target in (high, out):
        predicted = local.copy()
        predicted[:, :3] = local[:, :3] @ orient.T + target
        if box_gaps(predicted, boxes).min() < 0:
            return None
    for target in (high, out):
        for pos in np.linspace(
            start, target, max(2, 1 + int(np.ceil(np.linalg.norm(target - start) / 0.018)))
        )[1:]:
            prev = q
            q, err, ang = solve(model, base, np.zeros(3), pos, orient, prev, nearby=True)
            if err > 0.002 or ang > 0.015 or max(abs(q - prev)) > 1.2:
                return None
            for sample in np.linspace(
                prev, q, max(3, 1 + int(np.ceil(max(abs(q - prev)) / 0.045)))
            )[1:]:
                fk = model.transforms(sample, base, width)
                h = fk["panda_hand"]
                c = h[:3, 3] + h[:3, :3] @ offset
                o = h[:3, :3] @ body_rot
                spheres = model.cover(fk)
                spheres[finger, 3] += 0.020
                cargo = cover.copy()
                cargo[:, :3] = cover[:, :3] @ o.T + c
                gap = float(box_gaps(np.vstack((spheres, cargo)), boxes).min())
                bottom = c[2] - (abs(o) @ size)[2]
                if (
                    gap < 0
                    or not clear(sample, width, (c, o, size), bottom <= floor + 0.002)
                    or geom.flat_rail_gap(name, c, o) < 0.015
                ):
                    return None
                minimum = min(minimum, gap)
            times.append(times[-1] + max(0.03, float(max(abs(q - prev))) / 1.4))
            points.append(q)
        start = target
    path = np.array(times), np.array(points)
    ts = np.unique(np.r_[start_time, peer_path[0][peer_path[0] > start_time]])
    peer_tail = ts, interp(peer_path, ts)
    paths = [path if r == arm else peer_tail for r in scheduler.safety.arm_ids]
    loads = [
        [(name, offset, float(np.linalg.norm(size)))] if r == arm else peer_loads
        for r in scheduler.safety.arm_ids
    ]
    ok, gap, _ = scheduler.safety.clear(paths, loads)
    if ok:
        return dict(
            reservation_extra_m=minimum,
            timed_gap_m=gap,
            lift_hand=high.tolist(),
            outward_hand=out.tolist(),
            samples=len(points),
            measured=goal is not None,
        )
    return None
