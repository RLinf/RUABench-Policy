"""Screen expert delivery assignments against the measured peer reservation."""

import numpy as np

from ruabench.core.state import grasping_arm_ids
from ruabench.env.planner.curobo.cooperation import swept_sphere_boxes
from ruabench.experts.tile_geometry import box_gaps, rotation, solve
from ruabench.task.shared.rules import slot_state


def peer_boxes(geometry, state, peer):
    robot = state["robots"][peer]
    model = geometry.model
    fk = model.transforms(robot["joint_pos"][:7], geometry.bases[peer], robot["finger_gap"])
    spheres = model.cover(fk)
    spheres[np.char.find(model.labels.astype(str), "finger") >= 0, 3] += 0.040
    covers = [spheres]
    for name, entity in state["entities"].items():
        if peer in grasping_arm_ids(entity):
            cargo = np.array(geometry.tile_covers[name], copy=True)
            cargo[:, :3] = cargo[:, :3] @ np.asarray(entity["rotation"]).T + entity["position"]
            covers.append(cargo)
    # This task uses the timed planner's current-pose peer reservation. Executing
    # trajectories subsequently pass through its unchanged synchronized sweep guard.
    boxes = []
    for _, center, dims in swept_sphere_boxes([np.vstack(covers)], 0.040):
        c, h = np.asarray(center), np.asarray(dims) * 0.5
        boxes.append([c - h, c + h])
    return np.asarray(boxes)


def delivery_route(
    geometry, state, arm, item, boxes, grip, place, *, table_xy=None, screen_payload=False
):
    name = item["object_id"]
    tile = state["entities"][name]
    robot = state["robots"][arm]
    model = geometry.model
    base = geometry.bases[arm]
    _, _, clear, starts, tool = geometry.collision_context(state, arm, name, {})
    source = np.asarray(tile["position"])
    slot = slot_state(state, state["rule"]["slots"][item["j"]])
    xy = (
        np.asarray(state["entities"][item["target_id"]]["position"][:2])
        + item["placement_goal"]["offset"]
    )
    floor = slot["floor_z"]
    if table_xy is not None:
        xy = np.asarray(table_xy)
        floor = state["entities"]["table_support"]["floor_z"]
    offset = tile.get("grasp_offset_m", 0.035)
    high = grip["transport_height_m"]
    target_z = floor + place["placement_root_height_m"] + place["placement_clearance_m"] + offset
    opened = robot["gripper_max_width_m"]
    width = 2 * tile["half_size"][1]
    hand = rotation([0, 1, 0, 0])
    target_hand = np.asarray(tile["rotation"]).T @ hand
    source_rot = np.asarray(tile["rotation"])
    cargo = np.asarray(geometry.tile_covers[name])
    grip_local = tool - hand.T @ np.array([0.0, 0.0, offset])
    body_in_hand = hand.T @ source_rot
    poses = [
        (np.r_[source[:2], source[2] + grip["approach_clearance_m"]], hand, opened, False),
        (source + [0, 0, offset], hand, opened, False),
        (np.r_[source[:2], high], hand, width, True),
        (np.r_[xy, place["transport_height_m"]], target_hand, width, True),
        (np.r_[xy, target_z + place["placement_entry_clearance_m"]], target_hand, width, True),
        (np.r_[xy, target_z], target_hand, width, True),
        (np.r_[xy, place["retreat_height_m"]], target_hand, opened, False),
    ]
    current = np.asarray(robot["joint_pos"][:7])
    deepest = -1
    for seed in starts:
        prev = current
        guess = seed
        min_gap = np.inf
        joints = []
        for index, (point, rot, gap, held) in enumerate(poses):
            q, err, angle = solve(model, base, tool, point, rot, guess, nearby=True)
            if err > 0.002 or angle > 0.015:
                break
            valid = True
            for sample in np.linspace(prev, q, max(2, int(np.ceil(max(abs(q - prev)) / 0.12)) + 1)):
                fk = model.transforms(sample, base, gap)
                spheres = model.cover(fk)
                h = fk["panda_hand"]
                if held:
                    center = h[:3, 3] + h[:3, :3] @ grip_local
                    orient = h[:3, :3] @ body_in_hand
                    payload = np.column_stack((cargo[:, :3] @ orient.T + center, cargo[:, 3]))
                    spheres = np.vstack((spheres, payload))
                distance = float(box_gaps(spheres, boxes).min())
                support = index == 2 and held and center[2] <= source[2] + 0.003
                load = (
                    (center, orient, np.asarray(tile["half_size"]))
                    if held and (table_xy is not None or screen_payload)
                    else None
                )
                if distance < 0 or not clear(sample, gap, load, support):
                    valid = False
                    break
                min_gap = min(min_gap, distance)
            if not valid:
                break
            joints.append(q.tolist())
            deepest = max(deepest, index)
            prev = guess = q
        else:
            return dict(
                clear=True, peer_margin_extra_m=min_gap, slot_xy=xy.tolist(), route_q=joints
            )
    return dict(clear=False, last_passed_waypoint=deepest, slot_xy=xy.tolist())
