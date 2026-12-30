"""Choose a bowl rim grasp and an upstream approach from measured geometry."""

import numpy as np
from scipy.spatial.transform import Rotation

from ruabench.env.planner.kinematics.panda_geometry import box_gaps
from ruabench.experts.banana_relay import body, hand, joints, pose, rot
from ruabench.experts.base import ExpertStepUnavailable


def receive_boxes(geometry, arm, donor, reservation, opening):
    from ruabench.env.planner.curobo.cooperation import swept_sphere_boxes

    model = geometry.model
    relative = np.linalg.solve(geometry.bases[arm], geometry.bases[donor])
    clouds = np.array(
        [
            model.cover(model.transforms(q, relative, opening))
            for q in reservation["path_joint_positions"]
        ]
    )
    clouds[:, np.char.find(model.labels.astype(str), "finger") >= 0, 3] += 0.04
    boxes = swept_sphere_boxes(clouds, reservation["margin_m"])
    return np.asarray(
        [[np.subtract(c, np.asarray(d) / 2), np.add(c, np.asarray(d) / 2)] for _, c, d in boxes]
    )


def approach_clearance(model, boxes, waypoints):
    from types import SimpleNamespace

    from ruabench.env.planner.curobo.cooperation import dense_remaining_path

    path = SimpleNamespace(times_s=range(len(waypoints) - 1), positions_rad=waypoints[1:])
    minimum = float("inf")
    for q in dense_remaining_path(waypoints[0], path):
        spheres = model.cover(model.transforms(q, np.eye(4), 0.08))
        minimum = min(minimum, float(box_gaps(spheres, boxes).min()))
        if minimum <= 0:
            break
    return minimum


def rim_candidate(s, state, *, belt, arm=None, max_shift=None, return_to_gap=False, clear_of=None):
    arm = arm or s.bowl
    e = state["entities"]
    robot = state["robots"][arm]
    bowl = body(e["plate"])
    geometry = s.geometry
    scene = s.transit.slot.motion.executors[arm].scene
    params = s.task.specs["plate"].parameters
    grasp = np.asarray(params["loaded_grasp_finger_mid_local_m"])
    default = Rotation.from_quat(np.roll(params["loaded_grasp_hand_orientation_wxyz"], -1))
    mid = hand(robot).inverse().apply(robot["finger_mid_position"])
    fixed = list(geometry.fixed.values())
    contents = ("plate", "banana_left", "banana_right")
    local = {}
    for name in contents:
        parts = [
            v
            for group, items in scene.collider_meshes.items()
            if scene.part_owners.get(group, group) == name
            for v, _ in items
        ]
        if not parts:
            raise ExpertStepUnavailable("missing authored bowl or fruit colliders: " + name)
        world = rot(body(e[name]))
        local[name] = (
            np.array([[world.apply(v).min(axis=0), world.apply(v).max(axis=0)] for v in parts])
            + e[name]["position"]
        )
    for name, item in e.items():
        if name in contents or "extents" not in item:
            continue
        if name in ("cutting_board", "knife_rack") or item.get("role") == "movable":
            xyz, h = np.asarray(item["position"]), np.asarray(item["extents"])
            fixed.append([xyz - h, xyz + h])
    fixed = np.asarray(fixed)
    fingers = np.isin(geometry.model.labels, ["panda_leftfinger", "panda_rightfinger"])
    limit = max(0.0, s.task.config.departure_y_m - bowl.position_m[1] - 0.02) if belt else 0.0
    if max_shift is not None:
        limit = min(limit, max_shift)
    if clear_of:
        from ruabench.env.planner.curobo.cooperation import peer_reservations

        reservation = peer_reservations(s.transit.slot.motion.executors, state, arm)[clear_of]
        peer_boxes = receive_boxes(
            geometry, arm, clear_of, reservation, state["robots"][clear_of]["finger_gap"]
        )
    shifts = list(np.arange(0.0, limit, 0.045)) + [limit]
    for delta in shifts:
        for yaw in (0.0, np.pi / 2, -np.pi / 2, np.pi, np.pi / 4, -np.pi / 4):
            turn = Rotation.from_euler("z", yaw)
            xyz = np.array(bowl.position_m) + turn.apply(rot(bowl).apply(grasp)) + [0, delta, 0]
            for tilt in (0.0, -0.35, 0.35):
                orientation = turn * rot(bowl) * default * Rotation.from_euler("x", tilt)
                target = pose(xyz - orientation.apply(mid), orientation)
                pre = pose(np.asarray(target.position_m) + [0, 0, 0.18], orientation)
                q = geometry.joint(arm, pre, joints(robot), fixed, 0.08)
                if q is None:
                    continue
                q_pre = q
                q = geometry.joint(arm, target, q, fixed, 0.08)
                if q is None:
                    continue
                cloud = geometry.model.cover(
                    geometry.model.transforms(q, geometry.bases[arm], 0.08)
                )
                gap = min(
                    float(
                        box_gaps(
                            cloud[~fingers] if n == "plate" else cloud, boxes + [0, delta, 0]
                        ).min()
                    )
                    for n, boxes in local.items()
                )
                if gap > 0.001 and return_to_gap:
                    # Same gap policy as the return recipe, evaluated on this observation.
                    receiver = s.task.expert_target("plate_return", state, {}, s.steps[-1])
                    transfer = np.array(target.position_m)
                    transfer[:2] += np.subtract(receiver["position"][:2], bowl.position_m[:2])
                    transfer[2] = (
                        s.steps[-1]["settings"]["transport_height_m"] - orientation.apply(mid)[2]
                    )
                    if geometry.joint(arm, pose(transfer, orientation), q, fixed, 0.04) is None:
                        continue
                if gap > 0.001 and clear_of:
                    clearance = approach_clearance(
                        geometry.model, peer_boxes, [joints(robot), q_pre, q]
                    )
                    if clearance <= 0:
                        continue
                if gap > 0.001:
                    return dict(
                        rim_rad=yaw,
                        tilt_rad=tilt,
                        gate_y=bowl.position_m[1] + delta,
                        approach=(xyz + [0, 0, 0.18]).tolist(),
                        orientation=pre.orientation_wxyz,
                        static_gap_m=gap,
                    )
    raise ExpertStepUnavailable(
        "no screened bowl intercept before departure"
        if belt
        else "parked bowl rim approach restricted"
    )


def half_grasp_yaw(s, state, step):
    e = state["entities"]
    name = step["object_id"]
    robot = state["robots"][s.bowl]
    item = e[name]
    settings = step["settings"]
    geometry = s.geometry
    boxes = geometry.obstacles({k: v for k, v in e.items() if k != name})
    grasp = np.asarray(item["grasp_position"]) + [0, 0, settings["grasp_clearance_m"]]
    mid = hand(robot).inverse().apply(robot["finger_mid_position"])
    for offset in np.deg2rad([0.0, 10.0, -10.0, 20.0, -20.0, 35.0, -35.0]):
        yaw = float(settings["gripper_yaw_rad"] + offset)
        rotation = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", np.pi)
        target = pose(grasp - rotation.apply(mid), rotation)
        q = geometry.joint(s.bowl, target, joints(robot), boxes, 0.08)
        if q is not None:
            return dict(step, settings=dict(settings, gripper_yaw_rad=yaw))
    return step
