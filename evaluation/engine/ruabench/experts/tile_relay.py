"""Measured two-leg delivery through a shared table position."""

import numpy as np

from ruabench.experts.tile_delivery import delivery_route, peer_boxes
from ruabench.task.shared.rules import slot_state


def window(s, state, item):
    y = slot_state(state, state["rule"]["slots"][item["j"]])["position"][1]
    speed = state["entities"][item["target_id"]]["velocity"][1]
    return (s.task.config.departure_y_m - y) / max(speed, s.task.config.carrier_speed_m_s)


def duration(q, route):
    # Offline scheduling estimate. Re-evaluate the moving slot before dispatch.
    points = np.asarray([q[:7], *route["route_q"]])
    return float(sum(np.maximum(0.6, np.max(abs(np.diff(points, axis=0)), axis=1) / 1.2)) + 2.0)


def select_relay(s, state, item, grip, place, flat):
    a, b = "panda", "panda_b"
    name = item["object_id"]
    body = state["entities"][name]
    table = state["entities"]["table_support"]
    half = np.asarray(body["half_size"])
    src = np.asarray(body["position"])
    middle = (s.geometry.bases[a][1, 3] + s.geometry.bases[b][1, 3]) / 2
    span = 2 * max(half[:2])
    box = peer_boxes(s.geometry, state, b)
    for dy in (0, -1, 1, -2, 2, -3, 3):
        for dx in (0, -1, -2, 1):
            xy = np.array([src[0] + dx * span, middle + dy * span])
            if np.any(
                abs(xy - table["position"][:2]) + max(half[:2]) + 0.01 > table["half_size"][:2]
            ):
                continue
            one = delivery_route(s.geometry, state, a, item, box, grip, flat, table_xy=xy)
            if not one["clear"]:
                continue
            robots = dict(state["robots"])
            robots[a] = dict(robots[a], joint_pos=one["route_q"][-1])
            entities = dict(state["entities"])
            entities[name] = dict(
                body,
                position=[*xy, table["floor_z"] + half[2]],
                rotation=np.eye(3).tolist(),
                orientation_wxyz=[1, 0, 0, 0],
                grasped_by=[],
                grasped_by_arms=[],
            )
            parked = dict(state, entities=entities, robots=robots)
            robots[a] = dict(
                robots[a],
                joint_pos=one["route_q"][-2],
                finger_gap=state["robots"][a]["gripper_max_width_m"],
            )
            if s.empty_path(parked, a, [one["route_q"][-1]], name) is None:
                continue
            robots[a] = dict(robots[a], joint_pos=one["route_q"][-1])
            back = s.empty_path(parked, a, [s.ready_joints[a]], "table_support")
            if back is None:
                continue
            robots[a] = dict(robots[a], joint_pos=s.ready_joints[a])
            leg = duration(state["robots"][a]["joint_pos"], one) + 3.0
            carrier = item["target_id"]
            c = entities[carrier]
            speed = state["entities"][carrier]["velocity"][1]
            for _ in range(2):
                pos = list(c["position"])
                pos[1] += leg * speed
                entities[carrier] = dict(c, position=pos)
                two = delivery_route(
                    s.geometry,
                    parked,
                    b,
                    item,
                    peer_boxes(s.geometry, parked, a),
                    grip,
                    place,
                    screen_payload=True,
                )
                if not two["clear"]:
                    break
                leg = (
                    duration(state["robots"][a]["joint_pos"], one)
                    + 3.0
                    + duration(state["robots"][b]["joint_pos"], two)
                )
            else:
                left = window(s, state, item)
                if leg + s.task.config.required_dwell_s < left:
                    return dict(
                        xy=xy.tolist(),
                        a_margin=one["peer_margin_extra_m"],
                        return_margin=back,
                        b_margin=two["peer_margin_extra_m"],
                        forecast_s=leg,
                        remaining_s=left,
                    )
    return None
