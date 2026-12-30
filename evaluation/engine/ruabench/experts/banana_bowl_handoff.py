"""Select the pickup owner and a physically supported table handoff."""

import numpy as np

from ruabench.core.types import Pose
from ruabench.experts.banana_relay import body, hand, joints
from ruabench.experts.banana_rim import rim_candidate
from ruabench.experts.base import ExpertStepUnavailable


def choose_pickup(s, state):
    # Prefer B on equally early arrivals so A can start the knife immediately.
    for shift in (0.0, 0.09, None):
        choices = []
        for arm in (s.bowl, s.rack):
            try:
                pick = rim_candidate(s, state, belt=True, arm=arm, max_shift=shift)
            except ExpertStepUnavailable:
                continue
            choices.append((pick["gate_y"], arm != s.bowl, arm, pick))
            if shift == 0.0:
                break
        if choices:
            _, _, arm, pick = min(choices, key=lambda row: row[:2])
            return arm, pick
    raise ExpertStepUnavailable("neither arm has a screened bowl intercept before departure")


def table_handoff(s, state, *, donor=None, receiver=None, forward=None):
    donor = donor or s.rack
    receiver = receiver or s.bowl
    e = state["entities"]
    bowl = e["plate"]
    r = state["robots"][donor]
    if donor not in bowl.get("grasped_by", ()):
        raise ExpertStepUnavailable("handoff requested without measured giver custody")
    table = e["table_support"]
    floor = table["floor_z"]
    held = ("plate", "banana_left", "banana_right")
    obstacles = [
        (np.array(obj["position"][:2]), np.array(obj["extents"][:2]))
        for n, obj in e.items()
        if n not in held
        and (
            n in ("conveyor", "knife_rack", "cutting_board") or n.startswith("background_clutter_")
        )
    ]
    if forward is not None and "conveyor" not in e:
        from ruabench.task.shared.background_clutter import entity_bounds

        lo, hi = np.asarray(entity_bounds(s.task.specs["conveyor"]))[:, :2]
        obstacles.append(((lo + hi) / 2, (hi - lo) / 2))
    radius = max(bowl["half_size"][:2])

    def clearance(xy):
        return min(
            *np.subtract(
                np.array(table["half_size"][:2]) - np.abs(xy - table["position"][:2]), radius
            ),
            *(np.linalg.norm(np.maximum(abs(xy - c) - h, 0.0)) - radius for c, h in obstacles),
        )

    # Order feasible table points near the middle, with the largest clearance first.
    candidates = [
        np.array([x, y])
        for x in (-0.28, -0.24, -0.20, -0.17)
        for y in (0.20, -0.20, 0.23, -0.23, 0.26, -0.26, 0.30, -0.30)
    ]
    if forward is not None:
        center = np.asarray(table["position"][:2])
        origin = np.asarray(bowl["position"][:2])
        ext = np.asarray(table["half_size"][:2]) - radius
        candidates = [
            np.array([x, y])
            for x in np.arange(center[0] - ext[0], center[0] + ext[0], 0.04)
            for y in np.arange(center[1] - ext[1], center[1] + ext[1], 0.04)
            if np.dot(np.array([x, y]) - origin, forward) > 0.06
        ]
    rel = body(bowl).inverse().compose(hand(r))
    fixed = s.geometry.obstacles({n: o for n, o in e.items() if n not in held})
    for xy in sorted(candidates, key=lambda v: clearance(v) - 0.2 * abs(v[1]), reverse=True):
        margin = clearance(xy)
        if margin < 0.008 or np.linalg.norm(xy - s.task.parking_xy) < 0.09:
            continue
        root = np.r_[xy, floor + 0.008]
        goal = Pose(tuple(map(float, root)), body(bowl).orientation_wxyz).compose(rel)
        approach = Pose(
            tuple(map(float, np.array(goal.position_m) + [0, 0, 0.13])), goal.orientation_wxyz
        )
        q = s.geometry.joint(donor, approach, joints(r), fixed, r["finger_gap"])
        if q is None or s.geometry.joint(donor, goal, q, fixed, r["finger_gap"]) is None:
            continue
        delta = root - bowl["position"]
        staged = dict(e)
        for n in held:
            staged[n] = dict(e[n], position=(np.array(e[n]["position"]) + delta).tolist())
        try:
            receive = rim_candidate(
                s,
                dict(state, entities=staged),
                belt=False,
                arm=receiver,
                return_to_gap=forward is not None,
            )
        except ExpertStepUnavailable:
            continue
        s.record(
            "supported_handoff_selected",
            t=state["sim_time_s"],
            xy=xy.tolist(),
            bowl_clearance_m=margin,
            receive=receive,
        )
        return xy.tolist()
    raise ExpertStepUnavailable("no table handoff passed the donor and receiver posture screens")


def board_handoff(s, state):
    """Center the bowl footprint on the measured board and check both wrist poses."""
    e = state["entities"]
    bowl = e["plate"]
    board = e["cutting_board"]
    robot = state["robots"][s.bowl]
    if s.bowl not in bowl.get("grasped_by", ()):
        raise ExpertStepUnavailable("no measured packed-bowl custody")
    held = ("plate", "banana_left", "banana_right")
    obstacles = s.geometry.obstacles({n: o for n, o in e.items() if n not in held})
    relative = body(bowl).inverse().compose(hand(robot))
    for offset in ((0, 0), (0.02, 0), (-0.02, 0), (0, 0.015), (0, -0.015)):
        xy = np.array(body(board).apply([*offset, 0]))[:2]
        root = np.r_[xy, board["floor_z"] + 0.008]
        drop = Pose(tuple(map(float, root)), body(bowl).orientation_wxyz).compose(relative)
        pre = Pose(
            tuple(map(float, np.asarray(drop.position_m) + [0, 0, 0.13])), drop.orientation_wxyz
        )
        q = s.geometry.joint(s.bowl, pre, joints(robot), obstacles, robot["finger_gap"])
        if q is None or s.geometry.joint(s.bowl, drop, q, obstacles, robot["finger_gap"]) is None:
            continue
        staged = dict(e)
        for name in held:
            staged[name] = dict(
                e[name],
                position=(np.asarray(e[name]["position"]) + root - bowl["position"]).tolist(),
            )
        try:
            candidate = rim_candidate(
                s, dict(state, entities=staged), belt=False, arm=s.downstream, return_to_gap=True
            )
        except ExpertStepUnavailable:
            continue
        s.record(
            "board_handoff_selected",
            t=state["sim_time_s"],
            xy=xy.tolist(),
            floor_z=board["floor_z"],
            receive=candidate,
        )
        return xy.tolist()
    raise ExpertStepUnavailable("no screened packed-bowl placement and pickup on board")
