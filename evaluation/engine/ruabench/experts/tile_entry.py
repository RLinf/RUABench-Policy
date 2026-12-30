"""Choose a connected entry for an inspecting arm from the observed peer motion."""

import numpy as np

from ruabench.env.planner.kinematics.peer_planning import future, interp
from ruabench.experts.tile_geometry import rotation, solve, turn_posture
from ruabench.experts.tile_loaded_exit import loaded_exit


def approach_options(scheduler, state, arm, job):
    geometry = scheduler.geometry
    branch = scheduler.parallel_branches[arm]
    grasp = branch.steps[1]["settings"]
    place = branch.steps[3 if branch.steps[2]["skill"] == "move_object" else 2]
    place = {**place["settings"], **place.get("settings_by_object", {}).get(job["object_id"], {})}
    name = job["object_id"]
    tile = state["entities"][name]
    landing = job["landing"]
    width = state["robots"][arm]["gripper_max_width_m"]
    floor = state["entities"]["table_support"]["floor_z"]
    _, _, clear, starts, tool = geometry.collision_context(state, arm, name, {})
    source = np.array(tile["position"])
    size = np.array(tile["half_size"])
    prepared = landing["turns"][0]
    yield dict(posture=prepared, yaw=landing["yaw"], height=grasp["approach_clearance_m"])
    for height in (
        max(tile["grasp_offset_m"] + size[2], 3 * size[2]),
        max(3 * size[2], grasp["approach_clearance_m"] * 0.65),
        grasp["approach_clearance_m"],
    ):
        for yaw in (landing["yaw"], 1 - landing["yaw"]):
            quat = [0, 0, 1, 0] if yaw else [0, 1, 0, 0]
            # Each starting branch yields a complete pickup, loaded quarter-turn
            # and setdown forecast. Retain the existing outward work column.
            seen = []
            for seed in starts:
                q = turn_posture(
                    geometry.model,
                    geometry.bases[arm],
                    tool,
                    rotation(quat),
                    source,
                    np.asarray(landing["xy"]),
                    size,
                    tile["grasp_offset_m"],
                    floor,
                    width,
                    dict(grasp, approach_clearance_m=height),
                    place,
                    [seed],
                    clear,
                    np.asarray(tile["rotation"]),
                    direct_outward="outer_tile" in landing,
                )
                if q is None or any(np.max(np.abs(old - q["approach_q"])) < 0.15 for old in seen):
                    continue
                seen.append(np.asarray(q["approach_q"]))
                option = dict(posture=q, yaw=yaw, height=height)
                yield option
                outward = np.sign(geometry.bases[arm][1, 3] - source[1])
                for distance in (2 * size[1] + 0.040, 4 * size[1] + 0.040):
                    via = source + [
                        abs(grasp["grasp_tool_offset_m"][0]),
                        outward * distance,
                        height,
                    ]
                    stage, error, angle = solve(
                        geometry.model,
                        geometry.bases[arm],
                        tool,
                        via,
                        rotation(quat),
                        np.asarray(q["approach_q"]),
                        nearby=True,
                    )
                    if error <= 0.002 and angle <= 0.015 and clear(stage, width, None, False):
                        yield dict(option, via=stage.tolist())


def timed_entry(scheduler, state, arm, job, peer_path, loads):
    now = state["sim_time_s"]
    peer = job["entry_peer"]
    held = scheduler.jobs[peer]["object_id"]
    tile = state["entities"][held]
    center = np.asarray(tile["position"])
    peer_q = np.asarray(state["robots"][peer]["joint_pos"][:7])
    cache = scheduler.entry_options.get(arm)
    if (
        cache is None
        or np.linalg.norm(center - cache[0]) > 0.5 * min(tile["half_size"][:2])
        or np.max(abs(peer_q - cache[1])) > 0.10
    ):
        options = list(approach_options(scheduler, state, arm, job))
        cache = scheduler.entry_options[arm] = (center.copy(), peer_q.copy(), options)
        scheduler.record(
            "entry-options.jsonl",
            t=now,
            arm=arm,
            held=held,
            peer_position=center.tolist(),
            peer_q=peer_q.tolist(),
            count=len(options),
        )
    return screen_options(scheduler, state, arm, job, peer_path, loads, cache[2])


def screen_options(scheduler, state, arm, job, peer_path, loads, options, *, check_grip=False):
    now = state["sim_time_s"]
    current = np.asarray(state["robots"][arm]["joint_pos"][:7])
    for option in options:
        turn = option["posture"]
        waypoints = [turn["approach_q"], turn["grasp_q"]]
        if "via" in option:
            waypoints.insert(0, option["via"])
        reserve = scheduler.empty_path(state, arm, waypoints, job["object_id"], grasp=check_grip)
        if reserve is None:
            continue
        # Forecast arrival relative to the actual executing peer command. The
        # native guard subsequently checks actual motions and any changed timing.
        joints = [current]
        times = [now]
        for target in waypoints[:-1]:
            duration = max(0.4, float(np.max(np.abs(np.asarray(joints[-1]) - target))) / 1.4)
            times.append(times[-1] + duration)
            joints.append(target)
        times.extend((times[-1] + 0.4, times[-1] + 1.2))
        joints.extend((waypoints[-2], waypoints[-1]))
        path = (np.array(times), np.array(joints))
        paths = [path if rid == arm else peer_path for rid in scheduler.safety.arm_ids]
        ok, gap, _ = scheduler.safety.clear(paths, loads)
        if not ok:
            continue
        if check_grip and len(peer_path[0]) > 1:
            # Apply the final retreat reservation only over its own time window.
            peer = job["handoff_peer"]
            at_rest = peer_path[0][-1]
            if at_rest <= times[-1]:
                robots = dict(state["robots"])
                robots[peer] = dict(robots[peer], joint_pos=peer_path[1][-1].tolist())
                robots[arm] = dict(robots[arm], joint_pos=interp(path, [at_rest])[0].tolist())
                remaining = [q for t, q in zip(times, joints) if t > at_rest] or [joints[-1]]
                terminal = scheduler.empty_path(
                    dict(state, robots=robots), arm, remaining, job["object_id"], grasp=True
                )
                if terminal is None:
                    continue
                reserve = min(reserve, terminal)
        if check_grip or "entry_after" in job:
            if check_grip:
                job.setdefault("screened_pickup", option)
            peer = job.get("handoff_peer") or job["entry_peer"]
            grasp = scheduler.parallel_branches[arm].steps[1]["settings"]
            exit_check = loaded_exit(
                scheduler,
                state,
                arm,
                job,
                peer,
                peer_path,
                times[-1],
                turn["grasp_q"],
                grasp["transport_height_m"],
            )
            if exit_check is None:
                continue
            option = dict(option, loaded_exit=exit_check)
        return dict(
            option,
            extra_margin_m=reserve,
            timed_gap_m=gap,
            peer_horizon_s=float(peer_path[0][-1] - now),
        )
    return None


def live_entry(scheduler, state, arm, job, peer):
    motions = scheduler.motions
    safety = scheduler.safety
    peer_path = future(motions[peer], state["robots"][peer], state["sim_time_s"])
    active = scheduler.parallel_branches[peer].active
    if (
        getattr(active, "operation", None) != "place"
        or active.phase != "transfer"
        or peer_path[0][-1] - state["sim_time_s"] <= 0.15
    ):
        return None
    loads = [
        safety.cargo(motions[rid], state["robots"][rid], state["entities"])
        for rid in safety.arm_ids
    ]
    return timed_entry(scheduler, state, arm, job, peer_path, loads)
