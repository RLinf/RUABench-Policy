"""Spatula motion paths, recovery and contact-loaded manipulation steps."""


def fixed_tip_orientation(api, name):
    half_angle = api._FIXED_TIP_ANGLES_DEG[name] * api.pi / 360
    return (api.cos(half_angle), 0.0, api.sin(half_angle), 0.0)


def fixed_tip_frame(api, task, state, context):
    key = "spatula_fixed_tip_frame"
    if key not in context:
        tool = state["entities"]["spatula"]
        pose = api.Pose(tuple(tool["position"]), tuple(tool["orientation_wxyz"]))
        toe = tuple(max(task.blade_points(), key=lambda point: point[0]))
        now = state["sim_time_s"]
        context[key] = {
            "toe_local_m": list(toe),
            "anchor_world_m": list(pose.apply(toe)),
            "started_s": now,
            "deadline_s": now + 20.0,
        }
    return context[key]


def release_retreat_frame(api, state, context):
    key = "spatula_release_retreat_frame"
    if key not in context:
        robot = state["robot"]
        origin = tuple(robot["finger_mid_position"])
        hand = tuple(robot["hand_position"])
        if (
            len(origin) != 3
            or len(hand) != 3
            or any(not api.isfinite(value) for value in (*origin, *hand))
        ):
            raise ValueError("release retreat requires finite hand and finger positions")
        delta = tuple(hand[i] - origin[i] for i in range(3))
        length = api.sqrt(sum(value * value for value in delta))
        if not api.isfinite(length) or length < 1e-6:
            raise ValueError("release retreat direction is degenerate")
        orientation = api.Pose((0, 0, 0), tuple(robot["hand_quaternion"])).orientation_wxyz
        context[key] = {
            "origin_m": list(origin),
            "direction": [value / length for value in delta],
            "orientation_wxyz": list(orientation),
            "captured_sim_time_s": state["sim_time_s"],
        }
    return context[key]


def adapt_pickup(api, task, step, state):
    query = step.get("target_query")
    pickup = query == "spatula_pickup" and step.get("skill") == "move"
    grasp = step.get("skill") == "grasp" and step.get("object_id") == "spatula"
    lift = query == "rest_lift_probe"
    if not (pickup or grasp or lift):
        return step
    spec = next(e for e in task.definitions if e.entity_id == "spatula")
    calibration = spec.parameters.get("metadata", {}).get("pickup_calibration")
    if not calibration:
        return step
    tool = state["entities"]["spatula"]
    nominal = calibration["tool_orientation_wxyz"]
    delta = api.multiply(tool["orientation_wxyz"], (nominal[0], *(-v for v in nominal[1:])))
    hand_q = api.multiply(delta, calibration["hand_orientation_wxyz"])
    if (pickup or grasp) and task._pickup_hand_half_turn():
        # Rotate the hand about its own approach axis, consistently for every
        # pickup waypoint and the explicit grasp orientation. Targets remain
        # world finger-midpoint anchors: cartesian_target already converts
        # those to the rotated hand frame, so no extra translation is added.
        hand_q = api.multiply(hand_q, (0, 0, 0, 1))
    data = task._utensil_grasp_state
    chosen = dict(step)
    if pickup:
        chosen["offset_m"] = list(api.Pose((0, 0, 0), delta).apply(step.get("offset_m", (0, 0, 0))))
        chosen["keep_orientation"] = True
        chosen["orientation_wxyz"] = list(hand_q)
    if grasp:
        chosen["settings"] = {**step.get("settings", {}), "grasp_orientation_wxyz": list(hand_q)}
    if pickup or grasp:
        data.update(hand_q=list(hand_q), tool_q=list(tool["orientation_wxyz"]))
    if lift:
        chosen.pop("target_query")
        data["lift_start_z"] = tool["position"][2]
        chosen["position_m"] = [
            *tool["position"][:2],
            step.get("height_m", tool["position"][2] + step.get("offset_m", (0, 0, 0.035))[2]),
        ]
        chosen["orientation_wxyz"] = list(tool["orientation_wxyz"])
        data["lift_threshold_m"] = min(
            0.05, max(0.02, chosen["position_m"][2] - tool["position"][2] - 0.008)
        )
    return chosen


def safely_lifted(task, state):
    tool = state["entities"]["spatula"]
    data = task._utensil_grasp_state
    if "lift_start_z" not in data:
        return False
    force = tool.get("contact_force_n", {})
    support = tool.get("support_contact_force_w", {}).get("tool_pad", (0, 0, 0))[2]
    return (
        tool.get("grasped", False)
        and min(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 0.1
        and tool["position"][2] > data["lift_start_z"] + data["lift_threshold_m"]
        and abs(support) < 0.05
    )


def expert_observe(self, state, context):
    self._expert_context = context
    if self.scoop_contact_ready(state):
        context["scoop_contact_event"] = self.scoop_pose_event(state)
    if self.expert_condition("spatula_centered", state, context, {}):
        context["scoop_centered_event"] = self.scoop_pose_event(state)
    if self.config.get("scoop_deep_insertion", False) and self.expert_condition(
        "spatula_majority_supported", state, context, {}
    ):
        context["scoop_majority_event"] = self.scoop_pose_event(state)


def side_push_plan(self, state, context):
    from math import atan2, cos, hypot, sin

    from ruabench.env.scene.objects import rotation_matrix

    if "side_push_plan" in context:
        return context["side_push_plan"]
    food = state["entities"]["pancake"]
    center = self.hotplate_center(state)
    delta = [food["position"][i] - center[i] for i in range(2)]
    distance = hypot(*delta)
    outward = [x / max(distance, 1e-9) for x in delta]
    tangent = [-outward[1], outward[0]]
    if tangent[0] < 0:
        tangent = [-x for x in tangent]
    yaw = atan2(tangent[1], tangent[0])
    orientation = [cos(yaw / 2), 0, 0, sin(yaw / 2)]
    rotation = rotation_matrix(orientation)
    specs = {e.entity_id: e for e in self.definitions}
    blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
    offset = [sum(rotation[i][j] * blade["position"][j] for j in range(3)) for i in range(3)]
    points = [
        [sum(rotation[i][j] * p[j] for j in range(3)) for i in range(3)]
        for p in self.blade_points()
    ]
    edge = min(sum(outward[i] * (p[i] - offset[i]) for i in range(2)) for p in points)
    food_rotation = food["rotation"]
    radius = sum(
        abs(sum(outward[i] * food_rotation[i][j] for i in range(2)))
        * specs["pancake"].parameters["half_size"][j]
        for j in range(3)
    )
    floor = (
        state["entities"]["hotplate"]["position"][2]
        + specs["hotplate"].parameters["support_height_m"]
    )
    start = [
        food["position"][i] + outward[i] * (radius - edge + 0.004) - offset[i] for i in range(2)
    ]
    start.append(floor + 0.0035 - min(p[2] for p in points))
    plan = dict(start=start, outward=outward, distance=distance, orientation=orientation)
    context["side_push_plan"] = plan
    return plan


def inverted_push_plan(self, state, context, draw):
    from math import atan2, cos, hypot, radians, sin

    from ruabench.env.scene.objects import rotation_matrix

    key = "inverted_draw_plan" if draw else "inverted_push_plan"
    if key in context:
        return context[key]
    food = state["entities"]["pancake"]
    center = self.hotplate_center(state)
    delta = [food["position"][i] - center[i] for i in range(2)]
    distance = hypot(*delta)
    outward = [v / max(distance, 1e-9) for v in delta]
    yaw = atan2(outward[1], outward[0]) if draw else atan2(-outward[1], -outward[0])
    pitch = radians(30)
    # Rz(yaw) Ry(pitch) Rx(pi): the original top face faces downward.
    cy, sy, cp, sp = cos(yaw / 2), sin(yaw / 2), cos(pitch / 2), sin(pitch / 2)
    orientation = [sy * sp, cy * cp, sy * cp, -cy * sp]
    rotation = rotation_matrix(orientation)
    points = [
        [sum(rotation[i][j] * p[j] for j in range(3)) for i in range(3)]
        for p in self.blade_points()
    ]
    specs = {e.entity_id: e for e in self.definitions}
    radius = sum(
        abs(sum(outward[i] * food["rotation"][i][j] for i in range(2)))
        * specs["pancake"].parameters["half_size"][j]
        for j in range(3)
    )
    edge = (max if draw else min)(sum(outward[i] * p[i] for i in range(2)) for p in points)
    floor = (
        state["entities"]["hotplate"]["position"][2]
        + specs["hotplate"].parameters["support_height_m"]
    )
    start = [food["position"][i] + outward[i] * (radius - edge + 0.003) for i in range(2)]
    start.append(floor + 0.003 - min(p[2] for p in points))
    plan = dict(start=start, outward=outward, distance=distance, orientation=orientation)
    context[key] = plan
    return plan


def expert_motion_path(api, self, step, state, context):
    if step.get("target_query") not in api._FIXED_TIP_ANGLES_DEG:
        return None
    frame = api._fixed_tip_frame(self, state, context)
    robot, tool = state["robot"], state["entities"]["spatula"]
    hand = api.Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"]))
    actual_tip = api.Pose(tuple(tool["position"]), tuple(tool["orientation_wxyz"])).apply(
        frame["toe_local_m"]
    )
    return {
        # Re-measure the grip on each submission, while keeping the group anchor fixed.
        "point_in_tool_m": hand.inverse().apply(actual_tip),
        "anchor_world_m": tuple(frame["anchor_world_m"]),
        # Leave 2 mm between planned clearance and the unchanged actual 8 mm guard.
        "tolerance_m": 0.006,
    }


def expert_step(api, owner, self, step, state):
    from ruabench.env.scene.objects import rotation_matrix

    if step.get("target_query") in api._FIXED_TIP_ANGLES_DEG:
        frame = api._fixed_tip_frame(self, state, self._expert_context)
        return {
            **step,
            "orientation_wxyz": list(api._fixed_tip_orientation(step["target_query"])),
            # SkillSequence enforces the remaining shared budget at physics rate.
            "timeout_s": max(0.0, frame["deadline_s"] - state["sim_time_s"]),
        }
    if step.get("target_query") in api._RELEASE_RETREAT_DISTANCES_M:
        frame = api._release_retreat_frame(state, self._expert_context)
        return {**step, "orientation_wxyz": list(frame["orientation_wxyz"])}
    if self.single_side:
        step = api.adapt_pickup(self, step, state)
    query = step.get("target_query", "")
    context = getattr(self, "_expert_context", {})
    near_cooked_limit = self.single_side and self.cook[0] >= self.config.cooked_range[1] - 0.10
    if query == "spatula_serve" and near_cooked_limit:
        # When little cooking margin remains, avoid delaying an already
        # supported transfer; the original placement and score still apply.
        step = {**step, "time_scale": min(step.get("time_scale", 1.5), 1.5)}
    if (
        query == "spatula_rim_stage"
        and not step.get("trajectory_completion_dwell_s")
        and abs(step.get("offset_m", (0, 0, 0))[2] - 0.085) < 1e-6
    ):
        # The later low staging waypoint can repeat the completed entry.
        # Keep the entry's full-trajectory dwell; skip only an already
        # reached duplicate with the original measured pose tolerances.
        tool = state["entities"]["spatula"]
        target = self.expert_target(query, state, context, step)
        desired = step.get("orientation_wxyz", tool["orientation_wxyz"])
        angle = 2 * api.acos(
            min(1.0, abs(sum(a * b for a, b in zip(tool["orientation_wxyz"], desired))))
        )
        if (
            tool.get("grasped", False)
            and api.dist(tool["position"], target) < step.get("tolerance_m", 0.004)
            and angle < step.get("orientation_tolerance_rad", 0.015)
        ):
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
    if query == "spatula_blade_adjust":
        if near_cooked_limit:
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        food, tool = (state["entities"][name] for name in ("pancake", "spatula"))
        support = food.get("support_contact_n", {})
        if (
            not tool.get("grasped", False)
            or max(support.get("hotplate", 0), support.get("spatula", 0)) < 0.005
        ):
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        points = self.blade_points()
        lo, hi = min(p[0] for p in points), max(p[0] for p in points)
        delta = [food["position"][i] - tool["position"][i] for i in range(3)]
        local_x = sum(tool["rotation"][i][0] * delta[i] for i in range(3))
        advance = max(0.0, min(0.025, local_x - (lo + 0.6 * (hi - lo))))
        if advance < 0.002:
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        context["blade_adjust_target"] = [
            tool["position"][i] + (advance * tool["rotation"][i][0] if i < 2 else 0)
            for i in range(3)
        ]
        step = {**step, "orientation_wxyz": list(tool["orientation_wxyz"])}
    if (
        self.single_side
        and self.config.get("physical_serving_geometry")
        and query in {"spatula_serve_low", "spatula_withdraw"}
        and self.physically_served(state)
    ):
        # The food has already landed; do not tilt or sweep the utensil across it.
        return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
    if query.startswith("spatula_entry_axis_y_short_"):
        context = getattr(self, "_expert_context", {})
        target = self.expert_target(query, state, context, step)
        if api.dist(target, state["entities"]["spatula"]["position"]) < 0.003:
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
    if self.single_side and step.get("target_query") == "spatula_rack":
        step = {**step, "orientation_wxyz": self.utensil_return_reference()["orientation_wxyz"]}
    if step.get("target_query", "").startswith(("spatula_inverted_push", "spatula_inverted_draw")):
        plan = self.inverted_push_plan(
            state, self._expert_context, "inverted_draw" in step["target_query"]
        )
        if plan["distance"] <= self.config.get("recenter_tolerance_m", 0.025):
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        return super(owner, self).expert_step(
            {**step, "orientation_wxyz": plan["orientation"]}, state
        )
    if step.get("target_query", "").startswith("spatula_side_push"):
        plan = self.side_push_plan(state, self._expert_context)
        if plan["distance"] <= self.config.get("recenter_tolerance_m", 0.025):
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        return super(owner, self).expert_step(
            {**step, "orientation_wxyz": plan["orientation"]}, state
        )
    plate = next(e for e in self.definitions if e.entity_id == "hotplate")
    braced = plate.parameters.get("metadata", {}).get("scoop_braced_pan", False)
    if step.get("target_query", "").startswith("spatula_rim_turn") and self.expert_condition(
        "flipped_on_hotplate", state, {}, {}
    ):
        return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
    if step.get("target_query") == "spatula_rim_brace":
        return super(owner, self).expert_step(
            {
                **step,
                "orientation_wxyz": list(state["entities"]["spatula"]["orientation_wxyz"]),
            },
            state,
        )
    if step.get("target_query") == "spatula_turn" and self.expert_condition(
        "flipped_on_hotplate", state, {}, {}
    ):
        return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
    if step.get("target_query") in {"spatula_safe_lift", "spatula_carry_center"}:
        # Separate transport from wrist rotation while carrying food.
        step = {
            **step,
            "orientation_wxyz": list(state["entities"]["spatula"]["orientation_wxyz"]),
        }
    if step.get("target_query") == "spatula_under" and getattr(self, "_expert_context", {}).get(
        "scoop_insertion_aborted"
    ):
        return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
    if (
        braced
        and step.get("target_query") in {"spatula_entry", "spatula_retry_clear"}
        and "height_m" in step
    ):
        orientation = (
            state["entities"]["spatula"]["orientation_wxyz"]
            if step["target_query"] == "spatula_retry_clear"
            else step["orientation_wxyz"]
        )
        rotation = rotation_matrix(orientation)
        bottom = min(
            sum(rotation[2][j] * point[j] for j in range(3)) for point in self.blade_points()
        )
        top = state["entities"]["hotplate"]["position"][2] + plate.parameters["half_size"][2]
        clearance = self.config.get("braced_entry_clearance_m", 0.02)
        step = {**step, "height_m": top - bottom + clearance}
    if step.get("target_query") == "spatula_retry_clear":
        tool = state["entities"]["spatula"]
        if tool["position"][2] >= step["height_m"] - 0.01:
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        return {**step, "orientation_wxyz": list(tool["orientation_wxyz"])}
    if step.get("target_query") in {
        "spatula_flatten_half",
        "spatula_cradle",
        "spatula_probe_lift",
        "spatula_level_support",
    }:
        ready = (
            self.scoop_contact_ready(state)
            if braced and step["target_query"] != "spatula_probe_lift"
            else self.expert_condition("spatula_centered", state, {}, {})
        )
        context = getattr(self, "_expert_context", {})
        deep_probe = (
            self.config.get("scoop_deep_insertion", False)
            and step["target_query"] == "spatula_probe_lift"
        )
        grounded_level = step["target_query"] == "spatula_level_support"
        if grounded_level:
            food = state["entities"]["pancake"]
            ready = (
                self.scoop_contact_ready(state)
                and food.get("support_contact_force_w", {}).get("hotplate", (0, 0, 0))[2] > 0.02
            )
            if not ready:
                return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
            actual = state["entities"]["spatula"]["orientation_wxyz"]
            desired = step.get("orientation_wxyz", actual)
            angle = 2 * api.acos(min(1.0, abs(sum(a * b for a, b in zip(actual, desired)))))
            return super(owner, self).expert_step(
                {
                    **step,
                    "orientation_wxyz": desired,
                    "orientation_path_tolerance_rad": angle + 0.10,
                },
                state,
            )
        if deep_probe:
            ready = self.expert_condition("spatula_majority_supported", state, {}, {})
        if context.get("scoop_insertion_aborted"):
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        event_key = (
            "scoop_contact_event"
            if braced and step["target_query"] != "spatula_probe_lift"
            else "scoop_centered_event"
        )
        if deep_probe:
            event_key = "scoop_majority_event"
        ready = ready or self.recent_scoop_event(state, context.pop(event_key, None))
        if not ready:
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        if deep_probe and self.config.get("scoop_level_lift", False):
            actual = state["entities"]["spatula"]["orientation_wxyz"]
            desired = step.get("orientation_wxyz", actual)
            angle = 2 * api.acos(min(1.0, abs(sum(a * b for a, b in zip(actual, desired)))))
            return super(owner, self).expert_step(
                {
                    **step,
                    "orientation_wxyz": desired,
                    "orientation_path_tolerance_rad": angle + 0.10,
                },
                state,
            )
        if step["target_query"] == "spatula_probe_lift" or not braced:
            tool = state["entities"]["spatula"]
            return super(owner, self).expert_step(
                {
                    **step,
                    "orientation_wxyz": list(
                        tool.get("orientation_wxyz", step.get("orientation_wxyz", (1, 0, 0, 0)))
                    ),
                },
                state,
            )
    if (
        step.get("skill") == "move_object"
        and step.get("target_query")
        in {
            "spatula_entry",
            "spatula_under",
            "spatula_flatten_half",
            "spatula_cradle",
            "spatula_probe_lift",
        }
        and not (step.get("target_query") == "spatula_entry" and "height_m" in step)
        and "orientation_wxyz" in step
    ):
        actual = state["entities"]["spatula"].get("orientation_wxyz")
        if actual is not None:
            angle = 2 * api.acos(
                min(1.0, abs(sum(a * b for a, b in zip(actual, step["orientation_wxyz"]))))
            )
            # Bound intentional rotations; nearly straight insertion cannot
            # use a wide wrist reconfiguration to reach a nearby waypoint.
            guard = angle + 0.10
            if guard >= api.pi / 2 and "orientation_path_tolerance_rad" not in step:
                return super(owner, self).expert_step(step, state)
            step = {
                **step,
                "orientation_path_tolerance_rad": min(
                    step.get("orientation_path_tolerance_rad", guard), guard
                ),
            }
    return super(owner, self).expert_step(step, state)


def expert_recover_move_failure(api, self, step, state, feedback, context):
    query = step.get("target_query", "")
    rim_key = repr((query, tuple(step.get("offset_m", ()))))
    if (
        self.single_side
        and query == "spatula_rim_stage"
        and step.get("offset_m", (0, 0, 0))[2] >= 0.10
        and state["entities"]["spatula"].get("grasped", False)
        and "trajectory violates orientation path limit" in (feedback.error or "")
        and rim_key not in context.setdefault("rim_replanned", [])
    ):
        context["rim_replanned"].append(rim_key)
        replacement = dict(step)
        offset = list(step["offset_m"])
        offset[2] = 0.085
        replacement["offset_m"] = offset
        return replacement
    if (
        self.single_side
        and query.startswith("spatula_entry_axis_y_short_")
        and step.get("linear_axis") == "y"
        and state["entities"]["spatula"].get("grasped", False)
        and "collision or motion constraints rejected" in (feedback.error or "")
        and query not in context.setdefault("entry_replanned", [])
    ):
        context["entry_replanned"].append(query)
        replacement = dict(step)
        replacement.pop("linear_axis")
        return replacement
    geometry = self.config.get("physical_serving_geometry")
    if (
        not self.single_side
        or not geometry
        or step.get("target_query") != "spatula_serve_low"
        or context.get("plate_fall_recovery")
        or "trajectory violates unpermitted collision" not in (feedback.error or "")
        or api.food_touches_table(state) is not False
    ):
        return None
    food, plate, tool = (state["entities"][name] for name in ("pancake", "plate", "spatula"))
    if (
        not tool.get("grasped", False)
        or food["position"][2] <= plate["floor_z"]
        or food["velocity"][2] >= -0.02
        or api.plate_fraction(food, plate, *self.serving_outlines(geometry)) <= 0.5
    ):
        return None
    context["plate_fall_recovery"] = {
        "sim_time_s": state["sim_time_s"],
        "rejected_plan": feedback.error,
    }
    return {
        "skill": "wait",
        "condition": {"name": "pancake_served", "dwell_s": 0.2},
        "timeout_s": 3.0,
    }


def expert_motion_issue(api, self, step, state):
    if step.get("target_query") in api._FIXED_TIP_ANGLES_DEG:
        frame = api._fixed_tip_frame(self, state, self._expert_context)
        tool = state["entities"]["spatula"]
        pose = api.Pose(tuple(tool["position"]), tuple(tool["orientation_wxyz"]))
        actual = pose.apply(frame["toe_local_m"])
        error = api.dist(actual, frame["anchor_world_m"])
        if error > 0.008:
            return f"fixed-tip pivot left 8 mm corridor (tip error {error:.6f} m)"
        return None
    if (
        self.single_side
        and self.scooped
        and step.get("target_query") == "spatula_serve"
        and state["entities"]["pancake"].get("support_contact_n", {}).get("hotplate", 0) > 0.005
    ):
        return "steak returned to pan during transfer"
    return None


def expert_motion_issue_dwell_s(api, self, step):
    return 0.05 if step.get("target_query") in api._FIXED_TIP_ANGLES_DEG else 0.1
