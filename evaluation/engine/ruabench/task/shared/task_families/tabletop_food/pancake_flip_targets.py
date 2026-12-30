"""Expert target poses and conditions for cooking, flipping and serving."""


def expert_targets(api, owner, self, selector, state, completed, context):
    if selector in {"steak_flattening", "steak_cradling"}:
        from ruabench.env.scene.objects import rotation_matrix

        tool, food = (state["entities"][key] for key in ("spatula", "pancake"))
        if context.get("scoop_insertion_aborted"):
            return [], True
        phase = context.get(selector)
        if phase is None:
            ready = self.scoop_contact_ready(state) or self.recent_scoop_event(
                state, context.get("scoop_contact_event")
            )
            if selector == "steak_cradling":
                ready = ready or context.get("scoop_flattening_complete", False)
            if not ready:
                return [], True
            start = list(tool["orientation_wxyz"])
            end = (
                [1, 0, 0, 0]
                if selector == "steak_flattening"
                else [api.cos(api.pi / 36), 0, -api.sin(api.pi / 36), 0]
            )
            if sum(a * b for a, b in zip(start, end)) < 0:
                end = [-x for x in end]
            angle = 2 * api.acos(min(1, abs(sum(a * b for a, b in zip(start, end)))))
            steps = max(1, api.ceil(angle / (api.pi / 36)))
            plate = next(e for e in self.definitions if e.entity_id == "hotplate")
            blade = next(
                p
                for p in next(e for e in self.definitions if e.entity_id == "spatula").parameters[
                    "parts"
                ]
                if p["name"] == "blade"
            )
            offset = list(blade["position"])
            if selector == "steak_flattening":
                offset = max(self.blade_points(), key=lambda p: (p[0], -abs(p[1])))
            pivot = [
                tool["position"][i] + sum(tool["rotation"][i][j] * offset[j] for j in range(3))
                for i in range(3)
            ]
            end_rotation = rotation_matrix(end)
            end_xy = [
                food["position"][i] - sum(end_rotation[i][j] * offset[j] for j in range(3))
                for i in range(2)
            ]
            floor = (
                state["entities"]["hotplate"]["position"][2] + plate.parameters["support_height_m"]
            )
            targets = []
            for index in range(1, steps + 1):
                alpha = index / steps
                q = [(1 - alpha) * a + alpha * b for a, b in zip(start, end)]
                norm = api.sqrt(sum(x * x for x in q))
                q = [x / norm for x in q]
                rotation = rotation_matrix(q)
                bottom = min(
                    sum(rotation[2][j] * p[j] for j in range(3)) for p in self.blade_points()
                )
                targets.append(
                    {
                        "key": f"{selector}_{index}",
                        "orientation": q,
                        "position": [
                            *(
                                pivot[i] - sum(rotation[i][j] * offset[j] for j in range(3))
                                if selector == "steak_flattening"
                                else (1 - alpha) * tool["position"][i] + alpha * end_xy[i]
                                for i in range(2)
                            ),
                            floor - bottom + self.config.get("scoop_clearance_m", 0),
                        ],
                    }
                )
            phase = context[selector] = {"food": list(food["position"]), "targets": targets}
        if not tool.get("grasped", False) or api.dist(food["position"], phase["food"]) > 0.02:
            context["scoop_insertion_aborted"] = True
            return [], True
        remaining = [item for item in phase["targets"] if item["key"] not in completed]
        if not remaining and selector == "steak_flattening":
            context["scoop_flattening_complete"] = True
            context.pop("scoop_stroke_center", None)
            context.pop("scoop_under_target", None)
        return remaining[:1], not remaining
    if selector == "steak_scooping":
        if self.expert_condition("spatula_lifted", state, context, {}):
            return [], True
        attempts = self.config.get("scoop_max_attempts", 3)
        remaining = [
            {"key": f"scoop_{i}"} for i in range(attempts) if f"scoop_{i}" not in completed
        ]
        return remaining[:1], not remaining
    if selector != "steak_recentering":
        return super(owner, self).expert_targets(selector, state, completed, context)
    offset = api.dist(state["entities"]["pancake"]["position"][:2], self.hotplate_center(state)[:2])
    if (
        not self.flipped
        or "recenter" in completed
        or offset <= self.config.get("recenter_tolerance_m", 0.025)
    ):
        return [], True
    return [{"key": "recenter"}], False


def expert_condition(api, owner, self, name, state, context, condition):
    if name == "rest_safely_lifted":
        return api.safely_lifted(self, state)
    if name == "steak_ready_for_transfer":
        food = state["entities"]["pancake"]
        tool = state["entities"]["spatula"]
        spec = next(e for e in self.definitions if e.entity_id == "pancake")
        return (
            tool.get("grasped", False)
            and not food.get("grasped", False)
            and food.get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
            > 0.5 * spec.parameters["mass_kg"] * 9.81
            and food.get("support_contact_n", {}).get("hotplate", 0) < 0.005
        )
    if name == "serve_x_waypoint_ready":
        # Change transfer direction before the final short X-only segment.
        food, plate = (state["entities"][key] for key in ("pancake", "plate"))
        return abs(food["position"][0] - plate["position"][0]) <= 0.06
    if name == "rim_food_contact":
        # Advance the approach only after the held blade actually touches food.
        if not state["entities"]["spatula"].get("grasped", False):
            return False
        return any(
            any("/Objects/spatula/" in path for path in pair)
            and any(
                "/Objects/pancake/body/" in path or "/Objects/pancake/SimplifiedColliders/" in path
                for path in pair
            )
            for pair in state.get("contact_pairs", ())
        )
    if name == "rim_food_supported":
        food = state["entities"]["pancake"]
        tool = state["entities"]["spatula"]
        spec = next(e for e in self.definitions if e.entity_id == "pancake")
        upward = food.get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
        return (
            tool.get("grasped", False)
            and not food.get("grasped", False)
            and upward > 0.5 * spec.parameters["mass_kg"] * 9.81
        )
    if name == "scoop_contact_started":
        return self.scoop_contact_ready(state) or self.expert_condition(
            "scoop_stroke_done", state, context, condition
        )
    if name == "spatula_majority_stable":
        return self.expert_condition("spatula_supported", state, context, {})
    if name == "spatula_majority_supported":
        return self.expert_condition("spatula_centered", state, context, {})
    if name == "spatula_lifted":
        food, plate = state["entities"]["pancake"], state["entities"]["hotplate"]
        specs = {e.entity_id: e for e in self.definitions}
        floor = plate["position"][2] + specs["hotplate"].parameters["support_height_m"]
        return (
            self.expert_condition("spatula_supported", state, context, {})
            and food["support_contact_n"].get("hotplate", 0) < 0.005
            and food["position"][2] > floor + specs["pancake"].parameters["half_size"][2] + 0.015
        )
    if name == "scoop_stroke_done":
        pan_spec = next(e for e in self.definitions if e.entity_id == "hotplate")
        braced = pan_spec.parameters.get("metadata", {}).get("scoop_braced_pan", False)
        contact_ready = (
            self.scoop_contact_ready(state)
            if braced
            else self.expert_condition("spatula_centered", state, context, {})
        )
        if self.config.get("scoop_deep_insertion", False):
            contact_ready = self.expert_condition("spatula_majority_supported", state, context, {})
        if contact_ready:
            context["scoop_contact_event"] = self.scoop_pose_event(state)
            context["scoop_stop_reason"] = (
                "deep real support; lift without wrist rotation"
                if self.config.get("scoop_deep_insertion", False)
                else "real contact; pivot toward flat support"
            )
            return True
        food = state["entities"]["pancake"]
        moved = api.dist(food["position"][:2], context["scoop_center"][:2])
        spec = next(e for e in self.definitions if e.entity_id == "hotplate")
        braced = spec.parameters.get("metadata", {}).get("scoop_braced_pan", False)
        max_move = 0.06 if braced else self.config.get("scoop_retry_distance_m", 0.004)
        if moved > max_move and not (braced and self.config.get("scoop_deep_insertion", False)):
            context["scoop_stop_reason"] = "food moved; retract and re-localize"
            return True
        specs = {e.entity_id: e for e in self.definitions}
        blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
        edge = self.hotplate_center(state)[0] + self.scoop_boundary_radius(
            specs["hotplate"].parameters
        )
        if (
            state["entities"]["spatula"]["position"][0]
            + self.projected_blade_edge(state["entities"]["spatula"]["rotation"])
            >= edge - 0.002
        ):
            context["scoop_stop_reason"] = "plate boundary; stop pushing"
            return True
        endpoint = context.get("scoop_under_target")
        if (
            not self.config.get("scoop_deep_insertion", False)
            and endpoint is not None
            and api.dist(state["entities"]["spatula"]["position"], endpoint)
            < context.get("scoop_under_tolerance", 0.003)
        ):
            context["scoop_stop_reason"] = "stroke ended without support; re-localize"
            return True
        return False
    if name in {"spatula_supported", "spatula_centered"}:
        food, tool = (state["entities"][key] for key in ("pancake", "spatula"))
        specs = {e.entity_id: e for e in self.definitions}
        blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
        food_half = specs["pancake"].parameters["half_size"]
        weight_n = specs["pancake"].parameters["mass_kg"] * 9.81
        offset = [food["position"][i] - tool["position"][i] for i in range(3)]
        local = [sum(tool["rotation"][j][i] * offset[j] for j in range(3)) for i in range(3)]
        lower = [blade["position"][i] - blade["half_size"][i] + 0.005 for i in (0, 1)] + [0]
        upper = [
            blade["position"][0] + blade["half_size"][0] * 0.5,
            blade["position"][1] + blade["half_size"][1] - 0.005,
            blade["position"][2] + blade["half_size"][2] + food_half[2] + 0.006,
        ]
        return (
            all(lower[i] < local[i] < upper[i] for i in range(3))
            and not food.get("grasped", False)
            and food.get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
            > 0.5 * weight_n
            and (
                name == "spatula_centered"
                or sum((food["velocity"][i] - tool["velocity"][i]) ** 2 for i in range(3))
                < 0.025**2
            )
        )
    if name == "steak_recentered":
        food = state["entities"]["pancake"]
        return (
            self.on_hotplate(state)
            and api.dist(food["position"][:2], self.hotplate_center(state)[:2])
            <= self.config.get("recenter_tolerance_m", 0.025)
            and sum(v * v for v in food["velocity"]) < 0.03**2
        )
    if name == "spatula_cradle_contact":
        if self.single_side:
            return self.utensil_return_ready(state, released=False)
        tool = state["entities"]["spatula"]
        spec = next(e for e in self.definitions if e.entity_id == "spatula")
        orientation = spec.parameters["initial_orientation_wxyz"]
        return (
            sum((tool["position"][i] - self.origins["spatula"][i]) ** 2 for i in (0, 1)) < 0.006**2
            and abs(sum(a * b for a, b in zip(tool["orientation_wxyz"], orientation)))
            > api.cos(0.025 / 2)
            and tool.get("support_contact_force_w", {}).get("tool_pad", (0, 0, 0))[2]
            > 0.5 * spec.parameters["mass_kg"] * 9.81
        )
    if name == "pancake_plate_contact":
        food = state["entities"]["pancake"]
        plate = state["entities"]["plate"]
        weight_n = (
            next(e for e in self.definitions if e.entity_id == "pancake").parameters["mass_kg"]
            * 9.81
        )
        return (
            sum((food["position"][i] - plate["position"][i]) ** 2 for i in (0, 1)) < 0.08**2
            and food.get("support_contact_force_w", {}).get("plate", (0, 0, 0))[2] > 0.5 * weight_n
        )
    if name == "pancake_served":
        food = state["entities"]["pancake"]
        if self.single_side and self.config.get("physical_serving_geometry"):
            return self.physically_served(state)
        return (
            api.supported(state, "pancake", "plate", radius=0.08, height=0.06)
            and food.get("support_contact_n", {}).get("spatula", 0) < 0.005
        )
    if name == "side_cooked":
        return self.cook[condition["face"]] >= self.config.cook_target
    if name == "flipped_on_hotplate":
        pancake = state["entities"]["pancake"]
        return (
            self.flipped
            and pancake["rotation"][2][2] < -0.85
            and self.on_hotplate(state)
            and sum(v * v for v in pancake["velocity"]) < 0.03**2
        )
    return super(owner, self).expert_condition(name, state, context, condition)


def expert_target(api, owner, self, name, state, context, step):
    if name in api._FIXED_TIP_ANGLES_DEG:
        frame = api._fixed_tip_frame(self, state, context)
        offset = api.Pose((0, 0, 0), api._fixed_tip_orientation(name)).apply(frame["toe_local_m"])
        return [frame["anchor_world_m"][i] - offset[i] for i in range(3)]
    if name in api._RELEASE_RETREAT_DISTANCES_M:
        frame = api._release_retreat_frame(state, context)
        distance = api._RELEASE_RETREAT_DISTANCES_M[name]
        return [frame["origin_m"][i] + distance * frame["direction"][i] for i in range(3)]
    if name == "spatula_blade_adjust":
        return list(context["blade_adjust_target"])
    if name == "spatula_serve_diagonal":
        food, tool, plate = (state["entities"][key] for key in ("pancake", "spatula", "plate"))
        delta_y = plate["position"][1] - food["position"][1]
        advance = min(abs(delta_y), abs(step.get("offset_m", (0, 0.10, 0))[1]))
        return context.setdefault(
            "serve_diagonal_target",
            [
                tool["position"][0] + plate["position"][0] - food["position"][0],
                tool["position"][1] + (advance if delta_y >= 0 else -advance),
                tool["position"][2],
            ],
        )
    if name == "spatula_rim_brace":
        tool = state["entities"]["spatula"]
        food = state["entities"]["pancake"]
        specs = {e.entity_id: e for e in self.definitions}
        center = self.hotplate_center(state)
        radius = specs["hotplate"].parameters["support_radius_m"]
        half = specs["pancake"].parameters["half_size"][0]
        advance = max(0.0, center[0] + radius - half - food["position"][0])
        return context.setdefault(
            "rim_brace_target", [tool["position"][0] + advance, *tool["position"][1:]]
        )
    if name.startswith("spatula_rim_turn_"):
        from ruabench.env.scene.objects import rotation_matrix

        tool = state["entities"]["spatula"]
        points = self.blade_points()
        front = max(p[0] for p in points)
        edge = [p for p in points if p[0] >= front - 0.001]
        offset = [sum(p[i] for p in edge) / len(edge) for i in range(3)]
        pan = next(e for e in self.definitions if e.entity_id == "hotplate")
        floor = state["entities"]["hotplate"]["position"][2] + pan.parameters["support_height_m"]
        pivot = context.setdefault(
            "rim_turn_pivot",
            [
                tool["position"][i] + sum(tool["rotation"][i][j] * offset[j] for j in range(3))
                if i < 2
                else floor + 0.015
                for i in range(3)
            ],
        )
        angle = int(name.rsplit("_", 1)[1])
        retreat = 0.10 * max(0.0, min(1.0, (angle - 60) / 105))
        rotation = rotation_matrix(step["orientation_wxyz"])
        return [
            pivot[i]
            - (retreat if i == 0 else 0.0)
            - sum(rotation[i][j] * offset[j] for j in range(3))
            for i in range(3)
        ]
    if name.startswith(("spatula_inverted_push", "spatula_inverted_draw")):
        plan = self.inverted_push_plan(state, context, "inverted_draw" in name)
        stage = name.replace("spatula_inverted_draw_", "").replace("spatula_inverted_push_", "")
        fraction = (
            int(stage.rsplit("_", 1)[1]) / 5
            if stage.startswith("stroke_")
            else (1.0 if stage in {"retreat", "lift"} else 0.0)
        )
        retreat = 0.015 if stage in {"retreat", "lift"} else 0.0
        travel = fraction * (plan["distance"] + 0.003) - retreat
        return [plan["start"][i] - plan["outward"][i] * travel for i in range(2)] + [
            plan["start"][2] + (0.08 if stage in {"hover", "lift"} else 0.0)
        ]
    if name.startswith("spatula_side_push"):
        plan = self.side_push_plan(state, context)
        stage = name.removeprefix("spatula_side_push_")
        fraction = (
            int(stage.rsplit("_", 1)[1]) / 5
            if stage.startswith("stroke_")
            else (1.0 if stage in {"retreat", "lift"} else 0.0)
        )
        retreat = 0.025 if stage in {"retreat", "lift"} else 0.0
        travel = fraction * (plan["distance"] + 0.004) - retreat
        return [plan["start"][i] - plan["outward"][i] * travel for i in range(2)] + [
            plan["start"][2] + (0.10 if stage in {"hover", "lift"} else 0.0)
        ]
    if name == "spatula_safe_lift":
        tool = state["entities"]["spatula"]
        pan = next(e for e in self.definitions if e.entity_id == "hotplate")
        floor = state["entities"]["hotplate"]["position"][2] + pan.parameters["support_height_m"]
        return context.setdefault(
            "safe_lift_target", [*tool["position"][:2], step.get("height_m", floor + 0.12)]
        )
    if name == "spatula_carry_center":
        food, tool = (state["entities"][key] for key in ("pancake", "spatula"))
        center = self.hotplate_center(state)
        return context.setdefault(
            "carry_center_target",
            [
                tool["position"][i] + center[i] - food["position"][i]
                if i < 2
                else tool["position"][2]
                for i in range(3)
            ],
        )
    if name == "spatula_turn":
        from ruabench.env.scene.objects import rotation_matrix

        tool = state["entities"]["spatula"]
        blade = next(
            p
            for p in next(e for e in self.definitions if e.entity_id == "spatula").parameters[
                "parts"
            ]
            if p["name"] == "blade"
        )
        pivot = context.setdefault(
            "flip_blade_pivot",
            [
                tool["position"][i]
                + sum(tool["rotation"][i][j] * blade["position"][j] for j in range(3))
                for i in range(3)
            ],
        )
        rotation = rotation_matrix(step["orientation_wxyz"])
        return [
            pivot[i] - sum(rotation[i][j] * blade["position"][j] for j in range(3))
            for i in range(3)
        ]
    if name == "spatula_retry_clear":
        tool = state["entities"]["spatula"]
        return [*tool["position"][:2], step["height_m"]]
    if name in {
        "spatula_flatten_half",
        "spatula_cradle",
        "spatula_probe_lift",
        "spatula_level_support",
    }:
        from ruabench.env.scene.objects import rotation_matrix

        plate = next(e for e in self.definitions if e.entity_id == "hotplate")
        tool = state["entities"]["spatula"]
        if name in {"spatula_probe_lift", "spatula_level_support"} and self.config.get(
            "scoop_level_lift", False
        ):
            specs = {e.entity_id: e for e in self.definitions}
            blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
            offset = [
                *blade["position"][:2],
                blade["position"][2]
                + blade["half_size"][2]
                + specs["pancake"].parameters["half_size"][2],
            ]
            rotation = rotation_matrix(step["orientation_wxyz"])
            food = state["entities"]["pancake"]["position"]
            leveling = name == "spatula_level_support"
            return context.setdefault(
                "scoop_level_target" if leveling else "scoop_probe_target",
                [
                    food[i]
                    + ((0.0 if leveling else 0.05) if i == 2 else 0)
                    - sum(rotation[i][j] * offset[j] for j in range(3))
                    for i in range(3)
                ],
            )
        if name != "spatula_probe_lift" and plate.parameters.get("metadata", {}).get(
            "scoop_braced_pan", False
        ):
            pivot = context.setdefault(
                "scoop_food_anchor",
                list(state["entities"]["pancake"]["position"]),
            )
            floor = (
                state["entities"]["hotplate"]["position"][2] + plate.parameters["support_height_m"]
            )
            rotation = rotation_matrix(step["orientation_wxyz"])
            blade = next(
                p
                for p in next(e for e in self.definitions if e.entity_id == "spatula").parameters[
                    "parts"
                ]
                if p["name"] == "blade"
            )
            # First flatten beneath the near part of the food, then slide
            # the full blade in with its toe raised above the curved wall.
            offset = list(blade["position"])
            if name == "spatula_flatten_half":
                offset[0] += 0.75 * blade["half_size"][0]
            bottom = min(
                sum(rotation[2][j] * point[j] for j in range(3)) for point in self.blade_points()
            )
            return [
                pivot[i] - sum(rotation[i][j] * offset[j] for j in range(3))
                if i < 2
                else floor - bottom + self.config.get("scoop_clearance_m", 0)
                for i in range(3)
            ]
        return context.setdefault(
            "scoop_probe_target", [*tool["position"][:2], tool["position"][2] + 0.025]
        )
    if name in {"spatula_recenter", "spatula_recenter_seat"}:
        entities = state["entities"]
        offset = context.setdefault(
            "recenter_offset",
            [
                entities["pancake"]["position"][i] - entities["spatula"]["position"][i]
                for i in (0, 1)
            ],
        )
        center = self.hotplate_center(state)
        height = (
            step["height_m"]
            if name == "spatula_recenter"
            else state["entities"]["hotplate"]["position"][2]
            + next(e for e in self.definitions if e.entity_id == "hotplate").parameters[
                "support_height_m"
            ]
            + 0.058
        )
        return [center[0] - offset[0], center[1] - offset[1], height]
    if name == "spatula_pickup":
        anchor = state["entities"]["spatula"]["grasp_position"]
        offset = step.get("offset_m", (0, 0, 0))
        target = [anchor[i] + offset[i] for i in range(3)]
        if "height_m" in step:
            target[2] = step["height_m"]
        return target
    if name == "spatula_withdraw":
        return context.setdefault(
            name,
            [
                state["entities"]["spatula"]["position"][i] + (0.12 if i == 1 else 0)
                for i in range(3)
            ],
        )
    if name == "spatula_rack":
        if self.single_side:
            p = self.utensil_return_reference()["position"]
            offset = step.get("offset_m", (0, 0, 0))
            return [p[0] + offset[0], p[1] + offset[1], step.get("height_m", p[2] + offset[2])]
        return [*self.origins["spatula"][:2], step.get("height_m", self.origins["spatula"][2])]
    if name == "spatula_home":
        return {
            "position": list(self.origins["spatula"]),
            "floor_z": self.origins["spatula"][2] - 0.001,
        }
    if name == "spatula_clear":
        hotplate = state["entities"]["hotplate"]["position"]
        return [hotplate[0] - 0.20, hotplate[1], step["height_m"]]
    if name == "spatula_lift":
        return [*state["entities"]["spatula"]["position"][:2], step["height_m"]]
    if name in {"spatula_serve", "spatula_serve_low", "spatula_flip"}:
        entities = state["entities"]
        serving = name in {"spatula_serve", "spatula_serve_low"}
        offset_key = ("spatula_serve" if serving else name) + "_offset_xy"
        if (
            serving
            and step.get("linear_axis") in {"x", "y"}
            and tuple(step.get("orientation_wxyz", (1, 0, 0, 0))) == (1, 0, 0, 0)
            and entities["pancake"].get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
            > 0.1
        ):
            context[offset_key] = [
                entities["pancake"]["position"][i] - entities["spatula"]["position"][i]
                for i in (0, 1)
            ]
        offset = context.setdefault(
            offset_key,
            [
                entities["pancake"]["position"][i] - entities["spatula"]["position"][i]
                for i in (0, 1)
            ],
        )
        target_id = "plate" if serving else "hotplate"
        target = list(entities[target_id]["position"])
        if name == "spatula_flip":
            hotplate = next(e for e in self.definitions if e.entity_id == "hotplate")
            surface = next(p for p in hotplate.parameters["parts"] if p["name"] == "plate")
            target[:2] = [target[i] + surface["position"][i] for i in (0, 1)]
        shift = step.get("offset_m", [0, 0, 0])
        height = step["height_m"]
        if name == "spatula_serve_low":
            from ruabench.env.scene.objects import rotation_matrix

            rotation = rotation_matrix(step.get("orientation_wxyz", (1, 0, 0, 0)))
            blade_bottom = min(
                sum(rotation[2][j] * point[j] for j in range(3)) for point in self.blade_points()
            )
            height = entities["plate"]["floor_z"] - blade_bottom + shift[2]
        goal = [
            target[0] - offset[0] + shift[0],
            target[1] - offset[1] + shift[1],
            height,
        ]
        if step.get("linear_axis") in {"x", "y"}:
            axis = 0 if step["linear_axis"] == "x" else 1
            current = entities["spatula"]["position"]
            delta = max(-0.06, min(0.06, goal[axis] - current[axis]))
            return [current[i] + delta if i == axis else current[i] for i in range(3)]
        return goal
    if name in {"spatula_entry_axis_x", "spatula_entry_axis_y"} or name.startswith(
        "spatula_entry_axis_y_short_"
    ):
        # Translate above the pan one axis at a time before descending.
        current = state["entities"]["spatula"]["position"]
        desired = self.expert_target(
            "spatula_entry", state, context, {**step, "height_m": current[2]}
        )
        axis = 0 if name.endswith("_x") else 1
        if name.startswith("spatula_entry_axis_y_short_"):
            cache = context.setdefault("entry_short_targets", {})
            if name not in cache:
                delta = max(-0.08, min(0.08, desired[1] - current[1]))
                cache[name] = [current[0], current[1] + delta, current[2]]
            return list(cache[name])
        return [desired[i] if i == axis else current[i] for i in range(3)]
    if name == "spatula_rim_pivot":
        # Keep the measured blade tip fixed when changing its inclination.
        from ruabench.env.scene.objects import rotation_matrix

        tool = state["entities"]["spatula"]
        toe = max(self.blade_points(), key=lambda point: point[0])
        orientation = step.get("orientation_wxyz", (1.0, 0.0, 0.0, 0.0))
        cache = context.setdefault("rim_pivot_targets", {})
        key = repr(tuple(orientation))
        if key not in cache:
            rotation = rotation_matrix(orientation)
            tip = [
                tool["position"][i] + sum(tool["rotation"][i][j] * toe[j] for j in range(3))
                for i in range(3)
            ]
            cache[key] = [tip[i] - sum(rotation[i][j] * toe[j] for j in range(3)) for i in range(3)]
        return list(cache[key])
    if name == "spatula_rim_stage":
        # Keep the blade tip near the food while the handle clears the rim.
        from ruabench.env.scene.objects import rotation_matrix

        food = state["entities"]["pancake"]
        pan = next(e for e in self.definitions if e.entity_id == "hotplate")
        offset = step.get("offset_m", (0.0, 0.0, 0.002))
        orientation = step.get("orientation_wxyz", (1.0, 0.0, 0.0, 0.0))
        rotation = rotation_matrix(orientation)
        toe = max(self.blade_points(), key=lambda point: point[0])
        cache = context.setdefault("rim_stage_targets", {})
        key = repr((tuple(offset), tuple(orientation)))
        if key not in cache:
            edge = self.hotplate_center(state)[0] + self.scoop_boundary_radius(pan.parameters)
            tip_x = min(food["position"][0] + offset[0], edge - 0.005)
            floor = (
                state["entities"]["hotplate"]["position"][2] + pan.parameters["support_height_m"]
            )
            tip = (tip_x, food["position"][1] + offset[1], floor + offset[2])
            cache[key] = [tip[i] - sum(rotation[i][j] * toe[j] for j in range(3)) for i in range(3)]
        return list(cache[key])
    if name in {"spatula_entry", "spatula_under"}:
        if name == "spatula_entry":
            context["scoop_center"] = list(state["entities"]["pancake"]["position"])
            for key in (
                "safe_lift_target",
                "carry_center_target",
                "flip_blade_pivot",
                "serve_diagonal_target",
            ):
                context.pop(key, None)
            context.pop("scoop_probe_target", None)
            context.pop("scoop_level_target", None)
            context.pop("scoop_stroke_center", None)
            context.pop("scoop_under_target", None)
            context.pop("scoop_food_anchor", None)
            context.pop("scoop_contact_event", None)
            context.pop("scoop_centered_event", None)
            context.pop("scoop_majority_event", None)
            for key in (
                "steak_flattening",
                "steak_cradling",
                "scoop_flattening_complete",
                "scoop_insertion_aborted",
            ):
                context.pop(key, None)
        p = list(
            state["entities"]["pancake"]["position"]
            if name == "spatula_entry" or self.config.get("scoop_deep_insertion", False)
            else context.setdefault(
                "scoop_stroke_center", list(state["entities"]["pancake"]["position"])
            )
        )
        offset = (
            self.config.entry_offset_m if name == "spatula_entry" else self.config.scoop_offset_m
        )
        target = [a + b for a, b in zip(p, offset)]
        from ruabench.env.scene.objects import rotation_matrix

        rotation = rotation_matrix(step.get("orientation_wxyz", (1, 0, 0, 0)))
        specs = {e.entity_id: e for e in self.definitions}
        braced = specs["hotplate"].parameters.get("metadata", {}).get("scoop_braced_pan", False)
        if braced:
            if name == "spatula_entry":
                target[0] = (
                    p[0]
                    - specs["pancake"].parameters["half_size"][0]
                    - 0.005
                    - self.projected_blade_edge(rotation)
                )
            else:
                blade = next(
                    x for x in specs["spatula"].parameters["parts"] if x["name"] == "blade"
                )
                offset = [
                    *blade["position"][:2],
                    blade["position"][2]
                    + blade["half_size"][2]
                    + specs["pancake"].parameters["half_size"][2],
                ]
                target[0] = p[0] - sum(rotation[0][j] * offset[j] for j in range(3))
        if name == "spatula_under":
            specs = {e.entity_id: e for e in self.definitions}
            plate = next(
                part for part in specs["hotplate"].parameters["parts"] if part["name"] == "plate"
            )
            blade = next(
                part for part in specs["spatula"].parameters["parts"] if part["name"] == "blade"
            )
            edge = (
                state["entities"]["hotplate"]["position"][0]
                + plate["position"][0]
                + self.scoop_boundary_radius(specs["hotplate"].parameters)
            )
            target[0] = min(target[0], edge - self.projected_blade_edge(rotation) - 0.001)
        if "height_m" in step:
            target[2] = step["height_m"]
        else:
            from itertools import product

            from ruabench.env.scene.objects import rotation_matrix

            specs = {e.entity_id: e for e in self.definitions}
            blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
            rotation = rotation_matrix(step.get("orientation_wxyz", (1, 0, 0, 0)))
            actual = specs["spatula"].parameters.get("metadata", {}).get("scoop_blade_vertices_m")
            points = actual or [
                [blade["position"][j] + signs[j] * blade["half_size"][j] for j in range(3)]
                for signs in product((-1, 1), repeat=3)
            ]
            bottom = min(sum(rotation[2][j] * point[j] for j in range(3)) for point in points)
            surface = (
                state["entities"]["hotplate"]["position"][2]
                + specs["hotplate"].parameters["support_height_m"]
            )
            target[2] = surface - bottom + self.config.get("scoop_clearance_m", 0)
        # Per-pan entry alignment is opt-in; other task layouts keep their targets.
        if name == "spatula_entry" and specs["hotplate"].parameters.get("metadata", {}).get(
            "entry_xy_adjustment", False
        ):
            shift = step.get("offset_m", (0.0, 0.0, 0.0))
            target[0] += shift[0]
            target[1] += shift[1]
        # Optional expert clearance shifts only this entry or insertion target.
        target[2] += step.get("offset_m", (0.0, 0.0, 0.0))[2]
        if name == "spatula_under":
            # Replan short advances so contact can stop the stroke before
            # the food gains the momentum of a single long insertion.
            context["scoop_under_target"] = list(target)
            context["scoop_under_tolerance"] = step.get("tolerance_m", 0.003)
            current = state["entities"]["spatula"]["position"][0]
            advance = api._bounded_number(
                self.config.get("scoop_advance_m", blade["half_size"][0] / 4),
                0,
                0.15,
                "scoop_advance_m must be finite and within (0, 0.15]",
            )
            target[0] = current + max(-advance, min(advance, target[0] - current))
        return target
    return super(owner, self).expert_target(name, state, context, step)
