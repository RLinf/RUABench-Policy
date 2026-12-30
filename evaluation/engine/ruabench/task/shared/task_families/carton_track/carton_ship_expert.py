"""Expert placement, flap closing and tray-loading paths."""


def far_flap_orientation(api, self, state):
    from ruabench.experts.geometry import multiply

    rotation = state["entities"]["base"]["rotation"]
    yaw = api.atan2(-rotation[1][1], -rotation[0][1])
    return multiply(
        (api.cos(yaw / 2), 0, 0, api.sin(yaw / 2)),
        (api.sin(api.pi / 18), 0, api.cos(api.pi / 18), 0),
    )


def expert_targets(owner, self, selector, state, completed, context):
    if self.task_id != "CARTON-SHIP-01":
        return super(owner, self).expert_targets(selector, state, completed, context)
    if selector == "carton_alignment":
        # Decide before approaching. Once a push starts, finish releasing
        # and retreating even after it reaches the centering threshold.
        if (
            "carton" in completed
            or self.loaded(state)
            or self.expert_condition("carton_centered", state, context, {})
        ):
            return [], True
        return [{"key": "carton"}], True
    if selector == "cargo_pickup_order":
        remaining = [name for name in self.cargo_ids if name not in completed]
        # Pick taller cargo first so descending onto a low item cannot
        # clip a tall neighbour on the pickup table.
        remaining.sort(
            key=lambda name: (
                -float(self.parts[name].parameters["half_size"][2]),
                name,
            )
        )
        return [{"key": name, "object_id": name} for name in remaining], True
    return super(owner, self).expert_targets(selector, state, completed, context)


def expert_step(api, self, step, state):
    standalone = self.task_id == "CARTON-SHIP-01"
    target = step.get("target_query")
    if (
        step.get("skill") == "move"
        and (target == "flap_above" or (standalone and target == "flap_outside"))
        and (self.packing or {}).get("expert_stage_empty_carton", False)
        and self._over_tray(state)
    ):
        # Positioning above or outside an open flap is a noncontact
        # transfer. Allowing contact with every flap lets the palm catch an
        # open lid and tip the carton during descent.
        step = {**step, "contacts": []}
        if step.get("target_query") == "flap_outside" and step.get("target_id") != "south":
            step = {**step, "linear_axis": "z"}
    if (
        step.get("skill") == "move"
        and step.get("target_id") == "south"
        and step.get("target_query") == "flap_above"
        and (self.packing or {}).get("expert_stage_empty_carton", False)
        and self._over_tray(state)
    ):
        from ruabench.core.types import Pose
        from ruabench.experts.geometry import multiply

        base = state["entities"]["base"]
        yaw = api.atan2(-base["rotation"][1][1], -base["rotation"][0][1])
        orientation = self._far_flap_orientation(state)
        current = state["robot"]["hand_quaternion"]
        rotation = multiply(orientation, (current[0], -current[1], -current[2], -current[3]))
        offset = Pose((0, 0, 0), rotation).apply(
            tuple(
                state["robot"]["hand_position"][i] - state["robot"]["finger_mid_position"][i]
                for i in range(3)
            )
        )
        point = list(self.expert_target("flap_contact", state, {}, step))
        point[2] += 0.075 if standalone else 0.06
        point[0] -= 0.05 * api.cos(yaw)
        point[1] -= 0.05 * api.sin(yaw)
        return {
            **step,
            "contacts": [],
            "goal": {
                "position_m": tuple(point[i] + offset[i] for i in range(3)),
                "orientation_wxyz": orientation,
            },
        }
    if (
        step.get("skill") == "move"
        and step.get("target_id") == "south"
        and step.get("target_query")
        in {"flap_outside", "flap_contact", "flap_push", "flap_retreat"}
        and (self.packing or {}).get("expert_stage_empty_carton", False)
        and self._over_tray(state)
    ):
        return {**step, "keep_orientation": True}
    if step.get("skill") == "move" and step.get("target_query") == "carton_align_stage":
        from ruabench.core.types import Pose
        from ruabench.experts.geometry import multiply

        tray = state["entities"]["tray"]
        yaw = api.atan2(tray["rotation"][1][0], tray["rotation"][0][0])
        orientation = multiply((api.cos(yaw / 2), 0, 0, api.sin(yaw / 2)), (0, 1, 0, 0))
        current = state["robot"]["hand_quaternion"]
        rotation = multiply(orientation, (current[0], -current[1], -current[2], -current[3]))
        offset = Pose((0, 0, 0), rotation).apply(
            tuple(
                state["robot"]["hand_position"][i] - state["robot"]["finger_mid_position"][i]
                for i in range(3)
            )
        )
        point = self.expert_target("carton_align_stage", state, {}, step)
        goal = {
            "position_m": tuple(point[i] + offset[i] for i in range(3)),
            "orientation_wxyz": orientation,
        }
        return {**step, "goal": goal}
    if step.get("skill") == "grasp" and step.get("object_id") in self.cargo_ids:
        from ruabench.experts.geometry import multiply

        item = state["entities"][step["object_id"]]
        yaw = api.atan2(item["rotation"][1][0], item["rotation"][0][0])
        current = state["robot"]["hand_quaternion"]
        grasp_adjustment = {}
        if abs(item["rotation"][2][2]) < 0.7:
            # A tilted asset rotates its authored hand anchor too. Rebuild
            # the finger midpoint above the rotated bounds for a top-down grasp.
            entity = next(e for e in self.definitions if e.entity_id == step["object_id"])
            bounds = next(
                (p for p in entity.parameters.get("parts", ()) if p.get("name") == "source_bounds"),
                None,
            )
            if bounds is not None:
                local = bounds["position"]
                centre = [
                    item["position"][i] + sum(item["rotation"][i][j] * local[j] for j in range(3))
                    for i in range(3)
                ]
                anchor = entity.parameters["grasp_local_offset_m"]
                top_clearance = anchor[2] - local[2] - bounds["half_size"][2]
                world_half_height = sum(
                    abs(item["rotation"][2][j]) * bounds["half_size"][j] for j in range(3)
                )
                desired = [centre[0], centre[1], centre[2] + world_half_height + top_clearance]
                grasp_adjustment["world_grasp_offset_m"] = tuple(
                    desired[i] - item["grasp_position"][i] for i in range(3)
                )
                yaw = api.atan2(item["rotation"][1][2], item["rotation"][0][2])
                grasp_adjustment["grasp_stability_requires_upright"] = False
        max_grasp_width = state["robot"].get("gripper_max_width_m", 0.08)
        grasp_fit_margin = 0.004
        pre_grasp_margin = (
            float(self.packing.get("expert_grasp_width_margin_m", 0.016))
            if standalone
            else grasp_fit_margin
        )
        angles = [yaw, yaw + api.pi]
        if standalone and not grasp_adjustment and "half_size" in item:
            hx, hy = item["half_size"][:2]
            if hx < hy:
                # Prefer pinching across the narrower horizontal axis.
                angles = [yaw + api.pi / 2, yaw + 3 * api.pi / 2]
                alt_angles = [yaw, yaw + api.pi]
                narrow_cx = abs(api.cos(yaw))
            else:
                alt_angles = [yaw + api.pi / 2, yaw + 3 * api.pi / 2]
                narrow_cx = abs(api.sin(yaw))
            narrow, wide = min(hx, hy), max(hx, hy)
            narrow_overhangs_belt = (
                "position" in item
                and item["position"][0] + 0.11 * narrow_cx + 0.03 * (1.0 - narrow_cx) > -0.160
            )
            if 2 * wide < max_grasp_width - grasp_fit_margin and (
                wide <= 1.25 * max(narrow, 1e-6) or narrow_overhangs_belt
            ):
                # Both horizontal axes fit the open gripper, and either the
                # item is nearly square or the narrow-axis palm would crowd
                # the conveyor/tray rim; allow belt-parallel alignment.
                angles.extend(alt_angles)
        elif (
            not grasp_adjustment
            and "half_size" in item
            and 2 * max(item["half_size"][:2]) < max_grasp_width - grasp_fit_margin
        ):
            angles.extend((yaw + api.pi / 2, yaw + 3 * api.pi / 2))
        candidates = [
            multiply((api.cos(a / 2), 0, 0, api.sin(a / 2)), (0, 1, 0, 0)) for a in angles
        ]
        orientation = (
            candidates[0]
            if step["object_id"] in self.packing.get("expert_object_yaw_grasp_ids", ())
            else max(candidates, key=lambda q: abs(sum(a * b for a, b in zip(q, current))))
        )
        if len(candidates) == 4 and step["object_id"] not in self.packing.get(
            "expert_object_yaw_grasp_ids", ()
        ):
            from ruabench.core.types import Pose

            # The packing station has a belt along world Y. For
            # small cargo fitting either finger axis, keep the wide palm
            # parallel to that belt instead of overhanging its side rail.
            orientation = min(
                candidates,
                key=lambda q: (
                    round(abs(Pose((0, 0, 0), q).apply((0, 1, 0))[0]), 6),
                    -abs(sum(a * b for a, b in zip(q, current))),
                ),
            )
        wrist_clearance = (
            not grasp_adjustment
            and step["object_id"] not in self.packing.get("expert_object_yaw_grasp_ids", ())
            if standalone
            else len(candidates) == 4
        )
        if wrist_clearance and "position" in item:
            # Near-base wrist clearance depends on the robot/cargo geometry,
            # not on whether the carton is staged before packing.
            from ruabench.core.types import Pose

            robot = self.parts["panda"].position
            radial = tuple(item["position"][i] - robot[i] for i in (0, 1))
            near_base = sum(v * v for v in radial) < 0.34**2
            staged_carton = standalone and self.packing.get("expert_stage_empty_carton", False)
            if near_base:
                axis = Pose((0, 0, 0), orientation).apply((1, 0, 0))
                if sum(axis[i] * radial[i] for i in (0, 1)) > 0:
                    orientation = multiply(orientation, (0, 0, 0, 1))
            if near_base or staged_carton:
                # Complete wrist/elbow reconfiguration above the object, then
                # descend vertically over a short span. A long strict linear
                # descent can fail near joint limits or sweep a finger.
                grasp_adjustment["approach_clearance_m"] = 0.06 if near_base else 0.08
                grasp_adjustment["descent_linear_axis"] = "z"
                if "grasp_position" in item:
                    point = item["grasp_position"]
                    waypoint_z = point[2] + (0.14 if standalone else 0.12)
                    if staged_carton:
                        # Stay above the staged carton's open flaps (~1.14 m)
                        # while returning horizontally to low cargo on the table.
                        waypoint_z = max(waypoint_z, 1.22)
                    grasp_adjustment["pre_grasp_waypoints_m"] = ((point[0], point[1], waypoint_z),)
        if (
            self.packing.get("expert_stage_empty_carton", False)
            and abs(item["rotation"][2][2]) > 0.7
            and item["half_size"][0] > 2 * max(item["half_size"][1:])
        ):
            # A side-lying long can uses the opposite symmetric wrist
            # branch to clear the staged carton's open flap with link 7.
            orientation = candidates[1]
        if "half_size" in item and abs(item["rotation"][2][2]) > 0.7:
            from ruabench.core.types import Pose

            closing_axis = Pose((0, 0, 0), orientation).apply((0, 1, 0))
            object_width = 2 * sum(
                abs(sum(closing_axis[i] * item["rotation"][i][j] for i in range(3)))
                * item["half_size"][j]
                for j in range(3)
            )
            grasp_adjustment["pre_grasp_width_m"] = min(
                max_grasp_width, object_width + pre_grasp_margin
            )
        return {
            **step,
            "settings": {
                **step.get("settings", {}),
                "grasp_orientation_wxyz": orientation,
                # Avoid folding the shoulder at an unnecessarily high pregrasp.
                "approach_clearance_m": 0.12,
                **grasp_adjustment,
                "follow_object_yaw": False,
            },
        }
    if step.get("skill") == "grasp" and step.get("object_id") == "base":
        from ruabench.experts.geometry import multiply

        settings = {**step.get("settings", {})}
        settings["grasp_orientation_wxyz"] = multiply(
            tuple(state["entities"]["north"]["orientation_wxyz"]),
            (0, 0, 2**-0.5, 2**-0.5),
        )
        if (self.packing or {}).get("expert_stage_empty_carton", False):
            # The empty wide carton starts close to the robot base. The
            # original high approach/lift folds the shoulder into itself.
            settings["approach_clearance_m"] = 0.10
            settings["transport_height_m"] = 1.28
            # Parallel jaws admit a half-turn about their approach axis.
            # Use the other wrist branch when staging the wide empty box.
            settings["grasp_orientation_wxyz"] = multiply(
                settings["grasp_orientation_wxyz"], (0, 0, 0, 1)
            )
        return {**step, "settings": settings}
    if step.get("skill") == "place" and step.get("object_id") == "base":
        settings = {**step.get("settings", {})}
        settings["placement_root_height_m"] = 0.0
        settings["use_measured_bottom_offset"] = True
        if (self.packing or {}).get("expert_stage_empty_carton", False):
            settings["transport_height_m"] = 1.28
            return {
                **step,
                "settings": settings,
                "timeout_s": 110,
                "until": {"name": "carton_packing_ready"},
            }
        return {**step, "settings": settings}
    if step.get("skill") == "place" and step.get("object_id") in self.cargo_ids:
        settings = {**step.get("settings", {})}
        base_parameters = self.parts["base"].parameters
        box_height = base_parameters["half_size"][2]
        floor_height = base_parameters["support_height_m"]
        settings["placement_root_height_m"] = (
            box_height - floor_height + self.packing.get("expert_release_clearance_m", 0.08)
        )
        settings["release_on_support"] = False
        settings["stop_on_support"] = False
        settings["placement_entry_clearance_m"] = 0.04
        if (self.packing or {}).get("expert_stage_empty_carton", False):
            # The staged carton is farther from the shoulder. Retreat
            # above its rim without reaching unnecessarily high or turning
            # the wrist while the fingers are still beside the opening.
            settings["transport_height_m"] = (
                self.packing.get("expert_place_transport_height_m", 1.28) if standalone else 1.28
            )
            settings["retreat_height_m"] = (
                self.packing.get("expert_place_retreat_height_m", 1.28) if standalone else 1.28
            )
            settings["retreat_with_release_orientation"] = True
        return {**step, "settings": settings}
    return step


def expert_target(api, owner, self, name, state, context, step):
    if (
        name == "flap_outside"
        and step.get("target_id") == "south"
        and (self.packing or {}).get("expert_stage_empty_carton", False)
        and self._over_tray(state)
    ):
        point = list(self.expert_target("flap_contact", state, context, step))
        if self.task_id != "CARTON-SHIP-01":
            point[2] += 0.045
            return point
        base = state["entities"]["base"]
        yaw = api.atan2(-base["rotation"][1][1], -base["rotation"][0][1])
        # Clear an outward-open south flap (110 deg) from above and well
        # outside before approaching its outer surface.
        point[0] += 0.05 * api.cos(yaw)
        point[1] += 0.05 * api.sin(yaw)
        point[2] += 0.03
        return point
    if name.startswith("carton_align_"):
        base, tray = state["entities"]["base"], state["entities"]["tray"]
        cache = context if context is not None else {}
        if (
            name in {"carton_align_release", "carton_align_retreat"}
            and "carton_centering" not in cache
        ):
            return tuple(state["robot"]["finger_mid_position"])
        points = api.np.asarray([api.RigidPoint(p).position(base) for p in self.corners["base"]])
        local = (points - tray["position"]) @ api.np.asarray(tray["rotation"])
        low, high = local.min(axis=0), local.max(axis=0)
        cx, cy = (low[:2] + high[:2]) / 2
        half = (high[1] - low[1]) / 2
        side = cache.setdefault("carton_centering", {"side": 1 if cy >= 0 else -1})["side"]
        world_low, world_high = points.min(axis=0), points.max(axis=0)
        outer_y = world_high[1] if side > 0 else world_low[1]
        finger = state["robot"]["finger_mid_position"]
        # Keep the palm above the closed flaps; the fingertips push the side.
        if name == "carton_align_stage":
            return [
                float(world_low[0] - 0.150),
                # A 15 cm side clearance put the contact traverse beyond
                # Panda reach at negative-y tray positions. 7 cm still
                # clears the open fingers before moving across the carton.
                float(outer_y + side * 0.070),
                tray["floor_z"] + self.parts["base"].parameters["half_size"][2] + 0.020,
            ]
        if name == "carton_align_contact":
            hand_offset_x = finger[0] - state["robot"]["hand_position"][0]
            return [
                float((world_low[0] + world_high[0]) / 2 + hand_offset_x),
                finger[1],
                finger[2],
            ]
        if name == "carton_align_push":
            desired = api.RigidPoint((float(cx), float(side * (half - 0.020)), 0)).position(tray)[1]
            alignment = cache["carton_centering"]
            x = alignment.setdefault(
                "push_x",
                float(
                    (world_low[0] + world_high[0]) / 2
                    + finger[0]
                    - state["robot"]["hand_position"][0]
                ),
            )
            z = alignment.setdefault("push_z", float(finger[2]))
            return [x, float(desired), z]
        if name == "carton_align_release":
            return [finger[0], float(outer_y + side * 0.090), finger[2]]
        if name == "carton_align_retreat":
            return [float(world_low[0] - 0.150), finger[1], finger[2]]
        raise ValueError(f"unknown carton alignment target: {name}")
    if name == "packing_slot":
        base = state["entities"]["base"]
        slot = self.packing.slots_local_m[step["object_id"]]
        point = api.RigidPoint(tuple(slot)).position(base)
        yaw = self.packing.carton_yaw_rad + self.packing.get("slot_yaw_rad", {}).get(
            step["object_id"], 0
        )
        if self.packing.get("symmetric_placement_yaw", False):
            item = state["entities"][step["object_id"]]
            current = api.atan2(item["rotation"][1][0], item["rotation"][0][0])
            if api.cos(current - yaw) < 0:
                yaw += api.pi
        retreat = {}
        if step["object_id"] in self.packing.get("expert_release_retreat_ids", ()):
            item = state["entities"][step["object_id"]]
            anchor = item["grasp_position"]
            finger = state["robot"]["finger_mid_position"]
            placement_offset = base.get("placement_offset_m", (0, 0))
            retreat["retreat_offset_xy_m"] = tuple(
                finger[i] - point[i] - anchor[i] + item["position"][i] - placement_offset[i]
                for i in range(2)
            )
        return {
            **base,
            **retreat,
            "position": point,
            "floor_z": base["floor_z"],
            "placement_orientation_wxyz": (api.cos(yaw / 2), 0, 0, api.sin(yaw / 2)),
        }

    if name == "carton_grasp_above":
        point = list(state["entities"][step["target_id"]]["grasp_position"])
        point = [point[i] + step["offset_m"][i] for i in range(3)]
        return point
    if self.task_id == "CARTON-SHIP-01" and name in {
        "north_open_above",
        "north_open_inside",
        "north_open_push",
        "north_open_retreat",
    }:
        base = state["entities"]["base"]
        R = base["rotation"]
        hinge = state["entities"]["north"]["position"]
        finger = state["robot"]["finger_mid_position"]
        # Local -y points from north hinge into the carton interior (+world X for carton_yaw=+pi/2).
        inward = (-R[0][1], -R[1][1])
        if name == "north_open_above":
            return [
                hinge[0] + 0.125 * inward[0],
                hinge[1] + 0.125 * inward[1],
                hinge[2] + 0.21,
            ]
        if name == "north_open_inside":
            return [
                hinge[0] + 0.125 * inward[0],
                hinge[1] + 0.125 * inward[1],
                hinge[2] + 0.108,
            ]
        if name == "north_open_push":
            return [
                hinge[0] - 0.05 * inward[0],
                finger[1],
                finger[2],
            ]
        return [finger[0], finger[1], hinge[2] + 0.21]
    if name in {"flap_above", "flap_outside", "flap_contact", "flap_push", "flap_retreat"}:
        target = step["target_id"]
        p = self.parts[target].parameters
        angle, _, _ = self.angles(state)[target]
        if name == "flap_push":
            angle = max(0, angle - self.config.fold.step_rad)
        center = p["parts"][0]["position"]
        length = api.sqrt(sum(v * v for v in center))
        inward = [v / length for v in center]
        axis = p["hinge_axis_local"]
        radial, normal = api._turn(inward, axis, angle), api._turn((0, 0, 1), axis, angle)
        radius = self.config.fold.radius_m
        if (
            target == "south"
            and (self.packing or {}).get("expert_stage_empty_carton", False)
            and self._over_tray(state)
        ):
            radius = self.packing.get("expert_far_flap_radius_m", radius)
        if name in {"flap_above", "flap_outside"}:
            # Approach outside the lid at its height; descending onto an open lid pushes it outward.
            offset = [
                radius * radial[i] - (self.config.fold.approach_m * inward[i] if i < 2 else 0)
                for i in range(3)
            ]
        else:
            offset = [
                radius * radial[i] + self.config.fold.surface_clearance_m * normal[i]
                for i in range(3)
            ]
        R = state["entities"]["base"]["rotation"]
        hinge = state["entities"][target]["position"]
        point = [hinge[i] + sum(R[i][j] * offset[j] for j in range(3)) for i in range(3)]
        point[2] += self.config.fold.finger_offset_m
        if name in {"flap_above", "flap_retreat"}:
            clearance = self.config.fold.retreat_m
            if (self.packing or {}).get("expert_stage_empty_carton", False) and self._over_tray(
                state
            ):
                # The raised carrier moves the far flap near Panda's reach
                # limit. Keep the approach above the flap without the
                # extra height used for the carton on the table.
                clearance = self.packing.get("expert_fold_retreat_m", clearance)
            point[2] += clearance
        if (
            target == "south"
            and (self.packing or {}).get("expert_stage_empty_carton", False)
            and self._over_tray(state)
        ):
            from ruabench.core.types import Pose

            length = self.config.fold.finger_offset_m
            tip = Pose((0, 0, 0), self._far_flap_orientation(state)).apply((0, 0, length))
            point = [point[i] - tip[i] - (length if i == 2 else 0) for i in range(3)]
        return point
    return super(owner, self).expert_target(name, state, context, step)


def expert_condition(api, owner, self, name, state, context, condition):
    if name == "flap_contact_or_closed":
        angle, _, _ = self.angles(state)[condition["target_id"]]
        if abs(angle) < condition.get("max_angle_rad", 0.12):
            return True
        point = self.expert_target("flap_contact", state, context, condition)
        finger = state["robot"]["finger_mid_position"]
        distance_sq = sum((finger[i] - point[i]) ** 2 for i in range(3))
        force = state["entities"][condition["target_id"]].get("contact_force_n") or {}
        return distance_sq < condition.get("tolerance_m", 0.005) ** 2 or (
            distance_sq < 0.025**2 and force.get("robot_n", 0) > 0.1
        )
    if name == "flap_closed":
        angle, _, _ = self.angles(state)[condition["target_id"]]
        # Stop pressing when the angle is reached; check settling after withdrawing.
        return abs(angle) < condition.get("max_angle_rad", self.config.closed_angle_tolerance_rad)
    if self.task_id == "CARTON-SHIP-01" and name == "flap_open":
        angle, _, _ = self.angles(state)[condition["target_id"]]
        return angle >= condition.get("min_angle_rad", 1.90)
    if name == "carton_carry_settled":
        base = state["entities"]["base"]
        # Judge held settling from actual motion over a window: contact
        # solver velocity spikes at 200 Hz can persist despite sub-mm motion.
        # Full mesh containment/contact checks remain mandatory here; final
        # task scoring still uses cargo_inside's original velocity checks.
        history = context.setdefault("carton_carry_window", api.deque())
        if not base.get("grasped", False) or not all(
            self.cargo_inside(n, state, check_velocity=False) for n in self.cargo_ids
        ):
            history.clear()
            return False
        now = state["sim_time_s"]
        positions = api.np.asarray(
            [state["entities"][n]["position"] for n in ("base", *self.cargo_ids)]
        )
        history.append((now, positions, api.np.asarray(base["rotation"])))
        while len(history) > 1 and history[1][0] <= now - 0.5:
            history.popleft()
        if now - history[0][0] < 0.5 - 1e-9:
            return False
        span = api.np.ptp(api.np.asarray([sample[1] for sample in history]), axis=0)
        angular_cos = [(api.np.trace(history[0][2].T @ sample[2]) - 1) / 2 for sample in history]
        return bool(
            api.np.linalg.norm(span, axis=1).max() < 0.005 and min(angular_cos) > api.cos(0.03)
        )
    if name == "carton_centered":
        base, tray = state["entities"]["base"], state["entities"]["tray"]
        points = api.np.asarray([api.RigidPoint(p).position(base) for p in self.corners["base"]])
        local = (points - tray["position"]) @ api.np.asarray(tray["rotation"])
        center_y = (local[:, 1].min() + local[:, 1].max()) / 2
        return abs(center_y) < 0.004
    if name == "carton_packing_ready":
        # Let the belt bring every packing slot inside the high-placement
        # workspace before reaching over the open flaps. This is an expert
        # readiness condition, not a relaxation of task success.
        if not self.expert_condition("carton_stage_on_tray", state, context, condition):
            return False
        base = state["entities"]["base"]
        robot = self.parts["panda"].position
        slots = (
            api.RigidPoint(tuple(self.packing.slots_local_m[n])).position(base)
            for n in self.cargo_ids
        )
        return all(sum((p[i] - robot[i]) ** 2 for i in (0, 1)) <= 0.70**2 for p in slots)
    if name == "carton_stage_on_tray":
        base, tray = state["entities"]["base"], state["entities"]["tray"]
        return (
            min(base["rotation"][2][2], tray["rotation"][2][2]) > 0.98
            and base.get("support_contact_n", {}).get("tray", 0)
            > self.parts["base"].parameters["mass_kg"] * 9.81 * 0.4
            and abs(base["position"][2] - tray["floor_z"]) < 0.006
            and not base.get("grasped", False)
            and (base.get("contact_force_n") or {}).get("robot_n", 0) < 0.05
        )
    if name == "carton_on_tray":
        base, tray = state["entities"]["base"], state["entities"]["tray"]
        return (
            self.packed(state)
            and min(base["rotation"][2][2], tray["rotation"][2][2]) > 0.98
            and base.get("support_contact_n", {}).get("tray", 0) > self.mass_kg * 9.81 * 0.4
            and abs(base["position"][2] - tray["floor_z"]) < 0.006
            and not base.get("grasped", False)
            and (base.get("contact_force_n") or {}).get("robot_n", 0) < 0.05
        )
    if name == "cargo_packed":
        return self.cargo_inside(condition["object_id"], state)
    if name == "all_cargo_packed":
        return self.packed(state)
    if name == "carton_closed":
        return self.closed(state)
    if name == "carton_loaded":
        return self.loaded(state)
    return super(owner, self).expert_condition(name, state, context, condition)
