"""Contact and heat updates, serving geometry and scoring."""


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))) / 2


def clip_convex(subject, boundary):
    result = list(subject)
    for a, b in zip(boundary, boundary[1:] + boundary[:1]):

        def side(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

        clipped = []
        for p, q in zip(result, result[1:] + result[:1]):
            dp, dq = side(p), side(q)
            if dp >= 0:
                clipped.append(p)
            if (dp >= 0) != (dq >= 0):
                u = dp / (dp - dq)
                clipped.append((p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1])))
        result = clipped
        if not result:
            break
    return result


def plate_fraction(api, food, plate, food_outline, plate_outline):
    position, rot = food["position"], food["rotation"]
    target, axes = plate["position"], plate["rotation"]
    projected = []
    for x, y in food_outline:
        delta = [position[i] + rot[i][0] * x + rot[i][1] * y - target[i] for i in range(3)]
        projected.append(tuple(sum(axes[j][i] * delta[j] for j in range(3)) for i in (0, 1)))
    area = api._polygon_area(projected)
    if area <= 1e-12:
        return 0.0
    return min(1.0, api._polygon_area(api._clip_convex(projected, list(plate_outline))) / area)


def steak_on_hotplate(food, hotplate, surface_xy, radius_squared, support_height, half_height):
    if not (
        food.get("support_contact_force_w", {}).get("hotplate", (0, 0, 0))[2] > 0.02
        and abs(food["rotation"][2][2]) > 0.85
    ):
        return False
    offset = [food["position"][i] - hotplate["position"][i] for i in range(3)]
    local = [sum(hotplate["rotation"][j][i] * offset[j] for j in range(3)) for i in range(3)]
    return (
        sum((local[i] - surface_xy[i]) ** 2 for i in (0, 1)) < radius_squared
        and abs(local[2] - support_height - half_height) < 0.005
    )


def step_single_side_cooking(api, config, temperature, cook, contact, dt):
    target = config.hotplate_temperature_c if contact else 25.0
    temperature += (target - temperature) * (1 - api.exp(-dt / config.heating_time_constant_s))
    return temperature, cook + max(temperature - 70, 0) * dt / config.cooking_scale


def food_touches_table(api, state, food_id):
    if "contact_pairs" not in state:
        return None
    return api._food_table_contacts(tuple(map(tuple, state["contact_pairs"])), food_id)


def food_table_contacts(pairs, food_id):
    food = f"/World/Objects/{food_id}"
    tables = ("/World/Workcell/table_slab", "/World/Workcell/TableSupport")
    food_descendant = food + "/"
    table_descendants = tuple(table + "/" for table in tables)
    for pair in pairs:
        if len(pair) != 2:
            continue
        left, right = pair
        if (left == food or left.startswith(food_descendant)) and (
            right in tables or right.startswith(table_descendants)
        ):
            return True
        if (right == food or right.startswith(food_descendant)) and (
            left in tables or left.startswith(table_descendants)
        ):
            return True
    return False


def seat_utensil(api, entities):
    tool, rest = entities["spatula"], entities["tool_pad"]
    seating = rest.parameters.get("metadata", {}).get("utensil_seating")
    if not seating:
        return None
    pose = api.Pose(
        tuple(rest.position), tuple(rest.parameters["initial_orientation_wxyz"])
    ).compose(api.Pose(tuple(seating["position_m"]), tuple(seating["orientation_wxyz"])))
    entities["spatula"] = api.replace(
        tool,
        position=pose.position_m,
        parameters={**tool.parameters, "initial_orientation_wxyz": list(pose.orientation_wxyz)},
    )
    return dict(position_m=list(pose.position_m), orientation_wxyz=list(pose.orientation_wxyz))


def physically_served(api, self, state):
    geometry = self.config.get("physical_serving_geometry")
    if not geometry or api.food_touches_table(state) is not False:
        return False
    food = state["entities"]["pancake"]
    force = food.get("contact_force_n") or {}
    if not (
        food.get("support_contact_n", {}).get("plate", 0) > 0.005
        and food.get("support_contact_n", {}).get("spatula", 0) < 0.005
        and not food.get("grasped", False)
        and max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) < 0.08
        and sum(v * v for v in food["velocity"]) < 0.025**2
    ):
        return False
    plate = state["entities"]["plate"]
    return api.plate_fraction(food, plate, *self.serving_outlines(geometry)) > 0.5


def on_hotplate(api, self, state):
    return api.steak_on_hotplate(
        state["entities"]["pancake"],
        state["entities"]["hotplate"],
        self._hotplate_surface_xy,
        self._hotplate_radius_squared,
        self._hotplate_support_height,
        self._food_half_height,
    )


def update_table_contact(api, self, state):
    dwell = self.config.get("table_contact_dwell_s", 0.10)
    if (
        not isinstance(dwell, (int, float))
        or isinstance(dwell, bool)
        or not api.isfinite(dwell)
        or dwell <= 0
    ):
        raise ValueError("table_contact_dwell_s must be finite and positive")
    now = state["sim_time_s"]
    if api.food_touches_table(state) is True:
        if self.table_contact_since is None:
            self.table_contact_since = now
        duration = max(0.0, now - self.table_contact_since)
        if duration + 1e-9 >= dwell:
            self.table_contact_failed = True
    else:
        self.table_contact_since = None
        duration = 0.0
    self.table_contact_duration_s = duration


def update(api, self, state, dt):
    single_side = self.single_side
    if single_side:
        self._observe_steak_grasp(state)
        self.update_table_contact(state)
        self.update_utensil_home(state)
    pancake = state["entities"]["pancake"]
    support = pancake.get("support_contact_n", {})
    face = 0 if pancake["rotation"][2][2] > 0 else 1
    if support.get("spatula", 0) > 0.01:
        self.last_spatula_s = state["sim_time_s"]
    if face != self.last_face and state["sim_time_s"] - self.last_spatula_s < 1.0:
        self.flipped = True
    self.last_face = face
    contact = self.on_hotplate(state)
    if single_side:
        floor = state["entities"]["hotplate"]["position"][2] + self._hotplate_support_height
        if (
            state["entities"]["spatula"].get("grasped", False)
            and pancake.get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
            > 0.5 * self._food_mass * 9.81
            and support.get("hotplate", 0) < 0.005
            and support.get("plate", 0) < 0.005
            and pancake["position"][2] > floor + self._food_half_height + 0.015
        ):
            self.scooped = True
        # One task-level doneness state drives every visible surface.
        temperature, cook = api.step_single_side_cooking(
            self.config, self.temperatures[0], self.cook[0], contact, dt
        )
        self.temperatures[:] = [temperature, temperature]
        self.cook[:] = [cook, cook]
    else:
        previous = list(self.temperatures)
        for i in range(2):
            target = (
                self.config.hotplate_temperature_c
                if contact and i == face
                else 25.0 + self.config.surface_conduction_fraction * max(previous[1 - i] - 25, 0)
            )
            self.temperatures[i] += (target - self.temperatures[i]) * (
                1 - api.exp(-dt / self.config.heating_time_constant_s)
            )
            self.cook[i] += max(self.temperatures[i] - 70, 0) * dt / self.config.cooking_scale
    appearance = self.steak_visual_model()
    if appearance is not None:
        appearance.step(self.temperatures, dt)
    self.process = {
        "cook": list(self.cook),
        "temperature_c": list(self.temperatures),
        "flipped": self.flipped,
    }
    if single_side:
        self.process = {
            "cook": self.cook[0],
            "temperature_c": self.temperatures[0],
            "cooking_mode": "single_side",
            "scooped": self.scooped,
            "table_contact_s": self.table_contact_duration_s,
            "table_contact_failed": self.table_contact_failed,
        }
    # Continuous vertex materials need smoother visual updates; the thermal
    # integration and all task thresholds still run at the physics rate.
    tick = int(state["sim_time_s"] * (5 if appearance is not None else 2))
    if tick == self.color_step:
        return ()
    self.color_step = tick
    return self.thermal_visuals()


def evaluate(api, self, state):
    if self.single_side:
        return self._evaluate_steak(state)
    food = state["entities"]["pancake"]
    if max(self.cook) > self.config.burn_limit:
        return api.TaskResult(api.TaskStatus.FAILURE, "pancake_burned")
    if food["position"][2] < 0.78:
        return api.TaskResult(api.TaskStatus.FAILURE, "pancake_dropped")
    if food.get("grasped", False):
        return api.TaskResult(api.TaskStatus.FAILURE, "direct_pancake_grasp")
    lo, hi = self.config.cooked_range
    ready = (
        self.flipped
        and all(lo <= v <= hi for v in self.cook)
        and api.supported(state, "pancake", "plate", radius=0.08, height=0.06)
        and api.supported(state, "spatula", "tool_pad", radius=0.09, height=0.10)
    )
    return self.held_success(
        state,
        ready,
        "both_sides_cooked_and_served",
        {"cook0": self.cook[0], "cook1": self.cook[1], "flipped": float(self.flipped)},
    )


def evaluate_steak(api, self, state):
    food = state["entities"]["pancake"]
    self._observe_steak_grasp(state)
    if self.direct_grasp_first_s is not None:
        # Keep precisely the last legal frame, including when grasp and delivery coincide.
        result = api.TaskResult(api.TaskStatus.FAILURE, "direct_pancake_grasp")
    else:
        lo, hi = self.config.cooked_range
        tool = state["entities"]["spatula"]
        self.steak_manipulated |= self.scooped or (
            tool.get("grasped", False)
            and food.get("support_contact_n", {}).get("spatula", 0) > 0.01
        )
        served = (
            self.physically_served(state)
            if self.config.get("physical_serving_geometry")
            else api.supported(state, "pancake", "plate", radius=0.08, height=0.06)
        )
        doneness_in_range = lo <= self.cook[0] <= hi
        returned = self.scooped and self.utensil_return_ready(state, released=True)
        self._legal_steak_checks = {
            "cooked": self.steak_manipulated and doneness_in_range,
            "scooped": self.scooped,
            "served": served,
            "utensil_returned": returned,
        }
        if max(self.cook) > hi:
            result = api.TaskResult(api.TaskStatus.FAILURE, "steak_overcooked")
        elif self.table_contact_failed:
            result = api.TaskResult(api.TaskStatus.FAILURE, "steak_touched_table")
        elif food["position"][2] < 0.78:
            result = api.TaskResult(api.TaskStatus.FAILURE, "pancake_dropped")
        else:
            result = self.held_success(
                state,
                self.scooped and doneness_in_range and served and returned,
                "steak_cooked_and_served",
            )

    score, breakdown = self.calculate_score(self._legal_steak_checks, result.status)
    metrics = {
        "cook": self.cook[0],
        "scooped": float(self.scooped),
        "steak_manipulated": self.steak_manipulated,
        "direct_grasp_seen": self.direct_grasp_first_s is not None,
        **breakdown,
    }
    if self.direct_grasp_first_s is not None:
        metrics.update(
            direct_grasp_first_s=self.direct_grasp_first_s,
            direct_grasp_left_n=self.direct_grasp_left_n,
            direct_grasp_right_n=self.direct_grasp_right_n,
        )
    if result.status != api.TaskStatus.FAILURE:
        error, angle = self.utensil_return_errors(state)
        metrics.update(utensil_position_error_m=error, utensil_angle_error_deg=angle * 180 / api.pi)
    return api.TaskResult(result.status, result.reason, metrics, score)


def calculate_score(api, owner, self, subtasks, status):
    if not self.single_side:
        return super(owner, self).calculate_score(subtasks, status)
    checks = {**subtasks, "native": status == api.TaskStatus.SUCCESS}
    return api.weighted_score(status, self.subtask_weights, checks)


def video_labels(self, state):
    if self.single_side:
        heating = "Heating" if self.on_hotplate(state) else "Off cooker"
        return (
            f"Steak: cook one side, scoop once and serve | {heating} | t={state['sim_time_s']:.1f}s",
            f"Cook: {self.cook[0]:.2f} ({self.temperatures[0]:.0f} C) | Ready: {self.config.cook_target:.2f} | Lifted: {self.scooped}",
            f"Whole-piece colour follows doneness | Spatula seated: {self.utensil_return_ready(state, released=True)}",
        )
    bottom = "A" if self.last_face == 0 else "B"
    top = "B" if self.last_face == 0 else "A"
    heating = f"Bottom {bottom} heating / Top {top}" if self.on_hotplate(state) else "Off cooker"
    labels = (
        f"Steak: cook, flip and serve | {heating} | t={state['sim_time_s']:.1f}s",
        f"A: {self.cook[0]:.2f} ({self.temperatures[0]:.0f} C) | B: {self.cook[1]:.2f} ({self.temperatures[1]:.0f} C) | Ready: {self.config.cook_target:.2f} each | Contact flip: {self.flipped}",
    )
    if self.config.get("scoop_deep_insertion", False):
        return labels + ("Scoop: real support, straight lift, then turn",)
    return labels
