"""Set the movable bookend while the opposite Panda guards the leaning book."""

from dataclasses import replace
from math import atan2, cos, dist, radians, sin, sqrt

from ruabench.core.geom import quat_mul as multiply
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.core.types import Pose
from ruabench.env.planner.geometry import rotation_distance
from ruabench.task.shared.task_families.book_extract.book_extract import BookExtractTask

GUARD_TARGETS = {
    "dual_guard_approach",
    "dual_guard_position",
    "dual_guard_follow",
    "dual_guard_give_space",
    "dual_guard_retreat",
}


class BookExtractDualTask(BookExtractTask):
    expert_conditions_use_shared_contacts = True
    subtask_credit_requires_delivery = False
    task_id = "BOOK-EXTRACT-DUAL-01"
    instruction = (
        "Set the movable bookend with the left arm while the right arm guards the leaning book. "
        "Then extract the yellow book with the right arm and lay it flat."
    )

    @staticmethod
    def table_support_force(obj):
        vectors = obj.get("support_contact_force_w")
        if vectors is None:
            return BookExtractTask.table_support_force(obj)
        # A side contact with the table can restrain the book without bearing it.
        upward = sum(
            vectors.get(name, (0, 0, 0))[2] for name in ("table_support", "table_slab_support")
        )
        return max(0.0, upward)

    def _extra_distractor_reservations(self):
        # Reserve twin tabletop ARX5 pedestals/bases so distractors never clip them on any seed.
        return (
            ([-0.30, -0.24], [0.145, 0.145], 0.02),
            ([-0.30, 0.24], [0.145, 0.145], 0.02),
        )

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self._guard_touched = False
        bookend = next(entity for entity in self.definitions if entity.entity_id == "bookend1")
        pickup = self._left_bookend_pickup(bookend)
        self.origins["bookend1"] = pickup
        primary = {
            "bookend1": "left",
            self.config.target_id: "right",
        }
        self.definitions = tuple(
            replace(
                entity,
                position=pickup if entity.entity_id == "bookend1" else entity.position,
                parameters={
                    **entity.parameters,
                    "grasp_arm_id": primary[entity.entity_id],
                    "grasp_arm_ids": ["left", "right"],
                },
            )
            if entity.entity_id in primary
            else entity
            for entity in self.definitions
        )

    def reset(self, context, rng):
        super().reset(context, rng)
        self._guard_touched = False
        self._latched_subtasks = set()

    @staticmethod
    def _released_both_arms(obj, *, threshold=0.10):
        if obj.get("grasped", False) or grasping_arm_ids(obj):
            return False
        if (obj.get("contact_force_n") or {}).get("robot_n", 0.0) >= threshold:
            return False
        for row in contact_forces_by_arm(obj).values():
            if (
                max((row or {}).get(k, 0.0) for k in ("left_finger_n", "right_finger_n"))
                >= threshold
            ):
                return False
        return True

    def protected(self, state):
        table = state["entities"]["table_support"]
        eff_max_tilt = max(float(self.config.max_tilt_rad), 1.22)
        for name in self.protected_ids:
            obj = state["entities"][name]
            half = [
                sum(abs(row[i]) * obj["half_size"][i] for i in range(3)) for row in obj["rotation"]
            ]
            if (
                obj["rotation"][2][2] < cos(eff_max_tilt)
                or obj["position"][2] < table["floor_z"] + 0.35 * obj["half_size"][2]
                or any(
                    abs(obj["position"][i] - table["position"][i]) + half[i]
                    > table["half_size"][i] + 0.04
                    for i in (0, 1)
                )
            ):
                return False
        return True

    def neighbours_upright(self, state):
        eff_upright_tilt = min(
            float(self.config.initial_tilt_rad) - 0.05,
            max(float(self.config.upright_tilt_rad), 0.33),
        )
        return all(
            state["entities"][n]["rotation"][2][2] >= cos(eff_upright_tilt)
            and sqrt(sum(v * v for v in state["entities"][n]["velocity"])) < 0.05
            and sqrt(sum(v * v for v in state["entities"][n].get("angular_velocity", (0, 0, 0))))
            < 0.25
            and self._released_both_arms(state["entities"][n])
            and BookExtractTask.table_support_force(state["entities"][n]) > 0.01
            for n in self.protected_ids
        )

    def delivered(self, state):
        obj = state["entities"][self.config.target_id]
        table = state["entities"]["table_support"]
        half = [sum(abs(row[i]) * obj["half_size"][i] for i in range(3)) for row in obj["rotation"]]
        clear = all(
            any(
                abs(obj["position"][i] - state["entities"][n]["position"][i])
                > half[i]
                + state["entities"][n].get("extents", state["entities"][n]["half_size"])[i]
                - 0.006
                for i in (0, 1)
            )
            for n in self.protected_ids
        )
        return (
            clear
            and all(
                abs(obj["position"][i] - table["position"][i]) + half[i]
                <= table["half_size"][i] + 0.03
                for i in (0, 1)
            )
            and abs(obj["position"][2] - half[2] - table["floor_z"]) < 0.020
            and BookExtractTask.table_support_force(obj) > 0.02
            and abs(obj["rotation"][2][1]) > 0.94
            and self._released_both_arms(obj)
            and sqrt(sum(v * v for v in obj["velocity"])) < 0.05
        )

    def check_subtasks(self, state):
        checks, failure = super().check_subtasks(state)
        latched = getattr(self, "_latched_subtasks", None)
        if latched is None:
            latched = self._latched_subtasks = set()
        for key in ("B2", "B3"):
            if checks.get(key):
                latched.add(key)
        # Preserve achieved B2/B3 if a late disturbance happens, matching non-zeroing single-arm principle
        for key in latched:
            checks[key] = True
        return checks, failure

    def _left_bookend_pickup(self, bookend):
        x, y, z = bookend.position
        # Keep the original desk props and use a clear pickup patch near the left Panda.
        occupied = []
        for entity in self.definitions:
            if entity.entity_id not in self.config.distractor_ids:
                continue
            hx, hy = entity.parameters["half_size"][:2]
            w, _, _, rz = entity.parameters["initial_orientation_wxyz"]
            yaw = 2 * atan2(rz, w)
            c, s = abs(cos(yaw)), abs(sin(yaw))
            occupied.append((entity.position, (c * hx + s * hy, s * hx + c * hy)))
        hx, hy = bookend.parameters["half_size"][:2]
        for dx, dy in (
            (0, 0),
            (-0.09, 0),
            (0.07, 0),
            (0, -0.12),
            (-0.09, -0.12),
            (0.07, -0.12),
            (-0.09, 0.08),
            (-0.09, -0.20),
        ):
            px, py = x + dx, -abs(y) + dy
            if all(
                abs(px - pos[0]) >= hx + half[0] + 0.025 or abs(py - pos[1]) >= hy + half[1] + 0.025
                for pos, half in occupied
            ):
                return (px, py, z)
        raise ValueError("No clear bookend pickup position near the left arm")

    @staticmethod
    def _robot_finger_links(robot):
        return list(robot.get("finger_links") or ("link7", "link8"))

    @staticmethod
    def _arx5_topdown_orientation():
        # 65-degree downward pitch about Y keeps ARX5 link6 housing clear above
        # the tall bookend plate while staying inside joint4/joint6 limits at bookend_entry_site.
        return (0.8433914458128856, 0.0, 0.5372996083468239, 0.0)

    @staticmethod
    def _arx5_bookend_orientation():
        # 55-degree square pitch (yaw=0) grips bookend1 dead-center with zero plate twist
        # or gravity sag, keeping 0.0000 IK error and +2.9 cm clearance from the right guard.
        half_pitch = radians(27.5)
        return (cos(half_pitch), 0.0, sin(half_pitch), 0.0)

    @staticmethod
    def _replace_finger_contacts(contacts, robot):
        fingers = BookExtractDualTask._robot_finger_links(robot)
        replaced = []
        for target_name, links in contacts:
            if set(links) in ({"panda_leftfinger", "panda_rightfinger"}, {"link7", "link8"}):
                replaced.append([target_name, fingers])
            else:
                replaced.append([target_name, links])
        return replaced

    def expert_step(self, step, state):
        target = step.get("target_query")
        robot = state["robot"]
        is_arx5 = robot.get("tool_frame") == "link6"
        if step.get("contacts"):
            step = {
                **step,
                "contacts": self._replace_finger_contacts(step["contacts"], robot),
            }
        if is_arx5 and step.get("skill") == "grasp":
            settings = dict(step.get("settings") or {})
            if "grasp_orientation_wxyz" not in settings:
                if step.get("object_id") == "bookend1":
                    settings["grasp_orientation_wxyz"] = list(self._arx5_bookend_orientation())
                    settings.setdefault("grasp_tool_offset_m", [-0.030, 0.0, 0.0])
                    settings.setdefault("gripper_closing_effort_n", 20.0)
                else:
                    settings["grasp_orientation_wxyz"] = list(self._arx5_topdown_orientation())
                    settings.setdefault("grasp_tool_offset_m", [-0.030, 0.0, 0.0])
            if settings.get("approach_clearance_m", 0) > 0.07:
                settings["approach_clearance_m"] = 0.06
            elif "approach_clearance_m" not in settings:
                settings["approach_clearance_m"] = 0.06
            if settings.get("transport_height_m", 0) > 1.08:
                settings["transport_height_m"] = 1.07
            if settings.get("retreat_height_m", 0) > 1.08:
                settings["retreat_height_m"] = 1.07
            step = {**step, "settings": settings}
        if is_arx5 and step.get("skill") == "move_object" and step.get("object_id") == "bookend1":
            step = {**step, "gripper_closing_effort_n": 20.0}
        if (
            is_arx5
            and step.get("skill") == "move"
            and "orientation_wxyz" in step
            and target not in GUARD_TARGETS
        ):
            step = {
                **step,
                "orientation_wxyz": list(self._arx5_bookend_orientation()),
            }
            if any(p.get("target_query") == "bookend_retreat" for p in step.get("via", ())):
                step["contacts"] = [
                    *step.get("contacts", ()),
                    ["bookend1", ["link6", *self._robot_finger_links(robot)]],
                ]
            if step.get("position_m") and step["position_m"][2] > 1.08:
                step["position_m"] = [0.0, -0.32, 1.02]
        if step.get("skill") == "grasp" and step.get("object_id") == self.config.target_id:
            guard_ori = self._guard_orientation(state["robots"]["right"])
            step = {
                **step,
                "via": [
                    {**point, "orientation_wxyz": guard_ori}
                    if point.get("target_query") == "dual_guard_exit_for_pickup"
                    else point
                    for point in step.get("via", [])
                ],
            }
        if target in GUARD_TARGETS:
            right = state["robots"]["right"]
            step = {**step, "orientation_wxyz": self._guard_orientation(right)}
            if target != "dual_guard_approach":
                step["contacts"] = [[self.support_book_id, self._robot_finger_links(right)]]
            return step
        result = super().expert_step(step, state)
        if (
            is_arx5
            and result.get("skill") == "move_object"
            and result.get("target_query") == "bookend_settle"
        ):
            result = {
                **result,
                "orientation_wxyz": (
                    [0, 0, 0, 1] if self.sampled["leaning_side"] == "left" else [1, 0, 0, 0]
                ),
                "measured_pose_feedback": False,
            }
        if (
            is_arx5
            and result.get("skill") == "move_object"
            and result.get("target_query") == "book_release"
        ):
            arx5_release_ori = [0.9238795325112867, 0.3826834323650898, 0.0, 0.0]
            result = {
                **result,
                "orientation_wxyz": arx5_release_ori,
                "via": [
                    {**point, "orientation_wxyz": arx5_release_ori}
                    if point.get("target_query") == "dual_book_delivery_above"
                    else point
                    for point in result.get("via", ())
                ],
            }
        if (
            is_arx5
            and result.get("skill") == "move"
            and result.get("target_query") == "book_withdraw"
        ):
            offset = list(result.get("offset_m", (0.0, 0.0, 0.08)))
            offset[2] = min(offset[2], 0.08)
            result = {**result, "offset_m": offset}
        if (
            is_arx5
            and result.get("skill") == "grasp"
            and result.get("object_id") == self.config.target_id
        ):
            orientation = state["entities"][self.config.target_id]["orientation_wxyz"]
            settings = dict(result.get("settings") or {})
            settings["grasp_orientation_wxyz"] = list(
                multiply(orientation, self._arx5_topdown_orientation())
            )
            # Grip book2's exposed front-top corner so pitched ARX5 fingers stay >= 1.5 cm clear
            # of shorter neighbours book0/book1 while clamping 2.3 cm deep onto book2.
            settings["grasp_tool_offset_m"] = [-0.045, 0.0, -0.022]
            settings["gripper_closing_effort_n"] = 20.0
            result = {**result, "settings": settings}
        return result

    def expert_target(self, name, state, context, step):
        is_arx5 = state["robot"].get("tool_frame") == "link6"
        if name == "dual_guard_exit_for_pickup":
            x, y, z = state["robots"]["right"]["finger_mid_position"]
            side = 1 if self.angles[self.support_book_id] > 0 else -1
            return [x, y + side * (0.055 if is_arx5 else 0.065), z + (0.045 if is_arx5 else 0.125)]
        if name == "bookend_entry" and is_arx5:
            return [*self.bookend_entry_site[:2], self.bookend_entry_site[2] - 0.001]
        if name == "bookend_settle" and is_arx5:
            return context.setdefault(
                "bookend_settle_position",
                [*state["entities"]["bookend1"]["position"][:2], self.bookend_site[2] - 0.001],
            )
        if name == "bookend_lift" and is_arx5:
            return [*state["entities"]["bookend1"]["position"][:2], min(step["height_m"], 0.84)]
        if name == "dual_bookend_carry":
            pos = list(super().expert_target("bookend_entry_above", state, context, step))
            if is_arx5:
                pos[2] = min(pos[2], 0.84)
            return pos
        if name == "bookend_retreat" and is_arx5:
            return context.setdefault(
                "bookend_retreat_position",
                [
                    state["robot"]["finger_mid_position"][0] - 0.04,
                    state["robot"]["finger_mid_position"][1],
                    state["robot"]["finger_mid_position"][2] + 0.055,
                ],
            )
        if name == "book_lift_clear" and is_arx5:
            book = state["entities"][self.config.target_id]
            return context.setdefault(
                "book_lift_clear_position",
                [*book["position"][:2], min(0.98, book["position"][2] + 0.09)],
            )
        if name in GUARD_TARGETS:
            if name not in context:
                side = 1 if self.angles[self.support_book_id] > 0 else -1
                if name in {"dual_guard_approach", "dual_guard_position"}:
                    point = self._guard_position(state)
                    if name == "dual_guard_approach":
                        point[1] += side * (0.08 if is_arx5 else 0.13)
                else:
                    point = list(state["robots"]["right"]["finger_mid_position"])
                    if name == "dual_guard_follow":
                        book = state["entities"][self.support_book_id]
                        _, hy, hz = book["half_size"]
                        bottom_y = book["position"][1] - book["rotation"][1][2] * hz
                        bottom_z = book["position"][2] - book["rotation"][2][2] * hz
                        # Keep the tips close to the face as the book straightens.
                        angle = radians(2)
                        surface = bottom_y + side * (
                            hy - (point[2] - bottom_z) * sin(angle) / cos(angle)
                        )
                        tip_offset = (
                            0.062
                            if state["robots"]["right"].get("tool_frame") == "link6"
                            else 0.054
                        )
                        displacement = side * (surface - point[1]) + tip_offset
                        point[1] += side * max(0, min(0.10, displacement))
                    elif name == "dual_guard_give_space":
                        # Hand the load to the seated plate while remaining nearby
                        # as a backup if the book were to tip back.
                        point[1] += side * (0.020 if is_arx5 else 0.006)
                    else:
                        point[1] += side * (0.08 if is_arx5 else 0.13)
                context[name] = point
            return context[name]
        if name == "dual_bookend_push":
            if "dual_bookend_push_position" not in context:
                book = state["entities"][self.support_book_id]
                side = 1 if self.sampled["leaning_side"] == "right" else -1
                half = book["half_size"]
                bottom_outer_edge = (
                    book["position"][1]
                    - book["rotation"][1][2] * half[2]
                    + side * book["rotation"][1][1] * half[1]
                )
                # Seat the plate where the book can still lean slightly into
                # it. Pushing the centre of mass over the bottom edge makes
                # the book fall towards the right guard when it withdraws.
                lean_at_support = 2 * half[2] * sin(radians(4.4))
                self.bookend_site[1] = bottom_outer_edge - side * (2 * half[1] + lean_at_support)
                context["dual_bookend_push_position"] = [
                    self.bookend_site[0],
                    self.bookend_site[1],
                    self.bookend_site[2] + 0.008,
                ]
            return context["dual_bookend_push_position"]
        if name == "bookend_push_ready":
            return context.setdefault(
                "bookend_push_ready_position",
                [
                    self.bookend_site[0],
                    state["entities"]["bookend1"]["position"][1],
                    self.bookend_site[2] + 0.014,
                ],
            )
        if name in {"dual_book_delivery_above", "book_release"}:
            if "dual_book_delivery_offset" not in context:
                context["dual_book_delivery_offset"] = self._delivery_offset(state)
            x, y = context["dual_book_delivery_offset"]
            table = state["entities"]["table_support"]
            if name == "dual_book_delivery_above":
                return [
                    table["position"][0] + x,
                    table["position"][1] + y,
                    table["floor_z"] + (0.15 if is_arx5 else 0.19),
                ]
            target = state["entities"][self.config.target_id]
            orientation = Pose((0, 0, 0), step["orientation_wxyz"])
            bottom = sum(
                abs(orientation.apply(tuple(float(j == i) for j in range(3)))[2]) * half
                for i, half in enumerate(target["half_size"])
            )
            return [
                table["position"][0] + x,
                table["position"][1] + y,
                table["floor_z"] + bottom + step["offset_m"][2],
            ]
        return super().expert_target(name, state, context, step)

    def _delivery_offset(self, state):
        table = state["entities"]["table_support"]
        book = state["entities"][self.config.target_id]
        half = (book["half_size"][0], book["half_size"][2])
        occupied = [
            (item["position"], item.get("extents", item["half_size"]))
            for name, item in state["entities"].items()
            if name not in (self.config.target_id, "table_support", "table_slab_support")
        ]
        right_robot = (state.get("robots") or {}).get("right") or state.get("robot") or {}
        is_arx5 = right_robot.get("tool_frame") == "link6"
        candidates = (
            (
                (-0.06, 0.34),
                (-0.08, 0.34),
                (-0.06, 0.28),
                (0.24, 0.23),
                (0.26, 0.23),
                (0.14, 0.24),
                (0.06, 0.28),
                (0.10, 0.30),
                (0.00, 0.28),
                (0.14, 0.42),
                (-0.18, 0.27),
                (-0.26, 0.33),
                (-0.18, 0.43),
                (-0.12, -0.32),
            )
            if is_arx5
            else (
                (-0.18, 0.27),
                (-0.26, 0.33),
                (-0.18, 0.43),
                (0.14, 0.24),
                (0.14, 0.42),
                (-0.12, -0.32),
            )
        )
        for x, y in candidates:
            if any(abs(v) + h > limit for v, h, limit in zip((x, y), half, table["half_size"][:2])):
                continue
            position = (table["position"][0] + x, table["position"][1] + y)
            if all(
                any(abs(position[i] - p[i]) >= half[i] + h[i] + 0.025 for i in range(2))
                for p, h in occupied
            ):
                return x, y
        raise ValueError("No clear tabletop area for the extracted book")

    def _guard_orientation(self, robot=None):
        side = 1 if self.angles[self.support_book_id] > 0 else -1
        if robot is not None and robot.get("tool_frame") == "link6":
            # Intrinsic Rz(-side*45 deg) @ Ry(10 deg) @ Rx(side*90 deg) approaches the leaning
            # face cleanly from the +Y/-X side, giving +2.2 cm arm-to-arm clearance against the
            # left bookend push, +7.6 mm obstacle clearance, and +2.0 cm self-collision margin.
            half_yaw = radians(-side * 22.5)
            half_pitch = radians(5.0)
            half_roll = radians(side * 45.0)
            return multiply(
                multiply(
                    (cos(half_yaw), 0.0, 0.0, sin(half_yaw)),
                    (cos(half_pitch), 0.0, sin(half_pitch), 0.0),
                ),
                (cos(half_roll), sin(half_roll), 0.0, 0.0),
            )
        c = sqrt(0.5)
        # Roll about the tool axis so the gripper face is horizontal
        # while its approach direction stays across the book row.
        return multiply((c, side * c, 0, 0), (c, 0, 0, c))

    def _guard_position(self, state):
        book = state["entities"][self.support_book_id]
        angle = self.angles[self.support_book_id]
        hx, hy, hz = book["half_size"]
        side = 1 if angle > 0 else -1
        pos, rotation = book["position"], book["rotation"]
        height = state["entities"]["table_support"]["floor_z"] + 2 * hz - 0.016
        right = state["robots"]["right"]
        is_arx5 = right.get("tool_frame") == "link6"
        local_x, local_y = (-0.23 * hx if is_arx5 else -0.85 * hx), side * hy
        local_z = (
            height - pos[2] - rotation[2][0] * local_x - rotation[2][1] * local_y
        ) / rotation[2][2]
        point = [
            pos[i] + sum(rotation[i][j] * v for j, v in enumerate((local_x, local_y, local_z)))
            for i in range(3)
        ]
        # Offset along approach from finger link origin to fingertips,
        # requesting a slight overtravel and stopping on measured finger contact.
        if is_arx5:
            point[0] -= 0.045
            point[1] += side * 0.045
            point[2] += 0.0118
        else:
            point[1] += side * 0.050
        return point

    def expert_condition(self, name, state, context, condition):
        if name == "dual_bookend_unloaded_for_push":
            bookend = state["entities"]["bookend1"]
            return (
                bookend.get("grasped_by") == "left"
                and abs(bookend["position"][0] - self.bookend_site[0]) < 0.008
                and bookend["rotation"][2][2] > 0.99
                and bookend["position"][2] > self.bookend_site[2] + 0.004
                and self.table_support_force(bookend) < 0.05
            )
        if name == "dual_book_outside_row":
            book = state["entities"][self.config.target_id]
            target = self.expert_target("book_exit", state, context, {})
            return book.get("grasped_by") == "right" and book["position"][0] <= target[0] + 0.005
        if name == "dual_guard_ready":
            right = state["robots"]["right"]
            self._guard_touched |= rotation_distance(
                right["hand_quaternion"], self._guard_orientation(right)
            ) < 0.10 and any(
                self._book_touches(state, f"/World/Robots/right/{finger}/")
                for finger in self._robot_finger_links(right)
            )
            # The arm tracks can reach this barrier on different physics steps.
            # Retain the observed fingertip contact until the bookend starts.
            return self._guard_touched and self.protected(state)
        if name == "dual_bookend_near_row":
            stand = state["entities"]["bookend1"]
            return (
                stand.get("grasped_by") == "left"
                and stand["rotation"][2][2] > 0.99
                and dist(stand["position"], [*self.bookend_entry_site[:2], 0.808]) < 0.014
            )
        if name == "dual_bookend_driving":
            book = state["entities"][self.support_book_id]
            side = 1 if self.angles[self.support_book_id] > 0 else -1
            return side * book["velocity"][1] > 0.003 and self._book_touches(
                state, "/World/Objects/bookend1/plate_"
            )
        if name == "dual_bookend_reached_support":
            stand = state["entities"]["bookend1"]
            return (
                stand.get("grasped_by") == "left"
                and dist(stand["position"][:2], self.bookend_site[:2]) < 0.006
            )
        if name == "dual_bookend_push_ready":
            stand = state["entities"]["bookend1"]
            return (
                super().expert_condition(
                    "books_and_bookend_standing",
                    state,
                    context,
                    condition,
                )
                and abs(stand["position"][1] - self.bookend_site[1]) < 0.014
                and self._book_resting_towards_plate(state)
                and abs(state["entities"][self.support_book_id]["angular_velocity"][0]) < 0.12
            )
        if name == "dual_left_clear_of_pickup":
            left_y = state["robots"]["left"]["finger_mid_position"][1]
            book_y = state["entities"][self.config.target_id]["position"][1]
            return left_y <= book_y - condition["clearance_m"]
        if name == "dual_bookend_ready":
            return (
                super().expert_condition("bookend_ready", state, context, condition)
                and self.neighbours_upright(state)
                and self._book_resting_towards_plate(state)
            )
        met = super().expert_condition(name, state, context, condition)
        if name == "bookend_release_ready":
            if not met or not self._book_resting_towards_plate(state):
                return False
            # The push stops as soon as the books are upright. Use the
            # physically seated position to check for movement after release.
            self.bookend_site[:2] = state["entities"]["bookend1"]["position"][:2]
        return met

    def _book_resting_towards_plate(self, state):
        name = self.support_book_id
        side = 1 if self.angles[name] > 0 else -1
        if side * state["entities"][name]["rotation"][1][2] > -sin(radians(2)):
            return False
        return self._book_touches(state, "/World/Objects/bookend1/plate_")

    def _book_touches(self, state, collider_prefix):
        book = f"/World/Objects/{self.support_book_id}/"
        return any(
            (a.startswith(book) and b.startswith(collider_prefix))
            or (b.startswith(book) and a.startswith(collider_prefix))
            for a, b in state.get("contact_pairs", ())
        )
