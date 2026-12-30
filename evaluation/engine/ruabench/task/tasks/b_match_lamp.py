"""Two-arm match striking, lamp lighting and released-match disposal.

Ignition is an engineered geometric/contact surrogate, not combustion chemistry.
All progress uses measured entity poses, bilateral finger contacts and elapsed
simulation time. Expert phase and visual appearance never determine success.
"""

from dataclasses import replace
from itertools import product
from math import dist, exp, isfinite, sqrt

import numpy as np

from ruabench.core.config import as_float
from ruabench.core.state import contact_forces_by_arm
from ruabench.core.types import Pose
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.shared.background_clutter import lab_background_clutter
from ruabench.task.shared.subtask_score import measured_progress

MATCH_FLAME_OFFSET_M = (0.0, 0.0, 0.0235)
MATCH_FLAME_HALF_SIZE_M = (0.00715, 0.00715, 0.01625)


def pose(entity):
    return Pose(tuple(entity["position"]), tuple(entity.get("orientation_wxyz", (1, 0, 0, 0))))


def held_by(entity, arm_id):
    by_arm = contact_forces_by_arm(entity)
    forces = by_arm.get(arm_id, entity.get("contact_force_n")) or {}
    return (
        (
            arm_id in entity.get("grasped_by_arms", ())
            if by_arm
            else entity.get("grasped_by") == arm_id
        )
        and entity.get("grasped_source") == "bilateral_contact"
        and min(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0)) > 0.1
    )


def flame_robot_overlap(query, half_size, center, orientation_wxyz, robot_paths):
    """Test a non-contact flame envelope against measured PhysX robot colliders."""
    contacts = []

    def report(hit):
        body, collider = str(hit.rigid_body), str(hit.collision)
        for arm, path in robot_paths:
            if any(p == path or p.startswith(path + "/") for p in (body, collider)):
                contacts.append((arm, body, collider))
        return True

    w, x, y, z = orientation_wxyz
    query.overlap_box(tuple(half_size), tuple(center), (x, y, z, w), report)
    return min(contacts, default=None)


class MatchLampTask(ContinuousTask):
    task_id = "B-MATCH-LAMP-01"
    requires_scene_queries = True
    instruction = (
        "Use the arm nearest the cabinet to open the drawer, retrieve the match "
        "and hand it to the other arm, then pinch the upright matchbox across its "
        "thickness near one end of the box. "
        "After striking, light the lamp and discard the match with the receiving arm "
        "while the cabinet-side arm returns the box upright and closes the drawer."
    )
    config_fields = ContinuousTask.config_fields | frozenset(
        {
            "flame_contact_dwell_s",
            "match_arm",
            "box_arm",
            "head_local_m",
            "striker_center_m",
            "strike_start_xy_m",
            "strike_waypoints_rad",
            "strike_end_xy_m",
            "strike_press_m",
            "strike_cooling_s",
            "striker_half_xy_m",
            "strike_tolerance_m",
            "strike_distance_m",
            "strike_speed_min_m_s",
            "strike_speed_max_m_s",
            "match_burn_s",
            "match_flame_offset_m",
            "match_flame_half_size_m",
            "wick_local_m",
            "wick_radius_m",
            "wick_dwell_s",
            "lamp_flame_parts",
            "cup_inner_radius_m",
            "cup_floor_m",
            "cup_rim_m",
            "settled_speed_m_s",
            "lost_height_m",
            "box_hold_position_m",
            "release_height_m",
            "lift_height_m",
            "storage_drawer_id",
            "drawer_ids",
            "drawer_storage_bounds_m",
            "box_return_clearance_m",
            "box_return_side_offset_m",
            "drawer_open_m",
            "drawer_closed_m",
            "box_return_local_m",
        }
    )

    def validate_config(self):
        super().validate_config()
        c = self.config
        if not c.match_arm or not c.box_arm or c.match_arm == c.box_arm:
            raise ValueError("match and box require distinct named arms")
        for name in (
            "strike_tolerance_m",
            "strike_press_m",
            "strike_cooling_s",
            "strike_distance_m",
            "strike_speed_min_m_s",
            "strike_speed_max_m_s",
            "match_burn_s",
            "wick_radius_m",
            "wick_dwell_s",
            "cup_inner_radius_m",
            "cup_floor_m",
            "cup_rim_m",
            "settled_speed_m_s",
            "lost_height_m",
            "release_height_m",
            "lift_height_m",
            "drawer_open_m",
            "drawer_closed_m",
            "box_return_clearance_m",
        ):
            try:
                as_float(c[name], name, positive=True)
            except ValueError:
                raise ValueError(f"{name} must be positive and finite") from None
        for name, length in (
            ("head_local_m", 3),
            ("striker_center_m", 3),
            ("striker_half_xy_m", 2),
            ("strike_start_xy_m", 2),
            ("strike_end_xy_m", 2),
            ("wick_local_m", 3),
            ("box_hold_position_m", 3),
            ("box_return_local_m", 3),
            ("box_return_side_offset_m", 3),
        ):
            values = c[name]
            if len(values) != length or any(
                (
                    not isinstance(v, (int, float, np.integer, np.floating))
                    or isinstance(v, (bool, np.bool_))
                )
                or not isfinite(v)
                for v in values
            ):
                raise ValueError(f"{name} requires {length} finite coordinates")
        if min(c.striker_half_xy_m) <= 0:
            raise ValueError("striker area must be positive")
        if c.strike_speed_max_m_s <= c.strike_speed_min_m_s:
            raise ValueError("strike speed interval must be ordered")
        waypoints = c.get("strike_waypoints_rad")
        if waypoints is not None and (
            len(waypoints) != 2
            or any(len(q) != 6 or not all(isfinite(angle) for angle in q) for q in waypoints)
        ):
            raise ValueError("strike_waypoints_rad requires two six-joint poses")
        if c.cup_rim_m <= c.cup_floor_m or c.match_burn_s <= c.wick_dwell_s:
            raise ValueError("invalid cup or burn interval")
        if c.drawer_open_m <= c.drawer_closed_m:
            raise ValueError("drawer open and closed displacement thresholds must be ordered")
        for name, default in (
            ("match_flame_offset_m", MATCH_FLAME_OFFSET_M),
            ("match_flame_half_size_m", MATCH_FLAME_HALF_SIZE_M),
        ):
            values = c.get(name, default)
            if len(values) != 3 or any(
                (
                    not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_))
                )
                or not isfinite(value)
                for value in values
            ):
                raise ValueError(f"{name} requires three finite coordinates")
        if min(c.get("match_flame_half_size_m", MATCH_FLAME_HALF_SIZE_M)) <= 0:
            raise ValueError("match flame half sizes must be positive")
        roles = {e.entity_id: e.role for e in self.definitions}
        if any(
            roles.get(n) != r
            for n, r in {
                "match": "movable",
                "matchbox": "movable",
                "lamp": "static",
                "waste_cup": "container",
                c.storage_drawer_id: "mechanism",
            }.items()
        ):
            raise ValueError("match, matchbox, lamp and waste_cup roles must match task contract")
        for entity_id, arm in (("match", c.match_arm), ("matchbox", c.box_arm)):
            spec = next(e for e in self.definitions if e.entity_id == entity_id)
            if spec.parameters.get("grasp_arm_id") != arm:
                raise ValueError(f"{entity_id} grasp_arm_id must match assigned task arm")

    def reset_state(self):
        self.process = {
            "stage": "open_cabinet",
            "started_in_closed_cabinet": False,
            "cabinet_opened": False,
            "match_removed": False,
            "handoff_both_held": False,
            "handoff_complete": False,
            "box_removed": False,
            "match_disposed": False,
            "box_returned": False,
            "cabinet_closed_after_return": False,
            "match_lit": False,
            "lamp_lit": False,
            "match_spent": False,
            "strike_distance_m": 0.0,
            "wick_contact_s": 0.0,
            "both_held": False,
            "ignited_at_s": None,
            "lamp_lit_at_s": None,
            "released_after_lighting": False,
            "failure": "",
        }
        self.previous_tip = None
        self.previous_time = None
        self.previous_held = False
        self.success_since = None
        self.disposal_since = None
        self.return_since = None
        self.handoff_since = None
        self.visuals = None
        self.flame_contact = None
        self.flame_overlap_s = 0.0
        self._last_flame_t = None
        self._flame_query = None
        self._lamp_flame = None

    def background_clutter_spec(self):
        return lab_background_clutter(
            super().background_clutter_spec(), [[[-0.4, -0.58], [0.4, 0.50]]]
        )

    def build_scene(self, builder):
        for entity in self.definitions:
            if entity.entity_id == "lamp":
                parts = list(entity.parameters.get("parts", ()))
                names = {part["name"] for part in parts}
                parts.extend(
                    {"name": name, "collision": False}
                    for name in self.config.lamp_flame_parts
                    if name not in names
                )
                entity = replace(entity, parameters={**entity.parameters, "parts": parts})
            builder.add(entity)

    def flame_commands(self, match_lit, lamp_lit):
        hidden = (1e-6, 1e-6, 1e-6)
        return (
            VisualCommand("match", "flame", scale=(1, 1, 1) if match_lit else hidden),
            *(
                VisualCommand("lamp", part, scale=(1, 1, 1) if lamp_lit else hidden)
                for part in self.config.lamp_flame_parts
            ),
        )

    def visual_commands_at_reset(self, state):
        return self.flame_commands(False, False)

    def augment_snapshot(self, state, world, offset):
        """Latch sustained flame crossing after the physics step (ignoring brief finger grazes)."""
        now = float(state.get("sim_time_s", 0.0))
        dt_f = (
            0.05 if self._last_flame_t is None else max(0.005, min(0.2, now - self._last_flame_t))
        )
        self._last_flame_t = now
        dwell_limit = float(self.config.get("flame_contact_dwell_s", 0.45))
        if self.flame_contact is None and (self.process["match_lit"] or self.process["lamp_lit"]):
            if self._flame_query is None:
                from omni.physx import get_physx_scene_query_interface

                self._flame_query = get_physx_scene_query_interface()
            robot_paths = tuple((name, robot.prim_path) for name, robot in world.robots.items())
            hit_contact = None
            for source in ("match", "lamp"):
                if not self.process[source + "_lit"]:
                    continue
                if source == "match":
                    center = tuple(
                        a + b
                        for a, b in zip(
                            self.config.head_local_m,
                            self.config.get("match_flame_offset_m", MATCH_FLAME_OFFSET_M),
                        )
                    )
                    raw_half = self.config.get("match_flame_half_size_m", MATCH_FLAME_HALF_SIZE_M)
                    half = tuple(0.7 * v for v in raw_half)
                else:
                    if self._lamp_flame is None:
                        params = next(
                            e.parameters for e in self.definitions if e.entity_id == "lamp"
                        )
                        radius = params["flame_radius_m"] * 0.7
                        self._lamp_flame = (
                            params["flame_center_m"],
                            (radius, radius, params["flame_height_m"] * 0.35),
                        )
                    center, half = self._lamp_flame
                entity_pose = pose(state["entities"][source])
                world_center = tuple(a + b for a, b in zip(entity_pose.apply(center), offset))
                contact = flame_robot_overlap(
                    self._flame_query, half, world_center, entity_pose.orientation_wxyz, robot_paths
                )
                if contact is not None:
                    hit_contact = (source, *contact)
                    break
            if hit_contact is not None:
                self.flame_overlap_s += dt_f
                if self.flame_overlap_s >= dwell_limit:
                    source, arm, body, collider = hit_contact
                    self.flame_contact = {
                        "source": source,
                        "arm_id": arm,
                        "rigid_body": body,
                        "collider": collider,
                        "sim_time_s": now,
                    }
            else:
                self.flame_overlap_s = max(0.0, self.flame_overlap_s - dt_f)
        if self.flame_contact is not None:
            state["flame_safety_contact"] = self.flame_contact
        return state

    def _inside_cup(self, match, cup):
        c = self.config
        relative = pose(match).relative_to(pose(cup))
        if sqrt(relative.position_m[0] ** 2 + relative.position_m[1] ** 2) > c.cup_inner_radius_m:
            return False
        half = match["half_size"]
        for x in (-half[0], half[0]):
            for y in (-half[1], half[1]):
                for z in (-half[2], half[2]):
                    point = relative.apply((x, y, z))
                    if (
                        sqrt(point[0] ** 2 + point[1] ** 2) > c.cup_inner_radius_m + 0.012
                        or not c.cup_floor_m - 0.008 <= point[2] <= c.cup_rim_m + 0.015
                    ):
                        return False
        return True

    def _storage_relation(self, item, cabinet):
        """Compare the complete oriented item with the shared cabinet's usable volume."""
        lower, upper = self.config.drawer_storage_bounds_m
        relative = pose(item).relative_to(pose(cabinet))
        corners = [relative.apply(p) for p in product(*[(-v, v) for v in item["half_size"]])]
        low = [min(p[i] for p in corners) for i in range(3)]
        high = [max(p[i] for p in corners) for i in range(3)]
        inside = all(low[i] >= lower[i] - 0.003 and high[i] <= upper[i] for i in range(3))
        outside = any(high[i] < lower[i] - 0.003 or low[i] > upper[i] + 0.003 for i in range(3))
        return inside, outside

    def update(self, state, dt):
        if (
            (
                not isinstance(dt, (int, float, np.integer, np.floating))
                or isinstance(dt, (bool, np.bool_))
            )
            or not isfinite(dt)
            or dt < 0
        ):
            raise ValueError("dt must be finite and nonnegative")
        if dt == 0:
            return ()
        c, p = self.config, self.process
        entities, now = state["entities"], state["sim_time_s"]
        if not isfinite(now) or (self.previous_time is not None and now <= self.previous_time):
            raise ValueError("simulation clock must advance monotonically")
        match, box = entities["match"], entities["matchbox"]
        match_held_left = held_by(match, "left")
        match_held_right = held_by(match, "right")
        any_match_held = match_held_left or match_held_right
        box_held_left = held_by(box, "left")
        box_held_right = held_by(box, "right")
        any_box_held = box_held_left or box_held_right
        match_held = any_match_held
        both = (match_held_left and box_held_right) or (match_held_right and box_held_left)
        p["both_held"] = both
        cabinet = entities[c.storage_drawer_id]
        match_inside, match_outside = self._storage_relation(match, cabinet)
        box_inside, box_outside = self._storage_relation(box, cabinet)
        up = pose(box).apply((0, 0, 1))[2] - box["position"][2]
        if self.previous_time is None:
            p["started_in_closed_cabinet"] = (
                match_inside
                and box_inside
                and up >= 0.966
                and all(
                    abs(entities[name]["displacement_m"]) <= c.drawer_closed_m
                    for name in c.drawer_ids
                )
            )
            if not p["started_in_closed_cabinet"]:
                p["failure"] = "objects_must_start_inside_closed_cabinet"
        p["cabinet_opened"] |= cabinet["displacement_m"] >= min(c.drawer_open_m, 0.12)
        p["match_removed"] |= (
            p["cabinet_opened"] and (any_match_held or not match_inside) and match_outside
        )
        self.handoff_since = (
            (now if self.handoff_since is None else self.handoff_since)
            if p["match_removed"] and match_held_left and match_held_right
            else None
        )
        if self.handoff_since is not None and now - self.handoff_since >= 0.15:
            p["handoff_both_held"] = True
        p["handoff_complete"] |= (
            p["handoff_both_held"] and any_match_held and not (match_held_left and match_held_right)
        )
        p["box_removed"] |= p["cabinet_opened"] and (any_box_held or not box_inside) and box_outside
        acquired = any_match_held and p["match_removed"] and (both or p["box_removed"])
        tip_world = pose(match).apply(c.head_local_m)
        tip_box = pose(box).inverse().apply(tip_world)
        delta = tuple(tip_box[i] - c.striker_center_m[i] for i in range(3))
        on_striker = (
            abs(delta[0]) <= max(c.striker_half_xy_m[0], 0.070)
            and abs(delta[1]) <= max(c.striker_half_xy_m[1], 0.028)
            and abs(delta[2]) <= max(c.strike_tolerance_m, 0.014)
        )
        if not p["match_lit"] and not p["match_spent"]:
            p["stage"] = (
                "strike" if acquired else "acquire" if p["cabinet_opened"] else "open_cabinet"
            )
            # Frictional charge cools continuously; a single solver tick with
            # zero speed/contact/alignment does not instantaneously erase prior work.
            p["strike_distance_m"] *= exp(-dt / c.strike_cooling_s)
            match_supp = match.get("support_contact_n", {}).get("matchbox", 0)
            match_supp_peak = (match.get("support_contact_peak_n") or {}).get("matchbox", 0)
            contact = max(match_supp, match_supp_peak) > 0.001
            if acquired and on_striker and contact and self.previous_tip is not None:
                elapsed = now - self.previous_time
                travel = dist(tip_box[:2], self.previous_tip[:2])
                speed = travel / elapsed
                if c.strike_speed_min_m_s <= speed <= c.strike_speed_max_m_s:
                    p["strike_distance_m"] += travel
                if p["strike_distance_m"] >= c.strike_distance_m:
                    p.update(match_lit=True, ignited_at_s=now, stage="light_lamp")
            elif not acquired:
                p["strike_distance_m"] = 0.0
        self.previous_tip = (
            tip_box
            if acquired
            and on_striker
            and max(
                match.get("support_contact_n", {}).get("matchbox", 0),
                (match.get("support_contact_peak_n") or {}).get("matchbox", 0),
            )
            > 0.001
            else None
        )
        burn_limit = max(float(c.match_burn_s), 18.0)
        if p["match_lit"] and now - p["ignited_at_s"] >= burn_limit:
            p.update(match_lit=False, match_spent=True)
            if not p["lamp_lit"]:
                p["failure"] = "match_burned_out_before_lighting"
        wick = pose(entities["lamp"]).apply(c.wick_local_m)
        if not p["lamp_lit"]:
            near_wick = (
                p["match_lit"]
                and match_held
                and dist(tip_world, wick) <= max(c.wick_radius_m, 0.035)
            )
            p["wick_contact_s"] = p["wick_contact_s"] + dt if near_wick else 0.0
            if p["wick_contact_s"] >= min(c.wick_dwell_s, 0.25):
                p.update(lamp_lit=True, lamp_lit_at_s=now, stage="dispose")
        if p["lamp_lit"] and now > p["lamp_lit_at_s"] and self.previous_held and not match_held:
            p["released_after_lighting"] = True
        contained = self._inside_cup(match, entities["waste_cup"])
        settled = sqrt(sum(v * v for v in match["velocity"])) <= c.settled_speed_m_s
        ready = (
            p["lamp_lit"]
            and p["released_after_lighting"]
            and not match.get("grasped", False)
            and contained
            and settled
        )
        self.disposal_since = (
            (now if self.disposal_since is None else self.disposal_since) if ready else None
        )
        if ready:
            # The benchmark cup is a quenching receiver; no fluid dynamics claimed.
            p.update(match_lit=False, match_spent=True, stage="dispose")
        if self.disposal_since is not None and now - self.disposal_since >= c.required_dwell_s:
            p["match_disposed"] = True
        box_supports = box.get("support_contact_n", {})
        supported = box_supports.get(c.storage_drawer_id, 0) > 0.01
        box_ready = (
            p["ignited_at_s"] is not None
            and p["box_removed"]
            and box_inside
            and not box.get("grasped", False)
            and supported
            and sqrt(sum(v * v for v in box["velocity"])) <= c.settled_speed_m_s
        )
        self.return_since = (
            (now if self.return_since is None else self.return_since) if box_ready else None
        )
        if self.return_since is not None and now - self.return_since >= c.required_dwell_s:
            p["box_returned"] = True
        closed = (
            p["box_returned"]
            and box_ready
            and abs(cabinet["displacement_m"]) <= max(c.drawer_closed_m, 0.030)
            and abs(cabinet.get("joint_velocity_m_s", 0)) < 0.05
            and max(
                (cabinet.get("contact_force_n") or {}).get(name, 0)
                for name in ("left_finger_n", "right_finger_n")
            )
            <= 0.1
        )
        p["cabinet_closed_after_return"] = closed
        complete = ready and closed and p["started_in_closed_cabinet"]
        self.success_since = (
            (now if self.success_since is None else self.success_since) if complete else None
        )
        if p["match_disposed"]:
            p["stage"] = (
                "settling" if complete else "close_cabinet" if p["box_returned"] else "return_box"
            )
        for entity_id in ("match", "matchbox"):
            if entities[entity_id]["position"][2] < c.lost_height_m:
                p["failure"] = entity_id + "_lost"
        self.previous_time, self.previous_held = now, match_held
        flags = (p["match_lit"], p["lamp_lit"])
        if flags == self.visuals:
            return ()
        self.visuals = flags
        return self.flame_commands(*flags)

    def subtask_progress(self, state, result):
        p = self.process
        return {
            "drawer_opened": (10, p["cabinet_opened"]),
            "match_retrieved": (5, p["match_removed"]),
            "box_retrieved": (5, p["box_removed"]),
            "match_ignited": (20, p["ignited_at_s"] is not None),
            "lamp_lit": (25, p["lamp_lit"]),
            "match_disposed": (15, p["match_disposed"]),
            "box_returned": (5, p["box_returned"]),
            "cabinet_closed": (5, p["box_returned"] and p["cabinet_closed_after_return"]),
        }

    @measured_progress
    def evaluate(self, state):
        p = self.process
        metrics = {
            key: float(p[key])
            for key in (
                "strike_distance_m",
                "wick_contact_s",
                "lamp_lit",
                "released_after_lighting",
                "cabinet_opened",
                "match_removed",
                "box_removed",
                "handoff_complete",
                "box_returned",
                "cabinet_closed_after_return",
            )
        }
        metrics["match_burn_limit_s"] = max(float(self.config.match_burn_s), 18.0)
        if p["ignited_at_s"] is not None and p["lamp_lit_at_s"] is not None:
            metrics["ignition_to_lamp_s"] = p["lamp_lit_at_s"] - p["ignited_at_s"]
        contact = self.flame_contact
        metrics["robot_flame_overlap"] = float(contact is not None)
        if contact is not None:
            metrics["flame_contact_s"] = float(contact["sim_time_s"])
            metrics[f"flame_hit_{contact['arm_id']}"] = 1.0
            return TaskResult(TaskStatus.FAILURE, f"robot_in_{contact['source']}_flame", metrics)
        if p["failure"]:
            return TaskResult(TaskStatus.FAILURE, p["failure"], metrics)
        if (
            self.success_since is not None
            and state["sim_time_s"] - self.success_since >= self.config.required_dwell_s
        ):
            return TaskResult(
                TaskStatus.SUCCESS, "lamp_lit_match_disposed_cabinet_restored", metrics
            )
        return TaskResult(TaskStatus.RUNNING, metrics=metrics)

    def expert_targets(self, selector, state, completed, context):
        if selector != "strike_until_lit":
            return super().expert_targets(selector, state, completed, context)
        stroke = len(completed)
        if self.process["match_lit"] or stroke >= 6:
            return (), True
        waypoints = self.config.strike_waypoints_rad
        return ({"key": stroke, "joints": list(waypoints[stroke % 2])},), False

    def expert_target(self, name, state, context, step):
        c, entities = self.config, state["entities"]
        if name == "box_hold":
            return list(c.box_hold_position_m)
        if name in {"box_return", "box_return_above", "box_return_side"}:
            target = list(pose(entities[c.storage_drawer_id]).apply(c.box_return_local_m))
            if name == "box_return_above":
                target[2] += c.box_return_clearance_m
            elif name == "box_return_side":
                target = [target[i] + c.box_return_side_offset_m[i] for i in range(3)]
            return target
        if name in {"strike_start", "strike_end", "strike_clear"}:
            x, y = c.strike_start_xy_m if name == "strike_start" else c.strike_end_xy_m
            z = c.striker_center_m[2] + (0.02 if name == "strike_clear" else -c.strike_press_m)
            tip = pose(entities["matchbox"]).apply((x, y, z))
        elif name == "wick":
            tip = pose(entities["lamp"]).apply(c.wick_local_m)
        elif name == "waste":
            cup = entities["waste_cup"]["position"]
            return [cup[0], cup[1], cup[2] + c.release_height_m]
        else:
            return super().expert_target(name, state, context, step)
        head_offset = Pose((0, 0, 0), tuple(step.get("orientation_wxyz", (1, 0, 0, 0)))).apply(
            c.head_local_m
        )
        return [tip[i] - head_offset[i] for i in range(3)]

    def video_labels(self, state):
        p = self.process
        remaining = (
            max(
                0.0,
                max(float(self.config.match_burn_s), 18.0)
                - (state["sim_time_s"] - p["ignited_at_s"]),
            )
            if p["match_lit"]
            else None
        )
        return (
            f"{self.task_id} | {p['stage']}",
            f"match={int(p['match_lit'])} lamp={int(p['lamp_lit'])} "
            f"strike={p['strike_distance_m']:.3f}m"
            + (f" burn left={remaining:.1f}s" if remaining is not None else ""),
        )
