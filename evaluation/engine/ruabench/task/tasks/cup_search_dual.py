"""Parallel dual-Panda expansion of CUP-SEARCH-01.

CUP-SEARCH-01 uses one Panda. This task keeps that arm and loads two of them
through the named-arm interface (the same robots list and arms stage added for
dual ARX5). Both arms share one expert stage. The lighter cup is opened first.
The other cup stays on the turntable once the ball is visible. The free arm
takes the ball while the arm that uncovered it puts that cup down.
"""

from collections import Counter
from dataclasses import replace
from math import atan2, cos, dist, hypot, pi, radians, sin

import numpy as np

from ruabench.core.geom import quat_mul as multiply
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.core.types import Pose
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.shared.clutter import bounds_after
from ruabench.task.shared.predicates import grasp_contact_n, speed
from ruabench.task.shared.task_families.cup_ball.cup_search import CupSearchTask, Task, covers_ball

__all__ = ["DualCupSearchTask", "catcher_arm_for"]


def catcher_arm_for(hidden_cup):
    """The arm that did not lift the covering cup is free to take the ball."""
    if hidden_cup == "cup0":
        return "right"
    if hidden_cup == "cup1":
        return "left"
    raise ValueError(f"hidden cup must be cup0 or cup1, got {hidden_cup}")


def cup_lightness(entity):
    """Higher means open this cup first. Faceted RoboDojo cups read as white."""
    path = str(entity.parameters.get("usd_path", ""))
    if "faceted_inverted" in path:
        return 3
    if "ribbed_inverted" in path:
        return 1
    if "tapered_" in path:
        return 0
    return 2


def choose_first_cup(definitions):
    cups = [entity for entity in definitions if entity.entity_id in ("cup0", "cup1")]
    return max(
        cups, key=lambda entity: (cup_lightness(entity), entity.entity_id == "cup0")
    ).entity_id


class DualCupSearchTask(Task):
    task_id = "B-CUP-SEARCH-01"

    def clutter_table_bounds(self, placement):
        bounds = self.config.get("placement_bounds")
        if bounds is not None and bounds.robot_base_xy_m[0] > -0.50:
            # Dual-arm bases sit 0.48 m apart on the 3.5 m table; widen Y band slightly so
            # 6-8 distractors always pack cleanly outside both pedestals on every seed.
            table = np.asarray(placement.table_bounds_xy_m, dtype=float).copy()
            table[0][1] = min(table[0][1], -0.78)
            table[1][1] = max(table[1][1], 0.78)
            return table
        return super().clutter_table_bounds(placement)

    def clutter_layout(self, specs, rng):
        support, anchor, z, extra_reserved = super().clutter_layout(specs, rng)
        bounds = self.config.get("placement_bounds")
        if bounds is not None and bounds.robot_base_xy_m[0] > -0.50:
            # Reserve twin tabletop ARX5 pedestals/bases so distractors never clip them on any seed.
            base_half = np.asarray([0.14, 0.14])
            extra_reserved = [
                *extra_reserved,
                (np.asarray([-0.30, -0.24]), base_half),
                (np.asarray([-0.30, 0.24]), base_half),
            ]
        return support, anchor, z, extra_reserved

    def sample_destinations(self):
        bounds = self.config.get("placement_bounds")
        if bounds is None or bounds.robot_base_xy_m[0] <= -0.50:
            return super().sample_destinations()
        jitter = self.config.get("position_jitter_m", {})
        base = {e.entity_id: tuple(e.position) for e in self.config.entities}
        specs = {e.entity_id: e for e in self.definitions}
        moved = tuple(jitter)
        arm_bases = ((-0.30, -0.24), (-0.30, 0.24))
        rejected = Counter()
        positions = {e.entity_id: e.position for e in self.definitions}
        for attempt in range(bounds.max_attempts):
            if attempt:
                for name in moved:
                    positions[name] = tuple(
                        base[name][i] + self.rng.uniform(-jitter[name][i], jitter[name][i])
                        for i in range(3)
                    )
            reason = None
            for name in moved:
                pos, half = positions[name], specs[name].parameters["half_size"]
                if any(
                    pos[i] - half[i] < bounds.table_xy_m[i][0]
                    or pos[i] + half[i] > bounds.table_xy_m[i][1]
                    for i in (0, 1)
                ):
                    reason = "outside_table"
                elif (
                    hypot(pos[0] - bounds.robot_base_xy_m[0], pos[1] - bounds.robot_base_xy_m[1])
                    + max(half[:2])
                    > bounds.max_reach_m
                ):
                    reason = "outside_reach_envelope"
                elif (
                    name == "pad0"
                    and pos[1] > -bounds.pad_min_abs_y_m
                    or name == "pad1"
                    and pos[1] < bounds.pad_min_abs_y_m
                ):
                    reason = "pad_side_clearance"
                elif any(dist(pos[:2], arm_xy) < max(half[:2]) + 0.14 for arm_xy in arm_bases):
                    reason = "arm_base_clearance"
                elif name == "pad0" and dist(pos[:2], arm_bases[0]) > 0.48:
                    reason = "outside_arm_reach"
                elif name == "pad1" and dist(pos[:2], arm_bases[1]) > 0.48:
                    reason = "outside_arm_reach"
                elif name == "bowl" and any(dist(pos[:2], arm_xy) > 0.48 for arm_xy in arm_bases):
                    reason = "outside_arm_reach"
                if reason:
                    break
            if reason is None:
                names = (*moved, "turntable")
                for i, name in enumerate(names):
                    for other in names[i + 1 :]:
                        radii = max(specs[name].parameters["half_size"][:2]) + max(
                            specs[other].parameters["half_size"][:2]
                        )
                        if (
                            dist(positions[name][:2], positions[other][:2])
                            < radii + bounds.minimum_gap_m
                        ):
                            reason = "overlapping_footprints"
                            break
                    if reason:
                        break
            if reason is None:
                self.definitions = tuple(
                    replace(e, position=positions[e.entity_id]) for e in self.definitions
                )
                self.origins = {e.entity_id: e.position for e in self.definitions}
                self.sampled["jittered_positions"] = {n: list(positions[n]) for n in moved}
                self.sampled["placement_sampling"] = dict(
                    attempts=attempt + 1, rejected=dict(rejected)
                )
                return
            rejected[reason] += 1
        raise ValueError("no supported separated destination layout: " + str(dict(rejected)))

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.catcher_arm = catcher_arm_for(self.hidden_cup)
        self.first_cup = choose_first_cup(self.definitions)
        self.second_cup = "cup1" if self.first_cup == "cup0" else "cup0"
        self.clutter_arm = "right" if getattr(self, "clutter_support", None) == "pad1" else "left"
        clearing = set(getattr(self, "clearing_ids", ()))
        updated = []
        for entity in self.definitions:
            arm = None
            if entity.entity_id == "cup0":
                arm = "left"
            elif entity.entity_id == "cup1":
                arm = "right"
            elif entity.entity_id == "ball":
                arm = self.catcher_arm
            elif entity.entity_id in clearing:
                arm = self.clutter_arm
            if arm is None:
                updated.append(entity)
                continue
            parameters = dict(entity.parameters)
            parameters["grasp_arm_id"] = arm
            updated.append(replace(entity, parameters=parameters))
        self.definitions = tuple(updated)
        self.sampled["catcher_arm"] = self.catcher_arm
        self.sampled["first_cup"] = self.first_cup
        self.sampled["clutter_arm"] = self.clutter_arm

    def reset_state(self):
        super().reset_state()
        self.parallel_motion_s = 0.0
        self._arm_points = {}
        self._grasp_retries = Counter()
        self._active_picks = {}
        self._deferred_until = {}

    def expert_stage_recovery(self):
        return CupStageRecovery(self)

    def defer_entity(self, entity_id, until_s):
        self._deferred_until[entity_id] = max(
            self._deferred_until.get(entity_id, 0.0), float(until_s)
        )

    def _is_deferred(self, entity_id, now_s):
        return float(now_s) < self._deferred_until.get(entity_id, 0.0)

    def retry_grasp_candidate(self, state, error):
        arm = (state.get("robot") or {}).get("robot_id", "left")
        obj_id = self._active_picks.get(arm)
        if not obj_id:
            return False
        if obj_id in ("cup0", "cup1", "ball") and not self._within_arx5_reach(state, obj_id):
            return False
        key = (arm, obj_id)
        if self._grasp_retries[key] >= 6:
            return False
        recoverable = error in {
            "empty grasp",
            "held object lost two-finger contact",
            "held object slipped within gripper",
            "held object rotated within gripper",
        } or bool(error and ("collision" in error or "IK" in error))
        if not recoverable:
            return False
        self._grasp_retries[key] += 1
        return True

    def state_fields(self):
        fields = dict(super().state_fields())
        fields["catcher_arm"] = getattr(self, "catcher_arm", None)
        fields["first_cup"] = getattr(self, "first_cup", None)
        fields["parallel_motion_s"] = round(getattr(self, "parallel_motion_s", 0.0), 3)
        return fields

    def update(self, state, dt):
        commands = super().update(state, dt)
        robots = state.get("robots") or {}
        previous = self._arm_points
        points = {}
        moving = {}
        for name in ("left", "right"):
            point = tuple((robots.get(name) or {}).get("finger_mid_position") or ())
            points[name] = point
            last = previous.get(name)
            speed = 0.0
            if point and last and dt > 0:
                speed = sum((point[i] - last[i]) ** 2 for i in range(3)) ** 0.5 / dt
            moving[name] = speed > 0.02
        self._arm_points = points
        if moving["left"] and moving["right"]:
            self.parallel_motion_s += dt
        if isinstance(self.process, dict):
            self.process["catcher_arm"] = self.catcher_arm
            self.process["parallel_motion_s"] = round(self.parallel_motion_s, 3)
        return commands

    @staticmethod
    def _any_arm_touching(entity, *, threshold=0.08):
        forces = entity.get("contact_force_n") or {}
        if (
            max(
                forces.get(k, 0.0)
                for k in ("robot_n", "left_finger_n", "right_finger_n", "hand_max_n")
            )
            > threshold
        ):
            return True
        for row in contact_forces_by_arm(entity).values():
            if (
                max(
                    (row or {}).get(k, 0.0)
                    for k in ("robot_n", "left_finger_n", "right_finger_n", "hand_max_n")
                )
                > threshold
            ):
                return True
        return False

    @classmethod
    def _any_arm_holding(cls, entity, state=None, *, threshold=0.08):
        if grasping_arm_ids(entity):
            return True
        forces = entity.get("contact_force_n") or {}
        if entity.get("grasped", False) and grasp_contact_n(forces) > threshold:
            return True
        for row in contact_forces_by_arm(entity).values():
            if grasp_contact_n(row or {}) > threshold:
                return True
        if state is not None:
            pos = entity.get("position")
            robots = state.get("robots") or {}
            if pos is not None:
                for robot in robots.values():
                    fm = (robot or {}).get("finger_mid_position")
                    gap = (robot or {}).get("finger_gap")
                    if (
                        fm
                        and gap is not None
                        and dist(fm, pos) < 0.045
                        and gap < 0.068
                        and cls._any_arm_touching(entity, threshold=0.04)
                    ):
                        return True
        return False

    def observe_cup_motion(self, state):
        entities = state["entities"]
        table = entities["turntable"]
        angle = table["angle_rad"]
        c, s = cos(angle), sin(angle)

        def local(position):
            x, y, z = (a - b for a, b in zip(position, table["position"]))
            return (c * x + s * y, -s * x + c * y, z)

        ball = local(entities["ball"]["position"])
        covered = False
        for name in ("cup0", "cup1"):
            cup = entities[name]
            pos = local(cup["position"])
            over_ball = covers_ball(pos, ball)
            covered |= over_ball
            touching = self._any_arm_touching(cup, threshold=0.08)
            if touching:
                self.cup_contact_start.setdefault(name, (pos, over_ball))
            anchor = self.cup_contact_start.get(name)
            if anchor is not None and dist(pos, anchor[0]) >= 0.005:
                self.moved_cups.add(name)
                if (
                    name == self.hidden_cup
                    and anchor[1]
                    and covers_ball(anchor[0], ball)
                    and not over_ball
                ):
                    self.uncovered_hidden = True
            if not touching:
                self.cup_contact_start.pop(name, None)
        self.earned_reveal |= self.uncovered_hidden and not covered

    def check_escape(self, state):
        ball, table = (state["entities"][n] for n in ("ball", "turntable"))
        held = self._any_arm_holding(ball, state=state)
        delivered = self.ball_delivered(state)
        radius = table["half_size"][0] + 0.015
        outside = dist(ball["position"][:2], table["position"][:2]) - ball["half_size"][0] > radius
        if held or delivered:
            if not self.ball_escaped:
                self.ball_captured = True
        elif self.config.get("fail_ball_escape", False) and not self.ball_captured and outside:
            self.ball_escaped = True

    def search_failure(self, state):
        self.check_escape(state)
        self.process.update(ball_captured=self.ball_captured, ball_escaped=self.ball_escaped)
        if self.ball_escaped:
            return TaskResult(TaskStatus.FAILURE, "ball_escaped_turntable", dict(self.process))
        for name in ("cup0", "cup1", "ball"):
            ent = state["entities"][name]
            x, y, z = ent["position"]
            if self._any_arm_holding(ent, state=state) and z > 0.65:
                continue
            if not (-0.75 < x < 0.75 and -1.25 < y < 1.25 and 0.72 < z < 1.85):
                return TaskResult(TaskStatus.FAILURE, "cup_or_ball_lost", dict(self.process))
        return None

    @classmethod
    def _dual_supported(cls, state, object_id, target_id, *, radius=0.095, height=0.14):
        obj, target = state["entities"][object_id], state["entities"][target_id]
        if cls._any_arm_holding(obj, state=state) or cls._any_arm_touching(obj, threshold=0.12):
            return False
        has_contact = obj.get("support_contact_n", {}).get(target_id, 0) > 0.005 or (
            target_id in ("pad0", "pad1")
            and dist(obj["position"][:2], target["position"][:2]) < radius
            and abs(obj["position"][2] - target.get("floor_z", target["position"][2])) < 0.075
        )
        return (
            dist(obj["position"][:2], target["position"][:2]) < radius
            and abs(obj["position"][2] - target.get("floor_z", target["position"][2])) < height
            and has_contact
            and speed(obj) < 0.04
        )

    @classmethod
    def cup_safe(cls, state, name):
        return (
            cls._dual_supported(state, name, "pad" + name[-1], radius=0.10)
            or cls._dual_supported(state, name, "pad0" if name == "cup1" else "pad1", radius=0.10)
            or cls._dual_supported(state, name, "turntable", radius=0.18)
        )

    def ball_delivered(self, state):
        ball, bowl = state["entities"]["ball"], state["entities"]["bowl"]
        inside = all(
            abs(ball["position"][i] - bowl["position"][i]) + ball["half_size"][i]
            <= self.bowl_interior[i] + 0.008
            for i in range(2)
        )
        return inside and self._dual_supported(
            state,
            "ball",
            "bowl",
            radius=hypot(*bowl["half_size"][:2]) + 0.02,
            height=0.065,
        )

    def _cup_on_pad(self, state, cup):
        return self._dual_supported(state, cup, "pad" + cup[-1], radius=0.10)

    def _cover_clear_of_ball(self, state):
        if self._cup_on_pad(state, self.hidden_cup):
            return True
        cover = state["entities"][self.hidden_cup]
        pad = state["entities"]["pad" + self.hidden_cup[-1]]
        # The other hand is still above the ball until the cup reaches its pad.
        return (
            dist(cover["position"][:2], pad["position"][:2]) <= 0.08
            and cover["position"][2] > pad["position"][2] + 0.04
        )

    def _arx5_clear_site(self, state, item_id):
        arm = state["robot"].get("robot_id", "left")
        arm_base = (-0.30, -0.24 if arm == "left" else 0.24)
        other_base = (-0.30, 0.24 if arm == "left" else -0.24)
        support_id = getattr(self, "clutter_support", "pad0" if arm == "left" else "pad1")
        pad_pos = state["entities"][support_id]["position"]
        item = state["entities"][item_id]
        item_r = max(item.get("half_size", (0.04, 0.04))[:2])
        obstacles = []
        for name, ent in state["entities"].items():
            if name in {item_id, "table_support", "ball"}:
                continue
            hs = ent.get("half_size", (0.05, 0.05))
            obs_r = max(hs[:2])
            obstacles.append((ent["position"][:2], obs_r))
        # Keep clutter clear of both arm bases too.
        obstacles.append((arm_base, 0.14))
        obstacles.append((other_base, 0.16))
        y_lo, y_hi = (-0.56, -0.20) if arm == "left" else (0.20, 0.56)
        preferred = (max(-0.22, min(0.02, pad_pos[0])), -0.36 if arm == "left" else 0.36)
        for max_d_arm in (0.36, 0.39, 0.42):
            best = None
            for ix in range(23):
                x = -0.28 + ix * 0.02
                for iy in range(19):
                    y = y_lo + iy * 0.02
                    if y > y_hi:
                        continue
                    d_arm = dist((x, y), arm_base)
                    if not (0.21 <= d_arm <= max_d_arm):
                        continue
                    if dist((x, y), self.clutter_anchor) < 0.18:
                        continue
                    if any(dist((x, y), op) < item_r + orad + 0.035 for op, orad in obstacles):
                        continue
                    score = 0.7 * d_arm + 0.3 * dist((x, y), preferred)
                    if best is None or score < best[0]:
                        best = (score, (x, y, float(self.clear_targets[item_id][2])))
            if best is not None:
                return best[1]
        raise ValueError(f"No ARX5 clear site on {arm} side for {item_id}")

    def expert_manipulation_settings(self, step):
        bounds = self.config.get("placement_bounds")
        if (
            bounds is not None
            and bounds.robot_base_xy_m[0] > -0.50
            and step.get("skill") == "place"
            and step.get("object_id") == "ball"
        ):
            specs = {e.entity_id: e for e in self.definitions}
            bowl, ball = specs["bowl"].parameters, specs["ball"].parameters
            rim_above_floor = 2 * bowl["half_size"][2] - bowl.get("support_height_m", 0)
            return {"placement_root_height_m": rim_above_floor + ball["half_size"][2] + 0.010}
        return super().expert_manipulation_settings(step)

    def expert_step(self, step, state):
        robot = state["robot"]
        arm = robot.get("robot_id", "left")
        fingers = list(robot.get("finger_links") or ("link7", "link8"))
        if step.get("skill") == "grasp":
            self._active_picks[arm] = step.get("object_id")
        else:
            self._active_picks.pop(arm, None)
        if step.get("contacts"):
            replaced = []
            for target_name, links in step["contacts"]:
                if set(links) in ({"panda_leftfinger", "panda_rightfinger"}, {"link7", "link8"}):
                    replaced.append([target_name, fingers])
                else:
                    replaced.append([target_name, links])
            step = {**step, "contacts": replaced}
        if robot.get("tool_frame") == "link6":
            base = (robot.get("base_pose") or {}).get("position_m") or (
                -0.30,
                -0.24 if arm == "left" else 0.24,
                0.852,
            )
            if step.get("skill") == "grasp":
                obj_id = step.get("object_id")
                settings = dict(step.get("settings") or {})
                if "grasp_orientation_wxyz" not in settings:
                    if obj_id == "ball":
                        # Align yaw radially toward the ball with a 76-deg top-down pitch and
                        # exact finger-midpoint centering so neither arm side-swipes the ball.
                        ball_pos = state["entities"]["ball"]["position"]
                        yaw = max(
                            -0.55,
                            min(0.55, atan2(ball_pos[1] - base[1], ball_pos[0] - base[0])),
                        )
                        hy = 0.5 * yaw
                        hp = radians(38.0)
                        ball_ori = multiply(
                            (cos(hy), 0.0, 0.0, sin(hy)), (cos(hp), 0.0, sin(hp), 0.0)
                        )
                        settings["grasp_orientation_wxyz"] = list(ball_ori)
                        delta_local = (
                            Pose((0.0, 0.0, 0.0), ball_ori).inverse().apply((0.0, 0.0, -0.039))
                        )
                        settings.setdefault(
                            "grasp_tool_offset_m",
                            [
                                float(delta_local[0] - 0.0584),
                                float(delta_local[1]),
                                float(delta_local[2]),
                            ],
                        )
                    elif obj_id in ("cup0", "cup1"):
                        # 80-deg pitch with radial yaw toward arm base and -0.035 tool X offset
                        # keeps link6 palm (+19 mm) above the cup and fingertips (+5 mm) above the
                        # hidden ball inside the cup, gripping 24 mm down the tumbler body.
                        cup_pos = state["entities"][obj_id]["position"]
                        yaw = max(
                            -0.55,
                            min(0.55, atan2(cup_pos[1] - base[1], cup_pos[0] - base[0])),
                        )
                        hy = 0.5 * yaw
                        hp = radians(40.0)
                        settings["grasp_orientation_wxyz"] = list(
                            multiply((cos(hy), 0.0, 0.0, sin(hy)), (cos(hp), 0.0, sin(hp), 0.0))
                        )
                        settings.setdefault("grasp_tool_offset_m", [-0.035, 0.0, -0.005])
                        settings["transport_height_m"] = 1.03
                        settings["retreat_height_m"] = 1.03
                    else:
                        item = state["entities"][obj_id]
                        entry = getattr(self, "clutter_entries", {}).get(obj_id)
                        p = item["position"]
                        radial_yaw = atan2(p[1] - base[1], p[0] - base[0])
                        retry_n = getattr(self, "_grasp_retries", {}).get((arm, obj_id), 0)
                        yaw = atan2(item["rotation"][1][0], item["rotation"][0][0])
                        if entry is not None:
                            lo_ref, hi_ref = bounds_after(
                                entry["bounds_m"], entry["orientation_wxyz"]
                            )
                            if hi_ref[1] - lo_ref[1] > hi_ref[0] - lo_ref[0]:
                                yaw += pi / 2
                        yaw = (
                            radial_yaw
                            if retry_n >= 2
                            else radial_yaw + ((yaw - radial_yaw + pi / 2) % pi - pi / 2)
                        )
                        hp = radians(42.0)
                        grasp_ori = multiply(
                            (cos(yaw / 2), 0.0, 0.0, sin(yaw / 2)),
                            (cos(hp), 0.0, sin(hp), 0.0),
                        )
                        settings["grasp_orientation_wxyz"] = list(grasp_ori)
                        anchor = item.get(
                            "grasp_position",
                            (p[0], p[1], p[2] + item.get("grasp_offset_m", 0.035)),
                        )
                        if entry is not None:
                            lo_cur, hi_cur = bounds_after(
                                entry["bounds_m"], item["orientation_wxyz"]
                            )
                            bottom_z = p[2] + float(lo_cur[2])
                            top_z = p[2] + float(hi_cur[2])
                            height_z = max(0.008, top_z - bottom_z)
                            z_frac = 0.45 if retry_n == 0 else (0.32 if retry_n % 2 == 1 else 0.55)
                            desired_z = max(
                                bottom_z + 0.005, min(top_z - 0.003, bottom_z + z_frac * height_z)
                            )
                            desired_xy = (
                                (anchor[0], anchor[1])
                                if retry_n < 2
                                else (
                                    p[0] + 0.5 * float(lo_cur[0] + hi_cur[0]),
                                    p[1] + 0.5 * float(lo_cur[1] + hi_cur[1]),
                                )
                            )
                        else:
                            desired_xy = (anchor[0], anchor[1])
                            desired_z = p[2] + 0.015
                        delta_local = (
                            Pose((0, 0, 0), tuple(grasp_ori))
                            .inverse()
                            .apply(
                                (
                                    desired_xy[0] - anchor[0],
                                    desired_xy[1] - anchor[1],
                                    desired_z - anchor[2],
                                )
                            )
                        )
                        settings["grasp_tool_offset_m"] = [
                            float(delta_local[0] - 0.0584),
                            float(delta_local[1]),
                            float(delta_local[2]),
                        ]
                        settings["transport_height_m"] = 0.99
                        settings["retreat_height_m"] = 0.99
                        settings["lifted_height_m"] = 0.90
                        extra_contacts = list(step.get("contacts") or [])
                        existing = {name for name, _ in extra_contacts}
                        for other_id in getattr(self, "clutter_entries", {}):
                            if other_id != obj_id and other_id not in existing:
                                other_pos = state["entities"].get(other_id, {}).get("position")
                                if other_pos and dist(other_pos[:2], p[:2]) < 0.16:
                                    extra_contacts.append([other_id, fingers])
                        step = {**step, "contacts": extra_contacts}
                if settings.get("approach_clearance_m", 0) > 0.08:
                    settings["approach_clearance_m"] = 0.075
                if settings.get("transport_height_m", 0) > 1.05:
                    settings["transport_height_m"] = 1.04
                if settings.get("retreat_height_m", 0) > 1.05:
                    settings["retreat_height_m"] = 1.04
                step = {**step, "settings": settings}
            elif step.get("skill") == "place":
                settings = dict(step.get("settings") or {})
                settings["release_retract_world_z"] = True
                settings["retreat_with_release_orientation"] = True
                if step.get("object_id") in ("ball", "cup0", "cup1"):
                    settings["hold_grasp_orientation"] = True
                if step.get("object_id") in ("cup0", "cup1"):
                    settings["transport_height_m"] = 1.03
                    settings["retreat_height_m"] = 1.03
                if step.get("target_query") == "clutter_clear_site" and step.get(
                    "object_id"
                ) in getattr(self, "clearing_ids", ()):
                    settings["hold_grasp_orientation"] = True
                    settings["transport_height_m"] = 0.99
                    settings["retreat_height_m"] = 0.98
                    settings["lifted_height_m"] = 0.90
                    settings["require_precise_placement"] = False
                    settings["release_on_support"] = False
                    for key in (
                        "placement_contact_search_joint_limit_rad",
                        "placement_contact_search_step_m",
                        "placement_contact_search_path_tolerance_m",
                        "placement_contact_tolerance_m",
                        "withdraw_on_support",
                        "stop_on_support",
                    ):
                        settings.pop(key, None)
                    settings["placement_clearance_m"] = 0.008
                    settings["placement_tolerance_m"] = 0.018
                if settings.get("approach_clearance_m", 0) > 0.08:
                    settings["approach_clearance_m"] = 0.075
                if settings.get("transport_height_m", 0) > 1.05:
                    settings["transport_height_m"] = 1.04
                if settings.get("retreat_height_m", 0) > 1.05:
                    settings["retreat_height_m"] = 1.04
                step = {**step, "settings": settings}
                if step.get("target_query") == "clutter_clear_site" and step.get(
                    "object_id"
                ) in getattr(self, "clearing_ids", ()):
                    step = super(CupSearchTask, self).expert_step(step, state)
                    self._expert_clear_sites[step["object_id"]] = self._arx5_clear_site(
                        state, step["object_id"]
                    )
                    return step
            elif step.get("skill") == "move" and step.get("height_m", 0) > 1.05:
                step = {**step, "height_m": 1.04}
        return super().expert_step(step, state)

    def expert_target(self, name, state, context, step):
        if name == "ball_delivery_bowl":
            bowl = state["entities"]["bowl"]
            turntable_y = state["entities"]["turntable"]["position"][1]
            dy = bowl["position"][1] - turntable_y
            opposite_side = dy > 0.18 if self.catcher_arm == "left" else dy < -0.18
            if opposite_side:
                # Stage the wrist at the bowl's X before reaching across the
                # far side. Both transfer segments use the normal planner.
                return {**bowl, "placement_approach_offset_xy_m": (0.0, -0.5 * dy)}
            return bowl
        return super().expert_target(name, state, context, step)

    @staticmethod
    def _within_arx5_reach(state, entity_id, max_xy_m=0.455):
        robot = state["robot"]
        if robot.get("tool_frame") != "link6":
            return True
        arm = robot.get("robot_id", "left")
        base = (robot.get("base_pose") or {}).get("position_m")
        if base is None:
            base = (-0.30, -0.24 if arm == "left" else 0.24)
        pos = state["entities"][entity_id]["position"]
        return dist(pos[:2], base[:2]) <= max_xy_m

    def expert_targets(self, selector, state, completed, context):
        arm = state["robot"]["robot_id"]
        now_s = state.get("sim_time_s", 0.0)
        if selector == "open_assigned_cup":
            mine = "cup0" if arm == "left" else "cup1"
            pad = "pad" + mine[-1]
            if mine in completed:
                return [], True
            if mine == self.first_cup:
                if self._is_deferred(mine, now_s) or not self._within_arx5_reach(state, mine):
                    return [], False
                return [dict(key=mine, object_id=mine, target_id=pad)], False
            # The lighter cup is searched first. Once the ball is visible,
            # the remaining cup stays where it is.
            if self.revealed:
                return [], True
            if not self._cup_on_pad(state, self.first_cup):
                return [], False
            if self._is_deferred(mine, now_s) or not self._within_arx5_reach(state, mine):
                return [], False
            return [dict(key=mine, object_id=mine, target_id=pad)], False
        if selector == "clutter_for_arm":
            if arm != getattr(self, "clutter_arm", "left"):
                return [], True
            return super().expert_targets("blocking_clutter", state, completed, context)
        if selector == "ball_catch":
            if arm != self.catcher_arm or "ball" in completed:
                return [], True
            if not self.revealed or not self._cover_clear_of_ball(state):
                return [], False
            if self._is_deferred("ball", now_s) or not self._within_arx5_reach(
                state, "ball", max_xy_m=0.39
            ):
                return [], False
            return [dict(key="ball", object_id="ball", target_id="bowl")], False
        if selector == "retreat_if_idle":
            if arm == self.catcher_arm or "retreat" in completed:
                return [], True
            if not self.ball_delivered(state):
                return [], False
            return [dict(key="retreat")], False
        return super().expert_targets(selector, state, completed, context)


class CupStageRecovery:
    """Retry rejected turntable/clutter grasps or bump release clearance on place."""

    def __init__(self, task):
        self.task = task
        self.abandons = Counter()
        self.place_retries = Counter()

    def resume(self, name, lane, state, decision, *, planner_failed):
        if planner_failed:
            grasping = getattr(lane.active, "operation", None) == "grasp"
            if not grasping:
                if self.place_retries[name] >= 4:
                    return False
                self.place_retries[name] += 1
                lane.failure = None
                if lane.active is not None:
                    lane.active.failure = None
                    if hasattr(lane.active, "settings") and hasattr(
                        lane.active.settings, "placement_clearance_m"
                    ):
                        lane.active.settings = replace(
                            lane.active.settings,
                            placement_clearance_m=max(
                                lane.active.settings.placement_clearance_m, 0.025
                            ),
                        )
                return True
        elif ":grasp" not in (lane.phase or "") and "held object lost" not in (
            decision.reason or lane.failure or ""
        ):
            return False

        if self.abandons[name] >= 8:
            return False
        item = lane.frames[-1].get("item", {}) if lane.frames else {}
        object_id = item.get("object_id") or item.get("key") if isinstance(item, dict) else None
        lane.failure = None
        lane.active = None
        lane.active_arm_id = None
        if len(lane.frames) > 1:
            lane.frames.pop()
        if object_id:
            self.task._grasp_retries[(name, object_id)] += 1
            if object_id in ("cup0", "cup1", "ball"):
                self.task.defer_entity(object_id, state["sim_time_s"] + 0.55)
        self.abandons[name] += 1
        return True
