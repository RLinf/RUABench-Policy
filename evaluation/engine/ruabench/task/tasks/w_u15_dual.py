"""Two arms inspect four hidden digits and deliver the maximum three-digit number."""

from math import atan2, cos, dist, radians, sin

import numpy as np

from ruabench.core.geom import quat_mul as multiply
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.env.planner.kinematics.peer_planning import TimedArms, interp
from ruabench.experts.base import Decision
from ruabench.experts.robot_state import robot_view
from ruabench.experts.sequence import SkillSequence, bind
from ruabench.experts.tile_dispatch import TileScheduler
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.shared.progress_score import weighted_score
from ruabench.task.shared.rules import RuleInstance, digit_readable, item_resting, slot_state
from ruabench.task.shared.task_families.w_u15.w_u15 import DigitArrangementTask


def _is_arx5_state(state):
    robots = state.get("robots") or {}
    if not robots:
        robot = state.get("robot") or {}
        return len(robot.get("joint_names", ())) <= 8
    first = next(iter(robots.values()))
    return len(first.get("joint_names", ())) <= 8


class _SafeTimedArms(TimedArms):
    """TimedArms subclass that handles 6-DoF ARX5 concurrent motion cleanly."""

    def clear(self, paths, cargo, end=None):
        times = np.unique(np.concatenate([p[0] for p in paths]))
        if end is not None:
            times = np.unique(np.append(times[times < end], end))
        t_len = len(times)
        if t_len == 0:
            return True, 99.0, None
        rid0, rid1 = self.arm_ids[0], self.arm_ids[1]
        stat0 = len(paths[0][0]) == 1
        stat1 = len(paths[1][0]) == 1
        q0 = np.repeat(paths[0][1][:1], t_len, axis=0) if stat0 else interp(paths[0], times)
        q1 = np.repeat(paths[1][1][:1], t_len, axis=0) if stat1 else interp(paths[1], times)

        if end is None and (stat0 ^ stat1) and t_len > 2:
            return super().clear(paths, cargo, end=None)

        dof0 = q0.shape[1]
        dof1 = q1.shape[1]
        dq0 = (
            np.zeros_like(q0)
            if stat0 or t_len == 1
            else np.vstack((q0[1:] - q0[:-1], np.zeros((1, dof0), dtype=np.float64)))
        )
        dq1 = (
            np.zeros_like(q1)
            if stat1 or t_len == 1
            else np.vstack((q1[1:] - q1[:-1], np.zeros((1, dof1), dtype=np.float64)))
        )
        bounds = 1.6 * (np.sum(np.abs(dq0), axis=1) + np.sum(np.abs(dq1), axis=1))
        subs = np.maximum(1, np.ceil(bounds / 0.025).astype(np.int64))
        total = int(subs.sum())
        seg_idx = np.repeat(np.arange(t_len, dtype=np.int64), subs)
        starts = np.cumsum(subs) - subs
        j_idx = np.arange(total, dtype=np.float64) - np.repeat(starts, subs)
        frac = (j_idx / subs[seg_idx])[:, None]
        penalties = bounds[seg_idx] / subs[seg_idx]

        minimum = 99.0
        s0_const = self._spheres_batch(rid0, q0[:1], cargo[0]) if stat0 else None
        s1_const = self._spheres_batch(rid1, q1[:1], cargo[1]) if stat1 else None
        step_block = 192
        for start in range(0, total, step_block):
            stop = min(total, start + step_block)
            sl = slice(start, stop)
            seg_sl = seg_idx[sl]
            frac_sl = frac[sl]
            a_blk = (
                s0_const
                if stat0
                else self._spheres_batch(rid0, q0[seg_sl] + dq0[seg_sl] * frac_sl, cargo[0])
            )
            b_blk = (
                s1_const
                if stat1
                else self._spheres_batch(rid1, q1[seg_sl] + dq1[seg_sl] * frac_sl, cargo[1])
            )
            ok, minimum, hit = self._scan_chunks(
                a_blk, b_blk, penalties[sl], seg_sl, times, minimum
            )
            if not ok:
                return False, minimum, hit
        return True, minimum, None


class _DualTileScheduler(TileScheduler):
    """Uses original TileScheduler for Dual-Panda and a clean 6-DoF scheduler for Dual-ARX5."""

    def reset(self, state):
        self._arx5_mode = _is_arx5_state(state)
        if not self._arx5_mode:
            super().reset(state)
            return
        SkillSequence.reset(self, state)
        self.parallel_branches = {}
        self.jobs = {}
        self.done = {"inspect_tiles": set(), "rules": set()}
        self.safety = None
        self.bases = {
            e.entity_id: tuple(e.position) for e in self.task.definitions if e.role == "robot"
        }
        self.owners = {
            e.entity_id: min(
                self.bases,
                key=lambda arm: dist(self.bases[arm], state["entities"][e.entity_id]["position"]),
            )
            for e in self.task.definitions
            if e.role == "movable"
        }
        self.ready_joints = {arm: list(state["robots"][arm]["joint_pos"][:6]) for arm in self.bases}
        self.arm_joint_names = {
            arm: list(state["robots"][arm]["joint_names"][:6]) for arm in self.bases
        }
        self.assignments = {arm: 0 for arm in self.bases}
        self._relay_item = None
        self.phase = "arx5_init"

    def prepare_geometry(self, slot):
        if not self._arx5_mode:
            super().prepare_geometry(slot)
            return
        self.motions = slot.motion.executors

    def _home_move_step(self, arm):
        return {
            "skill": "move",
            "robot_id": arm,
            "goal": {
                "joint_names": self.arm_joint_names[arm],
                "positions_rad": self.ready_joints[arm],
            },
        }

    @staticmethod
    def _arx5_zy(yaw_deg, pitch_deg):
        hy = radians(yaw_deg * 0.5)
        hp = radians(pitch_deg * 0.5)
        return list(multiply((cos(hy), 0.0, 0.0, sin(hy)), (cos(hp), 0.0, sin(hp), 0.0)))

    @staticmethod
    def _entity_yaw_deg(state, object_id):
        w, x, y, z = state["entities"][object_id]["orientation_wxyz"]
        return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)) * 57.29577951308232

    def _arx5_grasp_step(
        self,
        step,
        *,
        yaw_deg=0.0,
        pitch_deg=80.0,
        transport_z=1.00,
        tool_offset=(-0.025, 0.0, 0.0),
    ):
        settings = dict(step.get("settings") or {})
        step = {**step}
        step.pop("settings_by_object", None)
        settings["grasp_orientation_wxyz"] = self._arx5_zy(yaw_deg, pitch_deg)
        settings["grasp_tool_offset_m"] = list(tool_offset)
        settings["pre_grasp_width_m"] = 0.068
        settings["lifted_height_m"] = 0.87
        if settings.get("approach_clearance_m", 0) > 0.105:
            settings["approach_clearance_m"] = 0.10
        if settings.get("transport_height_m", 0) > transport_z:
            settings["transport_height_m"] = transport_z
        if settings.get("retreat_height_m", 0) > transport_z:
            settings["retreat_height_m"] = transport_z
        step["settings"] = settings
        return step

    def _arx5_place_step(
        self, step, *, placement_yaw_deg=None, placement_ori=None, transport_z=1.00
    ):
        settings = dict(step.get("settings") or {})
        step = {**step}
        step.pop("settings_by_object", None)
        settings.pop("held_orientation_path_tolerance_rad", None)
        settings["release_retract_world_z"] = True
        settings["retreat_with_release_orientation"] = True
        settings["lifted_height_m"] = 0.87
        if placement_yaw_deg is not None:
            settings["placement_yaw_rad"] = radians(placement_yaw_deg)
        if placement_ori is not None:
            settings["placement_orientation_wxyz"] = list(placement_ori)
        if settings.get("approach_clearance_m", 0) > 0.065:
            settings["approach_clearance_m"] = 0.06
        if settings.get("transport_height_m", 0) > transport_z:
            settings["transport_height_m"] = transport_z
        if settings.get("retreat_height_m", 0) > transport_z:
            settings["retreat_height_m"] = transport_z
        step["settings"] = settings
        return step

    def _assign_arx5_inspect(self, state, arm, item):
        name = item["object_id"]
        sign = -1.0 if arm == "panda" else 1.0
        yaw_deg = 0.0
        outer = self.assignments[arm] == 0
        # Place outer and inner tiles ~12 cm apart at (-0.215, +/-0.56) and (-0.198, +/-0.44) with
        # exact yaw = 0 deg (abs(R[0][2]) == 1.0 for tile_edge_parked, R[2][2] == R[0][0] == 1.0
        # for tile_parked and 6/9 digit_revealed): grasp1 uses 123.5 deg to clear storage_tray's
        # 0.882 m rim even at x = -0.175 (+9.4 mm margin), while grasp2 uses 127 -> 37 deg.
        landing_xy = [-0.215, sign * 0.56] if outer else [-0.198, sign * 0.44]
        bound_item = dict(item)
        bound_item["neutral_joint_goal"] = {
            "joint_names": self.arm_joint_names[arm],
            "positions_rad": self.ready_joints[arm],
        }
        steps = []
        grasp_idx = 0
        for template in self.steps[0]["repeat"]["steps"]:
            if template.get("goal") == "$neutral_joint_goal":
                continue
            step = {**bind(template, bound_item), "robot_id": arm}
            if step.get("skill") == "grasp":
                # Flat tile (4 cm tall) uses pitch=123.5, (-0.045, 0, +0.012) (+19 mm table
                # clearance, >= +9.4 mm storage_tray rim clearance); standing tile (5 cm tall)
                # uses pitch=127.0, (-0.042, 0, 0.0) (+27 mm table & >= +12 mm tray clearance).
                pitch = 123.5 if grasp_idx == 0 else 127.0
                toff = (-0.045, 0.0, 0.012) if grasp_idx == 0 else (-0.042, 0.0, 0.0)
                step = self._arx5_grasp_step(
                    step,
                    yaw_deg=yaw_deg,
                    pitch_deg=pitch,
                    transport_z=0.94,
                    tool_offset=toff,
                )
                grasp_idx += 1
            elif step.get("skill") == "place":
                if step.get("target_query") == "tile_edge_parking":
                    step = self._arx5_place_step(
                        step,
                        placement_yaw_deg=yaw_deg,
                        placement_ori=self._arx5_zy(yaw_deg, 90.0),
                        transport_z=0.94,
                    )
                else:
                    step = self._arx5_place_step(
                        step,
                        placement_yaw_deg=yaw_deg,
                        placement_ori=self._arx5_zy(yaw_deg, 0.0),
                        transport_z=0.94,
                    )
            steps.append(step)
        steps.append(self._home_move_step(arm))
        child = SkillSequence({"steps": steps}, task=self.task)
        child.reset(robot_view(state, arm))
        child.context["tile_landing_xy"] = landing_xy
        if not outer:
            child.context["tile_flat_landing_xy"] = [-0.185, landing_xy[1]]
        child.context["tile_flip_yaw_deg"] = yaw_deg
        self.parallel_branches[arm] = child
        self.jobs[arm] = dict(
            robot_id=arm,
            group="inspect_tiles",
            key=item["key"],
            object_id=name,
            assigned_s=state["sim_time_s"],
        )
        self.assignments[arm] += 1

    def _assign_arx5_delivery(self, state, arm, item):
        name = item["object_id"]
        tile_yaw_deg = self._entity_yaw_deg(state, name)
        steps = []
        for template in self.steps[1]["repeat"]["steps"]:
            step = {**bind(template, item), "robot_id": arm}
            if step.get("skill") == "grasp":
                step = self._arx5_grasp_step(
                    step,
                    yaw_deg=tile_yaw_deg,
                    pitch_deg=80.0,
                    transport_z=0.96,
                    tool_offset=(-0.040, 0.0, -0.005),
                )
            elif step.get("skill") == "place":
                step = self._arx5_place_step(step, placement_yaw_deg=0.0, transport_z=0.96)
            steps.append(step)
        steps.append(self._home_move_step(arm))
        child = SkillSequence({"steps": steps}, task=self.task)
        child.reset(robot_view(state, arm))
        self.parallel_branches[arm] = child
        self.jobs[arm] = dict(
            robot_id=arm,
            group="rules",
            key=item["key"],
            object_id=name,
            slot=item.get("j"),
            assigned_s=state["sim_time_s"],
        )

    def _assign_arx5_relay(self, state, from_arm, to_arm, item):
        name = item["object_id"]
        tile_yaw_deg = self._entity_yaw_deg(state, name)
        inspect_steps = self.steps[0]["repeat"]["steps"]
        place_template = next(s for s in inspect_steps if s.get("target_query") == "tile_parking")
        grasp_step = self._arx5_grasp_step(
            {**bind(self.steps[1]["repeat"]["steps"][0], item), "robot_id": from_arm},
            yaw_deg=tile_yaw_deg,
            pitch_deg=80.0,
            transport_z=0.96,
            tool_offset=(-0.040, 0.0, -0.005),
        )
        place_step = self._arx5_place_step(
            {**bind(place_template, item), "robot_id": from_arm},
            placement_yaw_deg=0.0,
            placement_ori=[1.0, 0.0, 0.0, 0.0],
            transport_z=0.96,
        )
        steps = [grasp_step, place_step, self._home_move_step(from_arm)]
        child = SkillSequence({"steps": steps}, task=self.task)
        child.reset(robot_view(state, from_arm))
        child.context["tile_landing_xy"] = [-0.205, 0.0]
        child.context["tile_flip_yaw_deg"] = 0.0
        self.parallel_branches[from_arm] = child
        self.jobs[from_arm] = dict(
            robot_id=from_arm,
            group="relay",
            key=item["key"],
            object_id=name,
            slot=item.get("j"),
            to_arm=to_arm,
            assigned_s=state["sim_time_s"],
        )
        self._relay_item = (to_arm, dict(item))

    def step(self, state, feedback, *, robot_feedback=None, blocked_robot_ids=()):
        if not self._arx5_mode:
            return super().step(
                state,
                feedback,
                robot_feedback=robot_feedback,
                blocked_robot_ids=blocked_robot_ids,
            )
        if robot_feedback is None and isinstance(feedback, dict):
            robot_feedback = feedback

        free = set(self.bases) - self.jobs.keys() - set(blocked_robot_ids)

        # Phase 1: Inspect all four tiles. Outer tiles run in parallel; inner tiles run one at a time.
        inspect_items = self.candidates(state, "inspect_tiles")
        if inspect_items:
            for item in inspect_items:
                arm = self.owners[item["object_id"]]
                if arm not in free:
                    continue
                is_inner = self.assignments[arm] >= 1
                if is_inner and self.jobs:
                    continue
                self._assign_arx5_inspect(state, arm, item)
                free.remove(arm)
                if is_inner:
                    break
        elif not self.jobs:
            # Phase 2: Deliver the three winning tiles one at a time, using a relay if cross-table.
            if self._relay_item is not None:
                to_arm, item = self._relay_item
                if to_arm in free:
                    self._assign_arx5_delivery(state, to_arm, item)
                    self._relay_item = None
            else:
                rule_items = self.candidates(state, "rules")
                if rule_items and free:
                    # Prefer the earliest/furthest-along slot first.
                    rule_items.sort(
                        key=lambda it: (
                            -slot_state(state, state["rule"]["slots"][it["j"]])["position"][1]
                        )
                    )
                    item = rule_items[0]
                    tile_pos = state["entities"][item["object_id"]]["position"]
                    slot_pos = slot_state(state, state["rule"]["slots"][item["j"]])["position"]
                    # Predict moving carrier position along +Y (belt speed 0.009 m/s) during
                    # ~6.5s direct grasp+transfer so arms never exceed ARX5's 0.52 m conveyor reach.
                    pred_direct_xy = (slot_pos[0], slot_pos[1] + 0.06)
                    pred_relay_xy = (slot_pos[0], slot_pos[1] + 0.14)
                    best_direct = None
                    for arm in sorted(free):
                        base = self.bases[arm]
                        d_tile = dist(base[:2], tile_pos[:2])
                        d_slot = dist(base[:2], pred_direct_xy)
                        if d_tile <= 0.50 and d_slot <= 0.49:
                            cand = (max(d_tile, d_slot), arm)
                            if best_direct is None or cand < best_direct:
                                best_direct = cand
                    if best_direct is not None:
                        self._assign_arx5_delivery(state, best_direct[1], item)
                    else:
                        from_arm = min(free, key=lambda a: dist(self.bases[a][:2], tile_pos[:2]))
                        to_arm = min(
                            self.bases, key=lambda a: dist(self.bases[a][:2], pred_relay_xy)
                        )
                        if from_arm == to_arm:
                            self._assign_arx5_delivery(state, from_arm, item)
                        else:
                            self._assign_arx5_relay(state, from_arm, to_arm, item)

        decisions = {}
        for arm, child in list(self.parallel_branches.items()):
            if arm in blocked_robot_ids:
                continue
            job = self.jobs[arm]
            decision = child.step(robot_view(state, arm), robot_feedback[arm])
            if child.failure or decision.status == "failed":
                self.failure = (
                    f"{arm}/{job['object_id']}/{child.phase}: {child.failure or decision.reason}"
                )
            elif decision.action == "finish" and decision.status == "succeeded":
                if job["group"] in self.done:
                    self.done[job["group"]].add(job["key"])
                del self.jobs[arm], self.parallel_branches[arm]
                decision = Decision()
            decisions[arm] = decision

        if (
            not self.failure
            and not self.parallel_branches
            and not self.jobs
            and self._relay_item is None
            and state.get("rule")
            and len(self.done["rules"]) >= len(state["rule"]["slots"]) > 0
        ):
            self.phase = "complete"
            return Decision("finish", arms={}, status="succeeded")

        self.phase = (
            " | ".join(
                f"{arm} {self.jobs[arm]['object_id']} {child.phase}:{getattr(child.active, 'phase', '')}"
                for arm, child in self.parallel_branches.items()
            )
            or "waiting_for_independent_score"
        )
        return Decision(
            "parallel",
            arms=decisions,
            status="failed" if self.failure else "running",
            reason=self.failure,
        )


class Task(DigitArrangementTask):
    task_id = "W-U15-DUAL"
    expert_sequence = _DualTileScheduler
    peer_motion_guard = _SafeTimedArms
    measure_arm_contacts = True
    expert_failure_is_task_failure = False
    run_to_task_terminal = True
    subtask_weights = {"revealed": 20, "selected": 15, "positions": 45, "success": 20}
    instruction = (
        "Turn over and inspect all four tiles before delivering any tile to a tray. "
        "Form the largest three-digit number in the three moving trays, face up. "
        "Leave the unused tile released and supported by the table."
    )

    def sample_episode(self, seed):
        super().sample_episode(seed)
        labels = self.instance["labels"]
        self.unused_tile = f"part{min(range(len(labels)), key=lambda i: int(labels[i]))}"
        arx5 = any(e.role == "robot" and e.position[0] > -0.45 for e in self.definitions)
        self.peer_motion_guard = None if arx5 else _SafeTimedArms

    @staticmethod
    def _released(tile):
        force = tile.get("contact_force_n") or {}
        if tile.get("grasped", False) or grasping_arm_ids(tile):
            return False
        if (
            max(
                force.get("robot_n", 0.0),
                force.get("left_finger_n", 0.0),
                force.get("right_finger_n", 0.0),
            )
            >= 0.08
        ):
            return False
        for row in contact_forces_by_arm(tile).values():
            if max((row or {}).get(k, 0.0) for k in ("left_finger_n", "right_finger_n")) >= 0.08:
                return False
        return True

    def _spare_supported(self, state):
        spare = state["entities"][self.unused_tile]
        vectors = spare.get("support_contact_force_w", {})
        table_z = sum(vectors.get(k, (0, 0, 0))[2] for k in ("table_support", "table_slab_support"))
        sup = spare.get("support_contact_n") or {}
        table_n = max(table_z, sup.get("table_support", 0.0), sup.get("table_slab_support", 0.0))
        return self._released(spare) and (
            table_n > 0.01 or abs(spare["position"][2] - 0.82) < 0.025
        )

    def scoring_seat(self, state, item_id, slot_index):
        binding = self.bindings[slot_index]
        return item_resting(state, item_id, binding) and digit_readable(state, item_id)

    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        score_state = {**state, "rule": {**state["rule"], "labels": self.instance["labels"]}}
        result, arrangement = self.evaluate_placements(score_state, score_failure_frame=True)
        for i in range(len(self.instance["labels"])):
            name = f"part{i}"
            height = state["entities"][name]["position"][2]
            if height < 0.65:
                result = TaskResult(
                    TaskStatus.FAILURE,
                    "object_lost",
                    metrics={"object_id": name, "height_m": height},
                )
                break

        tile_count = len(self.instance["labels"])
        if result.status == TaskStatus.SUCCESS and (
            len(self.revealed) < tile_count or not self._spare_supported(state)
        ):
            result = TaskResult(
                TaskStatus.RUNNING,
                metrics={
                    **result.metrics,
                    "unused_tile_on_table": self._spare_supported(state),
                    "revealed_tiles": len(self.revealed),
                },
            )

        expected = {slot: item for item, slot in RuleInstance.solve(self.instance)}
        selected = set(arrangement.values()).intersection(expected.values())
        correct = {slot for slot, item in expected.items() if arrangement.get(slot) == item}
        weights = self.subtask_weights
        score, points = weighted_score(
            result.status,
            weights,
            {
                "revealed": len(self.revealed) == tile_count,
                "selected": len(selected) == len(expected),
                "positions": len(correct) == len(expected),
                "success": result.status == TaskStatus.SUCCESS,
            },
            {
                "revealed": weights["revealed"] * len(self.revealed) // tile_count,
                "selected": weights["selected"] * len(selected) // len(expected),
                "positions": weights["positions"] * len(correct) // len(expected),
            },
        )
        details = dict(result.metrics)
        for i in range(tile_count):
            details[f"part{i}_revealed"] = f"part{i}" in self.revealed
            details[f"part{i}_selected"] = i in selected
        for slot in expected:
            details[f"slot{slot}_item_index"] = arrangement.get(slot, -1)
            details[f"slot{slot}_correct"] = slot in correct
        scored = TaskResult(result.status, result.reason, {**details, **points}, score)
        if scored.status != TaskStatus.RUNNING:
            self.outcome = scored
        return scored

    def expert_target(self, name, state, context, step):
        target = super().expert_target(name, state, context, step)
        if name in {"tile_edge_parking", "tile_parking"} and "tile_landing_xy" in context:
            xy = context.get("tile_flat_landing_xy") if name == "tile_parking" else None
            if xy is None:
                xy = context["tile_landing_xy"]
            target["position"] = [
                *xy,
                state["entities"]["table_support"]["floor_z"],
            ]
            target["floor_z"] = target["position"][2]
            if "tile_flip_yaw_deg" in context:
                yaw_deg = context["tile_flip_yaw_deg"]
                target["placement_orientation_wxyz"] = _DualTileScheduler._arx5_zy(
                    yaw_deg, 90.0 if name == "tile_edge_parking" else 0.0
                )
        return target

    def video_labels(self, state):
        _, digits, _ = super().video_labels(state)
        return (
            f"{self.task_id} t={state['sim_time_s']:.2f}s | Inspect all four, then deliver",
            digits,
            "One released tile per tray; unused tile released on the table",
        )
