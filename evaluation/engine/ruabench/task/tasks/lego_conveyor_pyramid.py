"""A dual-arm pyramid task on a single, continuously running feed conveyor."""

import json
from collections import Counter
from dataclasses import replace
from math import hypot
from pathlib import Path

from ruabench.core.config import as_float
from ruabench.core.types import Pose
from ruabench.task.lego_carry import BrickCarry
from ruabench.task.lego_clutch import brick_pose, peg_measurements
from ruabench.task.lego_conveyor_coordination import PyramidCenter, first_eligible_brick
from ruabench.task.lego_conveyor_stock import (
    DECK_Z_M,
    PICK_Y_M,
    ContinuousStock,
)
from ruabench.task.lego_mixed_stock import MAX_PICK_X_M, MIN_PICK_X_M, sample_mixed_stock
from ruabench.task.shared.subtask_score import fraction, measured_progress
from ruabench.task.shared.task_families.lego_pyramid.lego_pyramid import (
    IDENTITY,
    SEAMS,
    SITES,
    SUPPORTS,
    LegoPyramidTask,
)

TASK_ID = "B-LEGO-PYRAMID-CONVEYOR-01"


class LegoConveyorPyramidTask(LegoPyramidTask):
    task_id = TASK_ID
    use_paired_state_snapshot = True
    expert_failure_is_task_failure = False
    expert_recover_per_arm = True
    single_set_instruction = (
        "Build the four-layer pyramid shown on the screen. Select matching bricks from "
        "the conveyor and install at least five bricks with each arm. Unneeded parts "
        "continue past the work area."
    )
    instruction = f"{single_set_instruction} Equivalent spare bricks count."

    def sample_episode(self, seed):
        super().sample_episode(seed)
        feed = next((e.parameters for e in self.definitions if e.entity_id == "feed"), {})
        if feed.get("mixed_stock") and not (
            feed.get("resume_snapshot_path") or feed.get("fixed_preload")
        ):
            outer = tuple(e for e in self.definitions if e.parameters.get("outer_stock"))
            inner = tuple(e for e in self.definitions if not e.parameters.get("outer_stock"))
            self.definitions = sample_mixed_stock(
                inner,
                seed,
                DECK_Z_M,
                x_range=feed.get("stock_x_range_m", (MIN_PICK_X_M, MAX_PICK_X_M)),
                wide=feed.get("wide_stock", False),
            ) + sample_mixed_stock(outer, seed + 71, DECK_Z_M, wide=True, outer_only=True)
            self.origins = {e.entity_id: e.position for e in self.definitions}
            self.reset_state()

    def reset_state(self):
        fixture = next(e for e in self.definitions if e.entity_id == "assembly_locators")
        ox, oy, _ = fixture.position
        self.sites = {
            name: {
                **site,
                "position": (
                    site["position"][0] + ox,
                    site["position"][1] + oy,
                    site["position"][2],
                ),
            }
            for name, site in SITES.items()
        }
        self.seams = tuple(
            (a, b, axis, tuple(at + (oy if axis == 0 else ox) for at in locations))
            for a, b, axis, locations in SEAMS
        )
        super().reset_state()
        self.picks = {}
        self.forecasts = {}
        self.center = PyramidCenter()
        self.pipeline_parts = {}
        self.pipeline_windows = {}
        self.place_retries = Counter()
        feed = next(e.parameters for e in self.definitions if e.entity_id == "feed")
        self.carry = (
            BrickCarry(
                transport_only=feed.get("carry_transport_only", False),
                stiffness_scale=float(feed.get("carry_stiffness_scale", 1.0)),
                masses={
                    e.entity_id: float(e.parameters.get("mass_kg", 0.001166181))
                    for e in self.definitions
                    if e.role == "movable"
                    and (
                        feed.get("damped_carry_rotation")
                        or e.parameters.get("pyramid_kind") in feed.get("damped_carry_kinds", ())
                    )
                },
            )
            if feed.get("compliant_carry")
            else None
        )
        self.locator_capture_angle_rad = float(feed.get("locator_capture_angle_rad", 0.15))
        self.restrict_belt_neighbors = feed.get("restrict_belt_neighbors", False)
        self.first_pass_only = feed.get("first_pass_only", False)
        self.single_set_only = feed.get("single_set_only", False)
        self.instruction = (
            self.single_set_instruction if self.single_set_only else type(self).instruction
        )
        self.fixed_pick_y = feed.get("fixed_pick_y_m", {})
        self.fixed_pick_y_by_site = feed.get("fixed_pick_y_by_site_m", {})
        self.moving_pick_windows = feed.get("moving_pick_windows_m", {})
        self.intercept_replans = Counter()
        self.regrasp_positions = feed.get("regrasp_positions_m", {})
        self.center.layers = tuple(feed.get("parallel_assembly_layers", ()))
        self.first_pass_missed = set()
        self.retry_lost_placement = any(
            e.entity_id == "feed" and e.parameters.get("retry_lost_placement", False)
            for e in self.definitions
        )
        self.pipeline_active = False
        self.intercepts = {}
        self.skipped_passes = set()
        self.forecast_arms = set()
        inner = tuple(e for e in self.definitions if not e.parameters.get("outer_stock"))
        outer = tuple(e for e in self.definitions if e.parameters.get("outer_stock"))
        self.stock = ContinuousStock(inner, self.episode_seed)
        self.primary_pick_arms = {
            e.entity_id: e.parameters["grasp_arm_id"]
            for e in inner
            if e.entity_id in SITES and e.parameters.get("grasp_arm_id")
        }
        self.outer_stock = None
        if outer:
            outer_feed = next(e for e in inner if e.entity_id == "feed")
            outer_feed = replace(
                outer_feed,
                parameters={**outer_feed.parameters, "wide_stock": True, "outer_only": True},
            )
            self.outer_stock = ContinuousStock((*outer, outer_feed), self.episode_seed + 71)
        self.category = {
            e.entity_id: e.parameters.get("pyramid_kind", e.entity_id.rstrip("0123456789"))
            for e in self.definitions
            if e.entity_id in SITES or e.parameters.get("pyramid_kind")
        }
        self.sites_by_kind = {
            kind: tuple(
                (name, site["position"])
                for name, site in self.sites.items()
                if name.startswith(kind)
            )
            for kind in set(self.category.values())
        }
        xs = [site["position"][0] for site in self.sites.values()]
        self._sites_x_bounds = (min(xs) - 0.036, max(xs) + 0.036)
        self.pick_candidates = {}
        for entity in self.definitions:
            name = entity.entity_id
            arm = entity.parameters.get("grasp_arm_id")
            if name in self.category and arm:
                self.pick_candidates.setdefault((arm, self.category[name]), []).append(name)
        self.assignment = {}
        self.receipts = {}
        self.pick_times = {}
        self.seen_on_belt = set()
        self.reached_work_area = set()
        self.pick_x_range = (0.139, 0.193) if self.stock.wide else None
        self.belt_speed = self.stock.speed_m_s
        try:
            as_float(self.belt_speed, "belt_speed", positive=True)
        except ValueError:
            raise ValueError("The assembly conveyor requires positive belt speed.") from None
        self.assignment_at = None
        self._assembly_cache = None
        self._reached_metrics_cache = None
        self._eval_cache = None
        self._state_fields_cache = None
        self.screen_page_applied = 1
        self._substep_aliases = {}
        self._substep_assembly_meta = {}
        self._substep_clutch_active = False
        self._substep_carry_half_sizes = {}
        self._substep_carry_hands = {}
        self._stock_scan_rows = tuple(
            (
                name,
                self.primary_pick_arms.get(name),
                (
                    self.moving_pick_windows[self.primary_pick_arms[name]][1] + 0.01
                    if self.primary_pick_arms.get(name) in self.moving_pick_windows
                    else (
                        self.fixed_pick_y_by_site.get(
                            name, self.fixed_pick_y[self.primary_pick_arms[name]]
                        )
                        + 0.065
                        if self.primary_pick_arms.get(name) in self.fixed_pick_y
                        else None
                    )
                ),
            )
            for name in self.category
        )

        if feed.get("resume_snapshot_path"):
            self._restore_saved_contacts(
                Path(feed["resume_snapshot_path"]),
                next_order=int(feed.get("resume_next_order", 11)),
                pending=feed.get("resume_pending_sites", ()),
            )

    def _restore_saved_contacts(self, path, *, next_order, pending):
        saved = json.loads(path.read_text())
        saved_conveyor = saved["conveyor"]
        aliases = saved_conveyor["assembly_parts"]
        self.pipeline_parts.update(
            (site, item)
            for site, item in saved_conveyor["pipeline_part_choices"].items()
            if site not in pending
        )
        self.receipts.update(saved_conveyor["pick_arms"])
        self.pick_times.update(saved_conveyor["pick_times_s"])
        self.seen_on_belt.update(self.receipts)
        self.reached_work_area.update(self.receipts)
        self.center.next_order = next_order
        self.page = 4 if next_order == 12 else 3
        active = set(saved["stud_connections"])
        for pair in self.clutch.connections:
            if pair.key not in active:
                continue
            lower = brick_pose(saved["entities"][aliases[pair.lower]])
            upper = brick_pose(saved["entities"][aliases[pair.upper]])
            if not all(stud[3] for stud in peg_measurements(pair, lower, upper)):
                raise ValueError(f"Saved clutch {pair.key} is no longer seated")
            self.clutch.engaged[pair.key] = upper.relative_to(lower)

    def state_fields(self):
        return {
            **super().state_fields(),
            "free_loop": {"by_arm": self.forecasts},
            "conveyor": {
                "speed_m_s": self.belt_speed,
                "infeed_count": len(self.stock.arrivals),
                "return_count": getattr(self.stock, "total_returns", 0),
                "assembly_parts": self.assignment,
                "pick_arms": self.receipts,
                "pick_times_s": self.pick_times,
                "assembly_center_intervals": self.center.intervals,
                "pipeline_part_choices": self.pipeline_parts,
                **(
                    {
                        "compliant_pickups_s": self.carry.pickups,
                        "compliant_retention": self.carry.retained,
                    }
                    if self.carry
                    else {}
                ),
                **(
                    {"station_footprints_cm_bins": self.stock.station_mix}
                    if self.stock.mixed_stock
                    else {}
                ),
            },
        }

    def _assembly_state(self, state):
        pieces = state["entities"]
        now = state["sim_time_s"]
        cached = getattr(self, "_assembly_cache", None)
        if cached is not None and cached[0] == now and cached[1] == id(pieces):
            return cached[2], cached[3]
        if self.assignment_at != now:
            matches = []
            min_sx, max_sx = self._sites_x_bounds
            for entity, kind in self.category.items():
                row = pieces[entity]
                x, y, z = row["position"]
                if min_sx <= x <= max_sx and not row.get("grasped"):
                    for name, (sx, sy, sz) in self.sites_by_kind[kind]:
                        if abs(x - sx) > 0.036 or abs(z - sz) > 0.015:
                            continue
                        planar = hypot(x - sx, y - sy)
                        if planar <= 0.036:
                            matches.append((planar + abs(z - sz), name, entity))
            assigned, used = {}, set()
            for _, name, entity in sorted(matches):
                if name not in assigned and entity not in used:
                    assigned[name] = entity
                    used.add(entity)
            self.assignment = assigned
            self.assignment_at = now
        if not self.assignment:
            aliases = getattr(self, "_identity_site_aliases", None)
            if aliases is None:
                aliases = self._identity_site_aliases = {name: name for name in SITES}
            rows = {name: pieces[name] for name in SITES}
            out_state = {**state, "entities": rows}
            self._assembly_cache = (now, id(pieces), out_state, aliases)
            return out_state, aliases
        used = set(self.assignment.values())
        aliases = {**{name: name for name in SITES if name not in used}, **self.assignment}
        inverse = {actual: name for name, actual in aliases.items()}
        rows = {}
        for name in SITES:
            if name not in aliases:
                rows[name] = {**pieces[name], "position": (0.0, 0.0, -1.0), "support_contact_n": {}}
                continue
            actual = aliases[name]
            row = pieces[actual]
            contacts = row.get("support_contact_n", {})
            rows[name] = {
                **row,
                "support_contact_n": {inverse.get(n, n): f for n, f in contacts.items()},
            }
        out_state = {**state, "entities": rows}
        self._assembly_cache = (now, id(pieces), out_state, aliases)
        return out_state, aliases

    def _observe(self, state):
        # Loose stock can circulate outside the camera, independent of the assembly.
        pass

    def _free_pick_window(self, arm):
        lo, hi = self.moving_pick_windows[arm]
        if self.center.owner not in (None, arm):
            if arm == "left":
                hi = min(hi, -0.17)
            else:
                lo = max(lo, 0.17)
        return lo, hi

    def _moving_intercept(self, arm, y, speed, previous=None):
        lo, hi = self._free_pick_window(arm)
        earliest = max(lo, y + speed * 3.5)
        if previous is not None:
            earliest = max(earliest, previous + 0.023)
        return earliest if earliest <= hi else None

    def _approaches(self, state):
        now = float(state["sim_time_s"])
        for arm in self.forecast_arms:
            name = self.picks[arm]
            row = state["entities"][name]
            x, y, z = row["position"]
            on_belt = (
                0.095 < x < 0.34
                and 0.820 < z < 0.846
                and abs(y) < 1.32
                and (self.pick_x_range is None or self.pick_x_range[0] <= x <= self.pick_x_range[1])
                and (not self.stock.rows or name in self.stock.live)
            )
            moving_pick = arm in self.moving_pick_windows
            speed = self.belt_speed
            if moving_pick:
                speed = round(row["velocity"][1], 5)
                on_belt = on_belt and speed > 0.005
            near, far = {"left": (-0.42, -0.12), "right": (0.06, 0.24)}[arm]
            if self.pipeline_active:
                near, far = {"left": (-0.42, -0.20), "right": (0.18, 0.24)}[arm]
            pass_id = self.stock.loads[name] if self.stock.rows else 1
            key = (arm, name, pass_id)
            # A grasp attempt needs a fresh timing token when the intercept
            # moves, including moves made during the same conveyor pass.
            timing_token = (
                (pass_id, self.intercept_replans[name])
                if arm in self.moving_pick_windows
                else pass_id
            )
            if key in self.skipped_passes:
                continue
            if key not in self.intercepts:
                if arm in self.moving_pick_windows:
                    if not on_belt:
                        continue
                    point = self._moving_intercept(arm, y, speed)
                    if point is None:
                        if y > self.moving_pick_windows[arm][1]:
                            yield (
                                arm,
                                {
                                    "intercept": {
                                        "capture_window_passed": True,
                                        "station_s_m": timing_token,
                                    }
                                },
                            )
                        continue
                    self.intercepts[key] = point
                elif arm in self.fixed_pick_y:
                    if not on_belt:
                        continue
                    self.intercepts[key] = self.fixed_pick_y_by_site.get(
                        name, self.fixed_pick_y[arm]
                    )
                else:
                    if not on_belt or not near - self.belt_speed * 8.0 <= y <= far:
                        continue
                    self.intercepts[key] = min(far, max(near, y + self.belt_speed * 4.6))
            pinch_y = self.intercepts[key]
            arrival = (pinch_y - y) / speed if on_belt else None
            if arrival is None or arrival < -0.58:
                yield (
                    arm,
                    {"intercept": {"capture_window_passed": True, "station_s_m": timing_token}},
                )
                continue
            gx, gy, gz = row.get("grasp_position", row["position"])
            # Preserve the measured opening pickup timing on the right arm.
            use_moving_clearance = arm in self.moving_pick_windows or (
                self.stock.mixed_stock and (arm == "left" or self.center.next_order > 0)
            )
            occupied = any(
                other != name
                and not item.get("grasped")
                and 0.819 < item["position"][2] < 0.851
                and abs(item["position"][0] - x) < 0.048
                and (
                    (
                        (not use_moving_clearance or self.stock.spacing_m >= 0.16)
                        and abs(item["position"][1] - pinch_y) < 0.069
                    )
                    or (
                        self.pipeline_active
                        and abs(
                            item["position"][1] + item["velocity"][1] * max(0.0, arrival) - pinch_y
                        )
                        < 0.061
                    )
                )
                for other, item in state["entities"].items()
            )
            # Mixed stock can move out of the zone while the timed descent is
            # underway. The planner still validates the complete trajectory.
            # Reserve enough lead to finish a 0.8 s descent and start closing
            # before the moving part passes the fingers.
            min_descent_lead = 0.95 if use_moving_clearance else 0.68
            yield (
                arm,
                {
                    "intercept": {
                        "position": (x, pinch_y, z),
                        "grasp_position": (gx, gy + pinch_y - y, gz),
                        "hold_after_arrival": True,
                        "ready_to_descend": (
                            on_belt
                            and not occupied
                            and min_descent_lead <= arrival <= 4.2
                            and self.center.intercept_allowed(arm, pinch_y)
                        ),
                        "arrival_time_s": now + arrival if on_belt and arrival > 0.10 else None,
                        "station_s_m": timing_token,
                    },
                },
            )

    def update(self, state, dt):
        entities = state["entities"]
        if self.stock.rows:
            single_set = self.single_set_only
            receipts = self.receipts
            seen = self.seen_on_belt
            reached = self.reached_work_area
            moving_win = self.moving_pick_windows
            for name, prim_arm, exit_y in self._stock_scan_rows:
                row = entities[name]
                supp = row.get("support_contact_n")
                on_feed = supp is not None and supp.get("feed", 0.0) > 0.001
                pos = row["position"]
                if on_feed:
                    seen.add(name)
                    py = pos[1]
                    if -0.48 <= py <= 0.48:
                        reached.add(name)
                    if single_set and exit_y is not None and py > exit_y and name not in receipts:
                        self.first_pass_missed.add(name)
                arm = row.get("grasped_by")
                if (
                    arm is not None
                    and name in seen
                    and arm in PICK_Y_M
                    and row.get("grasped_source") == "bilateral_contact"
                    and pos[2] >= 0.856
                    and pos[0] >= 0.089
                    and (arm in moving_win or abs(pos[1] - PICK_Y_M[arm]) <= 0.32)
                ):
                    receipts.setdefault(name, arm)
                    self.pick_times.setdefault(name, round(state["sim_time_s"], 3))
        self.forecasts = dict(self._approaches(state)) if self.forecast_arms else {}
        assembly, aliases = self._assembly_state(state)
        clutch_cmds = self._step_clutch(assembly)
        wrenches = (
            tuple(
                replace(command, entity_id=aliases[command.entity_id])
                for command in clutch_cmds
                if command.entity_id in aliases
            )
            if (clutch_cmds and self.assignment)
            else clutch_cmds
        )
        page = self.page
        visuals = ()
        if page != self.screen_page_applied:
            from ruabench.env.scene.scene_types import VisualCommand

            page_clamped = min(max(int(page), 1), len(self.page_textures))
            visuals = (
                VisualCommand(
                    "screen",
                    "page",
                    material_mode="texture",
                    texture_path=self.page_textures[page_clamped - 1],
                    color=(1.0, 1.0, 1.0),
                ),
            )
            self.screen_page_applied = page
        substeps = getattr(self, "_ruabench_decimated_substeps", 1)
        carry_wrenches = (
            ()
            if self.carry is None
            else tuple(
                self.carry.update(
                    state,
                    dt,
                    self.picks,
                    step_wrenches=(substeps <= 1),
                )
            )
        )
        self._substep_sim_time_s = float(state["sim_time_s"])
        self._substep_aliases = aliases
        self._substep_clutch_active = bool(self.clutch.engaged or self.assignment)
        if self._substep_clutch_active:
            asm_entities = assembly["entities"]
            self._substep_assembly_meta = {
                name: (
                    asm_entities[name].get("support_contact_n") or {},
                    bool(asm_entities[name].get("grasped", False)),
                )
                for name in SITES
                if name in asm_entities
            }
        else:
            self._substep_assembly_meta = {}
        if self.carry is not None and self.carry.holds:
            self._substep_carry_half_sizes = {
                hold.name: entities[hold.name]["half_size"]
                for hold in self.carry.holds.values()
                if hold.name in entities
            }
            self._substep_carry_hands = {
                arm: Pose(
                    tuple(state["robots"][arm]["hand_position"]),
                    tuple(state["robots"][arm]["hand_quaternion"]),
                )
                for arm in self.carry.holds
                if arm in state["robots"]
            }
        else:
            self._substep_carry_half_sizes = {}
            self._substep_carry_hands = {}
        outer_commands = self.outer_stock.update(state) if self.outer_stock else ()
        return (*wrenches, *carry_wrenches, *visuals, *self.stock.update(state), *outer_commands)

    def step_substep_forces(self, scene, dt):
        """Apply StudClutch, locator, and compliant BrickCarry wrenches at 200Hz."""
        now = getattr(self, "_substep_sim_time_s", 0.0)
        self._substep_sim_time_s = now + dt
        ox, oy, oz = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
        if getattr(self, "_substep_clutch_active", False):
            aliases = getattr(self, "_substep_aliases", None) or {}
            meta = getattr(self, "_substep_assembly_meta", None) or {}
            rows = {}
            for name in SITES:
                actual = aliases.get(name)
                if actual is None:
                    rows[name] = {
                        "position": (0.0, 0.0, -1.0),
                        "orientation_wxyz": IDENTITY,
                        "rotation": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                        "velocity": (0.0, 0.0, 0.0),
                        "angular_velocity": (0.0, 0.0, 0.0),
                        "support_contact_n": {},
                        "grasped": False,
                    }
                    continue
                obj = scene.get(actual)
                wpos, quat, rot, lin, ang = obj.read_substep_kinematics(dt)
                support, grasped = meta.get(name, ({}, False))
                rows[name] = {
                    "position": (wpos[0] - ox, wpos[1] - oy, wpos[2] - oz),
                    "orientation_wxyz": quat,
                    "rotation": rot,
                    "velocity": lin,
                    "angular_velocity": ang,
                    "support_contact_n": support,
                    "grasped": grasped,
                }
            for cmd in self._step_clutch({"entities": rows, "sim_time_s": now}):
                target_id = aliases.get(cmd.entity_id, cmd.entity_id)
                scene.get(target_id).apply_wrench(cmd.force_n, cmd.torque_nm)
        if self.carry is not None and self.carry.holds:
            robots = getattr(scene, "_ruabench_robots", None) or {}
            half_sizes = getattr(self, "_substep_carry_half_sizes", None) or {}
            cached_hands = getattr(self, "_substep_carry_hands", None) or {}
            for arm, hold in list(self.carry.holds.items()):
                robot = robots.get(arm)
                hand_pose = None
                if robot is not None and hasattr(robot, "read_substep_hand_pose"):
                    live = robot.read_substep_hand_pose()
                    if live is not None:
                        hpos, hquat = live
                        hand_pose = Pose(
                            (hpos[0] - ox, hpos[1] - oy, hpos[2] - oz),
                            hquat,
                        )
                if hand_pose is None:
                    hand_pose = cached_hands.get(arm)
                if hand_pose is None:
                    continue
                obj = scene.get(hold.name)
                wpos, quat, rot, lin, ang = obj.read_substep_kinematics(dt)
                part = {
                    "position": (wpos[0] - ox, wpos[1] - oy, wpos[2] - oz),
                    "orientation_wxyz": quat,
                    "rotation": rot,
                    "velocity": lin,
                    "angular_velocity": ang,
                    "half_size": half_sizes.get(hold.name, (0.016, 0.008, 0.0048)),
                }
                cmd = self.carry.step_hold_wrench(arm, hand_pose, part, dt)
                if cmd is not None:
                    obj.apply_wrench(cmd.force_n, cmd.torque_nm)

    def expert_step(self, step, state):
        arm = step["robot_id"]
        if self.pipeline_parts:
            site = step.get("target_id") if step["skill"] == "slow_press" else step.get("object_id")
            if site in self.pipeline_parts:
                object_key = "target_id" if step["skill"] == "slow_press" else "object_id"
                step = {**step, object_key: self.pipeline_parts[site], "assembly_site": site}
            if "contacts" in step:
                step = {
                    **step,
                    "contacts": [
                        [self.pipeline_parts.get(part, part), links]
                        for part, links in step["contacts"]
                    ],
                }
        if step["skill"] == "grasp" and step.get("support_id") == "feed":
            self.picks[arm] = step["object_id"]
            if step.get("settings", {}).get("route_intercept"):
                self.forecast_arms.add(arm)
            # A cluttered belt leaves parts beside the target. The pinch may
            # brush them; forbidding that contact makes every descent unplannable.
            target = state["entities"][step["object_id"]]["position"]
            near = []
            for name, row in state["entities"].items():
                if name == step["object_id"] or row.get("grasped"):
                    continue
                # A placed brick can be close to the conveyor but is no longer
                # a belt neighbor. Preserve its normal collision checks.
                support = row.get("support_contact_n", {})
                on_feed = (
                    support.get("feed", 0.0) > 0.001
                    if name in self.category
                    else (0.095 < row["position"][0] < 0.35 and 0.815 < row["position"][2] < 0.855)
                )
                if self.restrict_belt_neighbors and not on_feed:
                    continue
                pos = row["position"]
                if 0.80 < pos[2] < 0.86 and hypot(pos[0] - target[0], pos[1] - target[1]) <= 0.22:
                    near.append([name, ["link6", "link7", "link8", "held_object"]])
            # The lift from a side pinch swings link4/link5 through the table
            # slab's collision spheres. Permit that graze or the pick never rises.
            forearm = [
                "fixture:table_slab",
                ["link1", "link2", "link3", "link4", "link5", "link6", "link7", "link8"],
            ]
            step = {
                **step,
                "settings": {**step.get("settings", {}), "track_conveyor_pick": True},
                "contacts": [*step.get("contacts", ()), forearm, *near],
            }
        else:
            self.picks.pop(arm, None)
            self.forecast_arms.discard(arm)
        if step["skill"] == "place":
            step = {
                **step,
                "settings": {**step.get("settings", {}), "retry_placement_without_axis": True},
            }
        return step

    def expert_recover_move_failure(self, step, state, feedback, context):
        if step.get("target_query") != "pyramid_side_turn":
            return None
        part = step["object_id"]
        if not state["entities"][part].get("grasped"):
            return None
        # The normal placement still corrects yaw after acquiring the center.
        # An unreachable optional turn must not discard a verified belt pickup.
        return {
            "skill": "wait",
            "robot_id": step["robot_id"],
            "condition": {"name": "held_bilateral", "object_id": part},
            "timeout_s": 1.0,
        }

    def expert_retry_index(self, state, steps, index, phase):
        if not self.retry_lost_placement or phase not in {"transfer", "prelower", "lower"}:
            return None
        step = steps[index]
        if step.get("skill") != "place":
            return None
        site = step.get("object_id")
        candidate = self.pipeline_parts.get(site)
        if candidate is None or state["entities"][candidate].get("grasped"):
            return None
        if self.place_retries[site] >= 4:
            return None
        for previous in range(index - 1, -1, -1):
            condition = steps[previous].get("condition", {})
            if (
                condition.get("name") == "select_pyramid_brick"
                and condition.get("object_id") == site
            ):
                self.place_retries[site] += 1
                self.pipeline_parts.pop(site)
                return previous
        return None

    def retry_grasp_candidate(self, state, error):
        if not self.stock.rows:
            return False
        arm = state["robot"]["robot_id"]
        name = self.picks.get(arm)
        if self.first_pass_only:
            # A rejected approach can be replanned farther along the same
            # moving brick's first pass, before any jaw-closing failure.
            replan = error and (
                "collision" in error
                or "IK" in error
                or "arrival deadline" in error
                or error == "capture_window_passed"
            )
            if name is None or arm not in self.moving_pick_windows or not replan:
                return False
            key = (arm, name, self.stock.loads[name])
            previous = self.intercepts.get(key)
            item = state["entities"][name]
            speed = round(item["velocity"][1], 5)
            if speed <= 0.005 or item.get("support_contact_n", {}).get("feed", 0.0) <= 0.001:
                return False
            point = self._moving_intercept(arm, item["position"][1], speed, previous)
            if point is None:
                return False
            self.intercepts[key] = point
            self.intercept_replans[name] += 1
            return True
        missed = {
            "capture_window_passed",
            "empty grasp",
            "held object lost two-finger contact",
            "held object slipped within gripper",
            "held object rotated within gripper",
        }
        rejected = error and ("collision" in error or "IK" in error or "arrival deadline" in error)
        if name is None or not (error in missed or rejected):
            return False
        self.skipped_passes.add((arm, name, self.stock.loads[name]))
        return True

    def retarget_conveyor_grasp(self, name, state):
        if self.first_pass_only:
            return None
        arm = state["robot"]["robot_id"]
        key = (arm, name, self.stock.loads[name])
        if self.picks.get(arm) != name:
            return None
        site = next((site for site, part in self.pipeline_parts.items() if part == name), None)
        if site is None:
            return None
        window = self.pipeline_windows[site]
        y = state["entities"][name]["position"][1]
        # The admission window ends upstream of the actual pickup station.
        # Keep a scheduled interception until it expires or actually fails.
        scheduled = self.stock.mixed_stock and key in self.intercepts
        if key not in self.skipped_passes and (scheduled or window[0] <= y <= window[1]):
            return None
        candidate = first_eligible_brick(
            state,
            self.pick_candidates[arm, self.category[site]],
            self.pipeline_parts.values(),
            window,
            -0.20 if arm == "left" else 0.24,
            self.belt_speed,
            self.pick_x_range,
        )
        if candidate is not None:
            self.pipeline_parts[site] = candidate
            self.picks[arm] = candidate
        return candidate

    def _regrasp_position(self, arm, site):
        default = (0.025, -0.34 if arm == "left" else 0.34, DECK_Z_M - 0.0162)
        return tuple(self.regrasp_positions.get(site, default))

    def expert_condition(self, name, state, context, condition):
        if name == "pyramid_brick_ready_to_regrasp":
            site = condition["object_id"]
            item = state["entities"][self.pipeline_parts.get(site, site)]
            target = self._regrasp_position(state["robot"]["robot_id"], site)
            return (
                self._settled(item)
                and hypot(item["position"][0] - target[0], item["position"][1] - target[1]) < 0.009
                and abs(item["position"][2] - target[2]) < 0.002
                and item.get("support_contact_n", {}).get("table", 0.0) > 0.003
                and (
                    not condition.get("check_orientation", False)
                    or abs(
                        sum(
                            a * b
                            for a, b in zip(
                                item["orientation_wxyz"], self.sites[site]["orientation_wxyz"]
                            )
                        )
                    )
                    > 0.994
                )
            )
        if name == "start_pyramid_pipeline":
            self.pipeline_active = True
            return True
        if name == "acquire_pyramid_center":
            arm = state["robot"]["robot_id"]
            peer = "right" if arm == "left" else "left"
            forecast = self.forecasts.get(peer, {}).get("intercept", {})
            station = forecast["grasp_position"][1] if "grasp_position" in forecast else None
            if self.center.acquire(arm, condition["order"], state, station):
                self.page = condition["page"]
                return True
            return False
        if name == "release_pyramid_center":
            return self.center.release(state["robot"]["robot_id"], condition["order"], state)
        if name == "select_pyramid_brick":
            site = condition["object_id"]
            if site in self.pipeline_parts:
                return True
            arm = state["robot"]["robot_id"]
            candidates = (
                (site,) if self.single_set_only else self.pick_candidates[arm, self.category[site]]
            )
            window = tuple(condition["range_m"])
            last_station = -0.20 if arm == "left" else 0.24
            if arm in self.moving_pick_windows:
                # The interception planner determines how far the arm can
                # reach. The legacy pickup-zone endpoint is unused here.
                window = (window[0], self.moving_pick_windows[arm][1])
                last_station = float("inf")
            candidate = first_eligible_brick(
                state,
                candidates,
                self.pipeline_parts.values(),
                window,
                last_station,
                self.belt_speed,
                self.pick_x_range,
            )
            if candidate is None:
                return False
            self.pipeline_parts[site] = candidate
            self.pipeline_windows[site] = tuple(condition["range_m"])
            return True
        if name == "brick_reaches_pick_zone":
            row = state["entities"][condition["object_id"]]
            lo, hi = condition["range_m"]
            force = row.get("support_contact_n", {}).get("feed", 0.0)
            return lo <= row["position"][1] <= hi and force > 0.001
        if name == "belt_near":
            item = state["entities"][condition["object_id"]]
            return abs(item["position"][1] - condition["y_m"]) <= condition.get(
                "tolerance_m", 0.012
            )
        if name == "base_aligned_at_release_height":
            site = condition["object_id"]
            part = state["entities"][self.pipeline_parts.get(site, site)]
            position = part["position"]
            lowered = {**part, "position": (*position[:2], position[2] - condition["height_m"])}
            return (
                part.get("grasped", False)
                # A moving brick can momentarily enter the pose tolerance.
                and (
                    not condition.get("require_still", False)
                    or (
                        hypot(*part["velocity"]) <= 0.025
                        and hypot(*part["angular_velocity"]) <= 0.6
                    )
                )
                and self._at_site(
                    {"entities": {site: lowered}}, site, xy=0.0022, z=0.0025, angle=0.05
                )
            )
        if name == "studs_supported_before_release":
            site = condition["object_id"]
            part = state["entities"][self.pipeline_parts.get(site, site)]
            if not part.get("grasped") or not self._at_site(
                {"entities": {site: part}}, site, xy=0.0022, z=0.0025, angle=0.05
            ):
                return False
            assembly, aliases = self._assembly_state(state)
            upper = brick_pose(part)
            pairs = SUPPORTS[site]
            now = state["sim_time_s"]
            # Use the same recent measured-load window as StudClutch. A seated
            # bonded course can transfer load between its two contacts.
            return bool(pairs) and all(
                pair.lower in aliases
                and pair.key in self.clutch.engaged
                and now - self.clutch.last_support_s.get(pair.key, float("-inf")) <= 0.15
                and all(
                    seated
                    for _, _, _, seated in peg_measurements(
                        pair, brick_pose(assembly["entities"][pair.lower]), upper
                    )
                )
                for pair in pairs
            )
        if name == "base_fit_before_release":
            site = condition["object_id"]
            body = state["entities"][self.pipeline_parts.get(site, site)]
            support = body.get("support_contact_n", {})
            return (
                body.get("grasped", False)
                and sum(support.get(label, 0.0) for label in ("table", "assembly_locators")) > 0.008
                and self._at_site(
                    {"entities": {site: body}},
                    site,
                    xy=max(condition.get("xy_m", 0.0008), 0.0022),
                    z=0.0022,
                    angle=max(condition.get("angle_rad", 0.055), 0.06),
                )
            )
        if name == "held_bilateral":
            return bool(state["entities"][condition["object_id"]].get("grasped"))
        if name in {"studs_engaged", "brick_ready_for_press", "brick_at_site", "base_at_locator"}:
            state, _ = self._assembly_state(state)
            if name == "brick_ready_for_press" and self.pipeline_active:
                site = condition["object_id"]
                part = state["entities"][site]
                relevant = part.get("support_contact_n", {})
                if self.sites[site]["position"][2] <= 0.805:
                    # Fixture or table contact permits a corrective press; installation still
                    # requires the original tight pose and measured seat checks.
                    if (
                        sum(relevant.get(label, 0.0) for label in ("table", "assembly_locators"))
                        > 0.001
                    ):
                        return self._settled(part) and self._at_site(
                            state, site, xy=0.015, z=0.008, angle=0.45
                        )
                elif self._settled(part) and (
                    self._at_site(state, site, xy=0.015, z=0.012, angle=0.45)
                    or self._physically_seated_upper(state, site)
                ):
                    return True
        return super().expert_condition(name, state, context, condition)

    def expert_target(self, name, state, context, step):
        if name == "pyramid_side_turn":
            arm = state["robot"]["robot_id"]
            # Turn side bricks before reserving the center: a hand at |y| = 0.22 m
            # stays outside the shared center through the whole yaw, so the peer
            # can keep placing while this arm prepares its next brick.
            if self.center.owner != arm:
                return (-0.025, -0.22 if arm == "left" else 0.22, 1.015)
            return (-0.025, -0.10 if arm == "left" else 0.10, 1.015)
        if name in {"pyramid_regrasp_position", "pyramid_regrasp_orientation"}:
            site = step.get("assembly_site", step["object_id"])
            target = self._regrasp_position(state["robot"]["robot_id"], site)
            orientation = (
                self.sites[site]["orientation_wxyz"]
                if name == "pyramid_regrasp_orientation"
                else (1.0, 0.0, 0.0, 0.0)
            )
            return {
                "position": target,
                "floor_z": target[2],
                "velocity": (0.0, 0.0, 0.0),
                "placement_orientation_wxyz": orientation,
            }
        if name == "brick_site":
            if "assembly_site" in step:
                step = {**step, "object_id": step["assembly_site"]}
            state, _ = self._assembly_state(state)
        return super().expert_target(name, state, context, step)

    def _press_point(self, state, name):
        state, _ = self._assembly_state(state)
        return super()._press_point(state, name)

    def subtask_progress(self, state, result):
        m = result.metrics
        return {
            "bricks_installed": (45, fraction(m.get("placed", 0), len(SITES))),
            "interfaces_engaged": (
                25,
                fraction(m.get("engaged_pairs", 0), m.get("expected_pairs", 0)),
            ),
            "studs_seated": (20, fraction(m.get("seated_studs", 0), m.get("expected_studs", 0))),
        }

    def _reached_stock_metrics(self):
        n_r = len(self.reached_work_area)
        cached = getattr(self, "_reached_metrics_cache", None)
        if cached is not None and cached[0] == n_r:
            return cached[1]
        d = {
            "required_stock_reached": float(len(self.reached_work_area.intersection(SITES))),
            "spare_stock_reached": float(len(self.reached_work_area.difference(SITES))),
        }
        self._reached_metrics_cache = (n_r, d)
        return d

    def evaluate(self, state):
        assembly, _ = self._assembly_state(state)
        now = float(assembly["sim_time_s"])
        if (
            self.stock.rows
            and not self.assignment
            and not self.clutch.engaged
            and not self.first_pass_missed
            and not self.process.get("failure")
            and self.since is None
            and now < self.next_peg_measurement_s
        ):
            # Fast-path when no brick is assigned to any assembly site yet: verify no default site brick is installed
            any_inst = False
            for name in self.sites:
                if self._installed(assembly, name):
                    any_inst = True
                    break
            if not any_inst:
                key = (
                    len(self.stock.arrivals),
                    getattr(self.stock, "total_returns", 0),
                    len(self.reached_work_area),
                    self._cached_seated_studs,
                    self._cached_max_seam_gap,
                )
                cached = self._eval_cache
                if cached is not None and cached[0] == key:
                    return cached[1]
                res = self._evaluate_full(state, assembly)
                self._eval_cache = (key, res)
                return res
        return self._evaluate_full(state, assembly)

    @measured_progress
    def _evaluate_full(self, state, assembly):
        result = super().evaluate(assembly)
        if not self.stock.rows:
            return result
        counts = dict.fromkeys(PICK_Y_M, 0)
        for name, piece in self.assignment.items():
            arm = self.receipts.get(piece)
            if arm in counts and result.metrics[name]:
                counts[arm] += 1
        metrics = {
            **result.metrics,
            "left_installed": float(counts["left"]),
            "right_installed": float(counts["right"]),
            "belt_speed_m_s": self.belt_speed,
            "pieces_fed": float(len(self.stock.arrivals)),
            "pieces_returned": float(getattr(self.stock, "total_returns", 0)),
            **self._reached_stock_metrics(),
        }
        if self.single_set_only:
            metrics["first_pass_missed"] = float(len(self.first_pass_missed))
        return replace(result, metrics=metrics)
