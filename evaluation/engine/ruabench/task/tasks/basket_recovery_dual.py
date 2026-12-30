"""Dual-ARX5 rolling ball interception and central basket recovery."""

from dataclasses import replace
from math import atan2, cos, expm1, pi, sin, sqrt, tan

from ruabench.core.config import as_vec2
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.task.base import TaskStatus
from ruabench.task.shared.clutter import (
    choose_clutter,
    clutter_overlaps,
    layout_clutter,
    record_clutter,
)
from ruabench.task.shared.domain.basket_recovery import BASKET_LAYOUT_DEFAULTS, BasketRecoveryBase
from ruabench.task.shared.predicates import grasp_contact_n

__all__ = ["BasketRecoveryDualTask"]

# ARX5 link6 +X points along fingers; link7/link8 origins (finger_mid_position)
# sit 0.08657 m from link6 origin, and collision meshes extend +0.0715 m further.
# At vertical downward catch orientation, placing finger_mid_position 0.056 m
# above the 18 mm-radius ball center puts the pinch pad center dead-on the ball
# equator (z=0.818 m) while keeping fingertips ~2.5 mm clear of the tabletop.
_ARX5_CATCH_Z_OFFSET_M = 0.056
_ARX5_LEFT_CATCH_ORI = (0.5, -0.5, 0.5, 0.5)  # Rz(+90 deg) * Ry(+90 deg): +X down, +Y along -X
_ARX5_RIGHT_CATCH_ORI = (0.5, 0.5, 0.5, -0.5)  # Rz(-90 deg) * Ry(+90 deg): +X down, +Y along +X
_ARM_BASES_XY = {"left": (-0.30, -0.24), "right": (-0.30, 0.24)}


class BasketRecoveryDualTask(BasketRecoveryBase):
    expert_conditions_use_shared_contacts = True
    task_id = "BASKET-RECOVER-DUAL-01"
    instruction = (
        "Intercept at least three of the five balls released by the sweeping launcher "
        "using both the left and right arms, and place them in the central basket before the round ends."
    )
    subtask_weights = {"R1": 25, "R2": 25, "R3": 25, "B1": 15, "R4": 10}

    def sample_episode(self, seed):
        self.begin_episode(seed)
        rng = self.rng
        from ruabench.env.scene.scene_types import configured_entities

        source = configured_entities(self.task_id, self.config.entities)
        ball_order = []
        selected = []
        self.selected_asset_paths = {}
        for entity in source:
            choices = entity.parameters.get("asset_choices")
            if choices and not entity.entity_id.startswith("decoy_"):
                if entity.entity_id == "basket":
                    choice = rng.choice(choices)
                elif entity.entity_id.startswith("ball"):
                    if not ball_order:
                        ball_order = list(range(len(choices)))
                        rng.shuffle(ball_order)
                    choice = choices[ball_order.pop()]
                else:
                    choice = rng.choice(choices)
                merged_params = dict(entity.parameters)
                merged_params.pop("asset_choices", None)
                merged_params.update(choice["parameters"])
                entity = replace(entity, asset_id=choice["asset_id"], parameters=merged_params)
            if entity.entity_id.startswith("ball"):
                params = dict(entity.parameters)
                params["grasp_arm_ids"] = ["left", "right"]
                entity = replace(entity, parameters=params)
            self.selected_asset_paths[entity.entity_id] = entity.parameters.get("usd_path")
            selected.append(entity)

        jitter = as_vec2(
            tuple(self.config.get("initial_position_jitter_xy_m", (0.0, 0.0))),
            "initial_position_jitter_xy_m",
        )
        original = {e.entity_id: e for e in selected if e.entity_id in {"basket", "launcher"}}
        for attempt in range(256):
            placed = {
                name: replace(
                    e,
                    position=tuple(
                        e.position[i] + rng.uniform(-jitter[i], jitter[i])
                        if i < 2
                        else e.position[i]
                        for i in range(3)
                    ),
                )
                for name, e in original.items()
            }
            basket, launcher = placed["basket"], placed["launcher"]
            q = basket.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
            yaw = atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            half = basket.parameters["half_size"]
            hx = abs(cos(yaw)) * half[0] + abs(sin(yaw)) * half[1]
            hy = abs(sin(yaw)) * half[0] + abs(cos(yaw)) * half[1]
            # Keep the central receiver outside the firing fan with a ball-radius margin.
            fan_left = launcher.position[0] - max(
                0.0, basket.position[1] + hy - launcher.position[1]
            ) * tan(self.config.angle_range_rad[1])
            if basket.position[0] + hx + 0.018 + 0.008 < fan_left:
                break
        else:
            raise ValueError("no clear receiver/launcher layout within the configured XY jitter")

        self.initial_positions = {name: list(e.position) for name, e in placed.items()}
        self.position_offsets = {
            name: [e.position[i] - original[name].position[i] for i in range(3)]
            for name, e in placed.items()
        }
        self.definitions = tuple(placed.get(e.entity_id, e) for e in selected)
        self.definitions, decoys = self._place_dual_decoys(self.definitions, self.rng)
        self.basket = next(e for e in self.definitions if e.entity_id == "basket")
        self.launcher = next(e for e in self.definitions if e.entity_id == "launcher")

        low, high = self.config.angle_range_rad
        initial = rng.uniform(low, high)
        shots = []
        previous = initial
        order = []
        span = high - low
        bands = (
            (low, low + 0.125 * span),
            (low + 0.4375 * span, low + 0.5625 * span),
            (high - 0.125 * span, high),
        )
        for i in range(self.config.shot_count):
            if i % 3 == 0:
                order = [0, 1, 2]
                rng.shuffle(order)
                if i and order[0] == shots[-1]["sector"]:
                    order[0], order[1] = order[1], order[0]
            sector = order[i % 3]
            a, b = bands[sector]
            candidates = [rng.uniform(a, b) for _ in range(40)]
            angle = next(
                (
                    v
                    for v in candidates
                    if i == 0 or abs(v - previous) >= self.config.minimum_angle_gap_rad
                ),
                max((a, b), key=lambda v: abs(v - previous)),
            )
            previous = angle
            direction = (-sin(angle), cos(angle))
            origin = self.launcher.position
            outlet = self.config.outlet_front_local_y_m + 0.018
            position = [origin[j] + outlet * direction[j] for j in (0, 1)]
            bounds = self.config.pickup_bounds_xy_m
            distances = [
                (bounds[2 * j + int(direction[j] > 0)] - position[j]) / direction[j]
                for j in (0, 1)
                if abs(direction[j]) > 1e-8
            ]
            distance = min(d for d in distances if d > 0)
            calibrated_speed = min(
                self.config.launch_speed_m_s,
                distance * 0.025 / -expm1(-0.025 * self.config.nominal_window_s),
            )
            centre_distance = abs(angle - (low + high) / 2) / (0.125 * span)
            centre_weight = 0.5 * (1 + cos(pi * min(1.0, centre_distance)))
            speed_multiplier = 1 + self.config.get("center_speed_boost", 0.0) * centre_weight
            calibrated_speed *= speed_multiplier
            shots.append(
                {
                    "object_id": f"ball{i}",
                    "time_s": self.config.release_start_s + i * self.config.release_interval_s,
                    "angle_rad": angle,
                    "sector": sector,
                    "speed_m_s": calibrated_speed,
                    "speed_multiplier": speed_multiplier,
                    "assigned_arm": "left" if i % 2 == 0 else "right",
                }
            )
        self.sampled = {
            "seed": seed,
            "selected_asset_paths": dict(self.selected_asset_paths),
            "initial_positions_m": dict(self.initial_positions),
            "position_offsets_m": dict(self.position_offsets),
            "layout_sample_attempts": attempt + 1,
            "initial_yaw_rad": initial,
            "shots": shots,
            "ball_rigid_properties": {f"ball{i}": {"linear_damping": 0.025} for i in range(5)},
            "decoys": decoys,
        }
        self.definitions = tuple(
            replace(e, parameters={**e.parameters, "initial_angle_rad": initial})
            if e.entity_id == "launcher"
            else e
            for e in self.definitions
        )
        self.containment_points = {}
        self.reset_state()

    def _place_dual_decoys(self, definitions, rng):
        settings = layout_clutter(BASKET_LAYOUT_DEFAULTS, self.config.get("decoy_layout", {}))
        banks = [e for e in definitions if e.entity_id.startswith("decoy_")]
        ball = [e for e in banks if e.entity_id.startswith("decoy_ball")]
        items = [e for e in banks if e.entity_id.startswith("decoy_item")]
        selected = [
            choose_clutter(e, rng)
            for e in rng.sample(ball, rng.randint(*settings.ball_count))
            + rng.sample(items, rng.randint(*settings.item_count))
        ]
        base = [e for e in definitions if not e.entity_id.startswith("decoy_")]
        if not selected:
            return tuple(base), []
        basket = next(e for e in base if e.entity_id == "basket")
        launcher = next(e for e in base if e.entity_id == "launcher")
        q = basket.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
        yaw = atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        bh = basket.parameters["half_size"]
        boxes = [
            (
                basket.position[:2],
                (
                    abs(cos(yaw)) * bh[0] + abs(sin(yaw)) * bh[1] + 0.04,
                    abs(sin(yaw)) * bh[0] + abs(cos(yaw)) * bh[1] + 0.04,
                ),
            ),
            (
                launcher.position[:2],
                (
                    sqrt(sum(v * v for v in launcher.parameters["half_size"][:2])) + 0.03,
                    sqrt(sum(v * v for v in launcher.parameters["half_size"][:2])) + 0.03,
                ),
            ),
            # Reserve twin ARX5 bases and pedestals.
            (_ARM_BASES_XY["left"], (0.17, 0.17)),
            (_ARM_BASES_XY["right"], (0.17, 0.17)),
        ]
        max_angle = max(abs(v) for v in self.config.angle_range_rad)
        for _ in range(64):
            occupied = list(boxes)
            placed = []
            for e in selected:
                h = e.parameters["half_size"]
                half = (h[0], h[1])
                for _ in range(800):
                    xlo = settings.x_bounds_m[0] + h[0]
                    xhi = settings.x_bounds_m[1] - h[0]
                    ylo = settings.y_bounds_m[0] + h[1]
                    yhi = settings.y_bounds_m[1] - h[1]
                    x, y = rng.uniform(xlo, xhi), rng.uniform(ylo, yhi)
                    # Keep decoys strictly outside the firing fan and intercept corridor.
                    dy = max(0.0, y + h[1] - launcher.position[1])
                    fan_width = dy * tan(max_angle) + 0.05
                    fan_left = launcher.position[0] - fan_width
                    fan_right = launcher.position[0] + fan_width
                    outside_fan = (
                        x + h[0] + settings.launch_clearance_m < fan_left
                        or x - h[0] - settings.launch_clearance_m > fan_right
                    )
                    if not outside_fan or clutter_overlaps(
                        (x, y), half, occupied, settings.object_clearance_m
                    ):
                        continue
                    e = replace(
                        e,
                        position=(x, y, self.config.table_z_m + h[2] + settings.spawn_clearance_m),
                    )
                    placed.append(e)
                    occupied.append(((x, y), half))
                    break
                else:
                    break
            if len(placed) == len(selected):
                return tuple(base + placed), record_clutter(placed)
        # Deterministic largest-first grid fallback when random packing cannot fit all decoys.
        # Kept strictly after the original 64-attempt loop so previously valid seeds remain identical.
        order = sorted(
            range(len(selected)),
            key=lambda idx: (
                -(
                    selected[idx].parameters["half_size"][0]
                    * selected[idx].parameters["half_size"][1]
                ),
                idx,
            ),
        )
        for step, y_pad in ((0.015, 0.0), (0.008, 0.0), (0.012, 0.12)):
            occupied = list(boxes)
            placed_by_idx = {}
            for idx in order:
                e = selected[idx]
                h = e.parameters["half_size"]
                half = (h[0], h[1])
                xlo = settings.x_bounds_m[0] + h[0]
                xhi = settings.x_bounds_m[1] - h[0]
                ylo = settings.y_bounds_m[0] - y_pad + h[1]
                yhi = settings.y_bounds_m[1] + y_pad - h[1]
                if xlo > xhi or ylo > yhi:
                    break
                nx = max(1, int((xhi - xlo) / step))
                ny = max(1, int((yhi - ylo) / step))
                found = None
                for iy in range(ny + 1):
                    y = ylo if ny == 0 else ylo + (yhi - ylo) * (iy / ny)
                    dy = max(0.0, y + h[1] - launcher.position[1])
                    fan_width = dy * tan(max_angle) + 0.05
                    fan_left = launcher.position[0] - fan_width
                    fan_right = launcher.position[0] + fan_width
                    for ix in range(nx + 1):
                        x = xlo if nx == 0 else xlo + (xhi - xlo) * (ix / nx)
                        outside_fan = (
                            x + h[0] + settings.launch_clearance_m < fan_left
                            or x - h[0] - settings.launch_clearance_m > fan_right
                        )
                        if not outside_fan or clutter_overlaps(
                            (x, y), half, occupied, settings.object_clearance_m
                        ):
                            continue
                        found = (x, y)
                        break
                    if found is not None:
                        break
                if found is None:
                    break
                x, y = found
                placed_by_idx[idx] = replace(
                    e,
                    position=(x, y, self.config.table_z_m + h[2] + settings.spawn_clearance_m),
                )
                occupied.append(((x, y), half))
            if len(placed_by_idx) == len(selected):
                placed = [placed_by_idx[i] for i in range(len(selected))]
                return tuple(base + placed), record_clutter(placed)
        raise ValueError("Unable to place dual-arm decoys outside launcher fan and robot bases")

    def reset_state(self):
        super().reset_state()
        self.caught_by_arm = {"left": set(), "right": set()}
        self.ball_catcher = {}

    def update(self, state, dt):
        commands = super().update(state, dt)
        for name in self.released:
            obj = state["entities"][name]
            by_arm = contact_forces_by_arm(obj)
            owners = [
                arm
                for arm in grasping_arm_ids(obj)
                if arm in self.caught_by_arm and grasp_contact_n(by_arm.get(arm)) > 0.1
            ]
            for arm in owners:
                self.caught.add(name)
                self.caught_by_arm[arm].add(name)
            # Credit exactly one arm per ball on its first unassisted catch outside the basket
            # so a single ball cannot satisfy both arms via handoff or post-delivery touch.
            if (
                len(owners) == 1
                and name not in self.ball_catcher
                and not self.above_receiver(state, name)
            ):
                self.ball_catcher[name] = owners[0]
        return commands

    @staticmethod
    def _catch_orientation(arm_id):
        return _ARX5_LEFT_CATCH_ORI if arm_id == "left" else _ARX5_RIGHT_CATCH_ORI

    def _assigned_arm(self, object_id):
        for shot in self.sampled["shots"]:
            if shot["object_id"] == object_id:
                return shot.get("assigned_arm", "left")
        return "left"

    def _arm_ready_position(self, arm_id):
        lx = self.launcher.position[0]
        if arm_id == "left":
            return [lx, -0.18, self.config.table_z_m + 0.112]
        return [lx, 0.22, self.config.table_z_m + 0.112]

    def _clamp_to_arm_reach(self, arm_id, x, y, *, origin_xy=None, vel_xy=None, max_r=0.495):
        bx, by = _ARM_BASES_XY[arm_id]
        dx, dy = x - bx, y - by
        r = sqrt(dx * dx + dy * dy)
        if r <= max_r or r <= 1e-8:
            return x, y
        # Prefer projecting backward along the ball's trajectory ray so the intercept stays on-track.
        if origin_xy is not None and vel_xy is not None:
            vx, vy = vel_xy
            v2 = vx * vx + vy * vy
            if v2 > 1e-8:
                ox, oy = origin_xy[0] - bx, origin_xy[1] - by
                b = 2.0 * (ox * vx + oy * vy)
                c = ox * ox + oy * oy - max_r * max_r
                disc = b * b - 4.0 * v2 * c
                if disc >= 0.0:
                    s = sqrt(disc)
                    t_candidates = [
                        t for t in ((-b - s) / (2.0 * v2), (-b + s) / (2.0 * v2)) if t > 0.0
                    ]
                    if t_candidates:
                        t_hit = max(t_candidates)
                        hx, hy = origin_xy[0] + vx * t_hit, origin_xy[1] + vy * t_hit
                        if (arm_id == "left" and -0.26 <= hy <= -0.17) or (
                            arm_id == "right" and 0.18 <= hy <= 0.36
                        ):
                            return hx, hy
        scale = max_r / r
        return bx + dx * scale, by + dy * scale

    def _predict_intercept_point(self, state, object_id, arm_id):
        obj = state["entities"][object_id]
        pos = obj["position"]
        vel = obj["velocity"]
        speed_xy = sqrt(vel[0] * vel[0] + vel[1] * vel[1])
        catch_z = self.config.table_z_m + obj["half_size"][2] + _ARX5_CATCH_Z_OFFSET_M
        if speed_xy < 0.01:
            x, y = self._clamp_to_arm_reach(arm_id, pos[0], pos[1])
            return [x, y, catch_z]
        drag = self.sampled["ball_rigid_properties"][object_id]["linear_damping"]
        limits = self.config.pickup_bounds_xy_m
        # Keep both intercept corridors strictly outside the central basket's Y span
        # (basket Y is ~[-0.13, +0.13]) so ARX5's wide link6 housing never clips the basket.
        if arm_id == "left":
            y_min, y_max = -0.22, -0.175
            desired_y = max(
                y_min, min(y_max, max(-0.175, pos[1] + vel[1] * self.config.intercept_lead_s))
            )
        else:
            y_min, y_max = 0.185, 0.34
            desired_y = max(
                y_min, min(y_max, max(0.22, pos[1] + vel[1] * self.config.intercept_lead_s))
            )
        if vel[1] > 0.02 and desired_y > pos[1]:
            dy = desired_y - pos[1]
            lead = dy / vel[1]
        else:
            horizon = min(self.config.intercept_lead_s, 0.7 * self.urgency(state, object_id))
            lead = -expm1(-drag * horizon) / drag if drag else horizon
        x_pred = pos[0] + vel[0] * lead
        y_pred = pos[1] + vel[1] * lead
        x_clamped = min(limits[1] - 0.005, max(limits[0] + 0.005, x_pred))
        y_clamped = min(y_max, max(y_min, y_pred))
        x_clamped, y_clamped = self._clamp_to_arm_reach(
            arm_id, x_clamped, y_clamped, origin_xy=pos[:2], vel_xy=vel[:2]
        )
        return [x_clamped, y_clamped, catch_z]

    def expert_step(self, step, state):
        robot = state["robot"]
        arm_id = robot.get("robot_id", "left")
        if step.get("skill") == "move" and not step.get("keep_orientation", False):
            if "orientation_wxyz" not in step and "goal" not in step:
                step = {**step, "orientation_wxyz": list(self._catch_orientation(arm_id))}
        return step

    def expert_targets(self, selector, state, completed, context):
        if selector != "arm_launched_balls":
            return super().expert_targets(selector, state, completed, context)
        arm_id = state["robot"]["robot_id"]
        stable = [n for n in self.released if self.recovered(state, n)]
        left_ok = any(self.ball_catcher.get(n) == "left" for n in stable)
        right_ok = any(self.ball_catcher.get(n) == "right" for n in stable)
        done = (len(stable) >= self.config.required_count and left_ok and right_ok) or state[
            "sim_time_s"
        ] >= self.config.timeout_s
        if done:
            return [], True

        targets = []
        for n in sorted(
            self.released - self.missed - set(completed), key=lambda k: self.urgency(state, k)
        ):
            if self.recovered(state, n):
                continue
            if n in self.caught:
                continue
            assigned = self._assigned_arm(n)
            obj = state["entities"][n]
            # Primary ownership: left catches even shots upstream, right catches odd shots downstream.
            # Backup: if an even shot slips past y > 0.04 ungrasped, right may intercept it.
            if assigned != arm_id:
                if not (
                    arm_id == "right"
                    and obj["position"][1] > 0.04
                    and not obj.get("grasped", False)
                ):
                    continue
            # Wait only until the ball has rolled ~2 cm down the barrel so its measured
            # velocity vector is stable; intercept targets always lie well outside the housing.
            head = state["entities"]["launcher"]
            local_y = sum(
                (obj["position"][i] - head["position"][i]) * head["rotation"][i][1]
                for i in range(3)
            )
            if local_y <= self.config.outlet_local_m[1] + 0.02:
                continue
            if abs(obj["position"][2] - self.config.table_z_m - obj["half_size"][2]) > 0.015:
                continue
            # Do not chase a ball that already passed this arm's intercept corridor.
            if arm_id == "left" and obj["position"][1] > -0.17:
                continue
            if arm_id == "right" and obj["position"][1] > 0.35:
                continue
            intercept = self._predict_intercept_point(state, n, arm_id)
            targets.append(
                {
                    "key": n,
                    "object_id": n,
                    "intercept_position_m": intercept,
                }
            )
        return targets, done

    def _basket_slot_xy(self, state, arm_id, object_id=None):
        basket = state["entities"]["basket"]
        # Basket is rotated +90 deg about Z, so basket local X runs along world +Y.
        if arm_id == "left":
            # Left arm uses -Y slot first, then center slot.
            prior_left = len(
                [
                    n
                    for n in self.caught_by_arm["left"]
                    if n != object_id and self.recovered(state, n)
                ]
            )
            local_x = -0.055 if prior_left == 0 else 0.0
        else:
            # Right arm uses +Y slot first, then +0.025 slot.
            prior_right = len(
                [
                    n
                    for n in self.caught_by_arm["right"]
                    if n != object_id and self.recovered(state, n)
                ]
            )
            local_x = 0.055 if prior_right == 0 else 0.025
        return (
            basket["position"][0] + local_x * basket["rotation"][0][0],
            basket["position"][1] + local_x * basket["rotation"][1][0],
        )

    def expert_target(self, name, state, context, step):
        arm_id = state["robot"]["robot_id"]
        if name == "arm_ready_pose":
            return self._arm_ready_position(arm_id)
        if name == "ball_intercept":
            obj = state["entities"][step["object_id"]]
            catch_z = self.config.table_z_m + obj["half_size"][2] + _ARX5_CATCH_Z_OFFSET_M
            if sqrt(sum(v * v for v in obj["velocity"][:2])) < 0.01:
                return [obj["position"][0], obj["position"][1], catch_z]
            key = f"intercept_{arm_id}_{step['object_id']}"
            cached = context.setdefault(
                key,
                {
                    "point": list(step["position_m"]),
                    "velocity": list(obj["velocity"][:2]),
                },
            )
            before, current = cached["velocity"], obj["velocity"][:2]
            norms = sqrt(sum(v * v for v in before) * sum(v * v for v in current))
            passed = (
                sum((obj["position"][i] - cached["point"][i]) * current[i] for i in (0, 1)) > 0.01
            )
            if passed or (
                norms > 1e-8 and sum(a * b for a, b in zip(before, current)) / norms < 0.992
            ):
                cached["point"] = self._predict_intercept_point(state, step["object_id"], arm_id)
                cached["velocity"] = list(current)
            return list(cached["point"])
        if name == "ball_lift":
            obj = state["entities"][step["object_id"]]
            # Lift cleanly off table while pulling slightly inward toward basket for comfortable IK.
            lift_x = min(obj["position"][0], 0.08)
            return [lift_x, obj["position"][1], self.config.table_z_m + 0.16]
        if name == "basket_approach_pose":
            slot = context.get(f"basket_slot_{arm_id}")
            if slot is None:
                slot = self._basket_slot_xy(state, arm_id, step.get("object_id"))
            sx, sy = slot
            rim_z = self.config.table_z_m + self.basket.parameters["opening_z_m"]
            return [sx, sy, rim_z + 0.11]
        if name == "basket_drop_pose":
            sx, sy = self._basket_slot_xy(state, arm_id, step.get("object_id"))
            context[f"basket_slot_{arm_id}"] = (sx, sy)
            rim_z = self.config.table_z_m + self.basket.parameters["opening_z_m"]
            # Release right above rim so fingers stay clear of basket walls and ball drops straight in.
            return [sx, sy, rim_z + 0.085]
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        arm_id = state["robot"]["robot_id"]
        if name == "basket_clear":
            other = "right" if arm_id == "left" else "left"
            other_pos = state["robots"][other]["finger_mid_position"]
            basket = state["entities"]["basket"]["position"]
            return abs(other_pos[0] - basket[0]) > 0.16 or abs(other_pos[1] - basket[1]) > 0.16
        if name == "ball_held":
            obj = state["entities"][condition["object_id"]]
            by_arm = contact_forces_by_arm(obj)
            arm_force = by_arm.get(arm_id) or (obj.get("contact_force_n") or {})
            return (
                arm_id in grasping_arm_ids(obj)
                and min(arm_force.get("left_finger_n", 0), arm_force.get("right_finger_n", 0)) > 0.1
            )
        if name == "ball_lifted":
            obj = state["entities"][condition["object_id"]]
            return (
                self.expert_condition("ball_held", state, context, condition)
                and obj["position"][2] > self.config.table_z_m + 0.06
            )
        if name == "intercept_ready":
            obj = state["entities"][condition["object_id"]]
            finger = state["robot"]["finger_mid_position"]
            target_z = obj["position"][2] + _ARX5_CATCH_Z_OFFSET_M
            if abs(finger[2] - target_z) > 0.005:
                return False
            delta = [obj["position"][i] - finger[i] for i in (0, 1)]
            velocity = obj["velocity"][:2]
            speed = sqrt(sum(v * v for v in velocity))
            if speed < 0.01:
                return sqrt(sum(v * v for v in delta)) < 0.012
            along = sum(delta[i] * velocity[i] for i in (0, 1)) / speed
            across = abs(delta[0] * velocity[1] - delta[1] * velocity[0]) / speed
            closing_distance = max(0.0, state["robot"]["finger_gap"] - 2 * obj["half_size"][0])
            # Account for 1-2 control ticks of skill-switch latency plus physical finger travel.
            lead = 0.08 + closing_distance / condition["closing_speed_m_s"]
            key = f"intercept_armed_{arm_id}_{condition['object_id']}"
            now = state["sim_time_s"]
            if -speed * lead <= along <= 0.006 and across < 0.010:
                context[key] = now
                return True
            # Keep condition latched across a single 50 ms motion-cancel tick.
            armed_at = context.get(key)
            if (
                armed_at is not None
                and now - armed_at <= 0.12
                and along <= 0.018
                and across < 0.012
            ):
                return True
            return False
        if name == "recovered":
            return self.recovered(state, condition["object_id"])
        return super().expert_condition(name, state, context, condition)

    def check_subtasks(self, state):
        now = state["sim_time_s"]
        stable = sorted(name for name in self.released if self.recovered(state, name))
        left_recovered = sorted(n for n in stable if self.ball_catcher.get(n) == "left")
        right_recovered = sorted(n for n in stable if self.ball_catcher.get(n) == "right")
        both_arms = bool(left_recovered) and bool(right_recovered)
        self._score_metrics = {
            "released_count": len(self.released),
            "recovered_count": len(stable),
            "recovered_ids": stable,
            "required_count": self.config.required_count,
            "missed_count": len(self.missed),
            "caught_count": len(self.caught),
            "left_caught_count": sum(1 for arm in self.ball_catcher.values() if arm == "left"),
            "right_caught_count": sum(1 for arm in self.ball_catcher.values() if arm == "right"),
            "left_recovered_count": len(left_recovered),
            "right_recovered_count": len(right_recovered),
            "both_arms_recovered": float(both_arms),
        }
        enough = len(stable) >= self.config.required_count and self.basket_ready(state)
        self.since = (now if self.since is None else self.since) if enough else None
        complete = self.since is not None and now - self.since >= self.config.required_dwell_s
        checks = {f"R{i}": len(stable) >= i for i in range(1, 4)}
        checks["B1"] = both_arms or len(stable) >= self.config.required_count
        checks["R4"] = complete
        failure = ""
        if not complete:
            if now >= self.config.timeout_s:
                failure = "round_finished"
            elif state["entities"]["basket"]["position"][2] < 0.6:
                failure = "basket_lost"
        return checks, failure

    def verify(self, state, checked):
        checks, failure = checked
        if checks["R4"]:
            return TaskStatus.SUCCESS, "three_balls_recovered_bimanual"
        return (TaskStatus.FAILURE, failure) if failure else (TaskStatus.RUNNING, "")

    def state_fields(self):
        fields = super().state_fields()
        fields["launcher_recovery"]["caught_by_arm"] = {
            arm: sorted(ids) for arm, ids in self.caught_by_arm.items()
        }
        fields["launcher_recovery"]["ball_catcher"] = dict(self.ball_catcher)
        return fields

    def video_labels(self, state):
        stable = [n for n in self.released if self.recovered(state, n)]
        left_n = sum(1 for n in stable if self.ball_catcher.get(n) == "left")
        right_n = sum(1 for n in stable if self.ball_catcher.get(n) == "right")
        next_time = next(
            (s["time_s"] for s in self.sampled["shots"] if s["object_id"] not in self.released),
            None,
        )
        return (
            f"Dual-Arm Basket Recovery (3/5 balls, both arms) | t={state['sim_time_s']:.1f}s",
            f"Released: {len(self.released)}/5 | In basket: {len(stable)}/3 (L:{left_n}, R:{right_n}) | Missed: {len(self.missed)}",
            f"Next release: {next_time if next_time is not None else 'none'}s | Deadline: {self.config.timeout_s:.0f}s",
        )
