from dataclasses import replace
from math import atan2, cos, expm1, pi, sin, sqrt, tan

from ruabench.core.layout import Region2D
from ruabench.env.scene.scene_types import configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.clutter import (
    choose_clutter,
    clutter_overlaps,
    layout_clutter,
    record_clutter,
)
from ruabench.task.shared.domain.basket_recovery import (
    BASKET_LAYOUT_DEFAULTS as _BASKET_LAYOUT_DEFAULTS,
)
from ruabench.task.shared.domain.basket_recovery import BasketRecoveryBase, inside_polygon
from ruabench.task.shared.domain.basket_recovery import exit_time as _exit_time

_inside_polygon = inside_polygon


__all__ = ["BasketRecoveryTask", "_exit_time"]

# Timed, independently aimed tabletop projectiles with physical recovery.


class BasketRecoveryTask(BasketRecoveryBase):
    def sample_episode(self, seed):
        self.begin_episode(seed)
        rng = self.rng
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
                entity = replace(
                    entity, asset_id=choice["asset_id"], parameters=dict(choice["parameters"])
                )
            self.selected_asset_paths[entity.entity_id] = entity.parameters.get("usd_path")
            selected.append(entity)
        jitter = self.config.get("initial_position_jitter_xy_m", (0.0, 0.0))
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
            hx, hy = basket_xy_half_size(basket)
            # Keep the receiver outside the firing fan, including a ball-radius margin.
            fan_left = launcher.position[0] - max(
                0.0, basket.position[1] + hy - launcher.position[1]
            ) * tan(self.config.angle_range_rad[1])
            if basket.position[0] + hx + 0.018 + 0.005 < fan_left:
                break
        else:
            raise ValueError("no clear receiver/launcher layout within the configured XY jitter")
        self.initial_positions = {name: list(e.position) for name, e in placed.items()}
        self.position_offsets = {
            name: [e.position[i] - original[name].position[i] for i in range(3)]
            for name, e in placed.items()
        }
        self.definitions = tuple(placed.get(e.entity_id, e) for e in selected)

        self.definitions, decoys = basket_decoys(self.definitions, self.rng, self.config)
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
            # Calibrate the usable window from a fully emerged 36 mm ball.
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
            # A cosine taper speeds up central directions without a zone boundary jump.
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


def basket_xy_half_size(basket):
    w, x, y, z = basket.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
    yaw = atan2(2 * (w * z + x * y), 1 - 2 * (y**2 + z**2))
    hx, hy = basket.parameters["half_size"][:2]
    c, s = abs(cos(yaw)), abs(sin(yaw))
    return c * hx + s * hy, s * hx + c * hy


def basket_decoys(definitions, rng, config):
    settings = layout_clutter(_BASKET_LAYOUT_DEFAULTS, config.get("decoy_layout", {}))
    banks = [e for e in definitions if e.entity_id.startswith("decoy_")]
    ball = [e for e in banks if e.entity_id.startswith("decoy_ball")]
    items = [e for e in banks if e.entity_id.startswith("decoy_item")]
    for pool, bounds in ((ball, settings.ball_count), (items, settings.item_count)):
        if not 0 <= bounds[0] <= bounds[1] <= len(pool):
            raise ValueError("basket decoy count exceeds declared asset bank")
    selected = [
        choose_clutter(e, rng)
        for e in rng.sample(ball, rng.randint(*settings.ball_count))
        + rng.sample(items, rng.randint(*settings.item_count))
    ]
    selected.sort(
        key=lambda e: (
            not e.entity_id.startswith("decoy_ball"),
            -max(e.parameters["half_size"][:2]),
        )
    )
    base = [e for e in definitions if not e.entity_id.startswith("decoy_")]
    basket = next(e for e in base if e.entity_id == "basket")
    launcher = next(e for e in base if e.entity_id == "launcher")
    boxes = [(basket.position[:2], basket_xy_half_size(basket))]
    # The launcher sweeps: reserve its full XY circumradius, not just its unrotated box.
    sweep_radius = sqrt(sum(v * v for v in launcher.parameters["half_size"][:2]))
    boxes.append((launcher.position[:2], (sweep_radius, sweep_radius)))
    basket_half_y = boxes[0][1][1]
    for _layout_attempt in range(64):
        occupied = list(boxes)
        placed = []
        for e in selected:
            h = e.parameters["half_size"]
            half = (h[0], h[1])
            is_ball = e.entity_id.startswith("decoy_ball")
            for _ in range(1000):
                margin = (
                    settings.ball_negative_x_margin_m if is_ball else settings.negative_x_margin_m
                )
                xlo, xhi = settings.x_bounds_m[0] + h[0] + margin, settings.x_bounds_m[1] - h[0]
                ylo, yhi = settings.y_bounds_m[0] + h[1], settings.y_bounds_m[1] - h[1]
                if is_ball:
                    # Keep decoy balls beside the basket, outside the firing corridor.
                    xlo = max(xlo, basket.position[0] - settings.ball_side_spread_m)
                    xhi = min(xhi, basket.position[0] + settings.ball_side_spread_m)
                    ylo = max(
                        ylo, basket.position[1] + basket_half_y + h[1] + settings.ball_side_gap_m[0]
                    )
                    yhi = min(
                        yhi, basket.position[1] + basket_half_y + h[1] + settings.ball_side_gap_m[1]
                    )
                if xlo > xhi or ylo > yhi:
                    break
                x, y = Region2D(xlo, xhi, ylo, yhi).sample_xy(rng)
                angle = max(abs(v) for v in config.angle_range_rad)
                fan_width = max(0, y + h[1] - launcher.position[1]) * tan(angle)
                fan_left, fan_right = (
                    launcher.position[0] - fan_width,
                    launcher.position[0] + fan_width,
                )
                outside_fan = (
                    x + h[0] + settings.launch_clearance_m < fan_left
                    or x - h[0] - settings.launch_clearance_m > fan_right
                )
                if not outside_fan or clutter_overlaps(
                    (x, y), half, occupied, settings.object_clearance_m
                ):
                    continue
                e = replace(
                    e, position=(x, y, config.table_z_m + h[2] + settings.spawn_clearance_m)
                )
                placed.append(e)
                occupied.append(((x, y), half))
                break
            else:
                break
            if len(placed) == 0 or placed[-1].entity_id != e.entity_id:
                break
        if len(placed) == len(selected):
            return tuple(base + placed), record_clutter(placed)
    raise ValueError("Unable to place basket-side decoys outside the launcher sweep and firing fan")
