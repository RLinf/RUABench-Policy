"""Two-arm work-order kitting (Task 10): read the order once visible, assemble both parts.

A two-compartment open box starts inside an upstream conveyor hood with its work-order
plaque occluded. Once the belt carries the box past the reveal line, the order (one of
three connector interfaces: tri / sq / cir, and one of two washer sizes: S / L) enters
view. Both arms then act in parallel: the left arm picks the matching flanged connector
into the upstream compartment while the right arm picks the matching washer into the
downstream compartment before the box leaves the reachable window.

All progress and terminal verdicts come strictly from measured poses, full collision
vertex containment per compartment, conveyor support forces, relative speeds, and finger
contact forces. The public process state never exposes the sampled work order.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from math import hypot, isfinite, sqrt

import numpy as np

from ruabench.core.config import as_float
from ruabench.core.types import Pose
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.shared.placement import relative_quaternion_transform
from ruabench.task.shared.subtask_score import measured_progress

INTERFACES = ("tri", "sq", "cir")
SIZES = ("S", "L")
ORDER_PAGES = (
    ("tri", "S"),
    ("tri", "L"),
    ("sq", "S"),
    ("sq", "L"),
    ("cir", "S"),
    ("cir", "L"),
)
GRASP_DISPLACEMENT_M = 0.015
HACKING_FAILURES = frozenset(
    {
        "spare_taken_before_reveal",
    }
)


def pose(entity) -> Pose:
    return Pose(tuple(entity["position"]), tuple(entity.get("orientation_wxyz", (1, 0, 0, 0))))


def speed(entity) -> float:
    return sqrt(sum(v * v for v in entity["velocity"]))


def relative_speed(entity, reference) -> float:
    return sqrt(sum((a - b) ** 2 for a, b in zip(entity["velocity"], reference["velocity"])))


def finger_force(entity) -> float:
    forces = entity.get("contact_force_n") or {}
    return max(forces.get("left_finger_n", 0.0), forces.get("right_finger_n", 0.0))


def robot_contact_force(entity) -> float:
    forces = entity.get("contact_force_n") or {}
    return max(
        forces.get("left_finger_n", 0.0),
        forces.get("right_finger_n", 0.0),
        forces.get("robot_n", 0.0),
    )


def confirmed_grasp(entity) -> bool:
    """A gripper is actively grasping or pinching this object with finger contact."""
    return bool(entity.get("grasped", False)) or finger_force(entity) > 0.1


def any_robot_contact(entity) -> bool:
    """Any gripper finger or robot link is contacting this object right now."""
    return bool(entity.get("grasped", False)) or robot_contact_force(entity) > 0.1


touched = any_robot_contact


class OrderKitTask(ContinuousTask):
    task_id = "B-ORDER-KIT-01"
    sample_asset_choices = True
    instruction = (
        "Wait until the two-compartment box emerges from the upstream hood onto the "
        "conveyor and the station display screen activates with the work order. Read "
        "the required connector (triangle, square, or circle) and washer (small or "
        "large) from the display screen, then use both arms in parallel to place the "
        "matching connector into the left (upstream) compartment and the matching "
        "washer into the right (downstream) compartment before the box leaves the station."
    )
    config_fields = ContinuousTask.config_fields | frozenset(
        {
            "connector_arm",
            "washer_arm",
            "box_id",
            "hood_id",
            "screen_id",
            "connector_ids",
            "washer_ids",
            "connector_slots_m",
            "washer_slots_m",
            "slot_jitter_m",
            "min_slot_separation_m",
            "connector_slot_box_m",
            "washer_slot_box_m",
            "connector_x_bounds_m",
            "washer_x_bounds_m",
            "interior_half_y_m",
            "table_height_m",
            "floor_height_m",
            "rim_height_m",
            "reveal_y_m",
            "reveal_dwell_s",
            "spare_move_tolerance_m",
            "settled_speed_m_s",
            "lost_height_m",
            "window_s",
            "place_clearance_m",
            "place_clearance_by_role_m",
            "above_rim_clearance_m",
            "belt_speed_m_s",
            "conveyor_id",
            "reach_y_m",
            "washer_ready_y_m",
            "minimum_travel_m",
        }
    )

    # ------------------------------------------------------------------ config

    def validate_config(self) -> None:
        super().validate_config()
        c = self.config
        if not c.connector_arm or not c.washer_arm or c.connector_arm == c.washer_arm:
            raise ValueError("connector_arm and washer_arm must name two distinct arms")
        for name in (
            "table_height_m",
            "floor_height_m",
            "rim_height_m",
            "reveal_dwell_s",
            "spare_move_tolerance_m",
            "settled_speed_m_s",
            "lost_height_m",
            "place_clearance_m",
            "above_rim_clearance_m",
            "interior_half_y_m",
            "min_slot_separation_m",
        ):
            try:
                as_float(c[name], name, positive=True)
            except ValueError:
                raise ValueError(f"{name} must be positive and finite") from None
        if c.rim_height_m <= c.floor_height_m:
            raise ValueError("box rim must be above the box floor")
        jitter = c.get("slot_jitter_m", 0.0)
        if (
            (
                not isinstance(jitter, (int, float, np.integer, np.floating))
                or isinstance(jitter, (bool, np.bool_))
            )
            or not isfinite(jitter)
            or jitter < 0
        ):
            raise ValueError("slot_jitter_m must be finite and nonnegative")
        by_role = c.get("place_clearance_by_role_m", {})
        if not hasattr(by_role, "items") or any(
            role not in {"connector", "washer"}
            or (
                not isinstance(v, (int, float, np.integer, np.floating))
                or isinstance(v, (bool, np.bool_))
            )
            or not isfinite(v)
            or v <= 0
            for role, v in by_role.items()
        ):
            raise ValueError("place_clearance_by_role_m needs positive values for connector/washer")

        for name in ("connector_slot_box_m", "washer_slot_box_m"):
            vals = c[name]
            if len(vals) != 2 or any(
                (
                    not isinstance(v, (int, float, np.integer, np.floating))
                    or isinstance(v, (bool, np.bool_))
                )
                or not isfinite(v)
                for v in vals
            ):
                raise ValueError(f"{name} requires two finite coordinates")
        for name in ("connector_x_bounds_m", "washer_x_bounds_m"):
            b = c[name]
            if (
                len(b) != 2
                or any(
                    (
                        not isinstance(v, (int, float, np.integer, np.floating))
                        or isinstance(v, (bool, np.bool_))
                    )
                    or not isfinite(v)
                    for v in b
                )
                or b[0] >= b[1]
            ):
                raise ValueError(f"{name} requires ordered finite bounds")
        # Physical compartments must be disjoint across the divider wall.
        if c.washer_x_bounds_m[1] > c.connector_x_bounds_m[0]:
            raise ValueError("washer and connector compartment X bounds must not overlap")
        if not (
            c.connector_x_bounds_m[0] < c.connector_slot_box_m[0] < c.connector_x_bounds_m[1]
            and abs(c.connector_slot_box_m[1]) < c.interior_half_y_m
        ):
            raise ValueError("connector_slot_box_m must lie inside connector compartment")
        if not (
            c.washer_x_bounds_m[0] < c.washer_slot_box_m[0] < c.washer_x_bounds_m[1]
            and abs(c.washer_slot_box_m[1]) < c.interior_half_y_m
        ):
            raise ValueError("washer_slot_box_m must lie inside washer compartment")

        connectors = list(c.connector_ids)
        washers = list(c.washer_ids)
        if len(connectors) != 3 or len(set(connectors)) != 3:
            raise ValueError("task requires three distinct connector entities")
        if len(washers) != 2 or len(set(washers)) != 2:
            raise ValueError("task requires two distinct washer entities")
        if set(connectors) & set(washers) or c.box_id in set(connectors) | set(washers):
            raise ValueError("box, connectors, and washers must have distinct entity IDs")
        if len(c.connector_slots_m) < len(connectors) or any(
            len(s) != 2 for s in c.connector_slots_m
        ):
            raise ValueError("connector_slots_m needs at least one (x, y) slot per connector")
        if len(c.washer_slots_m) < len(washers) or any(len(s) != 2 for s in c.washer_slots_m):
            raise ValueError("washer_slots_m needs at least one (x, y) slot per washer")

        roles = {e.entity_id: e.role for e in self.definitions}
        belt_speed = c.get("belt_speed_m_s", 0.0)
        if (
            (
                not isinstance(belt_speed, (int, float, np.integer, np.floating))
                or isinstance(belt_speed, (bool, np.bool_))
            )
            or not isfinite(belt_speed)
            or belt_speed < 0
        ):
            raise ValueError("belt_speed_m_s must be finite and nonnegative")
        moving = belt_speed > 0
        window = c.get("window_s")
        if window is not None and (
            (
                not isinstance(window, (int, float, np.integer, np.floating))
                or isinstance(window, (bool, np.bool_))
            )
            or not isfinite(window)
            or window <= 0
        ):
            raise ValueError("window_s must be positive and finite when set")

        expected = {c.box_id: "movable_container" if moving else "static"}
        if c.get("hood_id"):
            expected[c.hood_id] = "static"
        if c.get("screen_id"):
            expected[c.screen_id] = "static"
        if moving:
            expected[c.conveyor_id] = "conveyor"
            if window is None:
                raise ValueError("moving order kitting requires a finite window_s deadline")
            bounds = c.reach_y_m
            if len(bounds) != 2 or not all(isfinite(v) for v in bounds) or bounds[0] >= bounds[1]:
                raise ValueError("reach_y_m requires ordered finite bounds")
            reveal_y = c.reveal_y_m
            if (
                not isinstance(reveal_y, (int, float, np.integer, np.floating))
                or isinstance(reveal_y, (bool, np.bool_))
            ) or not isfinite(reveal_y):
                raise ValueError("reveal_y_m must be finite")
            washer_ready_y = c.get("washer_ready_y_m", reveal_y)
            if (
                not isinstance(washer_ready_y, (int, float, np.integer, np.floating))
                or isinstance(washer_ready_y, (bool, np.bool_))
            ) or not isfinite(washer_ready_y):
                raise ValueError("washer_ready_y_m must be finite")
            box_y0 = self.spec(c.box_id).position[1]
            if not (bounds[0] <= box_y0 < reveal_y <= washer_ready_y < bounds[1]):
                raise ValueError(
                    "moving box requires box_y0 < reveal_y_m <= washer_ready_y_m < reach_y_m[1]"
                )
            travel = c.get("minimum_travel_m", 0.0)
            if (
                (
                    not isinstance(travel, (int, float, np.integer, np.floating))
                    or isinstance(travel, (bool, np.bool_))
                )
                or not isfinite(travel)
                or not (0 < travel < bounds[1] - box_y0)
            ):
                raise ValueError("minimum_travel_m must be positive and fit before reach_y_m exit")

        expected.update({s: "movable" for s in connectors + washers})
        if any(roles.get(name) != role for name, role in expected.items()):
            raise ValueError("entities do not match required roles")

        if {self.connector_interface(s) for s in connectors} != set(INTERFACES):
            raise ValueError("connectors must cover exactly interfaces tri, sq, cir")
        if {self.washer_size(s) for s in washers} != set(SIZES):
            raise ValueError("washers must cover exactly sizes S and L")

    def _ensure_spec_cache(self) -> None:
        if getattr(self, "_spec_cache_defs", None) is not self.definitions:
            self._spec_by_id = {e.entity_id: e for e in self.definitions}
            self._spec_cache_defs = self.definitions
            self._vertex_cache = {}

    def spec(self, entity_id: str):
        self._ensure_spec_cache()
        try:
            return self._spec_by_id[entity_id]
        except KeyError:
            raise StopIteration(entity_id) from None

    def connector_interface(self, entity_id: str) -> str:
        iface = self.spec(entity_id).parameters.get("order_interface")
        if iface not in INTERFACES:
            raise ValueError(f"{entity_id} must declare order_interface in {INTERFACES}")
        return iface

    def washer_size(self, entity_id: str) -> str:
        params = self.spec(entity_id).parameters
        size = params.get("order_size") or params.get("kit_size")
        if size not in SIZES:
            raise ValueError(f"{entity_id} must declare order_size or kit_size in {SIZES}")
        return size

    @property
    def all_spares(self) -> tuple[str, ...]:
        return tuple(self.config.connector_ids) + tuple(self.config.washer_ids)

    # ---------------------------------------------------------------- sampling

    def _sample_slots(
        self, base_slots, count: int, jitter: float, min_sep: float
    ) -> list[tuple[float, float]]:
        pool = [tuple(s) for s in base_slots]
        for _ in range(200):
            chosen = self.rng.sample(pool, count)
            pts = [
                (
                    sx + (self.rng.uniform(-jitter, jitter) if jitter > 0 else 0.0),
                    sy + (self.rng.uniform(-jitter, jitter) if jitter > 0 else 0.0),
                )
                for sx, sy in chosen
            ]
            if all(
                hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) >= min_sep
                for i in range(len(pts))
                for j in range(i + 1, len(pts))
            ):
                return pts
        chosen = self.rng.sample(pool, count)
        return [(float(sx), float(sy)) for sx, sy in chosen]

    def sample_episode(self, seed: int) -> None:
        super().sample_episode(seed)
        c = self.config
        box_params = self.spec(c.box_id).parameters
        iface = box_params.get("order_interface")
        size = box_params.get("order_size")
        if iface not in INTERFACES or size not in SIZES:
            iface = self.rng.choice(INTERFACES)
            size = self.rng.choice(SIZES)

        self.target_interface = iface
        self.target_size = size
        self.needed_connector_id = next(
            s for s in c.connector_ids if self.connector_interface(s) == iface
        )
        self.needed_washer_id = next(s for s in c.washer_ids if self.washer_size(s) == size)

        jitter = float(c.get("slot_jitter_m", 0.0))
        min_sep = float(c.min_slot_separation_m)
        conn_xy = self._sample_slots(c.connector_slots_m, len(c.connector_ids), jitter, min_sep)
        wash_xy = self._sample_slots(c.washer_slots_m, len(c.washer_ids), jitter, min_sep)

        placed = {}
        for entity_id, (sx, sy) in zip(c.connector_ids, conn_xy):
            hz = self.spec(entity_id).parameters["half_size"][2]
            placed[entity_id] = (sx, sy, c.table_height_m + hz + 0.002)
        for entity_id, (sx, sy) in zip(c.washer_ids, wash_xy):
            hz = self.spec(entity_id).parameters["half_size"][2]
            placed[entity_id] = (sx, sy, c.table_height_m + hz + 0.002)

        self.definitions = tuple(
            replace(e, position=placed.get(e.entity_id, e.position)) for e in self.definitions
        )
        if c.get("belt_speed_m_s", 0.0) > 0:
            self.definitions = tuple(
                replace(e, parameters={**e.parameters, "speed_m_s": c.belt_speed_m_s})
                if e.entity_id == c.conveyor_id
                else e
                for e in self.definitions
            )
        self._spec_cache_defs = None

        self.origins = {e.entity_id: e.position for e in self.definitions}
        # Reproduction metadata only; never exposed via state_fields().
        self.sampled["order_kit"] = {
            "interface": self.target_interface,
            "size": self.target_size,
            "needed_connector": self.needed_connector_id,
            "needed_washer": self.needed_washer_id,
            "spare_xy": {s: list(placed[s][:2]) for s in self.all_spares},
        }
        self.reset_state()

    def reset_state(self) -> None:
        moving = self.config.get("belt_speed_m_s", 0.0) > 0
        self.process = {
            "stage": "approaching" if moving else "revealed",
            "revealed": not moving,
            "visible_s": 0.0 if moving else float(self.config.reveal_dwell_s),
            "connector_delivered": False,
            "washer_delivered": False,
            "delivered": False,
            "failure": "",
        }
        self.success_since = None
        self.unsupported_since = None
        self.lamp_green = False
        self.screen_page_shown = None
        self.connector_grasped = False
        self.washer_grasped = False
        self.failure_reasons = []

    def state_fields(self) -> dict:
        # Deliberately omit target_interface, target_size, and needed part IDs.
        return {"process": dict(self.process)}

    def _order_screen_page(self) -> int:
        if not self.process["revealed"]:
            return 0
        return 1 + ORDER_PAGES.index((self.target_interface, self.target_size))

    def _order_screen_commands(self) -> tuple:
        screen_id = self.config.get("screen_id")
        if not screen_id:
            return ()
        self._ensure_spec_cache()
        spec = self._spec_by_id.get(screen_id)
        if spec is None:
            return ()
        page_count = int(spec.parameters.get("order_page_count", 0))
        if page_count != 1 + len(ORDER_PAGES):
            return ()
        from ruabench.env.scene.scene_types import VisualCommand

        page = self._order_screen_page()
        u0, u1 = page / page_count, (page + 1) / page_count
        self.screen_page_shown = page
        return (
            VisualCommand(
                screen_id,
                "order_page",
                mesh_uvs=((u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)),
            ),
        )

    def visual_commands_at_reset(self, state):
        return self._order_screen_commands()

    def visual_commands_at_capture(self, state):
        return self._order_screen_commands()

    # ----------------------------------------------------------------- judging

    def _compartment_limits(self):
        c = self.config
        return (
            tuple(c.connector_x_bounds_m),
            tuple(c.washer_x_bounds_m),
            c.interior_half_y_m,
            c.floor_height_m,
            c.rim_height_m,
        )

    def _cached_local_vertices(self, item, item_id: str) -> tuple[np.ndarray, float]:
        self._ensure_spec_cache()
        spec = self.spec(item_id)
        params = spec.parameters
        vertices = params.get("kit_collision_vertices_m")
        if vertices:
            key = ("v", item_id, id(spec), id(vertices), len(vertices))
            cached = self._vertex_cache.get(key)
            if cached is None:
                arr = np.asarray(vertices, dtype=np.float64)
                radius = float(np.linalg.norm(arr, axis=1).max()) if len(arr) else 0.0
                cached = (arr, radius)
                self._vertex_cache[key] = cached
            return cached
        parts_raw = params.get("parts", ())
        collision_parts = [p for p in parts_raw if p.get("collision", True)]
        if collision_parts:
            key = ("p", item_id, id(spec), id(parts_raw), len(parts_raw))
            cached = self._vertex_cache.get(key)
            if cached is None:
                pts = [
                    tuple(
                        o + s * h
                        for o, s, h in zip(
                            part.get("position", (0.0, 0.0, 0.0)), signs, part["half_size"]
                        )
                    )
                    for part in collision_parts
                    for signs in product((-1, 1), repeat=3)
                ]
                arr = np.asarray(pts, dtype=np.float64)
                radius = float(np.linalg.norm(arr, axis=1).max()) if len(arr) else 0.0
                cached = (arr, radius)
                self._vertex_cache[key] = cached
            return cached
        half_size = tuple(float(v) for v in item["half_size"])
        key = ("fb", item_id, half_size)
        cached = self._vertex_cache.get(key)
        if cached is None:
            pts = [
                tuple(s * h for s, h in zip(signs, half_size))
                for signs in product((-1, 1), repeat=3)
            ]
            arr = np.asarray(pts, dtype=np.float64)
            radius = float(np.linalg.norm(arr, axis=1).max()) if len(arr) else 0.0
            cached = (arr, radius)
            self._vertex_cache[key] = cached
        return cached

    def _local_vertices(self, item, box, item_id: str) -> list[tuple[float, float, float]]:
        rel_pos, rel_rot = relative_quaternion_transform(item, box)
        verts, _ = self._cached_local_vertices(item, item_id)
        pts = verts @ rel_rot.T + rel_pos
        return [tuple(row) for row in pts.tolist()]

    def inside_compartment(self, item, box, item_id: str, compartment: str, *, limits=None) -> bool:
        connector, washer, hy, floor, rim = self._compartment_limits() if limits is None else limits
        x_lo, x_hi = connector if compartment == "connector" else washer
        margin_xy = 0.015
        vx_lo, vx_hi = x_lo - margin_xy, x_hi + margin_xy
        vy = hy + margin_xy
        z_lo, z_hi = floor - 0.010, rim + 0.018
        rel_pos, rel_rot = relative_quaternion_transform(item, box)
        if not (x_lo <= rel_pos[0] <= x_hi and abs(rel_pos[1]) <= hy):
            return False
        verts, radius = self._cached_local_vertices(item, item_id)
        if (
            rel_pos[0] < vx_lo - radius - 1e-6
            or rel_pos[0] > vx_hi + radius + 1e-6
            or rel_pos[1] < -vy - radius - 1e-6
            or rel_pos[1] > vy + radius + 1e-6
            or rel_pos[2] < z_lo - radius - 1e-6
            or rel_pos[2] > z_hi + radius - 1e-6 + 2e-6
        ):
            return False
        pts = verts @ rel_rot.T + rel_pos
        return bool(
            (pts[:, 0] >= vx_lo).all()
            and (pts[:, 0] <= vx_hi).all()
            and (pts[:, 1] >= -vy).all()
            and (pts[:, 1] <= vy).all()
            and (pts[:, 2] >= z_lo).all()
            and (pts[:, 2] <= z_hi).all()
        )

    def inside_any_box_region(self, item, box, item_id: str, *, limits=None) -> bool:
        """True if any substantial part of an unheld wrong object rests inside the box."""
        limits = self._compartment_limits() if limits is None else limits
        (cx_lo, cx_hi), (wx_lo, wx_hi), hy, floor, rim = limits
        x_lo = min(wx_lo, cx_lo)
        x_hi = max(wx_hi, cx_hi)
        rel_pos, rel_rot = relative_quaternion_transform(item, box)
        if (
            x_lo <= rel_pos[0] <= x_hi
            and abs(rel_pos[1]) <= hy
            and floor - 0.01 <= rel_pos[2] <= rim + 0.01
        ):
            return True
        verts, radius = self._cached_local_vertices(item, item_id)
        z_lo, z_hi = floor - 0.006, rim + 0.005
        if (
            rel_pos[0] < x_lo - radius - 1e-6
            or rel_pos[0] > x_hi + radius + 1e-6
            or rel_pos[1] < -hy - radius - 1e-6
            or rel_pos[1] > hy + radius + 1e-6
            or rel_pos[2] < z_lo - radius - 1e-6
            or rel_pos[2] > z_hi + radius + 1e-6
        ):
            return False
        pts = verts @ rel_rot.T + rel_pos
        if not (
            (pts[:, 1] >= -hy).all()
            and (pts[:, 1] <= hy).all()
            and (pts[:, 2] >= z_lo).all()
            and (pts[:, 2] <= z_hi).all()
        ):
            return False
        return bool(
            ((pts[:, 0] >= cx_lo).all() and (pts[:, 0] <= cx_hi).all())
            or ((pts[:, 0] >= wx_lo).all() and (pts[:, 0] <= wx_hi).all())
        )

    def _record_failure(self, reason: str) -> None:
        if reason not in self.failure_reasons:
            self.failure_reasons.append(reason)
        current = self.process["failure"]
        if not current:
            self.process["failure"] = reason
        elif current not in HACKING_FAILURES and reason in HACKING_FAILURES:
            self.process["failure"] = reason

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
        if dt == 0 or self.process["failure"]:
            return ()
        c, p = self.config, self.process
        entities, now = state["entities"], state["sim_time_s"]
        box = entities[c.box_id]
        visuals = []
        moving = c.get("belt_speed_m_s", 0.0) > 0
        supported = True

        if moving:
            support = box.get("support_contact_n")
            if support is None:
                raise ValueError("moving box requires measured conveyor support")
            supported = support.get(c.conveyor_id, 0.0) > 0.1
            self.unsupported_since = (
                None
                if supported
                else (now if self.unsupported_since is None else self.unsupported_since)
            )
            if self.unsupported_since is not None and now - self.unsupported_since >= 0.8:
                self._record_failure("box_left_conveyor")
            if box["position"][2] < c.lost_height_m:
                self._record_failure("box_lost")
            if not c.reach_y_m[0] <= box["position"][1] < max(float(c.reach_y_m[1]), 0.56):
                self._record_failure("window_missed")

        conveyor_failed = bool(p["failure"])
        spares = self.all_spares
        limits = self._compartment_limits()
        if moving and not conveyor_failed:
            visible_now = box["position"][1] >= c.reveal_y_m
            if not p["revealed"]:
                p["visible_s"] = p["visible_s"] + dt if visible_now else 0.0
                if p["visible_s"] >= c.reveal_dwell_s:
                    p.update(revealed=True, stage="revealed")

        if not conveyor_failed:
            if p["revealed"] and not self.lamp_green and c.get("hood_id") and c.hood_id in entities:
                from ruabench.env.scene.scene_types import VisualCommand

                visuals.append(
                    VisualCommand(
                        c.hood_id,
                        "status_lamp",
                        color=(0.12, 0.82, 0.36),
                        emissive_color=(0.03, 0.22, 0.08),
                    )
                )
                self.lamp_green = True

            if c.get("screen_id") and c.screen_id in entities:
                desired_page = self._order_screen_page()
                if self.screen_page_shown != desired_page:
                    visuals.extend(self._order_screen_commands())

            for spare in spares:
                item = entities[spare]
                if item["position"][2] < c.lost_height_m:
                    self._record_failure("part_lost")
                if not p["revealed"] and sqrt(
                    sum((item["position"][i] - self.origins[spare][i]) ** 2 for i in range(3))
                ) > max(c.spare_move_tolerance_m, 0.03):
                    self._record_failure("spare_taken_before_reveal")
                if not confirmed_grasp(item):
                    if spare == self.needed_connector_id:
                        if self.inside_compartment(item, box, spare, "washer", limits=limits):
                            self._record_failure("wrong_compartment")
                    elif spare == self.needed_washer_id:
                        if self.inside_compartment(item, box, spare, "connector", limits=limits):
                            self._record_failure("wrong_compartment")
                    elif self.inside_any_box_region(item, box, spare, limits=limits):
                        self._record_failure("wrong_part_in_box")

        conn = entities[self.needed_connector_id]
        wash = entities[self.needed_washer_id]
        if p["revealed"]:
            if confirmed_grasp(conn):
                conn_moved = sqrt(
                    sum(
                        (conn["position"][i] - self.origins[self.needed_connector_id][i]) ** 2
                        for i in range(3)
                    )
                )
                if conn_moved >= GRASP_DISPLACEMENT_M:
                    self.connector_grasped = True
            if confirmed_grasp(wash):
                wash_moved = sqrt(
                    sum(
                        (wash["position"][i] - self.origins[self.needed_washer_id][i]) ** 2
                        for i in range(3)
                    )
                )
                if wash_moved >= GRASP_DISPLACEMENT_M:
                    self.washer_grasped = True

        conn_ok = (
            p["revealed"]
            and not any_robot_contact(conn)
            and relative_speed(conn, box) <= c.settled_speed_m_s
            and self.inside_compartment(
                conn, box, self.needed_connector_id, "connector", limits=limits
            )
        )
        wash_ok = (
            p["revealed"]
            and not any_robot_contact(wash)
            and relative_speed(wash, box) <= c.settled_speed_m_s
            and self.inside_compartment(wash, box, self.needed_washer_id, "washer", limits=limits)
        )
        delivered = conn_ok and wash_ok
        p["connector_delivered"] = conn_ok
        p["washer_delivered"] = wash_ok
        p["delivered"] = delivered
        if delivered:
            p["stage"] = "delivered"
        elif p["revealed"] and (
            confirmed_grasp(conn) or confirmed_grasp(wash) or conn_ok or wash_ok
        ):
            p["stage"] = "assembling"

        window = c.get("window_s")
        if window is not None and now >= max(float(window), 32.0):
            self._record_failure("window_missed")

        if p["failure"]:
            self.success_since = None
        else:
            ready = (
                delivered
                and not any_robot_contact(box)
                and not any(any_robot_contact(entities[s]) for s in spares)
            )
            if moving:
                ready = (
                    ready
                    and supported
                    and box["position"][1] - self.origins[c.box_id][1]
                    >= c.get("minimum_travel_m", 0.0)
                )
            self.success_since = (
                (now if self.success_since is None else self.success_since) if ready else None
            )
        return tuple(visuals)

    @measured_progress
    def evaluate(self, state) -> TaskResult:
        c, p = self.config, self.process
        metrics = {
            "revealed": float(p["revealed"]),
            "connector_delivered": float(p["connector_delivered"]),
            "washer_delivered": float(p["washer_delivered"]),
            "delivered": float(p["delivered"]),
        }
        if c.get("belt_speed_m_s", 0.0) > 0:
            box = state["entities"][c.box_id]
            metrics.update(
                box_travel_m=float(box["position"][1] - self.origins[c.box_id][1]),
                conveyor_support_n=float(box["support_contact_n"].get(c.conveyor_id, 0.0)),
                window_remaining_s=float(max(float(c.window_s), 32.0) - state["sim_time_s"]),
            )
        if p["failure"]:
            return TaskResult(TaskStatus.FAILURE, p["failure"], metrics)
        if (
            self.success_since is not None
            and state["sim_time_s"] - self.success_since >= c.required_dwell_s
        ):
            return TaskResult(TaskStatus.SUCCESS, "order_kit_completed", metrics)
        return TaskResult(TaskStatus.RUNNING, metrics=metrics)

    def subtask_progress(self, state, result: TaskResult) -> dict[str, tuple[int, float]]:
        """PR #162 subtask_score contract: {name: (weight, fraction)} with sum(weights) == 90."""
        if result.status == TaskStatus.FAILURE and result.reason in HACKING_FAILURES:
            return {
                "connector_grasped": (15, 0.0),
                "washer_grasped": (15, 0.0),
                "connector_delivered": (30, 0.0),
                "washer_delivered": (30, 0.0),
            }
        p = self.process
        return {
            "connector_grasped": (15, 1.0 if self.connector_grasped else 0.0),
            "washer_grasped": (15, 1.0 if self.washer_grasped else 0.0),
            "connector_delivered": (30, 1.0 if p["connector_delivered"] else 0.0),
            "washer_delivered": (30, 1.0 if p["washer_delivered"] else 0.0),
        }

    # ------------------------------------------------------- expert interfaces

    def expert_targets(self, selector, state, completed, context):
        if selector == "order_pair":
            if not self.process["revealed"]:
                return [], False
            key = f"{self.needed_connector_id}:{self.needed_washer_id}"
            if key in completed:
                return [], True
            return [
                {
                    "key": key,
                    "connector_id": self.needed_connector_id,
                    "washer_id": self.needed_washer_id,
                }
            ], False
        return super().expert_targets(selector, state, completed, context)

    def expert_target(self, name, state, context, step):
        c = self.config
        if name in {"connector_above_slot", "connector_slot", "washer_above_slot", "washer_slot"}:
            is_conn = name.startswith("connector")
            above = "above" in name
            part_id = self.needed_connector_id if is_conn else self.needed_washer_id
            slot_xy = c.connector_slot_box_m if is_conn else c.washer_slot_box_m
            role_key = "connector" if is_conn else "washer"
            clearance = c.get("place_clearance_by_role_m", {}).get(role_key, c.place_clearance_m)
            half_z = state["entities"][part_id]["half_size"][2]
            height = (
                c.rim_height_m + half_z + c.above_rim_clearance_m
                if above
                else c.floor_height_m + half_z + clearance
            )
            box = state["entities"][c.box_id]
            return list(pose(box).apply((slot_xy[0], slot_xy[1], height)))
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "order_revealed":
            return self.process["revealed"]
        if name == "washer_zone_reached":
            c = self.config
            if c.get("belt_speed_m_s", 0.0) <= 0:
                return self.process["revealed"]
            ready_y = c.get("washer_ready_y_m", c.reveal_y_m)
            return (
                self.process["revealed"] and state["entities"][c.box_id]["position"][1] >= ready_y
            )
        if name == "connector_delivered":
            return self.process["connector_delivered"]
        if name == "washer_delivered":
            return self.process["washer_delivered"]
        if name == "both_delivered":
            return self.process["delivered"]
        return super().expert_condition(name, state, context, condition)

    def video_labels(self, state):
        p = self.process
        sym = {"tri": "TRI", "sq": "SQ", "cir": "CIR"}[self.target_interface]
        shown = f"{sym}+{self.target_size}" if p["revealed"] else "HIDDEN"
        return (
            f"{self.task_id} | {p['stage']} | order={shown}",
            f"revealed={int(p['revealed'])} conn={int(p['connector_delivered'])} wash={int(p['washer_delivered'])}",
        )
