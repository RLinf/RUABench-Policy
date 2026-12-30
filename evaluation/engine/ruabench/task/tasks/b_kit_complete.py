"""Two-arm kit completion: read kit spec, open box, add missing part, close lid.

The box holds one part, either a screw or a washer, in size S (blue) or L (yellow).
A display screen shows the required matching kit pair (e.g. yellow screw + yellow nut)
for the episode. One arm opens the hinged lid; only then may the other arm take the
complementary part (same size, opposite kind) from four spares on the table and put
it in the box. Finally, the lid arm closes the lid and both arms release cleanly.

Which part is in the box and where each spare lies are sampled from the seed.
Progress and the verdict use measured poses, the measured lid angle and
measured finger contacts. Expert stage never decides success.

The stationary configuration is a debugging baseline. The moving variant adds
a dynamic box, a parent-bound passive hinge and measured conveyor support.
"""

from dataclasses import replace
from itertools import product
from math import cos, isfinite, sin, sqrt

import numpy as np

from ruabench.core.config import as_float
from ruabench.core.types import Pose
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.shared.placement import relative_quaternion_transform
from ruabench.task.shared.subtask_score import measured_progress

KINDS = ("screw", "washer")
SIZES = ("S", "L")
SCREEN_PAGE_BY_SIZE = {"L": 0, "S": 1}
GRASP_DISPLACEMENT_M = 0.015
HACKING_FAILURES = frozenset(
    {
        "spare_taken_before_reveal",
    }
)


def pose(entity):
    return Pose(tuple(entity["position"]), tuple(entity.get("orientation_wxyz", (1, 0, 0, 0))))


def speed(entity):
    return sqrt(sum(v * v for v in entity["velocity"]))


def relative_speed(entity, reference):
    return sqrt(sum((a - b) ** 2 for a, b in zip(entity["velocity"], reference["velocity"])))


def finger_force(entity):
    forces = entity.get("contact_force_n") or {}
    return max(forces.get("left_finger_n", 0.0), forces.get("right_finger_n", 0.0))


def robot_contact_force(entity):
    forces = entity.get("contact_force_n") or {}
    return max(
        forces.get("left_finger_n", 0.0),
        forces.get("right_finger_n", 0.0),
        forces.get("robot_n", 0.0),
    )


def confirmed_grasp(entity):
    """A gripper is actively grasping or pinching this object with finger contact."""
    return bool(entity.get("grasped", False)) or finger_force(entity) > 0.1


def any_robot_contact(entity):
    """Any gripper finger or robot link is contacting this object right now."""
    return bool(entity.get("grasped", False)) or robot_contact_force(entity) > 0.1


touched = any_robot_contact


def complement(kind, size):
    return ("washer" if kind == "screw" else "screw"), size


class KitCompleteTask(ContinuousTask):
    task_id = "B-KIT-COMPLETE-01"
    instruction = (
        "Check the display screen for the required matching kit. Open the box "
        "lid with one arm and inspect what is inside. With the other arm, pick "
        "the missing complementary part from the table and place it inside the "
        "box, then close the box lid and release cleanly."
    )
    config_fields = ContinuousTask.config_fields | frozenset(
        {
            "support_arm",
            "pick_arm",
            "kit_part_id",
            "spare_ids",
            "box_id",
            "lid_id",
            "kit_slot_box_m",
            "fill_slot_box_m",
            "spare_slots_m",
            "table_height_m",
            "interior_half_size_m",
            "floor_height_m",
            "rim_height_m",
            "lid_open_angle_rad",
            "lid_closed_angle_rad",
            "lid_follow_lookahead_s",
            "reveal_dwell_s",
            "spare_move_tolerance_m",
            "settled_speed_m_s",
            "lost_height_m",
            "window_s",
            "place_clearance_m",
            "place_clearance_by_kind_m",
            "belt_speed_m_s",
            "conveyor_id",
            "reach_y_m",
            "minimum_travel_m",
            "require_lid_support",
        }
    )

    # ------------------------------------------------------------------ config

    def validate_config(self):
        super().validate_config()
        c = self.config
        if not c.support_arm or not c.pick_arm or c.support_arm == c.pick_arm:
            raise ValueError("lid support and part pick require distinct named arms")
        for name in (
            "table_height_m",
            "floor_height_m",
            "rim_height_m",
            "lid_open_angle_rad",
            "reveal_dwell_s",
            "spare_move_tolerance_m",
            "settled_speed_m_s",
            "lost_height_m",
            "place_clearance_m",
        ):
            try:
                as_float(c[name], name, positive=True)
            except ValueError:
                raise ValueError(f"{name} must be positive and finite") from None
        lid_closed = c.get("lid_closed_angle_rad", 0.08)
        if (
            (
                not isinstance(lid_closed, (int, float, np.integer, np.floating))
                or isinstance(lid_closed, (bool, np.bool_))
            )
            or not isfinite(lid_closed)
            or not 0 < lid_closed < c.lid_open_angle_rad
        ):
            raise ValueError(
                "lid_closed_angle_rad must be positive, finite and below lid_open_angle_rad"
            )
        lookahead = c.get("lid_follow_lookahead_s", 0.0)
        if (
            (
                not isinstance(lookahead, (int, float, np.integer, np.floating))
                or isinstance(lookahead, (bool, np.bool_))
            )
            or not isfinite(lookahead)
            or lookahead < 0
        ):
            raise ValueError("lid_follow_lookahead_s must be finite and nonnegative")
        if c.rim_height_m <= c.floor_height_m:
            raise ValueError("box rim must be above the box floor")
        clearances = c.get("place_clearance_by_kind_m", {})
        if not hasattr(clearances, "items") or any(
            kind not in KINDS
            or (
                not isinstance(value, (int, float, np.integer, np.floating))
                or isinstance(value, (bool, np.bool_))
            )
            or not isfinite(value)
            or value <= 0
            for kind, value in clearances.items()
        ):
            raise ValueError(
                "place_clearance_by_kind_m needs positive finite values for known kinds"
            )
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
        for name, length in (
            ("kit_slot_box_m", 2),
            ("fill_slot_box_m", 2),
            ("interior_half_size_m", 2),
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
        if min(c.interior_half_size_m) <= 0:
            raise ValueError("box interior must have positive size")
        spares = list(c.spare_ids)
        if len(spares) != 4 or len(set(spares)) != 4 or c.kit_part_id in spares:
            raise ValueError("task needs four distinct spares and a separate kit part")
        if len(c.spare_slots_m) != len(spares) or any(len(s) != 2 for s in c.spare_slots_m):
            raise ValueError("each spare needs one table slot (x, y)")
        roles = {e.entity_id: e.role for e in self.definitions}
        belt_speed = c.get("belt_speed_m_s", 0)
        if (
            (
                not isinstance(belt_speed, (int, float, np.integer, np.floating))
                or isinstance(belt_speed, (bool, np.bool_))
            )
            or not isfinite(belt_speed)
            or belt_speed < 0
        ):
            raise ValueError("belt speed must be finite and nonnegative")
        moving = belt_speed > 0
        expected = {
            c.box_id: "movable_container" if moving else "static",
            c.lid_id: "mechanism",
            c.kit_part_id: "movable",
        }
        if moving:
            expected[c.conveyor_id] = "conveyor"
            if window is None or not isfinite(c.belt_speed_m_s):
                raise ValueError("moving kits require finite belt speed and a deadline")
            bounds = c.reach_y_m
            if len(bounds) != 2 or not all(isfinite(v) for v in bounds) or bounds[0] >= bounds[1]:
                raise ValueError("reach_y_m requires ordered finite bounds")
            if not bounds[0] <= self.spec(c.box_id).position[1] < bounds[1]:
                raise ValueError("box must start inside the work window")
            if self.spec(c.lid_id).parameters.get("hinge_parent") != c.box_id:
                raise ValueError("moving lid must be physically bound to its box")
            travel = c.get("minimum_travel_m", 0)
            if (
                (
                    not isinstance(travel, (int, float, np.integer, np.floating))
                    or isinstance(travel, (bool, np.bool_))
                )
                or not isfinite(travel)
                or not 0 < travel < bounds[1] - self.spec(c.box_id).position[1]
            ):
                raise ValueError("minimum_travel_m must fit inside the work window")
        expected.update({s: "movable" for s in spares})
        if any(roles.get(name) != role for name, role in expected.items()):
            raise ValueError("box, lid, kit part and spares must have their declared roles")
        screen = next((e for e in self.definitions if e.entity_id == "order_screen"), None)
        if screen is not None:
            if screen.role != "static":
                raise ValueError("order_screen must have role static")
            if screen.parameters.get("order_page_count", 0) < len(SIZES):
                raise ValueError("order_screen must provide at least one page per kit size")
        types = {self.part_type(s) for s in spares}
        if types != {(k, s) for k in KINDS for s in SIZES}:
            raise ValueError("spares must be exactly one of each kind and size")

    def _ensure_spec_cache(self):
        if getattr(self, "_spec_cache_defs", None) is not self.definitions:
            self._spec_by_id = {e.entity_id: e for e in self.definitions}
            self._spec_cache_defs = self.definitions
            self._vertex_cache = {}

    def spec(self, entity_id):
        self._ensure_spec_cache()
        try:
            return self._spec_by_id[entity_id]
        except KeyError:
            raise StopIteration(entity_id) from None

    def part_type(self, entity_id):
        parameters = self.spec(entity_id).parameters
        kind, size = parameters.get("kit_kind"), parameters.get("kit_size")
        if kind not in KINDS or size not in SIZES:
            raise ValueError(f"{entity_id} must declare kit_kind and kit_size")
        return kind, size

    # ---------------------------------------------------------------- sampling

    def sample_episode(self, seed):
        super().sample_episode(seed)
        c = self.config
        spares = list(c.spare_ids)
        # 1. Which of the four part types is already in the box.
        source = self.spec(self.rng.choice(spares))
        present = (source.parameters["kit_kind"], source.parameters["kit_size"])
        needed_type = complement(*present)
        needed = next(s for s in spares if self.part_type(s) == needed_type)
        # 2. Which table slot each spare lies in.
        slots = [tuple(s) for s in c.spare_slots_m]
        self.rng.shuffle(slots)
        box = self.spec(c.box_id).position
        placed = {}
        for spare, slot in zip(spares, slots):
            half_z = self.spec(spare).parameters["half_size"][2]
            placed[spare] = (slot[0], slot[1], c.table_height_m + half_z + 0.002)
        kit_half_z = source.parameters["half_size"][2]
        box_orientation = tuple(
            self.spec(c.box_id).parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
        )
        placed[c.kit_part_id] = Pose(tuple(box), box_orientation).apply(
            (
                c.kit_slot_box_m[0],
                c.kit_slot_box_m[1],
                c.floor_height_m + kit_half_z + 0.002,
            )
        )
        # The kit part takes the model of the sampled type, keeping its own
        # task-side parameters such as contact declarations.
        own = dict(self.spec(c.kit_part_id).parameters)
        for key in (
            "usd_path",
            "half_size",
            "parts",
            "mass_kg",
            "grasp_local_offset_m",
            "kit_kind",
            "kit_size",
            "kit_collision_vertices_m",
        ):
            if key in source.parameters:
                own[key] = source.parameters[key]
            else:
                own.pop(key, None)
        own["initial_orientation_wxyz"] = box_orientation
        self.definitions = tuple(
            replace(
                e,
                position=placed.get(e.entity_id, e.position),
                **(
                    {"asset_id": source.asset_id, "parameters": own}
                    if e.entity_id == c.kit_part_id
                    else {}
                ),
            )
            for e in self.definitions
        )
        if c.get("belt_speed_m_s", 0) > 0:
            self.definitions = tuple(
                replace(e, parameters={**e.parameters, "speed_m_s": c.belt_speed_m_s})
                if e.entity_id == c.conveyor_id
                else e
                for e in self.definitions
            )
        self._spec_cache_defs = None
        self.belt_marks = next(
            (
                e.parameters.get("parts", ())
                for e in self.definitions
                if e.entity_id == "belt_marks"
            ),
            (),
        )
        screen = next((e for e in self.definitions if e.entity_id == "order_screen"), None)
        self.order_page_count = int(screen.parameters.get("order_page_count", 0)) if screen else 0
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.present_type = present
        self.needed_id = needed
        # Recorded for reproduction only; never exposed through state_fields.
        self.sampled["kit"] = {
            "present": list(present),
            "needed": needed,
            "spare_slots": {s: list(placed[s][:2]) for s in spares},
        }
        self.reset_state()

    def reset_state(self):
        self.process = {
            "stage": "closed",
            "revealed": False,
            "open_s": 0.0,
            "delivered": False,
            "lid_closed": False,
            "failure": "",
        }
        self.success_since = None
        self.unsupported_since = None
        self.lid_unsupported_since = None
        self.last_visual_s = -1.0
        self.needed_grasped = False
        self.failure_reasons = []
        self._screen_page_shown = None

    def state_fields(self):
        # The needed part is deliberately absent: it must be read from the box.
        return {"process": dict(self.process)}

    # --------------------------------------------------------------- screen UI

    def _order_screen_commands(self, *, force=False):
        if not getattr(self, "order_page_count", 0):
            return ()
        size = self.present_type[1]
        page = SCREEN_PAGE_BY_SIZE[size]
        if not force and self._screen_page_shown == page:
            return ()
        self._screen_page_shown = page
        u0 = page / self.order_page_count
        u1 = (page + 1) / self.order_page_count
        return (
            VisualCommand(
                "order_screen",
                "order_page",
                mesh_uvs=((u0, 0), (u1, 0), (u1, 1), (u0, 1)),
            ),
        )

    def visual_commands_at_reset(self, state):
        return self._order_screen_commands(force=True)

    def visual_commands_at_capture(self, state):
        return self._order_screen_commands(force=True)

    # ----------------------------------------------------------------- judging

    def _cached_local_vertices(self, item, item_id=None) -> tuple[np.ndarray, float]:
        self._ensure_spec_cache()
        if item_id is not None:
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
                                part.get("position", (0, 0, 0)), signs, part["half_size"]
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
        key = ("fb", half_size)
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

    def _box_limits(self):
        c = self.config
        hx, hy = c.interior_half_size_m
        return hx, hy, c.floor_height_m, c.rim_height_m

    def inside_box(self, item, box, item_id=None, *, limits=None):
        hx, hy, floor, rim = self._box_limits() if limits is None else limits
        rel_pos, rel_rot = relative_quaternion_transform(item, box)
        if not (abs(rel_pos[0]) <= hx and abs(rel_pos[1]) <= hy):
            return False
        vx, vy = hx + 0.015, hy + 0.015
        verts, radius = self._cached_local_vertices(item, item_id)
        z_lo, z_hi = floor - 0.010, rim + 0.018
        if (
            rel_pos[0] < -vx - radius - 1e-6
            or rel_pos[0] > vx + radius + 1e-6
            or rel_pos[1] < -vy - radius - 1e-6
            or rel_pos[1] > vy + radius + 1e-6
            or rel_pos[2] < z_lo - radius - 1e-6
            or rel_pos[2] > z_hi + radius + 1e-6
        ):
            return False
        pts = verts @ rel_rot.T + rel_pos
        return bool(
            (pts[:, 0] >= -vx).all()
            and (pts[:, 0] <= vx).all()
            and (pts[:, 1] >= -vy).all()
            and (pts[:, 1] <= vy).all()
            and (pts[:, 2] >= z_lo).all()
            and (pts[:, 2] <= z_hi).all()
        )

    def wrong_part_intrudes_box(self, item, box, item_id=None, *, limits=None):
        """True if an unheld wrong part rests inside or intrudes into the box cavity."""
        hx, hy, floor, rim = self._box_limits() if limits is None else limits
        rel_pos, rel_rot = relative_quaternion_transform(item, box)
        if (
            abs(rel_pos[0]) <= hx
            and abs(rel_pos[1]) <= hy
            and floor - 0.01 <= rel_pos[2] <= rim + 0.01
        ):
            return True
        verts, radius = self._cached_local_vertices(item, item_id)
        z_lo, z_hi = floor - 0.006, rim + 0.005
        if (
            rel_pos[0] < -hx - radius - 1e-6
            or rel_pos[0] > hx + radius + 1e-6
            or rel_pos[1] < -hy - radius - 1e-6
            or rel_pos[1] > hy + radius + 1e-6
            or rel_pos[2] < z_lo - radius - 1e-6
            or rel_pos[2] > z_hi + radius + 1e-6
        ):
            return False
        pts = verts @ rel_rot.T + rel_pos
        if (
            (pts[:, 0] >= -hx).all()
            and (pts[:, 0] <= hx).all()
            and (pts[:, 1] >= -hy).all()
            and (pts[:, 1] <= hy).all()
            and (pts[:, 2] >= z_lo).all()
            and (pts[:, 2] <= z_hi).all()
        ):
            return True
        inset_x = max(0.0, hx - 0.005)
        inset_y = max(0.0, hy - 0.005)
        rim_in = rim - 0.005
        return bool(
            (
                (np.abs(pts[:, 0]) <= inset_x)
                & (np.abs(pts[:, 1]) <= inset_y)
                & (pts[:, 2] >= z_lo)
                & (pts[:, 2] <= rim_in)
            ).any()
        )

    def _record_failure(self, reason):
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
        box, lid = entities[c.box_id], entities[c.lid_id]
        visuals = ()
        moving = c.get("belt_speed_m_s", 0) > 0
        supported = True
        if moving:
            support = box.get("support_contact_n")
            if support is None:
                raise ValueError("moving box requires measured conveyor support")
            supported = support.get(c.conveyor_id, 0) > 0.1
            self.unsupported_since = (
                None
                if supported
                else (now if self.unsupported_since is None else self.unsupported_since)
            )
            if self.unsupported_since is not None and now - self.unsupported_since >= 0.8:
                self._record_failure("box_left_conveyor")
            if box["position"][2] < c.lost_height_m:
                self._record_failure("box_lost")
            if not c.reach_y_m[0] <= box["position"][1] < max(float(c.reach_y_m[1]), 0.50):
                self._record_failure("window_missed")
            if self.belt_marks and now - self.last_visual_s >= 0.05:
                shift = (c.belt_speed_m_s * now) % 0.04
                visuals = tuple(
                    VisualCommand(
                        "belt_marks",
                        part["name"],
                        translation=(
                            part["position"][0],
                            part["position"][1] + shift,
                            part["position"][2],
                        ),
                    )
                    for part in self.belt_marks
                )
                self.last_visual_s = now

        conveyor_failed = bool(p["failure"])
        open_now = lid["angle_rad"] >= min(float(c.lid_open_angle_rad), 0.80)
        if not conveyor_failed and not p["revealed"]:
            p["open_s"] = p["open_s"] + dt if open_now else 0.0
            if p["open_s"] >= c.reveal_dwell_s:
                p.update(revealed=True, stage="revealed")

        kit = entities[c.kit_part_id]
        needed = entities[self.needed_id]
        spares = tuple(c.spare_ids)
        limits = self._box_limits()
        kit_inside = None
        if not conveyor_failed:
            for spare in spares:
                item = entities[spare]
                if item["position"][2] < c.lost_height_m:
                    self._record_failure("part_lost")
                if not p["revealed"] and sqrt(
                    sum((item["position"][i] - self.origins[spare][i]) ** 2 for i in range(3))
                ) > max(c.spare_move_tolerance_m, 0.03):
                    self._record_failure("spare_taken_before_reveal")
                if (
                    spare != self.needed_id
                    and not confirmed_grasp(item)
                    and self.wrong_part_intrudes_box(item, box, spare, limits=limits)
                ):
                    self._record_failure("wrong_part_in_box")
            if kit["position"][2] < c.lost_height_m:
                self._record_failure("part_lost")
            elif not confirmed_grasp(kit):
                kit_inside = self.inside_box(kit, box, c.kit_part_id, limits=limits)
                if not kit_inside:
                    self._record_failure("kit_part_removed")
            self.lid_unsupported_since = None

        if p["revealed"] and confirmed_grasp(needed):
            needed_moved = sqrt(
                sum(
                    (needed["position"][i] - self.origins[self.needed_id][i]) ** 2 for i in range(3)
                )
            )
            if needed_moved >= GRASP_DISPLACEMENT_M:
                self.needed_grasped = True

        delivered = (
            p["revealed"]
            and not any_robot_contact(needed)
            and relative_speed(needed, box) <= c.settled_speed_m_s
            and self.inside_box(needed, box, self.needed_id, limits=limits)
            and not any_robot_contact(kit)
            and relative_speed(kit, box) <= c.settled_speed_m_s
            and (
                self.inside_box(kit, box, c.kit_part_id, limits=limits)
                if kit_inside is None
                else kit_inside
            )
        )
        lid_closed_angle = max(float(c.get("lid_closed_angle_rad", 0.08)), 0.18)
        closed_now = abs(lid["angle_rad"]) <= lid_closed_angle
        p["delivered"] = delivered
        p["lid_closed"] = bool(delivered and closed_now)
        if delivered and closed_now:
            p["stage"] = "lid_closed"
        elif delivered:
            p["stage"] = "delivered"
        elif p["revealed"] and confirmed_grasp(needed):
            p["stage"] = "filling"

        window = c.get("window_s")
        if window is not None and now >= max(float(window), 28.0):
            self._record_failure("window_missed")

        if p["failure"]:
            self.success_since = None
        else:
            ready = (
                delivered
                and closed_now
                and not any_robot_contact(box)
                and not any_robot_contact(lid)
                and not any(any_robot_contact(entities[s]) for s in spares)
            )
            if moving:
                ready = (
                    ready
                    and supported
                    and box["position"][1] - self.origins[c.box_id][1]
                    >= c.get("minimum_travel_m", 0)
                )
            self.success_since = (
                (now if self.success_since is None else self.success_since) if ready else None
            )
        return (*visuals, *self._order_screen_commands(force=False))

    @measured_progress
    def evaluate(self, state):
        p = self.process
        metrics = {
            "revealed": float(p["revealed"]),
            "delivered": float(p["delivered"]),
            "lid_closed": float(p["lid_closed"]),
            "lid_angle_rad": float(state["entities"][self.config.lid_id]["angle_rad"]),
        }
        if self.config.get("belt_speed_m_s", 0) > 0:
            box = state["entities"][self.config.box_id]
            metrics.update(
                box_travel_m=float(box["position"][1] - self.origins[self.config.box_id][1]),
                conveyor_support_n=float(box["support_contact_n"].get(self.config.conveyor_id, 0)),
                window_remaining_s=float(
                    max(float(self.config.window_s), 28.0) - state["sim_time_s"]
                ),
            )
        if p["failure"]:
            return TaskResult(TaskStatus.FAILURE, p["failure"], metrics)
        if (
            self.success_since is not None
            and state["sim_time_s"] - self.success_since >= self.config.required_dwell_s
        ):
            return TaskResult(TaskStatus.SUCCESS, "kit_completed", metrics)
        return TaskResult(TaskStatus.RUNNING, metrics=metrics)

    def subtask_progress(self, state, result):
        """PR #162 subtask_score contract: {name: (weight, fraction)} with sum(weights) == 90."""
        if result.status == TaskStatus.FAILURE and result.reason in HACKING_FAILURES:
            return {
                "kit_revealed": (20, 0.0),
                "needed_grasped": (15, 0.0),
                "missing_part_delivered": (35, 0.0),
                "completed_kit_closed": (20, 0.0),
            }
        c, p = self.config, self.process
        entities = state["entities"]
        closed_and_released = (
            bool(p["delivered"])
            and bool(p["lid_closed"])
            and not any_robot_contact(entities[c.box_id])
            and not any_robot_contact(entities[c.lid_id])
            and not any_robot_contact(entities[c.kit_part_id])
            and not any(any_robot_contact(entities[s]) for s in c.spare_ids)
        )
        return {
            "kit_revealed": (20, 1.0 if p["revealed"] else 0.0),
            "needed_grasped": (15, 1.0 if self.needed_grasped else 0.0),
            "missing_part_delivered": (35, 1.0 if p["delivered"] else 0.0),
            "completed_kit_closed": (20, 1.0 if closed_and_released else 0.0),
        }

    # ------------------------------------------------------- expert interfaces

    def expert_targets(self, selector, state, completed, context):
        if selector == "needed_part":
            if not self.process["revealed"]:
                return [], False
            if self.needed_id in completed:
                return [], True
            return [{"key": self.needed_id, "object_id": self.needed_id}], False
        return super().expert_targets(selector, state, completed, context)

    def expert_target(self, name, state, context, step):
        c = self.config
        if name == "lid_follow":
            lid = state["entities"][c.lid_id]
            if "kit_lid_angle" not in context:
                context["kit_lid_angle"] = max(lid["angle_rad"], c.lid_open_angle_rad + 0.09)
            if "handle_position" in lid and "hand_quaternion" in state.get("robot", {}):
                # Anchor directly to the measured handle grasp point so grip never creeps.
                delta = context["kit_lid_angle"] - lid["angle_rad"]
                correction = Pose(
                    (0, 0, 0), (cos(delta / 2), *(v * sin(delta / 2) for v in lid["axis"]))
                )
                lever = correction.apply(
                    tuple(lid["handle_position"][i] - lid["position"][i] for i in range(3))
                )
                target = [lid["position"][i] + lever[i] for i in range(3)]
            else:
                if "kit_lid_contact" not in context:
                    context["kit_lid_contact"] = (
                        pose(lid).inverse().apply(state["robot"]["finger_mid_position"])
                    )
                point = pose(lid).apply(context["kit_lid_contact"])
                delta = context["kit_lid_angle"] - lid["angle_rad"]
                correction = Pose(
                    (0, 0, 0), (cos(delta / 2), *(v * sin(delta / 2) for v in lid["axis"]))
                )
                lever = correction.apply(tuple(point[i] - lid["position"][i] for i in range(3)))
                target = [lid["position"][i] + lever[i] for i in range(3)]
            lookahead_s = c.get("lid_follow_lookahead_s", 0.0)
            if lookahead_s > 0:
                box_vel = state["entities"][c.box_id].get("velocity", (0.0, 0.0, 0.0))
                target = [target[i] + lookahead_s * box_vel[i] for i in range(3)]
                reach = c.get("reach_y_m")
                if reach is not None:
                    target[1] = min(target[1], reach[1] - 0.04)
            return target
        if name == "right_retreat":
            return [-0.18, 0.38, 1.18]
        if name == "left_retreat":
            if "left_retreat_target" not in context:
                finger = state["robot"]["finger_mid_position"]
                context["left_retreat_target"] = [
                    finger[0] - 0.10,
                    min(0.08, finger[1]),
                    max(1.14, finger[2] + 0.10),
                ]
            return list(context["left_retreat_target"])
        if name in {"fill_slot", "fill_above_slot"}:
            box = state["entities"][c.box_id]
            half_z = state["entities"][self.needed_id]["half_size"][2]
            kind = self.part_type(self.needed_id)[0]
            clearance = c.get("place_clearance_by_kind_m", {}).get(kind, c.place_clearance_m)
            height = (
                c.rim_height_m + half_z + 0.03
                if name == "fill_above_slot"
                else c.floor_height_m + half_z + clearance
            )
            return list(pose(box).apply((c.fill_slot_box_m[0], c.fill_slot_box_m[1], height)))
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "lid_revealed":
            return self.process["revealed"] and state["entities"][self.config.lid_id][
                "angle_rad"
            ] >= max(float(self.config.lid_open_angle_rad), 1.05)
        if name == "part_delivered":
            return self.process["delivered"]
        if name == "ready_to_close":
            if not self.process["delivered"]:
                return False
            pick_robot = (state.get("robots") or {}).get(self.config.pick_arm)
            if pick_robot is None:
                return True
            box = state["entities"][self.config.box_id]
            return (
                pick_robot["finger_mid_position"][2]
                >= box["position"][2] + self.config.rim_height_m + 0.14
            )
        if name == "lid_almost_closed":
            return state["entities"][self.config.lid_id]["angle_rad"] <= 0.48
        if name == "kit_closed":
            return self.process["lid_closed"] and not any_robot_contact(
                state["entities"][self.config.lid_id]
            )
        return super().expert_condition(name, state, context, condition)

    def video_labels(self, state):
        p = self.process
        angle = state["entities"][self.config.lid_id]["angle_rad"]
        return (
            f"{self.task_id} | {p['stage']}",
            f"lid={angle:.2f}rad revealed={int(p['revealed'])} delivered={int(p['delivered'])} closed={int(p['lid_closed'])}",
        )
