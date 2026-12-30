"""Parallel dual-ARX5 circular track clearing and autonomous train patrol."""

from dataclasses import replace
from itertools import product
from math import asin, atan2, ceil, cos, floor, hypot, isfinite, pi, radians, sin
from pathlib import Path

import numpy as np

from ruabench.core.geom import quat_mul as multiply
from ruabench.core.state import grasping_arm_ids
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.shared.task_families.carton_track.track_clear import Task as TrackClearScoredTask
from ruabench.task.shared.task_families.carton_track.track_clear import (
    TrackClearTask,
    sample_track_arcs,
)
from ruabench.task.shared.task_families.carton_track.track_clear import (
    as_finite_mat3x3 as _as_finite_mat3x3,
)
from ruabench.task.shared.task_families.carton_track.track_clear import (
    is_identity_rot3x3 as _is_identity_rot3x3,
)
from ruabench.task.shared.task_families.carton_track.track_clear import (
    recovery_hull as _recovery_hull,
)

__all__ = ["TrackClearDualTask"]

_ARX5_GRASP_PITCH_RAD = radians(85.0)
_ARX5_LINK6_FRONT_FROM_FINGER_MID_M = 0.0262
_ARX5_FINGER_TIP_EXTENT_M = 0.0758


def _angle_diff(a, b):
    return abs(atan2(sin(a - b), cos(a - b)))


def _box_hull(half_size):
    hx, hy, hz = (float(v) for v in half_size)
    pts = np.asarray(
        [(sx * hx, sy * hy, sz * hz) for sx, sy, sz in product((-1.0, 1.0), repeat=3)],
        dtype=float,
    )
    pts.flags.writeable = False
    return pts


class TrackClearDualTask(TrackClearScoredTask):
    task_id = "TRACK-CLEAR-DUAL-01"
    instruction = (
        "Use both arms in parallel to move only the obstacles the train cannot pass over "
        "into the left and right recovery boxes. Leave the low obstacles in place as the "
        "train completes one collision-free lap on its own."
    )
    recovery_ids = ("recovery_left", "recovery")
    arm_recovery_box = {"left": "recovery_left", "right": "recovery"}

    def sample_episode(self, seed):
        super(TrackClearTask, self).sample_episode(seed)
        placement = self.config.obstacle_placement
        slots = placement.get("slot_arc_ranges_m")
        candidate_ids = (
            tuple(placement.obstacle_ids) if slots is not None else tuple(placement.arc_ranges_m)
        )
        if not candidate_ids:
            raise ValueError("track placement requires at least one obstacle")
        if slots is not None and len(slots) < len(candidate_ids):
            raise ValueError("track placement needs enough arc ranges for the candidate pool")

        specs = {e.entity_id: e for e in self.definitions}
        for box_id in self.recovery_ids:
            if box_id not in specs:
                raise ValueError(f"missing recovery box entity: {box_id}")
        self.recovery_interiors = {
            box_id: tuple(specs[box_id].parameters["interior_half_size"])
            for box_id in self.recovery_ids
        }
        self.recovery_interior = self.recovery_interiors["recovery"]

        clearance = self.config.get("pass_under_height_m", 0.0)
        poses, extents = {}, {}
        for name in candidate_ids:
            half = np.asarray(specs[name].parameters["half_size"])
            roll = 0.0
            variant = Path(specs[name].parameters.get("usd_path", "")).parent.parent.name
            if name in placement.get("side_place_ids", ()) and variant in placement.get(
                "side_place_variants", ()
            ):
                rolls = [
                    angle
                    for angle in (0.0, pi / 2, -pi / 2)
                    if 2 * (half[2] if angle == 0 else half[1])
                    >= placement.get("minimum_high_height_m", 0.028)
                ]
                roll = self.rng.choice(rolls)
            yaw = self.rng.uniform(-pi, pi) if placement.get("random_yaw", False) else 0.0
            rotation = np.array(
                [
                    [cos(yaw), -sin(yaw) * cos(roll), sin(yaw) * sin(roll)],
                    [sin(yaw), cos(yaw) * cos(roll), -cos(yaw) * sin(roll)],
                    [0.0, sin(roll), cos(roll)],
                ]
            )
            orientation = (
                cos(yaw / 2) * cos(roll / 2),
                cos(yaw / 2) * sin(roll / 2),
                sin(yaw / 2) * sin(roll / 2),
                sin(yaw / 2) * cos(roll / 2),
            )
            world_half = np.abs(rotation) @ half
            radial = hypot(half[0], half[1] if roll == 0 else half[2])
            extents[name] = tuple(float(v) for v in world_half)
            poses[name] = dict(
                orientation_wxyz=orientation,
                roll_rad=roll,
                yaw_rad=yaw,
                height_m=float(2 * world_half[2]),
                footprint_radius_m=radial,
            )

        low = tuple(n for n in candidate_ids if poses[n]["height_m"] <= clearance)
        high = tuple(n for n in candidate_ids if n not in low)
        count_range = placement.get("high_count_range")
        chosen_high = high
        if count_range is not None:
            lo, hi = count_range
            if not 1 <= lo <= hi <= len(high):
                raise ValueError("high count range exceeds the available tall obstacles")
            chosen_high = tuple(self.rng.sample(high, self.rng.randint(lo, hi)))
        active = set(chosen_high) | set(low)
        self.obstacle_ids = tuple(n for n in candidate_ids if n in active)
        self.remove_ids = tuple(n for n in self.obstacle_ids if n not in low)
        self.low_ids = low
        if not self.remove_ids:
            raise ValueError("track requires at least one tall obstacle to remove")

        self.recovery_vertices = {}
        self.recovery_hull_is_box = {}
        self._box_hull_ref = {}
        self._box_hull_half_sizes = {}
        for name in self.obstacle_ids:
            usd_path = specs[name].parameters.get("usd_path", "")
            source = Path(usd_path).parent if usd_path else None
            path = (
                source.parent.parent / (source.parent.name + "_packing") / "v1" / "containment.npz"
                if source is not None
                else None
            )
            if path is not None and path.is_file():
                self.recovery_vertices[name] = _recovery_hull(path, path.stat().st_mtime_ns)
                self.recovery_hull_is_box[name] = False
            else:
                half_arr = np.asarray(specs[name].parameters["half_size"], dtype=float)
                hull = _box_hull(half_arr)
                self.recovery_vertices[name] = hull
                self.recovery_hull_is_box[name] = True
                self._box_hull_ref[name] = hull
                self._box_hull_half_sizes[name] = half_arr

        self.obstacle_poses = {n: poses[n] for n in self.obstacle_ids}
        self.obstacle_extents = {n: extents[n] for n in self.obstacle_ids}
        obstacles = [specs[n] for n in self.obstacle_ids]
        inactive = set(candidate_ids) - active
        self.definitions = tuple(e for e in self.definitions if e.entity_id not in inactive)
        selected = self.sampled.get("selected_assets", {})
        self.sampled["selected_assets"] = {n: v for n, v in selected.items() if n not in inactive}

        track, cart = specs["track"], specs["cart"]
        radius = self.config.track_radius_m
        center = self.config.center_xy_m
        rails = [p for p in track.parameters["parts"] if p["name"].startswith("rail_")]
        inner = max(
            hypot(*p["position"][:2]) + hypot(*p["half_size"][:2])
            for p in rails
            if hypot(*p["position"][:2]) < radius
        )
        outer = min(
            hypot(*p["position"][:2]) - hypot(*p["half_size"][:2])
            for p in rails
            if hypot(*p["position"][:2]) > radius
        )
        footprint = max(poses[e.entity_id]["footprint_radius_m"] for e in obstacles)
        if not inner + footprint < radius < outer - footprint:
            raise ValueError("obstacle footprint does not fit between the track rails")
        gap = placement.min_arc_gap_m
        if len(obstacles) > 1 and (
            gap > pi * radius or 2 * radius * sin(gap / (2 * radius)) <= 2 * footprint
        ):
            raise ValueError("minimum arc gap must prevent obstacle overlap")

        start = atan2(cart.position[1] - center[1], cart.position[0] - center[0])
        train_radius = hypot(*cart.parameters["half_size"][:2])
        placement_order = list(obstacles)
        if placement.get("shuffle", False):
            if slots is None:
                raise ValueError("shuffled obstacles require explicit slot_arc_ranges_m")
            self.rng.shuffle(placement_order)
        active_slots = (
            sorted(self.rng.sample(range(len(slots)), len(obstacles)))
            if slots is not None
            else None
        )
        ranges = []
        for index, entity in enumerate(placement_order):
            obs_clearance = train_radius + poses[entity.entity_id]["footprint_radius_m"] + 0.005
            if obs_clearance >= 2 * radius:
                raise ValueError("train and obstacle do not fit on the circular track")
            arc = 2 * radius * asin(obs_clearance / (2 * radius))
            lo, hi = (
                slots[active_slots[index]]
                if slots is not None
                else placement.arc_ranges_m[entity.entity_id]
            )
            ranges.append((max(lo, arc), min(hi, 2 * pi * radius - arc)))

        arcs = sample_track_arcs(self.rng, ranges, gap, 2 * pi * radius)
        floor_z = track.position[2] + track.parameters["support_height_m"]
        positions = {
            entity.entity_id: (
                center[0] + radius * cos(start + arc / radius),
                center[1] + radius * sin(start + arc / radius),
                floor_z + extents[entity.entity_id][2] + 0.0002,
            )
            for entity, arc in zip(placement_order, arcs)
        }
        arc_map = {e.entity_id: arc for e, arc in zip(placement_order, arcs)}
        self.removal_order = tuple(sorted(self.remove_ids, key=arc_map.get))

        center_y = center[1]
        left = [n for n in self.removal_order if positions[n][1] < center_y]
        right = [n for n in self.removal_order if positions[n][1] >= center_y]
        if len(self.removal_order) >= 2:
            if not left:
                pick = min(right, key=lambda n: positions[n][1])
                right.remove(pick)
                left.append(pick)
            elif not right:
                pick = max(left, key=lambda n: positions[n][1])
                left.remove(pick)
                right.append(pick)
        left.sort(key=arc_map.get)
        right.sort(key=arc_map.get)

        self.arm_removal_order = {"left": tuple(left), "right": tuple(right)}
        self.obstacle_arm = {
            **{n: "left" for n in left},
            **{n: "right" for n in right},
        }
        self.obstacle_recovery_box = {
            n: self.arm_recovery_box[arm] for n, arm in self.obstacle_arm.items()
        }

        self.recovery_offsets = {}
        for arm_id, box_id in self.arm_recovery_box.items():
            names = self.arm_removal_order[arm_id]
            if names:
                self._layout_box_offsets(box_id, names)

        definitions = []
        for entity in self.definitions:
            if entity.entity_id in positions:
                parameters = dict(entity.parameters)
                pose = poses[entity.entity_id]
                parameters["initial_orientation_wxyz"] = pose["orientation_wxyz"]
                # TrackClearDualTask verifies high recovery geometrically, low obstacles
                # strictly on the track, and expert placement against recovery boxes.
                # Keep only track + recovery box filters so all active obstacles share one
                # compact batched contact view without O(N^2) obstacle-pair filters.
                parameters["support_contacts"] = list(
                    dict.fromkeys(
                        [
                            *(
                                n
                                for n in parameters.get("support_contacts", ())
                                if n not in inactive
                            ),
                            "track",
                            *self.recovery_ids,
                        ]
                    )
                )
                parameters["grasp_arm_ids"] = ["left", "right"]
                if entity.entity_id in self.obstacle_arm:
                    parameters["grasp_arm_id"] = self.obstacle_arm[entity.entity_id]
                parameters.pop("grasp_local_offset_m", None)
                parameters["grasp_offset_m"] = 0.0
                entity = replace(
                    entity, position=positions[entity.entity_id], parameters=parameters
                )
            elif entity.entity_id == "cart" or entity.entity_id.startswith("wheel"):
                parameters = dict(entity.parameters)
                parameters["support_contacts"] = list(
                    dict.fromkeys(
                        [
                            *(
                                n
                                for n in parameters.get("support_contacts", [])
                                if n not in inactive
                            ),
                            *self.obstacle_ids,
                        ]
                    )
                )
                if entity.entity_id == "cart":
                    parameters["grasp_arm_ids"] = ["left", "right"]
                entity = replace(entity, parameters=parameters)
            definitions.append(entity)
        self.definitions = tuple(definitions)
        self.origins = {e.entity_id: e.position for e in self.definitions}

        self.sampled["obstacle_poses"] = self.obstacle_poses
        self.sampled["active_slot_indices"] = active_slots
        self.sampled["obstacle_slot_order"] = [e.entity_id for e in placement_order]
        self.sampled["obstacle_arcs_m"] = arc_map
        self.sampled["removal_order"] = list(self.removal_order)
        self.sampled["obstacle_positions_m"] = positions
        self.sampled["remove_obstacles"] = list(self.remove_ids)
        self.sampled["leave_obstacles"] = list(self.low_ids)
        self.sampled["left_remove_obstacles"] = list(self.arm_removal_order["left"])
        self.sampled["right_remove_obstacles"] = list(self.arm_removal_order["right"])
        self.sampled["obstacle_arm"] = dict(self.obstacle_arm)
        self.sampled["obstacle_recovery_box"] = dict(self.obstacle_recovery_box)
        self.sampled["recovery_offsets_m"] = dict(self.recovery_offsets)

    def _layout_box_offsets(self, box_id, names):
        interior = self.recovery_interiors[box_id]
        spacing = self.config.recovery_gap_m
        row_spacing = self.config.get("recovery_row_gap_m", spacing)
        # Use yaw-invariant circumscribed radii so any in-jaw yaw alignment still clears walls/neighbors.
        radii = {n: self.obstacle_poses[n]["footprint_radius_m"] for n in names}
        width = max(radii[n] for n in names)
        depth = width
        columns = min(
            len(names),
            floor((2 * interior[0] + spacing) / (2 * width + spacing)),
        )
        if not columns:
            raise ValueError(f"obstacles do not fit inside recovery box {box_id}")
        rows = ceil(len(names) / columns)
        if rows * 2 * depth + (rows - 1) * row_spacing > 2 * interior[1]:
            raise ValueError(f"recovery box {box_id} has insufficient space for obstacles")
        for i, name in enumerate(names):
            offset = (
                (i % columns - (columns - 1) / 2) * (2 * width + spacing),
                (i // columns - (rows - 1) / 2) * (2 * depth + row_spacing),
            )
            if any(abs(offset[axis]) + radii[name] > interior[axis] for axis in (0, 1)):
                raise ValueError(f"recovery position for {name} extends beyond {box_id} interior")
            self.recovery_offsets[name] = offset

    def _recovery_local_bounds_for(self, state, name, box_id):
        entities = state["entities"]
        if box_id not in entities:
            return None
        points = getattr(self, "recovery_vertices", {}).get(name)
        if points is None:
            return None
        obj, box = entities[name], entities[box_id]
        raw_rot = obj.get("rotation")
        if raw_rot is None:
            return None
        rotation = _as_finite_mat3x3(raw_rot)
        if rotation is None:
            return None
        op, bp = obj["position"], box["position"]
        dx = float(op[0]) - float(bp[0])
        dy = float(op[1]) - float(bp[1])
        dz = float(op[2]) - float(bp[2])
        if not (isfinite(dx) and isfinite(dy) and isfinite(dz)):
            return None
        raw_frame = box.get("rotation")
        if raw_frame is None:
            tx, ty, tz = dx, dy, dz
            mat = rotation.T
        else:
            frame = _as_finite_mat3x3(raw_frame)
            if frame is None:
                return None
            if _is_identity_rot3x3(frame):
                tx, ty, tz = dx, dy, dz
                mat = rotation.T
            else:
                tx = dx * frame[0, 0] + dy * frame[1, 0] + dz * frame[2, 0]
                ty = dx * frame[0, 1] + dy * frame[1, 1] + dz * frame[2, 1]
                tz = dx * frame[0, 2] + dy * frame[1, 2] + dz * frame[2, 2]
                mat = rotation.T @ frame
        box_ref = getattr(self, "_box_hull_ref", None)
        if box_ref is not None and points is box_ref.get(name):
            half = self._box_hull_half_sizes[name]
            ext = half @ np.abs(mat)
            lo = np.array((tx - ext[0], ty - ext[1], tz - ext[2]), dtype=float)
            hi = np.array((tx + ext[0], ty + ext[1], tz + ext[2]), dtype=float)
        else:
            rotated = points @ mat
            lo = rotated.min(0)
            hi = rotated.max(0)
            lo[0] += tx
            lo[1] += ty
            lo[2] += tz
            hi[0] += tx
            hi[1] += ty
            hi[2] += tz
        if not (
            isfinite(lo[0])
            and isfinite(lo[1])
            and isfinite(lo[2])
            and isfinite(hi[0])
            and isfinite(hi[1])
            and isfinite(hi[2])
        ):
            return None
        return lo, hi

    def _bounds_inside_recovery_box(self, box, name, box_id, bounds):
        if bounds is None:
            return False
        floor_z = box.get("support_height_m", box["floor_z"] - box["position"][2])
        if not isfinite(floor_z):
            return False
        interior = self.recovery_interiors[box_id]
        ix, iy = interior[0], interior[1]
        floor_tol = 0.006 if getattr(self, "recovery_hull_is_box", {}).get(name, False) else 0.002
        lo, hi = bounds
        return bool(
            lo[0] >= -ix - 0.002
            and lo[1] >= -iy - 0.002
            and hi[0] <= ix + 0.002
            and hi[1] <= iy + 0.002
            and lo[2] >= floor_z - floor_tol
        )

    def _near_recovery_box_xy(self, state, name, box_id):
        entities = state["entities"]
        if box_id not in entities or name not in entities:
            return False
        op = entities[name]["position"]
        bp = entities[box_id]["position"]
        ix, iy = self.recovery_interiors[box_id][:2]
        # Conservative rotation-invariant XY bound (obstacles have footprint radius <= 0.12 m).
        limit = hypot(ix, iy) + 0.18
        return (
            abs(float(op[0]) - float(bp[0])) <= limit and abs(float(op[1]) - float(bp[1])) <= limit
        )

    def _inside_recovery_box(self, state, name, box_id):
        if not self._near_recovery_box_xy(state, name, box_id):
            return False
        bounds = self._recovery_local_bounds_for(state, name, box_id)
        if bounds is None:
            return False
        return self._bounds_inside_recovery_box(state["entities"][box_id], name, box_id, bounds)

    def _low_inside_recovery(self, state, name):
        return any(self._inside_recovery_box(state, name, box_id) for box_id in self.recovery_ids)

    @staticmethod
    def _low_body_ready(obj, *, require_release=False):
        if require_release and grasping_arm_ids(obj):
            return False
        return TrackClearScoredTask._low_body_ready(obj, require_release=require_release)

    def _recovered_in_box(self, state, name, box_id):
        entities = state["entities"]
        if name not in self.obstacle_ids or box_id not in entities:
            return False
        if not self._low_body_ready(entities[name], require_release=True):
            return False
        if not self._near_recovery_box_xy(state, name, box_id):
            return False
        box = entities[box_id]
        name_bounds = self._recovery_local_bounds_for(state, name, box_id)
        if not self._bounds_inside_recovery_box(box, name, box_id, name_bounds):
            return False
        interior = self.recovery_interiors[box_id]
        floor_z = box.get("support_height_m", box["floor_z"] - box["position"][2])
        rim = floor_z + interior[2]
        if name_bounds[0][2] <= rim + 0.002:
            return True
        bounds = {name: name_bounds}
        for n in self.obstacle_ids:
            if n == name:
                continue
            if not self._low_body_ready(entities[n], require_release=True):
                continue
            b = self._recovery_local_bounds_for(state, n, box_id)
            if self._bounds_inside_recovery_box(box, n, box_id, b):
                bounds[n] = b
        eligible = set(bounds)
        inside = {n for n, (lo, _) in bounds.items() if lo[2] <= rim + 0.002}
        while name not in inside:
            added = set()
            for n in eligible - inside:
                lo_n, hi_n = bounds[n]
                lo_nz = lo_n[2]
                for parent in inside:
                    lo_p, hi_p = bounds[parent]
                    if (
                        lo_nz > lo_p[2]
                        and lo_nz <= hi_p[2] + 0.003
                        and min(hi_n[0], hi_p[0]) > max(lo_n[0], lo_p[0])
                        and min(hi_n[1], hi_p[1]) > max(lo_n[1], lo_p[1])
                    ):
                        added.add(n)
                        break
            if not added:
                return False
            inside.update(added)
        return True

    def recovered(self, state, name):
        preferred = getattr(self, "obstacle_recovery_box", {}).get(name)
        if preferred in self.recovery_ids:
            if self._recovered_in_box(state, name, preferred):
                return True
            return any(
                self._recovered_in_box(state, name, box_id)
                for box_id in self.recovery_ids
                if box_id != preferred
            )
        return any(self._recovered_in_box(state, name, box_id) for box_id in self.recovery_ids)

    def _low_obstacle_recovered_in_box(self, state, name, box_id):
        entities = state["entities"]
        if box_id not in entities or not self._near_recovery_box_xy(state, name, box_id):
            return False
        box = entities[box_id]
        name_bounds = self._recovery_local_bounds_for(state, name, box_id)
        if not self._bounds_inside_recovery_box(box, name, box_id, name_bounds):
            return False
        bounds = {}
        for n in self.obstacle_ids:
            if not self._low_body_ready(entities[n], require_release=True):
                continue
            b = name_bounds if n == name else self._recovery_local_bounds_for(state, n, box_id)
            if self._bounds_inside_recovery_box(box, n, box_id, b):
                bounds[n] = b
        if name not in bounds:
            return False
        eligible = set(bounds)
        floor_z = box.get("support_height_m", box["floor_z"] - box["position"][2])
        rooted = {box_id}
        while True:
            attached = set()
            for n in eligible - rooted:
                obj = entities[n]
                sup_n = obj.get("support_contact_n") or {}
                sup_w = obj.get("support_contact_force_w") or {}
                lo_nz = bounds[n][0][2]
                for target in rooted:
                    force = sup_n.get(target, 0)
                    if not (isfinite(force) and force > 0.001):
                        continue
                    vector = sup_w.get(target, (0, 0, 0))
                    top = floor_z if target == box_id else bounds[target][1][2]
                    if (
                        len(vector) == 3
                        and isfinite(vector[0])
                        and isfinite(vector[1])
                        and isfinite(vector[2])
                        and vector[2] > 0.001
                        and lo_nz <= top + 0.003
                    ):
                        attached.add(n)
                        break
            if not attached:
                return name in rooted
            rooted.update(attached)

    def low_obstacle_recovered(self, state, name):
        return any(
            self._low_obstacle_recovered_in_box(state, name, box_id) for box_id in self.recovery_ids
        )

    def low_obstacles_in_place(self, state):
        # Strictly require low obstacles to remain in place on the circular track
        # so indiscriminately clearing low obstacles off the track cannot earn credit.
        low_ids = self.low_ids
        if not low_ids:
            return True
        entities = state["entities"]
        track = entities["track"]
        tp = track["position"]
        tx, ty = tp[0], tp[1]
        t_floor = track.get("floor_z", tp[2])
        rad2 = (self._track_radius + 0.05) ** 2
        for n in low_ids:
            obj = entities[n]
            if not self._low_body_ready(obj):
                return False
            op = obj["position"]
            rx, ry = op[0] - tx, op[1] - ty
            if not (rx * rx + ry * ry < rad2) or not (abs(op[2] - t_floor) < 0.04):
                return False
            sup = obj.get("support_contact_n")
            track_n = sup.get("track", 0) if sup else 0
            if not (isfinite(track_n) and track_n > 0.005):
                return False
        return True

    def placement_intact(self, state):
        entities = state["entities"]
        low_ids = self.low_ids
        for name in self.obstacle_ids:
            obj = entities[name]
            if obj.get("grasped", False):
                return False
            forces = obj.get("contact_force_n")
            if forces:
                if (
                    forces.get("left_finger_n", 0) >= 0.08
                    or forces.get("right_finger_n", 0) >= 0.08
                ):
                    return False
            vel = obj["velocity"]
            if vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2] >= 0.025 * 0.025:
                return False
            if name in low_ids:
                if not self._low_body_ready(obj) or not self._low_on_track_geometry(state, name):
                    return False
            elif not self.recovered(state, name):
                return False
        return True

    def _patrol_result(self, state, checks=None):
        cart = state["entities"]["cart"]
        if grasping_arm_ids(cart):
            return TaskResult(TaskStatus.FAILURE, "cart_manually_carried", dict(self.process))
        return super()._patrol_result(state, checks)

    def calculate_score(self, subtasks, status):
        score, metrics = super().calculate_score(subtasks, status)
        if status == TaskStatus.FAILURE:
            score = 0
            for key in self.subtask_weights:
                metrics[f"score_{key}"] = 0
            metrics["score_completion_adjustment"] = 0
        metrics["left_assigned_count"] = len(self.arm_removal_order["left"])
        metrics["right_assigned_count"] = len(self.arm_removal_order["right"])
        metrics["left_recovered_count"] = sum(
            bool(subtasks[n]) for n in self.arm_removal_order["left"]
        )
        metrics["right_recovered_count"] = sum(
            bool(subtasks[n]) for n in self.arm_removal_order["right"]
        )
        return score, metrics

    def expert_targets(self, selector, state, completed, context):
        if selector == "left_track_obstacles":
            return [dict(key=n, object_id=n) for n in self.arm_removal_order["left"]], True
        if selector == "right_track_obstacles":
            return [dict(key=n, object_id=n) for n in self.arm_removal_order["right"]], True
        return super().expert_targets(selector, state, completed, context)

    def expert_target(self, name, state, context, step):
        if name == "recovery_site":
            item = step["object_id"]
            box_id = self.obstacle_recovery_box[item]
            box = state["entities"][box_id]
            offset = self.recovery_offsets[item]
            target = dict(
                position=[
                    box["position"][0] + offset[0],
                    box["position"][1] + offset[1],
                    box["floor_z"],
                ],
                floor_z=box["floor_z"],
                velocity=[0, 0, 0],
            )
            pose = self.obstacle_poses[item]
            if abs(pose["roll_rad"]) > 0.1:
                target["placement_orientation_wxyz"] = list(pose["orientation_wxyz"])
            return target
        return super().expert_target(name, state, context, step)

    def expert_manipulation_settings(self, step):
        name = step.get("object_id")
        if name not in self.obstacle_poses:
            return {}
        pose = self.obstacle_poses[name]
        specs = {e.entity_id: e for e in self.definitions}
        spec = specs[name]
        half = spec.parameters["half_size"]
        extents = self.obstacle_extents[name]
        arm_id = self.obstacle_arm[name]
        box_id = self.obstacle_recovery_box[name]

        tangent_yaw = atan2(
            spec.position[1] - self.config.center_xy_m[1],
            spec.position[0] - self.config.center_xy_m[0],
        )
        r, y = pose["roll_rad"], pose["yaw_rad"]
        rotation = np.array(
            [
                [cos(y), -sin(y) * cos(r), sin(y) * sin(r)],
                [sin(y), cos(y) * cos(r), -cos(y) * sin(r)],
                [0.0, sin(r), cos(r)],
            ]
        )
        placement = self.config.obstacle_placement
        clearance = placement.get("grasp_opening_clearance_m", 0.020)
        candidates = []
        for offset in (0.0, pi / 12, -pi / 12, pi / 6, -pi / 6, pi / 4, -pi / 4, pi / 3, -pi / 3):
            candidate_yaw = tangent_yaw + offset
            closing_axis = np.array([-sin(candidate_yaw), cos(candidate_yaw), 0.0])
            width = float(2 * (np.abs(closing_axis @ rotation) @ np.asarray(half)))
            if width + min(clearance, 0.010) <= 0.08:
                candidates.append((candidate_yaw, width))
        if not candidates:
            raise ValueError(f"resting obstacle {name} does not fit ARX5 grasp aperture")

        robot_spec = specs.get(arm_id)
        if robot_spec is not None:
            box_spec = specs[box_id]
            pickup_dir = atan2(
                spec.position[1] - robot_spec.position[1],
                spec.position[0] - robot_spec.position[0],
            )
            place_dir = atan2(
                box_spec.position[1] - robot_spec.position[1],
                box_spec.position[0] - robot_spec.position[0],
            )
            scored = []
            for cand_yaw, cand_width in candidates:
                for flipped in (cand_yaw, cand_yaw + pi):
                    max_turn = max(
                        _angle_diff(flipped, pickup_dir), _angle_diff(flipped, place_dir)
                    )
                    mean_turn = 0.5 * (
                        _angle_diff(flipped, pickup_dir) + _angle_diff(flipped, place_dir)
                    )
                    # Prioritize keeping wrist yaw inside joint limits at both track and box,
                    # then prefer narrower grasp width.
                    cost = max_turn + 0.25 * mean_turn + 2.5 * cand_width
                    scored.append((cost, flipped, cand_width))
            _, yaw, width = min(scored, key=lambda item: item[0])
        else:
            yaw, width = min(candidates, key=lambda pair: pair[1])

        pitch = _ARX5_GRASP_PITCH_RAD
        grasp_quat = list(
            multiply(
                (cos(yaw / 2.0), 0.0, 0.0, sin(yaw / 2.0)),
                (cos(pitch / 2.0), 0.0, sin(pitch / 2.0), 0.0),
            )
        )
        palm_clear_d = _ARX5_LINK6_FRONT_FROM_FINGER_MID_M + (extents[2] + 0.010) / sin(pitch)
        floor_clear_d = _ARX5_FINGER_TIP_EXTENT_M - (extents[2] - 0.005) / sin(pitch)
        tool_d = max(0.048, palm_clear_d, floor_clear_d)
        pre_width = min(width + clearance, 0.08)
        rel_width = min(width + max(clearance, 0.022), 0.08)
        # Keep lifted obstacle comfortably above box rim (0.869 m) without over-extending Z.
        transport_z = min(1.045, max(0.995, 0.895 + extents[2] + tool_d * sin(pitch)))

        settings = dict(
            grasp_orientation_wxyz=grasp_quat,
            grasp_tool_offset_m=[-tool_d, 0.0, 0.0],
            keep_object_upright=abs(r) < 0.1,
            hold_grasp_orientation=True,
            pre_grasp_width_m=pre_width,
            release_width_m=rel_width,
            gripper_closing_effort_n=20.0,
            transport_height_m=transport_z,
            retreat_height_m=transport_z,
        )
        if step["skill"] == "grasp":
            settings["approach_clearance_m"] = tool_d * sin(pitch) + 0.050
        profiles = placement.get("manipulation_settings", {})
        settings.update(dict(profiles.get(step["skill"], {}).get(name, {})))
        if step["skill"] == "place":
            settings["placement_root_height_m"] = extents[2] + 0.002
            settings["placement_tolerance_m"] = 0.015
            if abs(r) > 0.1:
                settings["placement_orientation_tolerance_rad"] = 0.85
        return settings
