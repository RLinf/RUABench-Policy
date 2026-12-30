import sys as _sys
from collections import deque as deque
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import atan2 as atan2
from math import cos, sin, sqrt
from math import pi as pi
from pathlib import Path

import numpy as np

from ruabench.core.geom import quat_from_yaw
from ruabench.core.layout import Region2D
from ruabench.env.scene.assets import AssetResolver
from ruabench.env.scene.objects import RigidPoint
from ruabench.env.scene.objects.mechanisms import BistableHinge
from ruabench.env.scene.scene_types import BodyWrenchCommand, DeviceCommand, configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus

from . import carton_ship_expert as _expert

# Dispatch through the original module so patches to its globals still take effect.
_facade = _sys.modules[__name__]

__all__ = ["CartonShipTask", "ScoredCartonShipTask"]

# Pack four real mesh objects, close passive flaps and load a moving carrier.


def _turn(vector, axis, angle):
    c, s = cos(angle), sin(angle)
    dot = sum(a * b for a, b in zip(axis, vector))
    return tuple(
        vector[i] * c
        + (axis[(i + 1) % 3] * vector[(i + 2) % 3] - axis[(i + 2) % 3] * vector[(i + 1) % 3]) * s
        + axis[i] * dot * (1 - c)
        for i in range(3)
    )


@lru_cache(maxsize=32)
def containment_vertices(path, modified):
    with np.load(path, allow_pickle=False) as data:
        points = np.asarray(data["vertices"], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("cargo containment geometry requires finite xyz vertices")
    points.flags.writeable = False
    return points


def _containment_blocks(points, leaf_size=512):
    """Partition original vertices; conservative boxes never replace boundary geometry."""
    if len(points) <= leaf_size:
        return None
    leaves = []
    pending = [np.arange(len(points))]
    while pending:
        indices = pending.pop()
        if len(indices) <= leaf_size:
            leaves.append(indices)
            continue
        local = points[indices]
        axis = int(np.argmax(np.ptp(local, axis=0)))
        middle = len(indices) // 2
        order = np.argpartition(local[:, axis], middle)
        pending.extend((indices[order[:middle]], indices[order[middle:]]))
    bounds = np.asarray([tuple(product(*zip(points[i].min(0), points[i].max(0)))) for i in leaves])
    bounds.flags.writeable = False
    for indices in leaves:
        indices.flags.writeable = False
    return bounds, tuple(leaves)


@lru_cache(maxsize=32)
def _containment_asset_blocks(path, modified):
    return _containment_blocks(containment_vertices(path, modified))


def _sample_pickup_poses(definitions, cargo_ids, packing, rng):
    """Sample one shared pickup region, checking whole rotated footprints."""
    cargo = [e for e in definitions if e.entity_id in cargo_ids]
    region = packing.get("pickup_region_xy_m")
    robot = next((e for e in definitions if e.role == "robot"), None)
    gap = float(packing.get("pickup_gap_m", 0.005))
    if gap < 0:
        raise ValueError("pickup gap must be nonnegative")
    if region is not None:
        region = np.asarray(region, dtype=float)
        if (
            region.shape != (2, 2)
            or not np.isfinite(region).all()
            or (region[:, 1] <= region[:, 0]).any()
        ):
            raise ValueError("pickup region needs increasing finite x/y bounds")
        rng.shuffle(cargo)
        cargo.sort(key=lambda e: np.prod(e.parameters["half_size"][:2]), reverse=True)
    for _ in range(100 if region is not None else 1):
        result, occupied = {}, []
        for entity in cargo:
            for _ in range(300):
                yaw = rng.uniform(-packing.yaw_jitter_rad, packing.yaw_jitter_rad)
                hx, hy = entity.parameters["half_size"][:2]
                half = np.asarray(
                    (
                        abs(cos(yaw)) * hx + abs(sin(yaw)) * hy,
                        abs(sin(yaw)) * hx + abs(cos(yaw)) * hy,
                    )
                )
                if region is None:
                    jitter = packing.position_jitter_m
                    xy = np.asarray([v + rng.uniform(-jitter, jitter) for v in entity.position[:2]])
                else:
                    lo, hi = region[:, 0] + half, region[:, 1] - half
                    if (hi <= lo).any():
                        continue
                    xy = np.asarray(Region2D(lo[0], hi[0], lo[1], hi[1]).sample_xy(rng))
                if region is not None and robot is not None:
                    height = entity.parameters["grasp_local_offset_m"][2]
                    minimum = (
                        packing.get("low_pickup_min_radius_m", 0)
                        if height < 0.10
                        else packing.get("pickup_min_radius_m", 0)
                    )
                    if np.linalg.norm(xy - np.asarray(robot.position[:2])) < minimum:
                        continue
                low, high = xy - half, xy + half
                if all(((high + gap < lo) | (hi + gap < low)).any() for lo, hi in occupied):
                    occupied.append((low, high))
                    result[entity.entity_id] = ((*map(float, xy), entity.position[2]), yaw)
                    break
            else:
                break
        if len(result) == len(cargo):
            return result
    raise ValueError("could not sample separated cargo inside the pickup region")


class CartonShipTask(BaseTask):
    expert_failure_is_task_failure = False

    task_id = "CARTON-SHIP-01"
    instruction = "Pack all four objects into the carton, close its flaps, and place it on the passing tray before it leaves."
    config_fields = frozenset(
        {
            "entities",
            "packing",
            "panel_ids",
            "belt_speed_m_s",
            "shipping_y_m",
            "tray_jitter_m",
            "carton_jitter_m",
            "closed_angle_tolerance_rad",
            "closed_rate_tolerance_rad_s",
            "fold",
            "required_dwell_s",
            "timeout_s",
        }
    )

    def __init__(self, config):
        self.config = config
        self.sample_episode(self.configured_seed)

    def sample_episode(self, seed):
        self.begin_episode(seed)
        rng = self.rng
        shift = rng.uniform(-self.config.tray_jitter_m, self.config.tray_jitter_m)
        offset = tuple(rng.uniform(-value, value) for value in self.config.carton_jitter_m) + (0,)
        carton = {"nest", "base", *self.config.panel_ids}
        definitions = []
        for entity in configured_entities(self.task_id, self.config.entities):
            if entity.entity_id == "tray":
                delta = (0, shift, 0)
            elif entity.entity_id in carton:
                delta = offset
            else:
                definitions.append(entity)
                continue
            definitions.append(
                replace(entity, position=tuple(entity.position[i] + delta[i] for i in range(3)))
            )
        self.definitions = tuple(definitions)
        self.parts = {e.entity_id: e for e in self.definitions}
        self.hinges = {
            name: BistableHinge(0, 0, tuple(self.parts[name].parameters["hinge_axis_local"]))
            for name in self.config.panel_ids
        }
        self.corners = {}
        for name in ("base", *self.config.panel_ids):
            parts = self.parts[name].parameters["parts"]
            lo = [min(p["position"][i] - p["half_size"][i] for p in parts) for i in range(3)]
            hi = [max(p["position"][i] + p["half_size"][i] for p in parts) for i in range(3)]
            self.corners[name] = tuple(product(*zip(lo, hi)))
        self.packing = self.config.get("packing")
        self.cargo_ids = tuple(self.packing.object_ids) if self.packing else ()
        self.cargo_corners = {}
        self.cargo_blocks = {}
        if self.packing:
            definitions = []
            pickup = self.sample_pickup_poses(rng)
            for entity in self.definitions:
                if entity.entity_id in self.cargo_ids:
                    position, yaw = pickup[entity.entity_id]
                    qw, _, _, qz = quat_from_yaw(yaw)
                    parameters = {
                        **entity.parameters,
                        "initial_orientation_wxyz": (qw, 0, 0, qz),
                        "rigid_properties": {
                            **entity.parameters.get("rigid_properties", {}),
                            "enable_ccd": True,
                        },
                    }
                    entity = replace(entity, position=position, parameters=parameters)
                    half = entity.parameters["half_size"]
                    geometry = entity.parameters.get("containment_geometry")
                    if geometry:
                        if Path(geometry).name != geometry:
                            raise ValueError(
                                "containment geometry must be a file in its asset package"
                            )
                        # Resolve binary siblings through the same external-asset mapping
                        # as the USD loader; wheels carry recipes, not NPZ assets.
                        path = AssetResolver().resolve(entity).usd_path.parent / geometry
                        self.cargo_corners[entity.entity_id] = containment_vertices(
                            str(path), path.stat().st_mtime_ns
                        )
                        self.cargo_blocks[entity.entity_id] = _containment_asset_blocks(
                            str(path), path.stat().st_mtime_ns
                        )
                    else:
                        self.cargo_corners[entity.entity_id] = np.asarray(
                            tuple(
                                product((-half[0], half[0]), (-half[1], half[1]), (0, 2 * half[2]))
                            ),
                            dtype=float,
                        )
                definitions.append(entity)
            self.definitions = tuple(definitions)
            self.parts = {e.entity_id: e for e in self.definitions}
        self.cargo_bounds = {
            name: np.asarray(tuple(product(*zip(points.min(0), points.max(0)))))
            for name, points in self.cargo_corners.items()
        }
        self.mass_kg = sum(self.parts[name].parameters["mass_kg"] for name in self.corners)
        self.mass_kg += sum(self.parts[n].parameters["mass_kg"] for n in self.cargo_ids)
        self.tray = self.parts["tray"]
        self.sampled = {
            "seed": seed,
            "tray_start_y_m": self.tray.position[1],
            "carton_offset_m": offset,
            "carton_start_m": self.parts["base"].position,
            "carton_usd_path": self.parts["base"].parameters["usd_path"],
            "tray_usd_path": self.tray.parameters["usd_path"],
            "pickup_region_xy_m": tuple(
                tuple(float(v) for v in row) for row in self.packing.pickup_region_xy_m
            )
            if self.packing and self.packing.get("pickup_region_xy_m")
            else None,
        }
        self.sampled["cargo_assets"] = {
            n: self.parts[n].parameters["usd_path"] for n in self.cargo_ids
        }
        self.sampled["cargo_initial_poses"] = {
            n: {
                "position_m": self.parts[n].position,
                "orientation_wxyz": self.parts[n].parameters.get(
                    "initial_orientation_wxyz", (1, 0, 0, 0)
                ),
            }
            for n in self.cargo_ids
        }
        self.since = None

    def sample_pickup_poses(self, rng):
        """Standalone pickup layout; compositions may already own the cargo poses."""
        return _sample_pickup_poses(self.definitions, self.cargo_ids, self.packing, rng)

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self.since = None
        for entity in self.definitions:
            if entity.role not in {"movable", "movable_container"}:
                continue
            p = entity.parameters
            angle = p.get("initial_angle_rad", 0)
            axis = p.get("hinge_axis_local", (0, 0, 1))
            orientation = (cos(angle / 2), *(v * sin(angle / 2) for v in axis))
            if self.packing and entity.entity_id in self.corners:
                from ruabench.experts.geometry import multiply

                yaw = self.packing.carton_yaw_rad
                orientation = multiply((cos(yaw / 2), 0, 0, sin(yaw / 2)), orientation)
            elif entity.entity_id in self.cargo_ids:
                orientation = tuple(p.get("initial_orientation_wxyz", (1, 0, 0, 0)))
            context.set_initial_pose(entity.entity_id, entity.position, orientation)

    def angles(self, state):
        base = state["entities"]["base"]
        return {
            name: hinge.measure(base, state["entities"][name])
            for name, hinge in self.hinges.items()
        }

    def closed(self, state):
        return all(
            abs(angle) <= self.config.closed_angle_tolerance_rad
            and abs(rate) <= self.config.closed_rate_tolerance_rad_s
            for angle, rate, _ in self.angles(state).values()
        )

    def update(self, state, dt):
        commands = [DeviceCommand("conveyor", self.config.belt_speed_m_s)]
        reaction = [0.0, 0.0, 0.0]
        for name, (_, rate, axis) in self.angles(state).items():
            item = state["entities"][name]
            p = self.parts[name].parameters
            center = p["parts"][0]["position"]
            lever = [sum(item["rotation"][i][j] * center[j] for j in range(3)) for i in range(3)]
            gravity = p["mass_kg"] * 9.81 * (lever[0] * axis[1] - lever[1] * axis[0])
            limit = p["hinge_friction_nm"]
            # A bounded static-friction reaction has no preferred flap angle.
            magnitude = max(-limit, min(limit, -gravity - p["hinge_inertia_kg_m2"] * rate / dt))
            magnitude -= p["hinge_damping_nm_s"] * rate
            torque = tuple(magnitude * v for v in axis)
            reaction = [reaction[i] - torque[i] for i in range(3)]
            commands.append(BodyWrenchCommand(name, torque_nm=torque))
        commands.append(BodyWrenchCommand("base", torque_nm=tuple(reaction)))
        return tuple(commands)

    def step_substep_forces(self, scene, dt):
        base_obj = scene.get("base")
        _, _, base_rot, _, base_ang = base_obj.read_substep_kinematics(dt)
        base_stub = {"rotation": base_rot, "angular_velocity": base_ang}
        reaction = [0.0, 0.0, 0.0]
        for name, hinge in self.hinges.items():
            obj = scene.get(name)
            _, _, rot, _, ang = obj.read_substep_kinematics(dt)
            _, rate, axis = hinge.measure(base_stub, {"rotation": rot, "angular_velocity": ang})
            p = self.parts[name].parameters
            center = p["parts"][0]["position"]
            lever = [sum(rot[i][j] * center[j] for j in range(3)) for i in range(3)]
            gravity = p["mass_kg"] * 9.81 * (lever[0] * axis[1] - lever[1] * axis[0])
            limit = p["hinge_friction_nm"]
            magnitude = max(-limit, min(limit, -gravity - p["hinge_inertia_kg_m2"] * rate / dt))
            magnitude -= p["hinge_damping_nm_s"] * rate
            torque = tuple(float(magnitude * v) for v in axis)
            reaction = [reaction[i] - torque[i] for i in range(3)]
            obj.apply_wrench((0.0, 0.0, 0.0), torque)
        base_obj.apply_wrench((0.0, 0.0, 0.0), tuple(float(v) for v in reaction))

    def loaded(self, state):
        if not self.closed(state) or not self.packed(state):
            return False
        entities = state["entities"]
        tray, base = entities["tray"], entities["base"]
        if min(base["rotation"][2][2], tray["rotation"][2][2]) < 0.98:
            return False
        inside = self.tray.parameters["interior_half_size"]
        floor = self.tray.parameters["support_height_m"]
        for name, corners in self.corners.items():
            item = entities[name]
            if (
                item.get("grasped", False)
                or (item.get("contact_force_n") or {}).get("robot_n", 0) > 0.05
            ):
                return False
            if max(abs(v) for v in self.relative_velocity(item, tray)) > 0.03:
                return False
        bottom_z = min(p[2] for p in self.corners["base"])
        bottom = [p for p in self.corners["base"] if abs(p[2] - bottom_z) < 1e-9]
        for point in bottom:
            world = RigidPoint(point).position(base)
            delta = [world[i] - tray["position"][i] for i in range(3)]
            local = [sum(tray["rotation"][j][i] * delta[j] for j in range(3)) for i in range(3)]
            if (
                any(abs(local[i]) > inside[i] + 0.002 for i in (0, 1))
                or local[2] < floor - 0.002
                or local[2] > floor + 0.006
            ):
                return False
        support = base.get("support_contact_force_w", {}).get("tray", (0, 0, 0))
        upward = sum(support[i] * tray["rotation"][i][2] for i in range(3))
        required_support = self.mass_kg * 9.81 * 0.4
        return (
            base.get("support_contact_n", {}).get("tray", 0) > required_support
            and upward > required_support
            and abs(base["position"][2] - tray["floor_z"]) < 0.006
        )

    def cargo_inside(self, name, state, *, released=True, check_velocity=True):
        base, item = state["entities"]["base"], state["entities"][name]
        half = self.parts["base"].parameters["interior_half_size"]
        floor = self.parts["base"].parameters["support_height_m"]
        if released and (
            item.get("grasped", False)
            or (item.get("contact_force_n") or {}).get("robot_n", 0) > 0.05
        ):
            return False
        padding = self.parts[name].parameters.get("containment_padding_m", 0)
        bounds = getattr(self, "cargo_bounds", {}).get(name)
        if bounds is not None:
            radii = getattr(self, "_cargo_bound_radii", None)
            if radii is None:
                radii = self._cargo_bound_radii = {}
            cached_r = radii.get(name)
            if cached_r is None or cached_r[0] != id(bounds):
                item_r = float(np.sqrt((bounds * bounds).sum(axis=1)).max())
                radii[name] = (id(bounds), item_r)
            else:
                item_r = cached_r[1]
            ip = item["position"]
            bp = base["position"]
            dx = ip[0] - bp[0]
            dy = ip[1] - bp[1]
            dz = ip[2] - bp[2]
            hx = max(0.0, half[0] + 0.002 - padding)
            hy = max(0.0, half[1] + 0.002 - padding)
            hz = max(abs(floor - 0.002 + padding), abs(floor + half[2] + 0.002 - padding))
            max_dist = sqrt(hx * hx + hy * hy + hz * hz) + item_r + 1e-4
            if dx * dx + dy * dy + dz * dz > max_dist * max_dist:
                return False
            # Conservative broad phase; boundary cases keep the complete mesh test.
            points = (
                np.einsum(
                    "ij,kj->ik",
                    bounds,
                    np.asarray(item["rotation"]),
                    optimize=False,
                )
                + item["position"]
            )
            local_bounds = np.einsum(
                "ij,jk->ik",
                points - base["position"],
                np.asarray(base["rotation"]),
                optimize=False,
            )
            lower = np.asarray(
                [-half[0] - 0.002 + padding, -half[1] - 0.002 + padding, floor - 0.002 + padding]
            )
            upper = np.asarray(
                [
                    half[0] + 0.002 - padding,
                    half[1] + 0.002 - padding,
                    floor + half[2] + 0.002 - padding,
                ]
            )
            lo, hi = local_bounds.min(0), local_bounds.max(0)
            # This margin only selects the fast path; scoring limits stay unchanged.
            margin = 1e-10
            if (hi < lower - margin).any() or (lo > upper + margin).any():
                return False
            if (lo > lower + margin).all() and (hi < upper - margin).all():
                return not check_velocity or all(
                    abs(v) < 0.03 for v in self.relative_velocity(item, base)
                )
        vertices = self.cargo_corners[name]
        blocks = getattr(self, "cargo_blocks", {}).get(name)
        if blocks is not None:
            boxes, indices = blocks
            world = (
                np.einsum("bij,kj->bik", boxes, np.asarray(item["rotation"]), optimize=False)
                + item["position"]
            )
            local_boxes = np.einsum(
                "bij,jk->bik",
                world - base["position"],
                np.asarray(base["rotation"]),
                optimize=False,
            )
            lower = np.asarray(
                [-half[0] - 0.002 + padding, -half[1] - 0.002 + padding, floor - 0.002 + padding]
            )
            upper = np.asarray(
                [
                    half[0] + 0.002 - padding,
                    half[1] + 0.002 - padding,
                    floor + half[2] + 0.002 - padding,
                ]
            )
            lo, hi = local_boxes.min(1), local_boxes.max(1)
            # A transformed block encloses every original vertex in that block.
            # Near a scoring boundary retain the original full-precision test.
            margin = 1e-10
            if ((hi < lower - margin) | (lo > upper + margin)).any():
                return False
            certain = ((lo > lower + margin) & (hi < upper - margin)).all(1)
            if certain.all():
                return not check_velocity or all(
                    abs(v) < 0.03 for v in self.relative_velocity(item, base)
                )
            if certain.any():
                vertices = vertices[
                    np.concatenate([i for i, skip in zip(indices, certain) if not skip])
                ]
        # Keep geometry checks off BLAS workers while the recorder forks ffmpeg.
        points = (
            np.einsum(
                "ij,kj->ik",
                vertices,
                np.asarray(item["rotation"]),
                optimize=False,
            )
            + item["position"]
        )
        local = np.einsum(
            "ij,jk->ik",
            points - base["position"],
            np.asarray(base["rotation"]),
            optimize=False,
        )
        if (
            (np.abs(local[:, :2]) > np.asarray(half[:2]) + 0.002 - padding).any()
            or local[:, 2].min() < floor - 0.002 + padding
            or local[:, 2].max() > floor + half[2] + 0.002 - padding
        ):
            return False
        return not check_velocity or all(abs(v) < 0.03 for v in self.relative_velocity(item, base))

    @staticmethod
    def relative_velocity(item, frame):
        return (item["velocity"][i] - frame["velocity"][i] for i in range(3))

    def packed(self, state):
        return all(self.cargo_inside(n, state) for n in self.cargo_ids)

    def _over_tray(self, state):
        entities = state["entities"]
        if "tray" not in entities or "half_size" not in entities["tray"]:
            return False
        base, tray = entities["base"], entities["tray"]
        local = np.asarray(tray["rotation"]).T @ (np.asarray(base["position"]) - tray["position"])
        return all(abs(local[i]) < tray["half_size"][i] for i in range(2))

    def _far_flap_orientation(self, state):
        return _expert.far_flap_orientation(_facade, self, state)

    def expert_targets(self, selector, state, completed, context):
        return _expert.expert_targets(__class__, self, selector, state, completed, context)

    def expert_step(self, step, state):
        return _expert.expert_step(_facade, self, step, state)

    def expert_target(self, name, state, context, step):
        return _expert.expert_target(_facade, __class__, self, name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        return _expert.expert_condition(_facade, __class__, self, name, state, context, condition)

    def _update_bottom_clearance(self, state):
        if self.packing:
            base = state["entities"]["base"]
            base["bottom_vertices_local_m"] = self.corners["base"]
            base["bottom_clearance_m"] = max(
                0.0,
                -min(
                    sum(base["rotation"][2][i] * point[i] for i in range(3))
                    for point in self.corners["base"]
                ),
            )

    def evaluate(self, state):
        self._update_bottom_clearance(state)
        entities = state["entities"]
        if any(entities[name]["position"][2] < 0.6 for name in self.cargo_ids):
            return TaskResult(TaskStatus.FAILURE, "cargo_dropped")
        if any(entities[name]["position"][2] < 0.6 for name in (*self.corners, "tray")):
            return TaskResult(TaskStatus.FAILURE, "carton_or_tray_dropped")
        now = state["sim_time_s"]
        ready = self.loaded(state)
        self.since = (now if self.since is None else self.since) if ready else None
        metrics = {
            "packed_count": sum(self.cargo_inside(n, state) for n in self.cargo_ids),
            "required_objects": len(self.cargo_ids),
            "closed": float(self.closed(state)),
            "loaded": float(ready),
            "stable_s": 0.0 if self.since is None else now - self.since,
            "tray_y_m": entities["tray"]["position"][1],
            "tray_support_n": entities["base"].get("support_contact_n", {}).get("tray", 0),
        }
        if entities["tray"]["position"][1] > self.config.shipping_y_m:
            return TaskResult(TaskStatus.FAILURE, "missed_carton_shipment", metrics)
        if self.since is not None and now - self.since >= self.config.required_dwell_s:
            return TaskResult(TaskStatus.SUCCESS, "closed_carton_shipped", metrics)
        return TaskResult(TaskStatus.RUNNING, metrics=metrics)

    def packed_count_for_video(self, state):
        return sum(self.cargo_inside(n, state) for n in self.cargo_ids)

    def video_labels(self, state):
        angles = " | ".join(
            f"{name}: {a * 180 / 3.141592653589793:.1f} deg"
            for name, (a, _, _) in self.angles(state).items()
        )
        tray_y = state["entities"]["tray"]["position"][1]
        stable = 0 if self.since is None else state["sim_time_s"] - self.since
        support = state["entities"]["base"].get("support_contact_n", {}).get("tray", 0)
        return (
            f"Pack four objects, close flaps and ship | t={state['sim_time_s']:.1f}s | Tray y={tray_y:.3f}m / deadline={self.config.shipping_y_m:.2f}m",
            angles,
            f"Packed: {self.packed_count_for_video(state)}/{len(self.cargo_ids)} | Closed: {self.closed(state)} | Loaded: {self.loaded(state)} | Stable: {stable:.2f}/{self.config.required_dwell_s:.1f}s | Tray support: {support:.3f}N",
        )


class ScoredCartonShipTask(CartonShipTask):
    """Standalone carton shipment with its own scoring and settling rules."""

    config_fields = CartonShipTask.config_fields | {"packing_dwell_s"}
    evaluate = BaseTask.evaluate

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self._reset_packing_score()

    def reset(self, context, rng):
        super().reset(context, rng)
        self._reset_packing_score()

    def _reset_packing_score(self):
        self.packed_cargo = set()
        self.credited_cargo = set()
        self.packing_since = {}
        self._packing_progress_started = False
        self.closed_achieved = False
        self.loaded_achieved = False
        self.success_achieved = False

    def update(self, state, dt):
        # Seed the clock from the settled snapshot before the first physics step.
        if not self._packing_progress_started:
            self.update_packing_progress(state)
        return super().update(state, dt)

    def packed_count_for_video(self, state):
        return len(self.packed_cargo)

    @staticmethod
    def relative_velocity(item, frame):
        # Positions refer to body origins, so use their link velocities rather
        # than COM velocities when the authored centre of mass is offset.
        offset = [item["position"][i] - frame["position"][i] for i in range(3)]
        omega = frame.get("angular_velocity", (0, 0, 0))
        spin = np.cross(omega, offset)
        item_velocity = item.get("link_velocity", item["velocity"])
        frame_velocity = frame.get("link_velocity", frame["velocity"])
        return [item_velocity[i] - frame_velocity[i] - spin[i] for i in range(3)]

    def update_packing_progress(self, state):
        self._packing_progress_started = True
        now = state["sim_time_s"]
        dwell = self.config.get("packing_dwell_s", 0.2)
        for name in self.cargo_ids:
            if name in self.packed_cargo:
                if not self.cargo_inside(name, state, check_velocity=False):
                    self.packed_cargo.remove(name)
                    self.packing_since.pop(name, None)
                continue
            if self.cargo_inside(name, state):
                since = self.packing_since.setdefault(name, now)
                if now - since >= dwell - 1e-9:
                    self.packed_cargo.add(name)
                    self.credited_cargo.add(name)
            else:
                self.packing_since.pop(name, None)

    @staticmethod
    def _packing_points(cargo_count, closed, loaded, shipped):
        return {
            "r1": 10 * cargo_count,
            "r2": 20 if closed else 0,
            "r3": 30 if loaded else 0,
            "native": 10 if shipped else 0,
        }

    @property
    def subtask_weights(self):
        return self._packing_points(len(self.cargo_ids), True, True, True)

    def subtask_scores(self):
        """Return cumulative milestone credit, separate from live acceptance."""
        return self._packing_points(
            len(self.credited_cargo),
            self.closed_achieved,
            self.loaded_achieved,
            self.success_achieved,
        )

    def state_fields(self):
        return {
            "packing_progress": {
                "confirmed_ids": sorted(self.packed_cargo),
                "settling_since_s": dict(self.packing_since),
            },
            "shipping_progress": {
                "closed_achieved": self.closed_achieved,
                "loaded_achieved": self.loaded_achieved,
                "success_achieved": self.success_achieved,
            },
        }

    def check_subtasks(self, state):
        self._update_bottom_clearance(state)
        self.update_packing_progress(state)
        entities = state["entities"]
        failure = ""
        if any(entities[name]["position"][2] < 0.6 for name in self.cargo_ids):
            failure = "cargo_dropped"
        elif any(entities[name]["position"][2] < 0.6 for name in (*self.corners, "tray")):
            failure = "carton_or_tray_dropped"
        now = state["sim_time_s"]
        ready = not failure and self.loaded(state)
        # Completed subtasks keep their credit. Only the live predicates may
        # start or reset the uninterrupted final success dwell below.
        self.closed_achieved = self.closed_achieved or (
            not failure and self.packed(state) and self.closed(state)
        )
        self.loaded_achieved = self.loaded_achieved or (
            ready and entities["tray"]["position"][1] <= self.config.shipping_y_m
        )
        self.since = (now if self.since is None else self.since) if ready else None
        self._score_metrics = {
            "packed_count": len(self.packed_cargo),
            "packed_ready_count": sum(self.cargo_inside(n, state) for n in self.cargo_ids),
            "required_objects": len(self.cargo_ids),
            "closed": float(self.closed(state)),
            "loaded": float(ready),
            "closed_achieved": float(self.closed_achieved),
            "loaded_achieved": float(self.loaded_achieved),
            "success_achieved": float(self.success_achieved),
            "stable_s": 0.0 if self.since is None else now - self.since,
            "tray_y_m": entities["tray"]["position"][1],
            "tray_support_n": entities["base"].get("support_contact_n", {}).get("tray", 0),
        }
        if not failure and entities["tray"]["position"][1] > self.config.shipping_y_m:
            failure = "missed_carton_shipment"
        complete = (
            not failure
            and self.since is not None
            and now - self.since >= self.config.required_dwell_s
        )
        if complete:
            self.success_achieved = True
            self._score_metrics["success_achieved"] = 1.0
        checks = {name: name in self.credited_cargo for name in self.cargo_ids}
        checks.update(closed=self.closed_achieved, loaded=self.loaded_achieved, native=complete)
        if "packing_progress" in state:
            state.update(self.state_fields())
        return checks, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "closed_carton_shipped"
        return TaskStatus.RUNNING, ""

    def calculate_score(self, subtasks, status):
        points = self._packing_points(
            sum(subtasks[name] for name in self.cargo_ids),
            subtasks["closed"],
            subtasks["loaded"],
            status == TaskStatus.SUCCESS,
        )
        metrics = dict(self._score_metrics)
        metrics.update({f"subtask_{key}": bool(value) for key, value in subtasks.items()})
        metrics.update({f"score_{key}": value for key, value in points.items()})
        subtotal = sum(points.values())
        score = 100 if status == TaskStatus.SUCCESS else subtotal
        metrics["score_completion_adjustment"] = score - subtotal
        return score, metrics


# Compatibility names retained for the original task module.
_containment_vertices = containment_vertices
