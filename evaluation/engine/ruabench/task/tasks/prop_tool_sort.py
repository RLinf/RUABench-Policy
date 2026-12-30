"""Prop a toolbox and match three pieces to recesses in moving covered cases."""

from dataclasses import replace
from math import cos, hypot, isfinite, pi, sin

from ruabench.core.geom import quat_from_yaw
from ruabench.core.language import instruction_template
from ruabench.env.scene.objects import rotation_matrix
from ruabench.env.scene.scene_types import DeviceCommand, configured_entities
from ruabench.task.base import ContinuousTask, TaskStatus
from ruabench.task.shared.domain.w_u17_shared import choose_finish
from ruabench.task.shared.progress_score import weighted_score

BAR_IDS = ("table_bar_short", "part2", "table_bar_long")
TOOLBOX_CLEARANCE_M = 0.005
LONG_PROP_LIFT_END_PADDING_M = 0.006


def yaw_quaternion(quaternion, angle):
    w, x, y, z = quaternion
    c, _, _, s = quat_from_yaw(angle)
    return (c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w)


def planar_bounds(entity):
    """Conservative world bounds of the declared collision components."""
    rotation = rotation_matrix(entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
    parts = [p for p in entity.parameters.get("parts", ()) if p.get("collision", True)] or [
        {"half_size": entity.parameters["half_size"], "position": (0, 0, 0)}
    ]
    lower, upper = [float("inf")] * 2, [-float("inf")] * 2
    for part in parts:
        if not part.get("collision", True):
            continue
        offset = part.get("position", (0, 0, 0))
        half = part["half_size"]
        for axis in range(2):
            center = entity.position[axis] + sum(rotation[axis][k] * offset[k] for k in range(3))
            extent = sum(abs(rotation[axis][k]) * half[k] for k in range(3))
            lower[axis] = min(lower[axis], center - extent)
            upper[axis] = max(upper[axis], center + extent)
    return tuple(lower), tuple(upper)


def overlap(first, second, clearance=0):
    return all(
        first[0][k] < second[1][k] + clearance and second[0][k] < first[1][k] + clearance
        for k in range(2)
    )


def inside_bounds(bounds, support, clearance):
    return all(
        support[0][k] + clearance <= bounds[0][k] and bounds[1][k] <= support[1][k] - clearance
        for k in range(2)
    )


def validate_toolbox_clearance(context):
    """Check the placed static box against the actual workcell collision geometry."""
    from pxr import Usd, UsdGeom, UsdPhysics

    box = context.get("box")
    stage = box.sim.stage
    surface = stage.GetPrimAtPath(context.get("conveyor").prim_path)
    table = stage.GetPrimAtPath(context.get("table_support").prim_path)
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), ["default", "proxy", "render", "guide"], False, True
    )

    def colliders(root):
        bounds = []
        if root:
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                    continue
                extent = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if extent.IsEmpty():
                    raise ValueError(f"Missing Task 53 collision bounds at {prim.GetPath()}")
                bounds.append(
                    (prim.GetPath(), tuple(extent.GetMin())[:2], tuple(extent.GetMax())[:2])
                )
        if not bounds:
            raise ValueError("Missing Task 53 collision geometry for toolbox clearance check")
        return bounds

    table_bounds = colliders(table)
    # The conveyor entity is bound to the belt surface. Its parent also holds the rails.
    conveyor_bounds = colliders(surface.GetParent() if surface else surface)
    for box_path, lower, upper in colliders(stage.GetPrimAtPath(box.prim_path)):
        footprint = (lower, upper)
        if not any(
            inside_bounds(footprint, (lo, hi), TOOLBOX_CLEARANCE_M) for _, lo, hi in table_bounds
        ):
            raise ValueError(f"Task 53 toolbox needs 5 mm of table-edge clearance: {box_path}")
        for conveyor_path, lo, hi in conveyor_bounds:
            if overlap(footprint, (lo, hi), TOOLBOX_CLEARANCE_M):
                raise ValueError(
                    f"Task 53 toolbox needs 5 mm of clearance from conveyor collider "
                    f"{conveyor_path}: {box_path}"
                )


def upward_support(entity, support):
    return entity.get("support_contact_force_w", {}).get(support, (0, 0, 0))[2]


def robot_contact(entity):
    force = entity.get("contact_force_n") or {}
    return force.get("robot_n", force.get("left_finger_n", 0) + force.get("right_finger_n", 0))


class PropToolSortTask(ContinuousTask):
    task_id = "C-PROP-TOOL-SORT-01"
    instruction = instruction_template(task_id)
    retain_partial_score_on_expert_failure = True
    subtask_weights = {
        "lid_opened": 10,
        "prop_supported": 10,
        "banana_removed": 10,
        "unequal_l_seated": 20,
        "equal_l_seated": 20,
        "bar_seated": 20,
        "native": 10,
    }
    config_fields = ContinuousTask.config_fields | {
        "carrier_speed_m_s",
        "lid_open_dwell_s",
        "prop_dwell_s",
        "inspection_dwell_s",
        "insertion_dwell_s",
        "source_xy_jitter_m",
        "source_min_x_shift_m",
        "source_yaw_jitter_deg",
        "table_sampling_regions",
        "long_prop_grasp_workspace_xy_m",
        "long_prop_grasp_half_size_xy_m",
        "table_placement_clearance_m",
        "banana_xy_offset_ranges_m",
        "banana_yaw_jitter_deg",
        "table_bar_xy_jitter_m",
        "table_bar_yaw_jitter_deg",
        "carrier_xy_jitter_m",
        "carrier_yaw_jitter_deg",
        "shuffle_l_cases",
        "work_area_min_y_m",
        "work_area_max_y_m",
        "preparation_deadline_y_m",
        "staging_positions_m",
        "lid_parking_positions_m",
        "banana_parking_position_m",
        "max_pickup_radius_m",
        "robot_base_xy_m",
        "lid_root_height_m",
    }

    def validate_config(self):
        super().validate_config()
        for name in (
            "carrier_speed_m_s",
            "lid_open_dwell_s",
            "prop_dwell_s",
            "inspection_dwell_s",
            "insertion_dwell_s",
        ):
            value = self.config[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")
        if not (
            self.config.work_area_min_y_m
            < self.config.preparation_deadline_y_m
            < self.config.work_area_max_y_m
        ):
            raise ValueError("The first-case center must lie inside the operation window")
        for name, count in (("staging_positions_m", 2), ("lid_parking_positions_m", 5)):
            positions = self.config[name]
            if len(positions) != count or any(
                len(p) != 3 or not all(isfinite(v) for v in p) for p in positions
            ):
                raise ValueError(f"{name} requires {count} finite xyz positions")
        for name in (
            "source_xy_jitter_m",
            "table_bar_xy_jitter_m",
            "carrier_xy_jitter_m",
        ):
            if len(self.config[name]) != 2 or any(
                not isfinite(v) or v < 0 for v in self.config[name]
            ):
                raise ValueError(f"{name} requires two finite nonnegative bounds")
        min_shift = self.config.get("source_min_x_shift_m", 0.0)
        if not isfinite(min_shift) or not 0 <= min_shift <= self.config.source_xy_jitter_m[0]:
            raise ValueError("source_min_x_shift_m must be within the source X shift range")
        for name in (
            "source_yaw_jitter_deg",
            "banana_yaw_jitter_deg",
            "table_placement_clearance_m",
            "table_bar_yaw_jitter_deg",
            "carrier_yaw_jitter_deg",
            "max_pickup_radius_m",
            "lid_root_height_m",
        ):
            if not isfinite(self.config[name]) or self.config[name] < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for bounds in self.config.banana_xy_offset_ranges_m:
            if len(bounds) != 2 or not all(isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
                raise ValueError("banana offsets require finite ordered bounds")
        if len(self.config.banana_xy_offset_ranges_m) != 2:
            raise ValueError("banana offsets require X and Y bounds")
        grasp_workspace = self.config.get("long_prop_grasp_workspace_xy_m")
        if grasp_workspace is not None:
            lower, upper = grasp_workspace
            if (
                len(lower) != 2
                or len(upper) != 2
                or any(not isfinite(a) or not isfinite(b) or a >= b for a, b in zip(lower, upper))
            ):
                raise ValueError("long_prop_grasp_workspace_xy_m requires a finite XY rectangle")
        half_size = self.config.get("long_prop_grasp_half_size_xy_m")
        if half_size is not None and (
            len(half_size) != 2 or any(not isfinite(v) or v <= 0 for v in half_size)
        ):
            raise ValueError("long_prop_grasp_half_size_xy_m requires two positive distances")
        regions = set(self.config.table_sampling_regions)
        required = {"table_tool", "long_prop", "short_prop"}
        if not required <= regions <= required | {"table_bar_short", "table_bar_long"}:
            raise ValueError("table regions must cover the tool and both props and may cover bars")
        for regions in self.config.table_sampling_regions.values():
            if not regions:
                raise ValueError("table sampling requires at least one region")
            for region in regions:
                lower, upper = region.bounds_xy_m
                if (
                    len(lower) != 2
                    or len(upper) != 2
                    or any(
                        not isfinite(a) or not isfinite(b) or a >= b for a, b in zip(lower, upper)
                    )
                ):
                    raise ValueError("table regions require finite ordered XY rectangles")
                lo, hi = region.yaw_range_deg
                if not isfinite(lo) or not isfinite(hi) or lo > hi:
                    raise ValueError("table yaw requires finite ordered bounds")

    def sample_banana(self, entities):
        """Move the obstacle and its support together between the source inserts."""
        original = {name: entities[name] for name in ("banana", "insert_banana")}
        anchor = original["banana"].position
        box = planar_bounds(entities["box"])
        for _ in range(256):
            dx, dy = (self.rng.uniform(*bounds) for bounds in self.config.banana_xy_offset_ranges_m)
            angle = self.rng.uniform(-1, 1) * self.config.banana_yaw_jitter_deg * pi / 180
            c, s = cos(angle), sin(angle)
            candidates = {}
            for name, entity in original.items():
                x, y = (entity.position[k] - anchor[k] for k in (0, 1))
                candidates[name] = replace(
                    entity,
                    position=(
                        anchor[0] + dx + c * x - s * y,
                        anchor[1] + dy + s * x + c * y,
                        entity.position[2],
                    ),
                    parameters={
                        **entity.parameters,
                        "initial_orientation_wxyz": yaw_quaternion(
                            entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)), angle
                        ),
                    },
                )
            if any(
                not all(
                    box[0][k] + 0.012 <= bounds[0][k] and bounds[1][k] <= box[1][k] - 0.012
                    for k in (0, 1)
                )
                for bounds in map(planar_bounds, candidates.values())
            ):
                continue
            if any(
                overlap(
                    planar_bounds(candidates["insert_banana"]), planar_bounds(entities[name]), 0.001
                )
                for name in ("insert0", "insert1", "insert2")
            ):
                continue
            occluded = [
                name
                for name in ("part0", "part1", "part2")
                if overlap(planar_bounds(candidates["banana"]), planar_bounds(entities[name]))
            ]
            if occluded:
                entities.update(candidates)
                self.banana_pose = (dx, dy, angle)
                self.banana_occludes = occluded
                return
        raise ValueError("No supported banana placement inside the toolbox")

    def table_reservations(self, entities):
        """Leave physical footprints for the staged L pieces and all parked covers."""
        reserved = [planar_bounds(entities["belt_support"]), planar_bounds(entities["box"])]
        for index, position in enumerate(self.config.staging_positions_m):
            entity = entities[f"part{index}"]
            reserved.append(
                planar_bounds(
                    replace(
                        entity,
                        position=tuple(position),
                        parameters={**entity.parameters, "initial_orientation_wxyz": (1, 0, 0, 0)},
                    )
                )
            )
        for position in self.config.lid_parking_positions_m:
            lid = entities["lid0"]
            reserved.append(
                planar_bounds(
                    replace(
                        lid,
                        position=tuple(position),
                        parameters={**lid.parameters, "initial_orientation_wxyz": (1, 0, 0, 0)},
                    )
                )
            )
        banana = entities["banana"]
        reserved.append(
            planar_bounds(
                replace(
                    banana,
                    position=tuple(self.config.banana_parking_position_m),
                    parameters={**banana.parameters, "initial_orientation_wxyz": (1, 0, 0, 0)},
                )
            )
        )
        return reserved

    def long_prop_grasp_workspace(self, position):
        half_size = self.config.get("long_prop_grasp_half_size_xy_m")
        if half_size is None:
            return self.config.get("long_prop_grasp_workspace_xy_m")
        return tuple(tuple(p + sign * h for p, h in zip(position, half_size)) for sign in (-1, 1))

    def sample_table(self, entities):
        names = ("table_bar_long", "table_bar_short", "long_prop", "short_prop", "table_tool")
        originals = {name: choose_finish(entities[name], self.rng) for name in names}
        if self.config.get("long_prop_grasp_half_size_xy_m") is not None:
            names = ("long_prop", "table_bar_long", "table_bar_short", "short_prop", "table_tool")
        fixed = self.table_reservations(entities)
        clearance = self.config.table_placement_clearance_m
        table = planar_bounds(entities["table_support"])
        base = self.config.robot_base_xy_m
        for _ in range(64):
            occupied, selected = [], {}
            grasp_workspace = self.config.get("long_prop_grasp_workspace_xy_m")
            for name in names:
                original = originals[name]
                for _ in range(256):
                    if name in self.config.table_sampling_regions:
                        region = self.rng.choice(self.config.table_sampling_regions[name])
                        position = tuple(
                            self.rng.uniform(a, b) for a, b in zip(*region.bounds_xy_m)
                        )
                        yaw = self.rng.uniform(*region.yaw_range_deg) * pi / 180
                    else:
                        spread = self.config.table_bar_xy_jitter_m
                        position = tuple(
                            original.position[k] + self.rng.uniform(-spread[k], spread[k])
                            for k in (0, 1)
                        )
                        yaw = (
                            self.rng.uniform(-1, 1)
                            * self.config.table_bar_yaw_jitter_deg
                            * pi
                            / 180
                        )
                    candidate = replace(
                        original,
                        position=(*position, original.position[2]),
                        parameters={
                            **original.parameters,
                            "initial_orientation_wxyz": yaw_quaternion(
                                original.parameters["initial_orientation_wxyz"], yaw
                            ),
                        },
                    )
                    bounds = planar_bounds(candidate)
                    lift_bounds = bounds
                    candidate_workspace = grasp_workspace
                    if name == "long_prop":
                        candidate_workspace = self.long_prop_grasp_workspace(position)
                    if name == "long_prop" and candidate_workspace is not None:
                        (x_min, y_min), (x_max, y_max) = bounds
                        lift_bounds = (
                            (x_min, y_min - LONG_PROP_LIFT_END_PADDING_M),
                            (x_max, y_max + LONG_PROP_LIFT_END_PADDING_M),
                        )
                    reachable = (
                        hypot(position[0] - base[0], position[1] - base[1])
                        <= self.config.max_pickup_radius_m
                    )
                    if (
                        inside_bounds(bounds, table, clearance)
                        and reachable
                        and not any(overlap(bounds, other, clearance) for other in fixed)
                        and not any(overlap(lift_bounds, other, clearance) for other in occupied)
                        and (
                            grasp_workspace is None
                            or name == "long_prop"
                            or not overlap(bounds, grasp_workspace, clearance)
                        )
                    ):
                        selected[name] = candidate
                        occupied.append(lift_bounds)
                        grasp_workspace = candidate_workspace
                        break
                else:
                    break
            else:
                entities.update(selected)
                return
        raise ValueError("No separated table layout preserving staging and cover parking")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        entities = {e.entity_id: e for e in configured_entities(self.task_id, self.config.entities)}
        self.sample_banana(entities)
        anchor = entities["box"].position
        dx = self.rng.uniform(
            -self.config.source_xy_jitter_m[0], -self.config.get("source_min_x_shift_m", 0.0)
        )
        dy = self.rng.uniform(-self.config.source_xy_jitter_m[1], self.config.source_xy_jitter_m[1])
        angle = self.rng.uniform(-1, 1) * self.config.source_yaw_jitter_deg * pi / 180
        c, s = cos(angle), sin(angle)
        source_ids = (
            "box",
            "lid",
            "banana",
            "part0",
            "part1",
            "part2",
            "insert0",
            "insert1",
            "insert2",
            "insert_banana",
        )
        for name in source_ids:
            entity = entities[name]
            x, y = (entity.position[i] - anchor[i] for i in range(2))
            entities[name] = replace(
                entity,
                position=(
                    anchor[0] + dx + c * x - s * y,
                    anchor[1] + dy + s * x + c * y,
                    entity.position[2],
                ),
                parameters={
                    **entity.parameters,
                    "initial_orientation_wxyz": yaw_quaternion(
                        entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)), angle
                    ),
                },
            )
        self.source_pose = (dx, dy, angle)
        box_bounds = planar_bounds(entities["box"])
        clearance = self.config.table_placement_clearance_m
        if not inside_bounds(
            box_bounds, planar_bounds(entities["table_support"]), clearance
        ) or overlap(box_bounds, planar_bounds(entities["belt_support"]), clearance):
            raise ValueError("Toolbox pose exceeds the table or intrudes on the belt")
        self.target_bar = self.rng.choice(BAR_IDS)
        self.sample_table(entities)

        order = [0, 1]
        if self.config.shuffle_l_cases:
            self.rng.shuffle(order)
        target_parts = iter([*order, 2])
        empty_positions = set(self.rng.sample(range(5), 2))
        self.part_for_carrier = tuple(
            None if j in empty_positions else next(target_parts) for j in range(5)
        )
        self.carrier_for_part = {
            part: j for j, part in enumerate(self.part_for_carrier) if part is not None
        }
        self.last_target_carrier = self.carrier_for_part[2]
        prototypes = [entities[f"carrier{j}"] for j in range(5)]
        centers = [e.position for e in prototypes]
        bar_length = 2 * entities[self.target_bar].parameters["half_size"][0]
        bar_slot = self.rng.choice(
            [
                choice
                for choice in prototypes[2].parameters["asset_choices"]
                if abs(choice["parameters"]["nominal_length_m"] - bar_length) < 1e-9
            ]
        )
        prototypes[2] = replace(
            prototypes[2], asset_id=bar_slot["asset_id"], parameters=bar_slot["parameters"]
        )
        self.lid_style = self.rng.choice(
            sorted(
                {
                    choice["parameters"]["handle_style"]
                    for choice in entities["lid0"].parameters["asset_choices"]
                }
            )
        )
        for j, part in enumerate(self.part_for_carrier):
            template = choose_finish(prototypes[part if part is not None else 3], self.rng)
            spread = self.config.carrier_xy_jitter_m
            position = (
                *(centers[j][k] + self.rng.uniform(-spread[k], spread[k]) for k in range(2)),
                centers[j][2],
            )
            yaw = self.rng.uniform(-1, 1) * self.config.carrier_yaw_jitter_deg * pi / 180
            quaternion = yaw_quaternion((1, 0, 0, 0), yaw)
            entities[f"carrier{j}"] = replace(
                template,
                entity_id=f"carrier{j}",
                position=position,
                parameters={**template.parameters, "initial_orientation_wxyz": quaternion},
            )
            lid = entities[f"lid{j}"]
            choice = self.rng.choice(
                [
                    choice
                    for choice in lid.parameters["asset_choices"]
                    if choice["parameters"]["handle_style"] == self.lid_style
                ]
            )
            lid = replace(lid, asset_id=choice["asset_id"], parameters=choice["parameters"])
            entities[lid.entity_id] = replace(
                lid,
                position=(*position[:2], position[2] + self.config.lid_root_height_m),
                parameters={**lid.parameters, "initial_orientation_wxyz": quaternion},
            )
        self.definitions = tuple(entities.values())
        self.specs = entities
        base = self.config.robot_base_xy_m
        pickup_points = [
            entities[name].position
            for name in ("part0", "part1", self.target_bar, "long_prop", "short_prop", "table_tool")
        ]
        pickup_points.extend(self.config.staging_positions_m)
        pickup_points.extend(self.config.lid_parking_positions_m)
        pickup_points.append(self.config.banana_parking_position_m)
        pickup_points.extend(
            (entities[f"carrier{j}"].position[0], y, 0)
            for j in range(5)
            for y in (self.config.work_area_min_y_m, self.config.work_area_max_y_m)
        )
        if any(
            hypot(p[0] - base[0], p[1] - base[1]) > self.config.max_pickup_radius_m
            for p in pickup_points
        ):
            raise ValueError(
                "Required pickup or placement exceeds the configured planar reach bound"
            )
        self.origins = {name: entity.position for name, entity in entities.items()}
        self.sampled = {
            "seed": seed,
            "source_transform": self.source_pose,
            "banana_transform": self.banana_pose,
            "banana_occludes": self.banana_occludes,
            "lid_style": self.lid_style,
            "part_for_carrier": list(self.part_for_carrier),
            "target_bar": self.target_bar,
            "bar_length_m": bar_length,
            "table_tool_asset": entities["table_tool"].parameters.get("usd_path"),
            "positions_m": {name: list(e.position) for name, e in entities.items()},
            "orientations_wxyz": {
                name: list(e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
                for name, e in entities.items()
            },
            "selected_assets": {
                name: e.parameters["usd_path"]
                for name, e in entities.items()
                if e.parameters.get("usd_path")
            },
        }
        self._geometry = {}
        self.process = {}
        self.reset_state()

    def reset_state(self):
        self.lid_open_since = None
        self.lid_opened = False
        self.prop_since = self.prepared_at = self.first_arrival_at = self.final_since = None
        self.prop_confirmed = self.banana_taken = self.banana_removed = False
        self.source_grasps = set()
        self.staged_parts = set()
        self.revealed = set()
        self.reveal_since = {}
        self.completed = set()
        self.seated_since = {}
        self.active = 0
        self.failure = ""
        self.outcome = None
        self._score_metrics = {}

    def reset(self, context, rng):
        super().reset(context, rng)
        for entity in self.definitions:
            if entity.entity_id in {"box", "insert0", "insert1", "insert2", "insert_banana"}:
                context.set_initial_pose(
                    entity.entity_id,
                    entity.position,
                    entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )
        context.reset_connections()
        validate_toolbox_clearance(context)

    def background_clutter_spec(self):
        declaration = super().background_clutter_spec()
        if not declaration:
            return None
        from omegaconf import OmegaConf

        declaration = OmegaConf.to_container(declaration, resolve=True)
        dx, dy, yaw = self.source_pose
        box_x, box_y = self.specs["box"].position[:2]
        c, s = cos(yaw), sin(yaw)
        # Reserve the original opening and prop workspace in the sampled box frame.
        corners = []
        for x in (-0.51, -0.025):
            for y in (-0.17, 0.17):
                local_x, local_y = x - (box_x - dx), y - (box_y - dy)
                corners.append(
                    (box_x + c * local_x - s * local_y, box_y + s * local_x + c * local_y)
                )
        xs, ys = zip(*corners)
        reserved = [
            ((-0.08, -2.05), (0.28, 2.05)),
            ((min(xs), min(ys)), (max(xs), max(ys))),
        ]
        grasp_workspace = self.long_prop_grasp_workspace(self.specs["long_prop"].position)
        if grasp_workspace is not None:
            reserved.append(tuple(tuple(point) for point in grasp_workspace))
        for name in ("table_bar_short", "table_bar_long", "table_tool", "long_prop", "short_prop"):
            bounds = planar_bounds(self.specs[name])
            reserved.append(
                tuple(
                    tuple(p[k] + sign * 0.035 for k in range(2)) for p, sign in zip(bounds, (-1, 1))
                )
            )
        for p in self.config.staging_positions_m:
            reserved.append(((p[0] - 0.13, p[1] - 0.10), (p[0] + 0.13, p[1] + 0.10)))
        for p in self.config.lid_parking_positions_m:
            reserved.append(((p[0] - 0.13, p[1] - 0.105), (p[0] + 0.13, p[1] + 0.105)))
        p = self.config.banana_parking_position_m
        reserved.append(((p[0] - 0.13, p[1] - 0.10), (p[0] + 0.13, p[1] + 0.10)))
        declaration["reserved_xy_m"].extend(reserved)
        self.sampled["reserved_workspaces_xy_m"] = reserved
        return declaration

    @staticmethod
    def released_on(obj, support):
        return (
            not obj.get("grasped", False)
            and robot_contact(obj) < 0.01
            and upward_support(obj, support) > 0.01
            and sum(v * v for v in obj["velocity"]) < 0.05**2
        )

    def supported(self, state):
        rod, lid = (state["entities"][name] for name in ("long_prop", "lid"))
        contacts = rod.get("support_contact_n", {})
        return (
            contacts.get("box", 0) > 0.1
            and contacts.get("lid", 0) > 0.03
            and upward_support(lid, "long_prop") > 0.1
            and lid.get("angle_rad", 0) > 1.0
            and not rod.get("grasped", False)
            and not lid.get("grasped", False)
            and robot_contact(rod) < 0.01
            and robot_contact(lid) < 0.01
        )

    def staged(self, state, index):
        obj = state["entities"][f"part{index}"]
        p = self.config.staging_positions_m[index]
        return (
            self.released_on(obj, "table_support")
            and obj["rotation"][2][2] > 0.98
            and all(abs(obj["position"][k] - p[k]) < 0.025 for k in (0, 1))
            and abs(obj["position"][2] - (p[2] + 0.018)) < 0.004
        )

    @staticmethod
    def lid_clear(state, index):
        carrier = state["entities"][f"carrier{index}"]
        return not any(
            abs(lid["position"][0] - carrier["position"][0]) < 0.212
            and abs(lid["position"][1] - carrier["position"][1]) < 0.158
            for name, lid in state["entities"].items()
            if name.startswith("lid") and name != "lid"
        )

    def seated(self, state, part):
        index = self.carrier_for_part[part]
        if index not in self.revealed:
            return False
        name = self.target_bar if part == 2 else f"part{part}"
        obj, carrier = (state["entities"][key] for key in (name, f"carrier{index}"))
        r = carrier["rotation"]
        delta = [obj["position"][k] - carrier["position"][k] for k in range(3)]
        local = [sum(r[k][a] * delta[k] for k in range(3)) for a in range(3)]
        relative = [
            [sum(r[k][a] * obj["rotation"][k][b] for k in range(3)) for b in range(3)]
            for a in range(3)
        ]
        if (
            not self.released_on(obj, f"carrier{index}")
            or upward_support(carrier, "belt_support") <= 0.01
            or relative[2][2] <= 0.98
            or sum((obj["velocity"][k] - carrier["velocity"][k]) ** 2 for k in range(3)) >= 0.04**2
        ):
            return False
        if part in (0, 1):
            if part not in self._geometry:
                from ruabench.task.shared.domain.w_u03_shared import recess_geometry

                self._geometry[part] = recess_geometry(
                    self.specs[f"part{part}"].parameters["usd_path"],
                    self.specs[f"carrier{index}"].parameters["usd_path"],
                )
            fits, bottom = self._geometry[part].project(obj, carrier)
            return bool(fits and abs(bottom - 0.008) < 0.004)
        half = self.specs[f"carrier{index}"].parameters["channel_half_size"]
        extent = [
            sum(abs(relative[a][b]) * obj["half_size"][b] for b in range(3)) for a in range(3)
        ]
        return (
            all(abs(local[k]) + extent[k] <= half[k] + 0.0005 for k in (0, 1))
            and abs(local[2] - extent[2] - 0.008) < 0.004
            and abs(relative[0][0]) > 0.98
        )

    def solid_empty(self, state, index):
        payloads = (
            "long_prop",
            "short_prop",
            "part0",
            "part1",
            "part2",
            "table_bar_short",
            "table_bar_long",
            "table_tool",
        )
        return not any(
            self.released_on(state["entities"][name], f"carrier{index}") for name in payloads
        )

    def update(self, state, dt):
        if self.outcome is not None:
            return ()
        now = state["sim_time_s"]
        lid = state["entities"]["lid"]
        open_stable = (
            lid.get("angle_rad", 0) > 1.0 and abs(lid.get("angular_velocity_rad_s", 0)) < 0.1
        )
        self.lid_open_since = (
            (now if self.lid_open_since is None else self.lid_open_since) if open_stable else None
        )
        if (
            self.lid_open_since is not None
            and now - self.lid_open_since + 1e-9 >= self.config.lid_open_dwell_s
        ):
            self.lid_opened = True
        supported = self.supported(state)
        self.prop_since = (
            (now if self.prop_since is None else self.prop_since) if supported else None
        )
        if self.prop_since is not None and now - self.prop_since >= self.config.prop_dwell_s:
            self.prop_confirmed = True
        banana = state["entities"]["banana"]
        self.banana_taken |= banana.get("grasped", False)
        if self.banana_taken and self.released_on(banana, "table_support"):
            self.banana_removed = True
        bar = state["entities"]["part2"]
        before_bar_inspection = self.last_target_carrier not in self.revealed
        if (
            self.target_bar == "part2"
            and before_bar_inspection
            and not bar.get("grasped", False)
            and sum((bar["position"][k] - self.specs["part2"].position[k]) ** 2 for k in range(3))
            > 0.04**2
        ):
            self.failure = "bar_removed_before_case_inspection"
        for part, name in enumerate(("part0", "part1", self.target_bar)):
            obj = state["entities"][name]
            if obj.get("grasped", False) and part not in self.source_grasps:
                if part == 2 and name == "part2" and before_bar_inspection:
                    self.failure = "bar_taken_before_case_inspection"
                elif name in ("part0", "part1", "part2") and not supported:
                    self.failure = "source_part_taken_without_prop"
                else:
                    self.source_grasps.add(part)
            if part < 2 and part in self.source_grasps and self.staged(state, part):
                self.staged_parts.add(part)
        if self.prop_confirmed and len(self.staged_parts) == 2 and self.prepared_at is None:
            self.prepared_at = now
        first = state["entities"]["carrier0"]
        if (
            self.first_arrival_at is None
            and first["position"][1] >= self.config.preparation_deadline_y_m
        ):
            self.first_arrival_at = now
            if self.prepared_at is None:
                self.failure = "preparation_not_finished_before_first_case"
        for index in range(self.last_target_carrier + 1):
            carrier = state["entities"][f"carrier{index}"]
            in_window = (
                self.config.work_area_min_y_m
                <= carrier["position"][1]
                <= self.config.work_area_max_y_m
            )
            clear = self.lid_clear(state, index)
            if clear and index not in self.revealed:
                if self.prepared_at is None or index != self.active or not in_window:
                    self.failure = "case_opened_before_preparation_or_out_of_order"
                else:
                    self.reveal_since.setdefault(index, now)
                    if now - self.reveal_since[index] >= self.config.inspection_dwell_s:
                        self.revealed.add(index)
            elif not clear and index not in self.revealed:
                self.reveal_since.pop(index, None)
            part = self.part_for_carrier[index]
            if part is None:
                if not self.solid_empty(state, index):
                    self.failure = "solid_case_received_payload"
                elif index in self.revealed:
                    self.completed.add(index)
            elif index not in self.completed:
                if clear and part in self.source_grasps and self.seated(state, part):
                    since = self.seated_since.setdefault(index, now)
                    if now - since >= self.config.insertion_dwell_s:
                        self.completed.add(index)
                else:
                    self.seated_since.pop(index, None)
            if (
                carrier["position"][1] > self.config.work_area_max_y_m
                and index not in self.completed
            ):
                self.failure = f"missed_moving_case_{index}"
        while self.active in self.completed:
            self.active += 1
        required_objects = ("part0", "part1", self.target_bar, "long_prop")
        for name in (*required_objects, *(f"carrier{j}" for j in self.carrier_for_part.values())):
            if state["entities"][name]["position"][2] < 0.67:
                self.failure = f"object_fell:{name}"
        # Task-owned drive: no per-case stop, scripted transport, or pose writes.
        return (DeviceCommand("conveyor", speed_m_s=self.config.carrier_speed_m_s),)

    def check_subtasks(self, state):
        if self.outcome is not None:
            return {
                key: bool(self.outcome.metrics[f"subtask_{key}"]) for key in self.subtask_weights
            }, (self.outcome.reason if self.outcome.status == TaskStatus.FAILURE else "")
        ready = (
            not self.failure
            and self.lid_opened
            and self.active > self.last_target_carrier
            and all(self.seated(state, part) for part in range(3))
            and self.supported(state)
        )
        now = state["sim_time_s"]
        self.final_since = (
            (now if self.final_since is None else self.final_since) if ready else None
        )
        dwell = now - self.final_since if self.final_since is not None else 0
        checks = {
            "lid_opened": self.lid_opened,
            "prop_supported": self.prop_confirmed,
            "banana_removed": self.banana_removed,
            "unequal_l_seated": self.carrier_for_part[0] in self.completed,
            "equal_l_seated": self.carrier_for_part[1] in self.completed,
            "bar_seated": self.carrier_for_part[2] in self.completed,
            "native": ready
            and dwell + 1e-9 >= self.config.required_dwell_s
            and now <= self.config.timeout_s,
        }
        self._score_metrics = {
            "lid_open_stable_s": now - self.lid_open_since
            if self.lid_open_since is not None
            else 0,
            "prop_stable_s": now - self.prop_since if self.prop_since is not None else 0,
            "two_l_prepared": len(self.staged_parts) == 2,
            "skipped_empty_cases": sum(self.part_for_carrier[j] is None for j in self.completed),
            "completed_cases": len(self.completed),
            "stable_s": dwell,
            "active_carrier": self.active,
            "belt_speed_m_s": self.config.carrier_speed_m_s,
            "prepared_before_first_case": self.prepared_at is not None
            and (self.first_arrival_at is None or self.prepared_at <= self.first_arrival_at),
        }
        return checks, self.failure

    def verify(self, state, checked):
        if self.outcome is not None:
            return self.outcome.status, self.outcome.reason
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "three_matching_parts_seated"
        if state["sim_time_s"] >= self.config.timeout_s:
            return TaskStatus.FAILURE, "timeout"
        return TaskStatus.RUNNING, ""

    def calculate_score(self, subtasks, status):
        if self.outcome is not None:
            return self.outcome.score, dict(self.outcome.metrics)
        score, metrics = weighted_score(status, self.subtask_weights, subtasks)
        return score, {**self._score_metrics, **metrics}

    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        result = super().evaluate(state)
        if result.status != TaskStatus.RUNNING:
            self.outcome = result
        return result

    def state_fields(self):
        return {
            "tool_sort": {
                "active_carrier": self.active,
                "completed": sorted(self.completed),
                "revealed": sorted(self.revealed),
                "staged_parts": sorted(self.staged_parts),
                "lid_opened": self.lid_opened,
                "prop_confirmed": self.prop_confirmed,
                "banana_removed": self.banana_removed,
            }
        }
