"""Mixed parcels and category rejects on a continuously moving conveyor."""

from dataclasses import replace
from math import cos, isfinite, radians
from types import SimpleNamespace
from typing import Mapping

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.geom import quat_from_yaw
from ruabench.env.scene.objects import rotation_matrix
from ruabench.env.scene.scene_types import DeviceCommand, JointPositionCommand, configured_entities
from ruabench.task.base import BaseTask, TaskResult, TaskStatus
from ruabench.task.shared.parcel_flip import (
    MOVING_PARCEL_FLIP_FIELDS,
    ParcelFlipTask,
    finger_forces,
    label_normal,
    parcel_snapshot,
    world_extents,
)
from ruabench.task.shared.sampling import uniform

LABEL_DOWN_QUAT = (0.0, 0.7071067811865476, 0.7071067811865476, 0.0)
LABEL_UP_QUAT = (0.7071067811865476, 0.0, 0.0, 0.7071067811865476)


def _mesh_collider_hull(obj):
    """Read the collision envelope in body coordinates before timed stepping."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull, QhullError

    root = obj.sim.stage.GetPrimAtPath(obj.prim_path)
    cache = UsdGeom.XformCache()
    root_transform = cache.GetLocalToWorldTransform(root)
    inverse = root_transform.GetInverse()
    scale = np.asarray(Gf.Transform(root_transform).GetScale())
    vertices = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        collision = UsdPhysics.CollisionAPI(prim)
        if not collision or collision.GetCollisionEnabledAttr().Get() is False:
            continue
        mesh = UsdGeom.Mesh(prim)
        if not mesh:
            return None
        mesh_points = mesh.GetPointsAttr().Get()
        if mesh_points is None or not len(mesh_points):
            return None
        points = np.asarray(mesh_points, dtype=float)
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
        vertices.append((points @ transform[:3, :3] + transform[3, :3]) * scale)
    if not vertices:
        return None
    points = np.concatenate(vertices)
    try:
        return points[ConvexHull(points).vertices]
    except QhullError:
        return None


class ParcelItemView:
    """Expert-only view of one item; never included in the model observation."""

    _SKIP_CONFIG_KEYS = frozenset({"background_clutter", "entities", "randomization", "items"})

    def __init__(self, owner, item_id):
        self.owner, self.item_id = owner, item_id
        self.parcel_spec = owner.specs[item_id]
        base_cfg = getattr(owner, "_item_view_base_cfg", None)
        if base_cfg is None or base_cfg[0] is not owner.config:
            light = {
                k: OmegaConf.to_container(owner.config[k], resolve=True)
                if OmegaConf.is_config(owner.config[k])
                else owner.config[k]
                for k in owner.config
                if k not in self._SKIP_CONFIG_KEYS
            }
            base_cfg = (owner.config, light)
            owner._item_view_base_cfg = base_cfg
        values = dict(base_cfg[1])
        values["expert"] = dict(values["expert"])
        values["parcel_id"] = item_id
        values["belt_speed_m_s"] = owner.belt_speed_m_s
        values["flip_style"] = owner.item_settings[item_id].get("flip_style", values["flip_style"])
        half = self.parcel_spec.parameters["half_size"]
        expert = values["expert"]
        expert["close_width_m"] = max(0.015, min(0.065, 2 * half[1] - 0.020))
        expert["donor_close_width_m"] = max(0.010, min(0.065, 2 * half[2] - 0.040))
        # The donor holds the trailing end, leaving room for the top grasp at
        # the parcel centre. Crossing both finger bodies at the centre jams.
        expert["grasp_standoff_m"] = -min(0.02, half[0] * 0.3)
        if half[2] < 0.03:
            # A shallower guide pitch keeps its front contact patch on a thin
            # package without driving the fingertip into the belt.
            expert["pusher_pitch_rad"] = 2.0943951023931953
            expert["push_face_offset_m"] = 0.025
            expert["push_speed_m_s"] = 0.25
        self.config = OmegaConf.create(values)
        self._contact_threshold_n = float(values["contact_threshold_n"])
        self._open_width_limit_m = float(expert["open_width_m"]) - 0.003
        self._conveyor_id = values["conveyor_id"]
        self.needs_flip = owner.item_settings[item_id].get("label_down", True)
        self.label_normal_local = (0, 0, 1)
        self.native_progress = None

    @property
    def free_motion_seen(self):
        progress = self.native_progress or self.owner.progress[self.item_id]
        return progress["free_arrival"]

    @property
    def push_excess_observed_m(self):
        progress = self.native_progress or self.owner.progress[self.item_id]
        return progress["push_excess_m"]

    def contacts(self, state):
        return {arm: finger_forces(state, arm, self.item_id) for arm in ("left", "right")}

    def arm_grasped(self, state, arm):
        item = state["entities"][self.item_id]
        width = state["robot_system"]["arms"][arm]["gripper_width_m"]
        hs = item["half_size"]
        return (
            min(self.contacts(state)[arm]) > self._contact_threshold_n
            and (hs[1] if hs[1] < hs[2] else hs[2]) < width < self._open_width_limit_m
        )

    def both_grasped(self, state):
        return all(self.arm_grasped(state, arm) for arm in ("left", "right"))

    belt_top = ParcelFlipTask.belt_top
    lifted = ParcelFlipTask.lifted

    def clear_to_descend(self, state):
        return self.owner.clear_to_descend(state, self.item_id)

    def safe_hover_z(self, state, arm_y, nominal_z):
        return self.owner.safe_hover_z(state, self.item_id, arm_y, nominal_z)

    def supported(self, state):
        belt = state["entities"][self._conveyor_id]
        moving = {**belt, "velocity": belt["surface_velocity_m_s"]}
        return ParcelFlipTask.supported(
            self, {**state, "entities": {**state["entities"], self._conveyor_id: moving}}
        )


class ParcelSortTask(BaseTask):
    def augment_snapshot(self, state, world, offset):
        return parcel_snapshot(
            state,
            world,
            offset,
            self.config.conveyor_id,
            moving=True,
            extra_entities=(self.config.reject_bin_id,),
        )

    @staticmethod
    def run_native_expert(session, config):
        from ruabench.experts.tasks.b_parcel_sort_backend import ParcelSortBackend
        from ruabench.experts.tasks.b_parcel_sort_expert import ParcelSortExpert
        from ruabench.experts.tasks.parcel_flip_backend import run_label_expert

        return run_label_expert(session, config, ParcelSortBackend, ParcelSortExpert)

    task_id = "B-LABEL-UP-03"
    instruction = (
        "Keep the conveyor running. Turn accepted cartons and courier parcels label-up "
        "and return them to the belt. Lift toys and figurines off the belt and place them "
        "in the front tabletop reject bin. "
        "Leave already label-up parcels unchanged."
    )
    required_arm_ids = ("left", "right")
    config_fields = MOVING_PARCEL_FLIP_FIELDS | {
        "items",
        "accepted_categories",
        "trigger_y_m",
        "item_window_s",
        "reject_bin_id",
        "bin_interior_half_size",
        "bin_containment_height_m",
        "outfeed_y_m",
        "flip_style",
        "pass_missed_items",
        "randomization",
    }

    use_paired_state_snapshot = True

    def __init__(self, config):
        self.config = config
        self.pass_missed_items = config.get("pass_missed_items", True)
        self.belt_speed_m_s = float(config.belt_speed_m_s)
        self.validate_config()
        self._cache_fast_config()
        self.sample_episode(self.configured_seed)

    def _cache_fast_config(self):
        cfg = self.config
        self._fast_cfg = SimpleNamespace(
            conveyor_id=str(cfg.conveyor_id),
            reject_bin_id=str(cfg.reject_bin_id),
            contact_threshold_n=float(cfg.contact_threshold_n),
            release_threshold_n=float(cfg.release_threshold_n),
            support_threshold_n=float(cfg.support_threshold_n),
            label_tolerance_rad=float(cfg.label_tolerance_rad),
            cos_label_tolerance=cos(float(cfg.label_tolerance_rad)),
            required_dwell_s=float(cfg.required_dwell_s),
            co_grasp_dwell_s=float(cfg.co_grasp_dwell_s),
            lift_clearance_m=float(cfg.lift_clearance_m),
            support_height_tolerance_m=float(cfg.support_height_tolerance_m),
            placement_margin_m=float(cfg.placement_margin_m),
            relative_speed_limit_m_s=float(cfg.relative_speed_limit_m_s),
            angular_speed_limit_rad_s=float(cfg.angular_speed_limit_rad_s),
            min_settle_dot=cos(
                float(cfg.angular_speed_limit_rad_s) * float(cfg.required_dwell_s) / 2.0
            ),
            lost_height_m=float(cfg.lost_height_m),
            trigger_y_m=float(cfg.trigger_y_m),
            outfeed_y_m=float(cfg.outfeed_y_m),
            window_exit_y_m=float(cfg.window_exit_y_m),
            free_travel_m=float(cfg.free_travel_m),
            push_excess_m=float(cfg.push_excess_m),
            cooperative_rotation_rad=float(cfg.cooperative_rotation_rad),
            downstream_travel_m=float(cfg.downstream_travel_m),
            item_window_s=float(cfg.item_window_s),
            bin_interior_half_size=tuple(float(v) for v in cfg.bin_interior_half_size),
            bin_containment_height_m=float(cfg.bin_containment_height_m),
            accepted_categories=frozenset(cfg.accepted_categories),
        )

    def validate_config(self):
        super().validate_config()
        if tuple(self.config.arm_ids) != self.required_arm_ids:
            raise ValueError("the task requires explicit left and right arm IDs")
        if not isfinite(self.config.belt_speed_m_s) or self.config.belt_speed_m_s <= 0:
            raise ValueError("the conveyor must keep a positive speed")
        if not self.config["items"] or self.config.item_window_s <= 0:
            raise ValueError("items and a positive workstation window are required")
        if self.config.flip_style not in ("handover", "continuous"):
            raise ValueError("flip_style must be handover or continuous")
        if any(
            item.get("flip_style", self.config.flip_style) not in ("handover", "continuous")
            for item in self.config["items"]
        ):
            raise ValueError("item flip_style must be handover or continuous")
        ids = [item.entity_id for item in self.config["items"]]
        if len(ids) != len(set(ids)):
            raise ValueError("each arriving item must have its own identity")

    def _sample_dynamic_stream(self, base_entities):
        rand = self.config.get("randomization")
        if not rand or not rand.get("enabled", False):
            return None
        by_id = {e.entity_id: e for e in base_entities}
        dolls = [OmegaConf.to_container(r, resolve=True) for r in rand.get("doll_pool", ())]
        cartons = [OmegaConf.to_container(r, resolve=True) for r in rand.get("carton_pool", ())]
        mailers = [OmegaConf.to_container(r, resolve=True) for r in rand.get("mailer_pool", ())]
        pool_ids = {r["entity_id"] for r in (*dolls, *cartons, *mailers)}
        if not (dolls and cartons and mailers) or not pool_ids.issubset(by_id):
            return None

        speed_lo, speed_hi = rand.get("belt_speed_range_m_s", (0.075, 0.082))
        belt_speed = round(uniform(self.rng, float(speed_lo), float(speed_hi)), 3)
        start_lo, start_hi = rand.get("first_item_y_range_m", (-0.50, -0.44))
        x_jitter = float(rand.get("lateral_x_jitter_m", 0.008))
        doll_yaw_deg = float(rand.get("doll_yaw_jitter_deg", 18.0))

        # Diverse mixed sequences of dolls/toys and cartons/mailers (flipped + upright)
        # sized with >=1.34 m clearance behind a flipped carton so the left donor wrist never
        # brushes the next item while every item starts upstream on the left (-Y >= -1.92 m).
        templates = (
            ("doll", "carton_up", "carton_down"),
            ("carton_up", "doll", "mailer_down"),
            ("doll", "doll", "carton_down"),
            ("carton_down", "doll"),
            ("doll", "carton_up", "mailer_down"),
            ("doll", "carton_up", "doll", "carton_down"),
        )
        pattern = templates[self.rng.randrange(len(templates))]
        doll_order = self.rng.sample(dolls, len(dolls))
        carton_order = self.rng.sample(cartons, len(cartons))
        mailer_order = self.rng.sample(mailers, len(mailers))
        d_idx = c_idx = m_idx = 0

        chosen_settings = {}
        updated_by_id = dict(by_id)
        cursor_y = round(uniform(self.rng, float(start_lo), float(start_hi)), 4)

        for slot_idx, token in enumerate(pattern):
            if token == "doll":
                row = dict(doll_order[d_idx % len(doll_order)])
                d_idx += 1
                row["label_down"] = False
                quat = quat_from_yaw(radians(uniform(self.rng, -doll_yaw_deg, doll_yaw_deg)))
                next_gap = uniform(self.rng, 0.44, 0.49)
            elif token in ("carton_down", "carton_up"):
                row = dict(carton_order[c_idx % len(carton_order)])
                c_idx += 1
                is_down = token == "carton_down"
                row["label_down"] = is_down
                row.setdefault("flip_style", "continuous")
                quat = LABEL_DOWN_QUAT if is_down else LABEL_UP_QUAT
                next_gap = (
                    uniform(self.rng, 1.34, 1.40) if is_down else uniform(self.rng, 0.45, 0.49)
                )
            else:
                row = dict(mailer_order[m_idx % len(mailer_order)])
                m_idx += 1
                row["label_down"] = True
                row.setdefault("flip_style", "handover")
                quat = LABEL_DOWN_QUAT
                next_gap = uniform(self.rng, 1.12, 1.18)

            ent_id = row["entity_id"]
            ent = updated_by_id[ent_id]
            dx = round(uniform(self.rng, -x_jitter, x_jitter), 4)
            pos = (round(0.10 + dx, 4), round(cursor_y, 4), float(ent.position[2]))
            updated_by_id[ent_id] = replace(
                ent,
                position=pos,
                parameters={**ent.parameters, "initial_orientation_wxyz": list(quat)},
            )
            chosen_settings[ent_id] = row
            if slot_idx + 1 < len(pattern):
                cursor_y = max(-1.92, cursor_y - next_gap)

        return (
            belt_speed,
            chosen_settings,
            [updated_by_id[e.entity_id] for e in base_entities],
            pattern,
        )

    def sample_episode(self, seed):
        self.begin_episode(seed)
        base_entities = list(configured_entities(self.task_id, self.config.entities))
        sampled_stream = self._sample_dynamic_stream(base_entities)
        if sampled_stream is not None:
            self.belt_speed_m_s, self.item_settings, base_entities, pattern = sampled_stream
        else:
            self.belt_speed_m_s = float(self.config.belt_speed_m_s)
            self.item_settings = {
                row.entity_id: OmegaConf.to_container(row, resolve=True)
                for row in self.config["items"]
            }
            pattern = tuple(self.item_settings)
        self.definitions = tuple(
            replace(entity, parameters={**entity.parameters, "speed_m_s": self.belt_speed_m_s})
            if entity.entity_id == self.config.conveyor_id
            else entity
            for entity in base_entities
        )
        self.specs = {entry.entity_id: entry for entry in self.definitions}
        self.definitions = tuple(
            e for e in self.definitions if e.role != "movable" or e.entity_id in self.item_settings
        )
        if {e.entity_id for e in self.definitions if e.role == "movable"} != set(
            self.item_settings
        ):
            raise ValueError("every movable item needs a category declaration")
        self.sampled = {
            "seed": seed,
            "belt_speed_m_s": self.belt_speed_m_s,
            "pattern": list(pattern),
            "items": {
                name: {
                    **settings,
                    "initial_position_m": list(self.specs[name].position),
                }
                for name, settings in self.item_settings.items()
            },
            "stage": "mixed_category_sorting",
        }
        # A burst can occupy several physical stops. The foremost item's
        # terminal result controls the stop behind it.
        order = sorted(self.item_settings, key=lambda name: -self.specs[name].position[1])
        self.infeed_stops = {}
        for index, name in enumerate(order):
            stop = self.item_settings[name].get("infeed_stop_id")
            if stop is None:
                continue
            fixture = self.specs.get(stop)
            if (
                not index
                or fixture is None
                or (fixture.role, fixture.kind) != ("mechanism", "slider")
            ):
                raise ValueError(f"{name}: infeed stop requires a preceding item and a slider")
            if stop in (row[0] for row in self.infeed_stops.values()):
                raise ValueError(f"{name}: each queued item needs its own infeed stop")
            self.infeed_stops[name] = (stop, order[index - 1])
        self.parcel_spec = self.specs[next(iter(self.item_settings))]
        self.label_normal_local = (0, 0, 1)
        self._item_views = {name: ParcelItemView(self, name) for name in self.item_settings}
        self._reject_hulls = {}
        self.reset_progress()

    def reset_progress(self):
        self.progress = {
            name: {
                "done": False,
                "free_arrival": False,
                "push_excess_m": 0.0,
                "push_start": None,
                "received": False,
                "bimanual_lifted": False,
                "intercepted": False,
                "held_down": False,
                "flipped_while_held": False,
                "ready_since": None,
                "settle_orientation": None,
                "release_y": None,
                "entered_s": None,
                "bypassed_at_s": None,
            }
            for name in self.item_settings
        }
        self.last_time = None
        self.minimum_belt_speed = float("inf")
        self.expert_phase = "waiting for arrival"
        self.hacking_reason = ""
        self._achieved_subtasks = set()
        self.last_score = 0

    @property
    def subtask_weights(self) -> dict[str, int]:
        upright_ids = [
            n
            for n, s in self.item_settings.items()
            if self.accepted(n) and not s.get("label_down", True)
        ]
        active_ids = [n for n in self.item_settings if n not in upright_ids]
        if upright_ids and active_ids:
            upright_pool, active_pool = 15, 75
        elif upright_ids:
            upright_pool, active_pool = 90, 0
        else:
            upright_pool, active_pool = 0, 90

        weights: dict[str, int] = {}
        if upright_ids:
            base, rem = divmod(upright_pool, len(upright_ids))
            for idx, n in enumerate(upright_ids):
                weights[f"pass_upright_{n}"] = base + (1 if idx < rem else 0)
        if active_ids:
            base, rem = divmod(active_pool, len(active_ids))
            for idx, n in enumerate(active_ids):
                pts = base + (1 if idx < rem else 0)
                s1 = pts // 3
                s2 = pts - s1
                if self.accepted(n):
                    weights[f"flip_{n}"] = s1
                    weights[f"deliver_{n}"] = s2
                else:
                    weights[f"intercept_{n}"] = s1
                    weights[f"contain_{n}"] = s2
        weights["native"] = 10
        return weights

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self.reset_progress()
        for name in self.item_settings:
            spec = self.specs[name]
            context.set_initial_pose(
                name, spec.position, spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
            )
        self._reject_hulls = {
            name: _mesh_collider_hull(context.get(name))
            for name in self.item_settings
            if not self.accepted(name)
        }

    def item_view(self, name):
        return self._item_views[name]

    def accepted(self, name):
        return self.item_settings[name]["category"] in self._fast_cfg.accepted_categories

    def update(self, state, dt):
        return (
            DeviceCommand(self._fast_cfg.conveyor_id, self.belt_speed_m_s),
            *(
                JointPositionCommand(
                    stop,
                    self.specs[stop].parameters["travel_m"]
                    if (
                        self.progress[previous]["done"]
                        or self.progress[previous]["bypassed_at_s"] is not None
                    )
                    else 0,
                )
                for stop, previous in self.infeed_stops.values()
            ),
        )

    def clear_to_descend(self, state, name):
        cfg = self.config
        entities = state.get("entities", {})
        if name not in entities:
            return True
        item = entities[name]
        iy = item["position"][1]
        item_half_y = (
            world_extents(item)[1]
            if "rotation" in item
            else item.get("half_size", (0.08, 0.08, 0.05))[0]
        )
        for other in self.item_settings:
            if other == name or other not in entities:
                continue
            other_ent = entities[other]
            if (
                abs(other_ent["position"][0] - 0.10) > 0.15
                or other_ent["position"][2] < 0.75
                or other_ent.get("support_contact_n", {}).get(cfg.reject_bin_id, 0) > 0
            ):
                continue
            oy = other_ent["position"][1]
            if oy <= iy:
                continue
            other_half_y = (
                world_extents(other_ent)[1]
                if "rotation" in other_ent
                else other_ent.get("half_size", (0.08, 0.08, 0.05))[0]
            )
            if oy - other_half_y < max(iy + item_half_y + 0.14, cfg.outfeed_y_m):
                return False
        return True

    def safe_hover_z(self, state, name, arm_y, nominal_z):
        cfg = self.config
        entities = state.get("entities", {})
        z = nominal_z
        for other in self.item_settings:
            if other == name or other not in entities:
                continue
            other_ent = entities[other]
            if (
                abs(other_ent["position"][0] - 0.10) > 0.15
                or other_ent["position"][2] < 0.75
                or other_ent.get("support_contact_n", {}).get(cfg.reject_bin_id, 0) > 0
            ):
                continue
            other_half_y = (
                world_extents(other_ent)[1]
                if "rotation" in other_ent
                else other_ent.get("half_size", (0.08, 0.08, 0.05))[0]
            )
            other_half_z = (
                world_extents(other_ent)[2]
                if "rotation" in other_ent
                else other_ent.get("half_size", (0.08, 0.08, 0.05))[2]
            )
            if abs(other_ent["position"][1] - arm_y) < other_half_y + 0.16:
                z = max(z, other_ent["position"][2] + other_half_z + 0.095)
        return z

    def can_prepare(self, state, name):
        cfg = self.config
        if self.accepted(name) and not self.item_view(name).needs_flip:
            return False
        setup_s = cfg.expert.prepare_duration_s + 1.8
        prepare_y = cfg.trigger_y_m - setup_s * self.belt_speed_m_s
        y = state["entities"][name]["position"][1]
        if name in self.infeed_stops:
            stop, _ = self.infeed_stops[name]
            row = state["entities"][stop]
            return row["displacement_m"] >= row["travel_m"] - 0.01 and y >= prepare_y
        if self.pass_missed_items:
            # Move on only candidates with time to get both hands in place.
            return y < cfg.window_exit_y_m - setup_s * self.belt_speed_m_s
        return y < cfg.window_exit_y_m

    def _reject_envelope(self, item, name):
        hull = self._reject_hulls.get(name)
        if hull is None:
            extent = world_extents(item)
            return tuple(-v for v in extent), extent
        rotation = item.get("rotation")
        if rotation is None:
            rotation = rotation_matrix(item["orientation_wxyz"])
        rotated = hull @ np.asarray(rotation).T
        return rotated.min(axis=0), rotated.max(axis=0)

    def _in_reject_bin(self, state, item, *, name=None):
        fc = self._fast_cfg
        bin_state = state["entities"][fc.reject_bin_id]
        support = item.get("support_contact_force_w", {}).get(fc.reject_bin_id, (0, 0, 0))
        if support[2] <= fc.support_threshold_n:
            return False
        _, upper = self._reject_envelope(item, name)
        pos, bpos = item["position"], bin_state["position"]
        dx, dy = pos[0] - bpos[0], pos[1] - bpos[1]
        lim_x, lim_y = fc.bin_interior_half_size
        within = abs(dx) < lim_x + 0.015 and abs(dy) < lim_y + 0.015
        floor = bin_state["floor_z"]
        vel = item["velocity"]
        return (
            within
            and pos[2] >= floor - 0.010
            and pos[2] + upper[2] < floor + fc.bin_containment_height_m + 0.050
            and (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]) < 0.0225
        )

    def _released_in_bin(self, state, name):
        item = state["entities"][name]
        return (
            not item.get("grasped", False)
            and self._in_reject_bin(state, item, name=name)
            and all(
                max(forces) < self._fast_cfg.release_threshold_n
                for forces in self.item_view(name).contacts(state).values()
            )
        )

    def _current_subtasks(self, now, released_in_bin) -> dict[str, bool]:
        subtasks: dict[str, bool] = {}
        for name, settings in self.item_settings.items():
            p = self.progress[name]
            if self.accepted(name):
                if not settings.get("label_down", True):
                    subtasks[f"pass_upright_{name}"] = bool(p["done"])
                else:
                    subtasks[f"flip_{name}"] = bool(p["free_arrival"] and p["flipped_while_held"])
                    subtasks[f"deliver_{name}"] = bool(p["done"])
            else:
                subtasks[f"intercept_{name}"] = bool(
                    p["free_arrival"] and p.get("intercepted", False)
                )
                subtasks[f"contain_{name}"] = (
                    p["ready_since"] is not None
                    and now - p["ready_since"] >= self.config.required_dwell_s
                    and released_in_bin[name]
                )
        subtasks["native"] = False
        return subtasks

    def check_subtasks(self, state) -> tuple[dict[str, bool], str]:
        cfg, now = self._fast_cfg, state["sim_time_s"]
        if not isfinite(now) or now < 0 or (self.last_time is not None and now < self.last_time):
            raise ValueError("simulation time must be finite and monotonic")
        released_in_bin = {
            name: self._released_in_bin(state, name)
            for name in self.item_settings
            if not self.accepted(name)
        }
        belt = state["entities"][cfg.conveyor_id]
        speed = belt["surface_velocity_m_s"][1]
        self.minimum_belt_speed = min(self.minimum_belt_speed, speed)
        for name in self.item_settings:
            if not self.accepted(name):
                continue
            if self._in_reject_bin(state, state["entities"][name]):
                self.progress[name]["done"] = False
                self.progress[name]["bypassed_at_s"] = self.progress[name]["bypassed_at_s"] or now
        for name, settings in self.item_settings.items():
            item, progress = state["entities"][name], self.progress[name]
            accepted = self.accepted(name)
            if progress["done"] and not accepted:
                if not released_in_bin[name]:
                    progress["done"] = False
                    progress["ready_since"] = None
                    progress["settle_orientation"] = None
            if progress["done"] or progress["bypassed_at_s"] is not None:
                continue
            view = self.item_view(name)
            contacts = view.contacts(state)
            grasped = {arm: view.arm_grasped(state, arm) for arm in self.required_arm_ids}
            support = item.get("support_contact_n", {}).get(cfg.conveyor_id, 0)
            if self.pass_missed_items:
                progress.setdefault("arrival_orientation", tuple(item["orientation_wxyz"]))
                progress["touched"] = (
                    progress.get("touched", False)
                    or any(max(f) > cfg.contact_threshold_n for f in contacts.values())
                    or (item.get("contact_force_n") or {}).get("robot_n", 0)
                    > cfg.contact_threshold_n
                )
            if (
                support > cfg.support_threshold_n
                and not any(sum(f) > cfg.contact_threshold_n for f in contacts.values())
                and item["position"][1] - self.specs[name].position[1] >= cfg.free_travel_m
                and item["velocity"][1] > 0.5 * speed
            ):
                progress["free_arrival"] = True
            if progress["entered_s"] is None and item["position"][1] >= cfg.trigger_y_m:
                progress["entered_s"] = now
            if (
                progress["entered_s"] is not None
                and now - progress["entered_s"] >= cfg.item_window_s
            ):
                progress["bypassed_at_s"] = now
                continue
            if item["position"][1] > cfg.window_exit_y_m:
                overlaps_belt = (
                    abs(item["position"][0] - belt["position"][0])
                    < belt["half_size"][0] + world_extents(item)[0]
                )
                # The reject bin extends beyond the belt's exit line. Its
                # contents still need containment and dwell, not a belt-Y limit.
                if accepted or overlaps_belt:
                    progress["bypassed_at_s"] = now
                    continue
            if accepted:
                released = all(
                    max(f) < cfg.release_threshold_n for f in contacts.values()
                ) and not item.get("grasped", False)
                width = state["robot_system"]["arms"]["left"]["gripper_width_m"]
                if (
                    sum(contacts["left"]) > cfg.contact_threshold_n
                    and width < 0.025
                    and support > cfg.support_threshold_n
                ):
                    if progress["push_start"] is None:
                        progress["push_start"] = (now, item["position"][1])
                    t0, y0 = progress["push_start"]
                    progress["push_excess_m"] = max(
                        progress["push_excess_m"], item["position"][1] - y0 - speed * (now - t0)
                    )
                normal_z = label_normal(item, (0, 0, 1))[2]
                if (
                    grasped["right"]
                    and normal_z < -0.7
                    and progress["push_excess_m"] >= cfg.push_excess_m
                ):
                    progress["received"] = True
                if all(grasped.values()) and view.lifted(state):
                    progress["bimanual_lifted"] = True
                manipulated = (
                    any(grasped.values())
                    or any(max(f) > cfg.contact_threshold_n for f in contacts.values())
                    or (item.get("contact_force_n") or {}).get("robot_n", 0)
                    > cfg.contact_threshold_n
                )
                if manipulated:
                    progress["manipulated"] = True
                    if normal_z < -0.5:
                        progress["held_down"] = True
                if progress.get("manipulated", False) and normal_z > cos(cfg.label_tolerance_rad):
                    progress["flipped_while_held"] = True
                handled = not settings.get("label_down", True) or (
                    progress["free_arrival"] and progress["flipped_while_held"]
                )
                ready = (
                    handled
                    and normal_z > cos(cfg.label_tolerance_rad)
                    and released
                    and item["position"][1] >= cfg.outfeed_y_m
                    and view.supported(state)
                )
                if ready:
                    if progress["ready_since"] is None:
                        progress["ready_since"], progress["release_y"] = now, item["position"][1]
                    if (
                        now - progress["ready_since"] >= cfg.required_dwell_s
                        and item["position"][1] - progress["release_y"] >= cfg.downstream_travel_m
                    ):
                        progress["done"] = True
                else:
                    progress["ready_since"], progress["release_y"] = None, None
                if item["position"][2] < cfg.lost_height_m:
                    self.last_time = now
                    return self._current_subtasks(
                        now, released_in_bin
                    ), name + ":accepted_parcel_lost"
            else:
                if progress["free_arrival"] and any(grasped.values()) and view.lifted(state):
                    progress["intercepted"] = True
                if released_in_bin[name] and progress["free_arrival"]:
                    orientation = tuple(item["orientation_wxyz"])
                    start = progress["settle_orientation"]
                    # Measure actual rotation throughout the dwell, rather
                    # than reacting to contact-solver velocity spikes.
                    min_dot = cos(cfg.angular_speed_limit_rad_s * cfg.required_dwell_s / 2)
                    if (
                        start is None
                        or abs(sum(a * b for a, b in zip(start, orientation))) < min_dot
                    ):
                        progress["settle_orientation"], progress["ready_since"] = orientation, now
                    progress["done"] = (
                        progress["intercepted"]
                        and now - progress["ready_since"] >= cfg.required_dwell_s
                    )
                else:
                    progress["ready_since"] = None
                    progress["settle_orientation"] = None
                if item["position"][2] < -0.1:
                    self.last_time = now
                    return self._current_subtasks(now, released_in_bin), name + ":reject_missed_bin"
        self.last_time = now
        return self._current_subtasks(now, released_in_bin), ""

    def verify(self, state, checked: tuple[Mapping[str, bool], str]) -> tuple[TaskStatus, str]:
        _, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if all(p["done"] for p in self.progress.values()):
            return TaskStatus.SUCCESS, "all_items_correctly_routed"
        if all(p["done"] or p["bypassed_at_s"] is not None for p in self.progress.values()):
            missed = [n for n, p in self.progress.items() if not p["done"]]
            return TaskStatus.FAILURE, f"{missed[0]}:missed_item"
        return TaskStatus.RUNNING, ""

    def calculate_score(
        self, subtasks: Mapping[str, bool], status: TaskStatus
    ) -> tuple[int, dict[str, float]]:
        for key, passed in subtasks.items():
            if passed and not key.startswith("contain_") and key != "native":
                self._achieved_subtasks.add(key)
        complete = status == TaskStatus.SUCCESS
        hacked = bool(self.hacking_reason)
        effective = {}
        points = {}
        for key, weight in self.subtask_weights.items():
            if key == "native":
                passed = complete and not hacked
            elif key.startswith("contain_"):
                # Live bin containment: revoked if the reject item leaves the bin.
                passed = bool(subtasks.get(key, False))
            else:
                passed = key in self._achieved_subtasks
            effective[key] = passed
            points[key] = 0 if hacked else (weight if passed else 0)
        score = sum(points.values())
        self.last_score = score
        metrics = {
            **self.metrics(),
            **{f"current_subtask_{k}": float(bool(v)) for k, v in subtasks.items()},
            **{f"subtask_{k}": float(v) for k, v in effective.items()},
            **{f"score_{k}": float(v) for k, v in points.items()},
            "score_subtotal": float(score),
            "score_completion_adjustment": 0.0,
            "hacking_detected": float(hacked),
            "score": float(score),
        }
        return score, metrics

    def evaluate(self, state) -> TaskResult:
        checked = self.check_subtasks(state)
        subtasks, _ = checked
        status, reason = self.verify(state, checked)
        score, metrics = self.calculate_score(subtasks, status)
        return TaskResult(status, reason, metrics=metrics, score=score)

    def metrics(self):
        metrics = {
            "completed_items": float(sum(p["done"] for p in self.progress.values())),
            "total_items": float(len(self.progress)),
            "minimum_belt_speed_m_s": self.minimum_belt_speed
            if isfinite(self.minimum_belt_speed)
            else 0.0,
        }
        if self.pass_missed_items:
            metrics["bypassed_items"] = float(
                sum(p["bypassed_at_s"] is not None for p in self.progress.values())
            )
        return metrics

    def video_labels(self, state):
        done_n = sum(p["done"] for p in self.progress.values())
        return (
            f"{self.task_id} | score={self.last_score:03d}/100 | done={done_n}/{len(self.progress)} | {self.expert_phase}",
            f"belt={self.belt_speed_m_s:.3f} m/s | t={state['sim_time_s']:.2f}s",
        )

    def state_fields(self):
        return {
            "parcel_sort": self.progress,
            "expert_phase": self.expert_phase,
            "score": self.last_score,
            "hacking_reason": self.hacking_reason,
        }

    def expert_step(self, step, state):
        from ruabench.experts.base import ExpertStepUnavailable

        raise ExpertStepUnavailable(
            "Run scripts.run.bimanual_label_up --task B-LABEL-UP-03 for the task-owned expert"
        )
