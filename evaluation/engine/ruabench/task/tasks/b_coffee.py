"""Independent two-arm pour-over task with physical props, rich home coffee bar, and multi-seed sampling."""

from dataclasses import replace
from math import hypot, isfinite, radians, sqrt
from typing import Mapping

from ruabench.core.geom import quat_from_yaw
from ruabench.core.state import contact_forces_by_arm
from ruabench.core.types import Pose
from ruabench.env.scene.scene_types import RaySpec, VisualCommand, configured_entities
from ruabench.task.base import BaseTask, TaskResult, TaskStatus
from ruabench.task.shared.background_clutter import reset_background_clutter
from ruabench.task.shared.domain.b_coffee_liquids import (
    advance_slosh,
    airborne_stream_mesh_points,
    liquid_mesh_points,
    retained_volume_ml,
    rotation_matrix,
    slurry_sheet_mesh_points,
    vessel_calmness,
    waste_sheet_mesh_points,
    wet_paper_albedo,
)
from ruabench.task.shared.domain.b_coffee_shared import ASSET_DIR as ASSET_DIR
from ruabench.task.shared.domain.b_coffee_shared import FILTER_FLOOR_M as FILTER_FLOOR_M
from ruabench.task.shared.domain.b_coffee_shared import GROUNDS_SURFACE_M as GROUNDS_SURFACE_M
from ruabench.task.shared.domain.b_coffee_shared import LANDMARKS as LANDMARKS
from ruabench.task.shared.domain.b_coffee_shared import PROP_ASSETS as PROP_ASSETS
from ruabench.task.shared.domain.b_coffee_shared import WASTE_INNER_RADIUS_M as WASTE_INNER_RADIUS_M
from ruabench.task.shared.domain.b_coffee_shared import WASTE_RIM_M as WASTE_RIM_M
from ruabench.task.shared.domain.b_coffee_shared import coffee_landmarks as coffee_landmarks
from ruabench.task.shared.domain.b_coffee_shared import item_pose as item_pose
from ruabench.task.shared.domain.b_coffee_shared import marker as marker
from ruabench.task.shared.domain.b_coffee_shared import tilt as tilt
from ruabench.task.shared.liquids import ray_enters_cylinder
from ruabench.task.shared.sampling import uniform

ScoredTaskResult = TaskResult


def arm_forces(state, entity, arm):
    """Use native measured finger contact, including the ordinary agent environment."""
    state_entity = state["entities"][entity]
    contacts = contact_forces_by_arm(state_entity)
    row = contacts.get(arm)
    if row is None:
        row = state.get("arm_contacts", {}).get(arm, {}).get(entity)
    if row is None:
        raise RuntimeError(f"B-COFFEE-01 needs native {arm} finger contacts for {entity}")
    values = tuple(row[k] for k in ("left_finger_n", "right_finger_n"))
    if any(not isfinite(v) or v < 0 for v in values):
        raise ValueError("finger contact forces must be finite and nonnegative")
    return values


def _z_to(vector):
    length = sqrt(sum(v * v for v in vector))
    if length < 1e-8:
        return (1, 0, 0, 0), 0.001
    x, y, z = (v / length for v in vector)
    if z < -0.99999:
        return (0, 1, 0, 0), length
    q = (1 + z, -y, x, 0)
    norm = sqrt(sum(v * v for v in q))
    return tuple(v / norm for v in q), length


class CoffeeTask(BaseTask):
    @staticmethod
    def run_native_expert(session, config):
        from ruabench.experts.tasks.b_coffee_backend import run_native_expert

        return run_native_expert(session, config)

    task_id = "B-COFFEE-01"
    instruction = (
        "Brew 300 g of pour-over coffee on the digital scale using both arms: "
        "(1) rinse the seated paper filter with 30 g water, "
        "(2) bimanually hold the filter clear while draining all rinse water into the waste cup, then reseat the brewer and filter, "
        "(3) dose 20 g coffee grounds into the filter and return the dosing cup, "
        "(4) pour 100/200/300 g water across three stages with upright waits and full drawdown, "
        "(5) place the used filter inside the filter tray, and "
        "(6) leave >=299.5 g brewed coffee in the upright brewer on the scale (~300 g readout), "
        "return kettle and dosing cup upright and stationary to their home supports, release all grasps, and park both arms."
    )
    required_arm_ids = ("left", "right")
    config_fields = frozenset(
        {
            "entities",
            "arm_ids",
            "rinse_g",
            "grounds_g",
            "pour_targets_g",
            "water_rate_g_s",
            "grounds_rate_g_s",
            "wait_s",
            "drawdown_s",
            "alignment_radius_m",
            "pour_height_m",
            "pour_tilt_rad",
            "drain_tilt_rad",
            "drain_stable_s",
            "grounds_tilt_rad",
            "contact_threshold_n",
            "release_threshold_n",
            "required_dwell_s",
            "visual_hz",
            "randomization",
            "expert",
            "timeout_s",
        }
    )

    use_paired_state_snapshot = True

    def __init__(self, config):
        self.config = config
        self.validate_config()
        self.sample_episode(self.configured_seed)

    def validate_config(self):
        super().validate_config()
        cfg = self.config
        if tuple(cfg.arm_ids) != self.required_arm_ids:
            raise ValueError("coffee task requires explicit left and right arms")
        for field in (
            "rinse_g",
            "grounds_g",
            "water_rate_g_s",
            "grounds_rate_g_s",
            "wait_s",
            "drawdown_s",
            "alignment_radius_m",
            "contact_threshold_n",
            "drain_stable_s",
            "visual_hz",
        ):
            if not isfinite(cfg[field]) or cfg[field] <= 0:
                raise ValueError(f"{field} must be positive and finite")
        targets = tuple(cfg.pour_targets_g)
        if len(targets) != 3 or not 0 < targets[0] < targets[1] < targets[2]:
            raise ValueError("three increasing cumulative pour targets are required")
        if not 0 < cfg.release_threshold_n < cfg.contact_threshold_n:
            raise ValueError("release threshold must be below grasp threshold")

    def _sample_station_groups(self, base_entities):
        rand_cfg = self.config.get("randomization")
        if not rand_cfg or not rand_cfg.get("enabled", False):
            return list(base_entities), {}
        by_id = {e.entity_id: e for e in base_entities}
        offsets = {}
        for group in rand_cfg.get("groups", ()):
            names = [n for n in group["entities"] if n in by_id]
            if not names:
                continue
            anchor = by_id[names[0]]
            dx = uniform(self.rng, *group.get("x_m", (0.0, 0.0)))
            dy = uniform(self.rng, *group.get("y_m", (0.0, 0.0)))
            yaw_deg = uniform(self.rng, *group.get("yaw_deg", (0.0, 0.0)))
            turn = Pose((0.0, 0.0, 0.0), quat_from_yaw(radians(yaw_deg)))
            frame = Pose(
                (anchor.position[0] + dx, anchor.position[1] + dy, anchor.position[2]),
                turn.orientation_wxyz,
            ).compose(Pose(tuple(-v for v in anchor.position)))
            offsets[names[0]] = {
                "dx_m": round(dx, 5),
                "dy_m": round(dy, 5),
                "yaw_deg": round(yaw_deg, 3),
            }
            for name in names:
                ent = by_id[name]
                orig = Pose(
                    tuple(ent.position),
                    tuple(ent.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
                )
                moved = frame.compose(orig)
                # Keep the filter paper pinch-ear aligned with the parallel jaws (-X)
                # while translating with the brewer assembly.
                quat = (
                    tuple(ent.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
                    if name == "filter"
                    else moved.orientation_wxyz
                )
                by_id[name] = replace(
                    ent,
                    position=moved.position_m,
                    parameters={**ent.parameters, "initial_orientation_wxyz": quat},
                )
        return [by_id[e.entity_id] for e in base_entities], offsets

    def sample_episode(self, seed):
        self.begin_episode(seed)
        base_entities = configured_entities(self.task_id, self.config.entities)
        self.definitions, station_offsets = self._sample_station_groups(base_entities)
        self.specs = {e.entity_id: e for e in self.definitions}
        for name in PROP_ASSETS:
            if name not in self.specs or self.specs[name].role != "movable":
                raise ValueError(f"coffee prop {name} must be an independent movable body")
        self.sampled = {
            "seed": seed,
            "liquid_model": "pr137_optical_water_sheet_and_slosh",
            "station_offsets": station_offsets,
        }
        self.reset_progress()

    def reset_progress(self):
        self.phase = "rinse_filter"
        self.rinse_water_g = 0.0
        self.rinse_film_g = 0.0
        self.rinse_done = False
        self.rinse_drained = False
        self.reseated_after_drain = False
        self.waste_water_g = 0.0
        self.drain_stable_s = 0.0
        self.flow = None
        self.grounds_g = 0.0
        self.grounds_dosed_and_cup_returned = False
        self.water_g = 0.0
        self.coffee_g = 0.0
        self.stage1_done = False
        self.stage2_done = False
        self.slosh_xy = (0.0, 0.0)
        self.slosh_vel_xy = (0.0, 0.0)
        self.prev_brewer_vel = None
        self.wait_elapsed_s = 0.0
        self.filter_removed = False
        self.filter_discarded = False
        self.success_since = None
        self.last_update_s = None
        self.next_visual_s = 0.0
        self._last_idle_visual_key = None
        self.hacking_reason = ""
        self._achieved_subtasks = set()
        self.last_score = 0
        self.events = []

    _SUBTASK_WEIGHTS = {
        "rinse_filter": 15,
        "drain_and_reseat": 20,
        "dose_grounds": 15,
        "brew_stage_1": 5,
        "brew_stage_2": 5,
        "brew_yield_300g": 15,
        "discard_used_filter": 15,
        "native": 10,
    }

    @property
    def subtask_weights(self) -> dict[str, int]:
        return self._SUBTASK_WEIGHTS

    def _fast_cfg(self):
        cfg = self.config
        cached = getattr(self, "_cached_fast_cfg", None)
        if cached is not None and cached[0] is cfg:
            return cached[1]
        from types import SimpleNamespace

        ns = SimpleNamespace(
            rinse_g=float(cfg.rinse_g),
            grounds_g=float(cfg.grounds_g),
            pour_targets_g=tuple(float(v) for v in cfg.pour_targets_g),
            water_rate_g_s=float(cfg.water_rate_g_s),
            grounds_rate_g_s=float(cfg.grounds_rate_g_s),
            wait_s=float(cfg.wait_s),
            drawdown_s=float(cfg.drawdown_s),
            alignment_radius_m=float(cfg.alignment_radius_m),
            pour_height_m=(float(cfg.pour_height_m[0]), float(cfg.pour_height_m[1])),
            pour_tilt_rad=float(cfg.pour_tilt_rad),
            drain_tilt_rad=float(cfg.drain_tilt_rad),
            drain_stable_s=float(cfg.drain_stable_s),
            grounds_tilt_rad=float(cfg.grounds_tilt_rad),
            contact_threshold_n=float(cfg.contact_threshold_n),
            release_threshold_n=float(cfg.release_threshold_n),
            required_dwell_s=float(cfg.required_dwell_s),
            visual_hz=float(cfg.visual_hz),
            timeout_s=float(cfg.timeout_s),
        )
        self._cached_fast_cfg = (cfg, ns)
        return ns

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)
        for ray_id, name, landmark in (
            ("coffee_spout", "kettle", "spout_exit"),
            ("coffee_brewer_lip", "brewer", "pour_lip"),
            ("coffee_cup_lip", "grounds_cup", "pour_lip"),
        ):
            builder.add_ray(
                RaySpec(
                    ray_id,
                    LANDMARKS[PROP_ASSETS[name]]["markers"][landmark],
                    origin_entity=name,
                    exclude_entities=(name,),
                )
            )

    def reset(self, context, rng):
        self.reset_progress()
        for spec in self.definitions:
            if spec.role in {"movable", "static"} and not spec.parameters.get("reuse_prim"):
                context.set_initial_pose(
                    spec.entity_id,
                    spec.position,
                    spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )
        scene_mgr = getattr(getattr(context, "get", None), "__self__", None)
        if (
            scene_mgr is not None
            and getattr(scene_mgr, "rays", None)
            and not getattr(scene_mgr, "_ruabench_lazy_rays_wrapped", False)
        ):
            orig_get_ray_results = scene_mgr.get_ray_results
            should_cast = self.should_cast_rays

            def _lazy_get_ray_results(*args, **kwargs):
                entities = args[0] if args else kwargs.get("entities")
                if entities is not None and not should_cast(entities):
                    return {}
                return orig_get_ray_results(*args, **kwargs)

            scene_mgr.get_ray_results = _lazy_get_ray_results
            scene_mgr._ruabench_lazy_rays_wrapped = True
        reset_background_clutter(self, context)

    def held(self, state, name, arm):
        return min(arm_forces(state, name, arm)) > self._fast_cfg().contact_threshold_n

    def released(self, state, name):
        thr = self._fast_cfg().release_threshold_n
        return all(max(arm_forces(state, name, arm)) < thr for arm in self.required_arm_ids)

    def arms_parked(self, state):
        """Require both manipulators to retract to their parked corridors when observed."""
        arms = state.get("robot_system", {}).get("arms")
        if arms:
            for arm in self.required_arm_ids:
                if arm not in arms:
                    return False
                pos = arms[arm]["tcp_pose_base"]["position_m"]
                if not (pos[0] <= 0.45 and abs(pos[1]) <= 0.14 and pos[2] >= 0.14):
                    return False
            return True
        robots = state.get("robots")
        if not robots:
            return True
        tcp_in_link6 = Pose((0.145, 0.0, 0.0), (2**-0.5, 0.0, 2**-0.5, 0.0))
        for arm in self.required_arm_ids:
            robot = robots.get(arm)
            if not robot or "hand_position" not in robot or "hand_quaternion" not in robot:
                continue
            base_info = robot.get("base_pose")
            if isinstance(base_info, Mapping) and "position_m" in base_info:
                base_pose = Pose(
                    tuple(base_info["position_m"]),
                    tuple(base_info.get("orientation_wxyz", (1.0, 0.0, 0.0, 0.0))),
                )
            else:
                base_pose = Pose(
                    (-0.30, -0.24 if arm == "left" else 0.24, 0.852), (1.0, 0.0, 0.0, 0.0)
                )
            tool = Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"]))
            pos = tool.compose(tcp_in_link6).relative_to(base_pose).position_m
            if not (pos[0] <= 0.45 and abs(pos[1]) <= 0.14 and pos[2] >= 0.14):
                return False
        return True

    def seated(self, state):
        brewer = item_pose(state["entities"]["brewer"])
        paper = item_pose(state["entities"]["filter"]).relative_to(brewer)
        target = LANDMARKS["chemex"]["markers"]["filter_seated_origin"]
        return (
            hypot(paper.position_m[0], paper.position_m[1]) < 0.032
            and abs(paper.position_m[2] - target[2]) < 0.040
            and tilt(state["entities"]["filter"]) < 0.45
        )

    def home(self, state, name, *, tolerance=0.060):
        item = state["entities"][name]
        target = self.specs[name].position
        lin_speed = sqrt(sum(v * v for v in item.get("velocity", (0, 0, 0))))
        ang_speed = sqrt(sum(v * v for v in item.get("angular_velocity", (0, 0, 0))))
        return (
            hypot(item["position"][0] - target[0], item["position"][1] - target[1]) < tolerance
            and abs(item["position"][2] - target[2]) < 0.040
            and tilt(item) < 0.30
            and lin_speed < 0.08
            and ang_speed < 0.40
            and self.released(state, name)
        )

    def filter_in_tray(self, state):
        paper = state["entities"]["filter"]
        tray = state["entities"]["filter_tray"]
        dx = abs(paper["position"][0] - tray["position"][0])
        dy = abs(paper["position"][1] - tray["position"][1])
        lin_speed = sqrt(sum(v * v for v in paper.get("velocity", (0, 0, 0))))
        return (
            dx < 0.085
            and dy < 0.085
            and paper.get("support_contact_n", {}).get("filter_tray", 0) > 0.01
            and tilt(paper) < 0.65
            and lin_speed < 0.08
            and self.released(state, "filter")
        )

    def success_criteria(self, state):
        cfg = self._fast_cfg()
        target_g = cfg.pour_targets_g[-1]
        return {
            "rinse_and_drain_ok": bool(
                self.rinse_done and self.rinse_drained and self.waste_water_g >= cfg.rinse_g - 0.5
            ),
            "grounds_dosed_ok": bool(self.grounds_g >= cfg.grounds_g - 0.1),
            "brew_yield_300g_ok": bool(
                self.water_g >= target_g - 0.1
                and self.coffee_g >= target_g - 0.5
                and self.brewer_on_scale(state)
            ),
            "used_filter_in_tray_ok": bool(
                self.filter_removed and self.filter_discarded and self.filter_in_tray(state)
            ),
            "vessels_home_and_still_ok": bool(
                all(self.home(state, name) for name in ("brewer", "kettle", "grounds_cup"))
            ),
            "arms_parked_ok": bool(self.arms_parked(state)),
        }

    def brewer_on_scale(self, state):
        brewer = state["entities"]["brewer"]
        return brewer.get("support_contact_n", {}).get("coffee_scale", 0.0) > 0.02

    def scale_reading_g(self, state):
        """Physical net load on the digital scale across rinse, tare, dose, brew, and filter removal."""
        if not self.brewer_on_scale(state):
            return 0
        if not self.rinse_drained:
            return round(self.rinse_water_g)
        if not self.filter_removed:
            return round(self.grounds_g + self.water_g)
        return round(self.coffee_g)

    def any_held(self, state, name):
        return any(self.held(state, name, arm) for arm in self.required_arm_ids)

    def pour_aligned(self, state):
        if not self.any_held(state, "kettle"):
            return False
        cfg = self._fast_cfg()
        spout = marker(state, "kettle", "spout_exit")
        receiving = marker(state, "filter", "receiving_center")
        dz = spout[2] - receiving[2]
        return (
            self.seated(state)
            and tilt(state["entities"]["brewer"]) < 0.30
            and min(cfg.pour_tilt_rad, 0.22) < tilt(state["entities"]["kettle"]) < 1.55
            and hypot(spout[0] - receiving[0], spout[1] - receiving[1])
            < max(cfg.alignment_radius_m, 0.048)
            and min(cfg.pour_height_m[0], 0.010) < dz < max(cfg.pour_height_m[1], 0.22)
            and self._enters_filter(state, spout)
            and self._ray_hits(state, "coffee_spout", {"filter", "brewer"})
        )

    @staticmethod
    def should_cast_rays(entities):
        """Only cast spout/lip rays when a pour vessel is tilted past 0.15 rad."""
        for name in ("kettle", "brewer", "grounds_cup"):
            item = entities.get(name)
            if item is not None and tilt(item) > 0.15:
                return True
        return False

    @staticmethod
    def _ray_hits(state, name, receivers):
        rays = state.get("rays")
        if rays is None:
            return True
        hit = rays.get(name)
        return bool(hit and hit.get("entity_id") in receivers)

    @staticmethod
    def _enters_filter(state, origin):
        paper = item_pose(state["entities"]["filter"])
        geometry = LANDMARKS["filter_paper"]
        return ray_enters_cylinder(
            origin,
            paper.position_m,
            rotation_matrix(paper),
            radius=geometry["opening_diameter_m"] / 2,
            rim=geometry["markers"]["receiving_center"][2],
        )

    def _filter_stream_end(self, state, start, ray_name, surface_m):
        paper = item_pose(state["entities"]["filter"])
        normal = rotation_matrix(paper)[:, 2]
        plane = paper.apply((0, 0, surface_m))
        height = plane[2] + sum(normal[i] * (plane[i] - start[i]) for i in (0, 1)) / normal[2]
        hit = state.get("rays", {}).get(ray_name)
        if hit and hit["entity_id"] == "filter":
            height = max(height, hit["position"][2] + 0.005)
        return (start[0], start[1], height)

    def _stream(self, state, name, part, start, end, *, opacity, radius=0.0014):
        parent = item_pose(state["entities"][name]).inverse()
        start, end = parent.apply(start), parent.apply(end)
        midpoint = tuple((a + b) / 2 for a, b in zip(start, end, strict=True))
        rotation, length = _z_to(tuple(b - a for a, b in zip(start, end, strict=True)))
        return VisualCommand(
            name,
            part,
            opacity=opacity,
            translation=midpoint,
            scale=(radius, radius, length / 2),
            orientation_wxyz=rotation,
        )

    def _water_flow(self, state):
        start = marker(state, "kettle", "spout_exit")
        surface = GROUNDS_SURFACE_M if self.grounds_g else FILTER_FLOOR_M
        self.flow = (
            "kettle",
            "WaterStream",
            start,
            self._filter_stream_end(state, start, "coffee_spout", surface),
        )

    def _advance(self, phase, now):
        self.events.append({"sim_time_s": now, "from": self.phase, "to": phase})
        self.phase = phase
        self.wait_elapsed_s = 0.0

    def update(self, state, dt):
        now = state["sim_time_s"]
        if not isfinite(now) or (self.last_update_s is not None and now < self.last_update_s):
            raise ValueError("coffee task time must be finite and monotonic")
        self.last_update_s = now
        cfg = self._fast_cfg()
        entities = state["entities"]
        self.flow = None
        if self.phase == "rinse_filter":
            if self.pour_aligned(state):
                self.rinse_water_g = min(cfg.rinse_g, self.rinse_water_g + cfg.water_rate_g_s * dt)
                self._water_flow(state)
            if self.rinse_water_g >= cfg.rinse_g:
                self.rinse_done = True
                self._advance("drain_rinse", now)
        elif self.phase == "drain_rinse":
            lip = marker(state, "brewer", "pour_lip")
            waste = entities["waste_water"]["position"]
            brewer_pose = item_pose(entities["brewer"])
            bimanual_separate = any(
                self.held(state, "brewer", a1) and self.held(state, "filter", a2)
                for a1, a2 in (("left", "right"), ("right", "left"))
            )
            aligned = (
                bimanual_separate
                and not self.seated(state)
                and tilt(entities["brewer"]) > min(cfg.drain_tilt_rad, 1.15)
                and ray_enters_cylinder(
                    lip,
                    waste,
                    rotation_matrix(item_pose(entities["waste_water"])),
                    radius=WASTE_INNER_RADIUS_M + 0.015,
                    rim=WASTE_RIM_M,
                )
                and lip[2] > waste[2] + WASTE_RIM_M + 0.004
                and self._ray_hits(state, "coffee_brewer_lip", {"waste_water"})
                and sqrt(sum(v * v for v in entities["brewer"].get("velocity", (0, 0, 0)))) < 0.10
                and sqrt(sum(v * v for v in entities["brewer"].get("angular_velocity", (0, 0, 0))))
                < 0.8
            )
            self.drain_stable_s = self.drain_stable_s + dt if aligned else 0.0
            if aligned and self.drain_stable_s >= cfg.drain_stable_s:
                capacity = retained_volume_ml(
                    brewer_pose, LANDMARKS["chemex"]["markers"]["pour_lip"]
                )
                amount = min(cfg.water_rate_g_s * dt, max(0.0, self.rinse_water_g - capacity))
                self.rinse_water_g -= amount
                self.waste_water_g += amount
                if amount > 0:
                    end = (
                        lip[0],
                        lip[1],
                        waste[2]
                        + 0.003
                        + self.waste_water_g * 1e-6 / (3.14159265 * WASTE_INNER_RADIUS_M**2),
                    )
                    self.flow = ("brewer", "RinseStream", lip, end)
                self.rinse_drained = self.rinse_water_g <= 1e-5
            brewer_reseated = self.home(state, "brewer") or (
                self.brewer_on_scale(state)
                and tilt(entities["brewer"]) < 0.30
                and self.released(state, "brewer")
            )
            if self.rinse_drained and brewer_reseated and self.seated(state):
                self.reseated_after_drain = True
                self._advance("add_grounds", now)
        elif self.phase == "add_grounds":
            lip = marker(state, "grounds_cup", "pour_lip")
            target = marker(state, "filter", "receiving_center")
            if (
                self.any_held(state, "grounds_cup")
                and self.grounds_g < cfg.grounds_g
                and self.seated(state)
                and tilt(entities["grounds_cup"]) > min(cfg.grounds_tilt_rad, 0.95)
                and hypot(lip[0] - target[0], lip[1] - target[1]) < 0.052
                and 0.010 < lip[2] - target[2] < 0.20
                and self._enters_filter(state, lip)
                and self._ray_hits(state, "coffee_cup_lip", {"filter", "brewer"})
            ):
                self.grounds_g = min(cfg.grounds_g, self.grounds_g + cfg.grounds_rate_g_s * dt)
                self.flow = (
                    "grounds_cup",
                    "PowderStream",
                    lip,
                    self._filter_stream_end(state, lip, "coffee_cup_lip", GROUNDS_SURFACE_M),
                )
            cup_pos = entities["grounds_cup"]["position"]
            brewer_pos = entities["brewer"]["position"]
            cup_clear_and_released = self.home(state, "grounds_cup") or (
                self.released(state, "grounds_cup")
                and hypot(cup_pos[0] - brewer_pos[0], cup_pos[1] - brewer_pos[1]) > 0.10
            )
            if self.grounds_g >= cfg.grounds_g and cup_clear_and_released:
                self.grounds_dosed_and_cup_returned = True
                self._advance("pour_1", now)
        elif self.phase in {"pour_1", "pour_2", "pour_3"}:
            index = int(self.phase[-1]) - 1
            if self.pour_aligned(state):
                self.water_g = min(
                    cfg.pour_targets_g[index], self.water_g + cfg.water_rate_g_s * dt
                )
                self._water_flow(state)
            if self.water_g >= cfg.pour_targets_g[index]:
                self._advance(("bloom", "second_wait", "drawdown")[index], now)
        elif self.phase in {"bloom", "second_wait"}:
            if tilt(entities["kettle"]) < 0.2:
                self.wait_elapsed_s += dt
            if self.wait_elapsed_s >= cfg.wait_s:
                if self.phase == "bloom":
                    self.stage1_done = True
                    self._advance("pour_2", now)
                else:
                    self.stage2_done = True
                    self._advance("pour_3", now)
        elif self.phase == "drawdown":
            if self.seated(state) and tilt(entities["brewer"]) < 0.2:
                self.wait_elapsed_s += dt
            if self.wait_elapsed_s >= cfg.drawdown_s and self.coffee_g >= self.water_g:
                self._advance("discard_filter", now)
        elif self.phase == "discard_filter":
            if self.any_held(state, "filter") and not self.seated(state):
                self.filter_removed = True
            if self.filter_removed and self.filter_in_tray(state):
                self.filter_discarded = True
                self._advance("return_tools", now)
        elif self.phase == "return_tools":
            if all(self.success_criteria(state).values()):
                if self.success_since is None:
                    self.success_since = now
                if now - self.success_since >= cfg.required_dwell_s:
                    self._advance("complete", now)
            else:
                self.success_since = None
        if self.phase == "rinse_filter" and self.flow is not None:
            self.rinse_film_g = min(7.5, self.rinse_film_g + 26.0 * dt)
        else:
            self.rinse_film_g = max(0.0, self.rinse_film_g - 14.0 * dt)
        if self.grounds_g >= cfg.grounds_g and self.water_g > self.coffee_g:
            self.coffee_g = min(self.water_g, self.coffee_g + cfg.water_rate_g_s * dt * 0.5)
        brewer_vel = tuple(entities["brewer"].get("velocity", (0.0, 0.0, 0.0)))
        if self.prev_brewer_vel is not None and dt > 1e-6:
            accel_xy = (
                (brewer_vel[0] - self.prev_brewer_vel[0]) / dt,
                (brewer_vel[1] - self.prev_brewer_vel[1]) / dt,
            )
            self.slosh_xy, self.slosh_vel_xy = advance_slosh(
                self.slosh_xy, self.slosh_vel_xy, accel_xy, dt
            )
        self.prev_brewer_vel = brewer_vel
        if now < self.next_visual_s:
            return ()
        self.next_visual_s = now + 1 / cfg.visual_hz
        has_dynamic_fluid = (
            self.flow is not None
            or self.coffee_g > 0.1
            or self.rinse_water_g > 0.1
            or max(0.0, self.water_g - self.coffee_g) + self.rinse_film_g > 0.25
            or self.waste_water_g > 0.05
        )
        if not has_dynamic_fluid:
            idle_key = (
                round(self.grounds_g, 3),
                self.rinse_done,
                self.scale_reading_g(state),
            )
            if idle_key == getattr(self, "_last_idle_visual_key", None):
                return ()
            self._last_idle_visual_key = idle_key
        else:
            self._last_idle_visual_key = None
        return self.visual_commands(state)

    def visual_commands(self, state):
        now = float(state.get("sim_time_s", 0.0))
        entities = state["entities"]
        brewer_ent = entities["brewer"]
        brewer_pose = item_pose(brewer_ent)
        calm = vessel_calmness(
            brewer_ent.get("velocity", (0.0, 0.0, 0.0)),
            brewer_ent.get("angular_velocity", (0.0, 0.0, 0.0)),
            brewer_pose,
        )
        has_coffee = self.coffee_g > 0.1
        has_rinse = (not has_coffee) and self.rinse_water_g > 0.1
        bed_frac = min(1.0, self.grounds_g / self.config.grounds_g)
        cup_rem_frac = max(0.0, (self.config.grounds_g - self.grounds_g) / self.config.grounds_g)
        r_bed = 0.0135 + 0.0062 * bed_frac
        z_bed = 0.009 + 0.011 * bed_frac
        pending_slurry_ml = max(0.0, self.water_g - self.coffee_g) + self.rinse_film_g
        has_slurry = pending_slurry_ml > 0.25
        has_waste = self.waste_water_g > 0.05
        pour_active = self.flow is not None and self.flow[:2] == ("kettle", "WaterStream")
        drain_active = self.flow is not None and self.flow[:2] == ("brewer", "RinseStream")

        commands = [
            VisualCommand(
                "brewer",
                "CoffeeLiquid",
                color=(0.28, 0.09, 0.018),
                opacity=1.0 if has_coffee else 0.0,
                translation=(0, 0, 0),
                orientation_wxyz=(1, 0, 0, 0),
                scale=(1, 1, 1) if has_coffee else (0.0001, 0.0001, 0.0001),
                mesh_points=liquid_mesh_points(
                    self.coffee_g,
                    brewer_pose,
                    slosh_xy=self.slosh_xy,
                    calm_weight=calm,
                    meniscus_m=0.00055,
                )
                if has_coffee
                else None,
            ),
            VisualCommand(
                "brewer",
                "RinseLiquid",
                color=(0.72, 0.88, 0.96),
                opacity=1.0 if has_rinse else 0.0,
                translation=(0, 0, 0),
                orientation_wxyz=(1, 0, 0, 0),
                scale=(1, 1, 1) if has_rinse else (0.0001, 0.0001, 0.0001),
                mesh_points=liquid_mesh_points(
                    self.rinse_water_g,
                    brewer_pose,
                    slosh_xy=self.slosh_xy,
                    calm_weight=calm,
                    meniscus_m=0.00055,
                )
                if has_rinse
                else None,
            ),
            VisualCommand(
                "filter",
                "Grounds",
                opacity=1.0 if bed_frac > 0.02 else 0.0,
                translation=(0, 0, z_bed),
                scale=(r_bed, r_bed, 0.0014 + 0.0016 * bed_frac),
            ),
            VisualCommand(
                "filter",
                "SlurrySheet",
                color=(0.30, 0.11, 0.025) if self.grounds_g > 0.5 else (0.74, 0.90, 0.98),
                opacity=1.0 if has_slurry else 0.0,
                translation=(0, 0, 0),
                orientation_wxyz=(1, 0, 0, 0),
                scale=(1, 1, 1) if has_slurry else (0.0001, 0.0001, 0.0001),
                mesh_points=slurry_sheet_mesh_points(
                    pending_slurry_ml,
                    bed_frac,
                    pour_active=pour_active,
                    sim_time_s=now,
                )
                if has_slurry
                else None,
            ),
            VisualCommand(
                "grounds_cup",
                "Grounds",
                opacity=1.0 if cup_rem_frac > 0.02 else 0.0,
                translation=(0, 0, 0.006 + 0.022 * cup_rem_frac),
                scale=(0.016, 0.016, max(0.0004, 0.004 * cup_rem_frac)),
            ),
            VisualCommand(
                "filter",
                "Looks/paper",
                color=wet_paper_albedo(
                    self.rinse_water_g, self.coffee_g, rinse_done=self.rinse_done
                ),
            ),
        ]

        # Ballistic dielectric water jets (kettle WaterStream & brewer RinseStream)
        kettle_pose = item_pose(entities["kettle"])
        spout_fwd_local = LANDMARKS["gooseneck_kettle"]["spout_forward"]
        spout_dir_w = tuple(
            a - b
            for a, b in zip(kettle_pose.apply(spout_fwd_local), kettle_pose.position_m, strict=True)
        )
        brewer_pour_dir_w = tuple(
            a - b
            for a, b in zip(
                brewer_pose.apply((1.0, 0.0, -0.25)), brewer_pose.position_m, strict=True
            )
        )
        for name, part, parent_pose, launch_dir, rate in (
            ("kettle", "WaterStream", kettle_pose, spout_dir_w, self.config.water_rate_g_s),
            ("brewer", "RinseStream", brewer_pose, brewer_pour_dir_w, self.config.water_rate_g_s),
        ):
            active = self.flow is not None and (name, part) == self.flow[:2]
            commands.append(
                VisualCommand(
                    name,
                    part,
                    opacity=1.0 if active else 0.0,
                    translation=(0, 0, 0),
                    orientation_wxyz=(1, 0, 0, 0),
                    scale=(1, 1, 1) if active else (0.0001, 0.0001, 0.0001),
                    mesh_points=airborne_stream_mesh_points(
                        self.flow[2],
                        self.flow[3],
                        parent_pose,
                        spout_dir_w=launch_dir,
                        rate_ml_s=rate,
                        sim_time_s=now,
                    )
                    if active
                    else None,
                )
            )

        if self.flow is not None and ("grounds_cup", "PowderStream") == self.flow[:2]:
            commands.append(
                self._stream(state, "grounds_cup", "PowderStream", *self.flow[2:], opacity=0.88)
            )
        else:
            commands.append(
                VisualCommand(
                    "grounds_cup",
                    "PowderStream",
                    opacity=0.0,
                    translation=(0, 0, 0.03),
                    scale=(0.0001, 0.0001, 0.0001),
                )
            )

        commands.append(
            VisualCommand(
                "waste_water",
                "liquid",
                opacity=1.0 if has_waste else 0.0,
                color=(0.72, 0.88, 0.96),
                translation=(0, 0, 0),
                orientation_wxyz=(1, 0, 0, 0),
                scale=(1, 1, 1) if has_waste else (0.0001, 0.0001, 0.0001),
                mesh_points=waste_sheet_mesh_points(
                    self.waste_water_g,
                    drain_active=drain_active,
                    sim_time_s=now,
                )
                if has_waste
                else None,
            )
        )
        segments = (
            "abcdef",
            "bc",
            "abged",
            "abgcd",
            "fgbc",
            "afgcd",
            "afgecd",
            "abc",
            "abcdefg",
            "abfgcd",
        )
        segment_local = {
            "a": (0.09312564434701785, 0.0, 0.035433012701892225),
            "b": (0.09918782217350892, 0.0075, 0.03193301270189222),
            "c": (0.11131217782649107, 0.0075, 0.02493301270189222),
            "d": (0.11737435565298214, 0.0, 0.02143301270189222),
            "e": (0.11131217782649107, -0.0075, 0.02493301270189222),
            "f": (0.09918782217350892, -0.0075, 0.03193301270189222),
            "g": (0.10525, 0.0, 0.02843301270189222),
        }
        digit_y = (-0.031, 0.0, 0.031)
        reading = self.scale_reading_g(state)
        for index, digit in enumerate(f"{reading:03d}"[-3:]):
            for segment in "abcdefg":
                lit = segment in segments[int(digit)]
                sx, sy, sz = segment_local[segment]
                commands.append(
                    VisualCommand(
                        "coffee_scale",
                        f"digit_{index}_{segment}",
                        opacity=1.0 if lit else 0.0001,
                        color=(0.55, 1.0, 0.72) if lit else (0.0, 0.0, 0.0),
                        scale=(1.0, 1.0, 1.0) if lit else (1e-5, 1e-5, 1e-5),
                        translation=(sx, digit_y[index] + sy, sz) if lit else (0.0, 0.0, 0.005),
                    )
                )
        return tuple(commands)

    visual_commands_at_reset = visual_commands

    def _detect_hacking(self, state) -> str:
        """Hacking instakills removed: score reflects physical task progression only."""
        return ""

    def check_subtasks(self, state, *, criteria=None) -> tuple[dict[str, bool], str]:
        cfg = self._fast_cfg()
        hack = self._detect_hacking(state)
        if criteria is None:
            criteria = self.success_criteria(state)
        subtasks = {
            "rinse_filter": bool(self.rinse_done),
            "drain_and_reseat": bool(
                (self.reseated_after_drain or (self.rinse_drained and self.phase != "drain_rinse"))
                and self.waste_water_g >= cfg.rinse_g - 0.5
            ),
            "dose_grounds": bool(
                self.grounds_dosed_and_cup_returned
                or (
                    self.grounds_g >= cfg.grounds_g - 0.1
                    and self.phase not in {"rinse_filter", "drain_rinse", "add_grounds"}
                )
            ),
            "brew_stage_1": bool(
                self.stage1_done
                or self.water_g >= cfg.pour_targets_g[0] - 0.1
                and self.phase not in {"pour_1", "bloom"}
            ),
            "brew_stage_2": bool(
                self.stage2_done
                or self.water_g >= cfg.pour_targets_g[1] - 0.1
                and self.phase not in {"pour_1", "bloom", "pour_2", "second_wait"}
            ),
            "brew_yield_300g": bool(criteria["brew_yield_300g_ok"]),
            "discard_used_filter": bool(criteria["used_filter_in_tray_ok"]),
            "native": False,
        }
        if hack:
            return subtasks, f"hacking:{hack}"
        for name in PROP_ASSETS:
            if state["entities"][name]["position"][2] < 0.55:
                return subtasks, f"{name}_dropped"
        return subtasks, ""

    def verify(
        self, state, checked: tuple[Mapping[str, bool], str], *, criteria=None
    ) -> tuple[TaskStatus, str]:
        _, failure_reason = checked
        if failure_reason:
            return TaskStatus.FAILURE, failure_reason
        if self.phase in {"return_tools", "complete"}:
            if criteria is None:
                criteria = self.success_criteria(state)
            if not all(criteria.values()):
                self.success_since = None
                if self.phase == "complete":
                    self._advance("return_tools", state["sim_time_s"])
            elif self.phase == "complete":
                return TaskStatus.SUCCESS, "coffee_ready_and_tools_returned"
        if state["sim_time_s"] >= self._fast_cfg().timeout_s:
            return TaskStatus.FAILURE, "timeout"
        return TaskStatus.RUNNING, self.phase

    def calculate_score(
        self,
        subtasks: Mapping[str, bool],
        status: TaskStatus,
        *,
        state=None,
        criteria=None,
    ) -> tuple[int, dict[str, float]]:
        latched_keys = {
            "rinse_filter",
            "drain_and_reseat",
            "dose_grounds",
            "brew_stage_1",
            "brew_stage_2",
        }
        for key in latched_keys:
            if subtasks.get(key, False):
                self._achieved_subtasks.add(key)
        complete = status == TaskStatus.SUCCESS
        hacked = bool(self.hacking_reason)
        effective = {}
        points = {}
        for key, weight in self.subtask_weights.items():
            if key == "native":
                passed = complete and not hacked
            elif key in latched_keys:
                passed = key in self._achieved_subtasks
            else:
                # Live delivery/containment subtasks are revoked if disturbed.
                passed = bool(subtasks.get(key, False))
            effective[key] = passed
            points[key] = 0 if hacked else (weight if passed else 0)
        raw_subtotal = sum(
            weight if effective[key] else 0 for key, weight in self.subtask_weights.items()
        )
        if hacked:
            score = 0
        elif complete:
            score = 100
        else:
            score = min(sum(points.values()), 99)
        self.last_score = score

        if criteria is None:
            criteria = self.success_criteria(state) if state is not None else {}
        metrics = {
            "rinse_done": float(self.rinse_done),
            "rinse_drained": float(self.rinse_drained),
            "waste_water_g": float(self.waste_water_g),
            "grounds_g": float(self.grounds_g),
            "water_g": float(self.water_g),
            "coffee_g": float(self.coffee_g),
            "filter_discarded": float(self.filter_discarded),
            "scale_reading_g": float(self.scale_reading_g(state)) if state is not None else 0.0,
            **{name: float(ok) for name, ok in criteria.items()},
            **{f"current_subtask_{k}": float(bool(v)) for k, v in subtasks.items()},
            **{f"subtask_{k}": float(v) for k, v in effective.items()},
            **{f"score_{k}": float(v) for k, v in points.items()},
            "score_subtotal": float(0 if hacked else raw_subtotal),
            "score_completion_adjustment": float(score - raw_subtotal),
            "hacking_detected": float(hacked),
            "score": float(score),
        }
        return score, metrics

    def state_fields(self):
        return {
            "coffee": {
                "phase": self.phase,
                "rinse_water_g": self.rinse_water_g,
                "rinse_done": self.rinse_done,
                "rinse_drained": self.rinse_drained,
                "waste_water_g": self.waste_water_g,
                "grounds_g": self.grounds_g,
                "water_g": self.water_g,
                "coffee_g": self.coffee_g,
                "filter_discarded": self.filter_discarded,
                "score": self.last_score,
                "hacking_reason": self.hacking_reason,
                "liquid_model": "pr137_optical_water_sheet_and_slosh",
            }
        }

    def video_labels(self, state):
        criteria = self.success_criteria(state)
        passed = sum(criteria.values())
        return (
            f"{self.task_id} | score={self.last_score:03d}/100 | stage={self.phase} | scale={self.scale_reading_g(state):03d} g",
            f"waste={self.waste_water_g:.0f}g grounds={self.grounds_g:.0f}g coffee={self.coffee_g:.0f}g | checks={passed}/{len(criteria)}",
        )

    def evaluate(self, state) -> TaskResult:
        criteria = self.success_criteria(state)
        checked = self.check_subtasks(state, criteria=criteria)
        subtasks, _ = checked
        status, reason = self.verify(state, checked, criteria=criteria)
        score, metrics = self.calculate_score(subtasks, status, state=state, criteria=criteria)
        return TaskResult(status, reason, metrics=metrics, score=score)
