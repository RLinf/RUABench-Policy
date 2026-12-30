import sys as _sys
from copy import deepcopy as deepcopy
from dataclasses import replace
from functools import lru_cache
from itertools import product as product
from math import acos, cos, dist, pi, sqrt
from math import ceil as ceil
from math import exp as exp
from math import isfinite as isfinite
from math import sin as sin
from math import tan as tan
from pathlib import Path as Path

import numpy as np

from ruabench.core.config import as_float as as_float
from ruabench.core.config import as_int as as_int
from ruabench.core.config import as_range as as_range
from ruabench.core.config import as_vec as as_vec
from ruabench.core.config import keys as keys
from ruabench.core.geom import quat_mul as multiply  # noqa: F401 -- original facade binding
from ruabench.core.types import Pose as Pose
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import ContinuousTask as ContinuousTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.predicates import supported as supported
from ruabench.task.shared.progress_score import weighted_score as weighted_score

from . import pancake_flip_dynamics as _dynamics
from . import pancake_flip_layout as _layout
from . import pancake_flip_motion as _motion
from . import pancake_flip_targets as _targets

# Dispatch through the original module so patches to its globals still take effect.
_facade = _sys.modules[__name__]

__all__ = [
    "PancakeFlipTask",
    "_SteakAppearance",
    "_adapt_pickup",
    "_food_touches_table",
    "_plate_fraction",
    "_prepare_tabletop_distractors",
    "_safely_lifted",
    "_seat_utensil",
    "_tabletop_geometry",
    "_tabletop_placement_clear",
    "_tabletop_rotated_bounds",
    "_tabletop_sample",
    "_tabletop_separated",
    "_tabletop_visible",
    "steak_on_hotplate",
    "step_single_side_cooking",
]

# Contact-gated steak cooking, with preserved two-sided and single-side modes.

_RELEASE_RETREAT_DISTANCES_M = {
    "spatula_release_retreat_15mm": 0.015,
    "spatula_release_retreat_30mm": 0.030,
    "spatula_release_retreat_50mm": 0.050,
}

_FIXED_TIP_ANGLES_DEG = {
    "spatula_fixed_tip_12p5": 12.5,
    "spatula_fixed_tip_10": 10.0,
    "spatula_fixed_tip_7p5": 7.5,
    "spatula_fixed_tip_5": 5.0,
}


def _fixed_tip_orientation(name):
    return _motion.fixed_tip_orientation(_facade, name)


def _fixed_tip_frame(task, state, context):
    """One physical pivot and one deadline for all four contact-loaded segments."""
    return _motion.fixed_tip_frame(_facade, task, state, context)


def _release_retreat_frame(state, context):
    """Freeze the open gripper's withdrawal ray once, before the first waypoint."""
    return _motion.release_retreat_frame(_facade, state, context)


class PancakeFlipTask(ContinuousTask):
    task_id = "PANCAKE-FLIP-01"
    run_to_task_terminal = True
    instruction = "Cook both sides of the steak on the preheated hotplate with the spatula, use its browning faces and edges to judge heating, then serve it without burning either side."
    config_fields = ContinuousTask.config_fields | {
        "hotplate_temperature_c",
        "heating_time_constant_s",
        "cooking_scale",
        "cooked_range",
        "burn_limit",
        "cook_target",
        "entry_offset_m",
        "braced_entry_clearance_m",
        "scoop_offset_m",
        "surface_conduction_fraction",
        "layout_clearance_m",
        "adjust_fixed_plate_clearance",
        "recenter_tolerance_m",
        "scoop_clearance_m",
        "scoop_retry_distance_m",
        "scoop_max_attempts",
        "scoop_advance_m",
        "scoop_min_overlap_m",
        "scoop_deep_insertion",
        "scoop_min_coverage",
        "scoop_level_lift",
        "cooking_mode",
        "utensil_return_position_tolerance_m",
        "utensil_return_orientation_deg",
        "physical_serving_geometry",
        "table_contact_dwell_s",
        "tabletop_distractors",
        "expert_pickup_hand_half_turn",
    }

    def _pickup_hand_half_turn(self):
        enabled = self.config.get("expert_pickup_hand_half_turn", False)
        if not isinstance(enabled, bool):
            raise ValueError("expert_pickup_hand_half_turn must be boolean")
        if enabled and not self.single_side:
            raise ValueError("expert_pickup_hand_half_turn requires single_side cooking")
        return enabled

    def validate_config(self):
        super().validate_config()
        self._pickup_hand_half_turn()

    @property
    def single_side(self):
        return self.config.get("cooking_mode", "two_sided") == "single_side"

    def sample_episode(self, seed):
        half_turn = self._pickup_hand_half_turn()
        if self.config.get("cooking_mode", "two_sided") not in {"two_sided", "single_side"}:
            raise ValueError("cooking_mode must be two_sided or single_side")
        self.instruction = (
            "Cook one side of the steak, judge its doneness from the colour of the whole piece, "
            "then lift it once with the spatula and serve it on the plate without flipping it."
            if self.single_side
            else self.__class__.instruction
        )
        super().sample_episode(seed)
        original = {e["entity_id"]: e for e in self.config.entities}
        entities = {e.entity_id: e for e in self.definitions}
        if half_turn and not entities["spatula"].parameters.get("metadata", {}).get(
            "pickup_calibration"
        ):
            raise ValueError("expert_pickup_hand_half_turn requires spatula pickup_calibration")
        hotplate = entities["hotplate"]
        choices = hotplate.parameters.get("asset_choices")
        if choices:
            selected = self.rng.choice(choices)
            merged_params = dict(selected["parameters"])
            for key in (
                "collider_contacts",
                "replace_sdf_approximation",
                "simplify_concave_collider",
                "simplify_convex_collider",
                "solver_position_iteration_count",
                "solver_velocity_iteration_count",
                "rigid_properties",
            ):
                if key in hotplate.parameters:
                    merged_params[key] = hotplate.parameters[key]
            hotplate = replace(hotplate, asset_id=selected["asset_id"], parameters=merged_params)
            entities["hotplate"] = hotplate
        adjust_plate = self.config.get("adjust_fixed_plate_clearance", False)
        if not isinstance(adjust_plate, bool):
            raise ValueError("adjust_fixed_plate_clearance must be boolean")
        for name, direction in (("spatula", -1), ("plate", 1)):
            entity = entities[name]
            center = original[name]["position"][1]
            radius = self.config.position_jitter_m[name][1]
            low, high = center - radius, center + radius
            half_y = entity.parameters["half_size"][1]
            if name == "spatula":
                half_y = max(half_y, entities["tool_pad"].parameters["half_size"][1])
            gap = hotplate.parameters["half_size"][1] + half_y + self.config.layout_clearance_m
            if direction < 0:
                high = min(high, hotplate.position[1] - gap)
            else:
                low = max(low, hotplate.position[1] + gap)
            if name == "plate" and radius == 0 and adjust_plate:
                # Keep a fixed destination only while the existing clearance allows it.
                low = high = max(center, hotplate.position[1] + gap)
            if low > high:
                raise ValueError(f"No collision-free {name} region for this cooker")
            entities[name] = replace(
                entity,
                position=(
                    entity.position[0],
                    self.rng.uniform(low, high),
                    entity.position[2],
                ),
            )
        surface = next(p for p in hotplate.parameters["parts"] if p["name"] == "plate")
        food = entities["pancake"]
        self._hotplate_surface_xy = tuple(surface["position"][:2])
        self._hotplate_support_height = hotplate.parameters["support_height_m"]
        self._hotplate_radius_squared = (
            hotplate.parameters.get("support_radius_m", min(surface["half_size"][:2])) ** 2
        )
        if self.single_side:
            self._food_mass = food.parameters["mass_kg"]
        self._food_half_height = food.parameters["half_size"][2]
        jitter = [food.position[i] - original["pancake"]["position"][i] for i in range(2)]
        entities["pancake"] = replace(
            food,
            position=(
                *(hotplate.position[i] + surface["position"][i] + jitter[i] for i in range(2)),
                hotplate.position[2]
                + hotplate.parameters["support_height_m"]
                + food.parameters["half_size"][2]
                + 0.001,
            ),
        )
        shift = [
            entities["spatula"].position[i] - original["spatula"]["position"][i] for i in range(3)
        ]
        pad = entities["tool_pad"]
        entities["tool_pad"] = replace(
            pad, position=tuple(pad.position[i] + shift[i] for i in range(3))
        )

        seated = seat_utensil(entities) if self.single_side else None
        if seated is not None:
            self.sampled["natural_rest_initial_pose"] = seated
        self._utensil_grasp_state = {}
        self.definitions = tuple(entities[e.entity_id] for e in self.definitions)
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.sampled["positions"] = {
            name: list(entities[name].position)
            for name in ("hotplate", "pancake", "spatula", "tool_pad", "plate")
        }
        self.sampled["jittered_positions"] = {
            name: self.sampled["positions"][name] for name in self.config.position_jitter_m
        }
        self.sampled["hotplate_usd"] = hotplate.parameters["usd_path"]
        geometry = self.config.get("physical_serving_geometry")
        if self.single_side and geometry:
            if len(geometry["food_outline"]) < 3 or len(geometry["plate_outline"]) < 3:
                raise ValueError("Serving outlines need at least three vertices")
        self.palette = food.parameters["thermal_palette"]
        self.thermal_parts = food.parameters.get("metadata", {}).get("thermal_parts", {})
        self.steak_appearance = None
        self.steak_appearance_spec = None
        if food.parameters.get("metadata", {}).get("vertex_thermal_appearance"):
            self.steak_appearance_spec = (food.parameters["usd_path"], food.parameters["half_size"])

        self.apply_tabletop_distractors(seed)

    def apply_tabletop_distractors(self, seed):
        _attach_tabletop_distractors(self, seed)

    def steak_visual_model(self):
        # Configuration resolves before Kit loads its USD Python bindings.
        if self.steak_appearance is None and self.steak_appearance_spec is not None:
            self.steak_appearance = SteakAppearance.from_usd(*self.steak_appearance_spec)
        return self.steak_appearance

    def surface_color(self, face):
        def mix(a, b, amount):
            amount = min(1, max(0, amount))
            return tuple(x + (y - x) * amount for x, y in zip(a, b))

        color = mix(self.palette["raw"], self.palette["warm"], (self.temperatures[face] - 25) / 45)
        color = mix(color, self.palette["golden"], self.cook[face] / self.config.cook_target)
        return mix(
            color,
            self.palette["burned"],
            (self.cook[face] - self.config.cook_target)
            / (self.config.burn_limit - self.config.cook_target),
        )

    def reset_state(self):
        self._utensil_grasp_state = {}
        self.temperatures = [25.0, 25.0]
        self.cook = [0.0, 0.0]
        self.last_spatula_s = -10.0
        self.flipped = False
        self.scooped = False
        self.steak_manipulated = False
        self.direct_grasp_first_s = None
        self.direct_grasp_left_n = 0.0
        self.direct_grasp_right_n = 0.0
        self._legal_steak_checks = dict.fromkeys(
            ("cooked", "scooped", "served", "utensil_returned"), False
        )
        self.table_contact_since = None
        self.table_contact_duration_s = 0.0
        self.table_contact_failed = False
        self.utensil_home = None
        self.utensil_home_locked = False
        getattr(self, "sampled", {}).pop("utensil_return_reference", None)
        self.last_face = 0
        self.color_step = -1
        if getattr(self, "steak_appearance", None) is not None:
            self.steak_appearance.reset()
        self.process = {
            "cook": [0.0, 0.0],
            "temperature_c": [25.0, 25.0],
            "flipped": False,
        }
        if self.single_side:
            self.process = {
                "cook": 0.0,
                "temperature_c": 25.0,
                "cooking_mode": "single_side",
                "scooped": False,
            }

    def utensil_return_reference(self):
        if self.utensil_home is not None:
            return self.utensil_home
        spec = next(e for e in self.definitions if e.entity_id == "spatula")
        return {
            "position": list(self.origins["spatula"]),
            "orientation_wxyz": list(spec.parameters["initial_orientation_wxyz"]),
        }

    def update_utensil_home(self, state):
        if self.utensil_home_locked:
            return
        tool = state["entities"]["spatula"]
        force = tool.get("contact_force_n", {})
        if (
            tool.get("grasped", False)
            or max(
                force.get("robot_n", 0),
                force.get("left_finger_n", 0),
                force.get("right_finger_n", 0),
            )
            >= 0.08
        ):
            self.utensil_home_locked = True
            return
        spec = next(e for e in self.definitions if e.entity_id == "spatula")
        q = tool.get("orientation_wxyz")
        if q is None:
            return
        initial = spec.parameters["initial_orientation_wxyz"]
        if (
            dist(tool["position"], self.origins["spatula"]) < 0.01
            and abs(sum(a * b for a, b in zip(q, initial))) > cos(5 * pi / 360)
            and tool.get("support_contact_force_w", {}).get("tool_pad", (0, 0, 0))[2]
            > 0.5 * spec.parameters["mass_kg"] * 9.81
            and sum(v * v for v in tool["velocity"]) < 0.005**2
            and sum(v * v for v in tool.get("angular_velocity", (0, 0, 0))) < 0.05**2
        ):
            self.utensil_home = {"position": list(tool["position"]), "orientation_wxyz": list(q)}
            self.sampled["utensil_return_reference"] = self.utensil_home

    def utensil_return_errors(self, state):
        tool = state["entities"]["spatula"]
        ref = self.utensil_return_reference()
        q = tool.get("orientation_wxyz")
        if q is None:
            return dist(tool["position"], ref["position"]), pi
        initial = ref["orientation_wxyz"]
        norm = sqrt(sum(v * v for v in q) * sum(v * v for v in initial))
        dot = abs(sum(a * b for a, b in zip(q, initial))) / norm if norm else 0
        return dist(tool["position"], ref["position"]), 2 * acos(min(1, dot))

    def utensil_return_ready(self, state, *, released):
        tool = state["entities"]["spatula"]
        spec = next(e for e in self.definitions if e.entity_id == "spatula")
        if self.single_side and self.config.get("physical_serving_geometry"):
            support = tool.get("support_contact_force_w", {}).get("tool_pad", (0, 0, 0))[2]
            if not released:
                return support > 0.005 and tool.get("grasped", False)
            return (
                support > 0.5 * spec.parameters["mass_kg"] * 9.81
                and not tool.get("grasped", False)
                and tool.get("contact_force_n", {}).get("robot_n", 0) < 0.08
                and sum(v * v for v in tool["velocity"]) < 0.025**2
                and sum(v * v for v in tool.get("angular_velocity", (0, 0, 0))) < 0.10**2
            )
        position_error, angle = self.utensil_return_errors(state)
        limit = (
            self.config.get("utensil_return_orientation_deg", 5) * pi / 180 if released else 0.025
        )
        position_limit = self.config.get("utensil_return_position_tolerance_m", 0.006)
        if not released:
            position_limit = min(position_limit, 0.002)
        # A closed gripper still carries weight; require contact before opening,
        # then verify load-bearing support once the gripper has released.
        support_threshold = 0.5 * spec.parameters["mass_kg"] * 9.81 if released else 0.005
        ready = (
            position_error <= position_limit
            and angle < limit
            and tool.get("support_contact_force_w", {}).get("tool_pad", (0, 0, 0))[2]
            > support_threshold
            and sum(v * v for v in tool["velocity"]) < 0.025**2
            and sum(v * v for v in tool.get("angular_velocity", (0, 0, 0))) < 0.10**2
        )
        if released:
            return (
                ready
                and supported(state, "spatula", "tool_pad", radius=0.09, height=0.10)
                and tool.get("contact_force_n", {}).get("robot_n", 0) < 0.08
            )
        return ready and tool.get("grasped", False)

    def physically_served(self, state):
        return _dynamics.physically_served(_facade, self, state)

    def serving_outlines(self, geometry):
        """Cache numeric outlines so per-step geometry checks avoid config lookups."""
        cached = getattr(self, "_serving_outlines_cache", None)
        if cached is None or cached[0] is not geometry:
            outlines = tuple(
                tuple(tuple(float(value) for value in point) for point in geometry[key])
                for key in ("food_outline", "plate_outline")
            )
            cached = (geometry, outlines)
            self._serving_outlines_cache = cached
        return cached[1]

    def thermal_visuals(self):
        appearance = self.steak_visual_model()
        if appearance is not None:
            return appearance.commands(
                self.cook,
                uniform=self.single_side,
                cooked_limit=self.config.cooked_range[1],
                burn_limit=self.config.burn_limit,
            )
        colors = [self.surface_color(i) for i in range(2)]
        commands = [VisualCommand("pancake", f"face{i}", color=colors[i]) for i in range(2)]
        for name, binding in self.thermal_parts.items():
            weight = binding["face1_weight"]
            if binding.get("fat", False):
                temperature = (1 - weight) * self.temperatures[0] + weight * self.temperatures[1]
                cook = (1 - weight) * self.cook[0] + weight * self.cook[1]
                amount = min(1, max(0, (temperature - 35) / 100))
                color = tuple(
                    a + amount * (b - a) for a, b in zip((0.94, 0.85, 0.66), (0.61, 0.40, 0.18))
                )
                char = min(
                    1,
                    max(
                        0,
                        (cook - self.config.cook_target)
                        / (self.config.burn_limit - self.config.cook_target),
                    ),
                )
                color = tuple(c * (1 - char) + 0.025 * char for c in color)
            else:
                color = tuple((1 - weight) * a + weight * b for a, b in zip(*colors))
            commands.append(VisualCommand("pancake", name, color=color))
        return tuple(commands)

    def on_hotplate(self, state):
        return _dynamics.on_hotplate(_facade, self, state)

    def update_table_contact(self, state):
        return _dynamics.update_table_contact(_facade, self, state)

    def _observe_steak_grasp(self, state):
        forces = state["entities"]["pancake"].get("contact_force_n") or {}
        left = forces.get("left_finger_n", 0.0)
        right = forces.get("right_finger_n", 0.0)
        # A proximity-only grasp estimate cannot disqualify the episode.
        if self.direct_grasp_first_s is None and left > 0.1 and right > 0.1:
            self.direct_grasp_first_s = state["sim_time_s"]
            self.direct_grasp_left_n = left
            self.direct_grasp_right_n = right

    def update(self, state, dt):
        return _dynamics.update(_facade, self, state, dt)

    def hotplate_center(self, state):
        spec = next(e for e in self.definitions if e.entity_id == "hotplate")
        surface = next(p for p in spec.parameters["parts"] if p["name"] == "plate")
        body = state["entities"]["hotplate"]
        return [
            body["position"][i]
            + sum(body["rotation"][i][j] * surface["position"][j] for j in range(3))
            for i in range(3)
        ]

    def blade_points(self):
        from itertools import product

        spec = next(e for e in self.definitions if e.entity_id == "spatula")
        actual = spec.parameters.get("metadata", {}).get("scoop_blade_vertices_m")
        if actual:
            return actual
        blade = next(p for p in spec.parameters["parts"] if p["name"] == "blade")
        return [
            [blade["position"][j] + signs[j] * blade["half_size"][j] for j in range(3)]
            for signs in product((-1, 1), repeat=3)
        ]

    def projected_blade_edge(self, rotation):
        return max(
            sum(rotation[0][j] * point[j] for j in range(3)) for point in self.blade_points()
        )

    def scoop_boundary_radius(self, parameters):
        if self.config.get("scoop_deep_insertion", False) and parameters.get("metadata", {}).get(
            "scoop_braced_pan", False
        ):
            bounds = parameters["metadata"].get("pan_bounds_m")
            if bounds is not None:
                return bounds[1][0]
            return min(parameters["half_size"][:2])
        return parameters.get("support_radius_m", parameters["half_size"][0])

    def scoop_contact_ready(self, state):
        food, tool = state["entities"]["pancake"], state["entities"]["spatula"]
        specs = {e.entity_id: e for e in self.definitions}
        blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
        offset = [food["position"][i] - tool["position"][i] for i in range(3)]
        local = [sum(tool["rotation"][j][i] * offset[j] for j in range(3)) for i in range(3)]
        relative = [
            [
                sum(tool["rotation"][k][i] * food["rotation"][k][j] for k in range(3))
                for j in range(3)
            ]
            for i in range(3)
        ]
        normal_half = sum(
            abs(relative[2][j]) * specs["pancake"].parameters["half_size"][j] for j in range(3)
        )
        food_half_x = sum(
            abs(relative[0][j]) * specs["pancake"].parameters["half_size"][j] for j in range(3)
        )
        overlap_x = min(blade["position"][0] + blade["half_size"][0], local[0] + food_half_x) - max(
            blade["position"][0] - blade["half_size"][0], local[0] - food_half_x
        )
        overlap = _bounded_number(
            self.config.get("scoop_min_overlap_m", 0.015),
            0,
            0.03,
            "scoop_min_overlap_m must be finite and within (0, 0.03]",
        )
        return (
            tool.get("grasped", False)
            and not food.get("grasped", False)
            and overlap_x > min(overlap, 1.5 * food_half_x)
            and abs(local[1] - blade["position"][1]) < blade["half_size"][1] - 0.005
            and 0 < local[2] < blade["position"][2] + blade["half_size"][2] + normal_half + 0.006
            and food.get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
            > 0.5 * specs["pancake"].parameters["mass_kg"] * 9.81
        )

    def scoop_coverage(self, state):
        """Food footprint inside the blade envelope; force checks remain separate."""
        food, tool = (state["entities"][key] for key in ("pancake", "spatula"))
        specs = {e.entity_id: e for e in self.definitions}
        blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
        half = specs["pancake"].parameters["half_size"]
        relative = [
            [
                sum(tool["rotation"][j][i] * food["rotation"][j][k] for j in range(3))
                for k in range(3)
            ]
            for i in range(2)
        ]
        delta = [food["position"][i] - tool["position"][i] for i in range(3)]
        center = [sum(tool["rotation"][j][i] * delta[j] for j in range(3)) for i in range(2)]
        coverage = 1.0
        for i in range(2):
            radius = sum(abs(relative[i][j]) * half[j] for j in range(3))
            low = blade["position"][i] - blade["half_size"][i]
            high = blade["position"][i] + blade["half_size"][i]
            overlap = max(0, min(high, center[i] + radius) - max(low, center[i] - radius))
            coverage *= min(1, overlap / (2 * radius))
        return coverage

    def scoop_coverage_ready(self, state):
        minimum = _bounded_number(
            self.config.get("scoop_min_coverage", 0.70),
            0.5,
            1,
            "scoop_min_coverage must be within (0.5, 1]",
        )
        return self.scoop_coverage(state) >= minimum

    @staticmethod
    def scoop_pose_event(state):
        return {
            "time": state["sim_time_s"],
            **{key: list(state["entities"][key]["position"]) for key in ("pancake", "spatula")},
        }

    @staticmethod
    def recent_scoop_event(state, event):
        # Carrying and task scoring never use this one-step action handoff.
        return (
            event is not None
            and 0 <= state["sim_time_s"] - event["time"] <= 0.02
            and state["entities"]["spatula"].get("grasped", False)
            and not state["entities"]["pancake"].get("grasped", False)
            and all(
                dist(state["entities"][key]["position"], event[key]) <= 0.001
                for key in ("pancake", "spatula")
            )
        )

    def expert_observe(self, state, context):
        return _motion.expert_observe(self, state, context)

    def side_push_plan(self, state, context):
        """Place the blade beside the food and push tangentially without lifting it."""
        return _motion.side_push_plan(self, state, context)

    def inverted_push_plan(self, state, context, draw=False):
        """Turn the blade over and lower its front edge while keeping the handle raised."""
        return _motion.inverted_push_plan(self, state, context, draw)

    def expert_motion_path(self, step, state, context):
        return _motion.expert_motion_path(_facade, self, step, state, context)

    def expert_step(self, step, state):
        return _motion.expert_step(_facade, __class__, self, step, state)

    def expert_recover_move_failure(self, step, state, feedback, context):
        """After rejected lowering, wait for genuine delivery rather than execute it."""
        return _motion.expert_recover_move_failure(_facade, self, step, state, feedback, context)

    def expert_motion_issue(self, step, state):
        return _motion.expert_motion_issue(_facade, self, step, state)

    def expert_motion_issue_dwell_s(self, step):
        return _motion.expert_motion_issue_dwell_s(_facade, self, step)

    def expert_targets(self, selector, state, completed, context):
        return _targets.expert_targets(
            _facade, __class__, self, selector, state, completed, context
        )

    def expert_condition(self, name, state, context, condition):
        return _targets.expert_condition(_facade, __class__, self, name, state, context, condition)

    def expert_target(self, name, state, context, step):
        return _targets.expert_target(_facade, __class__, self, name, state, context, step)

    def evaluate(self, state):
        return _dynamics.evaluate(_facade, self, state)

    def _evaluate_steak(self, state):
        return _dynamics.evaluate_steak(_facade, self, state)

    subtask_weights = {
        "cooked": 25,
        "scooped": 25,
        "served": 25,
        "utensil_returned": 15,
        "native": 10,
    }

    def calculate_score(self, subtasks, status):
        return _dynamics.calculate_score(_facade, __class__, self, subtasks, status)

    def video_labels(self, state):
        return _dynamics.video_labels(self, state)


# Heat diffusion and colour response are observability approximations,
# not calibrated meat thermodynamics. RGB shader values are linear-light.


def _thermal_smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _thermal_linear_rgb(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


class SteakAppearance:
    def __init__(self, surfaces, half_size):
        self.surfaces = surfaces
        self.half_size = np.asarray(half_size)
        self._surface_factors = {
            id(surface): self._prepare_surface(surface) for surface in surfaces.values()
        }
        self.reset()

    @classmethod
    def from_usd(cls, path, half_size):
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(path))
        surfaces = {}
        for prim in stage.Traverse():
            raw = prim.GetAttribute("ruabench:rawColor")
            if raw and raw.HasAuthoredValueOpinion():
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                colors = np.asarray(raw.Get(), dtype=float)
                if points.shape != colors.shape or len(points) < 3:
                    raise ValueError("steak visual points and raw colors must correspond")
                surfaces[prim.GetParent().GetName()] = {"point": points, "raw": colors}
        if not {"face0", "face1"}.issubset(surfaces):
            raise ValueError("steak appearance requires both declared visual faces")
        return cls(surfaces, half_size)

    def reset(self):
        self.denature = np.zeros(2)
        self.layers = np.full(9, 25.0)
        self.layer_grey = np.zeros(9)
        self.core_finish = 0.0

    def step(self, temperatures, dt):
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("appearance step requires a finite nonnegative duration")
        temperatures = np.asarray(temperatures, dtype=float)
        if temperatures.shape != (2,) or not np.isfinite(temperatures).all():
            raise ValueError("appearance requires two finite surface temperatures")
        # Substep large diagnostic updates too; native physics uses 2 ms steps.
        count = max(1, int(np.ceil(dt / 0.02)))
        h = dt / count
        diffusion = 0.13 / (2 * self.half_size[2] * 1000 / 8) ** 2
        for _ in range(count):
            self.denature += np.maximum(temperatures - 43, 0) / 27 * (1 - self.denature) * h / 15
            previous = self.layers.copy()
            self.layers[1:-1] += diffusion * h * (previous[:-2] - 2 * previous[1:-1] + previous[2:])
            self.layers[0], self.layers[-1] = temperatures
            self.layer_grey += np.maximum(self.layers - 54, 0) / 22 * (1 - self.layer_grey) * h / 18
            self.core_finish += max(self.layers[4] - 70, 0) / 20 * (1 - self.core_finish) * h / 14

    def _prepare_surface(self, surface):
        p = surface["point"]
        a, b, h = self.half_size
        z = np.clip((p[:, 2] / h + 1) / 2, 0, 1)
        radial = np.sqrt((p[:, 0] / a) ** 2 + (p[:, 1] / b) ** 2)
        raw = surface["raw"]
        fat = _thermal_smooth(
            0.58,
            0.85,
            np.minimum(
                raw[:, 1] / np.maximum(raw[:, 0], 0.01),
                raw[:, 2] / np.maximum(raw[:, 0], 0.01) + 0.10,
            ),
        )
        detail = np.clip((raw @ np.array([0.25, 0.55, 0.20])) / 0.48, 0.65, 1.3)
        # Lift red without clipping away the source's muscle detail.
        raw = np.clip(raw * [0.95, 0.68, 0.70] + [0.14, 0.0, 0.0], 0, 0.98)
        noise = (
            0.5
            + 0.22 * np.sin(p[:, 0] * 315 + np.sin(p[:, 1] * 235))
            + 0.16 * np.sin(p[:, 1] * 410 - p[:, 0] * 190)
        )
        front_start = 0.015 + 0.14 * (1 - np.clip(radial, 0, 1))
        return dict(
            z=z,
            raw=raw,
            fat=fat,
            detail=detail,
            noise=noise,
            front_start=front_start,
            front_end=front_start + 0.26,
            side=_thermal_smooth(0.02, 0.12, z) * (1 - _thermal_smooth(0.88, 0.98, z)),
            sear_bottom=np.exp(-z * 9),
            sear_top=np.exp(-(1 - z) * 9),
            grey=np.array([0.66, 0.56, 0.47]) * detail[:, None],
            gold=np.array([0.39, 0.215, 0.105]) * detail[:, None],
        )

    def colors(self, surface, cook, *, uniform=False, cooked_limit=1.25, burn_limit=1.35):
        factors = self._surface_factors.get(id(surface))
        if factors is None:
            factors = self._prepare_surface(surface)
        z, raw, fat = factors["z"], factors["raw"], factors["fat"]
        detail, noise = factors["detail"], factors["noise"]
        d0, d1 = self.denature
        c0, c1 = cook
        # Thin edges show conducted heat before the centre. The front follows
        # irreversible layer history, so changing pose cannot reset its colour.
        bulk_grey = float(np.mean(self.layer_grey[1:-1]))
        if uniform:
            den = np.full_like(z, _thermal_smooth(0.03, 0.62, d0))
            sear = np.full_like(z, c0)
        else:
            front = _thermal_smooth(factors["front_start"], factors["front_end"], bulk_grey)
            dtop = np.maximum(_thermal_smooth(0.03, 0.62, d1), 0.99 * front)
            dbottom = np.maximum(_thermal_smooth(0.03, 0.62, d0), 0.99 * front)
            den = (1 - z) * dbottom + z * dtop
            side = factors["side"]
            den = den * (1 - side) + np.interp(z, np.linspace(0, 1, 9), self.layer_grey) * side
            sear = c0 * factors["sear_bottom"] + c1 * factors["sear_top"]
        brown = _thermal_smooth(0.05, 0.72, sear * (0.83 + 0.30 * noise))
        if uniform:
            if burn_limit <= cooked_limit:
                raise ValueError("burn limit must exceed the acceptable cooking limit")
            # Dark patches warn near the upper limit and reach charcoal at failure.
            span = burn_limit - cooked_limit
            start = cooked_limit - span * (0.10 + 1.10 * noise)
            char = np.sqrt(_thermal_smooth(start, burn_limit, sear))
        else:
            char = _thermal_smooth(1.15, 1.65, sear * (0.92 + 0.10 * noise))
        grey, gold = factors["grey"], factors["gold"]
        muscle = raw * (1 - den[:, None]) + grey * den[:, None]
        muscle = muscle * (1 - brown[:, None]) + gold * brown[:, None]
        # Continue changing across the acceptable range after initial searing;
        # the old brown blend saturated near 0.87 and hid later development.
        deepen = _thermal_smooth(0.72, 1.25, sear)
        muscle *= 1 - 0.22 * deepen[:, None]
        fatcolor = (
            np.array([0.91, 0.85, 0.72]) * (1 - brown[:, None] * 0.32)
            + np.array([0.16, 0.09, 0.025]) * brown[:, None] * 0.32
        )
        fatcolor *= 1 - 0.12 * deepen[:, None]
        # A previously seared upper face continues drying and its fat renders
        # while the other face cooks. This is a broad, gradual change in the
        # existing crust, not a copy of the hidden face's new sear marks.
        finish = _thermal_smooth(0.02, 0.98, self.core_finish)
        edge_finish = finish * _thermal_smooth(0.18, 0.70, brown)
        muscle = (
            muscle * (1 - edge_finish[:, None] * 0.48)
            + np.array([0.20, 0.09, 0.035]) * detail[:, None] * edge_finish[:, None] * 0.48
        )
        fatcolor = (
            fatcolor * (1 - edge_finish[:, None] * 0.84)
            + np.array([0.64, 0.39, 0.16]) * edge_finish[:, None] * 0.84
        )
        # Unseared fat warms from ivory to cream as heat reaches the interior.
        fatcolor *= 1 - (0.09 * bulk_grey * (1 - brown))[:, None]
        rgb = muscle * (1 - fat[:, None]) + fatcolor * fat[:, None]
        charcoal = np.full((len(z), 3), 0.003) * detail[:, None] if uniform else 0.035
        return _thermal_linear_rgb(
            np.clip(rgb * (1 - char[:, None]) + charcoal * char[:, None], 0, 1)
        )

    def commands(self, cook, *, uniform=False, cooked_limit=1.25, burn_limit=1.35):
        return tuple(
            VisualCommand(
                "pancake",
                name,
                mesh_colors=self.colors(
                    surface,
                    cook,
                    uniform=uniform,
                    cooked_limit=cooked_limit,
                    burn_limit=burn_limit,
                ),
                roughness=0.32 + 0.42 * float(np.mean(self.layer_grey)),
            )
            for name, surface in self.surfaces.items()
        )


def _polygon_area(points):
    return _dynamics.polygon_area(points)


def _clip_convex(subject, boundary):
    """Clip a polygon against a counter-clockwise convex plate outline."""
    return _dynamics.clip_convex(subject, boundary)


def plate_fraction(food, plate, food_outline, plate_outline):
    """Project the asset-specific convex outlines into the plate's local plane."""
    return _dynamics.plate_fraction(_facade, food, plate, food_outline, plate_outline)


def steak_on_hotplate(food, hotplate, surface_xy, radius_squared, support_height, half_height):
    return _dynamics.steak_on_hotplate(
        food, hotplate, surface_xy, radius_squared, support_height, half_height
    )


def step_single_side_cooking(config, temperature, cook, contact, dt):
    return _dynamics.step_single_side_cooking(_facade, config, temperature, cook, contact, dt)


def food_touches_table(state, food_id="pancake"):
    """Only report clear when collider contact data is available."""
    return _dynamics.food_touches_table(_facade, state, food_id)


@lru_cache(maxsize=1)
def _food_table_contacts(pairs, food_id="pancake"):
    """Reuse the pure predicate only when the complete current contact snapshot matches."""
    return _dynamics.food_table_contacts(pairs, food_id)


def seat_utensil(entities):
    """Compose the validated tool pose with its actual sampled rest pose."""
    return _dynamics.seat_utensil(_facade, entities)


def adapt_pickup(task, step, state):
    return _motion.adapt_pickup(_facade, task, step, state)


def safely_lifted(task, state):
    return _motion.safely_lifted(task, state)


def _bounded_number(value, lower, upper, error):
    return _layout.bounded_number(_facade, value, lower, upper, error)


def _tabletop_box(value):
    return _layout.tabletop_box(_facade, value)


def _tabletop_quaternion(value):
    return _layout.tabletop_quaternion(_facade, value)


def _tabletop_rotation(q):
    return _layout.tabletop_rotation(_facade, q)


def _tabletop_rotated_bounds(bounds, q):
    return _layout.tabletop_rotated_bounds(_facade, bounds, q)


def _tabletop_visible(bounds, position, view):
    return _layout.tabletop_visible(_facade, bounds, position, view)


def prepare_tabletop_distractors(declaration, owner, sources=None):
    return _layout.prepare_tabletop_distractors(_facade, declaration, owner, sources)


def _tabletop_separated(a, b, gap=0):
    return _layout.tabletop_separated(a, b, gap)


def _tabletop_hull(points):
    return _layout.tabletop_hull(points)


def _tabletop_conservative_outline(points):
    return _layout.tabletop_conservative_outline(_facade, points)


def _tabletop_rectangle(bounds):
    return _layout.tabletop_rectangle(bounds)


def _tabletop_polygon_distance(a, b):
    return _layout.tabletop_polygon_distance(_facade, a, b)


def _tabletop_rotate(points, q):
    return _layout.tabletop_rotate(_facade, points, q)


def _tabletop_geometry(entities, config):
    return _layout.tabletop_geometry(_facade, entities, config)


def _tabletop_close_enough(bounds, polygon, gap):
    return _layout.tabletop_close_enough(bounds, polygon, gap)


def _tabletop_placement_clear(bounds, z_range, targets, zones, config):
    return _layout.tabletop_placement_clear(_facade, bounds, z_range, targets, zones, config)


def _tabletop_protected_regions(entities, config):
    return _layout.tabletop_protected_regions(_facade, entities, config)


def _tabletop_sample(entities, config, rng):
    return _layout.tabletop_sample(_facade, entities, config, rng)


def _attach_tabletop_distractors(task, seed):
    return _layout.attach_tabletop_distractors(_facade, task, seed)


@lru_cache(maxsize=32)
def _tabletop_clearance_data(path):
    return _layout.tabletop_clearance_data(_facade, path)


_outlines = {}


# Compatibility names retained for the original task module.
_SteakAppearance = SteakAppearance
_adapt_pickup = adapt_pickup
_food_touches_table = food_touches_table
_plate_fraction = plate_fraction
_prepare_tabletop_distractors = prepare_tabletop_distractors
_safely_lifted = safely_lifted
_seat_utensil = seat_utensil
