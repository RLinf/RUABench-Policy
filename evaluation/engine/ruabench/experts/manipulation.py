"""Shared grasp and place operations, measured contact and placement geometry."""

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from math import acos, atan2, cos, isfinite, pi, sin
from typing import Any, Mapping

import numpy as np

from ruabench.core.types import MotionFeedback, Pose
from ruabench.env.planner.geometry import bounded_rotation
from ruabench.experts.base import Decision, Skill
from ruabench.experts.geometry import (
    CartesianTarget,
    cartesian_target,
    multiply,
)
from ruabench.experts.geometry import (
    distance as _distance,
)
from ruabench.experts.geometry import (
    gripper_orientation as _gripper_orientation,
)
from ruabench.experts.geometry import (
    object_orientation_action as _object_orientation_action,
)
from ruabench.experts.geometry import (
    orientation_action as _orientation_action,
)
from ruabench.experts.manipulation_phases import PhaseInputs, PhaseTarget, advance_phase


@dataclass(frozen=True)
class PickPlaceSettings:
    prediction_s: float = 0.12
    gripper_yaw_rad: float = 0.0
    grasp_orientation_wxyz: tuple[float, float, float, float] | None = None
    follow_object_yaw: bool = False
    follow_object_tilt: bool = False
    hold_grasp_orientation: bool = False
    monitor_held_object: bool = False
    symmetric_grasp_yaw: bool = False
    contact_loss_grace_s: float = 0.1
    held_rotation_limit_rad: float = 0.35
    held_translation_limit_m: float = 0.015
    lift_after_grasp: bool = True
    track_conveyor_pick: bool = False
    conveyor_lift_after_pinch: bool = False
    allow_compliant_retention: bool = False
    conveyor_close_lead_s: float = 0.0
    conveyor_close_pursuit_s: float = 0.0
    conveyor_capture_height_tolerance_m: float | None = None
    approach_clearance_m: float = 0.14
    approach_offset_xy_m: tuple[float, float] = (0.0, 0.0)
    descent_offset_xy_m: tuple[float, float] | None = None
    descent_link_contacts: tuple[tuple[str, tuple[str, ...]], ...] = ()
    approach_tolerance_m: float | None = None
    transport_height_m: float = 1.04
    lift_offset_xy_m: tuple[float, float] = (0.0, 0.0)
    lifted_height_m: float = 0.91
    retreat_height_m: float = 1.05
    retreat_keep_orientation: bool = False
    retreat_offset_xy_m: tuple[float, float] = (0.0, 0.0)
    placement_clearance_m: float = 0.0
    fallback_release_clearance_m: float = 0.0
    finish_on_withdrawal: bool = False
    placement_rotation_step_rad: float = 0.0
    placement_translation_step_m: float = 0.15
    grasp_clearance_m: float = 0.0
    grasp_tolerance_m: float | None = None
    grasp_tool_offset_m: tuple[float, float, float] | None = None
    world_grasp_offset_m: tuple[float, float, float] | None = None
    intercept_grasp: bool = False
    route_intercept: bool = False
    route_approach_pose_completion: bool = False
    route_contact_free_descent: bool = False
    intercept_settle_s: float = 0.0
    gripper_closing_effort_n: float = 0.0
    transport_gripper_closing_effort_n: float = 0.0
    grasp_settle_s: float = 0.0
    descent_correction_radius_m: float = 0.0
    grasp_position_bias_limit_m: float = 0.0
    grasp_anchor_upright: bool = False
    retreat_with_release_orientation: bool = False
    keep_object_upright: bool = False
    require_upright_placement: bool = False
    hold_release_pose: bool = False
    continuous_placement: bool = False
    continuous_pickup: bool = False
    pickup_retreat_height_m: float | None = None
    follow_moving_target: bool = False
    align_held_object: bool = False
    held_offset_follows_rotation: bool = False
    use_measured_bottom_offset: bool = False
    upright_deadband_rad: float = 0.0
    support_tilt_tolerance_rad: float = 0.09
    transfer_alignment_tolerance_m: float | None = None
    placement_entry_clearance_m: float | None = None
    placement_prelower_linear_z: bool = False
    retry_placement_without_axis: bool = False
    placement_prelower_bias_limit_m: float = 0.0
    held_orientation_path_tolerance_rad: float | None = None
    placement_descent_orientation_path_tolerance_rad: float | None = None
    descent_orientation_path_tolerance_rad: float | None = None
    placement_slip_tolerance_rad: float | None = None
    held_time_scale: float = 1.0
    held_settle_error_rad: float | None = None
    grasp_stable_dwell_s: float = 0.0
    grasp_stability_requires_upright: bool = True
    recovery_rotation_budget_rad: float | None = None
    rotate_placement_offset: bool = False
    placement_tolerance_m: float = 0.025
    placement_yaw_rad: float | None = None
    placement_orientation_wxyz: tuple[float, float, float, float] | None = None
    placement_follow_target_yaw: bool = False
    require_precise_placement: bool = False
    placement_orientation_tolerance_rad: float = 0.09
    placement_settle_s: float = 0.15
    placement_yaw_candidates_rad: tuple[float, ...] | None = None
    placement_root_height_m: float | None = None
    placement_support_id: str | None = None
    placement_support_ids: tuple[str, ...] = ()
    placement_contact_tolerance_m: float | None = None
    placement_contact_search_step_m: float | None = None
    placement_contact_search_joint_limit_rad: float | None = None
    placement_contact_search_path_tolerance_m: float | None = None
    placement_contact_overshoot_m: float = 0.0
    pre_grasp_waypoints_m: tuple[tuple[float, float, float], ...] = ()
    minimum_grasp_force_n: float = 0.1
    lift_contact_completion: bool = False
    close_duration_s: float = 0.35
    close_timeout_s: float = 0.0
    close_ramp_s: float = 0.0
    release_duration_s: float = 0.25
    release_on_support: bool = False
    stop_on_support: bool = False
    allow_free_contact_placement: bool = False
    release_retract_m: float = 0.0
    release_retract_world_z: bool = False
    world_release_retract_offset_m: tuple[float, float, float] | None = None
    release_retract_linear_axis: str | None = None
    withdraw_on_support: bool = False
    withdraw_support_force_n: float = 0.05
    release_width_m: float | None = None
    pre_grasp_width_m: float | None = None
    delivery_bounds_xy_m: tuple[float, float, float, float] | None = None
    pickup_bounds_xy_m: tuple[float, float, float, float] | None = None
    pickup_prediction_limit_s: float | None = None
    placement_prediction_limit_s: float | None = None
    descent_linear_axis: str | None = None
    closed_grasp_width_m: float | None = None
    lift_linear_axis: str | None = None
    placement_single_rotation_offset: bool = False
    hold_grasp_orientation_at_prelower: bool = False

    def __post_init__(self):
        for name in (
            "held_orientation_path_tolerance_rad",
            "placement_descent_orientation_path_tolerance_rad",
            "descent_orientation_path_tolerance_rad",
            "held_settle_error_rad",
            "placement_slip_tolerance_rad",
            "recovery_rotation_budget_rad",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not isfinite(value)
                or not 0 < value < pi / 2
            ):
                raise ValueError(f"invalid {name}")
        if self.placement_slip_tolerance_rad is not None and (
            self.held_orientation_path_tolerance_rad is None
            or self.placement_entry_clearance_m is None
        ):
            raise ValueError(
                "placement slip recovery requires staged placement and orientation guard"
            )
        if not 1 <= self.held_time_scale <= 5:
            raise ValueError("held time scale must be within [1, 5]")
        for name in ("upright_deadband_rad", "support_tilt_tolerance_rad"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not isfinite(value)
                or not 0 <= value < pi / 2
            ):
                raise ValueError(f"{name} must be in [0, pi/2)")
        if (
            isinstance(self.gripper_closing_effort_n, (bool, np.bool_))
            or not isinstance(self.gripper_closing_effort_n, (int, float, np.integer, np.floating))
            or not isfinite(self.gripper_closing_effort_n)
            or not 0 <= self.gripper_closing_effort_n <= 20
        ):
            raise ValueError("gripper_closing_effort_n must be in [0, 20]")
        tolerance = self.transfer_alignment_tolerance_m
        if tolerance is not None and (
            isinstance(tolerance, (bool, np.bool_))
            or not isinstance(tolerance, (int, float, np.integer, np.floating))
            or not isfinite(tolerance)
            or not 0 < tolerance <= self.placement_tolerance_m
        ):
            raise ValueError(
                "transfer_alignment_tolerance_m must be positive and no larger than placement tolerance"
            )
        entry = self.placement_entry_clearance_m
        if entry is not None and (
            isinstance(entry, (bool, np.bool_))
            or not isinstance(entry, (int, float, np.integer, np.floating))
            or not isfinite(entry)
            or entry <= 0
            or not self.align_held_object
            or self.placement_root_height_m is None
            or self.descent_linear_axis != "z"
        ):
            raise ValueError(
                "placement_entry_clearance_m requires a positive distance and aligned vertical placement"
            )
        bias = self.placement_prelower_bias_limit_m
        if (
            isinstance(bias, (bool, np.bool_))
            or not isinstance(bias, (int, float, np.integer, np.floating))
            or not isfinite(bias)
            or not 0 <= bias <= 0.02
            or (bias > 0 and self.placement_entry_clearance_m is None)
        ):
            raise ValueError(
                "prelower compensation requires staged placement and a limit within 20 mm"
            )
        if self.require_precise_placement and (
            not self.align_held_object
            or self.placement_root_height_m is None
            or self.placement_settle_s <= 0
        ):
            raise ValueError("precise placement requires root height, alignment and settling time")
        if self.placement_prelower_linear_z and (
            self.placement_entry_clearance_m is None
            or not self.align_held_object
            or self.placement_root_height_m is None
            or self.descent_linear_axis != "z"
        ):
            raise ValueError(
                "placement_prelower_linear_z requires staged aligned vertical placement"
            )
        if self.placement_descent_orientation_path_tolerance_rad is not None and (
            not self.align_held_object
            or self.placement_root_height_m is None
            or self.descent_linear_axis != "z"
        ):
            raise ValueError(
                "placement descent orientation guard requires aligned vertical placement"
            )
        if self.close_ramp_s > self.close_duration_s:
            raise ValueError("close ramp must finish before close duration")
        if self.release_on_support and self.placement_contact_tolerance_m is None:
            raise ValueError("release_on_support requires placement_contact_tolerance_m")
        search_step = self.placement_contact_search_step_m
        if search_step is not None and (
            isinstance(search_step, (bool, np.bool_))
            or not isinstance(search_step, (int, float, np.integer, np.floating))
            or not isfinite(search_step)
            or not self.require_precise_placement
            or not self.release_on_support
            or not 0 < search_step <= self.placement_contact_tolerance_m
        ):
            raise ValueError(
                "placement contact search requires precise supported placement and a positive "
                "step no larger than contact tolerance"
            )
        local_limit = self.placement_contact_search_joint_limit_rad
        local_path = self.placement_contact_search_path_tolerance_m
        if (local_limit is None) != (local_path is None):
            raise ValueError("local placement search requires joint and Cartesian limits together")
        if local_limit is not None and (
            search_step is None
            or isinstance(local_limit, (bool, np.bool_))
            or not isinstance(local_limit, (int, float, np.integer, np.floating))
            or not isfinite(local_limit)
            or not 0 < local_limit < pi / 2
            or isinstance(local_path, (bool, np.bool_))
            or not isinstance(local_path, (int, float, np.integer, np.floating))
            or not isfinite(local_path)
            or not 0 < local_path <= 0.02
        ):
            raise ValueError("invalid bounded local contact search settings")
        if self.rotate_placement_offset and not (
            self.align_held_object and self.placement_root_height_m is not None
        ):
            raise ValueError("rotated placement offset requires aligned root-height placement")
        if self.stop_on_support and not (
            self.release_on_support
            and self.align_held_object
            and self.placement_root_height_m is not None
            and (self.descent_linear_axis is not None or self.allow_free_contact_placement)
        ):
            raise ValueError(
                "stop_on_support requires aligned contact placement and an explicit motion mode"
            )
        if self.minimum_grasp_force_n == 0:
            raise ValueError("minimum_grasp_force_n must be positive")
        if self.grasp_tolerance_m == 0:
            raise ValueError("grasp_tolerance_m must be positive")
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "placement_yaw_candidates_rad":
                if value is not None and (
                    not isinstance(value, (list, tuple))
                    or not value
                    or any(
                        isinstance(v, (bool, np.bool_))
                        or not isinstance(v, (int, float, np.integer, np.floating))
                        or not isfinite(v)
                        for v in value
                    )
                ):
                    raise ValueError("placement_yaw_candidates_rad requires finite angles")
                continue
            if field.name == "placement_support_ids":
                if isinstance(value, str) or any(
                    not isinstance(n, str) or not n.strip() for n in value
                ):
                    raise ValueError("placement_support_ids requires entity ids")
                continue
            if field.name == "placement_support_id":
                if value is not None and (not isinstance(value, str) or not value.strip()):
                    raise ValueError("placement_support_id must be a nonempty entity id")
                continue
            if field.name in {
                "descent_linear_axis",
                "lift_linear_axis",
                "release_retract_linear_axis",
            }:
                if value not in {None, "x", "y", "z"}:
                    raise ValueError(f"{field.name} must be x, y, z or None")
                continue
            if field.name in {"grasp_orientation_wxyz", "placement_orientation_wxyz"}:
                if value is not None and (
                    len(value) != 4
                    or any(
                        isinstance(v, (bool, np.bool_))
                        or not isinstance(v, (int, float, np.integer, np.floating))
                        or not isfinite(v)
                        for v in value
                    )
                    or abs(sum(v * v for v in value) - 1) > 1e-6
                ):
                    raise ValueError(f"{field.name} requires a unit wxyz quaternion")
                continue
            if field.name in {"release_width_m", "pre_grasp_width_m", "closed_grasp_width_m"}:
                if value is not None and (
                    isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not isfinite(value)
                    or not 0 < value <= 0.08
                ):
                    label = "release" if field.name == "release_width_m" else "pre-grasp"
                    raise ValueError(f"{label} width must be in (0, 0.08]")
                continue
            if field.name in {
                "transfer_alignment_tolerance_m",
                "placement_entry_clearance_m",
                "held_orientation_path_tolerance_rad",
                "placement_descent_orientation_path_tolerance_rad",
                "descent_orientation_path_tolerance_rad",
                "held_settle_error_rad",
                "placement_slip_tolerance_rad",
                "recovery_rotation_budget_rad",
                "placement_yaw_rad",
                "placement_root_height_m",
                "placement_contact_tolerance_m",
                "placement_contact_search_step_m",
                "placement_contact_search_joint_limit_rad",
                "placement_contact_search_path_tolerance_m",
                "grasp_tolerance_m",
                "conveyor_capture_height_tolerance_m",
                "approach_tolerance_m",
                "pickup_prediction_limit_s",
                "pickup_retreat_height_m",
                "placement_prediction_limit_s",
            }:
                if value is not None and (
                    isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not isfinite(value)
                    or (field.name != "placement_yaw_rad" and value < 0)
                ):
                    raise ValueError(f"invalid skill setting: {field.name}")
                continue
            if field.name in {
                "track_conveyor_pick",
                "conveyor_lift_after_pinch",
                "allow_compliant_retention",
                "keep_object_upright",
                "require_upright_placement",
                "grasp_stability_requires_upright",
                "align_held_object",
                "held_offset_follows_rotation",
                "use_measured_bottom_offset",
                "rotate_placement_offset",
                "placement_single_rotation_offset",
                "hold_release_pose",
                "continuous_placement",
                "continuous_pickup",
                "follow_moving_target",
                "retreat_keep_orientation",
                "follow_object_yaw",
                "follow_object_tilt",
                "hold_grasp_orientation",
                "hold_grasp_orientation_at_prelower",
                "monitor_held_object",
                "symmetric_grasp_yaw",
                "placement_follow_target_yaw",
                "require_precise_placement",
                "placement_prelower_linear_z",
                "retry_placement_without_axis",
                "finish_on_withdrawal",
                "lift_after_grasp",
                "lift_contact_completion",
                "intercept_grasp",
                "route_intercept",
                "route_approach_pose_completion",
                "route_contact_free_descent",
                "release_on_support",
                "stop_on_support",
                "allow_free_contact_placement",
                "withdraw_on_support",
                "release_retract_world_z",
                "retreat_with_release_orientation",
                "grasp_anchor_upright",
            }:
                if not isinstance(value, (bool, np.bool_)):
                    raise ValueError(f"{field.name} must be boolean")
                continue
            if field.name == "grasp_tool_offset_m":
                if value is not None and (
                    self.grasp_orientation_wxyz is None
                    or not isinstance(value, (list, tuple))
                    or len(value) != 3
                    or any(
                        isinstance(v, (bool, np.bool_))
                        or not isinstance(v, (int, float, np.integer, np.floating))
                        or not isfinite(v)
                        for v in value
                    )
                ):
                    raise ValueError(
                        "grasp tool offset requires an explicit orientation and finite xyz distances"
                    )
                continue
            if field.name == "world_grasp_offset_m":
                if value is not None and (
                    not isinstance(value, (list, tuple))
                    or len(value) != 3
                    or any(
                        isinstance(v, (bool, np.bool_))
                        or not isinstance(v, (int, float, np.integer, np.floating))
                        or not isfinite(v)
                        for v in value
                    )
                ):
                    raise ValueError("world grasp offset requires finite xyz distances")
                continue
            if field.name == "world_release_retract_offset_m":
                if value is not None and (
                    not isinstance(value, (list, tuple))
                    or len(value) != 3
                    or any(
                        isinstance(v, (bool, np.bool_))
                        or not isinstance(v, (int, float, np.integer, np.floating))
                        or not isfinite(v)
                        for v in value
                    )
                    or not any(value)
                ):
                    raise ValueError("world_release_retract_offset_m requires finite nonzero xyz")
                continue
            if field.name == "descent_link_contacts":
                if not isinstance(value, (list, tuple)) or any(
                    not isinstance(pair, (list, tuple))
                    or len(pair) != 2
                    or not isinstance(pair[0], str)
                    or not pair[0]
                    or not isinstance(pair[1], (list, tuple))
                    or not pair[1]
                    or any(not isinstance(link, str) or not link for link in pair[1])
                    for pair in value
                ):
                    raise ValueError("descent_link_contacts requires entity and link-name pairs")
                object.__setattr__(
                    self, field.name, tuple((name, tuple(links)) for name, links in value)
                )
                continue
            if field.name == "pre_grasp_waypoints_m":
                if not isinstance(value, (list, tuple)) or any(
                    not isinstance(p, (list, tuple))
                    or len(p) != 3
                    or any(
                        isinstance(v, (bool, np.bool_))
                        or not isinstance(v, (int, float, np.integer, np.floating))
                        or not isfinite(v)
                        for v in p
                    )
                    for p in value
                ):
                    raise ValueError("pre-grasp waypoints require finite xyz vectors")
                continue
            if field.name == "descent_offset_xy_m" and value is None:
                continue
            if field.name in {
                "retreat_offset_xy_m",
                "lift_offset_xy_m",
                "approach_offset_xy_m",
                "descent_offset_xy_m",
            }:
                if (
                    not isinstance(value, (list, tuple))
                    or len(value) != 2
                    or any(
                        isinstance(v, (bool, np.bool_))
                        or not isinstance(v, (int, float, np.integer, np.floating))
                        or not isfinite(v)
                        for v in value
                    )
                ):
                    raise ValueError(f"{field.name} requires two finite distances")
                continue
            if field.name in {"delivery_bounds_xy_m", "pickup_bounds_xy_m"}:
                if value is None:
                    continue
                if (
                    not isinstance(value, (list, tuple))
                    or len(value) != 4
                    or any(
                        isinstance(v, (bool, np.bool_))
                        or not isinstance(v, (int, float, np.integer, np.floating))
                        or not isfinite(v)
                        for v in value
                    )
                    or value[0] >= value[1]
                    or value[2] >= value[3]
                ):
                    raise ValueError(f"{field.name} requires xmin < xmax and ymin < ymax")
                continue
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not isfinite(value)
                or (field.name != "gripper_yaw_rad" and value < 0)
            ):
                raise ValueError(f"invalid skill setting: {field.name}")
        if self.close_timeout_s and self.close_timeout_s < self.close_duration_s:
            raise ValueError("close timeout must not precede close duration")


@dataclass(frozen=True)
class _PlacementGeometry:
    receiver: tuple[float, ...]
    height: float
    rotation: Sequence[float]
    angle: float
    rotated_grasp_offset: tuple[float, ...] | None
    rotation_step: float
    path_limit: float | None
    guarded: bool


class Manipulation(Skill):
    """Approach, grasp, lift, deliver, and release through absolute Cartesian targets."""

    def step(self, state, feedback):
        forecast = state.get("free_loop", {}).get("intercept") or {}
        station = forecast.get("station_s_m")
        if (
            self.operation == "grasp"
            and self.settings.route_intercept
            and self.phase in {"approach", "descend"}
            and forecast.get("capture_window_passed")
            and station != self._missed_station
            and (
                not state["entities"][self.item_id].get("grasped")
                or forecast.get("expire_capture_with_contact", False)
            )
        ):
            self._missed_station = station
            if self.retry_grasp is not None and self.retry_grasp(state, "capture_window_passed"):
                if self.settings.track_conveyor_pick and self.phase == "descend":
                    self._start_empty_pick_retreat(state)
                else:
                    self._phase("approach", state["sim_time_s"])
                    self.command_phase = self.complete_when = None
                    self.next_decision_s = state["sim_time_s"]
                return Decision("cancel", reason="grasp_station_retry")
            if self.retry_grasp is not None:
                self.failure = "capture window passed: bounded recovery exhausted"
                return Decision(
                    "cancel"
                    if feedback.status in {"planning", "executing", "gripping"}
                    else "wait",
                    reason=self.failure,
                    status="failed",
                )
        if self.operation == "place" and self.settings.placement_slip_tolerance_rad is not None:
            relative = self._relative_grasp(state)
            if self._held_relative_reference is None:
                self._held_relative_reference = relative
            slipped = self._relative_change(relative, self._held_relative_reference)
            tilt = acos(max(-1.0, min(1.0, state["entities"][self.item_id]["rotation"][2][2])))
            if self.phase == "recover_orient":
                offset = (
                    Pose(
                        tuple(state["robot"]["hand_position"]),
                        tuple(state["robot"]["hand_quaternion"]),
                    )
                    .inverse()
                    .apply(tuple(state["entities"][self.item_id]["position"]))
                )
                stable = (
                    tilt <= self.settings.upright_deadband_rad
                    and _distance(state["robot"]["finger_mid_position"], self._recovery_target)
                    < 0.012
                )
                if not stable:
                    self._recovery_stable_since = None
                elif (
                    self._recovery_stable_since is None
                    or self._relative_change(relative, self._recovery_stable_orientation) > pi / 90
                    or _distance(offset, self._recovery_stable_offset) > 0.003
                ):
                    self._recovery_stable_since = state["sim_time_s"]
                    self._recovery_stable_orientation = relative
                    self._recovery_stable_offset = offset
                elif state["sim_time_s"] - self._recovery_stable_since >= 0.3 - 1e-6:
                    self._held_relative_reference = relative
                    self._phase("prelower", state["sim_time_s"])
                    return Decision(
                        "cancel"
                        if feedback.status in {"planning", "executing", "gripping"}
                        else "wait",
                        reason="placement_recovery_stable",
                        gripper_closing_effort_n=self.settings.gripper_closing_effort_n,
                    )
            if self.phase in {"prelower", "lower"} and (
                slipped > self.settings.placement_slip_tolerance_rad
                or tilt > self.settings.support_tilt_tolerance_rad
            ):
                finger = state["robot"]["finger_mid_position"]
                self._recovery_target = (
                    *finger[:2],
                    max(finger[2], self.settings.transport_height_m),
                )
                self._recovery_orientation = tuple(state["robot"]["hand_quaternion"])
                self._recovery_stable_since = None
                self._recovery_stable_orientation = self._recovery_stable_offset = None
                self._phase("recover_lift", state["sim_time_s"])
                self.next_decision_s = state["sim_time_s"]
                self.complete_when = None
                if feedback.status in {"planning", "executing", "gripping"}:
                    return Decision(
                        "cancel",
                        reason="placement_slip",
                        gripper_closing_effort_n=self.settings.gripper_closing_effort_n,
                    )
        decision = super().step(state, feedback)
        if (
            self.operation == "grasp"
            and self.phase == "approach"
            and self.settings.route_approach_pose_completion
            and decision.action == "cancel"
            and decision.reason == "contact_complete"
        ):
            # Finishing a pregrasp pose is not the capture contact event.
            decision = replace(decision, reason="approach_pose_complete")
        if (
            self.operation == "grasp"
            and self.failure
            in {
                "held object lost two-finger contact",
                "held object slipped within gripper",
                "held object rotated within gripper",
            }
            and self.retry_grasp is not None
            and self.retry_grasp(state, self.failure)
        ):
            # Cancel the stale lift before approaching the moving object again.
            self.failure = None
            self._contact_lost_since = None
            self._held_reference = None
            self._held_grasp_orientation = None
            self.grasp_position = None
            self._empty_grasp_retry_active = True
            self._phase("approach", state["sim_time_s"])
            self.command_phase = self.complete_when = None
            self.next_decision_s = state["sim_time_s"]
            return Decision("cancel", reason="lost_grasp_retry", gripper_closing_effort_n=0.0)
        closing_effort = self.settings.gripper_closing_effort_n
        if self.phase == "transfer":
            closing_effort = self.settings.transport_gripper_closing_effort_n or closing_effort
        if closing_effort or state.get("robot", {}).get("gripper_closing_effort_n", 0):
            # A new skill with the default zero effort must clear a previous
            # loaded grasp's additional closing force before opening.
            holding = self.phase in {
                "close",
                "lift",
                "grasp_settle",
                "transfer",
                "prelower",
                "lower",
                "recover_lift",
                "recover_orient",
            }
            effort = closing_effort if holding and not self.failure else 0.0
            return replace(decision, gripper_closing_effort_n=effort)
        return decision

    def __init__(
        self, item_id, target_id=None, settings=None, *, operation="grasp", goal=None, until=None
    ):
        self.item_id, self.target_id = item_id, target_id or item_id
        self.support_ids = ()
        self.before_lift = None
        self.destination = None
        self.contacts = ()
        self.operation = operation
        self.goal = goal
        self.until = until
        self.release_when = None
        settings = dict(settings or {})
        # Replay frozen pre-merge episodes with the single canonical upstream key.
        legacy = "grasp_stable_require_upright"
        canonical = "grasp_stability_requires_upright"
        if legacy in settings:
            value = settings.pop(legacy)
            if canonical in settings and settings[canonical] != value:
                raise ValueError("conflicting upright grasp stability settings")
            settings[canonical] = value
        self.settings = PickPlaceSettings(**settings)
        self.approach_route = None
        self.phase = (
            "transfer"
            if operation == "place"
            else "waypoint"
            if self.settings.pre_grasp_waypoints_m and not self.settings.continuous_pickup
            else "approach"
        )
        self.waypoint_index = 0
        self._pickup_route_predecessor = None
        self.phase_started_s = 0.0
        self.grasp_position: tuple[float, float, float] | None = None
        self._release_initial_gap_m: float | None = None
        self._close_initial_gap_m: float | None = None
        self.retract_target = self.retract_orientation = None
        self._empty_grasp_retry_active = False
        self._held_relative_reference = None
        self._recovery_target = self._recovery_orientation = None
        self._recovery_stable_since = None
        self._recovery_stable_orientation = self._recovery_stable_offset = None
        self._descent_hand_orientation = None
        self.retry_grasp = None
        self._missed_station = None
        self._grasp_stable_since = None
        self._grasp_recovery_entry = None
        self._grasp_stable_relative = self._grasp_stable_offset = None
        self._held_entry_orientation = None
        self._selected_placement_yaw = None
        self._held_grasp_orientation = None
        self._placement_entry_reached = False
        self._grasp_yaw_shift = None
        self._held_reference = None
        self._contact_lost_since = None
        self._placement_ready_since = None
        self._placement_reference = None
        self._prelower_bias = (0.0, 0.0, 0.0)
        self._prelower_bias_command = None
        self._placement_bias = (0.0, 0.0, 0.0)
        self._placement_bias_command = None
        self._placement_bias_updated_s = None
        self._placement_bias_consumed = None
        self._placement_local_search_started = False
        self._grasp_settle_command = None
        self._grasp_settle_started_s = None
        self._grasp_position_bias = (0.0, 0.0, 0.0)
        self._grasp_position_bias_command = None
        self._release_orientation = None
        self._release_follow_reference = None

    def reset(self, state):
        super().reset(state)
        self._empty_grasp_retry_active = False
        self._held_relative_reference = None
        self._recovery_target = self._recovery_orientation = None
        self._recovery_stable_since = None
        self._recovery_stable_orientation = self._recovery_stable_offset = None
        self._descent_hand_orientation = None
        self._missed_station = None
        self._grasp_stable_since = None
        self._grasp_recovery_entry = None
        self._grasp_stable_relative = self._grasp_stable_offset = None
        self._held_entry_orientation = (
            tuple(state["robot"]["hand_quaternion"])
            if self.settings.recovery_rotation_budget_rad is not None
            else None
        )
        self._held_reference = None
        self._contact_lost_since = None
        self._grasp_yaw_shift = None
        self._placement_ready_since = None
        self._placement_reference = None
        self._prelower_bias = (0.0, 0.0, 0.0)
        self._prelower_bias_command = None
        self._placement_bias = (0.0, 0.0, 0.0)
        self._placement_bias_command = None
        self._placement_bias_updated_s = None
        self._placement_bias_consumed = None
        self._placement_local_search_started = False
        self._grasp_settle_command = None
        self._grasp_settle_started_s = None
        self._grasp_position_bias = (0.0, 0.0, 0.0)
        self._grasp_position_bias_command = None
        self._release_orientation = None
        self._release_follow_reference = None
        self._retry_lower_without_axis = False

    def _start_empty_pick_retreat(self, state):
        robot = state["robot"]
        x, y, z = robot["finger_mid_position"]
        self._pick_retreat_target = (x, y, z + 0.075)
        # Allow an opening jaw to clear stock already touching the pickup aperture.
        # The permission is limited to the vertical empty retreat and the finger links.
        item = state["entities"][self.item_id]
        px, py, pz = item["position"]
        contacts = [
            (name, tuple(robot["finger_links"]))
            for name, row in state["entities"].items()
            if row.get("role") == "movable"
            and not row.get("grasped")
            and abs(row["position"][0] - px) < 0.045
            and abs(row["position"][1] - py) < 0.059
            and abs(row["position"][2] - pz) < 0.024
        ]
        self._pick_retreat_contacts = tuple(dict.fromkeys((*self.contacts, *contacts)))
        self._phase("retreat_empty_pick", state["sim_time_s"])
        self.command_phase = self.complete_when = None
        self.next_decision_s = state["sim_time_s"]

    def recover_motion_failure(self, state, feedback):
        if feedback is None:
            return None
        if (
            self.operation == "place"
            and self.phase == "lower"
            and self.settings.retry_placement_without_axis
            and self.settings.descent_linear_axis is not None
            and not self._retry_lower_without_axis
            and state["entities"][self.item_id].get("grasped")
        ):
            self._retry_lower_without_axis = True
            self.command_phase = self.complete_when = None
            self.next_decision_s = state["sim_time_s"]
            return Decision("cancel", reason="retry_placement_with_collision_checked_path")
        if (
            self.operation == "place"
            and self.phase == "lower"
            and self.release_when is None
            and self.settings.fallback_release_clearance_m > self.settings.placement_clearance_m
            and "unpermitted collision" in (feedback.error or "")
            and state["entities"][self.item_id].get("grasped")
        ):
            self.settings = replace(
                self.settings,
                placement_clearance_m=self.settings.fallback_release_clearance_m,
            )
            self._phase("lower", state["sim_time_s"])
            self.command_phase = self.complete_when = None
            self.next_decision_s = state["sim_time_s"]
            return Decision("cancel", reason="retry_placement_with_higher_release")
        recoverable_pick = self.phase in {"approach", "descend"} or (
            self.settings.track_conveyor_pick and self.phase == "close"
        )
        if (
            self.operation == "grasp"
            and recoverable_pick
            and self.retry_grasp is not None
            and not state["entities"][self.item_id].get("grasped")
            and self.retry_grasp(state, feedback.error)
        ):
            self.failure = None
            if self.settings.track_conveyor_pick and self.phase in {"descend", "close"}:
                self._start_empty_pick_retreat(state)
            else:
                self._phase("approach", state["sim_time_s"])
            self.command_phase = self.complete_when = None
            self.next_decision_s = state["sim_time_s"]
            return Decision("cancel", reason="grasp_candidate_retry")
        return None

    @staticmethod
    def _relative_change(a, b):
        return acos(
            max(
                -1.0, min(1.0, (sum(x * y for ar, br in zip(a, b) for x, y in zip(ar, br)) - 1) / 2)
            )
        )

    def _relative_grasp(self, state):
        hand = Pose((0, 0, 0), tuple(state["robot"]["hand_quaternion"]))
        axes = [hand.apply(tuple(int(i == j) for i in range(3))) for j in range(3)]
        cup = state["entities"][self.item_id]["rotation"]
        return [[sum(axes[i][k] * cup[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    def _measured_hold(self, state, minimum_force):
        force = state["entities"][self.item_id].get("contact_force_n") or {}
        if min(force.get("left_finger_n", 0.0), force.get("right_finger_n", 0.0)) > minimum_force:
            return True
        return (
            self.settings.allow_compliant_retention
            and state.get("conveyor", {}).get("compliant_retention", {}).get(self.item_id)
            == state["robot"]["robot_id"]
            and state["robot"]["gripper_closing_effort_n"] > 0.0
        )

    def observe(self, state, feedback):
        self._completion_feedback = feedback
        if not self.settings.monitor_held_object or self.phase not in {"lift", "transfer", "lower"}:
            return
        obj = state["entities"][self.item_id]
        robot = state["robot"]
        now = state["sim_time_s"]
        if not self._measured_hold(state, 0.1):
            if self._contact_lost_since is None:
                self._contact_lost_since = now
            if now - self._contact_lost_since >= self.settings.contact_loss_grace_s:
                self.failure = "held object lost two-finger contact"
            return
        self._contact_lost_since = None
        relative = Pose(tuple(obj["position"]), tuple(obj["orientation_wxyz"])).relative_to(
            Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"]))
        )
        if self._held_reference is None:
            self._held_reference = relative
        _, angle = _orientation_action(
            relative.orientation_wxyz, self._held_reference.orientation_wxyz
        )
        if abs(angle) > self.settings.held_rotation_limit_rad:
            self.failure = "held object rotated within gripper"
        elif (
            _distance(relative.position_m, self._held_reference.position_m)
            > self.settings.held_translation_limit_m
        ):
            self.failure = "held object slipped within gripper"

    def _phase(self, name: str, now: float) -> None:
        self.phase = name
        self.phase_started_s = now
        if name == "release":
            self._release_follow_reference = None
            self._release_initial_gap_m = None
        if name == "prelower":
            self._descent_hand_orientation = None
            self._prelower_bias = (0.0, 0.0, 0.0)
            self._prelower_bias_command = None
        if name == "lower":
            self._placement_bias = (0.0, 0.0, 0.0)
            self._placement_bias_command = None
            self._placement_bias_updated_s = None
            self._placement_bias_consumed = None
            self._placement_local_search_started = False
            self._placement_ready_since = None
            self._placement_reference = None
        if name == "close":
            self._close_initial_gap_m = None
            self._pinch_width = None
            self._pinch_contact_since_s = None

    def complete(self, state):
        if self.operation == "grasp":
            if not self.settings.lift_after_grasp:
                force = state["entities"][self.item_id].get("contact_force_n") or {}
                return (
                    self.phase == "close"
                    and state["sim_time_s"] - self.phase_started_s >= self.settings.close_duration_s
                    and min(force.get("left_finger_n", 0), force.get("right_finger_n", 0))
                    > self.settings.minimum_grasp_force_n
                    and (self.before_lift is None or self.before_lift(state))
                )
            if self.phase != "transfer":
                return False
            obj = state["entities"][self.item_id]
            if not self._measured_hold(state, self.settings.minimum_grasp_force_n):
                self.failure = "grasp lacks measured two-finger contact"
                return False
            return obj["position"][2] > self.settings.lifted_height_m
        withdrawing = self.settings.finish_on_withdrawal and self.phase == "withdraw"
        clear = self._withdraw_arrived(state) if withdrawing else False
        if not withdrawing:
            clear = (
                self.phase == "retreat"
                and getattr(self, "command_phase", None) == "retreat"
                and getattr(self, "_completion_feedback", MotionFeedback()).status == "succeeded"
                and state["sim_time_s"] - self.phase_started_s > 0.5
                and state["robot"]["finger_mid_position"][2]
                >= self.settings.retreat_height_m - 0.025
            )
        if not clear and not withdrawing:
            return False
        obj = state["entities"][self.item_id]
        force = obj.get("contact_force_n") or {}
        released = max(
            force.get("left_finger_n", 0), force.get("right_finger_n", 0)
        ) <= 0.1 and not obj.get("grasped", False)
        if not released:
            return False
        if self.until is not None:
            # Start the placement dwell during withdrawal, but keep the arm
            # reserved until the complete retract trajectory has cleared.
            ready = self.until(state)
            return clear and ready
        if not clear:
            return False
        from ruabench.task.shared.predicates import goal_satisfied as goal_satisfied
        from ruabench.task.shared.predicates import placed as placed

        return (
            goal_satisfied(self.goal, state)
            if self.goal
            else placed(obj, state["entities"][self.target_id])
        )

    def _grasp_target(self, obj):
        p = obj["position"]
        anchor = obj.get("grasp_position", (*p[:2], p[2] + obj.get("grasp_offset_m", 0.035)))
        if self.settings.grasp_tool_offset_m is not None:
            orientation = self.settings.grasp_orientation_wxyz
            if self.settings.follow_object_yaw:
                yaw = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
                orientation = multiply((cos(yaw / 2), 0, 0, sin(yaw / 2)), orientation)
            offset = Pose((0, 0, 0), tuple(orientation)).apply(self.settings.grasp_tool_offset_m)
            anchor = tuple(anchor[i] + offset[i] for i in range(3))
        if self.settings.grasp_anchor_upright and "grasp_position" in obj:
            axis = tuple(row[2] for row in obj["rotation"])
            height = sum(axis[i] * (anchor[i] - p[i]) for i in range(3))
            anchor = tuple(
                anchor[i] - axis[i] * height + (height if i == 2 else 0) for i in range(3)
            )
        anchor = self._world_grasp_target(anchor)
        return (*anchor[:2], anchor[2] + self.settings.grasp_clearance_m)

    def _world_grasp_target(self, anchor):
        offset = self.settings.world_grasp_offset_m
        return tuple(anchor[i] + offset[i] for i in range(3)) if offset is not None else anchor

    def _grasp_orientation(self, state, obj):
        current = state["robot"]["hand_quaternion"]
        if (
            self.phase in {"withdraw", "retreat"}
            and self.settings.retreat_with_release_orientation
            and self._release_orientation is not None
        ):
            return _orientation_action(current, self._release_orientation)
        if self.settings.hold_grasp_orientation and (
            self.phase in {"lift", "transfer", "lower", "withdraw", "retreat"}
            or (self.phase == "prelower" and self.settings.hold_grasp_orientation_at_prelower)
        ):
            if self._held_grasp_orientation is None:
                self._held_grasp_orientation = tuple(current)
            return _orientation_action(current, self._held_grasp_orientation)
        if self.operation == "grasp" and self.settings.grasp_orientation_wxyz is not None:
            target = self.settings.grasp_orientation_wxyz
            if self.settings.follow_object_yaw:
                yaw = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
                target = multiply((cos(yaw / 2), 0, 0, sin(yaw / 2)), target)
            return _orientation_action(current, target)
        if self.settings.follow_object_tilt:
            local_yaw = self.settings.gripper_yaw_rad

            def measured_target(shift):
                yaw = local_yaw + shift
                return multiply(obj["orientation_wxyz"], (0, cos(yaw / 2), sin(yaw / 2), 0))

            if self.settings.symmetric_grasp_yaw and self._grasp_yaw_shift is None:
                self._grasp_yaw_shift = min(
                    (0.0, pi),
                    key=lambda shift: abs(_orientation_action(current, measured_target(shift))[1]),
                )
            return _orientation_action(current, measured_target(self._grasp_yaw_shift or 0.0))
        yaw = self.settings.gripper_yaw_rad
        if self.settings.follow_object_yaw:
            yaw += atan2(obj["rotation"][1][0], obj["rotation"][0][0])
        if self.settings.symmetric_grasp_yaw:
            if self._grasp_yaw_shift is None:
                self._grasp_yaw_shift = min(
                    (0.0, pi), key=lambda shift: abs(_gripper_orientation(current, yaw + shift)[1])
                )
            yaw += self._grasp_yaw_shift
        return _gripper_orientation(current, yaw)

    @staticmethod
    def _route_approach_pose_arrived(state, target, tool):
        forecast = state.get("free_loop", {}).get("intercept")
        return (
            forecast is not None
            and state["sim_time_s"] >= forecast.get("descent_after_s", -1)
            and forecast.get("ready_to_descend", True)
            # Stop more precisely than the 15 mm phase-entry gate to
            # limit residual motion when switching to the timed descent.
            and _distance(state["robot"]["finger_mid_position"], target) < 0.008
            and _orientation_action(state["robot"]["hand_quaternion"], tool)[1] < 0.15
        )

    def _capture_height_aligned(self, finger, target):
        tolerance = self.settings.conveyor_capture_height_tolerance_m
        return tolerance is None or abs(finger[2] - target[2]) <= tolerance

    def _grasp_contact_arrived(self, state, *, feedback=MotionFeedback()):
        if self.phase != "descend":
            return False
        obj = state["entities"][self.item_id]
        force = obj.get("contact_force_n") or {}
        if (
            not self.settings.route_intercept
            and max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) <= 0.1
        ):
            return False
        target = self._grasp_target(obj)
        _, error = self._grasp_orientation(state, obj)
        if self.settings.route_intercept:
            forecast = state.get("free_loop", {}).get("intercept") or {}
            tool = forecast.get("tool_orientation_wxyz")
            if tool is not None:
                offset = Pose((0, 0, 0), tuple(tool)).apply(
                    self.settings.grasp_tool_offset_m or (0, 0, 0)
                )
                target = self._world_grasp_target(
                    tuple(obj["grasp_position"][i] + offset[i] for i in range(3))
                )
                _, error = _orientation_action(state["robot"]["hand_quaternion"], tool)
                finger = state["robot"]["finger_mid_position"]
                axis = Pose((0, 0, 0), tuple(tool)).apply((0, 1, 0))
                return (
                    _distance(finger, target) < forecast.get("capture_position_tolerance_m", 0.006)
                    and abs(sum((finger[i] - target[i]) * axis[i] for i in range(3))) < 0.006
                    and abs(sum((finger[i] - target[i]) * obj["rotation"][i][0] for i in range(3)))
                    < forecast.get("capture_radial_tolerance_m", 0.002)
                    and error < 0.15
                )
        return (
            _distance(state["robot"]["finger_mid_position"], target)
            < (self.settings.grasp_tolerance_m or 0.018)
            and self._capture_height_aligned(state["robot"]["finger_mid_position"], target)
            and error < 0.15
        )

    def _lift_contact_arrived(self, state):
        if self.phase != "lift" or not self.settings.lift_contact_completion:
            return False
        obj = state["entities"][self.item_id]
        force = obj.get("contact_force_n") or {}
        anchor = self.grasp_position or obj["position"]
        offset = self.settings.lift_offset_xy_m
        target = (anchor[0] + offset[0], anchor[1] + offset[1], self.settings.transport_height_m)
        return (
            obj["position"][2] > self.settings.lifted_height_m
            and min(force.get("left_finger_n", 0), force.get("right_finger_n", 0))
            > self.settings.minimum_grasp_force_n
            and _distance(state["robot"]["finger_mid_position"], target) < 0.015
        )

    def _withdraw_arrived(self, state):
        # Withdrawal is free motion after release. A pose threshold alone can
        # cancel it while joints are still moving toward the planned endpoint.
        if (
            self.phase != "withdraw"
            or getattr(self, "command_phase", None) != "withdraw"
            or getattr(self, "_completion_feedback", MotionFeedback()).status != "succeeded"
        ):
            return False
        _, error = _orientation_action(state["robot"]["hand_quaternion"], self.retract_orientation)
        return (
            _distance(state["robot"]["finger_mid_position"], self.retract_target) < 0.006
            and error < 0.08
        )

    def _placement_yaw_target(self, obj, destination=None):
        if self.settings.placement_follow_target_yaw:
            rotation = destination["rotation"]
            return (self.settings.placement_yaw_rad or 0.0) + atan2(rotation[1][0], rotation[0][0])
        candidates = self.settings.placement_yaw_candidates_rad
        if candidates is None:
            return self.settings.placement_yaw_rad
        if self._selected_placement_yaw is None:
            yaw = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
            self._selected_placement_yaw = min(
                candidates, key=lambda angle: abs(atan2(sin(angle - yaw), cos(angle - yaw)))
            )
        return self._selected_placement_yaw

    def _placement_pose_arrived(self, state):
        if self.release_when is not None:
            if not self.release_when(state):
                self._placement_ready_since = None
                return False
            now = state["sim_time_s"]
            if self._placement_ready_since is None:
                self._placement_ready_since = now
            return now - self._placement_ready_since >= self.settings.placement_settle_s
        obj = state["entities"][self.item_id]
        if (
            self.settings.release_on_support
            and sum(
                obj.get("support_contact_n", {}).get(name, 0.0)
                for name in (
                    self.settings.placement_support_ids
                    or (self.settings.placement_support_id or self.target_id,)
                )
            )
            <= 0.01
        ):
            # Time spent hovering at the target is not supported settling time.
            self._placement_ready_since = None
            return False
        destination = (
            self.destination(state) if self.destination else state["entities"][self.target_id]
        )
        settings = self.settings
        floor = destination.get("floor_z", destination["position"][2])
        target = (
            *destination["position"][:2],
            floor + settings.placement_root_height_m + settings.placement_clearance_m,
        )
        yaw = self._placement_yaw_target(obj, destination)
        if yaw is None:
            yaw = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
        desired_orientation = self.settings.placement_orientation_wxyz or destination.get(
            "placement_orientation_wxyz"
        )
        angle = (
            _orientation_action(obj["orientation_wxyz"], desired_orientation)[1]
            if desired_orientation is not None
            else _object_orientation_action(obj["rotation"], yaw)[1]
        )
        good = (
            _distance(obj["position"], target) < settings.placement_tolerance_m
            and angle < settings.placement_orientation_tolerance_rad
        )
        if not good:
            self._placement_ready_since = None
            return False
        now = state["sim_time_s"]
        relative = Pose(tuple(obj["position"]), tuple(obj["orientation_wxyz"])).relative_to(
            Pose(target, tuple(desired_orientation or (cos(yaw / 2), 0, 0, sin(yaw / 2))))
        )
        moved = self._placement_reference is not None and (
            _distance(relative.position_m, self._placement_reference.position_m)
            > settings.placement_tolerance_m / 2
            or _orientation_action(
                relative.orientation_wxyz, self._placement_reference.orientation_wxyz
            )[1]
            > settings.placement_orientation_tolerance_rad / 2
        )
        if self._placement_ready_since is None or moved:
            self._placement_ready_since = now
            self._placement_reference = relative
        return now - self._placement_ready_since >= settings.placement_settle_s

    def contact_complete(self, state, feedback):
        if self.settings.route_intercept and self.phase == "descend":
            return self._grasp_contact_arrived(state)
        settings = self.settings
        if not (
            self.phase == "lower"
            and settings.stop_on_support
            and settings.release_on_support
            and settings.align_held_object
            and (settings.descent_linear_axis is not None or settings.allow_free_contact_placement)
            and settings.placement_root_height_m is not None
        ):
            return False
        obj = state["entities"][self.item_id]
        destination = (
            self.destination(state)
            if self.destination is not None
            else state["entities"][self.target_id]
        )
        floor = destination.get("floor_z", destination["position"][2])
        target_yaw = self._placement_yaw_target(obj, destination)
        desired_orientation = settings.placement_orientation_wxyz
        angle = (
            _orientation_action(obj["orientation_wxyz"], desired_orientation)[1]
            if desired_orientation is not None
            else _object_orientation_action(obj["rotation"], target_yaw)[1]
            if target_yaw is not None
            else 0
        )
        return (
            sum(
                obj.get("support_contact_n", {}).get(n, 0)
                for n in (
                    self.settings.placement_support_ids
                    or (self.settings.placement_support_id or self.target_id,)
                )
            )
            > 0.01
            and all(
                abs(obj["position"][i] - destination["position"][i])
                < settings.placement_tolerance_m
                for i in (0, 1)
            )
            and -settings.placement_contact_overshoot_m
            <= obj["position"][2]
            - floor
            - settings.placement_root_height_m
            - (obj.get("bottom_clearance_m", 0.0) if settings.use_measured_bottom_offset else 0.0)
            < settings.placement_contact_tolerance_m
            and abs(angle)
            < (
                settings.placement_orientation_tolerance_rad
                if settings.require_precise_placement
                else settings.support_tilt_tolerance_rad
            )
        )

    def advance(
        self, state: Mapping[str, Any], *, feedback=MotionFeedback()
    ) -> CartesianTarget | Decision:
        now = float(state["sim_time_s"])
        cube = state["entities"][self.item_id]
        cube_pos = tuple(cube["position"])
        cube_vel = cube["velocity"]
        grasp = self._grasp_target(cube)
        finger = tuple(state["robot"]["finger_mid_position"])
        multi_arm = len(state.get("robots", {})) > 1
        if self.phase == "retreat_empty_pick":
            return self._advance_empty_pick_retreat(state, feedback, now, finger)
        pre_grasp = self.settings.pre_grasp_width_m is not None and self.phase in {
            "waypoint",
            "approach",
            "descend",
        }
        if (
            pre_grasp
            and self.phase in {"waypoint", "approach"}
            and (abs(state["robot"]["finger_gap"] - self.settings.pre_grasp_width_m) > 0.001)
        ):
            return cartesian_target(
                state, finger, (1, 0, 0, 0), 1, gripper_width_m=self.settings.pre_grasp_width_m
            )
        destination = (
            self.destination(state)
            if self.destination is not None
            else state["entities"][self.target_id]
        )
        if self.goal is not None:
            from ruabench.task.shared.predicates import support_target as support_target

            destination = support_target(self.goal, state)
        receiver = destination["position"]
        if "grasp_position" in cube:
            receiver = tuple(
                (receiver[i] + (grasp[i] - cube_pos[i] if i < 2 else 0) for i in range(3))
            )
        held_offset = tuple(finger[i] - cube_pos[i] for i in range(3))
        # A calibrated tool offset can legitimately put the reference point
        # beyond the proximity check. Use this arm's measured grasp in that case.
        held_in_hand = (
            not multi_arm
            or held_offset[0] ** 2 + held_offset[1] ** 2 <= 0.04**2
            or (self.settings.grasp_tool_offset_m is not None and cube.get("grasped", False))
        )
        if (
            self.settings.align_held_object
            and held_in_hand
            and self.phase in {"transfer", "prelower", "lower"}
        ):
            receiver = (
                destination["position"][0] + held_offset[0],
                destination["position"][1] + held_offset[1],
                receiver[2],
            )
        receiver_floor = destination.get("floor_z", receiver[2])
        receiver_velocity = destination.get("velocity", (0, 0, 0))
        placement_horizon = max(self.settings.prediction_s, feedback.planning_horizon_s)
        if self.settings.placement_prediction_limit_s is not None:
            placement_horizon = min(placement_horizon, self.settings.placement_prediction_limit_s)
        receiver = tuple(receiver[i] + placement_horizon * receiver_velocity[i] for i in range(3))
        offset = destination.get("placement_offset_m", (0, 0))
        receiver = (receiver[0] + offset[0], receiver[1] + offset[1], receiver[2])
        if self.goal is not None:
            receiver = (
                receiver[0] + self.goal.offset[0],
                receiver[1] + self.goal.offset[1],
                receiver[2],
            )
        rotation, rotation_error = self._grasp_orientation(state, cube)
        if (
            self.settings.route_intercept
            and self.operation == "grasp"
            and self.phase in {"approach", "descend"}
        ):
            return self._advance_route_intercept(
                state, feedback, now, cube, grasp, finger, rotation_error
            )
        placement = self._placement_geometry(
            state,
            cube,
            cube_pos,
            finger,
            destination,
            receiver,
            receiver_floor,
            held_offset,
            held_in_hand,
            rotation,
        )
        if isinstance(placement, Decision):
            return placement
        receiver = placement.receiver
        placement_height = placement.height
        rotation = placement.rotation
        pickup_horizon = max(self.settings.prediction_s, feedback.planning_horizon_s)
        if self.settings.pickup_prediction_limit_s is not None:
            pickup_horizon = min(pickup_horizon, self.settings.pickup_prediction_limit_s)
        # Limit the prediction after an incidental bump during belt interception.
        lead_v = cube_vel
        if self.settings.track_conveyor_pick:
            lead_v = tuple(max(-0.08, min(0.08, value)) for value in cube_vel)
        prediction = (
            grasp[0] + pickup_horizon * lead_v[0],
            grasp[1] + pickup_horizon * lead_v[1],
            cube_pos[2],
        )
        bounds = self.settings.pickup_bounds_xy_m
        if (
            self.phase == "approach"
            and bounds is not None
            and (
                not (
                    bounds[0] <= prediction[0] <= bounds[1]
                    and bounds[2] <= prediction[1] <= bounds[3]
                )
            )
        ):
            return cartesian_target(
                state,
                finger,
                (1, 0, 0, 0),
                1,
                gripper_width_m=self.settings.pre_grasp_width_m,
            )
        if self.phase == "approach" and self.settings.intercept_grasp:
            if (
                _distance(finger, grasp) < (self.settings.grasp_tolerance_m or 0.008)
                and rotation_error < 0.15
            ):
                self.grasp_position = finger
                self._phase("close", now)
            return cartesian_target(
                state,
                finger,
                (1, 0, 0, 0),
                1,
                gripper_width_m=self.settings.pre_grasp_width_m,
            )
        inputs = PhaseInputs(
            state=state,
            feedback=feedback,
            now=now,
            cube=cube,
            cube_pos=cube_pos,
            cube_vel=cube_vel,
            grasp=grasp,
            finger=finger,
            multi_arm=multi_arm,
            destination=destination,
            receiver=receiver,
            receiver_floor=receiver_floor,
            receiver_velocity=receiver_velocity,
            prediction=prediction,
            placement_height=placement_height,
            placement_horizon=placement_horizon,
            placement_angle=placement.angle,
            rotated_grasp_offset=placement.rotated_grasp_offset,
            rotation_step=placement.rotation_step,
            rotation=rotation,
            rotation_error=rotation_error,
            distance=_distance,
            orientation_action=_orientation_action,
            cartesian_target=cartesian_target,
        )
        result = advance_phase(self, inputs)
        if isinstance(result, PhaseTarget):
            return self._command_for_phase(inputs, result, pre_grasp, placement)
        return result

    def _advance_empty_pick_retreat(self, state, feedback, now, finger):
        target = self._pick_retreat_target
        if _distance(finger, target) < 0.005 and feedback.arrived:
            self._phase("approach", now)
            return Decision()
        return cartesian_target(
            state,
            target,
            (1.0, 0.0, 0.0, 0.0),
            1.0,
            gripper_width_m=self.settings.pre_grasp_width_m,
            linear_axis="z",
            contacts=self._pick_retreat_contacts,
        )

    def _advance_route_intercept(self, state, feedback, now, cube, grasp, finger, rotation_error):
        forecast = state.get("free_loop", {}).get("intercept")
        retarget = getattr(self, "retarget_grasp", None)
        if self.phase == "approach" and self.settings.track_conveyor_pick and retarget is not None:
            replacement = retarget(self.item_id, state)
            if replacement is not None:
                previous = self.item_id
                self.item_id = replacement
                self._missed_station = None
                self.grasp_position = None
                if self.target_id == previous:
                    self.target_id = replacement
                self.contacts = tuple(
                    (replacement if entity == previous else entity, links)
                    for entity, links in self.contacts
                )
                return Decision()
        if forecast is None or (
            self.settings.track_conveyor_pick and "grasp_position" not in forecast
        ):
            return cartesian_target(
                state, finger, (1, 0, 0, 0), 1, gripper_width_m=self.settings.pre_grasp_width_m
            )
        predicted = {**cube, **forecast}
        if self.phase == "approach":
            predicted.update(forecast.get("approach", {}))
        station = self._grasp_target(predicted)
        rotation, error = self._grasp_orientation(state, predicted)
        if "tool_orientation_wxyz" in forecast:
            tool = tuple(forecast["tool_orientation_wxyz"])
            offset = Pose((0, 0, 0), tool).apply(self.settings.grasp_tool_offset_m or (0, 0, 0))
            station = self._world_grasp_target(
                tuple(predicted["grasp_position"][i] + offset[i] for i in range(3))
            )
            grasp = self._world_grasp_target(
                tuple(cube["grasp_position"][i] + offset[i] for i in range(3))
            )
            rotation, error = _orientation_action(state["robot"]["hand_quaternion"], tool)
            rotation_error = error
        target = (
            *station[:2],
            station[2] + (self.settings.approach_clearance_m if self.phase == "approach" else 0),
        )
        if (
            self.phase == "approach"
            and _distance(finger, target) < 0.015
            and error < 0.15
            and now >= forecast.get("descent_after_s", -1)
            and forecast.get("ready_to_descend", True)
        ):
            self._phase("descend", now)
        force = cube.get("contact_force_n") or {}
        contact_anchor = max(
            force.get("left_finger_n", 0), force.get("right_finger_n", 0)
        ) > 0.1 and _distance(finger, grasp) < min(0.010, self.settings.grasp_tolerance_m or 0.010)
        centered = True
        if forecast.get("grip_alignment") in {
            "transport",
            "handle_plane",
            "handle_radial",
            "handle_radial_down",
        }:
            axis = Pose((0, 0, 0), tuple(forecast["tool_orientation_wxyz"])).apply((0, 1, 0))
            centered = abs(sum((finger[i] - grasp[i]) * axis[i] for i in range(3))) < 0.006 and abs(
                sum((finger[i] - grasp[i]) * cube["rotation"][i][0] for i in range(3))
            ) < forecast.get("capture_radial_tolerance_m", 0.002)
        # The capture event is latched while the runtime stops the arm;
        # bilateral contact and lift are still required after closing.
        if (
            self.phase == "descend"
            and (
                (feedback.contact_arrived and feedback.matches_phase)
                or (
                    centered
                    and (
                        _distance(finger, grasp) < (self.settings.grasp_tolerance_m or 0.004)
                        or contact_anchor
                    )
                )
            )
            and rotation_error < 0.15
            and self._capture_height_aligned(finger, grasp)
        ):
            self.grasp_position = finger
            self._phase("close", now)
        if (
            self.phase == "descend"
            and forecast.get("hold_after_arrival", False)
            and self.command_phase == "descend"
            and feedback.arrived
        ):
            return cartesian_target(
                state, finger, (1, 0, 0, 0), 1, gripper_width_m=self.settings.pre_grasp_width_m
            )
        contacts = (
            ((self.item_id, tuple(state["robot"]["finger_links"])),)
            if (self.phase == "descend" and not self.settings.route_contact_free_descent)
            or (self.phase == "approach" and self._empty_grasp_retry_active)
            else ()
        )
        # Honour explicitly declared contact pairs in timed grasps too.
        # This does not disable physics or grant any other link contact.
        contacts += self.contacts
        if self.phase == "descend":
            contacts += self.settings.descent_link_contacts
        complete_when = None
        if self.phase == "approach" and self.settings.route_approach_pose_completion:
            tool = multiply(rotation, state["robot"]["hand_quaternion"])

            def complete_when(measured):
                return self._route_approach_pose_arrived(measured, target, tool)

        return cartesian_target(
            state,
            target,
            rotation,
            1,
            contacts=contacts,
            gripper_width_m=self.settings.pre_grasp_width_m,
            complete_when=complete_when,
            linear_axis=self.settings.descent_linear_axis if self.phase == "descend" else None,
            orientation_path_tolerance_rad=(
                self.settings.descent_orientation_path_tolerance_rad
                if self.phase == "descend"
                else None
            ),
            arrival_time_s=(
                max(
                    0,
                    forecast["arrival_time_s"]
                    - min(
                        self.settings.intercept_settle_s,
                        forecast.get("maximum_early_arrival_s", self.settings.intercept_settle_s),
                    ),
                )
                if self.phase == "descend" and forecast.get("arrival_time_s") is not None
                else None
            ),
        )

    def _placement_geometry(
        self,
        state,
        cube,
        cube_pos,
        finger,
        destination,
        receiver,
        receiver_floor,
        held_offset,
        held_in_hand,
        rotation,
    ):
        if self.settings.keep_object_upright and self.phase in {
            "lift",
            "transfer",
            "prelower",
            "lower",
            "recover_orient",
        }:
            tilt = acos(max(-1.0, min(1.0, cube["rotation"][2][2])))
            if tilt <= self.settings.upright_deadband_rad:
                rotation = (1, 0, 0, 0)
            else:
                upright_yaw = atan2(cube["rotation"][1][0], cube["rotation"][0][0])
                rotation, _ = _object_orientation_action(cube["rotation"], upright_yaw)
        if (
            self.settings.grasp_stable_dwell_s
            and self.operation == "grasp"
            and self.phase == "grasp_settle"
        ):
            rotation = (1, 0, 0, 0)
            if (
                self.settings.recovery_rotation_budget_rad is not None
                and finger[2] >= self.settings.transport_height_m - 0.012
                and cube["rotation"][2][2] < cos(pi / 9)
            ):
                yaw = atan2(cube["rotation"][1][0], cube["rotation"][0][0])
                rotation, _ = _object_orientation_action(cube["rotation"], yaw)
        if self.phase == "recover_lift":
            rotation, _ = _orientation_action(
                state["robot"]["hand_quaternion"], self._recovery_orientation
            )
        placement_angle = (
            acos(max(-1.0, min(1.0, cube["rotation"][2][2])))
            if self.settings.require_upright_placement
            else 0.0
        )
        if self.phase in {"transfer", "prelower", "lower"}:
            target_yaw = self._placement_yaw_target(cube, destination)
            desired_orientation = self.settings.placement_orientation_wxyz or destination.get(
                "placement_orientation_wxyz"
            )
            if target_yaw is not None or self.settings.placement_orientation_wxyz is not None:
                rotation, target_angle = (
                    _orientation_action(cube["orientation_wxyz"], desired_orientation)
                    if desired_orientation is not None
                    else _object_orientation_action(cube["rotation"], target_yaw)
                )
                placement_angle = max(placement_angle, target_angle)
        rotated_grasp_offset = None
        single_rotation_offset = self.settings.placement_single_rotation_offset
        rotation_step = self.settings.placement_rotation_step_rad
        if rotation_step and self.phase in {"transfer", "prelower", "lower"}:
            if placement_angle > rotation_step:
                scale = sin(rotation_step / 2) / sin(placement_angle / 2)
                rotation = (cos(rotation_step / 2), *(v * scale for v in rotation[1:]))
            current_offset = tuple(finger[i] - cube_pos[i] for i in range(3))
            rotated_grasp_offset = Pose((0, 0, 0), rotation).apply(current_offset)
            if not single_rotation_offset:
                receiver = tuple(
                    receiver[i] + rotated_grasp_offset[i] - current_offset[i]
                    if i < 2
                    else receiver[i]
                    for i in range(3)
                )
        path_limit = self.settings.held_orientation_path_tolerance_rad
        if (
            self.operation == "place"
            and self.phase == "lower"
            and self.settings.descent_orientation_path_tolerance_rad is not None
        ):
            path_limit = self.settings.descent_orientation_path_tolerance_rad
        if self.operation == "place" and self.phase in {"prelower", "lower"}:
            descent_limit = self.settings.placement_descent_orientation_path_tolerance_rad
            if descent_limit is not None:
                path_limit = descent_limit if path_limit is None else min(path_limit, descent_limit)
        guarded = self.phase in {
            "lift",
            "grasp_settle",
            "transfer",
            "prelower",
            "lower",
            "recover_lift",
            "recover_orient",
            "release",
            "withdraw",
            "retreat",
        }
        if path_limit is not None and guarded:
            if self.operation == "place" and self.phase in {"prelower", "lower"}:
                if self._descent_hand_orientation is None:
                    self._descent_hand_orientation = tuple(state["robot"]["hand_quaternion"])
                rotation, _ = _orientation_action(
                    state["robot"]["hand_quaternion"], self._descent_hand_orientation
                )
            rotation = bounded_rotation(rotation, 0.6 * path_limit)
        if (
            self.operation == "grasp"
            and self.phase == "grasp_settle"
            and self.settings.recovery_rotation_budget_rad is not None
        ):
            from ruabench.env.planner.geometry import rotation_distance

            if self._grasp_recovery_entry is None:
                self._grasp_recovery_entry = tuple(state["robot"]["hand_quaternion"])
            desired = multiply(rotation, tuple(state["robot"]["hand_quaternion"]))
            if (
                rotation_distance(self._grasp_recovery_entry, desired)
                > self.settings.recovery_rotation_budget_rad
            ):
                self.failure = "safe height grasp recovery exceeds rotation budget"
                return Decision(reason=self.failure, status="failed")
        if self.settings.recovery_rotation_budget_rad is not None and self.operation == "place":
            from ruabench.env.planner.geometry import rotation_distance

            desired = multiply(rotation, tuple(state["robot"]["hand_quaternion"]))
            if (
                rotation_distance(self._held_entry_orientation, desired)
                > self.settings.recovery_rotation_budget_rad
            ):
                self.failure = "held pose recovery exceeds cumulative rotation budget"
                return Decision(reason=self.failure, status="failed")
        if (
            held_in_hand
            and (
                (single_rotation_offset and rotated_grasp_offset is not None)
                or self.settings.rotate_placement_offset
                or (self.settings.held_offset_follows_rotation and self.settings.align_held_object)
            )
        ) and self.phase in {"transfer", "prelower", "lower"}:
            rotated_offset = Pose((0, 0, 0), tuple(rotation)).apply(held_offset)
            receiver = tuple(
                receiver[i] + rotated_offset[i] - held_offset[i] if i < 2 else receiver[i]
                for i in range(3)
            )
            held_offset = rotated_offset
            if single_rotation_offset and rotated_grasp_offset is not None:
                rotated_grasp_offset = rotated_offset
        placement_height = receiver_floor + cube.get("place_offset_m", 0.06)
        if self.settings.placement_root_height_m is not None:
            placement_height = (
                receiver_floor + self.settings.placement_root_height_m + held_offset[2]
            )
            if self.settings.use_measured_bottom_offset:
                support = cube.get("bottom_vertices_local_m")
                if support:
                    correction = Pose((0, 0, 0), tuple(rotation))
                    placement_height -= min(
                        correction.apply(
                            tuple(
                                sum(cube["rotation"][i][j] * point[j] for j in range(3))
                                for i in range(3)
                            )
                        )[2]
                        for point in support
                    )
                elif abs(rotation[0]) > 1 - 1e-7:
                    placement_height += cube.get("bottom_clearance_m", 0.0)
        clearance = self.settings.placement_clearance_m
        if self.settings.placement_root_height_m is None:
            clearance = max(clearance, 0.04)
        placement_height += clearance
        if (
            not single_rotation_offset
            and rotated_grasp_offset is not None
            and self.settings.placement_root_height_m is not None
        ):
            placement_height += rotated_grasp_offset[2] - (finger[2] - cube_pos[2])
        if self.settings.placement_root_height_m is None:
            placement_height += self.settings.grasp_clearance_m
        return _PlacementGeometry(
            receiver,
            placement_height,
            rotation,
            placement_angle,
            rotated_grasp_offset,
            rotation_step,
            path_limit,
            guarded,
        )

    def _command_for_phase(self, inputs, result, pre_grasp, placement):
        state, feedback, now = inputs.state, inputs.feedback, inputs.now
        cube, cube_vel, finger, grasp = inputs.cube, inputs.cube_vel, inputs.finger, inputs.grasp
        receiver, placement_height = placement.receiver, placement.height
        path_limit, guarded = placement.path_limit, placement.guarded
        target, rotation, grip = result.position, result.rotation, result.grip
        contacts = (
            ((self.item_id, tuple(state["robot"]["finger_links"])),)
            if self.phase
            in {
                "descend",
                "close",
                "lift",
                "grasp_settle",
                "transfer",
                "prelower",
                "lower",
                "release",
                "withdraw",
                "retreat",
                "recover_lift",
                "recover_orient",
            }
            else ()
        )
        contacts += self.contacts
        if self.phase == "descend":
            contacts += self.settings.descent_link_contacts
        if self.phase == "lift":
            contacts += tuple((name, ("held_object",)) for name in self.support_ids)
        if self.phase in {"lower", "release", "retreat"}:
            contacts += ((self.target_id, ("held_object",)),)
        gripper_width = self.settings.pre_grasp_width_m if pre_grasp else None
        linear_axis = (
            self.settings.descent_linear_axis
            if self.phase in {"descend", "lower"}
            else self.settings.lift_linear_axis
            if self.phase == "lift"
            else self.settings.release_retract_linear_axis
            if self.phase == "withdraw"
            else None
        )
        if self.phase == "withdraw" and self.settings.release_retract_world_z:
            linear_axis = "z"
        if (
            self.phase == "descend"
            and feedback.arrived
            and self.settings.descent_correction_radius_m > 0
            and _distance(finger, grasp) < self.settings.descent_correction_radius_m
        ):
            # A moving tray can leave a small lateral error after a vertical approach.
            linear_axis = None
        if self.phase == "close" and self.settings.close_ramp_s:
            if self._close_initial_gap_m is None:
                self._close_initial_gap_m = state["robot"]["finger_gap"]
            progress = min(1.0, max(0.0, (now - self.phase_started_s) / self.settings.close_ramp_s))
            closed_width = self.settings.closed_grasp_width_m or 0.0
            gripper_width = (
                self._close_initial_gap_m + (closed_width - self._close_initial_gap_m) * progress
            )
        elif self.settings.closed_grasp_width_m is not None and self.phase in {
            "close",
            "lift",
            "transfer",
            "lower",
        }:
            gripper_width = self.settings.closed_grasp_width_m
        # The fingers stop on the brick, inside the commanded width. Asking them
        # to open back up to that width suppresses the arm command, so the pinch
        # never lifts. Hold the measured gap and let the arm move.
        if (
            gripper_width is not None
            and self.settings.track_conveyor_pick
            and self.phase in {"close", "lift", "transfer"}
            and state["robot"]["finger_gap"] + 0.001 < gripper_width
        ):
            gap = state["robot"]["finger_gap"]
            if getattr(self, "_pinch_width", None) is None:
                self._pinch_width = gap
            gripper_width = self._pinch_width
        if self.phase in {"release", "withdraw", "retreat"}:
            gripper_width = self.settings.release_width_m
            if self.phase == "withdraw" and self.settings.withdraw_on_support:
                # Leave the rim at the measured opening before widening further.
                gripper_width = state["robot"]["finger_gap"]
            duration = self.settings.release_duration_s
            if gripper_width is not None and self.phase == "release" and (duration > 0):
                if self._release_initial_gap_m is None:
                    self._release_initial_gap_m = max(
                        0.0, min(gripper_width, state["robot"]["finger_gap"])
                    )
                progress = max(0.0, min(1.0, (now - self.phase_started_s) / duration))
                gripper_width = (
                    self._release_initial_gap_m
                    + (gripper_width - self._release_initial_gap_m) * progress
                )
        position_tolerance = (
            self.settings.placement_tolerance_m / 2
            if (self.phase == "lower" and self.settings.require_precise_placement)
            or (
                self.phase == "release"
                and self.release_when is not None
                and self.settings.follow_moving_target
            )
            else 0.003
        )
        if (
            self.phase == "lower"
            and self.settings.placement_contact_search_step_m is not None
            and cube.get("support_contact_n", {}).get(self.target_id, 0) <= 0.01
        ):
            # A 0.25 mm bias used to disappear inside a 4.5 mm target arrival
            # deadband for five seconds, then trigger one large correction.
            # Contact-search increments must reach the motion planner promptly.
            position_tolerance = min(
                position_tolerance, self.settings.placement_contact_search_step_m / 2
            )
        local_lower = (
            self.phase == "lower"
            and self.settings.placement_contact_search_joint_limit_rad is not None
        )
        local_micro = False
        if local_lower:
            pose = cartesian_target(state, target, rotation, grip).pose
            angle = _orientation_action(state["robot"]["hand_quaternion"], pose.orientation_wxyz)[1]
            local_micro = (
                _distance(pose.position_m, state["robot"]["hand_position"]) <= 0.015
                and abs(angle) <= 0.08
            )
            if local_micro:
                self._placement_local_search_started = True
            if (
                self._placement_local_search_started or self._placement_bias_consumed is not None
            ) and not local_micro:
                self.failure = "contact search left the bounded local motion region"
                return Decision(reason=self.failure, status="failed")
        command = cartesian_target(
            state,
            target,
            rotation,
            grip,
            arrival_position_tolerance_m=(
                self.settings.placement_contact_search_step_m / 2 if local_lower else None
            ),
            arrival_orientation_tolerance_rad=(
                self.settings.placement_orientation_tolerance_rad / 2 if local_lower else None
            ),
            local_joint_motion_limit_rad=(
                self.settings.placement_contact_search_joint_limit_rad if local_micro else None
            ),
            local_cartesian_path_tolerance_m=(
                self.settings.placement_contact_search_path_tolerance_m if local_micro else None
            ),
            contacts=contacts,
            held=self.item_id if grip < 0 else None,
            complete_when=(
                self._grasp_contact_arrived
                if self.phase == "descend"
                else self._lift_contact_arrived
                if self.phase == "lift" and self.settings.lift_contact_completion
                else self._withdraw_arrived
                if self.phase == "withdraw"
                else self._placement_pose_arrived
                if self.phase == "lower" and self.settings.require_precise_placement
                else None
            ),
            linear_axis=(
                "z"
                if self.phase == "recover_lift"
                or (
                    self.phase == "grasp_settle"
                    and finger[2] < self.settings.transport_height_m - 0.012
                )
                else linear_axis
            ),
            gripper_width_m=gripper_width,
            move_while_opening=(
                self.phase == "release"
                and self.release_when is not None
                and self.settings.follow_moving_target
            ),
            position_tolerance_m=position_tolerance,
            orientation_tolerance_rad=self.settings.placement_orientation_tolerance_rad / 2
            if self.phase == "lower" and self.settings.require_precise_placement
            else 0.03,
            orientation_path_tolerance_rad=path_limit if guarded else None,
            time_scale=self.settings.held_time_scale if guarded else 1.0,
            settle_error_rad=self.settings.held_settle_error_rad
            if grip < 0 and state["entities"][self.item_id].get("grasped", False)
            else None,
        )
        if (
            self.phase == "close"
            and self.settings.track_conveyor_pick
            and self.settings.conveyor_close_pursuit_s
            and 0.015 < cube_vel[1] <= 0.075
            and not getattr(self, "_rise_now", False)
        ):
            # Close while the fingertips travel with the part under the same
            # collision and motion checks as the timed descent.
            command = replace(command, linear_axis="y", linear_speed_m_s=cube_vel[1])
        if (
            self.operation == "place"
            and self.phase == "prelower"
            and self.settings.placement_prelower_linear_z
        ):
            # Check the measured TCP after the finger/held-object offsets and
            # orientation correction have been applied. An aligned finger alone
            # does not guarantee that the requested hand path is vertical.
            hand = state["robot"]["hand_position"]
            tolerance = min(0.004, self.settings.placement_tolerance_m)
            if all(abs(command.pose.position_m[i] - hand[i]) <= tolerance for i in (0, 1)):
                command = replace(command, linear_axis="z")
            else:
                # Complete lateral alignment at the current measured hand height
                # before descending. Never label a diagonal approach as linear Z.
                command = replace(
                    command,
                    pose=Pose(
                        (*command.pose.position_m[:2], hand[2]), command.pose.orientation_wxyz
                    ),
                    linear_axis=None,
                )
        if self.phase == "transfer" and self.settings.continuous_placement:
            lower = cartesian_target(
                state,
                (receiver[0], receiver[1], placement_height),
                rotation,
                grip,
            )
            via = (command.pose,)
            height = self.settings.pickup_retreat_height_m
            if height is not None and finger[2] < height - 0.015:
                dx, dy = self.settings.lift_offset_xy_m
                lift = cartesian_target(
                    state,
                    (finger[0] + dx, finger[1] + dy, height),
                    (1, 0, 0, 0),
                    grip,
                )
                via = (lift.pose, *via)
            command = replace(
                command,
                pose=lower.pose,
                waypoints=via,
                linear_axis=self.settings.descent_linear_axis,
                contacts=(*command.contacts, (self.target_id, ("held_object",))),
            )
        if self.phase == "lower" and getattr(self, "_retry_lower_without_axis", False):
            command = replace(command, linear_axis=None)
        if self.settings.track_conveyor_pick and (
            self.phase == "lift" or getattr(self, "_rise_now", False)
        ):
            # A belt brick keeps sliding in the fingers while they close. Chasing
            # that drift makes the lift diagonal, and the elbow clips the table.
            # Rise from the measured hand so the path stays vertical.
            hand = state["robot"]["hand_position"]
            if command.pose.position_m[2] > hand[2] + 0.02:
                command = replace(
                    command,
                    pose=Pose(
                        (hand[0], hand[1], command.pose.position_m[2]),
                        command.pose.orientation_wxyz,
                    ),
                    linear_axis="z",
                )
            self._rise_now = False
        return command
