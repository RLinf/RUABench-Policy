"""Phase handlers for the shared manipulation expert."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import cos, pi, sqrt
from typing import Any

from ruabench.core.types import MotionFeedback, Pose
from ruabench.experts.decision import Decision
from ruabench.experts.geometry import CartesianTarget


@dataclass(frozen=True)
class PhaseInputs:
    """Measured and predicted geometry shared by the phase handlers."""

    state: Mapping[str, Any]
    feedback: MotionFeedback
    now: float
    cube: Mapping[str, Any]
    cube_pos: tuple[float, ...]
    cube_vel: Sequence[float]
    grasp: tuple[float, ...]
    finger: tuple[float, ...]
    multi_arm: bool
    destination: Mapping[str, Any]
    receiver: tuple[float, ...]
    receiver_floor: float
    receiver_velocity: Sequence[float]
    prediction: tuple[float, ...]
    placement_height: float
    placement_horizon: float
    placement_angle: float
    rotated_grasp_offset: tuple[float, ...] | None
    rotation_step: float
    rotation: Sequence[float]
    rotation_error: float
    # Resolve geometry hooks from manipulation on each advance.
    distance: Callable[..., float]
    orientation_action: Callable[..., tuple[Sequence[float], float]]
    cartesian_target: Callable[..., CartesianTarget]


@dataclass(frozen=True)
class PhaseTarget:
    """Target and grip emitted before phase-dependent command options are applied."""

    position: Sequence[float]
    rotation: Sequence[float]
    grip: float = 1.0


def waypoint(self, inputs):
    finger = inputs.finger
    now = inputs.now
    rotation_error = inputs.rotation_error
    rotation = inputs.rotation
    target = self.settings.pre_grasp_waypoints_m[self.waypoint_index]
    if inputs.distance(finger, target) < 0.025 and rotation_error < 0.15:
        self.waypoint_index += 1
        if self.waypoint_index == len(self.settings.pre_grasp_waypoints_m):
            self._phase("approach", now)
    return PhaseTarget(target, rotation)


def approach(self, inputs):
    cube_pos = inputs.cube_pos
    cube = inputs.cube
    feedback = inputs.feedback
    finger = inputs.finger
    grasp = inputs.grasp
    now = inputs.now
    prediction = inputs.prediction
    rotation_error = inputs.rotation_error
    state = inputs.state
    rotation = inputs.rotation
    target = (
        prediction[0] + self.settings.approach_offset_xy_m[0],
        prediction[1] + self.settings.approach_offset_xy_m[1],
        (grasp[2] if "grasp_position" in cube else cube_pos[2])
        + self.settings.approach_clearance_m,
    )
    if self.settings.continuous_pickup:
        width = self.settings.pre_grasp_width_m
        if width is None:
            width = state["robot"]["gripper_max_width_m"]
        if state["robot"]["finger_gap"] + 0.001 < width:
            # Opening the fingers is a gripper command. Do not stamp
            # the approach phase or consume the prior arm's arrival.
            return Decision("submit", gripper_width_m=width)
        if (
            feedback.arrived
            and self._pickup_route_predecessor is not None
            and feedback.command_id != self._pickup_route_predecessor
        ):
            if (
                inputs.distance(finger, grasp) < (self.settings.grasp_tolerance_m or 0.018)
                and rotation_error < 0.15
            ):
                self.grasp_position = tuple(grasp)
                self._phase("close", now)
            else:
                self._phase("descend", now)
            return None
        before = self.approach_route(state) if self.approach_route else []
        route = [
            *before,
            *((p, None) for p in self.settings.pre_grasp_waypoints_m),
            (target, None),
        ]
        landing = inputs.cartesian_target(
            state,
            (prediction[0], prediction[1], grasp[2]),
            rotation,
            1.0,
            contacts=(
                *self.contacts,
                (self.item_id, tuple(state["robot"]["finger_links"])),
            ),
            gripper_width_m=width,
            linear_axis=self.settings.descent_linear_axis,
        )
        self._pickup_route_predecessor = feedback.command_id
        return replace(
            landing,
            require_motion=True,
            waypoints=tuple(
                inputs.cartesian_target(
                    state,
                    point,
                    inputs.orientation_action(state["robot"]["hand_quaternion"], q)[0]
                    if q is not None
                    else rotation,
                    1.0,
                ).pose
                for point, q in route
            ),
        )
    if (
        inputs.distance(finger, target) < (self.settings.approach_tolerance_m or 0.025)
        or (
            feedback.arrived
            and sqrt(sum(((finger[i] - grasp[i]) ** 2 for i in (0, 1))))
            < (self.settings.approach_tolerance_m or 0.06)
        )
    ) and rotation_error < 0.15:
        self._phase("descend", now)
    return PhaseTarget(target, rotation)


def descend(self, inputs):
    cube = inputs.cube
    cube_pos = inputs.cube_pos
    feedback = inputs.feedback
    finger = inputs.finger
    grasp = inputs.grasp
    multi_arm = inputs.multi_arm
    now = inputs.now
    prediction = inputs.prediction
    rotation = inputs.rotation
    offset = self.settings.descent_offset_xy_m
    if offset is None:
        offset = self.settings.approach_offset_xy_m if multi_arm else (0.0, 0.0)
    target = (
        prediction[0] + offset[0],
        prediction[1] + offset[1],
        grasp[2],
    )
    tolerance = self.settings.grasp_tolerance_m
    if inputs.distance(finger, target) < (tolerance or 0.018) or (
        (feedback.arrived or feedback.contact_arrived)
        and inputs.distance(finger, grasp) < (tolerance or 0.025)
    ):
        self.grasp_position = tuple(grasp) if "grasp_position" in cube else cube_pos
        self._phase("close", now)
    elif feedback.arrived and self.settings.grasp_settle_s:
        if self._grasp_settle_command != feedback.command_id:
            self._grasp_settle_command = feedback.command_id
            self._grasp_settle_started_s = now
        if now - self._grasp_settle_started_s < self.settings.grasp_settle_s:
            return Decision()
    limit = self.settings.grasp_position_bias_limit_m
    if (
        self.phase == "descend"
        and feedback.arrived
        and limit > 0
        and feedback.command_id != self._grasp_position_bias_command
    ):
        self._grasp_position_bias = tuple(
            max(
                -limit,
                min(limit, self._grasp_position_bias[i] + 0.5 * (grasp[i] - finger[i])),
            )
            for i in range(3)
        )
        self._grasp_position_bias_command = feedback.command_id
    target = tuple(target[i] + self._grasp_position_bias[i] for i in range(3))
    return PhaseTarget(target, rotation)


def close(self, inputs):
    cube = inputs.cube
    cube_vel = inputs.cube_vel
    finger = inputs.finger
    grasp = inputs.grasp
    now = inputs.now
    state = inputs.state
    # Keep the jaw centered on a belt brick. A frozen hand pinches one
    # face, the brick squirts out, and the lift comes up empty.
    target = finger
    if self.settings.track_conveyor_pick:
        conveyor_velocity = min(0.075, max(0.0, cube_vel[1]))
        pursuit = self.settings.conveyor_close_pursuit_s
        if pursuit and conveyor_velocity > 0.015:
            target = (finger[0], finger[1] + pursuit * conveyor_velocity, finger[2])
        else:
            lead = self.settings.conveyor_close_lead_s * conveyor_velocity
            target = (finger[0], grasp[1] + lead, finger[2])
    rotation = (1, 0, 0, 0)
    grip = -1.0
    force = cube.get("contact_force_n") or {}
    held = (
        min(force.get("left_finger_n", 0), force.get("right_finger_n", 0))
        > self.settings.minimum_grasp_force_n
    )
    if (
        not held
        and self.settings.close_timeout_s
        and now - self.phase_started_s >= self.settings.close_timeout_s
    ):
        if self.retry_grasp is not None and self.retry_grasp(state, "empty grasp"):
            if self.settings.track_conveyor_pick:
                self._start_empty_pick_retreat(state)
            else:
                self._empty_grasp_retry_active = True
                self._phase("approach", now)
                self.command_phase = self.complete_when = None
                self.next_decision_s = now
            return Decision("cancel", reason="empty_grasp_retry")
        self.failure = "empty grasp: bounded recovery exhausted"
        return Decision(reason=self.failure, status="failed")
    squeezed = held and (
        not self.settings.track_conveyor_pick
        or min(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 2.0
    )
    if self.settings.track_conveyor_pick:
        if not squeezed:
            self._pinch_contact_since_s = None
        elif self._pinch_contact_since_s is None:
            self._pinch_contact_since_s = now
        squeezed = (
            self._pinch_contact_since_s is not None and now - self._pinch_contact_since_s >= 0.06
        )
    if (
        self.settings.lift_after_grasp
        and now - self.phase_started_s >= self.settings.close_duration_s
        and squeezed
        and (self.before_lift is None or self.before_lift(state))
    ):
        if (
            self.settings.track_conveyor_pick
            and finger[2] < self.settings.transport_height_m - 0.02
        ):
            target = (finger[0], finger[1], self.settings.transport_height_m)
            self._rise_now = True
            if self.settings.conveyor_lift_after_pinch:
                # A measured pinch starts the lift, so its duration does
                # not count against the earlier jaw-closing deadline.
                self.grasp_position = finger
                self._phase("lift", now)
        else:
            self.grasp_position = finger
            self._phase("lift", now)
    return PhaseTarget(target, rotation, grip)


def lift(self, inputs):
    cube_pos = inputs.cube_pos
    finger = inputs.finger
    now = inputs.now
    receiver = inputs.receiver
    rotation = inputs.rotation
    grip = -1.0
    anchor = self.grasp_position or cube_pos
    lift_offset = self.settings.lift_offset_xy_m
    target = (
        anchor[0] + lift_offset[0],
        anchor[1] + lift_offset[1],
        self.settings.transport_height_m,
    )
    bounds = self.settings.delivery_bounds_xy_m
    reachable = bounds is None or (
        bounds[0] <= receiver[0] <= bounds[1] and bounds[2] <= receiver[1] <= bounds[3]
    )
    if (
        reachable
        and cube_pos[2] > self.settings.lifted_height_m
        and (inputs.distance(finger, target) < 0.045)
    ):
        self._phase("grasp_settle" if self.settings.grasp_stable_dwell_s else "transfer", now)
    return PhaseTarget(target, rotation, grip)


def grasp_settle(self, inputs):
    cube = inputs.cube
    cube_pos = inputs.cube_pos
    finger = inputs.finger
    now = inputs.now
    state = inputs.state
    rotation = inputs.rotation
    grip = -1.0
    target = finger
    if self.settings.recovery_rotation_budget_rad is None:
        rotation = (1, 0, 0, 0)
    relative = self._relative_grasp(state)
    offset = (
        Pose(tuple(state["robot"]["hand_position"]), tuple(state["robot"]["hand_quaternion"]))
        .inverse()
        .apply(cube_pos)
    )
    forces = cube.get("contact_force_n") or {}
    stable = (
        self._measured_hold(state, self.settings.minimum_grasp_force_n)
        and (
            not self.settings.grasp_stability_requires_upright
            or cube["rotation"][2][2] > cos(pi / 9)
        )
        and (
            self.settings.recovery_rotation_budget_rad is None
            or finger[2] >= self.settings.transport_height_m - 0.012
        )
    )
    if not stable:
        self._grasp_stable_since = None
    elif (
        self._grasp_stable_since is None
        or self._relative_change(relative, self._grasp_stable_relative) > pi / 60
        or inputs.distance(offset, self._grasp_stable_offset) > 0.0015
    ):
        self._grasp_stable_since = now
        self._grasp_stable_relative, self._grasp_stable_offset = relative, offset
    elif now - self._grasp_stable_since >= self.settings.grasp_stable_dwell_s:
        self._phase("transfer", now)
    recovering = self.settings.recovery_rotation_budget_rad is not None
    if now - self.phase_started_s > (10 if recovering else 3) and self.phase == "grasp_settle":
        self.failure = "lifted grasp did not become stable"
    if not recovering or self.phase != "grasp_settle" or self.failure:
        return Decision(reason="grasp_stability_check")
    if (
        min(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0))
        <= self.settings.minimum_grasp_force_n
    ):
        return Decision(reason="grasp_stability_check")
    if finger[2] < self.settings.transport_height_m - 0.012:
        target = (*finger[:2], self.settings.transport_height_m)
        rotation = (1, 0, 0, 0)
    elif cube["rotation"][2][2] >= cos(pi / 9):
        return Decision(reason="grasp_stability_check")
    return PhaseTarget(target, rotation, grip)


def transfer(self, inputs):
    cube_pos = inputs.cube_pos
    destination = inputs.destination
    feedback = inputs.feedback
    finger = inputs.finger
    now = inputs.now
    placement_angle = inputs.placement_angle
    placement_height = inputs.placement_height
    receiver = inputs.receiver
    rotated_grasp_offset = inputs.rotated_grasp_offset
    rotation_step = inputs.rotation_step
    rotation = inputs.rotation
    grip = -1.0
    target = (receiver[0], receiver[1], self.settings.transport_height_m)
    if self.settings.continuous_placement:
        if feedback.arrived:
            self._phase("lower", now)
            return None
    elif (
        self.settings.placement_entry_clearance_m is not None
        or self.settings.transfer_alignment_tolerance_m is not None
        or self.settings.require_upright_placement
    ):
        alignment = self.settings.transfer_alignment_tolerance_m
        aligned = alignment is None or all(abs(finger[i] - target[i]) < alignment for i in (0, 1))
        if (
            aligned
            and (inputs.distance(finger, target) < 0.035 or feedback.arrived)
            and abs(placement_angle) < self.settings.support_tilt_tolerance_rad
        ):
            self._phase(
                "prelower" if self.settings.placement_entry_clearance_m is not None else "lower",
                now,
            )
    else:
        staged_transport = bool(rotation_step and placement_angle > rotation_step)
        if staged_transport:
            desired_root = (
                receiver[0] - rotated_grasp_offset[0],
                receiver[1] - rotated_grasp_offset[1],
                self.settings.transport_height_m - rotated_grasp_offset[2],
            )
            delta = tuple(desired_root[i] - cube_pos[i] for i in range(3))
            distance = sqrt(sum(v * v for v in delta))
            fraction = (
                min(1.0, self.settings.placement_translation_step_m / distance) if distance else 0.0
            )
            target = tuple(
                cube_pos[i] + fraction * delta[i] + rotated_grasp_offset[i] for i in range(3)
            )
        entry = destination.get("placement_approach_offset_xy_m")
        if staged_transport:
            pass
        elif entry is not None and not self._placement_entry_reached:
            target = (target[0] + entry[0], target[1] + entry[1], target[2])
            if inputs.distance(finger, target) < 0.025 and abs(placement_angle) < 0.09:
                self._placement_entry_reached = True
        elif (
            inputs.distance(finger, target) < 0.035 or (entry is None and feedback.arrived)
        ) and abs(placement_angle) < 0.09:
            self._phase("lower", now)
            target = (receiver[0], receiver[1], placement_height)
    return PhaseTarget(target, rotation, grip)


def prelower(self, inputs):
    feedback = inputs.feedback
    finger = inputs.finger
    now = inputs.now
    placement_angle = inputs.placement_angle
    placement_height = inputs.placement_height
    receiver = inputs.receiver
    rotation = inputs.rotation
    grip = -1.0
    target = (
        receiver[0],
        receiver[1],
        placement_height + self.settings.placement_entry_clearance_m,
    )
    aligned = all(
        abs(finger[i] - target[i]) < min(0.004, self.settings.placement_tolerance_m) for i in (0, 1)
    )
    if (
        aligned
        and abs(finger[2] - target[2]) < 0.01
        and abs(placement_angle) < self.settings.support_tilt_tolerance_rad
    ):
        self._phase("lower", now)
        target = (receiver[0], receiver[1], placement_height)
    elif self.settings.placement_prelower_bias_limit_m:
        # Compensate measured loaded tracking error only after an actual
        # completed command. Readiness above remains geometric and never
        # includes this command bias; the planner checks the biased pose.
        if (
            getattr(self, "command_phase", None) == "prelower"
            and feedback.arrived
            and feedback.command_id != self._prelower_bias_command
        ):
            limit = self.settings.placement_prelower_bias_limit_m
            self._prelower_bias = tuple(
                max(
                    -limit,
                    min(limit, self._prelower_bias[i] + 0.5 * (target[i] - finger[i])),
                )
                for i in range(3)
            )
            self._prelower_bias_command = feedback.command_id
        target = tuple(target[i] + self._prelower_bias[i] for i in range(3))
    return PhaseTarget(target, rotation, grip)


def recover_lift(self, inputs):
    finger = inputs.finger
    now = inputs.now
    rotation = inputs.rotation
    grip = -1.0
    target = self._recovery_target
    if inputs.distance(finger, target) < 0.012:
        self._phase("recover_orient", now)
    return PhaseTarget(target, rotation, grip)


def recover_orient(self, inputs):
    finger = inputs.finger
    placement_angle = inputs.placement_angle
    rotation = inputs.rotation
    grip = -1.0
    target = self._recovery_target
    if (
        abs(placement_angle) <= self.settings.upright_deadband_rad
        and inputs.distance(finger, target) < 0.012
    ):
        return Decision(reason="placement_recovery_settling")
    return PhaseTarget(target, rotation, grip)


def lower(self, inputs):
    cube = inputs.cube
    cube_pos = inputs.cube_pos
    destination = inputs.destination
    feedback = inputs.feedback
    finger = inputs.finger
    multi_arm = inputs.multi_arm
    now = inputs.now
    placement_angle = inputs.placement_angle
    placement_height = inputs.placement_height
    receiver = inputs.receiver
    receiver_floor = inputs.receiver_floor
    state = inputs.state
    rotation = inputs.rotation
    grip = -1.0
    target = (receiver[0], receiver[1], placement_height)
    if self.settings.require_precise_placement:
        local_search = self.settings.placement_contact_search_joint_limit_rad is not None
        ready_for_bias = feedback.arrived and (
            feedback.command_id != self._placement_bias_command
            or self._placement_bias_updated_s is None
            or now - self._placement_bias_updated_s >= 0.25
        )
        if local_search:
            # Consume each bias target only after real TCP arrival. This
            # also works at lower entry when a reached target needs no
            # new EE command; a stale succeeded command cannot advance
            # an untracked target every 0.25 s.
            current_target = tuple(target[i] + self._placement_bias[i] for i in range(3))
            pose = inputs.cartesian_target(state, current_target, rotation, grip).pose
            angle = inputs.orientation_action(
                state["robot"]["hand_quaternion"], pose.orientation_wxyz
            )[1]
            ready_for_bias = (
                self._placement_bias != self._placement_bias_consumed
                and inputs.distance(pose.position_m, state["robot"]["hand_position"])
                <= self.settings.placement_contact_search_step_m / 2
                and abs(angle) <= self.settings.placement_orientation_tolerance_rad / 2
            )
        if ready_for_bias:
            consumed_bias = self._placement_bias
            if (
                local_search
                and self.settings.release_on_support
                and cube.get("support_contact_n", {}).get(self.target_id, 0) <= 0.01
                and self._placement_bias[2] <= -0.01
            ):
                self.failure = "bounded placement contact search exhausted without support"
                return Decision(reason=self.failure, status="failed")
            desired = (
                *destination["position"][:2],
                receiver_floor
                + self.settings.placement_root_height_m
                + self.settings.placement_clearance_m,
            )
            error = tuple(desired[i] - cube_pos[i] for i in range(3))
            if sqrt(sum(v * v for v in error)) > self.settings.placement_tolerance_m:
                self._placement_bias = tuple(
                    max(-0.01, min(0.01, self._placement_bias[i] + 0.5 * error[i]))
                    for i in range(3)
                )
            if (
                self.settings.release_on_support
                and cube.get("support_contact_n", {}).get(self.target_id, 0) <= 0.01
            ):
                self._placement_bias = (
                    *self._placement_bias[:2],
                    max(
                        -0.01,
                        self._placement_bias[2]
                        - (self.settings.placement_contact_search_step_m or 0.00025),
                    ),
                )
            self._placement_bias_command = feedback.command_id
            self._placement_bias_updated_s = now
            self._placement_bias_consumed = consumed_bias
        target = tuple(target[i] + self._placement_bias[i] for i in range(3))
    tolerance = self.settings.placement_contact_tolerance_m
    contact_ready = (
        tolerance is not None
        and sum(
            cube.get("support_contact_n", {}).get(n, 0)
            for n in (
                self.settings.placement_support_ids
                or (self.settings.placement_support_id or self.target_id,)
            )
        )
        > 0.01
        and all(
            abs(target[i] - finger[i])
            < (self.settings.placement_tolerance_m if self.settings.stop_on_support else 0.012)
            for i in (0, 1)
        )
        and (-self.settings.placement_contact_overshoot_m <= finger[2] - target[2] < tolerance)
    )
    ready = (
        (
            contact_ready
            or (
                self.settings.stop_on_support
                and feedback.matches_phase
                and feedback.contact_arrived
            )
        )
        if self.settings.release_on_support
        else (
            inputs.distance(finger, target) < self.settings.placement_tolerance_m
            or contact_ready
            or feedback.arrived
        )
    )
    if self.settings.require_precise_placement:
        ready = self._placement_pose_arrived(state)
        if self.settings.release_on_support:
            contact = cube.get("support_contact_n", {})
            if multi_arm:
                supports = self.settings.placement_support_ids or (
                    self.settings.placement_support_id or self.target_id,
                )
                ready = ready and sum(contact.get(part, 0.0) for part in supports) > 0.01
            else:
                ready = ready and contact.get(self.target_id, 0.0) > 0.01
        if (
            not ready
            and not self.settings.follow_moving_target
            and feedback.arrived
            and self._placement_ready_since is not None
            and (
                not self.settings.release_on_support
                or cube.get("support_contact_n", {}).get(self.target_id, 0) > 0.01
            )
        ):
            # Hold the reached pose while the original stability gate runs.
            return Decision()
    placement_limit = (
        self.settings.placement_orientation_tolerance_rad
        if self.settings.require_precise_placement
        else self.settings.support_tilt_tolerance_rad
    )
    if ready and (self.release_when is not None or abs(placement_angle) < placement_limit):
        self._release_orientation = tuple(state["robot"]["hand_quaternion"])
        self._phase("release", now)
    return PhaseTarget(target, rotation, grip)


def withdraw(self, inputs):
    now = inputs.now
    state = inputs.state
    target = self.retract_target
    rotation, _ = inputs.orientation_action(
        state["robot"]["hand_quaternion"], self.retract_orientation
    )
    if self._withdraw_arrived(state):
        self._phase("retreat", now)
    return PhaseTarget(target, rotation)


def release_or_retreat(self, inputs):
    cube = inputs.cube
    destination = inputs.destination
    finger = inputs.finger
    now = inputs.now
    placement_height = inputs.placement_height
    placement_horizon = inputs.placement_horizon
    receiver = inputs.receiver
    receiver_velocity = inputs.receiver_velocity
    state = inputs.state
    rotation = inputs.rotation
    offset = destination.get("retreat_offset_xy_m", self.settings.retreat_offset_xy_m)
    planned_release = self.phase == "release"
    if self.phase == "release" and (self.settings.hold_release_pose or planned_release):
        target = finger
        if self.release_when is not None and self.settings.follow_moving_target:
            if self._release_follow_reference is None:
                self._release_follow_reference = (finger, tuple(destination["position"]))
            start, receiver_start = self._release_follow_reference
            target = tuple(
                start[k]
                + destination["position"][k]
                - receiver_start[k]
                + placement_horizon * receiver_velocity[k]
                for k in range(3)
            )
        rotation = (1, 0, 0, 0)
    elif self.phase == "release" and any(offset):
        target = (receiver[0], receiver[1], placement_height)
    else:
        origin = (
            self.retract_target
            if (
                self.settings.release_retract_m
                or self.settings.world_release_retract_offset_m is not None
            )
            else receiver
        )
        target = (
            origin[0] + offset[0],
            origin[1] + offset[1],
            self.settings.retreat_height_m,
        )
    if self.phase == "retreat" and self.settings.retreat_keep_orientation:
        rotation = (1, 0, 0, 0)
    released = True
    if planned_release:
        force = cube.get("contact_force_n") or {}
        release_gap = (
            0.075
            if self.settings.release_width_m is None
            else self.settings.release_width_m - 0.001
        )
        fingers_clear = max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) <= 0.1
        supported_withdrawal = (
            self.settings.withdraw_on_support
            and (
                self.settings.release_retract_m > 0
                or self.settings.world_release_retract_offset_m is not None
            )
            and sum(
                cube.get("support_contact_n", {}).get(n, 0)
                for n in (
                    self.settings.placement_support_ids
                    or (self.settings.placement_support_id or self.target_id,)
                )
            )
            > self.settings.withdraw_support_force_n
        )
        released = (
            state["robot"].get("finger_gap", 0) >= release_gap
            and (fingers_clear or supported_withdrawal)
        ) or (fingers_clear and supported_withdrawal)
    if (
        self.phase == "release"
        and now - self.phase_started_s > self.settings.release_duration_s
        and released
    ):
        if (
            self.settings.release_retract_m
            or self.settings.world_release_retract_offset_m is not None
        ):
            self.retract_orientation = tuple(state["robot"]["hand_quaternion"])
            offset = self.settings.world_release_retract_offset_m
            if offset is None:
                offset = (
                    (0, 0, self.settings.release_retract_m)
                    if self.settings.release_retract_world_z
                    else Pose((0, 0, 0), self.retract_orientation).apply(
                        (0, 0, -self.settings.release_retract_m)
                    )
                )
            self.retract_target = tuple(finger[i] + offset[i] for i in range(3))
            self._phase("withdraw", now)
        else:
            self._phase("retreat", now)
    return PhaseTarget(target, rotation)


PHASE_HANDLERS = {
    "waypoint": waypoint,
    "approach": approach,
    "descend": descend,
    "close": close,
    "lift": lift,
    "grasp_settle": grasp_settle,
    "transfer": transfer,
    "prelower": prelower,
    "recover_lift": recover_lift,
    "recover_orient": recover_orient,
    "lower": lower,
    "withdraw": withdraw,
}


def advance_phase(skill, inputs):
    return PHASE_HANDLERS.get(skill.phase, release_or_retreat)(skill, inputs)
