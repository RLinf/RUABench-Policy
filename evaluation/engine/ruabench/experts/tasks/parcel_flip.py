"""Task-owned object-space two-arm expert; no robot/IK/physics implementation."""

from math import acos, atan2, cos, isfinite, pi, sin, sqrt

import numpy as np

from ruabench.core.types import Pose
from ruabench.task.shared.parcel_flip import label_normal, object_pose


def interpolate_pose(start, end, fraction):
    fraction = max(0.0, min(1.0, fraction))
    a, b = start.orientation_wxyz, end.orientation_wxyz
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    if dot < 0:
        b, dot = tuple(-x for x in b), -dot
    dot = max(-1.0, min(1.0, dot))
    if dot > 0.9995:
        quaternion = tuple((1 - fraction) * x + fraction * y for x, y in zip(a, b, strict=True))
    else:
        angle = acos(dot)
        quaternion = tuple(
            (sin((1 - fraction) * angle) * x + sin(fraction * angle) * y) / sin(angle)
            for x, y in zip(a, b, strict=True)
        )
    norm = sqrt(sum(value * value for value in quaternion))
    return Pose(
        tuple(
            (1 - fraction) * x + fraction * y
            for x, y in zip(start.position_m, end.position_m, strict=True)
        ),
        tuple(value / norm for value in quaternion),
    )


def pose_close(actual, target, position_tolerance, orientation_tolerance):
    distance = sqrt(
        sum((a - b) ** 2 for a, b in zip(actual.position_m, target.position_m, strict=True))
    )
    dot = abs(
        sum(a * b for a, b in zip(actual.orientation_wxyz, target.orientation_wxyz, strict=True))
    )
    return distance <= position_tolerance and 2 * acos(min(1.0, dot)) <= orientation_tolerance


class LabelUpExpert:
    """Generate draft-interface ee_abs chunks from measured task/arm feedback.

    The external dual-arm backend owns IK, joint limits, trajectory interpolation,
    group start, collision checks, failure cancellation, and physical contacts.
    Every chunk has N=T=1; progress is based on measured state, not command receipt.
    """

    def __init__(self, task, base_poses):
        self.task = task
        self.cfg = task.config.expert
        self.arm_ids = tuple(task.config.arm_ids)
        if set(base_poses) != set(self.arm_ids):
            raise ValueError("base poses must name exactly the task's two arms")
        self.base_poses = dict(base_poses)
        for pose in self.base_poses.values():
            if not isinstance(pose, Pose):
                raise TypeError("arm base transforms must be Pose values")
        for name, value in self.cfg.items():
            if name == "grasp_standoff_m":
                if not isfinite(value) or abs(value) > 0.1:
                    raise ValueError("grasp standoff must be finite and within 0.1 m")
            elif name == "approach_clearance_m":
                if not isfinite(value) or value < 0:
                    raise ValueError("approach clearance must be finite and nonnegative")
            elif (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"expert {name} must be positive and finite")
        if self.cfg.close_width_m >= self.cfg.open_width_m:
            raise ValueError("closed gripper width must be smaller than open width")
        if self.cfg.lift_height_m <= task.config.lift_clearance_m:
            raise ValueError("expert lift must clear the task's lift threshold")
        self.phase = "pending"
        self.phase_started_s = None
        self.contact_since = None
        self.loss_since = None
        self.failure = None
        self.done = False
        self.last_time = None

    def _measured(self, state):
        arms = state.get("robot_system", {}).get("arms", {})
        if not all(arm in arms for arm in self.arm_ids):
            raise RuntimeError(
                "LabelUpExpert requires the external left/right robot-system observation"
            )
        result = {}
        for arm in self.arm_ids:
            row = arms[arm]
            pose = row["tcp_pose_base"]
            measured = Pose(tuple(pose["position_m"]), tuple(pose["orientation_wxyz"]))
            width = row["gripper_width_m"]
            if (
                isinstance(width, (bool, np.bool_))
                or not isinstance(width, (int, float, np.integer, np.floating))
                or not isfinite(width)
                or width < 0
            ):
                raise ValueError("measured gripper width must be finite and nonnegative")
            result[arm] = (self.base_poses[arm].compose(measured), width)
        return result

    def _chunk(self, poses, widths):
        return {
            "arms": {
                arm: {
                    "kind": "ee_abs",
                    "values": [[[*local.position_m, *local.orientation_wxyz]]],
                    "gripper_width_m": [[[float(widths[arm])]]],
                }
                for arm in self.arm_ids
                for local in [poses[arm].relative_to(self.base_poses[arm])]
            },
            "synchronization": "shared_start",
        }

    def hold(self, state):
        measured = self._measured(state)
        return self._chunk(
            {arm: pose for arm, (pose, _) in measured.items()},
            {arm: width for arm, (_, width) in measured.items()},
        )

    def _start(self, phase, state, measured):
        self.phase, self.phase_started_s = phase, state["sim_time_s"]
        self.starts = {arm: pose for arm, (pose, _) in measured.items()}

    def _reached(self, measured, targets):
        return all(
            pose_close(
                pose,
                targets[arm],
                self.cfg.position_tolerance_m,
                self.cfg.orientation_tolerance_rad,
            )
            for arm, (pose, _) in measured.items()
        )

    def _motion(self, targets, now, duration):
        progress = min(1.0, (now - self.phase_started_s) / duration)
        smooth = progress * progress * (3 - 2 * progress)
        return {
            arm: interpolate_pose(self.starts[arm], targets[arm], smooth) for arm in self.arm_ids
        }

    def _initialize(self, state, measured):
        item = state["entities"][self.task.config.parcel_id]
        self.initial_object = object_pose(item)
        center = self.initial_object.position_m
        # Side-entry along the parcel's long axis leaves the hands at its ends
        # throughout the roll, instead of putting both palms under the parcel.
        axis = Pose((0, 0, 0), self.initial_object.orientation_wxyz).apply((1, 0, 0))
        horizontal_norm = sqrt(axis[0] ** 2 + axis[1] ** 2)
        if horizontal_norm < 0.95:
            raise ValueError("phase-one parcel long axis must be horizontal")
        axis = (axis[0] / horizontal_norm, axis[1] / horizontal_norm, 0)
        yaw = atan2(axis[1], axis[0])
        yaw_pose = Pose((0, 0, 0), (cos(yaw / 2), 0, 0, sin(yaw / 2)))
        self.grasp_targets, self.pregrasp_targets = {}, {}
        for arm, sign in zip(self.arm_ids, (-1, 1), strict=True):
            offset = sign * (item["half_size"][0] + self.cfg.grasp_standoff_m)
            side_rotation = Pose((0, 0, 0), (sqrt(0.5), 0, -sign * sqrt(0.5), 0))
            if sign > 0:
                # Parallel jaws allow a half-turn around their approach axis.
                # Keep both X5A palms upright instead of inverting the right wrist.
                side_rotation = side_rotation.compose(Pose((0, 0, 0), (0, 0, 0, 1)))
            orientation = yaw_pose.compose(side_rotation).orientation_wxyz
            position = tuple(center[i] + offset * axis[i] for i in range(3))
            self.grasp_targets[arm] = Pose(position, orientation)
            self.pregrasp_targets[arm] = Pose(
                tuple(
                    position[i]
                    + sign * self.cfg.approach_clearance_m * axis[i]
                    + (self.cfg.pregrasp_height_m if i == 2 else 0)
                    for i in range(3)
                ),
                orientation,
            )
        self._start("pregrasp", state, measured)

    def _object_targets(self, phase):
        position = self.grasp_object.position_m
        lifted = tuple(
            value + (self.cfg.lift_height_m if i == 2 else 0) for i, value in enumerate(position)
        )
        flipped = self.grasp_object.compose(Pose((0, 0, 0), (0, 1, 0, 0)))
        if phase == "lift":
            return Pose(lifted, self.grasp_object.orientation_wxyz)
        if phase == "flip":
            return Pose(lifted, flipped.orientation_wxyz)
        return Pose(self.return_position, flipped.orientation_wxyz)

    def step(self, state):
        now = state["sim_time_s"]
        if not isfinite(now) or now < 0 or (self.last_time is not None and now < self.last_time):
            raise ValueError("expert time must be finite, nonnegative and monotonic")
        self.last_time = now
        measured = self._measured(state)
        # Verify that both arms have actual contact observations even before gripping.
        self.task.contacts(state)
        if self.failure or self.done:
            return self.hold(state)
        if self.phase == "pending":
            if not self.task.needs_flip:
                self.done = True
                self.phase = "unchanged"
                return self.hold(state)
            self._initialize(state, measured)
        if now - self.phase_started_s > self.cfg.phase_timeout_s:
            self.failure = f"{self.phase}: feedback timeout"
            return self.hold(state)
        if self.phase == "lower" and self.task.supported(state):
            actual = object_pose(state["entities"][self.task.config.parcel_id])
            if pose_close(
                actual,
                self._object_targets("lower"),
                self.cfg.position_tolerance_m,
                self.cfg.orientation_tolerance_rad,
            ):
                # Once the belt has actually taken the load, loss of jaw force
                # is the expected transfer to support, not an airborne slip.
                self._start("release", state, measured)
                self.loss_since = None
        if self.phase in {"lift", "flip", "lower"}:
            if not self.task.both_grasped(state):
                if self.loss_since is None:
                    self.loss_since = now
                if now - self.loss_since > self.cfg.grasp_loss_grace_s:
                    self.failure = f"{self.phase}: two-arm grasp lost"
                # Never keep rotating the held-object path after measured contact loss.
                return self._chunk(
                    {arm: pose for arm, (pose, _) in measured.items()},
                    dict.fromkeys(self.arm_ids, self.cfg.close_width_m),
                )
            self.loss_since = None
        if self.phase in {"pregrasp", "approach"}:
            target = self.pregrasp_targets if self.phase == "pregrasp" else self.grasp_targets
            command = self._chunk(
                self._motion(target, now, self.cfg.move_duration_s),
                dict.fromkeys(self.arm_ids, self.cfg.open_width_m),
            )
            if self._reached(measured, target):
                self._start("approach" if self.phase == "pregrasp" else "close", state, measured)
            return command
        if self.phase == "close":
            command = self._chunk(
                self.grasp_targets, dict.fromkeys(self.arm_ids, self.cfg.close_width_m)
            )
            if not self.task.both_grasped(state):
                self.contact_since = None
            elif self.contact_since is None:
                self.contact_since = now
            elif now - self.contact_since >= self.cfg.close_dwell_s:
                self.grasp_object = object_pose(state["entities"][self.task.config.parcel_id])
                self.relative_grasps = {
                    arm: pose.relative_to(self.grasp_object) for arm, (pose, _) in measured.items()
                }
                extent = self.task.parcel_spec.parameters["half_size"][2]
                self.return_position = (
                    self.initial_object.position_m[0],
                    self.initial_object.position_m[1],
                    self.task.belt_top(state) + extent,
                )
                self._start("lift", state, measured)
            return command
        if self.phase in {"lift", "flip", "lower"}:
            final_object = self._object_targets(self.phase)
            duration = (
                self.cfg.flip_duration_s if self.phase == "flip" else self.cfg.move_duration_s
            )
            fraction = min(1.0, (now - self.phase_started_s) / duration)
            start_object = (
                self.grasp_object
                if self.phase == "lift"
                else self._object_targets("lift" if self.phase == "flip" else "flip")
            )
            smooth = fraction * fraction * (3 - 2 * fraction)
            if self.phase == "flip":
                # A 180-degree SLERP has an ambiguous sign. Select +local-X
                # explicitly so both wrist trajectories remain continuous.
                rotation = self.grasp_object.compose(
                    Pose((0, 0, 0), (cos(pi * smooth / 2), sin(pi * smooth / 2), 0, 0))
                )
                target_object = Pose(final_object.position_m, rotation.orientation_wxyz)
            else:
                target_object = interpolate_pose(start_object, final_object, smooth)
            targets = {
                arm: target_object.compose(relative)
                for arm, relative in self.relative_grasps.items()
            }
            command = self._chunk(targets, dict.fromkeys(self.arm_ids, self.cfg.close_width_m))
            actual = object_pose(state["entities"][self.task.config.parcel_id])
            reached = pose_close(
                actual,
                final_object,
                self.cfg.position_tolerance_m,
                self.cfg.orientation_tolerance_rad,
            )
            if self.phase == "lift":
                reached = reached and self.task.lifted(state)
            elif self.phase == "flip":
                reached = reached and label_normal(
                    state["entities"][self.task.config.parcel_id], self.task.label_normal_local
                )[2] >= cos(self.task.config.label_tolerance_rad)
            else:
                reached = reached and self.task.supported(state)
            if reached:
                self._start(
                    {"lift": "flip", "flip": "lower", "lower": "release"}[self.phase],
                    state,
                    measured,
                )
            return command
        if self.phase == "release":
            targets = {arm: pose for arm, (pose, _) in measured.items()}
            command = self._chunk(targets, dict.fromkeys(self.arm_ids, self.cfg.open_width_m))
            released = all(
                max(forces) < self.task.config.release_threshold_n
                for forces in self.task.contacts(state).values()
            )
            opened = all(width >= self.cfg.open_width_m - 0.005 for _, width in measured.values())
            if released and opened and self.task.supported(state):
                self.retreat_targets = {
                    arm: Pose(
                        tuple(
                            pose.position_m[i] + (self.cfg.approach_clearance_m if i == 2 else 0)
                            for i in range(3)
                        ),
                        pose.orientation_wxyz,
                    )
                    for arm, (pose, _) in measured.items()
                }
                self._start("retreat", state, measured)
            return command
        targets = self._motion(self.retreat_targets, now, self.cfg.move_duration_s)
        if self._reached(measured, self.retreat_targets):
            self.done, self.phase = True, "completed"
        return self._chunk(targets, dict.fromkeys(self.arm_ids, self.cfg.open_width_m))
