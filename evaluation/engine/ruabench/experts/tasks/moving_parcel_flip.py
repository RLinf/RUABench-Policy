"""Privileged-state expert for the independent moving-conveyor ARX5 task."""

from math import cos, pi, sin, sqrt

from ruabench.core.types import Pose
from ruabench.task.shared.parcel_flip import object_pose

from .parcel_flip import LabelUpExpert, interpolate_pose, pose_close


def translated(pose, delta):
    return Pose(
        tuple(a + b for a, b in zip(pose.position_m, delta, strict=True)), pose.orientation_wxyz
    )


class MovingLabelUpExpert(LabelUpExpert):
    """Guide with the left fingertips, receive with the right, then roll with regrasp.

    The left hand joins with its jaws vertical after the parcel is lifted. At
    90 degrees it can hold alone while the right hand withdraws and turns its
    empty wrist through 180 degrees. Both hands then finish the roll. The right
    hand has horizontal jaws for putting the parcel back on the running belt.
    """

    def _start(self, phase, state, measured):
        super()._start(phase, state, measured)
        self.contact_since, self.loss_since = None, None

    def _ready(self, condition, now):
        if not condition:
            self.contact_since = None
        elif self.contact_since is None:
            self.contact_since = now
        return self.contact_since is not None and now - self.contact_since >= self.cfg.close_dwell_s

    def _widths(self):
        left = self.cfg.donor_close_width_m
        right = self.cfg.close_width_m
        if self.phase in {"arrival", "approach", "push", "receiver_close", "receiver_lift"}:
            left = self.cfg.push_width_m
        if self.phase in {
            "arrival",
            "approach",
            "push",
            "right_open",
            "right_withdraw",
            "right_rotate",
            "right_return",
        }:
            right = self.cfg.open_width_m
        if self.phase in {
            "left_pregrasp",
            "left_approach",
            "left_open",
            "left_retreat",
            "lower",
            "release",
            "clear",
            "completed",
        }:
            left = self.cfg.open_width_m
        if self.phase in {"release", "clear", "completed"}:
            right = self.cfg.open_width_m
        return {"left": left, "right": right}

    def _initialize(self, state, measured):
        self.side_rotations = {
            "left": Pose((0, 0, 0), (sqrt(0.5), 0, 0, sqrt(0.5)))
            .compose(Pose((0, 0, 0), (sqrt(0.5), 0, sqrt(0.5), 0)))
            .orientation_wxyz,
            "right": Pose((0, 0, 0), (sqrt(0.5), 0, 0, sqrt(0.5)))
            .compose(Pose((0, 0, 0), (sqrt(0.5), 0, -sqrt(0.5), 0)))
            .compose(Pose((0, 0, 0), (0, 0, 0, 1)))
            .orientation_wxyz,
        }
        pitch = self.cfg.pusher_pitch_rad
        self.pusher_rotation = (cos(pitch / 2), 0, sin(pitch / 2), 0)
        self._start("arrival", state, measured)

    def _guide_pose(self, item, above=0):
        x, y, z = item["position"]
        return Pose(
            (x, y - item["half_size"][0] - self.cfg.push_face_offset_m, z + above),
            self.pusher_rotation,
        )

    def _receiver_pose(self, item, above=0):
        x, y, z = item["position"]
        return Pose(
            (x, y + item["half_size"][0] + self.cfg.grasp_standoff_m, z + above),
            self.side_rotations["right"],
        )

    def _donor_pose(self, item, outside=0):
        x, y, z = item["position"]
        side = Pose((0, 0, 0), self.side_rotations["left"]).compose(
            Pose((0, 0, 0), (sqrt(0.5), 0, 0, -sqrt(0.5)))
        )
        return Pose(
            (x, y - item["half_size"][0] - self.cfg.grasp_standoff_m - outside, z),
            side.orientation_wxyz,
        )

    def _begin_roll(self, phase, state, measured):
        self.roll_object = object_pose(state["entities"][self.task.config.parcel_id])
        self.relative_grasps = {
            arm: pose.relative_to(self.roll_object) for arm, (pose, _) in measured.items()
        }
        self._start(phase, state, measured)

    def _required_arms(self):
        if self.phase in {"roll_first", "roll_second"}:
            return ("left", "right")
        if self.phase in {
            "right_open",
            "right_withdraw",
            "right_rotate",
            "right_return",
            "right_reclose",
        }:
            return ("left",)
        if self.phase in {
            "receiver_lift",
            "left_pregrasp",
            "left_approach",
            "left_close",
            "left_open",
            "left_retreat",
            "lower",
        }:
            return ("right",)
        return ()

    def step(self, state):
        now = state["sim_time_s"]
        measured = self._measured(state)
        item = state["entities"][self.task.config.parcel_id]
        contacts = self.task.contacts(state)
        if self.failure or self.done:
            return self.hold(state)
        if self.phase == "pending":
            if not self.task.needs_flip:
                self.phase, self.done = "unchanged", True
                return self.hold(state)
            self._initialize(state, measured)
        elapsed = now - self.phase_started_s
        if elapsed > self.cfg.phase_timeout_s:
            self.failure = f"{self.phase}: feedback timeout"
            return self.hold(state)
        widths = self._widths()
        required = self._required_arms()
        if required and not all(self.task.arm_grasped(state, arm) for arm in required):
            self.loss_since = now if self.loss_since is None else self.loss_since
            if now - self.loss_since > self.cfg.grasp_loss_grace_s:
                self.failure = f"{self.phase}: measured supporting grasp lost"
            return self._chunk({arm: pose for arm, (pose, _) in measured.items()}, widths)
        self.loss_since = None

        if self.phase in {"arrival", "approach"}:
            above = self.cfg.pregrasp_height_m if self.phase == "arrival" else 0
            goals = {
                "left": self._guide_pose(item, above),
                "right": self._receiver_pose(item, above),
            }
            command = self._chunk(self._motion(goals, now, self.cfg.move_duration_s), widths)
            if self.phase == "arrival":
                if elapsed >= self.cfg.arrival_duration_s and self.task.free_motion_seen:
                    self._start("approach", state, measured)
            elif elapsed >= self.cfg.move_duration_s and (
                self._reached(measured, goals)
                or (
                    abs(measured["right"][0].position_m[2] - item["position"][2]) < 0.01
                    and abs(measured["right"][0].position_m[0] - item["position"][0]) < 0.012
                    and abs(measured["right"][0].position_m[1] - goals["right"].position_m[1])
                    < 0.02
                )
            ):
                self.push_origin = measured["left"][0]
                self.push_parcel_y = item["position"][1]
                self._start("push", state, measured)
            return command

        if self.phase in {"push", "receiver_close"}:
            guide = self._guide_pose(item)
            if self.phase == "push":
                guide = Pose(
                    (
                        guide.position_m[0],
                        self.push_origin.position_m[1] + self.cfg.push_speed_m_s * elapsed,
                        guide.position_m[2],
                    ),
                    guide.orientation_wxyz,
                )
            if self.phase == "receiver_close":
                # Maintain end-face contact while the receiving jaws close.
                guide = translated(guide, (0, 0.015, 0))
            goals = {"left": guide, "right": self._receiver_pose(item)}
            command = self._chunk(goals, widths)
            if self.phase == "push":
                if (
                    item["position"][1] - self.push_parcel_y >= self.cfg.push_distance_m
                    and self.task.push_excess_observed_m >= self.task.config.push_excess_m
                ):
                    self._start("receiver_close", state, measured)
            elif self._ready(self.task.arm_grasped(state, "right"), now):
                self.single_object = object_pose(item)
                self.receiver_relative = measured["right"][0].relative_to(self.single_object)
                self.lift_target = Pose(
                    tuple(self.task.config.manipulation_center_m),
                    self.single_object.orientation_wxyz,
                )
                self.pusher_retreat = translated(
                    measured["left"][0], (-0.025, -0.05, self.cfg.lift_height_m)
                )
                self._start("receiver_lift", state, measured)
            return command

        if self.phase == "receiver_lift":
            s = min(1, elapsed / self.cfg.move_duration_s)
            target_object = interpolate_pose(
                self.single_object, self.lift_target, s * s * (3 - 2 * s)
            )
            goals = {
                "left": interpolate_pose(
                    self.starts["left"], self.pusher_retreat, min(1, elapsed / 0.65)
                ),
                "right": target_object.compose(self.receiver_relative),
            }
            command = self._chunk(goals, widths)
            if pose_close(
                object_pose(item),
                self.lift_target,
                self.cfg.position_tolerance_m,
                self.cfg.orientation_tolerance_rad,
            ) and self.task.lifted(state):
                self.receiver_hold = measured["right"][0]
                self._start("left_pregrasp", state, measured)
            return command

        if self.phase in {"left_pregrasp", "left_approach", "left_close"}:
            outside = self.cfg.approach_clearance_m if self.phase == "left_pregrasp" else 0
            goals = {"left": self._donor_pose(item, outside), "right": self.receiver_hold}
            command = self._chunk(self._motion(goals, now, self.cfg.move_duration_s), widths)
            if self.phase == "left_close":
                if self._ready(self.task.both_grasped(state), now):
                    self._begin_roll("roll_first", state, measured)
            elif self._reached(measured, goals):
                self._start(
                    "left_approach" if self.phase == "left_pregrasp" else "left_close",
                    state,
                    measured,
                )
            return command

        if self.phase in {"roll_first", "roll_second"}:
            s = min(1, elapsed / self.cfg.flip_duration_s)
            angle = pi / 2 * s * s * (3 - 2 * s)
            target = self.roll_object.compose(
                Pose((0, 0, 0), (cos(angle / 2), sin(angle / 2), 0, 0))
            )
            final = self.roll_object.compose(Pose((0, 0, 0), (sqrt(0.5), sqrt(0.5), 0, 0)))
            command = self._chunk(
                {arm: target.compose(relative) for arm, relative in self.relative_grasps.items()},
                widths,
            )
            if s >= 1 and pose_close(
                object_pose(item),
                final,
                self.cfg.position_tolerance_m,
                self.cfg.orientation_tolerance_rad,
            ):
                self.hold_poses = {arm: pose for arm, (pose, _) in measured.items()}
                if self.phase == "roll_first":
                    self.receiver_regrasp_relative = (
                        measured["right"][0]
                        .relative_to(object_pose(item))
                        .compose(Pose((0, 0, 0), (0, 0, 0, 1)))
                    )
                    self._start("right_open", state, measured)
                else:
                    self._start("left_open", state, measured)
            return command

        if self.phase in {"right_open", "left_open"}:
            arm = "right" if self.phase == "right_open" else "left"
            command = self._chunk(self.hold_poses, widths)
            if (
                measured[arm][1] >= self.cfg.open_width_m - 0.003
                and max(contacts[arm]) < self.task.config.release_threshold_n
            ):
                if arm == "right":
                    self.withdrawn_receiver = measured[arm][0].compose(
                        Pose((0, 0, -self.cfg.approach_clearance_m))
                    )
                    self._start("right_withdraw", state, measured)
                else:
                    withdrawn = measured[arm][0].compose(
                        Pose((0, 0, -self.cfg.approach_clearance_m))
                    )
                    self.donor_retreat = translated(withdrawn, (0, 0, 0.035))
                    self.donor_park = translated(self.donor_retreat, (-0.07, 0.0, 0.09))
                    self._start("left_retreat", state, measured)
            return command

        if self.phase == "right_withdraw":
            goals = {"left": self.hold_poses["left"], "right": self.withdrawn_receiver}
            command = self._chunk(self._motion(goals, now, 0.7), widths)
            if self._reached(measured, goals):
                self._start("right_rotate", state, measured)
            return command

        if self.phase == "right_rotate":
            s = min(1, elapsed / self.cfg.regrasp_duration_s)
            angle = pi * s * s * (3 - 2 * s)
            right = self.starts["right"].compose(
                Pose((0, 0, 0), (cos(angle / 2), 0, 0, sin(angle / 2)))
            )
            goals = {"left": self.hold_poses["left"], "right": right}
            command = self._chunk(goals, widths)
            if s >= 1 and self._reached(measured, goals):
                self._start("right_return", state, measured)
            return command

        if self.phase in {"right_return", "right_reclose"}:
            goals = {
                "left": self.hold_poses["left"],
                "right": object_pose(item).compose(self.receiver_regrasp_relative),
            }
            command = self._chunk(self._motion(goals, now, self.cfg.move_duration_s), widths)
            if self.phase == "right_return" and self._reached(measured, goals):
                self._start("right_reclose", state, measured)
            elif self.phase == "right_reclose" and self._ready(self.task.both_grasped(state), now):
                self._begin_roll("roll_second", state, measured)
            return command

        if self.phase == "left_retreat":
            goals = {"left": self.donor_retreat, "right": self.hold_poses["right"]}
            command = self._chunk(self._motion(goals, now, 0.7), widths)
            if self._reached(measured, goals):
                self.lower_object = object_pose(item)
                self.receiver_relative = measured["right"][0].relative_to(self.lower_object)
                self._start("lower", state, measured)
            return command

        if self.phase == "lower":
            s = min(1, elapsed / self.cfg.move_duration_s)
            smooth = s * s * (3 - 2 * s)
            x, y, z = self.lower_object.position_m
            floor = self.task.belt_top(state) + item["half_size"][2]
            target = Pose(
                (x, y + self.task.config.belt_speed_m_s * elapsed, z + (floor - z) * smooth),
                self.lower_object.orientation_wxyz,
            )
            goals = {"left": self.donor_retreat, "right": target.compose(self.receiver_relative)}
            command = self._chunk(goals, widths)
            if s >= 1 and self.task.supported(state):
                self.release_object = object_pose(item)
                self.receiver_relative = measured["right"][0].relative_to(self.release_object)
                self._start("release", state, measured)
            return command

        if self.phase == "release":
            target = translated(
                self.release_object, (0, self.task.config.belt_speed_m_s * elapsed, 0)
            )
            goals = {
                "left": getattr(self, "donor_park", self.donor_retreat),
                "right": target.compose(self.receiver_relative),
            }
            command = self._chunk(goals, widths)
            if (
                measured["right"][1] >= self.cfg.open_width_m - 0.003
                and max(contacts["right"]) < self.task.config.release_threshold_n
            ):
                self._start("clear", state, measured)
            return command

        if self.phase == "clear":
            right = translated(
                self.starts["right"],
                (0, self.task.config.belt_speed_m_s * elapsed, self.cfg.pregrasp_height_m),
            )
            goals = {"left": self.donor_retreat, "right": right}
            command = self._chunk(self._motion(goals, now, self.cfg.move_duration_s), widths)
            if self._reached(measured, goals):
                self.phase, self.done = "completed", True
            return command
        return self.hold(state)
