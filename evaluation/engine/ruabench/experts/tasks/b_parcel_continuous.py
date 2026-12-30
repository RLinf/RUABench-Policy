"""One uninterrupted donor-arm half-turn, with the other arm preparing placement."""

from math import cos, pi, sin, sqrt

from ruabench.core.types import Pose
from ruabench.task.shared.parcel_flip import label_normal, object_pose

from .b_parcel_handover import ParcelHandoverExpert
from .moving_parcel_flip import translated
from .parcel_flip import interpolate_pose, pose_close


class ContinuousParcelFlipExpert(ParcelHandoverExpert):
    _own_phases = frozenset(
        {
            "full_turn_open",
            "full_turn_withdraw",
            "full_turn",
            "side_approach",
            "side_close",
            "left_retreat",
            "side_setdown",
            "side_withdraw",
            "side_clear",
        }
    )

    def _initialize(self, state, measured):
        super()._initialize(state, measured)
        self.upright = Pose((0, 0, 0), tuple(self.task.config.initial_orientation_wxyz)).compose(
            Pose((0, 0, 0), (0, 1, 0, 0))
        )
        self.side_rotation = (
            Pose((0, 0, 0), (sqrt(0.5), 0, 0, sqrt(0.5)))
            .compose(Pose((0, 0, 0), (sqrt(0.5), 0, -sqrt(0.5), 0)))
            .compose(Pose((0, 0, 0), (0, 0, 0, 1)))
            .orientation_wxyz
        )
        self.side_in_object = Pose((0, 0.025, 0), self.side_rotation).relative_to(self.upright)

    def _start(self, phase, state, measured):
        if phase == "roll_first":
            phase = "full_turn_open"
            self.hold_poses = {arm: pose for arm, (pose, _) in measured.items()}
        elif phase == "clear":
            phase = "side_withdraw"
            hand = measured["right"][0]
            yaw = pi / 12
            rotation = Pose((0, 0, 0), (cos(yaw / 2), 0, 0, sin(yaw / 2))).compose(hand)
            self.right_exit = Pose(
                (hand.position_m[0], hand.position_m[1] + 0.10, hand.position_m[2]),
                rotation.orientation_wxyz,
            )
        super()._start(phase, state, measured)

    def _widths(self):
        widths = super()._widths()
        if self.phase in self._own_phases:
            widths = {"left": self.cfg.donor_close_width_m, "right": self.cfg.open_width_m}
            if self.phase in {"side_close", "left_retreat", "side_setdown"}:
                widths["right"] = self.cfg.close_width_m
            if self.phase in {"left_retreat", "side_setdown"}:
                widths["left"] = self.cfg.open_width_m
            if self.phase in {"side_withdraw", "side_clear"}:
                widths = dict.fromkeys(("left", "right"), self.cfg.open_width_m)
        return widths

    def _required_arms(self):
        if self.phase in self._own_phases:
            if self.phase in {"side_withdraw", "side_clear"}:
                return ()
            return ("right",) if self.phase in {"left_retreat", "side_setdown"} else ("left",)
        return super()._required_arms()

    def step(self, state):
        if self.phase not in self._own_phases:
            return super().step(state)
        measured = self._measured(state)
        if self.failure or self.done:
            return self.hold(state)
        now = state["sim_time_s"]
        elapsed = now - self.phase_started_s
        item = state["entities"][self.task.config.parcel_id]
        widths = self._widths()
        if elapsed > self.cfg.phase_timeout_s:
            self.failure = self.phase + ": feedback timeout"
            return self.hold(state)
        if not all(self.task.arm_grasped(state, arm) for arm in self._required_arms()):
            self.loss_since = now if self.loss_since is None else self.loss_since
            if now - self.loss_since > self.cfg.grasp_loss_grace_s:
                self.failure = self.phase + ": supporting grasp lost"
            return self._chunk({arm: pose for arm, (pose, _) in measured.items()}, widths)
        self.loss_since = None

        if self.phase in {"side_withdraw", "side_clear"}:
            # The palm lies ahead of the moving parcel. Exit along the grasp
            # direction before lifting, so the wrist cannot catch its front edge.
            goals = {
                "left": getattr(self, "donor_park", self.donor_retreat),
                "right": self.right_exit,
            }
            command = self._chunk(self._motion(goals, now, 0.4), widths)
            if self._reached(measured, goals):
                if self.phase == "side_withdraw":
                    self.right_exit = translated(measured["right"][0], (0, 0, 0.12))
                    self._start("side_clear", state, measured)
                else:
                    self.phase, self.done = "completed", True
            return command

        if self.phase == "full_turn_open":
            command = self._chunk(self.hold_poses, widths)
            if (
                measured["right"][1] > self.cfg.open_width_m - 0.003
                and max(self.task.contacts(state)["right"]) < self.task.config.release_threshold_n
            ):
                self.right_clear = translated(measured["right"][0], (0, 0.13, 0.02))
                self._start("full_turn_withdraw", state, measured)
            return command

        if self.phase == "full_turn_withdraw":
            goals = {"left": self.hold_poses["left"], "right": self.right_clear}
            command = self._chunk(self._motion(goals, now, 0.4), widths)
            if self._reached(measured, goals):
                self.turn_object = object_pose(item)
                self.left_relative = measured["left"][0].relative_to(self.turn_object)
                self._start("full_turn", state, measured)
            return command

        if self.phase == "full_turn":
            fraction = min(1, elapsed / (2 * self.cfg.flip_duration_s))
            smooth = fraction * fraction * (3 - 2 * fraction)
            angle = pi * smooth
            rotation = self.turn_object.compose(
                Pose((0, 0, 0), (cos(angle / 2), sin(angle / 2), 0, 0))
            )
            x, y, z = self.turn_object.position_m
            final_y = min(y, 0.04)
            turning = Pose(
                (x + (0.1 - x) * smooth, y + (final_y - y) * smooth, z),
                rotation.orientation_wxyz,
            )
            final = Pose((0.1, final_y, z), self.upright.orientation_wxyz)
            hover = Pose((item["position"][0], final_y + 0.025, z + 0.16), self.side_rotation)
            u = min(1, elapsed / self.cfg.prepare_duration_s)
            goals = {
                "left": turning.compose(self.left_relative),
                "right": interpolate_pose(self.starts["right"], hover, u * u * (3 - 2 * u)),
            }
            if fraction >= 1:
                goals["left"] = self._object_feedback(final, item, measured["left"][0])
            command = self._chunk(goals, widths)
            if (
                fraction >= 1
                and pose_close(object_pose(item), final, 0.012, 0.06)
                and pose_close(measured["right"][0], hover, 0.008, 0.04)
            ):
                self.left_hold = measured["left"][0]
                self._start("side_approach", state, measured)
            return command

        if self.phase in {"side_approach", "side_close"}:
            grasp = object_pose(item).compose(self.side_in_object)
            goals = {"left": self.left_hold, "right": grasp}
            command = self._chunk(self._motion(goals, now, 0.9), widths)
            if self.phase == "side_approach" and pose_close(
                measured["right"][0], grasp, 0.002, 0.025
            ):
                self._start("side_close", state, measured)
            elif self.phase == "side_close" and self._ready(self.task.both_grasped(state), now):
                self.hold_poses = {arm: pose for arm, (pose, _) in measured.items()}
                self._start("left_open", state, measured)
            return command

        if self.phase == "left_retreat":
            goals = {"left": self.donor_retreat, "right": self.hold_poses["right"]}
            command = self._chunk(self._motion(goals, now, 0.4), widths)
            if self._reached(measured, goals):
                self.setdown_start = object_pose(item)
                self.receiver_relative = measured["right"][0].relative_to(self.setdown_start)
                self._start("side_setdown", state, measured)
            return command

        fraction = min(1, elapsed / 0.7)
        smooth = fraction * fraction * (3 - 2 * fraction)
        x, y, z = self.setdown_start.position_m
        floor = self.task.belt_top(state) + item["half_size"][2]
        target = interpolate_pose(
            self.setdown_start, Pose((x, y, floor), self.upright.orientation_wxyz), smooth
        )
        right = target.compose(self.receiver_relative)
        if fraction >= 1:
            right = self._object_feedback(target, item, measured["right"][0])
        left_goal = interpolate_pose(
            self.donor_retreat, getattr(self, "donor_park", self.donor_retreat), smooth
        )
        command = self._chunk({"left": left_goal, "right": right}, widths)
        if (
            fraction >= 1
            and item.get("support_contact_n", {}).get(self.task.config.conveyor_id, 0)
            > self.task.config.support_threshold_n
            and label_normal(item, (0, 0, 1))[2] > cos(self.task.config.label_tolerance_rad)
        ):
            self.release_object = object_pose(item)
            self.receiver_relative = measured["right"][0].relative_to(self.release_object)
            self._start("release", state, measured)
        return command
