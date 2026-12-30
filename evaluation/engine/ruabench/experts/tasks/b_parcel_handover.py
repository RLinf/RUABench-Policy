"""Task-owned hand-to-hand turn: no empty-gripper half-turn."""

from math import acos, cos, pi, sin, sqrt

from ruabench.core.types import Pose
from ruabench.task.shared.parcel_flip import label_normal, object_pose

from .moving_parcel_flip import MovingLabelUpExpert, translated
from .parcel_flip import interpolate_pose, pose_close
from .parcel_flip_backend import TASK_TCP_IN_LINK6


class ParcelHandoverExpert(MovingLabelUpExpert):
    @staticmethod
    def _object_feedback(target, item, hand):
        # Estimate the current grasp transform from physical observations. This
        # compensates pad compliance/slip through arm goals, never object writes.
        correction = target.compose(object_pose(item).inverse()).compose(hand)
        distance = sqrt(sum((a - b) ** 2 for a, b in zip(hand.position_m, correction.position_m)))
        dot = abs(sum(a * b for a, b in zip(hand.orientation_wxyz, correction.orientation_wxyz)))
        angle = 2 * acos(min(1, dot))
        fraction = min(1, 0.008 / max(distance, 1e-9), 0.08 / max(angle, 1e-9))
        return interpolate_pose(hand, correction, fraction)

    def _initialize(self, state, measured):
        super()._initialize(state, measured)
        self.side_rotations["right"] = (0, sqrt(0.5), sqrt(0.5), 0)
        self.pusher_rotation = (
            Pose((0, 0, 0), self.pusher_rotation)
            .compose(Pose((0, 0, 0), (sqrt(0.5), 0, 0, -sqrt(0.5))))
            .orientation_wxyz
        )
        nominal = Pose((0, 0, 0), tuple(self.task.config.initial_orientation_wxyz)).compose(
            Pose((0, 0, 0), (sqrt(0.5), sqrt(0.5), 0, 0))
        )
        half_height = state["entities"][self.task.config.parcel_id]["half_size"][2]
        # Avoid excessive over-compression on thin mailers that causes 100+ N contact chatter.
        self.donor_close_width_m = (
            max(self.cfg.donor_close_width_m, 2 * half_height - 0.014)
            if half_height < 0.025
            else self.cfg.donor_close_width_m
        )
        # Keep the wide proximal finger bodies outside the parcel face; only
        # the narrow pads enter. Also preserve belt clearance after the turn.
        offset = min(0.015 - half_height, half_height - 0.025)
        self.mid_clearance_m = half_height + offset + 0.035
        self.mid_grasp_in_object = Pose((offset, 0, 0), (0.5, 0.5, 0.5, 0.5)).relative_to(nominal)

    def _receiver_pose(self, item, above=0):
        x, y, z = item["position"]
        return Pose(
            (x, y + self.task.config.belt_speed_m_s * 0.22, z + 0.005 + above),
            self.side_rotations["right"],
        )

    def _donor_pose(self, item, outside=0):
        nominal = Pose(tuple(item["position"]), tuple(self.task.config.initial_orientation_wxyz))
        grasp = super()._donor_pose(item, outside)
        aligned = object_pose(item).compose(grasp.relative_to(nominal))
        return Pose(aligned.position_m, grasp.orientation_wxyz)

    def _start(self, phase, state, measured):
        if phase == "receiver_lift":
            phase = "lift_and_prepare"
        elif phase == "roll_first":
            phase = "receiver_transfer_open"
            self.hold_poses = {arm: pose for arm, (pose, _) in measured.items()}
        super()._start(phase, state, measured)
        if phase == "lift_and_prepare":
            self.lift_origin = None
        if phase == "clear":
            self.clear_right = translated(
                measured["right"][0], (0, self.task.config.belt_speed_m_s * 0.2, 0.11)
            )

    def _widths(self):
        left = getattr(self, "donor_close_width_m", self.cfg.donor_close_width_m)
        right = self.cfg.close_width_m
        if self.phase in {"arrival", "approach", "push", "receiver_close"}:
            left = self.cfg.push_width_m
        if self.phase in {
            "lift_and_prepare",
            "left_approach",
            "left_open",
            "left_retreat",
            "turn_and_return",
            "release",
            "clear",
            "completed",
        }:
            left = self.cfg.open_width_m
        if self.phase in {
            "arrival",
            "approach",
            "push",
            "receiver_transfer_open",
            "receiver_transfer_withdraw",
            "left_turn_right_prepare",
            "right_mid_align",
            "right_mid_approach",
            "release",
            "clear",
            "completed",
        }:
            right = self.cfg.open_width_m
        return {"left": left, "right": right}

    def _required_arms(self):
        if self.phase in {
            "receiver_transfer_open",
            "receiver_transfer_withdraw",
            "left_turn_right_prepare",
            "right_mid_align",
            "right_mid_approach",
            "right_mid_close",
        }:
            return ("left",)
        if self.phase in {
            "lift_and_prepare",
            "left_approach",
            "left_close",
            "left_open",
            "left_retreat",
            "turn_and_return",
        }:
            return ("right",)
        return ()

    def step(self, state):
        now = state["sim_time_s"]
        measured = self._measured(state)
        item = state["entities"][self.task.config.parcel_id]
        if self.failure or self.done:
            return self.hold(state)
        if self.phase == "pending":
            if not self.task.needs_flip:
                self.phase, self.done = "unchanged", True
                return self.hold(state)
            self._initialize(state, measured)
        elapsed = now - self.phase_started_s
        timeout_s = (
            max(self.cfg.phase_timeout_s, 24.0)
            if self.phase == "arrival"
            else self.cfg.phase_timeout_s
        )
        if elapsed > timeout_s:
            self.failure = self.phase + ": feedback timeout"
            return self.hold(state)
        widths = self._widths()
        if not all(self.task.arm_grasped(state, arm) for arm in self._required_arms()):
            self.loss_since = now if self.loss_since is None else self.loss_since
            if now - self.loss_since > self.cfg.grasp_loss_grace_s:
                self.failure = self.phase + ": supporting grasp lost"
            return self._chunk({arm: pose for arm, (pose, _) in measured.items()}, widths)
        self.loss_since = None

        if self.phase == "arrival":
            speed = self.task.config.belt_speed_m_s
            ix, iy, iz = item["position"]
            iy_lead = iy + speed * 0.08
            raw_left_y = iy_lead - item["half_size"][0] - self.cfg.push_face_offset_m
            if raw_left_y < -0.34:
                left_y = max(-0.42, -0.34 + 0.25 * (raw_left_y + 0.34))
            else:
                left_y = min(0.10, raw_left_y)
            raw_right_y = 0.155 + 0.075 * max(0.0, min(1.0, (iy + 0.55) / 0.57))
            right_y = max(0.155, min(0.24, max(raw_right_y, iy_lead + speed * 0.22)))
            safe_z = getattr(self.task, "safe_hover_z", lambda _s, _y, z: z)
            guide = self._guide_pose(item, self.cfg.pregrasp_height_m)
            left_z = min(0.995, safe_z(state, left_y, guide.position_m[2]))
            desired_rz = safe_z(state, right_y, iz + 0.08)
            right_z = min(0.965, desired_rz)
            guide = Pose((ix, left_y, left_z), guide.orientation_wxyz)
            receiver = Pose((ix, right_y, right_z), self.side_rotations["right"])
            goals = {"left": guide, "right": receiver}
            prep_s = min(0.85, self.cfg.prepare_duration_s)
            command = self._chunk(self._motion(goals, now, prep_s), widths)
            clear_ok = getattr(self.task, "clear_to_descend", lambda _s: True)(state)
            tracking_ok = all(
                pose_close(measured[arm][0], goals[arm], 0.028, 0.16) for arm in ("left", "right")
            )
            if (
                elapsed >= prep_s
                and iy >= self.task.config.trigger_y_m
                and self.task.free_motion_seen
                and clear_ok
                and tracking_ok
            ):
                self._start("approach", state, measured)
            return command

        if self.phase == "approach":
            goals = {"left": self._guide_pose(item), "right": self._receiver_pose(item)}
            command = self._chunk(self._motion(goals, now, self.cfg.move_duration_s), widths)
            receiver = measured["right"][0].position_m
            center = item["position"]
            if (
                elapsed >= self.cfg.move_duration_s
                and abs(receiver[0] - center[0]) < 0.012
                and abs(receiver[2] - center[2] - 0.005) < 0.012
                and abs(receiver[1] - center[1]) < min(0.03, item["half_size"][0] * 0.4)
            ):
                self.push_origin = measured["left"][0]
                self.push_parcel_y = center[1]
                self._start("push", state, measured)
            return command

        if self.phase == "left_approach":
            goals = {"left": self._donor_pose(item), "right": self.receiver_hold}
            command = self._chunk(self._motion(goals, now, 0.9), widths)
            if pose_close(measured["left"][0], goals["left"], 0.002, 0.025):
                self._start("left_close", state, measured)
            return command

        if (
            self.phase == "push"
            and self.task.push_excess_observed_m >= self.task.config.push_excess_m
        ):
            self._start("receiver_close", state, measured)
            return super().step(state)

        if self.phase == "lift_and_prepare":
            # Start from the first measured lift sample. The previous close
            # command may still have advanced the hand after grip confirmation.
            if self.lift_origin is None:
                self._start("lift_and_prepare", state, measured)
                self.lift_origin = object_pose(item)
                self.receiver_relative = measured["right"][0].relative_to(self.lift_origin)
                self.lift_speed_y = max(
                    0.0, min(item["velocity"][1], self.task.config.belt_speed_m_s)
                )
                elapsed = 0.0
            # Brake the downstream motion while lifting above the closed
            # guide. Recenter only after the parcel and guide have cleared.
            clearance_s = 0.52
            feed_distance = self.lift_speed_y * clearance_s
            lift_height = max(0.08, self.lift_target.position_m[2] - self.lift_origin.position_m[2])
            elevated = translated(self.lift_origin, (0, feed_distance / 2, lift_height))
            guide_clear = translated(self.starts["left"], (-0.10, -0.04, 0.035))
            if elapsed < clearance_s:
                s = min(1, elapsed / clearance_s)
                smooth = s * s * (3 - 2 * s)
                target = translated(
                    self.lift_origin,
                    (0, feed_distance * (s - 0.5 * s * s), lift_height * smooth),
                )
                left_pose = interpolate_pose(self.starts["left"], guide_clear, smooth)
                widths["left"] = self.cfg.push_width_m
            else:
                s = min(1, (elapsed - clearance_s) / self.cfg.lift_duration_s)
                target = interpolate_pose(elevated, self.lift_target, s * s * (3 - 2 * s))
            virtual = {
                **item,
                "position": self.lift_target.position_m,
                "orientation_wxyz": self.lift_target.orientation_wxyz,
            }
            left_goal = self._donor_pose(virtual, self.cfg.approach_clearance_m)
            if elapsed >= clearance_s:
                # Keep the changing jaw orientation off the belt until it is
                # aligned. A diagonal shortcut can sweep a finger into the
                # held parcel or an item passing below it.
                wrist_in_tcp = TASK_TCP_IN_LINK6.inverse()
                clear_wrist = guide_clear.compose(wrist_in_tcp)
                goal_wrist = left_goal.compose(wrist_in_tcp)
                _, y, z = goal_wrist.position_m
                aligned = Pose(
                    (max(clear_wrist.position_m[0], -0.10), y + 0.01, z + 0.035),
                    goal_wrist.orientation_wxyz,
                )
                turn_s = elapsed - clearance_s
                if turn_s < 1.2:
                    a, b = clear_wrist, aligned
                    u = turn_s / 1.2
                else:
                    a, b = aligned, goal_wrist
                    u = min(1, (turn_s - 1.2) / 0.65)
                left_pose = interpolate_pose(a, b, u * u * (3 - 2 * u)).compose(TASK_TCP_IN_LINK6)
            goals = {
                "left": left_pose,
                "right": target.compose(self.receiver_relative),
            }
            command = self._chunk(goals, widths)
            if (
                s >= 1
                and self.task.lifted(state)
                and pose_close(measured["left"][0], left_goal, 0.002, 0.025)
                and pose_close(
                    measured["right"][0],
                    goals["right"],
                    self.cfg.position_tolerance_m,
                    self.cfg.orientation_tolerance_rad,
                )
            ):
                self.receiver_hold = measured["right"][0]
                self._start("left_approach", state, measured)
            return command

        if self.phase == "receiver_transfer_open":
            command = self._chunk(self.hold_poses, widths)
            if (
                measured["right"][1] > self.cfg.open_width_m - 0.003
                and max(self.task.contacts(state)["right"]) < self.task.config.release_threshold_n
            ):
                # Slide along the parcel's long axis while the jaws are open.
                # A purely vertical lift exhausts this ARX5 wrist's reach.
                self.right_clear = translated(measured["right"][0], (0, 0.13, 0.02))
                self._start("receiver_transfer_withdraw", state, measured)
            return command

        if self.phase == "receiver_transfer_withdraw":
            goals = {"left": self.hold_poses["left"], "right": self.right_clear}
            command = self._chunk(self._motion(goals, now, 0.4), widths)
            if self._reached(measured, goals):
                self.turn_start = object_pose(item)
                self.left_relative = measured["left"][0].relative_to(self.turn_start)
                mid = translated(
                    self.turn_start.compose(Pose((0, 0, 0), (sqrt(0.5), sqrt(0.5), 0, 0))),
                    (0, 0, 0.04),
                )
                self.mid_pregrasp = mid.compose(self.mid_grasp_in_object).compose(
                    Pose((0, 0, -self.mid_clearance_m))
                )
                self.mid_safe_pregrasp = translated(self.mid_pregrasp, (0, 0.16, 0.10))
                self._start("left_turn_right_prepare", state, measured)
            return command

        if self.phase == "left_turn_right_prepare":
            s = min(1, elapsed / self.cfg.flip_duration_s)
            smooth = s * s * (3 - 2 * s)
            angle = pi / 2 * smooth
            turning = translated(
                self.turn_start.compose(Pose((0, 0, 0), (cos(angle / 2), sin(angle / 2), 0, 0))),
                (0, 0, 0.04 * smooth),
            )
            goals = {
                "left": turning.compose(self.left_relative),
                "right": interpolate_pose(self.starts["right"], self.mid_safe_pregrasp, smooth),
            }
            command = self._chunk(goals, widths)
            final = translated(
                self.turn_start.compose(Pose((0, 0, 0), (sqrt(0.5), sqrt(0.5), 0, 0))), (0, 0, 0.04)
            )
            if s >= 1:
                goals["left"] = self._object_feedback(final, item, measured["left"][0])
                command = self._chunk(goals, widths)
            if (
                s >= 1
                and pose_close(
                    object_pose(item),
                    final,
                    max(self.cfg.position_tolerance_m, 0.015),
                    max(self.cfg.orientation_tolerance_rad, 0.18),
                )
                and self._reached(measured, goals)
            ):
                self.left_hold = measured["left"][0]
                self._start("right_mid_align", state, measured)
            return command

        if self.phase == "right_mid_align":
            pregrasp = (
                object_pose(item)
                .compose(self.mid_grasp_in_object)
                .compose(Pose((0, 0, -self.mid_clearance_m)))
            )
            goals = {"left": self.left_hold, "right": pregrasp}
            command = self._chunk(self._motion(goals, now, 0.65), widths)
            if pose_close(measured["right"][0], pregrasp, 0.002, 0.025):
                self._start("right_mid_approach", state, measured)
            return command

        if self.phase in {"right_mid_approach", "right_mid_close"}:
            goals = {
                "left": self.left_hold,
                "right": object_pose(item).compose(self.mid_grasp_in_object),
            }
            command = self._chunk(self._motion(goals, now, 0.8), widths)
            if self.phase == "right_mid_approach" and pose_close(
                measured["right"][0], goals["right"], 0.002, 0.025
            ):
                self._start("right_mid_close", state, measured)
            elif self.phase == "right_mid_close" and self._ready(
                self.task.both_grasped(state), now
            ):
                self.hold_poses = {arm: pose for arm, (pose, _) in measured.items()}
                self._start("left_open", state, measured)
            return command

        if self.phase == "left_retreat":
            goals = {"left": self.donor_retreat, "right": self.hold_poses["right"]}
            command = self._chunk(self._motion(goals, now, 0.4), widths)
            if self._reached(measured, goals):
                self.return_object = object_pose(item)
                self.return_relative = measured["right"][0].relative_to(self.return_object)
                self._start("turn_and_return", state, measured)
            return command

        if self.phase == "turn_and_return":
            # Joint4 travels ~2.3 rad during the 90 deg flip; 2.0 s keeps peak speed within 1.75 rad/s.
            duration = max(self.cfg.flip_duration_s, 2.0)
            s = min(1, elapsed / duration)
            smooth = s * s * (3 - 2 * s)
            upright = Pose((0, 0, 0), tuple(self.task.config.initial_orientation_wxyz)).compose(
                Pose((0, 0, 0), (0, 1, 0, 0))
            )
            rotation = interpolate_pose(
                Pose((0, 0, 0), self.return_object.orientation_wxyz), upright, smooth
            )
            x, y, z = self.return_object.position_m
            floor = self.task.belt_top(state) + item["half_size"][2]
            outfeed_y = self.task.config.outfeed_y_m + 0.02
            target = Pose(
                (
                    x + (0.1 - x) * smooth,
                    y + (outfeed_y - y) * smooth,
                    z + (floor - z) * smooth,
                ),
                rotation.orientation_wxyz,
            )
            left_goal = interpolate_pose(
                self.donor_retreat, getattr(self, "donor_park", self.donor_retreat), smooth
            )
            goals = {"left": left_goal, "right": target.compose(self.return_relative)}
            if s >= 1:
                goals["right"] = self._object_feedback(target, item, measured["right"][0])
            command = self._chunk(goals, widths)
            # Touchdown precedes release. Belt-relative velocity is judged
            # after release; requiring it while held can deadlock set-down.
            if (
                s >= 1
                and item.get("support_contact_n", {}).get(self.task.config.conveyor_id, 0)
                > self.task.config.support_threshold_n
                and label_normal(item, (0, 0, 1))[2] > cos(self.task.config.label_tolerance_rad)
            ):
                self.release_object = object_pose(item)
                self.receiver_relative = measured["right"][0].relative_to(self.release_object)
                self._start("release", state, measured)
            return command

        if self.phase == "clear":
            goals = {
                "left": getattr(self, "donor_park", self.donor_retreat),
                "right": self.clear_right,
            }
            command = self._chunk(self._motion(goals, now, 0.5), widths)
            if self._reached(measured, goals):
                self.phase, self.done = "completed", True
            return command

        return super().step(state)
