"""Oracle expert for verifying physical routing; model observations stay image based."""

from math import acos, cos, pi, radians, sin, sqrt

from ruabench.core.types import Pose
from ruabench.task.shared.parcel_flip import label_normal, object_pose

from .b_parcel_continuous import ContinuousParcelFlipExpert as _BaseContinuousParcelFlipExpert
from .b_parcel_handover import ParcelHandoverExpert as _BaseParcelHandoverExpert
from .moving_parcel_flip import translated
from .parcel_flip import LabelUpExpert, interpolate_pose, pose_close
from .parcel_flip_backend import TASK_TCP_IN_LINK6


class ParcelHandoverExpert(_BaseParcelHandoverExpert):
    """Pure-position calibrated handover expert with tilt-aligned donor entry and bounded feedback."""

    @classmethod
    def _bounded_feedback(
        cls, target, item, hand, reference, *, max_pos_m=0.022, max_angle_rad=0.22
    ):
        step_hand = cls._object_feedback(target, item, hand)
        dist_ref = sqrt(
            sum((a - b) ** 2 for a, b in zip(reference.position_m, step_hand.position_m))
        )
        dot_ref = abs(
            sum(a * b for a, b in zip(reference.orientation_wxyz, step_hand.orientation_wxyz))
        )
        ang_ref = 2 * acos(min(1.0, dot_ref))
        frac = min(1.0, max_pos_m / max(dist_ref, 1e-9), max_angle_rad / max(ang_ref, 1e-9))
        return interpolate_pose(reference, step_hand, frac)

    def _initialize(self, state, measured):
        super()._initialize(state, measured)
        half_height = state["entities"][self.task.config.parcel_id]["half_size"][2]
        if half_height < 0.025:
            self.donor_close_width_m = max(0.012, 2 * half_height - 0.018)
            self.close_width_m = max(0.015, self.cfg.close_width_m - 0.004)
        else:
            self.donor_close_width_m = max(0.015, self.cfg.donor_close_width_m - 0.006)
            self.close_width_m = max(0.015, self.cfg.close_width_m - 0.006)

    def _widths(self):
        widths = super()._widths()
        if widths["right"] == self.cfg.close_width_m:
            widths["right"] = getattr(self, "close_width_m", self.cfg.close_width_m)
        return widths

    def _donor_pose(self, item, outside=0):
        nominal = Pose(tuple(item["position"]), tuple(self.task.config.initial_orientation_wxyz))
        grasp = super(_BaseParcelHandoverExpert, self)._donor_pose(item, outside)
        aligned = object_pose(item).compose(grasp.relative_to(nominal))
        dot = abs(sum(a * b for a, b in zip(grasp.orientation_wxyz, aligned.orientation_wxyz)))
        angle = 2 * acos(min(1.0, dot))
        frac = min(1.0, 0.28 / max(angle, 1e-9))
        ori = interpolate_pose(
            Pose((0, 0, 0), grasp.orientation_wxyz),
            Pose((0, 0, 0), aligned.orientation_wxyz),
            frac,
        ).orientation_wxyz
        return Pose(aligned.position_m, ori)

    def _start(self, phase, state, measured):
        super()._start(phase, state, measured)
        if self.phase == "left_approach":
            self._left_approach_y_cap = (
                state["entities"][self.task.config.parcel_id]["position"][1] + 0.008
            )

    def step(self, state):
        if self.failure or self.done or self.phase == "pending":
            return super().step(state)
        now = state["sim_time_s"]
        measured = self._measured(state)
        item = state["entities"][self.task.config.parcel_id]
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
            min_left_y = -0.28 if item["half_size"][2] < 0.03 else -0.34
            if raw_left_y < min_left_y:
                left_y = max(min_left_y - 0.03, min_left_y + 0.20 * (raw_left_y - min_left_y))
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

        if self.phase == "lift_and_prepare":
            if self.lift_origin is None:
                self._start("lift_and_prepare", state, measured)
                self.lift_origin = object_pose(item)
                self.receiver_relative = measured["right"][0].relative_to(self.lift_origin)
                self.lift_speed_y = max(
                    0.0, min(item["velocity"][1], self.task.config.belt_speed_m_s)
                )
                elapsed = 0.0
            clearance_s = 0.52
            feed_distance = self.lift_speed_y * clearance_s
            lift_height = max(0.08, self.lift_target.position_m[2] - self.lift_origin.position_m[2])
            elevated = translated(self.lift_origin, (0, feed_distance / 2, lift_height))
            guide_clear = translated(self.starts["left"], (-0.13, -0.075, 0.05))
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
            turn_done = False
            if elapsed >= clearance_s:
                wrist_in_tcp = TASK_TCP_IN_LINK6.inverse()
                clear_wrist = guide_clear.compose(wrist_in_tcp)
                goal_wrist = left_goal.compose(wrist_in_tcp)
                _, y, z = goal_wrist.position_m
                aligned = Pose(
                    (min(clear_wrist.position_m[0], -0.09), y - 0.015, z + 0.045),
                    goal_wrist.orientation_wxyz,
                )
                turn_s = elapsed - clearance_s
                if turn_s < 1.2:
                    a, b = clear_wrist, aligned
                    u = turn_s / 1.2
                else:
                    a, b = aligned, goal_wrist
                    u = min(1, (turn_s - 1.2) / 0.65)
                    turn_done = u >= 1
                left_pose = interpolate_pose(a, b, u * u * (3 - 2 * u)).compose(TASK_TCP_IN_LINK6)
            goals = {
                "left": left_pose,
                "right": target.compose(self.receiver_relative),
            }
            command = self._chunk(goals, widths)
            left_tol_pos = 0.006 if turn_done else 0.002
            left_tol_ori = 0.05 if turn_done else 0.025
            if (
                s >= 1
                and self.task.lifted(state)
                and pose_close(measured["left"][0], left_goal, left_tol_pos, left_tol_ori)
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

        if self.phase == "left_approach":
            y_cap = getattr(self, "_left_approach_y_cap", item["position"][1] + 0.008)
            clamped_item = {
                **item,
                "position": (
                    item["position"][0],
                    min(item["position"][1], y_cap),
                    item["position"][2],
                ),
            }
            goals = {"left": self._donor_pose(clamped_item), "right": self.receiver_hold}
            command = self._chunk(self._motion(goals, now, 0.9), widths)
            tol_pos = 0.007 if elapsed >= 0.95 else 0.003
            tol_ori = 0.06 if elapsed >= 0.95 else 0.03
            if pose_close(measured["left"][0], goals["left"], tol_pos, tol_ori):
                self._start("left_close", state, measured)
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
                self.mid_safe_pregrasp = translated(self.mid_pregrasp, (0.035, 0.185, 0.115))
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
            nominal_left = turning.compose(self.left_relative)
            goals = {
                "left": nominal_left,
                "right": interpolate_pose(self.starts["right"], self.mid_safe_pregrasp, smooth),
            }
            final = translated(
                self.turn_start.compose(Pose((0, 0, 0), (sqrt(0.5), sqrt(0.5), 0, 0))), (0, 0, 0.04)
            )
            if s >= 1:
                goals["left"] = self._bounded_feedback(
                    final, item, measured["left"][0], nominal_left
                )
            command = self._chunk(goals, widths)
            if (
                s >= 1
                and pose_close(
                    object_pose(item),
                    final,
                    max(self.cfg.position_tolerance_m, 0.022),
                    max(self.cfg.orientation_tolerance_rad, 0.34),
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
            tol_pos = 0.006 if elapsed >= 0.75 else 0.0025
            tol_ori = 0.05 if elapsed >= 0.75 else 0.025
            if pose_close(measured["right"][0], pregrasp, tol_pos, tol_ori):
                self._start("right_mid_approach", state, measured)
            return command

        if self.phase in {"right_mid_approach", "right_mid_close"}:
            goals = {
                "left": self.left_hold,
                "right": object_pose(item).compose(self.mid_grasp_in_object),
            }
            command = self._chunk(self._motion(goals, now, 0.8), widths)
            tol_pos = 0.006 if elapsed >= 0.9 else 0.0025
            tol_ori = 0.05 if elapsed >= 0.9 else 0.025
            if self.phase == "right_mid_approach" and pose_close(
                measured["right"][0], goals["right"], tol_pos, tol_ori
            ):
                self._start("right_mid_close", state, measured)
            elif self.phase == "right_mid_close" and self._ready(
                self.task.both_grasped(state), now
            ):
                self.hold_poses = {arm: pose for arm, (pose, _) in measured.items()}
                self._start("left_open", state, measured)
            return command

        if self.phase == "turn_and_return":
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
            nominal_right = target.compose(self.return_relative)
            goals = {"left": left_goal, "right": nominal_right}
            if s >= 1:
                goals["right"] = self._bounded_feedback(
                    target,
                    item,
                    measured["right"][0],
                    nominal_right,
                    max_pos_m=0.025,
                    max_angle_rad=0.25,
                )
            command = self._chunk(goals, widths)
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

        return super().step(state)


class ContinuousParcelFlipExpert(_BaseContinuousParcelFlipExpert, ParcelHandoverExpert):
    """Pure-position calibrated continuous donor-turn expert."""

    def _initialize(self, state, measured):
        super()._initialize(state, measured)
        # Pitch right side-grasp 7 deg downward around world X so J5 stays near +83 deg
        # instead of saturating ARX5's +90 deg wrist limit when J1 ~ 0 deg at y ~ 0.065 m.
        pitch_down = Pose((0, 0, 0), (cos(radians(3.5)), sin(radians(3.5)), 0, 0))
        self.side_rotation = pitch_down.compose(
            Pose((0, 0, 0), self.side_rotation)
        ).orientation_wxyz
        self.side_in_object = Pose((0, 0.025, 0), self.side_rotation).relative_to(self.upright)

    def _widths(self):
        widths = super()._widths()
        if self.phase in self._own_phases:
            if widths["left"] == self.cfg.donor_close_width_m:
                widths["left"] = getattr(self, "donor_close_width_m", self.cfg.donor_close_width_m)
            if widths["right"] == self.cfg.close_width_m:
                widths["right"] = getattr(self, "close_width_m", self.cfg.close_width_m)
        return widths

    def step(self, state):
        if self.phase not in {"full_turn", "side_approach", "side_close", "side_setdown"}:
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
            nominal_left = turning.compose(self.left_relative)
            goals = {
                "left": nominal_left,
                "right": interpolate_pose(self.starts["right"], hover, u * u * (3 - 2 * u)),
            }
            if fraction >= 1:
                goals["left"] = self._bounded_feedback(
                    final,
                    item,
                    measured["left"][0],
                    nominal_left,
                    max_pos_m=0.025,
                    max_angle_rad=0.25,
                )
            command = self._chunk(goals, widths)
            settled_late = elapsed >= 2 * self.cfg.flip_duration_s + 0.35
            obj_pos_tol = 0.018 if settled_late else 0.012
            obj_ori_tol = 0.14 if settled_late else 0.06
            hov_pos_tol = 0.018 if settled_late else 0.008
            hov_ori_tol = 0.16 if settled_late else 0.06
            if (
                fraction >= 1
                and pose_close(object_pose(item), final, obj_pos_tol, obj_ori_tol)
                and pose_close(measured["right"][0], hover, hov_pos_tol, hov_ori_tol)
            ):
                self.left_hold = measured["left"][0]
                self._start("side_approach", state, measured)
            return command

        if self.phase in {"side_approach", "side_close"}:
            grasp = object_pose(item).compose(self.side_in_object)
            goals = {"left": self.left_hold, "right": grasp}
            command = self._chunk(self._motion(goals, now, 0.9), widths)
            tol_pos = 0.008 if elapsed >= 1.0 else 0.003
            tol_ori = 0.14 if elapsed >= 1.0 else 0.04
            if self.phase == "side_approach" and pose_close(
                measured["right"][0], grasp, tol_pos, tol_ori
            ):
                self._start("side_close", state, measured)
            elif self.phase == "side_close" and self._ready(self.task.both_grasped(state), now):
                self.hold_poses = {arm: pose for arm, (pose, _) in measured.items()}
                self._start("left_open", state, measured)
            return command

        fraction = min(1, elapsed / 0.7)
        smooth = fraction * fraction * (3 - 2 * fraction)
        x, y, z = self.setdown_start.position_m
        floor = self.task.belt_top(state) + item["half_size"][2]
        target = interpolate_pose(
            self.setdown_start, Pose((x, y, floor), self.upright.orientation_wxyz), smooth
        )
        nominal_right = target.compose(self.receiver_relative)
        right = nominal_right
        if fraction >= 1:
            right = self._bounded_feedback(
                target,
                item,
                measured["right"][0],
                nominal_right,
                max_pos_m=0.025,
                max_angle_rad=0.25,
            )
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


class RejectItemExpert(LabelUpExpert):
    """Continuously track approaching reject items along the belt, grasp on the move, and clear to bin."""

    def _grasp_pose(self, item, *, outside=0, above=0):
        rotation = Pose(
            (0, 0, 0),
            (cos(self.cfg.reject_pitch_rad / 2), 0, sin(self.cfg.reject_pitch_rad / 2), 0),
        )
        x, y, z = item["position"]
        grasp = Pose((x + 0.005, y, z), rotation.orientation_wxyz)
        return translated(
            grasp.compose(Pose((0, 0, -outside))),
            (0, self.task.config.belt_speed_m_s * 0.22, above),
        )

    def _left_watch_pose(self, state, current_y):
        owner = getattr(self.task, "owner", None)
        entities = state.get("entities", {})
        watch_x, watch_y, watch_z = 0.06, -0.22, 1.02
        if owner is not None:
            trailing = [
                name
                for name in owner.item_settings
                if name != self.task.item_id
                and name in entities
                and owner.accepted(name)
                and owner.item_view(name).needs_flip
                and entities[name]["position"][1] < current_y - 0.12
            ]
            if trailing:
                nxt = max(trailing, key=lambda n: entities[n]["position"][1])
                nx, ny, _ = entities[nxt]["position"]
                raw_y = ny - 0.14
                watch_x = max(0.04, min(0.11, nx))
                watch_y = (
                    max(-0.28, -0.24 + 0.15 * (raw_y + 0.24))
                    if raw_y < -0.24
                    else min(-0.12, raw_y)
                )
                watch_z = min(1.04, owner.safe_hover_z(state, nxt, watch_y, 1.01))
        return Pose((watch_x, watch_y, watch_z), self.left_watch_quat)

    def step(self, state):
        now = state["sim_time_s"]
        measured = self._measured(state)
        item = state["entities"][self.task.config.parcel_id]
        if self.failure or self.done:
            return self.hold(state)
        if self.phase == "pending":
            pitch = self.cfg.pusher_pitch_rad
            self.left_watch_quat = (
                Pose((0, 0, 0), (cos(pitch / 2), 0, sin(pitch / 2), 0))
                .compose(Pose((0, 0, 0), (sqrt(0.5), 0, 0, -sqrt(0.5))))
                .orientation_wxyz
            )
            self._start("reject_arrival", state, measured)
        elapsed = now - self.phase_started_s
        timeout_s = (
            max(self.cfg.phase_timeout_s, 24.0)
            if self.phase == "reject_arrival"
            else self.cfg.phase_timeout_s
        )
        if elapsed > timeout_s:
            self.failure = self.phase + ": feedback timeout"
            return self.hold(state)
        holding = self.phase in {"reject_close", "reject_lift", "reject_carry"}
        widths = {
            "left": self.cfg.open_width_m,
            "right": self.cfg.reject_close_width_m if holding else self.cfg.open_width_m,
        }
        forces = self.task.contacts(state)["right"]
        grasped = (
            min(forces) > self.task.config.contact_threshold_n
            and measured["right"][1] > self.cfg.reject_close_width_m + 0.002
        )
        if self.phase in {"reject_lift", "reject_carry"}:
            if not grasped:
                self.loss_since = now if self.loss_since is None else self.loss_since
                if now - self.loss_since > self.cfg.grasp_loss_grace_s:
                    self.failure = self.phase + ": supporting grasp lost"
                return self._chunk({arm: pose for arm, (pose, _) in measured.items()}, widths)
            self.loss_since = None

        left_watch = self._left_watch_pose(state, item["position"][1])

        if self.phase == "reject_arrival":
            speed = self.task.config.belt_speed_m_s
            raw = self._grasp_pose(item, outside=0.075, above=0.065)
            raw_y = item["position"][1] + speed * 0.22
            if raw_y < 0.04:
                track_y = max(0.01, 0.04 + 0.08 * (raw_y - 0.04))
            else:
                track_y = min(0.32, raw_y)
            safe_z = min(
                1.00,
                getattr(self.task, "safe_hover_z", lambda _s, _y, z: z)(
                    state, track_y, raw.position_m[2]
                ),
            )
            right = Pose((raw.position_m[0], track_y, safe_z), raw.orientation_wxyz)
            goals = {"left": left_watch, "right": right}
            prep_s = min(0.75, self.cfg.prepare_duration_s)
            command = self._chunk(self._motion(goals, now, prep_s), widths)
            clear_ok = getattr(self.task, "clear_to_descend", lambda _s: True)(state)
            if (
                elapsed >= prep_s
                and self.task.free_motion_seen
                and clear_ok
                and item["position"][1] >= 0.0
                and pose_close(measured["right"][0], right, 0.028, 0.18)
            ):
                self._start("reject_approach", state, measured)
            return command

        if self.phase in {"reject_approach", "reject_close"}:
            goals = {"left": left_watch, "right": self._grasp_pose(item)}
            command = self._chunk(self._motion(goals, now, 0.58), widths)
            if self.phase == "reject_approach":
                current, target = measured["right"][0], goals["right"]
                if (
                    elapsed >= 0.58
                    and abs(current.position_m[0] - target.position_m[0]) < 0.012
                    and abs(current.position_m[2] - target.position_m[2]) < 0.012
                    and abs(current.position_m[1] - item["position"][1]) < 0.022
                ):
                    self.contact_since = None
                    self._start("reject_close", state, measured)
            else:
                if grasped:
                    self.contact_since = now if self.contact_since is None else self.contact_since
                else:
                    self.contact_since = None
                if (
                    self.contact_since is not None
                    and now - self.contact_since >= self.cfg.close_dwell_s
                ):
                    self.lift = translated(measured["right"][0], (0, 0, 0.10))
                    self._start("reject_lift", state, measured)
            return command

        if self.phase == "reject_lift":
            goals = {"left": left_watch, "right": self.lift}
            command = self._chunk(self._motion(goals, now, 0.55), widths)
            if self._reached(measured, goals) and self.task.lifted(state):
                angle = self.cfg.reject_pitch_rad
                self.drop = Pose(
                    (self.cfg.reject_drop_x_m, self.cfg.reject_drop_y_m, self.cfg.reject_drop_z_m),
                    (cos(angle / 2), 0, sin(angle / 2), 0),
                )
                self._start("reject_carry", state, measured)
            return command

        if self.phase == "reject_carry":
            goals = {"left": left_watch, "right": self.drop}
            command = self._chunk(self._motion(goals, now, 0.85), widths)
            if self._reached(measured, goals):
                self._start("reject_open", state, measured)
            return command

        if self.phase == "reject_open":
            goals = {"left": left_watch, "right": self.drop}
            command = self._chunk(goals, widths)
            if (
                measured["right"][1] > self.cfg.open_width_m - 0.003
                and max(forces) < self.task.config.release_threshold_n
            ):
                angle = self.cfg.reject_pitch_rad
                self.retreat = Pose(
                    (0.18, 0.15, 1.03),
                    (cos(angle / 2), 0, sin(angle / 2), 0),
                )
                self._start("reject_clear", state, measured)
            return command

        goals = {"left": left_watch, "right": self.retreat}
        command = self._chunk(self._motion(goals, now, 0.42), widths)
        if pose_close(measured["right"][0], self.retreat, 0.025, 0.18):
            self.phase, self.done = "reject_wait_bin", True
        return command


class ParcelSortExpert:
    def __init__(self, task, base_poses):
        self.task, self.base_poses = task, base_poses
        self.controller = None
        self.last_controller = None
        self.item_id = None
        self.phase = "awaiting item"
        self.failure = None
        self.done = False
        self.serviced = set()

    def step(self, state):
        progress = state.get("native_item_progress", self.task.progress)
        if self.item_id is not None and self.controller.done:
            self.serviced.add(self.item_id)
            self.last_controller = self.controller
            self.controller, self.item_id = None, None
        if self.controller is None:
            waiting = [
                name
                for name, p in progress.items()
                if not p["done"] and p.get("bypassed_at_s") is None and name not in self.serviced
            ]
            ready = [name for name in waiting if self.task.can_prepare(state, name)]
            if not ready:
                self.done = all(p["done"] for p in progress.values())
                self.phase = "waiting for infeed" if waiting else "awaiting native judgment"
                if self.last_controller is None:
                    self.last_controller = LabelUpExpert(self.task, self.base_poses)
                return self.last_controller.hold(state)
            self.item_id = max(ready, key=lambda name: state["entities"][name]["position"][1])
            view = self.task.item_view(self.item_id)
            kind = RejectItemExpert
            if self.task.accepted(self.item_id):
                kind = (
                    ContinuousParcelFlipExpert
                    if view.config.flip_style == "continuous"
                    else ParcelHandoverExpert
                )
            self.controller = kind(view, self.base_poses)
        # Control-rate samples can miss a brief push contact. Consume the
        # native judge's physics-rate history instead of pushing a second time.
        self.task.item_view(self.item_id).native_progress = progress[self.item_id]
        command = self.controller.step(state)
        self.phase = self.item_id + ":" + self.controller.phase
        if self.controller.failure:
            self.failure = self.item_id + ":" + self.controller.failure
        return command
