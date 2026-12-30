"""Geometric dual-hand experts. Outputs are fingertip goals, never object transforms."""

from importlib.resources import files

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from ruabench.task.shared.dexterous import touching
from ruabench.task.shared.domain.dex_tea_shared import (
    CAPACITY,
    CUPS,
    POT_DEPTH,
    POT_RADIUS,
    SPOUT,
    holding_handle,
    service_grip,
)
from ruabench.task.shared.liquids import cylindrical_retained_capacity_ml


def placed(origin, rot, points):
    return {name: np.asarray(origin) + rot.apply(p) for name, p in points.items()}


def measured(item):
    return np.asarray(item["position"]), Rotation.from_matrix(item["rotation"])


def side_on(state, side, direction):
    # On both Wave01s, -X of the measured C_MC frame points out of the hand back.
    palm = Rotation.from_quat(state["robots"][side]["palm_quaternion"], scalar_first=True)
    return palm.apply((-1, 0, 0)).dot(direction) > np.cos(np.deg2rad(25))


class TeaExpert:
    route = (0, 1, 2, 1, 2, 0)
    grasp_side = "right"
    lid_digits = ("index", "middle", "thumb")

    def __init__(self):
        path = files("ruabench.task").joinpath("config", "DX-TEA-01", "handle_grasp.yaml")
        self.handle = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.phase, self.start = "approach", 0.0
        self.station = 0
        self.tilt = self.azimuth = self.roll_relief = 0.0
        self.anchor = None
        self.transport = self.left_transport = None
        self.press_since = self.lid_load = None
        self.lid_depth = 0.0
        self.middle_depth = 0.0
        self.thumb_depth = 0.0
        self.angle_trim = np.zeros(3)
        self.position_trim = np.zeros(3)
        self.spout_command = None
        self.return_attitude = None
        self.last_tripod_press = -np.inf

    @property
    def grasp_wrist(self):
        return self.handle_heading * Rotation.from_quat(self.handle["wrist_quat"])

    @property
    def lid_wrist(self):
        return self.lid_rotation * Rotation.from_euler("z", -98, degrees=True)

    @staticmethod
    def two_finger_pinch(state):
        """Both pad centres must enter the loop from -Y while the thumb bears above it."""
        pot, basis = measured(state["entities"]["pot"])
        pads = state.get("handle_pads", {})
        if not all(d in pads for d in ("thumb", "index", "middle")):
            return False
        thumb, index, middle = [
            basis.inv().apply(np.asarray(pads[d]) - pot) for d in ("thumb", "index", "middle")
        ]
        return (
            thumb[2] > 0.066
            and thumb[1] < 0.003
            and touching(state, "pot", "right", "thumb", "Handle")
            and all(
                -0.072 < tip[0] < -0.043 and 0.017 < tip[2] < 0.059 and tip[1] > 0.001
                for tip in (index, middle)
            )
            and touching(state, "pot", "right", "index", "Handle")
            and touching(state, "pot", "right", "middle", "Handle")
        )

    def _advance(self, phase, now):
        self.phase, self.start = phase, now

    def lid_tripod(self, state, *, enclose: bool = True):
        """Verify three rim contacts surrounding the lid center in its measured frame."""
        pads = state.get("lid_pads", {})
        if not all(
            digit in pads and touching(state, "lid", "left", digit, "Flange")
            for digit in self.lid_digits
        ):
            return False
        center, rotation = measured(state["entities"]["lid"])
        points = rotation.inv().apply(np.array([pads[d] for d in self.lid_digits]) - center)[:, :2]
        # Signed doubled areas in square meters. A triangle enclosing the center
        # has three equal signs. Require at least 135 mm2 of support area.
        following = np.roll(points, -1, axis=0)
        areas = points[:, 0] * following[:, 1] - points[:, 1] * following[:, 0]
        if abs(areas.sum()) <= 0.00027:
            return False
        if not enclose:
            return True
        return bool(np.all(areas > 0.0) or np.all(areas < 0.0))

    def _lid_grasp(self, state, elapsed, dt):
        origin, rot = measured(state["entities"]["pot"])
        lid = state["entities"]["lid"]
        force = lid["support_contact_n"].get("pot", 0)
        # Press three points around the knob and increase the load as the pot tips.
        support = 1.85 + 0.35 * np.clip((self.tilt - 25) / 35, 0, 1)
        if self.station in (2, 3):
            support = 1.95 + 0.35 * np.clip((self.tilt - 25) / 40, 0, 1)
        elif self.station == 4:
            support = 1.75 + 0.25 * np.clip((self.tilt - 35) / 35, 0, 1)
        elif self.station == 5:
            support = (1.55 if self.phase == "aim" else 1.95) + 0.35 * np.clip(
                (self.tilt - 35) / 40, 0, 1
            )
        if self.station >= 1 and self.phase == "aim":
            support = 1.95
        if self.station == 0 and self.phase == "pour":
            support += 0.35
        if self.phase == "pour" and self.station in (3, 4):
            support += 0.70
        approach = np.clip(1 - (elapsed - 0.3) / 1.9, 0, 1)
        approach_z = approach * approach
        if approach == 0:
            # Balance the middle finger and thumb against the index contact on the rim.
            index_on = touching(state, "lid", "left", "index", "Flange")
            middle_on = touching(state, "lid", "left", "middle", "Flange")
            thumb_on = touching(state, "lid", "left", "thumb")
            self.middle_depth = np.clip(
                self.middle_depth + 0.010 * dt * (int(index_on) - int(middle_on)), -0.010, 0.010
            )
            self.thumb_depth = np.clip(
                self.thumb_depth + 0.010 * dt * (int(index_on) - int(thumb_on)), -0.012, 0.012
            )
            self.lid_load = force if self.lid_load is None else 0.25 * self.lid_load + 0.75 * force
            if self.station == 0 and self.phase == "press_lid":
                gain_d, dn_rate, up_rate = 0.006, -0.008, 0.008
            elif self.phase == "right":
                gain_d, dn_rate, up_rate = 0.0015, -0.0050, 0.0040
            elif self.station == 0 and self.phase == "aim":
                gain_d, dn_rate, up_rate = 0.0050, -0.0070, 0.0100
            else:
                gain_d, dn_rate, up_rate = 0.0032, -0.0070, 0.0075
            ld_hi = 0.0045 if self.station == 5 else 0.020
            ld_lo = -0.036 if self.station == 5 else -0.024
            self.lid_depth = np.clip(
                self.lid_depth + dt * np.clip(gain_d * (support - self.lid_load), dn_rate, up_rate),
                ld_lo,
                ld_hi,
            )
        # Follow the measured knob and lead its travel slightly as the pot moves.
        shift = np.zeros(3)
        self.lid_rotation = rot
        if self.phase in ("lift", "aim", "pour", "right"):
            _, cmd, att = self.transport
            lead_k = 0.45 if self.phase == "right" else 0.32
            shift = np.clip(
                lead_k * (cmd + att.apply([0, 0, 0.064]) - origin - rot.apply([0, 0, 0.064])),
                -0.008,
                0.008,
            )
        k_rel = 0.00025 if (self.station == 0 and self.phase == "press_lid") else 0.00050
        relief = np.clip(k_rel * (force - support), -0.0012, 0.0045) if approach == 0 else 0.0
        follow_active = self.phase == "right" or (
            self.station == 0 and self.phase in ("lift", "aim")
        )
        right_press = (
            -0.0036 * np.clip(1.0 - force / 1.8, 0.0, 1.0)
            if (follow_active and approach == 0)
            else 0.0
        )
        target = (
            origin
            + rot.apply([-0.01, -0.015, 0.073 + relief + right_press - self.lid_depth])
            + shift
            + [0, 0, 0.115 * approach_z + 0.095 * np.clip(1 - state["sim_time_s"] / 2.0, 0, 1)]
        )
        # Recenter the flange under the pads when it starts to slide on the seat.
        offset = rot.inv().apply(np.asarray(lid["position"]) - origin) - [0.0, 0.0, 0.064]
        if self.phase in ("lift", "aim", "pour", "right"):
            rec_k = 1.4 if (self.station == 5 and self.phase == "pour") else 0.9
            rec_c = 0.010 if (self.station == 5 and self.phase == "pour") else 0.0045
            target += rot.apply(np.r_[-rec_k * np.clip(offset[:2], -rec_c, rec_c), 0.0])
        if self.station >= 4 and self.phase == "pour":
            weight = np.clip((self.tilt - 54.0) / 22.0, 0.0, 1.0) * (
                1.25 if self.station == 5 else 1.0
            )
            target += rot.apply(weight * np.array([0.0, 0.0015, -0.0027]))
        return {"index": target}

    @staticmethod
    def _angle_for_volume(retained, *, pouring=True):
        low, high = 0.0, 90.0
        for _ in range(12):
            angle = (low + high) / 2
            rot = Rotation.from_euler("y", angle, degrees=True)
            if (
                cylindrical_retained_capacity_ml(
                    rot.as_matrix(), radius=POT_RADIUS, height=POT_DEPTH
                )
                > retained
            ):
                low = angle
            else:
                high = angle
        return high if pouring else low

    def _pour(self, state, rotation, spout, cup, dt):
        now = state["sim_time_s"]
        remaining = state["tea"]["remaining_ml"]
        volume = state["tea"]["cup_ml"][self.route[self.station]]
        target = (CAPACITY / 6 if self.station < 3 else CAPACITY / 3) - 0.3
        # Compensate for the different steeping times of the first and second visits.
        target += {2: 1.25, 3: 0.65, 4: 0.65}.get(self.station, 0.0)
        centered = np.linalg.norm((spout - cup)[:2]) < (0.008 if self.station == 5 else 0.012)
        # Turn the handle wrist toward the row before opening the first pour.
        self.azimuth += np.clip(40 - self.azimuth, -18 * dt, 18 * dt)
        aligned = (
            abs(self.azimuth - 40) < 1.0
            and abs(
                (self.pour_heading.inv() * rotation).as_euler("ZYX", degrees=True)[0] - self.azimuth
            )
            < 10.0
        )
        if (
            self.phase == "aim"
            and (self.station or aligned)
            and centered
            and spout[2] > cup[2] + 0.062
        ):
            if self.station == len(self.route) - 1:
                self.target_tilt = 92.0
                self.tilt = np.degrees(np.arccos(np.clip(rotation.as_matrix()[2, 2], -1.0, 1.0)))
                self.final_nominal = self.last_nominal
            else:
                self.target_tilt = self._angle_for_volume(remaining - max(0.0, target - volume))
            self._advance("pour", now)
        tilt_measured = np.degrees(np.arccos(np.clip(rotation.as_matrix()[2, 2], -1.0, 1.0)))
        tripod = state["entities"]["lid"]["support_contact_n"].get("pot", 0.0) >= 0.35
        if tripod:
            self.last_tripod_press = now
        tripod_recent = tripod or (now - self.last_tripod_press <= 0.12)
        if self.phase == "pour":
            cutoff = {0: 2.0, 1: 3.6, 2: 4.8, 3: 1.2, 4: 0.9}.get(self.station, 3.0)
            if volume >= target - cutoff and self.station < len(self.route) - 1:
                # Keep the outlet over this cup until the measured vessel has tipped back.
                self.travel_tilt = max(
                    0.0,
                    min(
                        tilt_measured - 10.0,
                        self._angle_for_volume(remaining + 16.0, pouring=False),
                    ),
                )
                self.flow_stopped_since = None
                self._advance("right", now)
            elif (
                service_grip(state) and tripod_recent and np.linalg.norm((spout - cup)[:2]) < 0.013
            ):
                rate = 8.5 if self.station == 5 and self.tilt > 62 else 10.0
                if self.station == 5 and remaining < 6:
                    rate += 2.0 * np.clip((6 - remaining) / 3.0, 0, 1)
                    if remaining < 0.05:
                        rate = 0.0
                if self.station == 3:
                    rate *= 0.70
                elif self.station == 4:
                    rate *= 0.78
                limit = self.target_tilt + 1.0
                if self.station >= 3 and self.tilt > self.target_tilt - 1.0:
                    limit += 6.0
                    rate = min(rate, 4.0)
                self.tilt = min(limit, self.tilt + rate * dt)
        if self.phase == "right":
            target_right = max(0.0, self.travel_tilt - 5.5)
            self.tilt = max(min(self.tilt, target_right), self.tilt - 17.0 * dt)
            capacity = cylindrical_retained_capacity_ml(
                rotation.as_matrix(), radius=POT_RADIUS, height=POT_DEPTH
            )
            lid_seated = (
                self.station < 2
                or (
                    state["entities"]["lid"]["support_contact_n"].get("pot", 0.0) >= 0.12
                    and (self.lid_load or 0.0) >= 0.25
                )
                or (self.station == 4 and now - self.start >= 1.2)
            )
            tol = 2.8 if self.station >= 2 else 2.2
            if (
                tilt_measured <= self.travel_tilt + tol
                and capacity > remaining + 12.5
                and lid_seated
            ):
                if self.flow_stopped_since is None:
                    self.flow_stopped_since = now
                elif now - self.flow_stopped_since >= 0.10:
                    if self.station == 4:
                        self.return_attitude = self.last_nominal
                        self.return_origin = self.spout_command.copy()
                        self.return_start = now
                    self.station += 1
                    self._advance("aim", now)
            else:
                self.flow_stopped_since = None
        # Keep the outlet above the cup while the handle wrist rolls into the pour.
        end = np.clip((self.tilt - 51) / 28, 0, 1) if self.station == 5 else 0.0
        bank = np.deg2rad(2 * end + 12 - self.roll_relief * 0.1)
        tail = np.clip((self.tilt - 50.0) / 25.0, 0, 1) if self.station == 5 else 0.0
        bank += np.deg2rad(32 * tail)
        axis = np.array([np.sin(bank), np.cos(bank), 0.0])
        desired = (
            self.pour_heading
            * Rotation.from_euler(
                "z", self.azimuth + self.roll_relief - 8 * end - 40 * tail, degrees=True
            )
            * Rotation.from_rotvec(np.deg2rad(self.tilt) * axis)
        )
        if self.return_attitude is not None:
            fraction = 0.0 if self.phase == "aim" else np.clip((now - self.start) / 0.95, 0.0, 1.0)
            turn = (desired * self.return_attitude.inv()).as_rotvec()
            desired = Rotation.from_rotvec(fraction * turn) * self.return_attitude
            if fraction >= 1:
                self.return_attitude = None
        if self.station == 5 and self.phase == "pour":
            # Limit the angular speed as the lid approaches vertical.
            change = (desired * self.final_nominal.inv()).as_rotvec()
            fraction = min(1.0, np.radians(12.2) * dt / max(1e-8, np.linalg.norm(change)))
            desired = Rotation.from_rotvec(fraction * change) * self.final_nominal
            self.final_nominal = desired
        self.last_nominal = desired
        return desired

    def _track_spout(self, spout, outlet, dt):
        if self.spout_command is None:
            self.spout_command = spout.copy()
            self.previous_spout = spout
            self.spout_velocity = np.zeros(3)
            self.position_trim = np.zeros(3)
        if self.station == 5 and self.phase == "aim" and self.return_attitude is not None:
            t = np.clip((self.observed_time - self.return_start) / 2.2, 0.0, 1.0)
            progress = (
                t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
            )  # Zero velocity and acceleration at both ends.
            outlet = self.return_origin + progress * (outlet - self.return_origin)
        delta = outlet - self.spout_command
        tr_spd = (
            0.075
            if (self.station == 5 and self.phase == "aim")
            else (0.05 if self.station >= 3 else 0.063)
        )
        self.spout_command += delta * min(1.0, tr_spd * dt / max(1e-8, np.linalg.norm(delta)))
        decay = 0.65 ** (dt / 0.02)
        self.spout_velocity = (
            decay * self.spout_velocity + (1.0 - decay) * (spout - self.previous_spout) / dt
        )
        self.previous_spout = spout
        error = self.spout_command - spout
        self.position_trim = np.clip(self.position_trim + 3.0 * dt * error, -0.055, 0.055)
        correction = np.clip(
            0.8 * error + self.position_trim - 0.08 * self.spout_velocity, -0.07, 0.07
        )
        return self.spout_command + correction

    def step(self, state, dt):
        now = state["sim_time_s"]
        self.rebind = False
        self.observed_time = now
        age = now - self.start
        origin, rotation = measured(state["entities"]["pot"])
        if self.anchor is None:
            self.pickup = self.anchor = origin.copy()
            self.handle_heading = Rotation.from_euler("z", rotation.as_euler("ZYX")[0])
        back = self.grasp_wrist.apply((0, 0, 1))
        if self.phase in ("approach", "descend", "grip"):
            goals = {"right": {}, "left": self._lid_grasp(state, 0, dt)}
            if self.phase == "approach" and age > 3.8 and side_on(state, "right", back):
                self._advance("descend", now)
            elif self.phase == "descend" and age > 1.65:
                self._advance("grip", now)
            elif (
                self.phase == "grip"
                and age > 0.85
                and holding_handle(state)
                and self.two_finger_pinch(state)
                and side_on(state, "right", back)
            ):
                self.anchor, self.pick_rotation = origin.copy(), rotation
                self.pour_heading = Rotation.from_euler("z", rotation.as_euler("ZYX")[0])
                self._advance("press_lid", now)
            return goals

        if self.phase == "press_lid":
            left = self._lid_grasp(state, max(0.0, age - dt), dt)
            err_loc = (rotation.inv() * self.pour_heading).as_rotvec()
            self.angle_trim = np.clip(self.angle_trim + 0.60 * dt * err_loc, -0.35, 0.35)
            hold_att = self.pour_heading * Rotation.from_rotvec(
                np.clip(0.35 * err_loc + self.angle_trim, -0.40, 0.40)
            )
            self.transport = ("pot", self.anchor, hold_att)
            ready = (
                service_grip(state)
                and side_on(state, "right", back)
                and side_on(state, "left", (0, 0, 1))
                and self.two_finger_pinch(state)
                and self.lid_tripod(state)
                and state["entities"]["lid"]["support_contact_n"].get("pot", 0.0) >= 0.35
                and not any(
                    touching(state, "pot", "left", finger, "Spout")
                    for finger in ("index", "middle", "ring", "pinky", "thumb")
                )
            )
            if ready:
                if self.press_since is None:
                    self.press_since = now
                elif now - self.press_since >= 0.16:
                    # Hold the loaded handle upright before lifting.
                    self.anchor = origin.copy()
                    self.pick_rotation = self.pour_heading
                    self.press_since = None
                    if age >= 3.5 + dt:
                        self.rebind = True
                        self.angle_trim = np.zeros(3)
                        self._advance("lift", now)
                        return {"right": {}, "left": left}
            else:
                self.press_since = None
            return {"right": {}, "left": left}

        cup = np.asarray(state["entities"][CUPS[self.route[self.station]]]["position"])
        spout = origin + rotation.apply(SPOUT)
        lifting = self.phase == "lift"
        if lifting:
            attitude = self.pick_rotation
            goal = self.anchor.copy()
            goal[2] += min(0.040, 0.020 * age)

            if origin[2] > self.anchor[2] + 0.018:
                self._advance("aim", now)
        else:
            attitude = self._pour(state, rotation, spout, cup, dt)
        error_loc = (rotation.inv() * attitude).as_rotvec()
        if self.station == 0 and self.phase in ("lift", "aim"):
            self.angle_trim[:2] = np.clip(
                0.96 * self.angle_trim[:2] + 0.65 * dt * error_loc[:2], -0.24, 0.24
            )
            self.angle_trim[2] = np.clip(self.angle_trim[2] + 0.65 * dt * error_loc[2], -0.45, 0.45)
        else:
            self.angle_trim = np.clip(self.angle_trim + 0.65 * dt * error_loc, -0.45, 0.45)
        attitude = attitude * Rotation.from_rotvec(
            np.clip(0.35 * error_loc + self.angle_trim, -0.55, 0.55)
        )
        if lifting:
            self.position_trim = np.clip(
                self.position_trim + 1.6 * dt * (goal - origin), -0.04, 0.04
            )
            goal += self.position_trim
        else:
            cup = np.asarray(state["entities"][CUPS[self.route[self.station]]]["position"])
            height = 0.105 - 0.016 * np.clip((self.tilt - 40) / 25, 0, 1)
            if self.station == 5:
                height += 0.007 * np.clip((self.tilt - 43) / 26, 0, 1)
            goal = self._track_spout(spout, cup + [0, 0, height], dt) - attitude.apply(SPOUT)
        self.transport = ("pot", goal, attitude)
        return {"right": {}, "left": self._lid_grasp(state, 5.0, dt)}
