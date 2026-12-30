"""Position IK for calibrated Sharpa fingertip pads, sharing the robot's URDF and joint order."""

from itertools import product
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class FingerIK:
    def __init__(self, side, robot):
        model = robot.model
        asset = Path(model["usd_path"]).with_suffix(".urdf")
        self.model = pin.buildModelFromUrdf(str(asset))
        self.data = self.model.createData()
        self.base = np.asarray(robot.description()["base_pose"]["position_m"])
        self.names = list(model["arm_joint_names"]) + list(model["finger_joint_names"])
        self.order = np.array(
            [self.model.joints[self.model.getJointId(n)].idx_q for n in self.names]
        )
        self.q = pin.neutral(self.model)
        self.q[self.order] = [model["default_joint_positions"][n] for n in self.names]
        self.rest = self.q.copy()
        self.home = self.q.copy()
        for n, idx in zip(self.names, self.order):
            if "ring_" in n or "pinky_" in n:
                self.rest[idx] = 0.65 if n.endswith(("FE", "PIP", "DIP")) else 0.0
            elif n.endswith(("PIP", "DIP", "MCP_FE")):
                self.rest[idx] = 0.35
            elif "thumb_CMC_FE" in n:
                self.rest[idx] = 0.8
        self.home_rest = self.rest.copy()
        self.side = side
        self.goal = {}
        self.clearance_posture = None
        self.turn_frame = None
        self.spin_wrist = None
        self.regrasp_start = None
        self.brace_rest = None
        self.lid_load = None
        self.lid_depth = 0.0
        self.carry_frame = None
        self.retreat_origin = None
        self.lo = self.model.lowerPositionLimit.copy() + 1e-5
        self.hi = self.model.upperPositionLimit.copy() - 1e-5

    def _clear_jar_neck(self, item):
        """Find free-digit postures outside the swept volume beneath a seated cap."""
        centre = np.asarray(item["position"]) - self.base
        inv = Rotation.from_matrix(item["rotation"]).inv()
        choices = []
        for digit, indices in (("ring", self.order[19:23]), ("pinky", self.order[23:])):
            frames = [
                self.model.getFrameId(f"{self.side}_{digit}_{suffix}")
                for suffix in ("MP", "DP", "elastomer")
            ]
            old = self.q[indices].copy()
            best = -np.inf
            for flex, abduct, pip, dip in product(
                (0.0, 0.6, 1.3), (-0.45, 0.0, 0.45), (0.0, 0.8, 1.6), (0.0, 1.2)
            ):
                angles = np.clip(
                    [*old[:-4], flex, abduct, pip, dip], self.lo[indices], self.hi[indices]
                )
                q = self.q.copy()
                q[indices] = angles
                pin.framesForwardKinematics(self.model, self.data, q)
                points = [self.data.oMf[f].translation.copy() for f in frames]
                points.append(self.data.oMf[frames[-1]].act(np.array([0.0, -0.018, 0.0])))
                local = inv.apply(np.asarray(points) - centre)
                distance = np.maximum(
                    np.linalg.norm(local[:, :2], axis=1) - 0.046, local[:, 2] - 0.013
                )
                score = np.min(distance) - 0.001 * np.linalg.norm(angles - old)
                if score > best:
                    best = score
                    chosen = angles
            choices.append((indices, chosen))
        return choices

    def press_tea_lid(self, goal, attitude, dt, middle_depth, thumb_depth):
        """Spread three fingertips around the knob and press on the flange."""
        finger = self.order[6:]
        if not hasattr(self, "tea_rest"):
            self.tea_rest = self.home.copy()
            for n, idx in zip(self.names[6:], finger):
                digit, joint = n.split("_", 2)[1:]
                if digit == "index":
                    value = {"MCP_FE": 0.68, "PIP": 0.83, "DIP": 0.48}.get(joint, 0.0)
                elif digit == "thumb":
                    value = {"CMC_FE": 1.0, "MCP_FE": 0.8, "IP": 0.70}.get(joint, 0.0)
                else:
                    value = 0.23 if joint in ("MCP_FE", "PIP", "DIP") else 0.0
                self.tea_rest[idx] = np.clip(value, self.lo[idx], self.hi[idx])
        # Flex the two independently adjustable fingertips about the index anchor.
        for digit, reference, slope, depth in (
            (
                "middle",
                [0.79596, 0.07349, 1.1387, 0.16225],
                [19.1, -1.9, -28.9, -8.4],
                middle_depth,
            ),
            (
                "thumb",
                [0.92726, -0.27471, 0.83106, -0.0626, 0.76084],
                [7.9, -0.6, -14.2, -6.0, -9.0],
                thumb_depth,
            ),
        ):
            joints = [j for name, j in zip(self.names, self.order) if "_" + digit + "_" in name]
            self.tea_rest[joints] = np.clip(
                np.array(reference) + depth * np.array(slope), self.lo[joints], self.hi[joints]
            )
        self.q[finger] += np.clip(self.tea_rest[finger] - self.q[finger], -2.5 * dt, 2.5 * dt)
        pin.framesForwardKinematics(self.model, self.data, self.q)
        wrist = self.data.oMf[self.model.getFrameId("link6")]
        tip = self.data.oMf[self.model.getFrameId("left_index_elastomer")]
        lever = wrist.actInv(tip.act(np.array([0, -0.018, 0])))
        return self._track_object(
            lever, np.eye(3), goal - self.base, attitude.as_matrix(), dt, keep_upright=False
        )

    def grasp_tea_handle(self, expert, dt):
        """Insert the index and middle pads through the loop, then close the thumb from outside."""
        cfg = expert.handle
        now = expert.observed_time
        age = now - expert.start
        phase = expert.phase
        open_q = np.asarray(cfg["open"])
        closed_q = np.asarray(cfg["closed"])
        wrist = expert.handle_heading * Rotation.from_quat(cfg["wrist_quat"])
        center = expert.pickup + expert.handle_heading.apply(cfg["wrist_xyz"])
        if not hasattr(self, "tea_entry"):
            saved = self.q.copy()
            self.q[self.order] = open_q
            self._move_wrist(
                center + expert.handle_heading.apply([0, -0.090, 0.075]) - self.base,
                wrist.as_matrix(),
                10.0,
            )
            self.tea_entry = self.q[self.order].copy()
            self.q = saved
        if phase == "approach" and age < 2.65:
            self.q[self.order] += np.clip(self.tea_entry - self.q[self.order], -1.8 * dt, 1.8 * dt)
        else:
            down = np.clip(1 - (age - 2.65) / 0.85, 0, 1) if phase == "approach" else 0
            side = (
                1.0
                if phase == "approach"
                else np.clip(1 - age / 1.5, 0, 1)
                if phase == "descend"
                else 0.0
            )
            close = (
                np.clip(age / 0.7, 0, 1)
                if phase == "grip"
                else (1.0 if phase == "press_lid" else 0.0)
            )
            finger_goal = open_q[6:] * (1 - close) + closed_q[6:] * close
            self.q[self.order[6:]] += np.clip(
                finger_goal - self.q[self.order[6:]], -2.5 * dt, 2.5 * dt
            )
            self._move_wrist(
                center
                + expert.handle_heading.apply([0, -0.090 * side + 0.0009 * close, 0.075 * down])
                - self.base,
                wrist.as_matrix(),
                dt,
            )
        return self.q[self.order].tolist()

    def tea_pinch_effort(self, robot, state, rot, closure, preload, pitch_error=0.0):
        """Convert opposing pad forces in the pot frame to measured-joint torques."""
        # The two fingers push up and outward against the loop, opposed by the thumb.
        strength = 1.0 + 1.4 * preload
        forces = {
            "thumb": strength * np.array([1.3, 1.8, -3.5]),
            "index": strength * np.array([-0.6, -1.2, 3.7]),
            "middle": strength * np.array([-1.6, -0.8, 1.0]),
        }
        # Support the moment about the handle created by gravity and the lid hand.
        couple = preload * np.clip(2.8 + 8 * pitch_error, -1.0, 6.0)
        forces["thumb"] += np.array([-couple, 1.1 * preload, 0.0])
        forces["index"] += np.array([couple * 0.45, -1.1 * preload * 0.45, 0.0])
        forces["middle"] += np.array([couple * 0.55, -1.1 * preload * 0.55, 0.0])
        return (closure * self._tea_pad_efforts(robot, state, rot, forces)).tolist()

    def tea_lid_effort(self, robot, state, rot, load):
        """Distribute normal force across all three distal pads."""
        normal = np.array([0.0, 0.0, -load])
        return self._tea_pad_efforts(
            robot, state, rot, {"index": normal, "middle": normal, "thumb": normal}
        ).tolist()

    def _tea_pad_efforts(self, robot, state, rot, forces):
        finger = self.order[6:]
        actual = self.q.copy()
        actual[self.order[:6]] = np.asarray(state["joint_pos"])[list(robot.arm_ids)]
        actual[finger] = state["hand_joint_pos"]
        pin.computeJointJacobians(self.model, self.data, actual)
        pin.updateFramePlacements(self.model, self.data)
        effort = np.zeros(len(finger))
        for digit, force in forces.items():
            fid = self.model.getFrameId(f"{self.side}_{digit}_elastomer")
            jac = pin.getFrameJacobian(self.model, self.data, fid, pin.LOCAL_WORLD_ALIGNED)
            offset = self.data.oMf[fid].rotation @ np.array(
                [0.0, -0.021 if digit == "thumb" else -0.018, 0.0]
            )
            linear = jac[:3] - pin.skew(offset) @ jac[3:]
            effort += linear[:, finger].T @ rot.apply(force)
        return np.clip(effort, -0.5, 0.5)

    def carry_pot(self, origin, rotation, xyz, attitude, dt):
        """Move both preloaded grasps about the same pot frame within arm joint limits."""
        if self.carry_frame is None:
            pin.framesForwardKinematics(self.model, self.data, self.q)
            frame = self.data.oMf[self.model.getFrameId("link6")]
            wrist = Rotation.from_matrix(frame.rotation)
            self.carry_frame = (
                wrist.inv().apply(origin - frame.translation - self.base),
                (wrist.inv() * rotation).as_matrix(),
            )
            self.object_command = origin.copy()
            self.rotation_command = rotation
        delta = xyz - self.object_command
        self.object_command += delta * min(1.0, 0.075 * dt / max(1e-8, np.linalg.norm(delta)))
        turn = (attitude * self.rotation_command.inv()).as_rotvec()
        turn *= min(1.0, 0.6 * dt / max(1e-8, np.linalg.norm(turn)))
        self.rotation_command = Rotation.from_rotvec(turn) * self.rotation_command
        return self._track_object(
            *self.carry_frame,
            self.object_command - self.base,
            self.rotation_command.as_matrix(),
            dt,
            keep_upright=False,
        )

    def recover_tea_thumb(self, robot, state, origin, rotation, dt):
        """Keep the loaded thumb pad against the upper rail using measured joint positions."""
        finger = self.order[6:]
        actual = self.q.copy()
        actual[self.order[:6]] = np.asarray(state["joint_pos"])[list(robot.arm_ids)]
        actual[finger] = state["hand_joint_pos"]
        pin.computeJointJacobians(self.model, self.data, actual)
        pin.updateFramePlacements(self.model, self.data)
        if not hasattr(self, "loaded_posture"):
            self.loaded_posture = self.q.copy()
        digit = "thumb"
        goal = [-0.059, -0.002, 0.070]
        indices = [j for n, j in zip(self.names, self.order) if f"_{digit}_" in n]
        fid = self.model.getFrameId(f"right_{digit}_elastomer")
        frame = self.data.oMf[fid]
        lever = frame.rotation @ np.array([0.0, -0.021 if digit == "thumb" else -0.018, 0.0])
        offset = origin + rotation.apply(goal) - (self.base + frame.translation + lever)
        if np.linalg.norm(offset) < 0.002:
            return self.q[self.order].tolist()
        jac = pin.getFrameJacobian(self.model, self.data, fid, pin.LOCAL_WORLD_ALIGNED)
        pad_jac = (jac[:3] - pin.skew(lever) @ jac[3:])[:, indices]
        increment = pad_jac.T @ np.linalg.solve(pad_jac @ pad_jac.T + 0.00005 * np.eye(3), offset)
        step = np.clip(3 * dt * increment, -1.1 * dt, 1.1 * dt)
        lo = np.maximum(self.lo[indices], self.loaded_posture[indices] - 0.45)
        hi = np.minimum(self.hi[indices], self.loaded_posture[indices] + 0.45)
        self.q[indices] = np.clip(self.q[indices] + step, lo, hi)
        return self.q[self.order].tolist()

    def _track_object(self, lever, local, goal, desired, dt, *, keep_upright):
        frame = self.model.getFrameId("link6")
        rotation_weight = 0.012 if keep_upright else 0.10
        joint_weight = 0.0005 if keep_upright else 0.0007
        arm = self.order[:6]
        old = self.q[arm].copy()
        q = self.q.copy()

        def residual(x):
            q[arm] = x
            pin.framesForwardKinematics(self.model, self.data, q)
            wrist = self.data.oMf[frame]
            basis = wrist.rotation @ local
            return np.r_[
                wrist.act(lever) - goal,
                0.12 * (basis[:, 2] - desired[:, 2]) if keep_upright else np.empty(0),
                rotation_weight * pin.log3(desired.T @ basis),
                joint_weight * (x - old),
            ]

        def jacobian(x):
            q[arm] = x
            pin.computeJointJacobians(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
            wrist = self.data.oMf[frame]
            basis = wrist.rotation @ local
            j = pin.getFrameJacobian(self.model, self.data, frame, pin.LOCAL_WORLD_ALIGNED)[:, arm]
            return np.vstack(
                (
                    j[:3] - pin.skew(wrist.rotation @ lever) @ j[3:],
                    -0.12 * pin.skew(basis[:, 2]) @ j[3:] if keep_upright else np.empty((0, 6)),
                    rotation_weight * pin.Jlog3(desired.T @ basis) @ basis.T @ j[3:],
                    joint_weight * np.eye(6),
                )
            )

        bounds = (
            np.maximum(self.lo[arm], old - 1.6 * dt),
            np.minimum(self.hi[arm], old + 1.6 * dt),
        )
        self.q[arm] = least_squares(
            residual, old, jac=jacobian, bounds=bounds, max_nfev=12 if keep_upright else 14
        ).x
        return self.q[self.order].tolist()

    def carry(self, robot, item, xyz, orientation, dt, keep_fingers=False, brace=False):
        """Move the measured wrist with the grasp, retaining the finger drive preload."""
        self.goal.clear()
        obj = Rotation.from_matrix(item["rotation"])
        frame = self.model.getFrameId("link6")
        pin.framesForwardKinematics(self.model, self.data, self.q)
        cmd = self.data.oMf[frame]
        # Bound the motion at the held object's centre, including the wrist lever arm.
        # A stationary target at grasp onset must preserve every preloaded joint drive.
        if self.carry_frame is None:
            self.carry_frame = (
                obj.inv().apply(cmd.translation + self.base - item["position"]),
                obj.inv() * Rotation.from_matrix(cmd.rotation),
            )
            self.object_command = np.array(item["position"])
            self.rotation_command = obj
        lever, local_wrist = self.carry_frame
        translation = np.asarray(xyz) - self.object_command
        self.object_command += translation * min(
            1.0, 0.085 * dt / max(np.linalg.norm(translation), 1e-8)
        )
        delta = (orientation * self.rotation_command.inv()).as_rotvec()
        delta *= min(1.0, 0.75 * dt / max(np.linalg.norm(delta), 1e-8))
        self.rotation_command = Rotation.from_rotvec(delta) * self.rotation_command
        target = self.object_command + self.rotation_command.apply(lever) - self.base
        rot = (self.rotation_command * local_wrist).as_matrix()
        self._move_wrist(target, rot, dt)
        if self.side == "left":
            if brace:
                self._brace_jar(robot, item, dt)
            else:
                self.brace_rest = None
            return self.q[self.order].tolist()
        if keep_fingers:
            return self.q[self.order].tolist()
        if self.clearance_posture is None:
            self.clearance_posture = self._clear_jar_neck(item)
        for ids, wanted in self.clearance_posture:
            self.q[ids] += np.clip(wanted - self.q[ids], -1.3 * dt, 1.3 * dt)
            self.rest[ids] = wanted
        return self.q[self.order].tolist()

    def translate_wrist(self, displacement, dt):
        """Back away with the released fingers held in their current posture."""
        if self.retreat_origin is None:
            self.goal.clear()
            self.turn_frame = None
            self.carry_frame = None
            pin.framesForwardKinematics(self.model, self.data, self.q)
            frame = self.data.oMf[self.model.getFrameId("link6")]
            self.retreat_origin = (frame.translation.copy(), frame.rotation.copy())
        start, orientation = self.retreat_origin
        self._move_wrist(start + displacement, orientation, dt)
        return self.q[self.order].tolist()

    def return_home(self, speed, dt):
        self.goal.clear()
        self.turn_frame = self.carry_frame = self.spin_wrist = None
        self.regrasp_start = self.brace_rest = None
        self.rest = self.home_rest.copy()
        self.q += np.clip(self.home - self.q, -speed * dt, speed * dt)
        return self.q[self.order].tolist()

    def _brace_jar(self, robot, jar, dt):
        """Maintain opposition as the torque on the held glass jar changes."""
        if self.brace_rest is None:
            self.brace_rest = self.q.copy()
        axis = np.array(jar["rotation"])[:, 2]
        center = np.array(jar["position"])
        forces = jar["arm_contact_force_n"]["left"]["finger_forces_n"]
        for digit in ("thumb", "index"):
            name = f"left_{digit}_elastomer"
            frame = robot.frame_pose(name)
            offset = np.array([0.0, -0.021 if digit == "thumb" else -0.018, 0.0])
            pad = np.array(frame[:3]) + Rotation.from_quat(frame[3:], scalar_first=True).apply(
                offset
            )
            normal = pad - center
            normal -= normal.dot(axis) * axis
            force = sum(v for link, v in forces.items() if f"_{digit}_" in link)
            step = np.clip(0.00024 * (5.0 - force), -0.00035, 0.0015)
            delta = -step * normal / max(0.001, np.linalg.norm(normal))
            indices = np.array(
                [i for joint, i in zip(self.names, self.order) if f"_{digit}_" in joint]
            )
            fid = self.model.getFrameId(name)
            pin.computeJointJacobians(self.model, self.data, self.q)
            pin.updateFramePlacements(self.model, self.data)
            jac = pin.getFrameJacobian(self.model, self.data, fid, pin.LOCAL_WORLD_ALIGNED)
            jac = (jac[:3] - pin.skew(self.data.oMf[fid].rotation @ offset) @ jac[3:])[:, indices]
            correction = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(3) * 0.00005, delta)
            self.q[indices] = np.clip(
                self.q[indices] + np.clip(correction, -1.125 * dt, 1.125 * dt),
                np.maximum(self.lo[indices], self.brace_rest[indices] - 0.32),
                np.minimum(self.hi[indices], self.brace_rest[indices] + 0.32),
            )

    def _move_wrist(self, target, rot, dt):
        indices = self.order[:6]
        frame = self.model.getFrameId("link6")
        q = self.q.copy()

        def err(arm):
            q[indices] = arm
            pin.framesForwardKinematics(self.model, self.data, q)
            pose = self.data.oMf[frame]
            return np.r_[pose.translation - target, 0.12 * pin.log3(rot.T @ pose.rotation)]

        def jac(arm):
            q[indices] = arm
            pin.computeJointJacobians(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
            j = pin.getFrameJacobian(self.model, self.data, frame, pin.LOCAL_WORLD_ALIGNED)
            return np.vstack(
                [
                    j[:3],
                    0.12
                    * pin.Jlog3(rot.T @ self.data.oMf[frame].rotation)
                    @ self.data.oMf[frame].rotation.T
                    @ j[3:],
                ]
            )[:, indices]

        old = self.q[indices].copy()
        solved = least_squares(
            err, old, jac=jac, bounds=(self.lo[indices], self.hi[indices]), max_nfev=10
        ).x
        self.q[indices] = old + np.clip(solved - old, -1.6 * dt, 1.6 * dt)

    def _grasp_frame(self, origin, rotation):
        pin.framesForwardKinematics(self.model, self.data, self.q)
        wrist = self.data.oMf[self.model.getFrameId("link6")]
        pads = {}
        for digit in ("thumb", "index", "middle"):
            frame = self.data.oMf[self.model.getFrameId(f"{self.side}_{digit}_elastomer")]
            center = (
                frame.act(np.array([0.0, -0.021 if digit == "thumb" else -0.018, 0.0])) + self.base
            )
            pads[digit] = rotation.inv().apply(center - origin)
        self.goal.clear()
        return pads, rotation.inv() * Rotation.from_matrix(wrist.rotation)

    def turn_cap(self, seat, jar_rotation, angle, opening, rise, dt):
        self.spin_wrist = None
        # Preserve drive preload at insertion, then turn the fingertips relative to the palm.
        if self.turn_frame is None:
            self.turn_frame = self._grasp_frame(seat, jar_rotation)
            self.turn_rest = self.q.copy()
        pads, local_wrist = self.turn_frame
        turn = Rotation.from_euler("z", angle, degrees=True)
        goals = {}
        for digit, point in pads.items():
            offset = point.copy()
            offset[:2] += opening * point[:2] / max(0.001, np.linalg.norm(point[:2]))
            offset[2] += rise
            goals[digit] = seat + jar_rotation.apply(turn.apply(offset))
        attitude = jar_rotation * Rotation.from_euler("z", angle * 0.15, degrees=True) * local_wrist
        return self.solve(goals, dt, attitude=attitude)

    def spin_cap(
        self, robot, seat, jar_rotation, cap, dt, *, now, gripped, regrasp_angle, regrasp_fraction
    ):
        """Roll the rim with bounded tangential steps measured at the silicone pads."""
        center = np.asarray(cap["position"])
        relative = jar_rotation.inv() * Rotation.from_matrix(cap["rotation"])
        angle = relative.as_euler("ZYX", degrees=True)[0]
        if (
            regrasp_angle is not None
            and angle >= regrasp_angle
            and not gripped
            and self.regrasp_start is None
        ):
            self.regrasp_start = now
        if self.regrasp_start is not None and self.spin_wrist is not None:
            age = now - self.regrasp_start
            if age < 0.8 or not gripped:
                return self._regrasp_cap(center, jar_rotation, angle, age, dt, regrasp_fraction)
            self.regrasp_start = None
        if self.spin_wrist is None:
            self.turn_frame = self._grasp_frame(seat, jar_rotation)
            self.turn_rest = self.q.copy()
            self.spin_start = angle
            self.spin_wrist = jar_rotation.inv() * Rotation.from_quat(
                robot.frame_pose("link6")[3:], scalar_first=True
            )
        normal = jar_rotation.apply([0, 0, 1])
        offset = jar_rotation.inv().apply(center - seat)
        shift = jar_rotation.apply(
            np.clip(
                [-0.62 * offset[0], -0.62 * offset[1], 0.85 * (0.00062 - offset[2])],
                -0.0025,
                0.0025,
            )
        )
        tilt = jar_rotation.apply(np.cross(relative.apply([0, 0, 1]), [0, 0, 1])) * 0.45
        sweep = np.radians(np.clip(0.9 * (61.5 - angle), -5.0, 5.0))
        forces = cap["arm_contact_force_n"]["right"]["finger_forces_n"]
        goals = {}
        for digit in ("thumb", "index", "middle"):
            frame = robot.frame_pose("right_" + digit + "_elastomer")
            pad = np.array(frame[:3]) + Rotation.from_quat(frame[3:], scalar_first=True).apply(
                [0.0, -0.021 if digit == "thumb" else -0.018, 0.0]
            )
            radial = pad - center
            radial -= np.dot(radial, normal) * normal
            force = sum(f for name, f in forces.items() if "_" + digit + "_" in name)
            squeeze = np.clip(0.0008 + 0.00019 * (4.0 - force), -0.0018, 0.003)
            goals[digit] = (
                pad
                + np.cross(normal, radial) * sweep
                - squeeze * radial / max(0.001, np.linalg.norm(radial))
                + shift
                + np.cross(tilt, pad - center)
            )
        wrist = (
            jar_rotation
            * Rotation.from_euler("z", 0.27 * (angle - self.spin_start), degrees=True)
            * self.spin_wrist
        )
        return self.solve(goals, dt, attitude=wrist)

    def _regrasp_cap(self, center, rotation, angle, age, dt, fraction):
        """Re-establish opposing contacts without dragging a seated lid backward."""
        progress = angle - self.spin_start
        wrist = rotation * Rotation.from_euler("z", 0.27 * progress, degrees=True) * self.spin_wrist
        rise = 0.016 * np.clip(1 - age / 0.62, 0.0, 1.0)
        gap = 0.013 * np.clip(1 - (age - 0.48) / 0.48, 0.0, 1.0)
        sector = Rotation.from_euler("z", fraction * progress, degrees=True)
        goals = {}
        for digit, position in self.turn_frame[0].items():
            point = position.copy()
            radius = 0.033 if digit == "index" else max(0.033, 0.042 - 0.005 * max(age - 0.70, 0.0))
            point[:2] = point[:2] / max(0.001, np.linalg.norm(point[:2])) * (radius + gap)
            point[2] = (0.001 if digit == "index" else -0.004) + rise
            goals[digit] = center + rotation.apply(sector.apply(point))
        return self.solve(goals, dt, attitude=wrist)

    def solve(self, goal, dt, wrist_pitch=0.60, wrist_yaw=0.0, attitude=None, *, side_grasp=False):
        self.carry_frame = None
        if attitude is None:
            self.turn_frame = None
        self.clearance_posture = None
        digits = list(goal)
        frames = [
            self.model.getFrameId(
                f"{self.side}_hand_C_MC" if digit == "palm" else f"{self.side}_{digit}_elastomer"
            )
            for digit in digits
        ]
        # Centroids of the compact Wave01 URDF silicone collision pads, in link coordinates.
        offsets = [
            np.zeros(3) if d == "palm" else np.array([0.0, -0.021 if d == "thumb" else -0.018, 0.0])
            for d in digits
        ]
        pin.framesForwardKinematics(self.model, self.data, self.q)
        for d, f, offset in zip(digits, frames, offsets):
            start = self.goal.get(d, self.data.oMf[f].act(offset) + self.base)
            delta = np.asarray(goal[d]) - start
            self.goal[d] = start + delta * min(1.0, 0.16 * dt / max(1e-9, np.linalg.norm(delta)))
        target = np.asarray([self.goal[d] for d in digits]) - self.base
        n = self.model.nq
        identity = np.eye(n)
        old = self.q.copy()
        wrist = self.model.getFrameId("link6")
        desired = (
            attitude
            or (Rotation.from_euler("z", wrist_yaw) * Rotation.from_euler("y", wrist_pitch))
        ).as_matrix()
        posture = self.turn_rest if self.turn_frame is not None else self.rest
        wrist_weight = 0.070 if self.turn_frame is not None or side_grasp else 0.028

        def residual(q):
            pin.framesForwardKinematics(self.model, self.data, q)
            centers = [self.data.oMf[f].act(o) for f, o in zip(frames, offsets)]
            attitude = pin.log3(desired.T @ self.data.oMf[wrist].rotation)
            return np.r_[
                (np.asarray(centers) - target).ravel(),
                wrist_weight * attitude,
                0.002 * (q - posture),
                0.004 * (q - old),
            ]

        def jacobian(q):
            pin.computeJointJacobians(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
            rows = []
            for f, o in zip(frames, offsets):
                j = pin.getFrameJacobian(self.model, self.data, f, pin.LOCAL_WORLD_ALIGNED)
                rows.append(j[:3] - pin.skew(self.data.oMf[f].rotation @ o) @ j[3:])
            jw = pin.getFrameJacobian(self.model, self.data, wrist, pin.LOCAL)[3:]
            jw = pin.Jlog3(desired.T @ self.data.oMf[wrist].rotation) @ jw
            return np.vstack([*rows, wrist_weight * jw, 0.002 * identity, 0.004 * identity])

        target_q = least_squares(
            residual,
            np.clip(old, self.lo, self.hi),
            jac=jacobian,
            bounds=(self.lo, self.hi),
            max_nfev=16,
            gtol=2e-7,
        ).x
        limits = np.full(n, 3.2 * dt)
        limits[self.order[:6]] = 1.6 * dt
        self.q = old + np.clip(target_q - old, -limits, limits)
        return self.q[self.order].tolist()
