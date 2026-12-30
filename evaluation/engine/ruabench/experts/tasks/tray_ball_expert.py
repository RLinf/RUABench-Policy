"""Privileged continuous reference: a shared tray pose drives both native arms."""

from xml.etree import ElementTree

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ruabench.task.shared.domain.tray_ball_shared import (
    ball_in_tray,
    bilateral_contacts,
    start_local_xy,
)


class ArmKinematics:
    """FK and bounded local IK from the *shared* X5A URDF, not a proxy robot."""

    def __init__(self, urdf):
        tree = ElementTree.parse(urdf)
        self.frames, self.axes, self.limits = [], [], []
        for i in range(1, 7):
            joint = tree.find(f"joint[@name='joint{i}']")
            origin, limit = joint.find("origin"), joint.find("limit")
            frame = np.eye(4)
            frame[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            frame[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            self.frames.append(frame)
            self.axes.append(np.fromstring(joint.find("axis").get("xyz"), sep=" "))
            self.limits.append((float(limit.get("lower")), float(limit.get("upper"))))

    def fk(self, joints):
        frame = np.eye(4)
        for origin, axis, q in zip(self.frames, self.axes, joints):
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * q).as_matrix()
            frame = frame @ origin @ rotation
        return frame

    def solve(self, target, current, *, initial=False):
        def error(q):
            actual = self.fk(q)
            return np.r_[
                actual[:3, 3] - target[:3, 3],
                0.18 * Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).as_rotvec(),
            ]

        bounds = np.asarray(self.limits).T
        seeds = [current]
        if initial:
            seeds += [[0, 2.1, 1.1, 1.0, s * 1.5, 0] for s in (-1, 1)]
            seeds += [[s, 2.1, 1.6, -0.4, t, 0] for s in (-0.4, 0.4) for t in (-1.5, 1.5)]
        best = None
        for seed in seeds:
            result = least_squares(
                error,
                np.clip(seed, bounds[0] + 1e-7, bounds[1] - 1e-7),
                bounds=bounds,
                xtol=1e-10,
                ftol=1e-10,
                gtol=1e-10,
                max_nfev=100,
            )
            norm = np.linalg.norm(error(result.x))
            if best is None or norm < best[0]:
                best = (norm, result.x)
            if norm < 1e-6:
                break
        if best[0] > 0.0008:
            raise RuntimeError(f"X5A IK residual {best[0]:.6f}")
        return best[1]


def tool_target(center, rotation, arm, base, grasp_point=None):
    """Keep two finger centres fixed to opposite tray handles."""
    side = -1 if arm == "left" else 1
    # Approach from above at 45 degrees so the underslung wrist motor clears
    # the conveyor frame. Jaw closing still follows the tray's local Y axis.
    tool_rotation = rotation @ Rotation.from_euler("y", np.pi / 4).as_matrix()
    finger_center = np.asarray(center) + rotation @ np.array(
        grasp_point if grasp_point is not None else [0, side * 0.36, 0.030]
    )
    target = np.eye(4)
    target[:3, :3] = tool_rotation
    target[:3, 3] = finger_center - tool_rotation @ np.array([0.145, 0, 0]) - np.asarray(base)
    return target


class TrayBallExpert:
    def __init__(self, config, kinematics, bases, *, control_hz, position_only=False):
        self.config, self.kinematics, self.bases = config, kinematics, bases
        self.closed_width_m = (
            0.0 if position_only else getattr(config, "grasp_closed_width_m", 0.002)
        )
        self.rotation = np.zeros(2)
        self.tilt_trim = np.zeros(2)
        self.control_period = 1 / control_hz
        self.last_time = None
        self.phase = "feed"
        self.lift_z = None
        self.lift_done_s = None
        self.first_brake = None
        self.previous_ball_sample = {}
        self.filtered_velocity = {}
        self.position_bias_velocity = {b.entity_id: np.zeros(2) for b in config.balls}
        self.initial_center = tuple(config.pickup_position_m)
        self.pickup_center = None
        self.base_rotation = np.eye(3)
        self.approach_height = config.park_height_m
        self.grip_started_s = None
        self.tray_grasped = False
        self.return_z = None
        self.release_started_s = None
        self.release_center = None
        self.retreat_height = 0.0
        self.in_target_basin = {b.entity_id: False for b in config.balls}
        self.capture_verified_at = {b.entity_id: None for b in config.balls}
        self.target_seated_at = None

    def step(self, state):
        t = state["sim_time_s"]
        dt = self.control_period if self.last_time is None else t - self.last_time
        self.last_time = t
        tray = state["entities"]["tray"]
        feed = state.get("tray_feed", {})
        remaining = self.initial_center[1] - tray["position"][1]
        approach_distance = (
            1.1
            * self.config.conveyor_speed_m_s
            * (self.config.park_height_m / self.config.approach_speed_m_s)
        )
        if not self.tray_grasped and (
            self.pickup_center is not None or remaining <= approach_distance
        ):
            # Track the actual moving tray through the approach and pinch.
            self.pickup_center = (
                np.asarray(tray["position"], dtype=float)
                + np.asarray(tray["velocity"], dtype=float) * 0.11
            )
            q = tray["orientation_wxyz"]
            yaw = Rotation.from_quat([*q[1:], q[0]]).as_euler("xyz")[2]
            self.base_rotation = Rotation.from_euler("z", yaw).as_matrix()
            self.lift_z = self.pickup_center[2]
        center = np.asarray(self.initial_center) + [0, 0, self.config.park_height_m]
        tilt = np.zeros(2)
        width = self.config.grasp_open_width_m
        closed_width = self.closed_width_m
        progress = state.get("tray_progress", {})
        if self.pickup_center is not None and progress.get("target_seated", False):
            if self.target_seated_at is None:
                self.target_seated_at = t
            if self.return_z is None:
                self.return_z = self.lift_z
            center = np.array([*self.pickup_center[:2], self.return_z])
            width = closed_width
            q = state["entities"]["tray"]["orientation_wxyz"]
            actual_tilt = np.linalg.norm(Rotation.from_quat([*q[1:], q[0]]).as_euler("xyz")[:2])
            if self.release_started_s is not None or progress.get("return_ready", False):
                if self.release_started_s is None:
                    self.release_started_s = t
                    self.release_center = np.asarray(tray["position"], dtype=float)
                width = self.config.grasp_open_width_m
                elapsed = t - self.release_started_s
                # Follow the belt while opening the jaws so lifting cannot graze the tray wall.
                if elapsed <= 0.24:
                    self.release_center[:2] = tray["position"][:2]
                self.retreat_height = min(
                    self.config.park_height_m,
                    max(0.0, elapsed - 0.24) * self.config.approach_speed_m_s,
                )
                center = self.release_center + [0, 0, self.retreat_height]
                self.phase = (
                    "dispatch"
                    if progress.get("returned", False)
                    and self.retreat_height >= self.config.park_height_m - 1e-6
                    else "release"
                    if elapsed <= 0.24
                    else "retreat"
                )
            elif (
                np.max(np.abs(self.rotation)) > 0.005
                or actual_tilt > self.config.level_tolerance_rad
            ):
                self.phase = "level"
            elif t - self.target_seated_at < 0.65:
                self.phase = "settle_seated"
            else:
                self.phase = "place_back"
                if (
                    self.return_z <= self.pickup_center[2] + 0.012
                    or (tray.get("support_contact_n") or {}).get("conveyor", 0.0) > 0.1
                ):
                    self.pickup_center[1] += (
                        float(getattr(self.config, "conveyor_speed_m_s", 0.0)) * dt
                    )
                self.return_z = max(
                    self.pickup_center[2] - 0.006, self.return_z - self.config.return_speed_m_s * dt
                )
                center = np.array([*self.pickup_center[:2], self.return_z])
        elif self.pickup_center is None:
            self.phase = "feed"
        elif self.approach_height > 0 or not feed.get("delivered", False):
            self.phase = "approach"
            self.approach_height = max(
                0.0, self.approach_height - self.config.approach_speed_m_s * dt
            )
            center = self.pickup_center + [0, 0, self.approach_height]
        elif (
            self.grip_started_s is None
            or t - self.grip_started_s < 0.85
            or (
                self.lift_z <= self.pickup_center[2] + 1e-6
                and not all(bilateral_contacts(state, "tray", self.config.arm_ids).values())
            )
        ):
            self.phase = "grip"
            if self.grip_started_s is None:
                self.grip_started_s = t
            center = self.pickup_center.copy()
            width = closed_width
        elif self.lift_z < self.pickup_center[2] + 0.10 - 1e-5:
            self.phase = "lift"
            self.tray_grasped = True
            cleared = self.lift_z - self.pickup_center[2]
            if cleared < 0.015:
                # Match belt motion during liftoff so static finger friction is not spent fighting the belt.
                belt_y = float(getattr(self.config, "conveyor_speed_m_s", 0.0))
                self.pickup_center[1] += belt_y * dt * (1.0 - cleared / 0.015)
            self.lift_z = min(
                self.pickup_center[2] + 0.10,
                self.lift_z + 0.4 * self.config.lift_speed_m_s * dt,
            )
            center = np.array([*self.pickup_center[:2], self.lift_z])
            width = closed_width
        elif self.lift_done_s is None or t - self.lift_done_s < 1.3:
            self.phase = "lift_settle"
            if self.lift_done_s is None:
                self.lift_done_s = t
            center = np.array([*self.pickup_center[:2], self.lift_z])
            width = closed_width
        else:
            center = np.array([*self.pickup_center[:2], self.lift_z])
            width = closed_width
            samples = {}
            for spec in self.config.balls:
                name = spec.entity_id
                local, raw_v = ball_in_tray(state, name)
                p = np.asarray(local[:2])
                v = np.asarray(raw_v[:2])
                error = np.asarray(spec.target_xy_m) - p
                previous = self.previous_ball_sample.get(name)
                if previous is not None and 0 < t - previous[0] <= 0.08:
                    v = (p - previous[1]) / (t - previous[0])
                self.previous_ball_sample[name] = (t, p.copy())
                if name not in self.filtered_velocity:
                    self.filtered_velocity[name] = v.copy()
                else:
                    self.filtered_velocity[name] += min(1.0, dt / 0.10) * (
                        v - self.filtered_velocity[name]
                    )
                distance = float(np.linalg.norm(error))
                if (
                    distance + self.config.ball_radius_m <= self.config.target_opening_radius_m
                    and local[2]
                    < self.config.floor_height_m
                    + self.config.ball_radius_m
                    - 0.6 * self.config.target_depth_m
                ):
                    self.in_target_basin[name] = True
                if self.in_target_basin[name] and (
                    distance > self.config.target_opening_radius_m + 0.01
                    or local[2] > self.config.floor_height_m + self.config.ball_radius_m + 0.005
                ):
                    self.in_target_basin[name] = False
                samples[name] = (spec, p, self.filtered_velocity[name], error, distance)
            per_ball = progress.get("balls", {})
            for name in samples:
                if per_ball.get(name, {}).get("capture_verified", False):
                    if self.capture_verified_at[name] is None:
                        self.capture_verified_at[name] = t
                else:
                    self.capture_verified_at[name] = None
            active = [
                row
                for name, row in samples.items()
                if not per_ball.get(name, {}).get("capture_verified", False)
                or not self.in_target_basin[name]
                or (
                    self.capture_verified_at[name] is not None
                    and t - self.capture_verified_at[name] < 0.85
                )
            ]
            if not active:
                self.phase = "settle_pocket"
                for value in self.position_bias_velocity.values():
                    value[:] = 0
                return self.commands(state, center, np.zeros(2), width, dt)
            # The directional start slopes hold the second ball while the first
            # crosses the central plane and settles in its opposite-colour row.
            spec, p, v, error, distance = active[0]
            name = spec.entity_id
            self.active_ball_id = name
            if self.in_target_basin[name]:
                self.phase = "settle_" + name
                return self.commands(state, center, np.zeros(2), width, dt)
            exited = per_ball.get(name, {}).get("start_exited", progress.get("start_exited", False))
            local, _ = ball_in_tray(state, name)
            sx_local, sy_local = start_local_xy(spec, local)
            on_deck = local[2] >= self.config.floor_height_m + self.config.ball_radius_m - 0.0002
            outside_well = (
                abs(sx_local - self.config.start_top_offset_m) > self.config.start_top_half_xy_m[0]
                or abs(sy_local) > self.config.start_top_half_xy_m[1]
            )
            cleared_ramp = on_deck and (
                sx_local
                > self.config.start_top_half_xy_m[0] + self.config.start_top_offset_m - 0.004
                or outside_well
            )
            if not exited and not cleared_ramp:
                self.phase = "roll_out_" + name
                direction = np.asarray(spec.start_direction_xy)
                tilt = self.config.launch_tilt_rad * np.array([-direction[1], direction[0]])
                return self.commands(state, center, tilt, width, dt)
            bias = self.position_bias_velocity[name]
            bias[:] = np.clip(bias + 0.12 * error * dt, -0.025, 0.025)
            desired_velocity = np.clip(1.4 * error + bias, -0.10, 0.10)
            acceleration = np.clip(4.0 * (desired_velocity - v), -0.35, 0.35)
            tilt = np.clip(
                np.array([-acceleration[1], acceleration[0]]) / (9.81 * 5 / 7), -0.05, 0.05
            )
            if name == self.config.balls[0].entity_id:
                # Keep positive roll and total gravity slope along the second ball's forward
                # ramp safely below its 0.0513 rad release slope while braking the first.
                tilt[0] = min(tilt[0], 0.031)
                u2 = np.asarray(self.config.balls[1].start_direction_xy, dtype=float)
                slope_xy = np.array([tilt[1], -tilt[0]], dtype=float)
                proj = float(np.dot(slope_xy, u2))
                if proj > 0.031:
                    slope_xy = slope_xy - (proj - 0.031) * u2
                    tilt = np.array([-slope_xy[1], slope_xy[0]], dtype=float)
            self.phase = "brake" if np.dot(acceleration, v) < -0.001 else "roll"
            if self.phase == "brake" and self.first_brake is None:
                self.first_brake = {
                    "time_s": t,
                    "ball_id": name,
                    "distance_m": distance,
                    "speed_m_s": float(np.linalg.norm(v)),
                }
        return self.commands(state, center, tilt, width, dt)

    def commands(self, state, center, tilt, width, dt):
        rate = (
            0.30
            if self.phase == "brake"
            else 0.09
            if (self.phase.startswith("settle") or self.phase == "level")
            else 0.12
        )
        self.rotation += np.clip(tilt - self.rotation, -rate * dt, rate * dt)
        tray = state.get("entities", {}).get("tray")
        if tray is not None:
            suspended = self.tray_grasped and self.phase not in {
                "feed",
                "approach",
                "grip",
                "lift",
                "release",
                "retreat",
                "dispatch",
            }
            belt_contact = (tray.get("support_contact_n") or {}).get("conveyor", 0.0) > 0.2
            if suspended and not (self.phase == "place_back" and belt_contact):
                q_tray = tray["orientation_wxyz"]
                tray_rot = Rotation.from_quat([*q_tray[1:], q_tray[0]]).as_matrix()
                actual_rp = Rotation.from_matrix(self.base_rotation.T @ tray_rot).as_euler("xyz")[
                    :2
                ]
                world_tilt = float(np.arccos(np.clip(tray_rot[2, 2], -1.0, 1.0)))
                is_level_hold = self.phase.startswith("settle") or self.phase == "level"
                settling_level = (
                    is_level_hold
                    and float(np.max(np.abs(self.rotation))) < 0.002
                    and world_tilt <= 0.019
                )
                if not settling_level and self.phase != "place_back":
                    if self.phase == "lift_settle":
                        step = np.clip(1.8 * (self.rotation - actual_rp), -0.10, 0.10) * dt
                    elif is_level_hold and float(np.max(np.abs(self.rotation))) < 0.005:
                        step = np.clip(0.45 * (self.rotation - actual_rp), -0.006, 0.006) * dt
                    else:
                        step = np.clip(0.90 * (self.rotation - actual_rp), -0.045, 0.045) * dt
                    self.tilt_trim = np.array(
                        [
                            np.clip(self.tilt_trim[0] + step[0], -0.06, 0.06),
                            np.clip(self.tilt_trim[1] + step[1], -0.22, 0.22),
                        ]
                    )
            else:
                self.tilt_trim *= max(0.0, 1.0 - 4.0 * dt)
        rotation = (
            self.base_rotation
            @ Rotation.from_euler("xy", self.rotation + self.tilt_trim).as_matrix()
        )
        # Keep the tray centre fixed; only robot joints are commanded.
        arms = {}
        for name, base in self.bases.items():
            current = state["robots"][name]["arm_joint_positions_rad"]
            grasp_point = np.array(self.config.grasp_points_m[name], dtype=float)
            if grasp_point[2] > 0.024:
                # Hook the inner jaw cleanly against the lower tray wall so pure-position
                # jaws maintain >11 mm wall engagement throughout both ball captures.
                grasp_point[2] -= 0.0085
                if name == "left":
                    grasp_point[1] += 0.0008
            target = tool_target(center, rotation, name, base, grasp_point)
            q = self.kinematics.solve(target, current)
            # Bound each native joint target increment during diagonal reorientation.
            q = np.asarray(current) + np.clip(q - np.asarray(current), -0.10, 0.10)
            q_f32 = np.asarray(q, dtype=np.float32).tolist()
            w_f32 = float(np.float32(width))
            arms[name] = {
                "values": [[q_f32]],
                "gripper_width_m": [[[w_f32]]],
            }
        return {"arms": arms}

    def apply_gripper_effort(self, robots, *, position_only):
        holding = self.phase not in {"feed", "approach", "release", "retreat", "dispatch"}
        effort = self.config.grasp_closing_effort_n if holding and not position_only else 0.0
        for robot in robots.values():
            robot.set_gripper_closing_effort(float(np.float32(effort)))


def run_native_expert(session, config):
    import json
    from pathlib import Path

    from ruabench.env.planner.arm_actions import pending_chunk_ids
    from ruabench.env.scene.assets import asset_root
    from ruabench.runner.environment import RUABenchEnvironment

    env = session.environment_run = RUABenchEnvironment(session, config, action_mode="joint_abs")
    env._manual = True
    env.expert_enabled = False
    try:
        env.reset(seeds=[config.run.seed])
        slot = env.slots[0]
        robots = slot.world.robots
        kinematics = ArmKinematics(asset_root() / "models/robots/arx5/v1/robot.urdf")
        bases = {
            arm: robot.description()["base_pose"]["position_m"] for arm, robot in robots.items()
        }
        position_only = config.run.get("expert_position_only", False)
        expert = TrayBallExpert(
            config.task,
            kinematics,
            bases,
            control_hz=config.run.control_hz,
            position_only=position_only,
        )
        iterator = env._iterations()
        while slot.active:
            state = slot.state
            for arm, robot in robots.items():
                state["robots"][arm]["arm_joint_positions_rad"] = list(robot.arm_positions())
            command = expert.step(state)
            keys, _ = env._submit_chunk(command)
            expert.apply_gripper_effort(robots, position_only=position_only)
            key = keys[0]
            while slot.active and key in pending_chunk_ids(slot.actions):
                try:
                    next(iterator)
                except StopIteration:
                    break
                if slot.actions.error:
                    raise RuntimeError(slot.actions.error)
            env._action_records.pop(key, None)
    except Exception as exc:
        env.invalidate_remaining(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        env.close()
    return json.loads((Path(config.run.output) / "result.json").read_text())
