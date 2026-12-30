"""Native feedback expert for dual ARX5 rotating insertion."""

from math import pi
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ruabench.core.types import Pose
from ruabench.env.planner.kinematics.arx5_ik import ARXKinematics
from ruabench.task.shared.domain.rotating_insert import board_finger_forces


def smooth(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def yaw_quaternion(yaw):
    return Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]].tolist()


def geometry_pose(state):
    return Pose(state["position"], state["orientation_wxyz"])


def raw_tool_pose(state):
    return Pose(state["hand_position"], state["hand_quaternion"])


class RotatingInsertExpert:
    OPEN = 0.088
    PRE_OPEN = 0.074
    CLOSED = 0.038
    HOVER = 0.890
    LIFT = 0.927
    WITHDRAW_LIFT = 0.932
    APPROACH_END = 3.4
    GRASP_END = 4.1
    LIFT_END = 5.3
    TRANSFER_END = 7.25
    ALIGN_END = 7.85
    INSERT_END = 9.45
    SEAT_DWELL_END = 9.65
    RELEASE_END = 10.05
    RETREAT_END = 10.55
    FINAL_OPEN_END = 10.75

    def __init__(self, slot, *, control_hz=None):
        self.slot = slot
        self.control_dt = 1.0 / control_hz if control_hz else 0.0
        self.robots = slot.world.robots
        models = [Path(arm.description()["planner_model"]).parent for arm in self.robots.values()]
        self.ik = ARXKinematics(models[0] / "robot.urdf")
        self.bases = {
            name: Pose(**arm.description()["base_pose"]) for name, arm in self.robots.items()
        }
        self.initial_q = {name: np.array(arm.arm_positions()) for name, arm in self.robots.items()}
        self.board_to_link = None
        self.release_yaw = None
        self.start_board = geometry_pose(slot.state["entities"]["board"])
        self.last_q = {}
        self.peak_error_m = 0.0
        self.phase = "approach"
        self.pregrasp = self.grasp_tools(self.start_board, 0.044)
        for name, target in self.pregrasp.items():
            prediction, _, _ = self.ik.forward(self.initial_q[name])
            actual = raw_tool_pose(slot.state["robots"][name]).relative_to(self.bases[name])
            if np.linalg.norm(prediction - actual.position_m) > 0.001:
                raise RuntimeError(f"{name}: deployed URDF disagrees with link6 pose")
            side = 1 if name == "left" else -1
            self.last_q[name] = self.solve(
                name, target, np.array([side * 0.8, 1.8, 1.2, -0.9, 0, -side * 0.9])
            )
        self.pre_q = {name: q.copy() for name, q in self.last_q.items()}

    def grasp_tools(self, board, height):
        targets = {}
        for name in self.robots:
            side = -1 if name == "left" else 1
            rotation = (
                Rotation.from_euler("z", pi if name == "left" else 0)
                * Rotation.from_euler("x", pi)
                * Rotation.from_euler("y", -pi / 2)
            )
            tcp = np.array([side * 0.105, 0, 0.010 + height])
            link = tcp - rotation.apply([0.145, 0, 0])
            targets[name] = board.compose(
                Pose(link.tolist(), rotation.as_quat()[[3, 0, 1, 2]].tolist())
            )
        return targets

    def solve(self, name, target, seed):
        pose = target.relative_to(self.bases[name])
        matr = Rotation.from_quat(np.asarray(pose.orientation_wxyz)[[1, 2, 3, 0]]).as_matrix()
        q, position_error, orientation_error = self.ik.solve(
            np.asarray(pose.position_m), matr, seed
        )
        self.peak_error_m = max(self.peak_error_m, position_error)
        if position_error > 0.004 or orientation_error > 0.075:
            raise RuntimeError(
                f"{name} {self.phase}: IK error {position_error:.4f} m / {orientation_error:.3f} rad"
            )
        return q

    def _compute_step(self, state, *, dt):
        t = state["sim_time_s"]
        t_cmd = t + dt
        width = self.OPEN
        if t < 2.0:
            self.phase = "approach"
            blend = smooth(t_cmd / 2.0)
            joints = {
                name: self.initial_q[name] + blend * (self.pre_q[name] - self.initial_q[name])
                for name in self.robots
            }
            return joints, width
        if t < self.GRASP_END:
            self.phase = "close" if t_cmd >= self.APPROACH_END else "lower_to_board"
            targets = self.grasp_tools(
                self.start_board, 0.044 * (1.0 - smooth((t_cmd - 2.0) / 1.4))
            )
            width -= (self.OPEN - self.CLOSED) * smooth((t_cmd - self.APPROACH_END) / 0.38)
        else:
            if self.board_to_link is None:
                board = state["entities"]["board"]
                if min(board_finger_forces(board)) < 0.13:
                    raise RuntimeError(
                        f"board not held by both arms: {board.get('contact_force_by_arm_n', {})}"
                    )
                self.held_board = geometry_pose(board)
                self.board_to_link = {
                    name: raw_tool_pose(state["robots"][name]).relative_to(self.held_board)
                    for name in self.robots
                }
            targets, width = self.carried_targets(state, t_cmd=t_cmd, dt=dt)
        joints = {
            name: self.solve(name, target, self.last_q[name]) for name, target in targets.items()
        }
        self.last_q = joints
        return joints, width

    def step(self, state):
        joints, width = self._compute_step(state, dt=self.control_dt)
        w_f32 = float(np.float32(width))
        return {
            "arms": {
                name: {
                    "values": [[np.asarray(q, dtype=np.float32).tolist()]],
                    "gripper_width_m": [[[w_f32]]],
                }
                for name, q in joints.items()
            }
        }

    def command(self, state):
        joints, width = self._compute_step(state, dt=0.0)
        for name, arm in self.robots.items():
            arm.set_arm_positions(joints[name].tolist())
            arm.set_gripper(width)

    def carried_targets(self, state, *, t_cmd=None, dt=0.0):
        t = state["sim_time_s"] if t_cmd is None else t_cmd
        disk = state["entities"]["turntable"]
        x, y, z = self.held_board.position_m
        yaw = pi / 2
        width = self.CLOSED
        if t < self.LIFT_END:
            self.phase = "lift"
            z += (self.LIFT - z) * smooth((t - self.GRASP_END) / (self.LIFT_END - self.GRASP_END))
        elif t < self.TRANSFER_END:
            self.phase = "transfer"
            blend = smooth((t - self.LIFT_END) / (self.TRANSFER_END - self.LIFT_END))
            x += blend * (disk["position"][0] - x)
            y += blend * (disk["position"][1] - y)
            z = self.LIFT + blend * (self.HOVER - self.LIFT)
        else:
            x, y = disk["position"][:2]
            yaw_goal = disk["angle_rad"] + (dt + 0.035) * disk["angular_velocity_rad_s"]
            yaw_goal = yaw + (yaw_goal - yaw + pi / 2) % pi - pi / 2
            yaw += (yaw_goal - yaw) * smooth(
                (t - self.TRANSFER_END) / (self.ALIGN_END - self.TRANSFER_END)
            )
            seated_z = disk["floor_z"] + 0.006
            if t < self.INSERT_END:
                self.phase = "track_and_insert"
                self.release_yaw = yaw
                z = self.HOVER + (seated_z - self.HOVER) * smooth(
                    (t - self.ALIGN_END) / (self.INSERT_END - self.ALIGN_END)
                )
            elif t < self.SEAT_DWELL_END:
                self.phase = "seat_dwell"
                self.release_yaw = yaw
                z = seated_z
            elif t < self.RELEASE_END:
                self.phase = "release"
                self.release_yaw = yaw
                z = seated_z
                width += (self.PRE_OPEN - self.CLOSED) * smooth(
                    (t - self.SEAT_DWELL_END) / (self.RELEASE_END - self.SEAT_DWELL_END)
                )
            elif t < self.RETREAT_END:
                self.phase = "withdraw"
                alpha = smooth((t - self.RELEASE_END) / (self.RETREAT_END - self.RELEASE_END))
                if self.release_yaw is not None:
                    yaw = self.release_yaw
                z = seated_z + (self.WITHDRAW_LIFT - seated_z) * alpha
                x -= 0.035 * smooth((alpha - 0.30) / 0.70)
                width = self.PRE_OPEN
            else:
                self.phase = "final_open"
                width = self.PRE_OPEN + (self.OPEN - self.PRE_OPEN) * smooth(
                    (t - self.RETREAT_END) / (self.FINAL_OPEN_END - self.RETREAT_END)
                )
                return self.withdrawn_targets, width
        target_board = Pose((x, y, z), yaw_quaternion(yaw))
        targets = {
            name: target_board.compose(relative) for name, relative in self.board_to_link.items()
        }
        self.withdrawn_targets = targets
        return targets, width


def run_native_expert(session, config):
    import json

    from ruabench.env.planner.arm_actions import pending_chunk_ids
    from ruabench.runner.environment import RUABenchEnvironment

    env = session.environment_run = RUABenchEnvironment(session, config, action_mode="joint_abs")
    env._manual = True
    env.expert_enabled = False
    try:
        env.reset(seeds=[config.run.seed])
        slot = env.slots[0]
        expert = RotatingInsertExpert(slot, control_hz=config.run.control_hz)
        iterator = env._iterations()
        while slot.active:
            command = expert.step(slot.state)
            keys, _ = env._submit_chunk(command)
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
