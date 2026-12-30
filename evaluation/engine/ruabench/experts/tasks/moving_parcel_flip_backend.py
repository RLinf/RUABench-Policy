"""Task-local moving-belt adaptation; the shared two-arm API is unchanged."""

import json
import time
from math import cos, hypot, pi, radians, sin

from ruabench.core.types import EEGoal, Pose

from .parcel_flip_backend import (
    TASK_TCP_IN_LINK6,
    ARX5LabelUpBackend,
    LabelUpEnvironment,
)

MovingLabelUpEnvironment = LabelUpEnvironment


class NativeEpisodeFinished(Exception):
    pass


class MovingARX5LabelUpBackend(ARX5LabelUpBackend):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ik_wait_physics_steps = 0

    def _wait_for_ik(self):
        # Planning cannot freeze a moving target or extend its workstation window.
        if not self.slot.active:
            raise NativeEpisodeFinished
        try:
            next(self.iterator)
        except StopIteration:
            raise NativeEpisodeFinished from None
        self.ik_wait_physics_steps += 1
        self._record_state()
        if not self.slot.active:
            raise NativeEpisodeFinished

    @staticmethod
    def _wrist_within_limits(positions):
        # ARX5 URDF hardware limits are J5=+-90 deg, J6=+-120 deg; keep 1-2 deg safety margin
        # without aborting valid moving-belt wrist solutions near 85-88 deg.
        return abs(positions[4]) <= 89 * pi / 180 and abs(positions[5]) <= 118 * pi / 180

    @staticmethod
    def _candidate_tcp_targets(name, target):
        sign_y = -1.0 if name == "left" else 1.0
        base_x, base_y = -0.30, sign_y * 0.24
        tx, ty, tz = target.position_m
        dx_b, dy_b = base_x - tx, base_y - ty
        norm_xy = hypot(dx_b, dy_b)
        ux, uy = (dx_b / norm_xy, dy_b / norm_xy) if norm_xy > 1e-6 else (-1.0, 0.0)

        def rot_pose(pos, rx_deg=0.0, ry_deg=0.0, wz_deg=0.0):
            rx, ry, wz = radians(rx_deg), radians(ry_deg), radians(wz_deg)
            world_yaw = Pose((0, 0, 0), (cos(wz / 2), 0, 0, sin(wz / 2)))
            local_tilt = Pose((0, 0, 0), (cos(ry / 2), 0, sin(ry / 2), 0)).compose(
                Pose((0, 0, 0), (cos(rx / 2), sin(rx / 2), 0, 0))
            )
            rotated = world_yaw.compose(Pose((0, 0, 0), target.orientation_wxyz)).compose(
                local_tilt
            )
            return Pose(pos, rotated.orientation_wxyz)

        for deg in (-6, 6, -12, 12, -18, 18, -24, 24):
            yield rot_pose((tx, ty, tz), ry_deg=deg)
            yield rot_pose((tx, ty, tz), rx_deg=deg)
        for wz_deg in (-8, 8, -16, 16):
            yield rot_pose((tx, ty, tz), wz_deg=wz_deg)
            for ry_deg in (-12, 12, -20, 20):
                yield rot_pose((tx, ty, tz), ry_deg=ry_deg, wz_deg=wz_deg)
        for pull in (0.010, 0.020, 0.032, 0.045):
            px, py = tx + ux * pull, ty + uy * pull
            for dz in (0.0, -0.012, 0.012):
                for ry_deg in (0.0, -10.0, 10.0, -18.0, 18.0):
                    yield rot_pose((px, py, tz + dz), ry_deg=ry_deg)

    def _poll_single_ik(self, name, command_id, deadline):
        worker = self.workers[name]
        while True:
            reply = worker.poll()
            if reply is not None:
                return reply
            if time.monotonic() >= deadline:
                raise TimeoutError("two-arm IK preparation timed out; no joint chunk submitted")
            self._wait_for_ik()

    def _accept_ik_candidate(self, name, current_q, positions, *, max_delta_rad=None):
        if not self._wrist_within_limits(positions):
            return False, (
                f"{name}: moving-task path exhausted its wrist posture margin: "
                f"J5={positions[4] * 180 / pi:.2f}, J6={positions[5] * 180 / pi:.2f} deg"
            )
        if (
            max_delta_rad is not None
            and max(abs(a - b) for a, b in zip(current_q, positions)) > max_delta_rad
        ):
            return False, f"{name}: fallback candidate jumped joint branch"
        try:
            self.wrist_checks[name].validate_path(current_q, positions)
        except RuntimeError as exc:
            return False, str(exc)
        return True, None

    def _joint_chunk(self, chunk):
        if set(chunk["arms"]) != {"left", "right"}:
            raise ValueError("a common-object step requires both arms")
        self.command_id += 1
        nominal_cmd = self.command_id
        targets_world = {}
        current_qs = {}
        for name, body in chunk["arms"].items():
            if body["kind"] != "ee_abs" or len(body["values"]) != 1 or len(body["values"][0]) != 1:
                raise ValueError("the task adapter accepts one ee_abs sample per arm")
            values = body["values"][0][0]
            robot = self.slot.world.robots[name]
            base = Pose(**robot.description()["base_pose"])
            target = base.compose(Pose(values[:3], values[3:]))
            targets_world[name] = target
            current_qs[name] = robot.arm_positions()
            link6_goal = target.compose(TASK_TCP_IN_LINK6.inverse())
            self.workers[name].submit(
                nominal_cmd, EEGoal(name, link6_goal, robot.tool_frame), current_qs[name]
            )

        deadline = time.monotonic() + self.config.environment.robot.motion.goal_timeout_s
        replies = {}
        while len(replies) != 2:
            for name, worker in self.workers.items():
                if name in replies:
                    continue
                reply = worker.poll()
                if reply is not None:
                    replies[name] = reply
            if time.monotonic() >= deadline:
                raise TimeoutError("two-arm IK preparation timed out; no joint chunk submitted")
            if len(replies) != 2:
                self._wait_for_ik()

        solved = {}
        failure_reasons = {}
        for name, reply in replies.items():
            if reply.get("command_id") == nominal_cmd and reply.get("success"):
                ok, err = self._accept_ik_candidate(name, current_qs[name], reply["positions_rad"])
                if ok:
                    solved[name] = reply["positions_rad"]
                else:
                    failure_reasons[name] = err
            else:
                failure_reasons[name] = f"{name} IK failed: {reply.get('error', reply)}"

        for name in ("left", "right"):
            if name in solved:
                continue
            robot = self.slot.world.robots[name]
            fallback_broad = None
            for cand_target in self._candidate_tcp_targets(name, targets_world[name]):
                self.command_id += 1
                cand_cmd = self.command_id
                cand_link6 = cand_target.compose(TASK_TCP_IN_LINK6.inverse())
                self.workers[name].submit(
                    cand_cmd, EEGoal(name, cand_link6, robot.tool_frame), current_qs[name]
                )
                reply = self._poll_single_ik(name, cand_cmd, deadline)
                if reply.get("command_id") != cand_cmd or not reply.get("success"):
                    continue
                positions = reply["positions_rad"]
                ok_local, _ = self._accept_ik_candidate(
                    name, current_qs[name], positions, max_delta_rad=0.95
                )
                if ok_local:
                    solved[name] = positions
                    break
                if fallback_broad is None and self._wrist_within_limits(positions):
                    fallback_broad = positions
            if name not in solved and fallback_broad is not None:
                ok_broad, err_broad = self._accept_ik_candidate(
                    name, current_qs[name], fallback_broad
                )
                if ok_broad:
                    solved[name] = fallback_broad
                else:
                    failure_reasons[name] = err_broad
            if name not in solved:
                raise RuntimeError(failure_reasons[name])

        return {
            "arms": {
                name: {
                    "kind": "joint_abs",
                    "values": [[solved[name]]],
                    "gripper_width_m": body["gripper_width_m"],
                }
                for name, body in chunk["arms"].items()
            },
        }

    def chunk_step(self, chunk):
        try:
            return super().chunk_step(chunk)
        except NativeEpisodeFinished:
            return self.slot.terminal_state

    def set_expert_phase(self, phase):
        self.slot.task.expert_phase = phase

    def _record_state(self):
        state = self.slot.state
        self.states.write(
            json.dumps(
                {
                    "sim_time_s": state["sim_time_s"],
                    "robots": state["robots"],
                    "parcel": state["entities"][self.slot.task.config.parcel_id],
                    "belt": state["entities"][self.slot.task.config.conveyor_id],
                    "arm_contacts": state["arm_contacts"],
                    "task": self.slot.task.state_fields(),
                }
            )
            + "\n"
        )

    def close(self):
        if not self.closed and hasattr(self, "slot"):
            (self.slot.output / "moving_control.json").write_text(
                json.dumps(
                    {
                        "ik_wait_physics_steps": self.ik_wait_physics_steps,
                        "planner_wait_advances_physics": True,
                    },
                    indent=2,
                )
                + "\n"
            )
        super().close()


def make_backend(*, config, output_dir):
    return MovingARX5LabelUpBackend(config=config, output_dir=output_dir)
