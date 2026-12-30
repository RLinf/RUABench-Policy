"""Moving-target Dual-ARX5 expert for constant-speed leafless conveyor tomato harvesting."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ruabench.core.types import JointGoal, Pose
from ruabench.env.planner.kinematics.arx5_ik import ARXKinematics
from ruabench.experts.base import Decision
from ruabench.task.shared.domain.tomato_shears import CUT_POINT_M, Scissors, working_point


def _blend(a, b, value):
    u = float(np.clip(value, 0.0, 1.0))
    return a + (b - a) * u * u * (3.0 - 2.0 * u)


class BareConveyorPickExpert:
    """Continuous moving-target IK controller for constant-speed conveyor harvesting."""

    OPEN = 0.088
    GRASP_ENTRY_WIDTH = 0.052
    # Gentle non-bruising grip (~2.60 N, safely below 3.0 N limit) for zero slip in 20 Hz replay.
    GRASP_CLOSE_WIDTH = 0.0338
    SHEARS_OPEN_WIDTH = 0.082
    OFFSETS = {"left": 0.1505, "right": CUT_POINT_M}

    def __init__(self, slot, task):
        self.task = task
        self.arms = slot.world.robots
        import omni.usd

        from ruabench.task.shared.domain.tomato_selection import select_fruit

        stage = omni.usd.get_context().get_stage()
        self.selection = select_fruit(stage, slot.world.entity_specs, unripe=False)
        self.selection["sim_time_s"] = slot.state["sim_time_s"]
        self.target = self.selection["selected_fruit"]
        self.cut_stem = self.selection["selected_stem"]

        # Nominal reference positions at dy = 0 (actual live position = ref + [0, dy(t), 0]).
        self.ref_fruit = np.asarray(task.stop_origins[self.target], dtype=float)
        self.ref_stem = np.asarray(task.stop_origins[self.cut_stem], dtype=float)
        self.basket_pos = np.asarray(task.stop_origins["basket"], dtype=float)

        # Clean horizontal approach from left (-Y) and right (+Y); roll 65 deg during carry
        # so the lower finger physically cradles the tomato from underneath against 20 Hz jitter,
        # then smoothly unroll while lowering into the open basket for a clean vertical drop.
        self.grasp_rotation = Rotation.from_euler("ZYX", [52.0, 0.0, 0.0], degrees=True)
        self.cutter_rotation = Rotation.from_euler("ZYX", [-52.0, 0.0, 0.0], degrees=True)
        self.cradle_start_rotation = Rotation.from_euler("ZYX", [52.0, 0.0, 65.0], degrees=True)
        self.carry_rotation = Rotation.from_euler("ZYX", [-15.0, 5.0, 65.0], degrees=True)
        self.drop_rotation = Rotation.from_euler("ZYX", [-15.0, 50.0, 0.0], degrees=True)
        self.turn_to_cradle = (self.grasp_rotation.inv() * self.cradle_start_rotation).as_rotvec()
        self.turn_to_carry = (self.cradle_start_rotation.inv() * self.carry_rotation).as_rotvec()
        self.turn_to_drop = (self.carry_rotation.inv() * self.drop_rotation).as_rotvec()
        self.rotation = {"left": self.grasp_rotation, "right": self.cutter_rotation}

        # Stem lands ~55 mm from shear pivot (inside [21, 74] mm edge window) and +2.0 mm
        # above cut face (full 1.0 mm margin under ±3.0 mm plane, clear above 18 mm fruit sphere).
        self.blade_offset = self.cutter_rotation.apply([-0.020, 0.0, 0.0020])
        self.grasp_z_offset = np.array([0.0, 0.0, -0.001])
        self.pregrasp_offset = -self.grasp_rotation.apply([0.075, 0.0, 0.0])
        # Horizontal approach at same Z (+2 mm) so zero vertical lag during 20 Hz replay.
        self.park_offset = -self.cutter_rotation.apply([0.085, 0.0, 0.0]) + np.array(
            [0.0, 0.0, 0.002]
        )

        self.drop_above = self.basket_pos + np.array([0.018, 0.0, 0.24])
        self.drop_pose = self.basket_pos + np.array([0.018, 0.0, 0.112])
        self.drop_lift = self.basket_pos + np.array([0.018, 0.0, 0.20])

        model = Path(self.arms["left"].description()["planner_model"]).parent / "robot.urdf"
        self.ik = ARXKinematics(model)
        self.bases = {}
        for name, arm in self.arms.items():
            base = Pose(**arm.description()["base_pose"])
            local = tuple(value - offset for value, offset in zip(base.position_m, slot.offset))
            self.bases[name] = Pose(local, base.orientation_wxyz)

        self.initial_q = {
            s: np.asarray(arm.arm_positions(), dtype=float) for s, arm in self.arms.items()
        }
        self.q = {s: q.copy() for s, q in self.initial_q.items()}
        self.ik_error = {}
        # Lifted/retracted standby pose for right shears while the plant glides past +Y.
        self.standby_r = np.array([0.28, 0.72, 1.12, -0.40, 0.0, 0.0], dtype=float)

        # Schedule for constant-speed conveyor (start_y = 0.34, speed = 0.036 m/s):
        #   t = 0.0..4.2s: plant glides from y=+0.34 to y=+0.189; right lifts to standby_r;
        #                  left glides smoothly to moving pregrasp at t=4.2s.
        #   t = 4.2..5.4s: left enters moving tomato0 (y=+0.189 -> +0.146); right stages to live park.
        #   t = 5.4..6.4s: left gently closes onto moving tomato0 while tracking -speed (y=+0.146 -> +0.110).
        #   t = 6.4..7.7s: right tracks moving stem0 from live park to live cut (y=+0.110 -> +0.063).
        #   t = 7.7..9.4s: right snips moving stem0 dead-center in workspace (y=+0.063 -> +0.002).
        #   post-cut:      right withdraws & returns home; left smoothly transfers to basket & releases
        #                  while plant keeps rolling continuously along -Y!
        self.near_slot = bool(self.ref_fruit[0] < 0.10)
        if self.near_slot:
            self.t_left_stage_start = 3.8
            self.t_enter_start = 5.8
            self.t_enter_end = 6.9
            self.t_grasp_end = 7.8
            self.t_align_end = 8.95
            self.t_close_start = 9.30
            self.t_cut_deadline = 11.2
        else:
            self.t_left_stage_start = 2.0
            self.t_enter_start = 4.2
            self.t_enter_end = 5.4
            self.t_grasp_end = 6.3
            self.t_align_end = 7.45
            self.t_close_start = 7.80
            self.t_cut_deadline = 9.6

        dy_enter = self.task.conveyor_profile(self.t_enter_start)[0]
        self.left_entry_q = self.solve(
            "left",
            self.ref_fruit
            + np.array([0.0, dy_enter, 0.0])
            + self.grasp_z_offset
            + self.pregrasp_offset,
            self.initial_q["left"],
        )
        dy_grasp_end, vy_grasp_end, _ = self.task.conveyor_profile(self.t_grasp_end)
        self.right_park_entry_q = self.solve(
            "right",
            self.ref_stem
            + np.array([0.0, dy_grasp_end, 0.0])
            + self.blade_offset
            + self.park_offset
            + np.array([0.0, vy_grasp_end * 0.105, 0.0]),
            self.standby_r,
        )

        self.phase = "conveyor_feed"
        self.grasp_local = self.ref_fruit + self.grasp_z_offset
        self.grasp_frozen = False
        self.finger_contact_s = 0.0
        self.close_started = None
        self.last_cut_world = self.ref_stem + self.blade_offset
        self.withdraw_park_q = None
        self.severed_at = None
        self.hold_after_cut = None
        self.previous_t = None
        self.finished = False

    def solve(self, side, tcp, seed):
        rotation = self.rotation[side]
        position = np.asarray(tcp, dtype=float) - rotation.apply([self.OFFSETS[side], 0.0, 0.0])
        world = Pose(position.tolist(), rotation.as_quat()[[3, 0, 1, 2]].tolist())
        local = world.relative_to(self.bases[side])
        orientation = Rotation.from_quat(
            np.asarray(local.orientation_wxyz)[[1, 2, 3, 0]]
        ).as_matrix()
        q, p_error, r_error = self.ik.solve(np.array(local.position_m), orientation, seed)
        if p_error > 0.004 or r_error > 0.075:
            fallback_seeds = (
                self.initial_q[side],
                np.array([0.35, 1.4, 0.9, -0.8, -0.8, 0.0]),
                np.array([-0.35, 1.4, 0.9, -0.8, 0.8, 0.0]),
                np.array([0.0, 1.2, 0.8, 0.0, 0.0, 0.0]),
            )
            for alt_seed in fallback_seeds:
                alt_q, alt_p, alt_r = self.ik.solve(
                    np.array(local.position_m), orientation, alt_seed
                )
                if alt_p + alt_r < p_error + r_error:
                    q, p_error, r_error = alt_q, alt_p, alt_r
                if p_error <= 0.004 and r_error <= 0.075:
                    break
        self.ik_error[side] = [float(p_error), float(r_error)]
        if p_error > 0.004 or r_error > 0.075:
            raise ValueError(
                f"{self.phase}: {side} failed IK at {tcp}, errors {self.ik_error[side]}"
            )
        return q

    def control(self, state):
        t = state["sim_time_s"]
        dt = 0.0 if self.previous_t is None else max(0.0, t - self.previous_t)
        self.previous_t = t

        dy, vy, _ = self.task.conveyor_profile(t)
        belt_shift = np.array([0.0, dy, 0.0], dtype=float)
        # Velocity feedforward centers moving target between fingers/blades under 20 Hz hold.
        left_ff = np.array([0.0, vy * 0.060, 0.0], dtype=float)
        right_ff = np.array([0.0, vy * 0.105, 0.0], dtype=float)

        entities = state["entities"]
        fruit = entities[self.target]
        stem = entities[self.cut_stem]
        fruit_pos = np.asarray(fruit["position"], dtype=float)
        stem_pos = np.asarray(stem["position"], dtype=float)
        attached = bool(fruit["connections"]["pedicel"])

        contact = fruit["arm_contact_force_n"]["left"]
        finger_loads = (contact["left_finger_n"], contact["right_finger_n"])
        if min(finger_loads) > 0.075:
            self.finger_contact_s += dt
        else:
            self.finger_contact_s = 0.0

        left_width = self.GRASP_ENTRY_WIDTH
        right_width = self.SHEARS_OPEN_WIDTH
        left_q = None
        right_q = None
        self.rotation["left"] = self.grasp_rotation

        live_grasp = self.grasp_local + belt_shift + left_ff
        live_pregrasp = live_grasp + self.pregrasp_offset
        stem_track = stem_pos if attached else (self.ref_stem + belt_shift)
        live_cut = stem_track + self.blade_offset + right_ff
        live_park = self.ref_stem + belt_shift + self.blade_offset + self.park_offset + right_ff

        left_tcp = live_grasp
        right_tcp = live_park
        in_cut_hold = (self.close_started is not None) and (t < self.close_started + 0.65)

        if t < self.t_enter_start:
            self.phase = "conveyor_feed"
            prog_l = (t - self.t_left_stage_start) / max(
                self.t_enter_start - self.t_left_stage_start, 1e-6
            )
            left_q = _blend(self.initial_q["left"], self.left_entry_q, prog_l)
            right_q = _blend(self.initial_q["right"], self.standby_r, t / 0.75)
        elif t < self.t_enter_end:
            self.phase = "enter_grasp"
            if not self.grasp_frozen:
                if max(finger_loads) > 0.001:
                    self.grasp_frozen = True
                else:
                    self.grasp_local = fruit_pos - belt_shift + self.grasp_z_offset
                    live_grasp = self.grasp_local + belt_shift + left_ff
                    live_pregrasp = live_grasp + self.pregrasp_offset
            prog = (t - self.t_enter_start) / (self.t_enter_end - self.t_enter_start)
            left_tcp = _blend(live_pregrasp, live_grasp, prog)
            park_q = (
                self.right_park_entry_q
                if self.near_slot
                else self.solve("right", live_park, self.q["right"])
            )
            prog_r = (t - self.t_enter_start) / (self.t_grasp_end - self.t_enter_start)
            right_q = _blend(self.standby_r, park_q, prog_r)
        elif t < self.t_grasp_end:
            self.phase = "grasp"
            prog = (t - self.t_enter_end) / (self.t_grasp_end - self.t_enter_end)
            left_tcp = live_grasp
            left_width = _blend(self.GRASP_ENTRY_WIDTH, self.GRASP_CLOSE_WIDTH, prog / 0.75)
            park_q = (
                self.right_park_entry_q
                if self.near_slot
                else self.solve("right", live_park, self.q["right"])
            )
            prog_r = (t - self.t_enter_start) / (self.t_grasp_end - self.t_enter_start)
            right_q = _blend(self.standby_r, park_q, prog_r)
        elif (attached or in_cut_hold) and t < self.t_cut_deadline:
            left_tcp = live_grasp
            left_width = self.GRASP_CLOSE_WIDTH
            prog = (t - self.t_grasp_end) / (self.t_align_end - self.t_grasp_end)
            right_tcp = _blend(live_park, live_cut, prog)
            shears = state["robots"]["right"]["shears"]
            tip_err = float(np.linalg.norm(working_point(shears) - live_cut))
            sample = Scissors().sample(shears, stem_pos)
            in_jaws = sample["armed"]
            if (
                self.close_started is None
                and t >= self.t_close_start
                and self.finger_contact_s >= 0.14
                and (tip_err <= 0.006 or in_jaws)
            ):
                self.close_started = t
            self.phase = "align" if self.close_started is None else "cut"
            if self.close_started is not None:
                right_width = _blend(self.SHEARS_OPEN_WIDTH, 0.0, (t - self.close_started) / 0.35)
            self.last_cut_world = right_tcp.copy()
        elif attached:
            self.phase = "uncut"
            left_tcp = live_grasp
            left_width = self.GRASP_CLOSE_WIDTH
            right_tcp = live_park
            right_width = self.SHEARS_OPEN_WIDTH
        else:
            if self.severed_at is None:
                self.severed_at = t
                self.hold_after_cut = live_grasp.copy()
                # Withdraw right shears back, outward (+Y), and slightly up clear of the moving plant.
                self.withdraw_park_tcp = live_park.copy() + np.array([0.0, 0.03, 0.04])
            elapsed = t - self.severed_at
            t_withdraw = 0.95
            t_transfer = 3.00
            t_lower = 1.35

            left_width = self.GRASP_CLOSE_WIDTH

            # Right shears gently unload and smoothly withdraw clear of the moving plant.
            if elapsed < t_withdraw:
                right_tcp = _blend(
                    self.last_cut_world, self.withdraw_park_tcp, elapsed / t_withdraw
                )
                if elapsed < 0.18:
                    right_width = _blend(0.0, 0.036, elapsed / 0.18)
                else:
                    right_width = _blend(0.036, 0.0, (elapsed - 0.18) / 0.25)
                self.withdraw_park_q = self.solve("right", right_tcp, self.q["right"])
            else:
                start_rq = (
                    self.withdraw_park_q
                    if self.withdraw_park_q is not None
                    else self.q["right"].copy()
                )
                home_prog = (elapsed - t_withdraw) / 1.15
                right_q = _blend(start_rq, self.initial_q["right"], home_prog)
                right_width = 0.0

            # Clear offset draws the severed tomato ahead (-Y) of the moving plant and
            # away from unripe fruit (outward +X for front slots, robot-side -X for near slot).
            clear_shift = (
                np.array([-0.045, -0.110, -0.045])
                if self.near_slot
                else np.array([0.075, -0.110, -0.060])
            )
            arc_x = 0.045
            start_carry = self.hold_after_cut + clear_shift
            if elapsed < t_withdraw:
                self.phase = "withdraw_tool"
                w_s = _blend(0.0, 1.0, (elapsed - 0.10) / (t_withdraw - 0.10))
                self.rotation["left"] = self.grasp_rotation * Rotation.from_rotvec(
                    w_s * self.turn_to_cradle
                )
                left_tcp = self.hold_after_cut + clear_shift * w_s
            elif elapsed < t_withdraw + t_transfer:
                self.phase = "transfer"
                prog = (elapsed - t_withdraw) / t_transfer
                s = _blend(0.0, 1.0, prog)
                s_y = _blend(0.0, 1.0, prog * 1.25)
                s_x = _blend(0.0, 1.0, (prog - 0.16) / 0.84)
                # Lower finger cradles tomato underneath (65 deg roll) during horizontal carry.
                self.rotation["left"] = self.cradle_start_rotation * Rotation.from_rotvec(
                    s * self.turn_to_carry
                )
                left_tcp = np.array(
                    [
                        (1.0 - s_x) * start_carry[0]
                        + s_x * self.drop_above[0]
                        + arc_x * np.sin(np.pi * s),
                        (1.0 - s_y) * start_carry[1] + s_y * self.drop_above[1],
                        (1.0 - s) * start_carry[2] + s * self.drop_above[2],
                    ]
                )
            elif elapsed < t_withdraw + t_transfer + t_lower:
                self.phase = "lower_into_basket"
                prog = (elapsed - t_withdraw - t_transfer) / t_lower
                s = _blend(0.0, 1.0, prog)
                self.rotation["left"] = self.carry_rotation * Rotation.from_rotvec(
                    s * self.turn_to_drop
                )
                left_tcp = _blend(self.drop_above, self.drop_pose, prog)
            else:
                self.phase = "release"
                self.rotation["left"] = self.drop_rotation
                rel_t = elapsed - (t_withdraw + t_transfer + t_lower)
                left_width = _blend(self.GRASP_CLOSE_WIDTH, self.OPEN, (rel_t - 0.10) / 0.40)
                left_tcp = _blend(self.drop_pose, self.drop_lift, (rel_t - 0.50) / 0.55)
                if rel_t >= 1.85:
                    self.finished = True

        frame = {}
        for name, tcp, width, q_override in (
            ("left", left_tcp, left_width, left_q),
            ("right", right_tcp, right_width, right_q),
        ):
            self.q[name] = (
                q_override if q_override is not None else self.solve(name, tcp, self.q[name])
            )
            frame[name] = Decision(
                "setpoint",
                goal=JointGoal(name, self.arms[name].joint_names, self.q[name].tolist()),
                gripper_width_m=float(max(0.0, width)),
                gripper_closing_effort_n=0.0 if name == "left" else None,
            )
        return frame


class TomatoConveyorSequence:
    """Evaluate the constant-speed leafless conveyor tomato expert on the standard control clock."""

    requires_planner = False
    active_arm_id = None

    def __init__(self, recipe, task):
        self.recipe, self.task = recipe, task

    def reset(self, state):
        self.phase = "pending"
        self.failure = None
        self.sample_index = 0

    def prepare_geometry(self, slot):
        self.control_hz = slot.config.run.control_hz
        self.expert = BareConveyorPickExpert(slot, self.task)
        (slot.output / "selection.json").write_text(
            json.dumps(self.expert.selection, indent=2) + "\n"
        )

    def step(self, state, feedback):
        t = state["sim_time_s"]
        if t + 1e-9 < self.sample_index / self.control_hz:
            return Decision(arms={})
        self.sample_index = round(t * self.control_hz) + 1
        frame = self.expert.control(state)
        self.phase = self.expert.phase
        if self.expert.finished:
            return Decision("finish", arms=frame)
        return Decision(arms=frame)
