"""Unit tests for opt-in tactile feedback, self-collision subtraction, and 200 Hz compliant grasping."""

from types import SimpleNamespace

import pytest
import torch
from robots.ruabench.tools.primitives_bimanual import BimanualPrimitives, _sharpa_synergy_positions

from ruabench.env.planner.actions import (
    ActionController,
    RobotAction,
    _tactile_preload_limit_rad,
)
from ruabench.env.robot import RobotManager
from ruabench.env.robot.profiles.fr3_sharpa import HAND_JOINTS as FR3_SHARPA_HAND_JOINTS


class _FakeContactView:
    def __init__(self, net, mat):
        self._net = net
        self._mat = mat
        self.filter_count = mat.shape[2]

    def get_net_contact_forces(self, dt):
        return self._net

    def get_contact_force_matrix(self, dt):
        return self._mat


class _FakeSensor:
    def __init__(self, body_names, net, mat):
        self.body_names = body_names
        self.num_bodies = len(body_names)
        self.device = "cpu"
        self.cfg = SimpleNamespace(history_length=0, update_period=0)
        self._sim_physics_dt = 0.005
        self.contact_physx_view = _FakeContactView(net, mat)


def test_self_collision_subtraction_isolates_external_forces():
    rm = object.__new__(RobotManager)
    rm.finger_links = ("right_thumb_DP", "right_index_elastomer")
    rm.contact_link_groups = {"right_thumb_DP": "thumb", "right_index_elastomer": "index"}
    rm.profile = SimpleNamespace(
        body_paths={
            "right_thumb_DP": "right_thumb_DP",
            "right_index_elastomer": "right_index_elastomer",
        }
    )
    rm._tactile_self_sign = -1.0
    rm._tactile_latest_w = {}

    # Pure finger-to-finger self-collision cancels cleanly to 0 N.
    net_self = torch.tensor([[[12.0, -25.0, 6.0], [-12.0, 25.0, -6.0]]], dtype=torch.float32)
    mat_self = torch.tensor(
        [[[[0.0, 0.0, 0.0], [12.0, -25.0, 6.0]], [[-12.0, 25.0, -6.0], [0.0, 0.0, 0.0]]]],
        dtype=torch.float32,
    )
    rm.attach_tactile_sensor(_FakeSensor(list(rm.finger_links), net_self, mat_self), env_index=0)
    forces_self = rm.external_group_forces_n(refresh=True)
    assert forces_self == {"thumb": 0.0, "index": 0.0}

    # Mixed self-collision + [0, 3, 4] external contact isolates exactly 5.0 N external force.
    net_mixed = torch.tensor([[[12.0, 3.0, 4.0], [-12.0, 0.0, 0.0]]], dtype=torch.float32)
    mat_mixed = torch.tensor(
        [[[[0.0, 0.0, 0.0], [12.0, 0.0, 0.0]], [[-12.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]],
        dtype=torch.float32,
    )
    rm.attach_tactile_sensor(_FakeSensor(list(rm.finger_links), net_mixed, mat_mixed), env_index=0)
    forces_mixed = rm.external_group_forces_n(refresh=True)
    assert forces_mixed["thumb"] == pytest.approx(5.0, abs=1e-4)
    assert forces_mixed["index"] == 0.0


class _FakeMotion:
    status = "idle"
    error = None
    config = {"goal_timeout_s": 5.0}

    def activate_trajectory(self, *args, **kwargs):
        self.status = "executing"

    def update(self, state):
        pass

    def cancel(self, **kwargs):
        self.status = "idle"


class _FakeDexRobot:
    robot_id = "right"
    supports_gripper_width = False
    joint_names = ("j1",)
    joint_limits = ((-1.0, 1.0),)
    hand_joint_names = (
        "right_thumb_MCP_FE",
        "right_thumb_IP",
        "right_index_MCP_FE",
        "right_index_PIP",
    )
    hand_joint_limits = ((-0.5, 1.4), (0.0, 1.7), (-0.2, 1.5), (0.0, 1.7))
    _tactile_sensor = object()

    def __init__(self):
        self.q_hand = [0.0, 0.0, 0.0, 0.0]
        self.cmd_hand = [0.0, 0.0, 0.0, 0.0]
        self.ext_forces = {"thumb": 0.0, "index": 0.0}
        self.stopped = []

    def arm_positions(self):
        return (0.0,)

    def hand_positions(self):
        return tuple(self.q_hand)

    def set_validated_hand_positions(self, values):
        self.cmd_hand = list(values)
        for i in range(4):
            self.q_hand[i] = min(0.30, self.cmd_hand[i]) if i < 2 else self.cmd_hand[i]

    def validate_hand_positions(self, values, names=None):
        return tuple(values)

    def external_group_forces_n(self, *, refresh=True):
        return dict(self.ext_forces)

    def set_tactile_stopped_fingers(self, digits):
        self.stopped = sorted(set(digits))


def test_200hz_force_tracking_creep_yield_and_active_hold_servo():
    robot = _FakeDexRobot()
    motion = _FakeMotion()
    ctrl = ActionController(
        robot,
        motion,
        ik=None,
        control_hz=20,
        fixed_action_period=False,
        interpolation_fraction=0.8,
        emit=lambda e: None,
        clock=lambda: 0.0,
    )
    act = RobotAction(
        robot_id="right",
        kind="hand_abs",
        joint_names=robot.hand_joint_names,
        values=(1.0, 1.0, 1.0, 1.0),
        duration_s=1.0,
        max_contact_force_n=8.0,
    )
    ctrl.accept_chunk({"actions": [act]}, {"sim_time_s": 0.0}, chunk_id=1)
    ctrl.update({"sim_time_s": 0.0}, control_boundary=True)

    # Initial impulse engages thumb; subsequent relaxation to 2 N must creep tighter.
    ctrl.update({"sim_time_s": 0.25}, control_boundary=False)
    robot.ext_forces = {"thumb": 10.5, "index": 0.0}
    ctrl.update({"sim_time_s": 0.30}, control_boundary=False)
    assert robot.stopped == ["thumb"]
    q_engage = robot.cmd_hand[0]

    robot.ext_forces = {"thumb": 2.0, "index": 0.0}
    for k in range(1, 15):
        ctrl.update({"sim_time_s": 0.30 + k * 0.005}, control_boundary=False)
    q_creep = robot.cmd_hand[0]
    assert q_creep > q_engage + 0.04
    assert q_creep <= 0.30 + _tactile_preload_limit_rad(8.0) + 1e-6
    # Unengaged index finger keeps interpolating independently.
    assert robot.cmd_hand[2] > 0.45

    # Hard instantaneous spike yields immediately toward measured angle.
    robot.ext_forces = {"thumb": 18.0, "index": 0.0}
    ctrl.update({"sim_time_s": 0.45}, control_boundary=False)
    assert robot.cmd_hand[0] < q_creep
    q_yield = robot.cmd_hand[0]
    # Post-physics and action admission can see the same boundary sample.
    ctrl.update({"sim_time_s": 0.45}, control_boundary=True)
    assert robot.cmd_hand[0] == q_yield

    # Action completion activates post-grasp hold servo while contact remains.
    motion.status = "succeeded"
    robot.ext_forces = {"thumb": 7.5, "index": 0.0}
    ctrl.update({"sim_time_s": 1.00}, control_boundary=False)
    assert ctrl.has_tactile_hold is True
    q_hold_start = robot.cmd_hand[0]

    robot.ext_forces = {"thumb": 2.0, "index": 0.0}
    for k in range(1, 20):
        ctrl.update({"sim_time_s": 1.00 + k * 0.005}, control_boundary=False)
    assert robot.cmd_hand[0] > q_hold_start + 0.02

    # Complete slip (0 N) stops hold creep once EMA decays below contact floor.
    robot.ext_forces = {"thumb": 0.0, "index": 0.0}
    for k in range(1, 40):
        ctrl.update({"sim_time_s": 1.20 + k * 0.005}, control_boundary=False)
    q_after_decay = robot.cmd_hand[0]
    for k in range(40, 80):
        ctrl.update({"sim_time_s": 1.20 + k * 0.005}, control_boundary=False)
    assert robot.cmd_hand[0] == pytest.approx(q_after_decay, abs=1e-6)


def test_sharpa_synergy_supports_arx5_left_right_and_single_arm_fr3_sharpa():
    arx5_right = [
        "right_thumb_CMC_FE",
        "right_thumb_CMC_AA",
        "right_thumb_MCP_FE",
        "right_thumb_MCP_AA",
        "right_thumb_IP",
        "right_index_MCP_FE",
        "right_index_MCP_AA",
        "right_index_PIP",
        "right_index_DIP",
        "right_middle_MCP_FE",
        "right_middle_MCP_AA",
        "right_middle_PIP",
        "right_middle_DIP",
        "right_ring_MCP_FE",
        "right_ring_MCP_AA",
        "right_ring_PIP",
        "right_ring_DIP",
        "right_pinky_CMC",
        "right_pinky_MCP_FE",
        "right_pinky_MCP_AA",
        "right_pinky_PIP",
        "right_pinky_DIP",
    ]
    arx5_left = [name.replace("right_", "left_") for name in arx5_right]
    # FR3 + Sharpa Wave01 orders joints index..pinky..thumb rather than thumb..pinky.
    fr3_right = list(FR3_SHARPA_HAND_JOINTS)
    assert fr3_right[0].startswith("right_index_") and fr3_right[-1] == "right_thumb_IP"

    for names in (arx5_right, arx5_left, fr3_right):
        p_open = _sharpa_synergy_positions(names, "open", 0.0)
        assert len(p_open) == 22 and all(v == 0.0 for v in p_open)
        p_pre = _sharpa_synergy_positions(names, "pregrasp", 0.0)
        p_pinch = _sharpa_synergy_positions(names, "pinch", 0.85)
        p_power = _sharpa_synergy_positions(names, "power", 0.85)
        by_name_pre = dict(zip(names, p_pre, strict=True))
        by_name_pinch = dict(zip(names, p_pinch, strict=True))
        by_name_power = dict(zip(names, p_power, strict=True))
        prefix = "left_" if names[0].startswith("left_") else "right_"
        assert by_name_pre[f"{prefix}thumb_CMC_FE"] == pytest.approx(1.43)
        # Tripod pinch tucks the ring finger while the power grasp uses it.
        assert by_name_pinch[f"{prefix}ring_PIP"] > by_name_power[f"{prefix}ring_PIP"]


def test_single_arm_fr3_grasp_hand_and_move_to_stop_on_contact():
    class _SingleArmFr3Env:
        metadata = {
            "control_hz": 20,
            "tactile_feedback": True,
            "robot_id": "panda",
            "supports_gripper_width": False,
            "hand_joint_names": list(FR3_SHARPA_HAND_JOINTS),
        }
        last_obs = {"episode_id": "ep_fr3"}

        def __init__(self):
            self.actions = []
            self.move_calls = 0

        def motion_state(self):
            return {
                "episode_id": "ep_fr3",
                "sim_time_s": 0.0,
                "status": {"active": True, "success": False},
                "robot_state": {
                    "hand_position": [0.0, 0.0, 1.0],
                    "hand_quaternion": [1.0, 0.0, 0.0, 0.0],
                },
            }

        def _execution_result(self, fb):
            return fb

        def plan_path(self, xyz, quat, **kw):
            return {
                "status": "Success",
                "joint_names": ["fr3_joint1"],
                "position": [[i * 0.1] for i in range(10)],
            }

        def control(self, method, payload):
            act = payload["actions"][0]
            self.actions.append(act)
            if act["kind"] == "hand_abs":
                return {
                    "episode_id": "ep_fr3",
                    "sim_time_s": 0.75,
                    "status": {"active": True, "success": False},
                    "robot_state": {
                        "hand_joint_pos": list(act["values"]),
                        "tactile": {
                            "total_force_n": 3.8,
                            "peak_total_force_n": 4.2,
                            "active_fingers": ["thumb", "index"],
                            "stopped_fingers": ["index", "thumb"],
                            "by_finger": {},
                        },
                    },
                }
            self.move_calls += 1
            peak = 14.0 if self.move_calls == 3 else 0.0
            return {
                "episode_id": "ep_fr3",
                "sim_time_s": self.move_calls * 0.05,
                "status": {"active": True, "success": False},
                "robot_state": {
                    "hand_position": [0.0, 0.0, 1.0 - 0.01 * self.move_calls],
                    "hand_quaternion": [1.0, 0.0, 0.0, 0.0],
                    "tactile": {
                        "total_force_n": peak,
                        "peak_total_force_n": peak,
                        "active_fingers": ["index"] if peak > 0 else [],
                        "by_finger": {},
                    },
                },
            }

    env = _SingleArmFr3Env()
    prim = BimanualPrimitives(env, lambda: None)

    grasp = prim.grasp_hand(style="pinch", closure=0.85, steps=15).data
    assert grasp["max_contact_force_n"] == pytest.approx(6.5)
    assert grasp["stopped_fingers"] == ["index", "thumb"]
    assert env.actions[-1]["kind"] == "hand_abs"
    assert env.actions[-1]["joint_names"] == list(FR3_SHARPA_HAND_JOINTS)
    assert env.actions[-1]["max_contact_force_n"] == pytest.approx(6.5)

    move = prim.move_to([0.0, 0.0, 0.9], substeps=10, stop_on_contact_n=12.0).data
    assert env.move_calls == 3
    assert move["stopped_on_contact"] is True
    assert move["stop_reason"] == "contact_stop"
