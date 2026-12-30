"""Run the dual-hand tableware expert through RUABenchEnvironment at 20 Hz."""

import json
import os
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pinocchio as pin
from omegaconf import OmegaConf


def _fk_finger_pad(hand, arm_q, hand_q, digit):
    actual = hand.q.copy()
    actual[hand.order[:6]] = arm_q
    actual[hand.order[6:]] = hand_q
    pin.framesForwardKinematics(hand.model, hand.data, actual)
    fid = hand.model.getFrameId(f"{hand.side}_{digit}_elastomer")
    offset = np.array([0.0, -0.021 if digit == "thumb" else -0.018, 0.0])
    return (hand.data.oMf[fid].act(offset) + hand.base).tolist()


def _load_hand_stiffness(model, side):
    meta_path = Path(model["usd_path"]).parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    variant = model.get("mount_variant", "compact")
    joints = meta["hands"][variant][side]["calibrated_hand_joints"]
    kp = np.array(
        [float(joints[name]["stiffness_nm_per_rad"]) for name in model["finger_joint_names"]],
        dtype=np.float64,
    )
    if not np.all(kp > 0.0):
        raise RuntimeError(f"missing hand actuator stiffness for {side}: {kp}")
    return kp


def run(config, _session):
    from ruabench.env.robot.config import arm_configs, model_config
    from ruabench.experts.tasks.dex_fingers import FingerIK
    from ruabench.experts.tasks.dex_tableware import TeaExpert, measured
    from ruabench.runner.environment import RUABenchEnvironment

    output = Path(config.run.output)
    output.mkdir(parents=True, exist_ok=True)
    manual = replace(
        config,
        policy=OmegaConf.merge(config.policy, {"kind": "none"}),
        resolution_args=None,
    )
    previous = os.environ.get("RUABENCH_OFFLINE_EXPERT_STATE")
    os.environ["RUABENCH_OFFLINE_EXPERT_STATE"] = "1"
    try:
        env = RUABenchEnvironment(manual, action_mode="joint_abs")
        arms_cfg = arm_configs(config.environment.robot)
        robot_stubs = {}
        hands = {}
        hand_stiffness = {}
        right_curl_ids = []
        right_thumb_ids = []
        left_press_ids = []
        for side, arm_cfg in arms_cfg.items():
            model = model_config(arm_cfg)
            base_pos = list(arm_cfg.position_m)
            stub = SimpleNamespace(
                model=model,
                arm_ids=list(range(len(model["arm_joint_names"]))),
                description=lambda pos=base_pos: {"base_pose": {"position_m": pos}},
            )
            robot_stubs[side] = stub
            hands[side] = FingerIK(side, stub)
            hand_stiffness[side] = _load_hand_stiffness(model, side)
            if side == "right":
                right_curl_ids = [
                    i
                    for i, name in enumerate(model["finger_joint_names"])
                    if any(
                        k in name for k in ("index_PIP", "index_DIP", "middle_PIP", "middle_DIP")
                    )
                ]
                right_thumb_ids = [
                    i for i, name in enumerate(model["finger_joint_names"]) if "thumb_" in name
                ]
            else:
                _im_slope = {"MCP_FE": 19.1, "MCP_AA": -1.9, "PIP": -28.9, "DIP": -8.4}
                _th_slope = {
                    "CMC_FE": 7.9,
                    "CMC_AA": -0.6,
                    "MCP_FE": -14.2,
                    "MCP_AA": -6.0,
                    "IP": -9.0,
                }
                left_press_ids = []
                for i, name in enumerate(model["finger_joint_names"]):
                    if "index_" in name or "middle_" in name:
                        for suf, val in _im_slope.items():
                            if name.endswith(suf):
                                left_press_ids.append((i, val))
                                break
                    elif "thumb_" in name:
                        for suf, val in _th_slope.items():
                            if name.endswith(suf):
                                left_press_ids.append((i, 0.60 * val))
                                break

        expert = TeaExpert()
        with closing(env):
            obs, info = env.reset()
            control_hz = float(env.action_spec["control_hz"])
            dt_ctrl = 1.0 / control_hz
            prev = ""
            done = bool(info.get("success", [False])[0])
            thumb_scale_cur = 1.00
            left_spring_cur = 0.0
            while not done:
                state = env.world_state()[0]
                proprio = {}
                for side in hands:
                    arm_q = np.asarray(
                        obs["proprio"][side]["joint_position"][0][:6], dtype=np.float64
                    )
                    hand_q = np.asarray(
                        obs["proprio"][side]["hand_joint_position"][0], dtype=np.float64
                    )
                    proprio[side] = (arm_q, hand_q)
                if expert.phase in ("grip", "press_lid"):
                    arm_q, hand_q = proprio["right"]
                    state["handle_pads"] = {
                        digit: _fk_finger_pad(hands["right"], arm_q, hand_q, digit)
                        for digit in ("thumb", "index", "middle")
                    }
                if expert.phase not in ("approach", "descend", "grip"):
                    arm_q, hand_q = proprio["left"]
                    state["lid_pads"] = {
                        digit: _fk_finger_pad(hands["left"], arm_q, hand_q, digit)
                        for digit in expert.lid_digits
                    }
                goals = expert.step(state, dt_ctrl)
                if expert.phase != prev:
                    print(f"{state['sim_time_s']:.2f} {expert.phase}", flush=True)
                    prev = expert.phase
                if getattr(expert, "rebind", False):
                    for hand in hands.values():
                        hand.carry_frame = None
                        hand.turn_frame = None
                        hand.spin_wrist = None
                arms_payload = {}
                for side, target in goals.items():
                    arm_q, hand_q = proprio[side]
                    rstate = {"joint_pos": arm_q, "hand_joint_pos": hand_q}
                    robot = robot_stubs[side]
                    carry = getattr(
                        expert, "transport" if side == "right" else "left_transport", None
                    )
                    withdrawal = getattr(expert, "withdrawal", {}).get(side)
                    home_speed = getattr(expert, "home_speeds", {}).get(side)
                    if withdrawal is not None:
                        q = hands[side].translate_wrist(withdrawal, dt_ctrl)
                    elif home_speed is not None:
                        q = hands[side].return_home(home_speed, dt_ctrl)
                    elif carry is not None:
                        item, xyz, attitude = carry
                        origin, rotation = measured(state["entities"][item])
                        q = hands[side].carry_pot(origin, rotation, xyz, attitude, dt_ctrl)
                        if side == "right" and expert.phase in ("lift", "aim", "pour", "right"):
                            q = hands[side].recover_tea_thumb(
                                robot, rstate, origin, rotation, dt_ctrl
                            )
                    elif side == "right":
                        q = hands[side].grasp_tea_handle(expert, dt_ctrl)
                    else:
                        q = hands[side].press_tea_lid(
                            target["index"],
                            expert.lid_wrist,
                            dt_ctrl,
                            expert.middle_depth,
                            expert.thumb_depth,
                        )
                    if withdrawal is None:
                        hands[side].retreat_origin = None
                    q_arm = np.asarray(q[:6], dtype=np.float32)
                    q_hand = np.asarray(q[6:], dtype=np.float64)
                    effort = None
                    if side == "right" and expert.phase not in ("approach", "descend"):
                        _, potrot = measured(state["entities"]["pot"])
                        cl = (
                            min(1.0, max(0.0, (state["sim_time_s"] - expert.start) / 0.8))
                            if expert.phase == "grip"
                            else 1.0
                        )
                        preload = (
                            min(1.0, max(0.0, (state["sim_time_s"] - expert.start - 0.5) / 2.0))
                            if expert.phase == "press_lid"
                            else float(expert.phase in ("lift", "aim", "pour", "right"))
                        )
                        pitch_error = 0.0
                        if expert.transport and expert.phase in ("lift", "aim", "pour", "right"):
                            pitch_error = float(
                                np.clip(
                                    (expert.transport[2].inv() * potrot).as_rotvec()[1],
                                    -0.15,
                                    0.25,
                                )
                            )
                        effort = hands[side].tea_pinch_effort(
                            robot, rstate, potrot, cl, preload, pitch_error
                        )
                    elif side == "left" and expert.lid_load is not None:
                        _, lid_rotation = measured(state["entities"]["pot"])
                        effort = hands[side].tea_lid_effort(robot, rstate, lid_rotation, 0.40)
                    if effort is not None:
                        finger = hands[side].order[6:]
                        # RUABenchEnvironment linearly ramps hand_positions_rad from measured hand_q
                        # to target over each 50 ms step (~55% average torque); scale feedforward
                        # effort/kp passively (1.85 right handle, 1.65 left lid) and keep the right
                        # index/middle PIP+DIP curled inside the handle loop during carry/pour.
                        gain = 1.85 if side == "right" else 1.65
                        delta_q = gain * np.asarray(effort, dtype=np.float64) / hand_stiffness[side]
                        if side == "right" and expert.phase in ("lift", "aim", "pour", "right"):
                            thumb_tgt = 1.0 if expert.phase == "lift" else 1.28
                            thumb_scale_cur += float(
                                np.clip(
                                    thumb_tgt - thumb_scale_cur, -0.25 * dt_ctrl, 0.25 * dt_ctrl
                                )
                            )
                            for j in right_thumb_ids:
                                delta_q[j] *= thumb_scale_cur
                            for j in right_curl_ids:
                                delta_q[j] = max(delta_q[j], 0.28)
                        elif side == "left" and expert.phase in ("aim", "pour", "right"):
                            ls_on = expert.phase == "pour" and (
                                expert.station < 5
                                or (expert.return_attitude is None and expert.tilt >= 55.0)
                            )
                            ls_tgt_now = (
                                0.00265
                                if expert.station == 5
                                else (0.0027 if expert.station >= 3 else 0.0024)
                            )
                            ls_goal = ls_tgt_now if ls_on else 0.0
                            ls_rate = (
                                (0.0068 if ls_on else 0.0018) if expert.station == 5 else 0.0025
                            )
                            left_spring_cur += float(
                                np.clip(
                                    ls_goal - left_spring_cur, -ls_rate * dt_ctrl, ls_rate * dt_ctrl
                                )
                            )
                            if left_spring_cur > 0.0:
                                for j, slp in left_press_ids:
                                    delta_q[j] += left_spring_cur * slp
                        q_hand = np.clip(
                            q_hand + delta_q,
                            hands[side].lo[finger],
                            hands[side].hi[finger],
                        )
                    arms_payload[side] = {
                        "values": q_arm[None, None, :],
                        "hand_positions_rad": np.asarray(q_hand, dtype=np.float32)[None, None, :],
                    }
                obs, _, terminated, truncated, info = env.chunk_step({"arms": arms_payload})
                done = bool(terminated[0] or truncated[0])
    finally:
        if previous is None:
            os.environ.pop("RUABENCH_OFFLINE_EXPERT_STATE", None)
        else:
            os.environ["RUABENCH_OFFLINE_EXPERT_STATE"] = previous

    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    outcome = (
        result["environments"][0].get("outcome")
        if isinstance(result.get("environments"), list) and result["environments"]
        else result.get("outcome")
    )
    print(json.dumps(result["environments"][0] if "environments" in result else result), flush=True)
    return 0 if outcome == "success" else 1
