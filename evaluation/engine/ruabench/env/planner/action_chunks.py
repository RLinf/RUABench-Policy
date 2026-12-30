"""Adapt a model's action array to the sequential chunk worker interface."""

from dataclasses import asdict

import numpy as np

from ruabench.env.planner.actions import RobotAction


def is_policy_finish(value):
    return isinstance(value, dict) and value.keys() == {"finish"} and value["finish"] is True


class VLAAdapter:
    """Wrap predict(observation) -> [H, D] without requiring IDs from the model.

    Joint rows contain absolute joint radians followed by gripper width in meters.
    EE rows contain robot-base xyz, quaternion wxyz, then gripper width in meters.
    Model-specific normalization and delta conversion belong in predict().
    """

    def __init__(self, model, *, action_kind="joint_abs", max_chunk_actions=256):
        if action_kind not in {"joint_abs", "ee_abs"}:
            raise ValueError("VLA adapter requires joint_abs or ee_abs actions")
        if (
            isinstance(max_chunk_actions, (bool, np.bool_))
            or not isinstance(max_chunk_actions, (int, np.integer))
            or max_chunk_actions < 1
        ):
            raise ValueError("max_chunk_actions must be positive")
        self.model, self.action_kind = model, action_kind
        self.max_chunk_actions = max_chunk_actions

    def __call__(self, request):
        observation = {
            "instruction": request["instruction"],
            "task_description": request.get("task_description", request["instruction"]),
            "main_rgb": np.asarray(request["frame"])[..., :3].copy(),
            "wrist_rgb": np.asarray(request["wrist_frame"])[..., :3].copy()
            if "wrist_frame" in request
            else None,
            "robot_state": request["robot_state"],
            "joint_positions_rad": request["positions"],
            "state_sim_time_s": request["sim_time_s"],
            "image_sim_time_s": request["captured_sim_time_s"],
        }
        observation.update(
            {
                key: request[key]
                for key in ("env_id", "episode_id", "request_id", "control_hz")
                if key in request
            }
        )
        if "depth_frame" in request:
            observation["main_depth"] = np.asarray(request["depth_frame"]).copy()
        if "wrist_depth_frame" in request:
            observation["wrist_depth"] = np.asarray(request["wrist_depth_frame"]).copy()
        if "depth_units" in request:
            observation["depth_units"] = request["depth_units"]
        # Single dexterous controllers consume a flat native action chunk, while
        # the model sees the same named-arm contract as a multi-arm hand policy.
        single_hand = (
            "robots" not in request and request["robot_state"].get("hand_joint_units") == "rad"
        )
        if single_hand:
            name = request["robot_id"]
            arm = {
                "joint_names": request["joint_names"],
                "positions": request["positions"],
                "state": request["robot_state"],
                "hand_joint_limits_rad": request["hand_joint_limits_rad"],
            }
            observation["episode_seed"] = request["episode_seed"]
            observation["robots"] = {name: arm}
            observation["wrist_rgbs"] = {name: observation["wrist_rgb"]}
        if "robots" in request:
            observation["robots"] = request["robots"]
            if "wrist_frames" in request:
                observation["wrist_rgbs"] = {
                    name: np.asarray(image)[..., :3].copy()
                    for name, image in request["wrist_frames"].items()
                }
            if "wrist_depth_frames" in request:
                observation["wrist_depths"] = {
                    name: np.asarray(depth).copy()
                    for name, depth in request["wrist_depth_frames"].items()
                }
        prediction = self.model.predict(observation)
        if is_policy_finish(prediction):
            return {"finish": True}
        if "robots" in observation:
            if not isinstance(prediction, dict) or (single_hand and prediction.keys() != {name}):
                raise ValueError(
                    "named-arm policy must return a mapping from arm_id to action rows"
                )
            result = {}
            for name, rows in prediction.items():
                arm = observation["robots"][name]
                values = np.asarray(rows, dtype=float)
                names = tuple(arm["joint_names"]) if self.action_kind == "joint_abs" else ()
                hands = tuple(arm.get("state", {}).get("hand_joint_names", ()))
                if hands and not names:
                    raise ValueError(f"{name}: dexterous policy requires joint_abs")
                arm_width = len(names) if names else 7
                dimension = arm_width + (len(hands) if hands else 1)
                if (
                    values.ndim != 2
                    or values.shape[1] != dimension
                    or not 1 <= len(values) <= self.max_chunk_actions
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(f"{name}: expected [H,{dimension}] actions")
                result[name] = {
                    "actions": [
                        asdict(
                            RobotAction(
                                name,
                                self.action_kind,
                                tuple(float(v) for v in row[:arm_width]),
                                1 / request["control_hz"],
                                names,
                                None if hands else float(row[-1]),
                                hand_joint_names=hands,
                                hand_positions_rad=(
                                    tuple(float(v) for v in row[arm_width:]) if hands else ()
                                ),
                            )
                        )
                        for row in values
                    ]
                }
            return result[request["robot_id"]] if single_hand else {"arms": result}
        values = np.asarray(prediction, dtype=float)
        names = tuple(request["joint_names"]) if self.action_kind == "joint_abs" else ()
        dimension = len(names) + 1 if names else 8
        if (
            values.ndim != 2
            or values.shape[1] != dimension
            or not 1 <= len(values) <= self.max_chunk_actions
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"VLA must return a finite [H, {dimension}] action array")
        return {
            "actions": [
                asdict(
                    RobotAction(
                        robot_id=request["robot_id"],
                        kind=self.action_kind,
                        values=tuple(float(value) for value in row[:-1]),
                        duration_s=1 / request["control_hz"],
                        joint_names=names,
                        gripper_width_m=float(row[-1]),
                    )
                )
                for row in values
            ]
        }
