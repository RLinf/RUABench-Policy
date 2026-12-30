"""Shared single-arm and bimanual observation and joint-action contracts."""

import math
from dataclasses import asdict, dataclass

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.types import Pose
from ruabench.env.planner.actions import RobotAction

PANDA_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
STATE_FIELDS = {
    "joint_positions_rad",
    "gripper_width_m",
    "gripper_open_fraction",
    "gripper_closed_fraction",
}


@dataclass(frozen=True)
class PandaJointContract:
    """Describe decoded Panda joint actions and environment-side scaling.

    ``previous`` deltas are accumulated explicitly before submitting a chunk.
    No DROID, LIBERO, or ManiSkill action conventions are assumed.
    """

    action_kind: str
    control_hz: int
    state_fields: tuple[str, ...]
    gripper_encoding: str
    delta_reference: str | None = None
    execute_steps: int | None = None
    arm_scale: tuple[float, ...] = ()
    arm_offset: tuple[float, ...] = ()
    prompt_field: str = "instruction"
    require_wrist: bool = True
    clip_gripper_width: bool = False

    def __post_init__(self):
        if self.action_kind not in {"joint_abs", "joint_delta"}:
            raise ValueError("action_kind must be joint_abs or joint_delta")
        if (
            isinstance(self.control_hz, (bool, np.bool_))
            or not isinstance(self.control_hz, (int, np.integer))
            or self.control_hz <= 0
        ):
            raise ValueError("control_hz must be a positive integer matching training")
        if not self.state_fields or any(f not in STATE_FIELDS for f in self.state_fields):
            raise ValueError(f"state_fields must select ordered fields from {sorted(STATE_FIELDS)}")
        if len(set(self.state_fields)) != len(self.state_fields):
            raise ValueError("state_fields must not contain duplicates")
        if self.gripper_encoding not in {
            "width_m",
            "open_fraction",
            "closed_fraction",
            "signed_closed",
        }:
            raise ValueError("unsupported gripper_encoding")
        if self.action_kind.endswith("delta"):
            if self.delta_reference not in {"chunk_start", "previous"}:
                raise ValueError("delta actions require delta_reference=chunk_start or previous")
        elif self.delta_reference is not None:
            raise ValueError("absolute actions must not specify delta_reference")
        if self.execute_steps is not None and (
            isinstance(self.execute_steps, (bool, np.bool_))
            or not isinstance(self.execute_steps, (int, np.integer))
            or not 1 <= self.execute_steps <= 256
        ):
            raise ValueError("execute_steps must be in [1, 256]")
        if self.prompt_field not in {"instruction", "task_description"}:
            raise ValueError("prompt_field must be instruction or task_description")
        if not isinstance(self.require_wrist, (bool, np.bool_)):
            raise ValueError("require_wrist must be boolean")
        if not isinstance(self.clip_gripper_width, (bool, np.bool_)):
            raise ValueError("clip_gripper_width must be boolean")
        object.__setattr__(self, "state_fields", tuple(self.state_fields))
        arm_dim = len(PANDA_JOINTS)
        for field in ("arm_scale", "arm_offset"):
            values = tuple(getattr(self, field))
            if values and (len(values) != arm_dim or not np.isfinite(values).all()):
                raise ValueError(f"{field} must have {arm_dim} finite entries")
            object.__setattr__(self, field, values)


def _vector(value, size, name):
    values = np.asarray(value, dtype=np.float64)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return values


def observation_from_request(request, contract):
    """Send public feedback only; never forward object or task ground truth."""
    if tuple(request["joint_names"]) != PANDA_JOINTS:
        raise ValueError("pi05 integration requires Panda joint1..7 ordering")
    if request["control_hz"] != contract.control_hz:
        raise ValueError("Bench control_hz does not match the pi05 action contract")
    joints = _vector(request["positions"], len(PANDA_JOINTS), "joint positions")
    robot = request["robot_state"]
    gap = float(robot["finger_gap"])
    maximum = float(robot["gripper_max_width_m"])
    if not math.isfinite(maximum) or maximum <= 0 or not math.isfinite(gap):
        raise ValueError("invalid measured gripper width or maximum")
    # Measured finger travel can slightly exceed limits due to solver tolerance.
    fraction = np.clip(gap / maximum, 0, 1)
    fields = {
        "joint_positions_rad": joints,
        "gripper_width_m": [gap],
        "gripper_open_fraction": [fraction],
        "gripper_closed_fraction": [1 - fraction],
    }

    def image(key):
        if key not in request:
            return None
        value = np.asarray(request[key])
        if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] not in (3, 4):
            raise ValueError(f"{key} must be HxWx3/4 uint8")
        return value[..., :3].copy()

    main, wrist = image("frame"), image("wrist_frame")
    if main is None or (contract.require_wrist and wrist is None):
        raise ValueError("pi05 requires the configured main/wrist camera observations")
    prompt = request.get(contract.prompt_field)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("pi05 requires a nonempty task prompt")
    return {
        "main_rgb": main,
        "wrist_rgb": wrist,
        "state": np.concatenate(
            [np.asarray(fields[name]) for name in contract.state_fields]
        ).tolist(),
        "prompt": prompt,
        "env_id": request["env_id"],
        "episode_id": request["episode_id"],
        "request_id": request["request_id"],
        "state_sim_time_s": request["sim_time_s"],
        "image_sim_time_s": request["captured_sim_time_s"],
    }


def actions_from_prediction(prediction, request, contract):
    """Validate the complete response before producing native RobotActions."""
    arm_dim = len(PANDA_JOINTS)
    values = np.asarray(prediction, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != arm_dim + 1
        or not 1 <= len(values) <= 256
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"pi05 must return finite [H, {arm_dim + 1}], 1 <= H <= 256")
    if contract.execute_steps is not None:
        if len(values) < contract.execute_steps:
            raise ValueError("prediction is shorter than configured execute_steps")
        values = values[: contract.execute_steps]
    arm = values[:, :-1].copy()
    arm *= np.asarray(contract.arm_scale or (1,) * arm_dim)
    arm += np.asarray(contract.arm_offset or (0,) * arm_dim)
    maximum = float(request["robot_state"]["gripper_max_width_m"])
    grip = values[:, -1].copy()
    if contract.gripper_encoding == "signed_closed":
        if np.any((grip < -1) | (grip > 1)):
            raise ValueError("signed_closed gripper commands must be in [-1, 1]")
        grip = (1 - grip) * maximum / 2
    elif contract.gripper_encoding != "width_m":
        if np.any((grip < 0) | (grip > 1)):
            raise ValueError("fraction gripper commands must be in [0, 1]")
        grip = (1 - grip if contract.gripper_encoding == "closed_fraction" else grip) * maximum
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("invalid native gripper maximum")
    if contract.clip_gripper_width:
        grip = np.clip(grip, 0, maximum)
    elif np.any((grip < 0) | (grip > maximum)):
        raise ValueError("gripper width exceeds native limits")
    kind = contract.action_kind
    if contract.delta_reference == "previous":
        arm = arm.cumsum(axis=0)
    actions = [
        asdict(
            RobotAction(
                robot_id=request["robot_id"],
                kind=kind,
                values=tuple(float(v) for v in row),
                duration_s=1 / contract.control_hz,
                joint_names=PANDA_JOINTS,
                gripper_width_m=float(width),
            )
        )
        for row, width in zip(arm, grip)
    ]
    payload = {"actions": actions}
    if kind.endswith("delta"):
        payload["delta_reference"] = "chunk_start"
    return payload


@dataclass(frozen=True)
class ArmContract:
    arm_id: str
    joint_names: tuple[str, ...]
    hand_joint_names: tuple[str, ...]
    wrist_view: str
    gripper_encoding: str = "width_m"

    @property
    def dimension(self):
        return len(self.joint_names) + (len(self.hand_joint_names) or 1)


@dataclass(frozen=True)
class BimanualContract:
    arms: tuple[ArmContract, ArmContract]
    control_hz: int = 20
    execute_steps: int = 10
    clip_gripper_width: bool = False

    @classmethod
    def from_dict(cls, config):
        values = dict(config)
        arms = tuple(
            ArmContract(
                row["arm_id"],
                tuple(row["joint_names"]),
                tuple(row.get("hand_joint_names", ())),
                row["wrist_view"],
                row.get("gripper_encoding", "width_m"),
            )
            for row in values.pop("arms")
        )
        if (
            len(arms) != 2
            or len({arm.arm_id for arm in arms}) != 2
            or len({arm.wrist_view for arm in arms}) != 2
            or any(
                not arm.arm_id.isidentifier()
                or not arm.wrist_view.startswith("wrist_")
                or not arm.joint_names
                or arm.gripper_encoding not in {"width_m", "open_fraction", "closed_fraction"}
                or (arm.hand_joint_names and arm.gripper_encoding != "width_m")
                or len(set(arm.joint_names + arm.hand_joint_names))
                != len(arm.joint_names + arm.hand_joint_names)
                for arm in arms
            )
        ):
            raise ValueError("Bimanual contract requires two named arms with distinct wrist views")
        contract = cls(arms, **values)
        if contract.control_hz != 20 or not 1 <= contract.execute_steps <= 256:
            raise ValueError("Bimanual position control requires 20 Hz and a bounded action chunk")
        if not isinstance(contract.clip_gripper_width, (bool, np.bool_)):
            raise ValueError("clip_gripper_width must be boolean")
        return contract

    @classmethod
    def load(cls, path):
        config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        return cls.from_dict(config.get("contract", config))

    def metadata(self, protocol="ruabench.pi05.bimanual.v1"):
        return {
            "protocol": protocol,
            "contract": {
                "arm_order": "physical_left_right",
                "control_hz": self.control_hz,
                "execute_steps": self.execute_steps,
                "clip_gripper_width": self.clip_gripper_width,
                "arms": [
                    dict(
                        arm_id=arm.arm_id,
                        joint_names=list(arm.joint_names),
                        hand_joint_names=list(arm.hand_joint_names),
                        wrist_view=arm.wrist_view,
                        gripper_encoding=arm.gripper_encoding,
                    )
                    for arm in self.arms
                ],
            },
        }


def training_arm_order(arms, robots):
    """Identify the model's physical left and right arms in the robots' base frames."""
    first, second = arms
    try:
        first_pose = Pose(**robots[first.arm_id]["base_pose"])
        second_pose = Pose(**robots[second.arm_id]["base_pose"])
    except KeyError as exc:
        raise ValueError("Bimanual policy requires the configured pose of each robot base") from exc
    second_side = first_pose.inverse().apply(second_pose.position_m)[1]
    first_side = second_pose.inverse().apply(first_pose.position_m)[1]
    if min(abs(first_side), abs(second_side)) <= 1e-6 or first_side * second_side >= 0:
        raise ValueError("Bimanual policy cannot determine physical sides from these robot bases")
    return (second, first) if second_side > 0 else (first, second)


def bimanual_rgb(raw):
    image = np.asarray(raw)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError("Bimanual pi05 requires HxWx3 or HxWx4 uint8 camera frames")
    return image[..., :3]


def bimanual_observation_from_request(observation, contract):
    if observation["control_hz"] != contract.control_hz:
        raise ValueError("Bimanual pi05 controller frequency differs from the checkpoint")
    arms = observation["robots"]
    if set(arms) != {arm.arm_id for arm in contract.arms}:
        raise ValueError("Bimanual pi05 arm IDs differ from the checkpoint")
    left, right = training_arm_order(contract.arms, arms)
    ordered_arms = (left, right)
    state_parts = []
    gripper_limits = {}
    for arm in ordered_arms:
        measured = arms[arm.arm_id]
        hand_state = measured["state"]
        if (
            tuple(measured["joint_names"]) != arm.joint_names
            or tuple(hand_state.get("hand_joint_names", ())) != arm.hand_joint_names
        ):
            raise ValueError(f"Joint order for {arm.arm_id} differs from the checkpoint")
        hand = hand_state["hand_joint_pos"] if arm.hand_joint_names else [hand_state["finger_gap"]]
        if not arm.hand_joint_names and (
            contract.clip_gripper_width or arm.gripper_encoding != "width_m"
        ):
            maximum = float(hand_state["gripper_max_width_m"])
            if not math.isfinite(maximum) or maximum <= 0:
                raise ValueError(f"Invalid gripper width limit for {arm.arm_id}")
            gripper_limits[arm.arm_id] = maximum
        if arm.gripper_encoding != "width_m":
            fraction = np.clip(hand[0] / maximum, 0.0, 1.0)
            hand = [1 - fraction if arm.gripper_encoding == "closed_fraction" else fraction]
        state_parts.extend((*measured["positions"], *hand))
    state = np.asarray(state_parts, dtype=np.float32)
    width = sum(arm.dimension for arm in contract.arms)
    if state.shape != (width,) or not np.isfinite(state).all():
        raise ValueError("Invalid measured bimanual state")
    wrist = observation["wrist_rgbs"]
    ids = {key: observation[key] for key in ("env_id", "episode_id", "request_id")}
    inputs = {
        **ids,
        "main_rgb": bimanual_rgb(observation["main_rgb"]),
        "left_wrist_rgb": bimanual_rgb(wrist[left.wrist_view]),
        "right_wrist_rgb": bimanual_rgb(wrist[right.wrist_view]),
        "state": state,
        "prompt": observation["instruction"],
    }
    return inputs, ordered_arms, gripper_limits


def bimanual_actions_from_prediction(response, contract, ordered_arms, gripper_limits):
    left, right = ordered_arms
    width = sum(arm.dimension for arm in contract.arms)
    actions = np.asarray(response["actions"], dtype=float)
    if (
        actions.ndim != 2
        or actions.shape[1] != width
        or len(actions) < contract.execute_steps
        or not np.isfinite(actions).all()
    ):
        raise ValueError("Checkpoint did not return complete finite bimanual action rows")
    result = {
        left.arm_id: actions[: contract.execute_steps, : left.dimension].copy(),
        right.arm_id: actions[: contract.execute_steps, left.dimension :].copy(),
    }
    for arm in ordered_arms:
        if arm.arm_id in gripper_limits:
            maximum = gripper_limits[arm.arm_id]
            width = result[arm.arm_id][:, -1]
            if arm.gripper_encoding != "width_m":
                if np.any((width < 0) | (width > 1)):
                    raise ValueError(f"Invalid normalized gripper width for {arm.arm_id}")
                if arm.gripper_encoding == "closed_fraction":
                    width = 1 - width
                width = width * maximum
            if contract.clip_gripper_width:
                width = np.clip(width, 0.0, maximum)
            result[arm.arm_id][:, -1] = width
    return result
