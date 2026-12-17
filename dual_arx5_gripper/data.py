"""ARX5 training data always places the physical left arm first."""

import json

from shared.gripper import prepare_lerobot as prepare_lerobot

FOLDER = "dual-arm-arx5"
SMOKE_EPISODE = "B-COFFEE-01/home/seed_000000"
INPUT_FILES = ("trajectory.hdf5", "external.mp4", "wrist_left.mp4", "wrist_right.mp4")
ROBOT = "arx5_dual"
EMBODIMENT = "dual_arm_arx5_gripper"
CAMERAS = {"cam_high": "agentview", "cam_left_wrist": "wrist_left", "cam_right_wrist": "wrist_right"}
_ARM = [f"joint{i}" for i in range(1, 7)] + ["finger_gap_m"]
JOINTS = [f"{side}/{name}" for side in ("left", "right") for name in _ARM]


def joint_order(attrs):
    """Read the recording order before canonicalizing both state and action."""
    arms = json.loads(attrs["arm_names"])
    if sorted(arms) != ["left", "right"]:
        raise ValueError("Expected left and right ARX5 arms")
    return [f"{side}/{name}" for side in arms for name in _ARM]
