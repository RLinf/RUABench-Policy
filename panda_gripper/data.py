"""Panda recordings use seven joint angles followed by the full finger gap."""

from shared.gripper import prepare_lerobot as prepare_lerobot

FOLDER = "single-arm-panda"
SMOKE_EPISODE = "C-TR-01/warehouse/episode_000001_seed_000000"
INPUT_FILES = ("trajectory.hdf5", "external.mp4", "wrist.mp4")
ROBOT = "panda"
EMBODIMENT = "single_arm_panda_gripper"
CAMERAS = {"image": "agentview", "wrist_image": "wrist"}
JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + ["finger_gap_m"]


def joint_order(attrs):
    return JOINTS
