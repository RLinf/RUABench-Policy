from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

TAG = EmbodimentTag.NEW_EMBODIMENT
CAMERAS = ["front", "left_wrist", "right_wrist"]
GROUPS = {
    "left_arm": (0, 6),
    "left_gripper": (6, 7),
    "right_arm": (7, 13),
    "right_gripper": (13, 14),
}
ARMS = {"left_arm", "right_arm"}

config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=CAMERAS),
    "state": ModalityConfig(delta_indices=[0], modality_keys=list(GROUPS)),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=list(GROUPS),
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.RELATIVE if key in ARMS else ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
                state_key=key if key in ARMS else None,
            )
            for key in GROUPS
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(config, embodiment_tag=TAG)
