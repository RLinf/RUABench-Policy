"""N1.7 native absolute positions, same control interface as the book Ego-Pi run."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

TAG = EmbodimentTag.NEW_EMBODIMENT
GROUPS = {"right_arm": (0,7), "right_hand": (7,29)}
CAMERAS = ["external","right_wrist"]
config = {
    "video": ModalityConfig(delta_indices=[0],modality_keys=CAMERAS),
    "state": ModalityConfig(delta_indices=[0],modality_keys=list(GROUPS)),
    "action": ModalityConfig(delta_indices=list(range(25)),modality_keys=list(GROUPS),
        action_configs=[ActionConfig(rep=ActionRepresentation.ABSOLUTE,type=ActionType.NON_EEF,
                                     format=ActionFormat.DEFAULT) for k in GROUPS]),
    "language": ModalityConfig(delta_indices=[0],modality_keys=["annotation.human.task_description"])
}
register_modality_config(config,embodiment_tag=TAG)
