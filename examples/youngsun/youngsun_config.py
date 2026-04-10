from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig


youngsun_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["top"],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "q_left",
            "q_right",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(0, 16)),
        modality_keys=[
            "q_left",
            "q_right",
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

# Keep this example usable as an external custom modality config path.
# If you want to use the built-in Youngsun tag, use EmbodimentTag.YOUNGSUN in training scripts.
register_modality_config(youngsun_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
