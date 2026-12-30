"""Adapter entries for the registered single-arm task recipes."""

from ruabench.experts.adapters.protocol import ExpertAdapter
from ruabench.experts.adapters.shared_single_arm import (
    SharedSingleArmExpertAdapter,
    TaskDelegatingExpertAdapter,
)

SINGLE_ARM_ADAPTERS: dict[str, type[ExpertAdapter]] = {
    # Tabletop manipulation, storage, and order assembly.
    "BALL-REFLECT-01": SharedSingleArmExpertAdapter,
    "BASKET-RECOVER-01": SharedSingleArmExpertAdapter,
    "BOOK-EXTRACT-01": SharedSingleArmExpertAdapter,
    "C-BOWL-SETS": SharedSingleArmExpertAdapter,
    "C-ORDER-CARTON-LAPTOP": SharedSingleArmExpertAdapter,
    "C-PROP-TOOL-SORT-01": SharedSingleArmExpertAdapter,
    "C-STEAK-SERVICE": SharedSingleArmExpertAdapter,
    "COLD-RETRIEVE-01": SharedSingleArmExpertAdapter,
    "CUP-BOUNCE-01": SharedSingleArmExpertAdapter,
    "CUP-SEARCH-01": SharedSingleArmExpertAdapter,
    "DRAWER-DISPATCH-01": SharedSingleArmExpertAdapter,
    "LID-PROP-01": SharedSingleArmExpertAdapter,
    "PANCAKE-FLIP-01": SharedSingleArmExpertAdapter,
    "W-CUP-RESCUE-01": SharedSingleArmExpertAdapter,
    "WIND-SHIELD-01": SharedSingleArmExpertAdapter,
    "WORD-ASSEMBLY-01": SharedSingleArmExpertAdapter,
    # Conveyor, parcel, and track recipes.
    "C-TR-01": SharedSingleArmExpertAdapter,
    "C-TR-02": SharedSingleArmExpertAdapter,
    "CARTON-SHIP-01": SharedSingleArmExpertAdapter,
    "TRACK-CLEAR-01": SharedSingleArmExpertAdapter,
    "TRACK-PACK-01": SharedSingleArmExpertAdapter,
    # Laboratory and apparatus recipes.
    "C-EXTRACT-TITRATE": SharedSingleArmExpertAdapter,
    "C-PICKLE-IRON-OXYGEN": SharedSingleArmExpertAdapter,
    "D-LEAK-02": SharedSingleArmExpertAdapter,
    "F-DEV-01": SharedSingleArmExpertAdapter,
    "L-CARBONATE-01": SharedSingleArmExpertAdapter,
    "L-DISTILL-01": SharedSingleArmExpertAdapter,
    "L-EXTRACT-01": SharedSingleArmExpertAdapter,
    "L-TITRATE-01": SharedSingleArmExpertAdapter,
    "R-ELECTRORECOVERY-01": SharedSingleArmExpertAdapter,
    "R-FOAM-01": SharedSingleArmExpertAdapter,
    "R-IRON-OXYGEN-01": SharedSingleArmExpertAdapter,
    "R-PICKLE-01": SharedSingleArmExpertAdapter,
    # Warehouse recipes, including the already shared W-U03 skill overrides.
    "W-U01": SharedSingleArmExpertAdapter,
    "W-U02": SharedSingleArmExpertAdapter,
    "W-U03": SharedSingleArmExpertAdapter,
    "W-U07": SharedSingleArmExpertAdapter,
    "W-U08": SharedSingleArmExpertAdapter,
    "W-U12": SharedSingleArmExpertAdapter,
    "W-U14": SharedSingleArmExpertAdapter,
    "W-U15": SharedSingleArmExpertAdapter,
    # Keep direct task dispatch for braced placement and conveyor timing overrides.
    "W-U17": TaskDelegatingExpertAdapter,
}
