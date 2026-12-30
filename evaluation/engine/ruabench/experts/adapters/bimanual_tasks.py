"""Adapter entries for tasks with dual-arm grippers or Sharpa hands."""

from ruabench.experts.adapters.protocol import ExpertAdapter
from ruabench.experts.adapters.shared_single_arm import TaskDelegatingExpertAdapter

# The exact delegating class keeps the original task object as the sequence query source.
# Dedicated runners and native task controllers keep their existing dispatch paths.
BIMANUAL_AND_DEXTEROUS_ADAPTERS: dict[str, type[ExpertAdapter]] = dict.fromkeys(
    (
        "B-COFFEE-01",
        "B-CUP-SEARCH-01",
        "B-KIT-COMPLETE-01",
        "B-LABEL-UP-03",
        "B-LEGO-PYRAMID-CONVEYOR-01",
        "B-MATCH-LAMP-01",
        "B-ORDER-KIT-01",
        "B-ROT-INSERT-01",
        "B-TOMATO-CONVEYOR-01",
        "B-TRAY-BALL-01",
        "B-WORD-ASSEMBLY-01",
        "BASKET-RECOVER-DUAL-01",
        "BOOK-EXTRACT-DUAL-01",
        "COLD-RETRIEVE-DUAL-01",
        "D-LEAK-02-DUAL",
        "TRACK-CLEAR-DUAL-01",
        "W-U02-DUAL",
        "W-U08-DUAL",
        "W-U15-DUAL",
        "B-TOOLBOX-01",
        "DX-EGG-01",
        "DX-JET-01",
        "DX-PETRI-01",
        "DX-TEA-01",
        "DX-TITRATE-01",
    ),
    TaskDelegatingExpertAdapter,
)
