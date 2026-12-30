"""Compatibility import for the shared storage implementation."""

import sys

from ruabench.task.shared.clutter import (
    choose_clutter,
    clutter_overlaps,
    layout_clutter,
    record_clutter,
)
from ruabench.task.shared.task_families.tabletop_food import storage as implementation

implementation._choose = choose_clutter
implementation._layout = layout_clutter
implementation._overlaps = clutter_overlaps
implementation._record = record_clutter
implementation.register_decoy_dependencies(
    lambda: (
        implementation._choose,
        implementation._layout,
        implementation._overlaps,
        implementation._record,
    )
)

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
