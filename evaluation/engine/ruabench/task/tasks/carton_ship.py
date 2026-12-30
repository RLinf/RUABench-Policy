"""Compatibility import for the shared carton ship implementation."""

import sys

from ruabench.task.shared.task_families.carton_track import carton_ship as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
