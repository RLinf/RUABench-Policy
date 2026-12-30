"""Compatibility import for the shared order carton schedule implementation."""

import sys

from ruabench.task.shared.task_families.carton_track import order_carton_schedule as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
