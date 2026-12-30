"""Compatibility import for the shared track clear implementation."""

import sys

from ruabench.task.shared.task_families.carton_track import track_clear as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
