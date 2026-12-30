"""Compatibility import for the shared lid prop implementation."""

import sys

from ruabench.task.shared.task_families.iron_oxygen import lid_prop as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
