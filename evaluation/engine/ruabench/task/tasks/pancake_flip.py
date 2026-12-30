"""Compatibility import for the shared pancake flip implementation."""

import sys

from ruabench.task.shared.task_families.tabletop_food import pancake_flip as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
