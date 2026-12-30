"""Compatibility import for the shared iron oxygen implementation."""

import sys

from ruabench.task.shared.task_families.iron_oxygen import iron_oxygen as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
