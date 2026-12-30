"""Compatibility import for the shared cup search clearance implementation."""

import sys

from ruabench.task.shared.task_families.cup_ball import cup_search_clearance as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
