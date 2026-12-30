"""Compatibility import for the shared conveyor toolbox implementation."""

import sys

from ruabench.task.shared.task_families.conveyor_toolbox import task as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
