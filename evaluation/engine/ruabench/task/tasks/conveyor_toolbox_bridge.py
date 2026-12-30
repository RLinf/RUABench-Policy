"""Compatibility import for the shared conveyor toolbox bridge implementation."""

import sys

from ruabench.task.shared.task_families.conveyor_toolbox import bridge as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
