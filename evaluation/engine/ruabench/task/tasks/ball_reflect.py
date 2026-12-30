"""Compatibility import for the shared ball reflect implementation."""

import sys

from ruabench.task.shared.task_families.cup_ball import ball_reflect as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
