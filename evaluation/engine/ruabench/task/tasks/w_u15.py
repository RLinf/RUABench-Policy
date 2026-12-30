"""Compatibility import for the shared w u15 implementation."""

import sys

from ruabench.task.shared.task_families.w_u15 import w_u15 as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
