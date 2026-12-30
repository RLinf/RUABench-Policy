"""Compatibility import for the shared w u07 implementation."""

import sys

from ruabench.task.shared.task_families.w_u07 import w_u07 as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
