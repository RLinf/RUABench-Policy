"""Compatibility import for the shared w u02 implementation."""

import sys

from ruabench.task.shared.task_families.w_u02 import w_u02 as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
