"""Compatibility import for the shared d leak 02 implementation."""

import sys

from ruabench.task.shared.task_families.d_leak import d_leak_02 as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
