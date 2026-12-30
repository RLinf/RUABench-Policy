"""Compatibility import for the shared l distill 01 implementation."""

import sys

from ruabench.task.shared.task_families.distillation import l_distill_01 as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
