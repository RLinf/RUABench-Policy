"""Compatibility import for the shared distillation receiver geometry implementation."""

import sys

from ruabench.task.shared.task_families.distillation import (
    distillation_receiver_geometry as implementation,
)

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
