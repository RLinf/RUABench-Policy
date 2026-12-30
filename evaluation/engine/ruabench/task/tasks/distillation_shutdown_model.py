"""Compatibility import for the shared distillation shutdown model implementation."""

import sys

from ruabench.task.shared.task_families.distillation import (
    distillation_shutdown_model as implementation,
)

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
