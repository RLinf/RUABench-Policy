"""Compatibility import for the shared distillation shutdown visuals implementation."""

import sys

from ruabench.task.shared.task_families.distillation import (
    distillation_shutdown_visuals as implementation,
)

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
