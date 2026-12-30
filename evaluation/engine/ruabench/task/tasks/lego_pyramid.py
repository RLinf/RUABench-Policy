"""Compatibility import for the shared lego pyramid implementation."""

import sys

from ruabench.task.shared.task_families.lego_pyramid import lego_pyramid as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
