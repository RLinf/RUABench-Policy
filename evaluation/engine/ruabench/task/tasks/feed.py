"""Compatibility import for the shared feed implementation."""

import sys

from ruabench.task.shared.task_families.feed import feed as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
