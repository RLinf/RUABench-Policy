"""Compatibility import for the shared book extract implementation."""

import sys

from ruabench.task.shared.task_families.book_extract import book_extract as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
