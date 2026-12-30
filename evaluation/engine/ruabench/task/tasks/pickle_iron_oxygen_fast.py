"""Compatibility import for the shared pickle iron oxygen fast implementation."""

import sys

from ruabench.task.shared.task_families.iron_oxygen import pickle_iron_oxygen_fast as implementation

# Keep a single namespace so legacy monkeypatches still reach executing code.
sys.modules[__name__] = implementation
