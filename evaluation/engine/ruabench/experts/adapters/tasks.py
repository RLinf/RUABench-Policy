"""Built-in per-task entries; concrete task modules remain task-owned."""

from ruabench.experts.adapters.bimanual_tasks import BIMANUAL_AND_DEXTEROUS_ADAPTERS
from ruabench.experts.adapters.single_arm_tasks import SINGLE_ARM_ADAPTERS

_overlap = SINGLE_ARM_ADAPTERS.keys() & BIMANUAL_AND_DEXTEROUS_ADAPTERS.keys()
if _overlap:
    raise ValueError(f"Duplicate built-in expert adapter task IDs: {sorted(_overlap)}")

BUILTIN_ADAPTERS = SINGLE_ARM_ADAPTERS | BIMANUAL_AND_DEXTEROUS_ADAPTERS
