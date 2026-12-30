"""Per-task expert adapter interfaces and registry."""

from ruabench.experts.adapters.protocol import ExpertAdapter, ExpertCapabilities
from ruabench.experts.adapters.registry import register_expert_adapter, resolve_expert_adapter
from ruabench.experts.adapters.shared_single_arm import (
    SharedSingleArmExpertAdapter,
    TaskDelegatingExpertAdapter,
)

__all__ = [
    "ExpertAdapter",
    "ExpertCapabilities",
    "SharedSingleArmExpertAdapter",
    "TaskDelegatingExpertAdapter",
    "register_expert_adapter",
    "resolve_expert_adapter",
]
