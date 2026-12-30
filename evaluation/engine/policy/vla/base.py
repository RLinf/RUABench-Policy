"""Turn model predictions into native single- or multi-arm action chunks."""

from abc import ABC, abstractmethod

from ruabench.env.planner.action_chunks import VLAAdapter


class BaseVLAClient(ABC):
    @abstractmethod
    def predict(self, observation):
        """Return action rows in the declared native action representation."""


def make_vla_policy(model, *, action_kind="joint_abs", max_chunk_actions=256, timing=None):
    adapter = VLAAdapter(model, action_kind=action_kind, max_chunk_actions=max_chunk_actions)
    if timing is None:
        return adapter

    def evaluate(request):
        return {**adapter(request), **timing()}

    return evaluate


def make_bimanual_vla_policy(model, **options):
    adapter = make_vla_policy(model, **options)

    def evaluate(request):
        if not request.get("robots"):
            raise ValueError("a bimanual policy requires named robot observations")
        return adapter(request)

    return evaluate
