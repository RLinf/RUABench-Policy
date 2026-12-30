"""Native chunk adapter for a stateful world action model."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ruabench.env.planner.action_chunks import VLAAdapter


@dataclass(frozen=True)
class WAMModelMeta:
    action_kind: str = "joint_abs"
    max_chunk_actions: int = 256


@dataclass(frozen=True)
class WAMPrediction:
    actions: np.ndarray | dict[str, np.ndarray]
    model_inference_s: float | None = None
    world_rollout_s: float | None = None
    action_decode_s: float | None = None

    def timing(self):
        durations = {}
        for name in ("model_inference_s", "world_rollout_s", "action_decode_s"):
            value = getattr(self, name)
            if value is None:
                continue
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite nonnegative duration")
            if name != "model_inference_s" and (
                self.model_inference_s is None or value > self.model_inference_s
            ):
                raise ValueError(f"{name} exceeds or lacks total server inference time")
            durations[name] = float(value)
        return durations


class BaseWAMClient(ABC):
    meta = WAMModelMeta()

    @abstractmethod
    def reset(self):
        """Clear this client's rollout state before a new episode."""

    @abstractmethod
    def predict(self, observation) -> WAMPrediction:
        """Predict native action rows and optional server stage timing."""


def make_wam_policy(client: BaseWAMClient, *, meta: WAMModelMeta | None = None):
    """Keep one episode state per worker policy, resetting before its first request."""
    meta = meta or client.meta

    class StatefulModel:
        episode = object()
        timing = None

        def predict(self, observation):
            episode = observation["episode_id"]
            if episode != self.episode:
                client.reset()
                self.episode = episode
            prediction = client.predict(observation)
            if not isinstance(prediction, WAMPrediction):
                raise ValueError("WAM predict must return WAMPrediction")
            actions = prediction.actions
            if "robots" in observation:
                if (
                    not isinstance(actions, dict)
                    or not actions
                    or actions.keys() != observation["robots"].keys()
                ):
                    raise ValueError("WAM must return a finite chunk for each named robot")
                actions = {name: _finite_rows(rows) for name, rows in actions.items()}
            else:
                actions = _finite_rows(actions)
            self.timing = prediction.timing()
            return actions

    model = StatefulModel()
    adapter = VLAAdapter(
        model, action_kind=meta.action_kind, max_chunk_actions=meta.max_chunk_actions
    )

    def evaluate(request):
        return {**adapter(request), **model.timing}

    return evaluate


def _finite_rows(rows):
    values = np.asarray(rows)
    if (
        values.ndim != 2
        or not values.size
        or values.dtype.kind not in "fiu"
        or not np.isfinite(values).all()
    ):
        raise ValueError("WAM actions must be a nonempty finite numeric matrix")
    return values
