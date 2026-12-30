"""Explicit observation/action contract for an independently served single-arm pi05."""

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from policy.common.embodiment import (
    PandaJointContract,
    actions_from_prediction,
    observation_from_request,
)

PROTOCOL = "ruabench.pi05.v1"


@dataclass(frozen=True)
class Pi05Contract(PandaJointContract):
    """Add pi05 metadata and configuration loading to the native joint contract."""

    def metadata(self):
        return {"protocol": PROTOCOL, "contract": asdict(self)}

    @classmethod
    def load(cls, path):
        config = OmegaConf.load(Path(path))
        if not OmegaConf.is_dict(config):
            raise ValueError("pi05 configuration must be a mapping")
        contract = OmegaConf.select(config, "contract", default=config)
        if not OmegaConf.is_dict(contract):
            raise ValueError("pi05 contract must be a mapping")
        return cls(**OmegaConf.to_container(contract, resolve=True, throw_on_missing=True))


class Pi05Policy:
    def __init__(self, client, contract):
        self.client, self.contract = client, contract
        metadata = client.metadata()
        if metadata.get("protocol") != PROTOCOL:
            raise ValueError("pi05 server uses an unsupported protocol")
        if Pi05Contract(**metadata["contract"]) != contract:
            raise ValueError("pi05 server/client action contracts do not match")

    def __call__(self, request):
        observation = observation_from_request(request, self.contract)
        result = self.client.infer(observation)
        # Reject mixed-up responses rather than executing an unrelated chunk.
        for name in ("env_id", "episode_id", "request_id"):
            if result.get(name) != observation[name]:
                raise ValueError(f"pi05 response {name} does not match the observation")
        payload = actions_from_prediction(result["actions"], request, self.contract)
        model_seconds = result.get("model_inference_s")
        if model_seconds is not None:
            if (
                isinstance(model_seconds, (bool, np.bool_))
                or not isinstance(model_seconds, (int, float, np.integer, np.floating))
                or not math.isfinite(model_seconds)
                or model_seconds < 0
            ):
                raise ValueError("Invalid pi05 server inference duration")
            payload["model_inference_s"] = float(model_seconds)
        return payload


def build_policy(env_index):
    """Existing --policy-factory entry; configuration is inherited by spawn."""
    from policy.common.transport import HttpPolicyClient

    del env_index
    path = os.environ.get("RUABENCH_PI05_CONTRACT")
    endpoint = os.environ.get("RUABENCH_PI05_ENDPOINT")
    if not path or not endpoint:
        raise ValueError("set RUABENCH_PI05_CONTRACT and RUABENCH_PI05_ENDPOINT")
    timeout = float(os.environ.get("RUABENCH_PI05_TIMEOUT_S", "10"))
    if not math.isfinite(timeout) or not 0 < timeout < 30:
        raise ValueError(
            "RUABENCH_PI05_TIMEOUT_S must be positive and below the 30s worker startup limit"
        )
    return Pi05Policy(HttpPolicyClient(endpoint, timeout_s=timeout), Pi05Contract.load(path))
