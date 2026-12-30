"""Three-camera OpenPI client for a named-arm joint-position checkpoint."""

import math
import os

import numpy as np

from policy.common.embodiment import (
    BimanualContract,
    bimanual_actions_from_prediction,
    bimanual_observation_from_request,
)
from policy.common.transport import HttpPolicyClient
from policy.vla.base import BaseVLAClient, make_bimanual_vla_policy


class BimanualPi05Model(BaseVLAClient):
    """Map both wrist streams and robot state to the trained physical arm order."""

    def __init__(self, client, contract):
        self.client, self.contract = client, contract
        metadata = client.metadata()
        if any(metadata.get(key) != value for key, value in contract.metadata().items()):
            raise ValueError("Bimanual pi05 server and environment contracts disagree")

    def predict(self, observation):
        inputs, ordered_arms, gripper_limits = bimanual_observation_from_request(
            observation, self.contract
        )
        response = self.client.infer(inputs)
        if any(response.get(key) != inputs[key] for key in ("env_id", "episode_id", "request_id")):
            raise ValueError("Bimanual pi05 response belongs to a different observation")
        model_seconds = response.get("model_inference_s")
        if model_seconds is not None and (
            isinstance(model_seconds, (bool, np.bool_))
            or not isinstance(model_seconds, (int, float, np.integer, np.floating))
            or not math.isfinite(model_seconds)
            or model_seconds < 0
        ):
            raise ValueError("Invalid OpenPI server inference duration")
        self.model_inference_s = model_seconds
        return bimanual_actions_from_prediction(
            response,
            self.contract,
            ordered_arms,
            gripper_limits,
        )


def build_policy(env_index):
    del env_index
    path = os.environ.get("RUABENCH_PI05_CONTRACT") or os.environ.get("RUABENCH_BIMANUAL_CONTRACT")
    endpoint = os.environ.get("RUABENCH_PI05_ENDPOINT")
    if not path or not endpoint:
        raise ValueError(
            "set RUABENCH_PI05_CONTRACT (or RUABENCH_BIMANUAL_CONTRACT) and RUABENCH_PI05_ENDPOINT"
        )
    timeout = float(os.environ.get("RUABENCH_PI05_TIMEOUT_S", "10"))
    if not math.isfinite(timeout) or not 0 < timeout < 30:
        raise ValueError("bimanual pi05 timeout must be positive and below 30 seconds")
    contract = BimanualContract.load(path)
    model = BimanualPi05Model(HttpPolicyClient(endpoint, timeout_s=timeout), contract)
    return make_bimanual_vla_policy(
        model, timing=lambda: {"model_inference_s": model.model_inference_s}
    )
