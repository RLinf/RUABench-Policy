"""Shared FR3/Wave01 checkpoint contract for single-arm π0.5 and GR00T."""

import argparse
import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from uuid import uuid4

import numpy as np

from policy.common.transport import HttpPolicyClient, make_server
from ruabench.env.robot.profiles.fr3_sharpa import ARM_JOINTS, HAND_JOINTS

NATIVE_NAMES = ARM_JOINTS + HAND_JOINTS
HORIZON = 25
EXECUTE = 8


def service_metadata(spec, names, checkpoint):
    if len(names) != len(NATIVE_NAMES) or set(names) != set(NATIVE_NAMES):
        raise ValueError("checkpoint must name all 7 FR3 and 22 Wave01 joints exactly once")
    return dict(
        protocol=spec.protocol,
        joint_names=list(names),
        prediction_horizon=HORIZON,
        control_hz=20,
        chunk_size=EXECUTE,
        checkpoint=checkpoint,
    )


def finite(value, shape):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"expected finite values with shape {shape}, got {array.shape}")
    return array


class WaveClient:
    def __init__(self, spec):
        self.http = HttpPolicyClient(
            os.environ.get(spec.endpoint_env, spec.default_endpoint), timeout_s=180
        )
        meta = self.http.metadata()
        expected = service_metadata(spec, meta["joint_names"], meta["checkpoint"])
        if any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError("incompatible Wave01 policy server")
        self.names = expected["joint_names"]
        self.stream = uuid4().hex
        self.episode = None
        self.timing = {}

    def predict(self, obs):
        if len(obs.get("robots", {})) != 1 or obs["control_hz"] != 20:
            raise ValueError("expected one FR3/Wave01 arm at 20 Hz")
        name, arm = next(iter(obs["robots"].items()))
        state = arm["state"]
        arm_names, hand_names = tuple(arm["joint_names"]), tuple(state["hand_joint_names"])
        if (
            state.get("profile") != "fr3_sharpa"
            or set(arm_names) != set(ARM_JOINTS)
            or set(hand_names) != set(HAND_JOINTS)
            or len(arm_names + hand_names) != 29
        ):
            raise ValueError("robot does not match checkpoint's FR3/Wave01 profile and joints")
        native = arm_names + hand_names
        q = np.concatenate((finite(arm["positions"], (7,)), finite(state["hand_joint_pos"], (22,))))
        bounds = finite(arm["hand_joint_limits_rad"], (22, 2))
        if (bounds[:, 0] > bounds[:, 1]).any():
            raise ValueError("invalid native hand limits")
        wrist = obs["wrist_rgbs"][name]
        if wrist is None or not obs["instruction"].strip():
            raise ValueError("wrist RGB and task instruction are required")
        response = self.http.infer(
            dict(
                state=q[[native.index(j) for j in self.names]],
                main_rgb=obs["main_rgb"],
                wrist_rgb=wrist,
                instruction=obs["instruction"],
                stream=self.stream,
                episode_id=obs["episode_id"],
                seed=obs["episode_seed"],
                first=self.episode != obs["episode_id"],
            )
        )
        self.episode = obs["episode_id"]
        actions = finite(response["actions"], (HORIZON, 29))[
            :EXECUTE, [self.names.index(j) for j in native]
        ]
        actions[:, 7:] = np.clip(actions[:, 7:], bounds[:, 0], bounds[:, 1])
        elapsed = float(response["model_inference_s"])
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("invalid model timing")
        self.timing = {"model_inference_s": elapsed}
        return {name: actions}


def serve(spec, names_path, load_model):
    parser = argparse.ArgumentParser(description="Serve a trusted FR3/Wave01 checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=int(spec.default_endpoint.rsplit(":", 1)[1]), type=int)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    metadata = service_metadata(
        spec, json.loads((checkpoint / names_path).read_text()), checkpoint.name
    )
    model = load_model(checkpoint)

    with make_server(args.host, args.port, make_backend(model), metadata) as server:
        server.serve_forever()


def make_backend(model):
    import torch

    # make_server serializes inference. Save each worker's generator states so
    # interleaved episodes reproduce the original per-episode seeded process.
    streams = OrderedDict()

    def infer(obs):
        stream = obs["stream"]
        episode = obs["episode_id"]
        if obs["first"]:
            torch.manual_seed(obs["seed"])
            np.random.seed(obs["seed"])
        else:
            if stream not in streams or streams[stream][0] != episode:
                raise ValueError("unknown or expired episode RNG stream")
            _, cpu, cuda, numpy_state = streams[stream]
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(cuda)
            np.random.set_state(numpy_state)
        started = time.perf_counter()
        actions = finite(
            model.predict(
                finite(obs["state"], (29,)), obs["main_rgb"], obs["wrist_rgb"], obs["instruction"]
            ),
            (HORIZON, 29),
        )
        elapsed = time.perf_counter() - started
        streams[stream] = (
            episode,
            torch.get_rng_state(),
            torch.cuda.get_rng_state(),
            np.random.get_state(),
        )
        streams.move_to_end(stream)
        if len(streams) > 64:
            streams.popitem(last=False)
        return {"actions": actions, "model_inference_s": elapsed}

    return infer
