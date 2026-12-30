"""Serve single-arm or bimanual pi05 via OpenPI outside Isaac."""

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from .single_arm import Pi05Contract


class MockBackend:
    """Hold measured joints for a transport smoke check, never a model score."""

    def __init__(self, contract):
        if (
            contract.action_kind != "joint_abs"
            or contract.state_fields != ("joint_positions_rad", "gripper_width_m")
            or contract.gripper_encoding != "width_m"
            or contract.arm_scale
            or contract.arm_offset
        ):
            raise ValueError(
                "mock requires joint_abs, joint_positions_rad+gripper_width_m, width_m, no scaling"
            )
        self.contract = contract

    def __call__(self, observation):
        state = np.asarray(observation["state"], dtype=float)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("mock expects eight finite state values")
        return {
            "actions": np.tile(state, (self.contract.execute_steps or 1, 1)),
            **{name: observation[name] for name in ("env_id", "episode_id", "request_id")},
        }


def _reset_episode_rng(model):
    """Match an independently constructed official OpenPI policy's default JAX seed per episode."""
    if model is not None and hasattr(model, "_rng"):
        import jax

        model._rng = jax.random.key(0)


class SingleArmOpenPiBackend:
    """Use the checkpoint's OpenPI config for two-camera Panda absolute controls."""

    def __init__(self, contract, *, config=None, checkpoint=None):
        self.contract = contract
        self.model = None
        self._episode_id = None
        if config is not None:
            from openpi.policies.policy_config import create_trained_policy
            from openpi.training.config import get_config

            self.model = create_trained_policy(get_config(config), checkpoint)

    def warmup(self):
        """Compile the OpenPI policy before serving bounded-latency inference requests."""
        if self.model is None:
            return None
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        return self(
            {
                "main_rgb": image,
                "wrist_rgb": image if self.contract.require_wrist else None,
                "state": [0.0, -0.6, 0.0, -2.3, 0.0, 1.6, 0.7, 0.08],
                "prompt": "Warmup observation.",
                "env_id": 0,
                "episode_id": "__warmup__",
                "request_id": 0,
            }
        )

    def __call__(self, observation):
        main = np.asarray(observation["main_rgb"])
        wrist = observation.get("wrist_rgb")
        if main.dtype != np.uint8 or main.ndim != 3 or main.shape[-1] != 3:
            raise ValueError("main_rgb must be HxWx3 uint8 RGB")
        if self.contract.require_wrist and wrist is None:
            raise ValueError("training contract requires wrist_rgb")
        if wrist is not None:
            wrist = np.asarray(wrist)
            if wrist.dtype != np.uint8 or wrist.ndim != 3 or wrist.shape[-1] != 3:
                raise ValueError("wrist_rgb must be HxWx3 uint8 RGB")
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("state must be an 8D finite vector in training order")
        if observation["episode_id"] != self._episode_id:
            self._episode_id = observation["episode_id"]
            _reset_episode_rng(self.model)
        model_seconds = None
        if self.model is None:
            actions = np.tile(state, (self.contract.execute_steps or 1, 1))
        else:
            payload = {
                "observation/image": main,
                "observation/wrist_image": wrist if wrist is not None else np.zeros_like(main),
                "observation/state": state,
                "prompt": observation["prompt"],
            }
            started = time.monotonic()
            actions = np.asarray(self.model.infer(payload)["actions"])
            model_seconds = time.monotonic() - started
        if actions.ndim != 2 or actions.shape[1] != 8 or not np.isfinite(actions).all():
            raise ValueError(
                "Checkpoint returned actions incompatible with the single-arm contract"
            )
        return {
            "actions": actions,
            "model_inference_s": model_seconds,
            **{name: observation[name] for name in ("env_id", "episode_id", "request_id")},
        }


class BimanualOpenPiBackend:
    """Use the checkpoint's own configuration for three images and absolute controls."""

    def __init__(self, contract, *, config=None, checkpoint=None):
        self.contract = contract
        self.model = None
        self._episode_id = None
        if config is not None:
            from openpi.policies.policy_config import create_trained_policy
            from openpi.training.config import get_config

            self.model = create_trained_policy(get_config(config), checkpoint)

    def warmup(self):
        """Compile the OpenPI policy before serving bounded-latency inference requests."""
        if self.model is None:
            return None
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        width = sum(arm.dimension for arm in self.contract.arms)
        return self(
            {
                "main_rgb": image,
                "left_wrist_rgb": image,
                "right_wrist_rgb": image,
                "state": [0.0] * width,
                "prompt": "Warmup observation.",
                "env_id": 0,
                "episode_id": "__warmup__",
                "request_id": 0,
            }
        )

    def __call__(self, observation):
        state = np.asarray(observation["state"], dtype=np.float32)
        width = sum(arm.dimension for arm in self.contract.arms)
        if state.shape != (width,) or not np.isfinite(state).all():
            raise ValueError("Invalid bimanual input state")
        images = {
            "cam_high": observation["main_rgb"],
            "cam_left_wrist": observation["left_wrist_rgb"],
            "cam_right_wrist": observation["right_wrist_rgb"],
        }
        if observation["episode_id"] != self._episode_id:
            self._episode_id = observation["episode_id"]
            _reset_episode_rng(self.model)
        model_seconds = None
        if self.model is None:
            actions = np.tile(state, (self.contract.execute_steps, 1))
        else:
            # OpenPI's Aloha-style observation transform consumes CHW images.
            payload = {
                "images": {name: np.moveaxis(image, -1, 0) for name, image in images.items()},
                "state": state,
                "prompt": observation["prompt"],
            }
            started = time.monotonic()
            actions = np.asarray(self.model.infer(payload)["actions"])
            model_seconds = time.monotonic() - started
        if actions.ndim != 2 or actions.shape[1] != width or not np.isfinite(actions).all():
            raise ValueError("Checkpoint returned actions incompatible with the bimanual contract")
        return {
            "actions": actions,
            "model_inference_s": model_seconds,
            **{key: observation[key] for key in ("env_id", "episode_id", "request_id")},
        }


def main(argv=None):
    from policy.common.transport import make_server

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--backend", choices=("openpi", "mock"), default="openpi")
    parser.add_argument("--bimanual", action="store_true")
    parser.add_argument("--openpi-config", help="registered OpenPI training config for the weights")
    parser.add_argument("--checkpoint", type=Path, help="OpenPI checkpoint directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args(argv)
    if args.bimanual:
        from policy.common.embodiment import BimanualContract

        contract = BimanualContract.load(args.contract)
        if args.backend == "openpi":
            if not args.openpi_config or args.checkpoint is None:
                parser.error("--backend openpi requires --openpi-config and --checkpoint")
            backend = BimanualOpenPiBackend(
                contract, config=args.openpi_config, checkpoint=args.checkpoint
            )
        else:
            backend = BimanualOpenPiBackend(contract)
    else:
        contract = Pi05Contract.load(args.contract)
        if args.backend == "openpi":
            if not args.openpi_config or args.checkpoint is None:
                parser.error("--backend openpi requires --openpi-config and --checkpoint")
            backend = SingleArmOpenPiBackend(
                contract, config=args.openpi_config, checkpoint=args.checkpoint
            )
        else:
            backend = MockBackend(contract)
    if args.backend == "openpi":
        backend.warmup()
    metadata = {**contract.metadata(), "backend": args.backend}
    with make_server(args.host, args.port, backend, metadata) as server:
        logging.basicConfig(level=logging.INFO)
        logging.info("pi05 %s server listening at %s:%s", args.backend, *server.server_address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            logging.debug("pi05 server interrupted during shutdown")


if __name__ == "__main__":
    main()
