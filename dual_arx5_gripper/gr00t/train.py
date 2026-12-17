"""Prepare dual ARX5 GR00T examples and launch rbench_training/arx5_dual/train.sh."""

from shared.gripper import gr00t as backend

prepare = backend.prepare
train = backend.train


if __name__ == "__main__":
    from rua_policy.__main__ import main

    main(target=__spec__.name)
