"""Prepare dual ARX5 statistics and train π0.5 with OpenPI's pi05_rbench_arx5 configuration."""

from shared.gripper import openpi as backend

prepare = backend.prepare
train = backend.train


if __name__ == "__main__":
    from rua_policy.__main__ import main

    main(target=__spec__.name)
