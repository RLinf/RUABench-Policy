"""Prepare Panda data and train GR00T N1.7."""

from shared.gripper import gr00t as backend

prepare = backend.prepare
train = backend.train


if __name__ == "__main__":
    from infra.__main__ import main

    main(target=__spec__.name)
