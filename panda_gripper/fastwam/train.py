"""Prepare Panda data and train FastWAM."""

from functools import partial

from shared.gripper import fastwam as backend

prepare = backend.prepare
train = partial(backend.train, arm="SINGLE")


if __name__ == "__main__":
    from infra.__main__ import main

    main(target=__spec__.name)
