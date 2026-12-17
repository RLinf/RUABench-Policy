"""Train FastWAM using RLinf's RBENCH_SINGLE_* paths."""

from functools import partial

from shared.gripper import fastwam as backend

prepare = backend.prepare
train = partial(backend.train, arm="SINGLE")


if __name__ == "__main__":
    from rua_policy.__main__ import main

    main(target=__spec__.name)
