"""Export GR00T and decode Panda predictions in physical joint order."""

from functools import partial

from shared.gripper import gr00t as backend

export = backend.export
infer = partial(backend.infer, groups=(("arm", 7), ("gripper", 1)))


if __name__ == "__main__":
    from rua_policy.__main__ import main

    main(target=__spec__.name)
