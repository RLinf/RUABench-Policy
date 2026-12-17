"""Export FastWAM weights and run inference with Panda front and wrist images side by side."""

from shared.gripper import fastwam as backend

export = backend.export
infer = backend.infer


if __name__ == "__main__":
    from infra.__main__ import main

    main(target=__spec__.name)
