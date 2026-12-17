"""Export FastWAM weights and run inference with dual ARX5 front view above the left and right wrists."""

from shared.gripper import fastwam as backend

export = backend.export
infer = backend.infer


if __name__ == "__main__":
    from rua_policy.__main__ import main

    main(target=__spec__.name)
