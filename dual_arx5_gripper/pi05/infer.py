"""Export π0.5 and build the dual ARX5 OpenPI observation."""

from shared.gripper import openpi as backend

export = backend.export


def infer(job):
    import numpy as np

    def inputs(obs):
        # The dual-arm OpenPI transform consumes channel-first images.
        return {
            "images": {col: np.moveaxis(obs[view], -1, 0) for view, col in job.cfg["cameras"].items()},
            "state": obs["state"],
            "prompt": obs["prompt"],
        }

    return backend.infer(job, inputs)


if __name__ == "__main__":
    from rua_policy.__main__ import main

    main(target=__spec__.name)
