"""Export π0.5 and build the Panda OpenPI observation."""

from shared.gripper import openpi as backend

export = backend.export


def infer(job):
    def inputs(obs):
        return {
            "observation/image": obs["main_rgb"],
            "observation/wrist_image": obs["wrist_rgb"],
            "observation/state": obs["state"],
            "prompt": obs["prompt"],
        }

    return backend.infer(job, inputs)


if __name__ == "__main__":
    from rua_policy.__main__ import main

    main(target=__spec__.name)
