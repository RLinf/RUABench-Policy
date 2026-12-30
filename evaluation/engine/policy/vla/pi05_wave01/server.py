"""Start inside the checkpoint SDK environment."""

import sys

from policy.common.wave01 import serve

from . import SPEC


def load_model(checkpoint):
    sys.path[:0] = [str(checkpoint / "DexJoCo-X"), str(checkpoint)]
    from ruabench_cuda.infer import JointPolicy

    return JointPolicy(checkpoint)


if __name__ == "__main__":
    serve(SPEC, "ruabench_cuda/joints.json", load_model)
