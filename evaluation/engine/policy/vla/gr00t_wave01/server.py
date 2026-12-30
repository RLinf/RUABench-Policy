"""Start inside the checkpoint SDK environment."""

import os
import sys

from policy.common.wave01 import serve

from . import SPEC


def load_model(checkpoint):
    # The packaged GR00T processor resolves nvidia/Cosmos-Reason2-2B relative to cwd.
    os.chdir(checkpoint)
    sys.path[:0] = [str(checkpoint / "Isaac-GR00T"), str(checkpoint)]
    from infer import WavePolicy

    return WavePolicy(checkpoint)


if __name__ == "__main__":
    serve(SPEC, "joints.json", load_model)
