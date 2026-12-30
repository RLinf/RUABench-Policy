from policy.common.wave01 import WaveClient
from policy.vla.base import make_vla_policy

from . import SPEC


def build_policy(env_index):
    client = WaveClient(SPEC)
    return make_vla_policy(client, max_chunk_actions=8, timing=lambda: client.timing)
