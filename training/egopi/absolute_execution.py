"""Keep the public rollout schedule; record the additional target decoder."""
import hashlib
import json
from absolute_codec import CODEC_SHA256
from numerical_guard import rollout as guarded_rollout, CONTRACT_SHA256 as NATIVE_CONTRACT

CONTRACT_SHA256 = hashlib.sha256(json.dumps(dict(native_execution=NATIVE_CONTRACT,
    absolute_target_decoder=CODEC_SHA256), sort_keys=True).encode()).hexdigest()


def rollout(*args, **kwargs):
    result = guarded_rollout(*args, **kwargs)
    result.update(native_execution_contract_sha256=NATIVE_CONTRACT,
                  execution_contract_sha256=CONTRACT_SHA256,
                  action_decoding_sha256=CODEC_SHA256,
                  action_encoding='absolute_target_ref6',
                  execution_mode='synchronous_absolute_target_h25_execute8_v1')
    return result
