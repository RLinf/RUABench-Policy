from pathlib import Path
import importlib.util
import json
import sys
import types
import torch
from safetensors.torch import load_file, save_file
from examples.pi05.serve import import_inference, sha256

from paths import BASE as root, RLINF as source, MODEL_DIR
(root / 'reports').mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
Pi0, Pi0Config, _ = import_inference(source)
for name in ('rlinf.utils', 'rlinf.utils.ckpt_convertor', 'rlinf.utils.ckpt_convertor.openpi'):
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(source.joinpath(*name.split('.')))]; sys.modules[name] = pkg
from rlinf.utils.ckpt_convertor.openpi.openpi_pytorch_to_openpi_rlinf import old_to_new_state_dict

torch.set_num_threads(4)
target = MODEL_DIR / 'pi05_base_rlinf.safetensors'
weights = old_to_new_state_dict(load_file(str(MODEL_DIR / 'pi05_base_openpi.safetensors')))
model = Pi0(Pi0Config(pi05=True, action_dim=32, action_horizon=50, max_token_len=384, dtype='bfloat16'),
            num_steps=5, action_env_dim=32, action_chunk=50)
model.load_state_dict(weights, strict=True)
if not target.exists():
    save_file({k: v.contiguous() for k, v in weights.items()}, str(target))
reloaded = load_file(str(target))
assert reloaded.keys() == weights.keys()
assert all(torch.equal(reloaded[k], weights[k]) for k in weights)
report = dict(passed=True, strict_load=True, conversion_reload_exact=True,
              tensors=len(weights), parameters=sum(p.numel() for p in model.parameters()),
              sha256=sha256(target), action_input_shape=list(weights['action_in_proj.weight'].shape),
              action_output_shape=list(weights['action_out_proj.weight'].shape))
(root / 'reports/base_conversion.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
