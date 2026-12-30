"""Serve a per-hand policy with its training-time shared statistics."""
from pathlib import Path
import argparse
import json
import sys
import threading
import numpy as np
import torch
import torch_musa
import sentencepiece

from absolute_data import WORK, BASE, SCHEMA
from absolute_codec import CODEC_SHA256
from paths import MODEL_DIR, RLINF, REPO
from dataset.tools.normalization import normalize, denormalize
from examples.pi05.adapter import Native32, images
from examples.pi05.serve import sha256, RLINF_COMMIT
from examples.pi05.train import load_model
from examples.pi05.training_v1 import model_observation, package_identity

class Policy:
    def __init__(self, checkpoint, device):
        self.checkpoint = Path(checkpoint)
        self.contract = json.loads((self.checkpoint / 'contract.json').read_text())
        c = self.contract
        assert c['schema'] == SCHEMA and c['codec_sha256'] == CODEC_SHA256
        assert c['dataset'] == package_identity() and c['upstream_commit'] == RLINF_COMMIT
        assert c['checkpoint_sha256'] == sha256(self.checkpoint / 'model.safetensors')
        assert c['tokenizer_sha256'] == sha256(MODEL_DIR / 'paligemma_tokenizer.model')
        self.stats = c['statistics']; self.device = torch.device(device)
        torch.set_num_threads(2); torch.musa.set_device(self.device)
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(MODEL_DIR / 'paligemma_tokenizer.model'))
        self.model, self.Observation = load_model(RLINF, self.checkpoint/'model.safetensors', 50,384,self.device)
        self.model.eval(); self.layout = Native32('ego_interleave32',25); self.lock = threading.Lock()

    def infer(self, observation, noise):
        c = self.contract
        assert observation['hand'] in c['hands'] and observation['task'] in c['tasks']
        state_mask, action_mask = self.layout.masks(observation)
        rgb, masks = images(observation)
        item = dict(state=normalize(observation['state'], state_mask, self.stats['state']),
                    images=rgb, image_masks=masks,
                    prompt=f"Embodiment: {observation['hand']}. {observation['prompt']}")
        tokens = self.layout.noise(noise)
        with self.lock, torch.inference_mode(), torch.autocast('musa', dtype=torch.bfloat16):
            obs = model_observation([item],self.tokenizer,384,self.Observation,self.device)
            result = self.model.sample_actions(obs,num_steps=c['inference_steps'],
                       noise=torch.as_tensor(tokens[None],device=self.device)).float().cpu().numpy()[0]
        actions = denormalize(self.layout.actions(result,action_mask),action_mask,self.stats['action'])
        assert actions.dtype == np.float64 and actions.shape == (25,80) and np.isfinite(actions).all()
        return {'actions':actions}

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--device',default='musa:0')
    p.add_argument('--port',type=int,default=8300);a=p.parse_args()
    policy=Policy(a.checkpoint,a.device);c=policy.contract
    sys.path.insert(0,str(REPO/'evaluation'))
    from serve80 import handler_for
    from websockets.sync.server import serve
    metadata=dict(policy_kind='pi05_egopi_absolute_target', action_encoding=c['action_encoding'],
                  references=c['references'], codec_sha256=CODEC_SHA256,token_layout='ego_interleave32',
                  trained_hands=c['hands'],trained_tasks=c['tasks'],diagnostic_only=c['diagnostic_only'],
                  training_steps=c['training_steps'],training_dataset_version=c['dataset']['dataset_version'],
                  training_archive_sha256=c['dataset']['sha256'],checkpoint_sha256=c['checkpoint_sha256'],
                  contract_sha256=sha256(Path(a.checkpoint)/'contract.json'),
                  statistics_sha256=c['statistics_sha256'],upstream_commit=RLINF_COMMIT)
    with serve(handler_for(policy,'arm40_v1','native_absolute',25,metadata),'127.0.0.1',a.port,
               compression=None,max_size=None) as server:
        print(json.dumps(dict(stage='ready',port=a.port,hand=c['hand'])),flush=True)
        server.serve_forever()

if __name__=='__main__':main()
