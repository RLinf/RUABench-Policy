"""Load a trained RUABench policy and decode an action chunk into absolute joint radians."""
import argparse
import json
from pathlib import Path

import numpy as np
import sentencepiece
import torch

from ruabench_cuda.data import CachedData, JOINT_NAMES, SCHEMA, LAYOUT, RIGHT, letterbox
from dataset.tools.normalization import denormalize, normalize
from examples.pi05.serve import sha256
from examples.pi05.train import load_model
from examples.pi05.training_v1 import model_observation

ROOT = Path(__file__).resolve().parents[1]


class JointPolicy:
    def __init__(self, checkpoint):
        self.contract = json.loads((checkpoint/'contract.json').read_text())
        c = self.contract
        adapter = sha256(Path(__file__).with_name('data.py'))
        # These revisions changed training-metadata prompt lookup only; inference is identical.
        prompt_lookup_revisions = {
            'a11323fc3b16d9d1985fc0a839a2d59e975e80adfcfe313a3e85d70e03f82ef2',
            'e013cfaa7feec9c668422a68a84e95ee0904c055a4d26e63f8b0305aacb784e5',
            'bc35bd5f053969c32bcd9e797a2c7b988b957c6331433235c2e784b1412cde6a',
            '63af1e911056c59f2247d1ee42adef6a9d1ecdae811042ee4e557810486ce129',
        }
        prompt_only_update = {c['adapter_sha256'], adapter} <= prompt_lookup_revisions
        if c['schema'] != SCHEMA or c['joints'] != JOINT_NAMES or (c['adapter_sha256'] != adapter and not prompt_only_update):
            raise ValueError('Unexpected input/output schema or adapter revision')
        weights = checkpoint/'model.safetensors'
        tok = ROOT/'validation/base/paligemma_tokenizer.model'
        if sha256(weights) != c['checkpoint_sha256'] or sha256(tok) != c['tokenizer_sha256']:
            raise ValueError('Checkpoint or tokenizer digest mismatch')
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tok))
        self.model, self.observation = load_model(ROOT/'RLinf',weights,c['token_horizon'],c['max_token_len'],'cuda')
        self.model.eval()

    def predict(self,state,external_rgb,wrist_rgb,prompt):
        state = np.asarray(state)
        if state.shape != (29,) or not np.isfinite(state).all():
            raise ValueError('Expected finite FR3+Wave state in the recorded 29-joint order')
        for rgb in (external_rgb,wrist_rgb):
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError('Expected uint8 HWC RGB')
        zs = normalize(state[None],np.ones((1,29),bool),self.contract['statistics']['state'])[0]
        rgb = {'base_0_rgb':letterbox(external_rgb), 'right_wrist_0_rgb':letterbox(wrist_rgb),
               'left_wrist_0_rgb':np.zeros((224,224,3),np.uint8)}
        item = dict(state=np.pad(zs,(0,51)), images=rgb, prompt=prompt,
                    image_masks={k:k!='left_wrist_0_rgb' for k in rgb})
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            obs = model_observation([item],self.tokenizer,self.contract['max_token_len'],self.observation,'cuda')
            tokens = self.model.sample_actions(obs,num_steps=self.contract['inference_steps']).float().cpu().numpy()[0]
        raw = LAYOUT.actions(tokens,RIGHT)[:,:29]
        result = denormalize(raw,np.ones_like(raw,bool),self.contract['statistics']['action'])
        if result.shape != (25,29) or not np.isfinite(result).all():
            raise ValueError('Invalid policy output')
        return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    args = p.parse_args()
    data = CachedData(args.data)
    row = data.rows[0]
    with np.load(data.root/row['cache']/'joints.npz') as z:
        state = z['state'][0]
    policy = JointPolicy(args.checkpoint)
    action = policy.predict(state,data.video(row['cache'],'external')[0],
                            data.video(row['cache'],'wrist')[0], row['prompt'])
    print(json.dumps(dict(shape=list(action.shape), finite=bool(np.isfinite(action).all()), unit='rad')))
