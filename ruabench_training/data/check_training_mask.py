from common import D, P, R, loadjobs, save
import json, os
from pathlib import Path
import torch
import numpy as np
from franka_relative import TAG, config
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.types import MessageType
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

ckpt = Path(os.environ.get('GR00T_PROCESSOR', P/'models/RUABench-W-U01-Franka-relative-MVP-step10'))
loader = LeRobotEpisodeLoader(D, config)
processor = Gr00tN1d7Processor.from_pretrained(str(ckpt))
processor.set_statistics({TAG.value: loader.get_dataset_statistics()}, override=True)
processor.train()
sa = processor.state_action_processor
assert not sa.use_percentiles and sa.use_relative_action
assert not processor.strict_action_padding_mask
jobs = {}
for job in loadjobs():
    jobs.setdefault(job['task'], job)
samples = []
errors = []
for j in jobs.values():
    idx, t = j['id'], j['n']-16
    df = loader.load_episode(idx, lambda n: [t])
    sample = extract_step_data(df, t, config, TAG, allow_padding=False)
    out = processor([{'type':MessageType.EPISODE_STEP.value,'content':sample}])
    target, mask = out['action'], out['action_mask']
    assert list(mask.shape) == [40,132] and target.shape == mask.shape
    expected = torch.zeros_like(mask)
    expected[:16,:8] = 1
    assert torch.equal(expected,mask) and torch.all(target[mask==0]==0)
    assert torch.isfinite(target).all() and torch.isfinite(out['state']).all()
    packed = target[:16,:8].cpu().numpy()
    restored = sa.unapply_action({'arm':packed[:,:7], 'gripper':packed[:,7:8]}, TAG.value, sample.states)
    errors.append(max(float(np.max(np.abs(restored[k]-sample.actions[k]))) for k in restored))
    assert errors[-1] < 1e-5
    if len(samples)<2: samples.append(out)
batch=processor.collator(samples)['inputs']
assert torch.equal(batch['action_mask'],torch.stack([s['action_mask'] for s in samples]))
assert torch.isfinite(batch['pixel_values']).all() and batch['input_ids'].shape[0]==2
assert len(jobs)==33
save(R/'training-mask-audit.json',dict(tasks=list(jobs),sample='last complete 16-step window of first episode per task',processor=str(ckpt),data=str(D),statistics_override=True,use_percentiles=sa.use_percentiles,strict_action_padding_mask=processor.strict_action_padding_mask,action_mask_shape=list(mask.shape),batch_action_mask_shape=list(batch['action_mask'].shape),ones_per_sample=int(mask.sum()),packed_float32_roundtrip_max=max(errors),collator_multimodal_batch_samples=2))
print('MASK AUDIT PASSED',len(jobs),max(errors))
