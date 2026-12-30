import json, os
from pathlib import Path
import numpy as np
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.state_action.state_action_processor import StateActionProcessor
from wave01_config import CAMERAS,GROUPS,TAG,config

ws=Path(os.environ['WS'])
root=Path(os.environ.get('RUA_LEROBOT_OUT', ws/'assets/datasets/ruabench-dexhand-gr00t/book-extract-clean'))
cache=Path(os.environ.get('RUA_JOINT_CACHE', ws/'assets/cache/dex-sft/book-extract-clean-alltrain'))
rows=json.loads((cache/'rows.json').read_text())
loader=LeRobotEpisodeLoader(root,config)
release=json.loads((ws/'assets/datasets/RUABench-Dexhand-clean/manifest.json').read_text())
mixed = os.environ.get('RUA_TASK') == 'all-eight'
assert len(loader)==len(rows)==(release['episodes'] if mixed else release['by_task'][rows[0]['task']])
shape=(release['video']['height'],release['video']['width'],3)
processor=StateActionProcessor({TAG.value:config},{TAG.value:loader.get_dataset_statistics()},use_relative_action=True,use_percentiles=False)
# Exercise each official wording and all three scenes at least once.
checked=set();max_error=0.
for i,r in enumerate(rows):
    group=(r['path'].split('/')[1],r['prompt'])
    if mixed: group=(r['task'], r['task'])
    if group in checked:continue
    checked.add(group)
    t=(r['frames']-25)//2
    frame=loader.load_episode(i,lambda _:np.array([t]))
    x=extract_step_data(frame,t,config,TAG)
    assert x.text==r['prompt']
    assert all(np.asarray(x.images[k][0]).shape==shape for k in CAMERAS)
    with np.load(cache/r['cache']/'joints.npz') as z:
        np.testing.assert_array_equal(np.concatenate([x.actions[k] for k in GROUPS],axis=1), z['action'][t:t+25])
        np.testing.assert_array_equal(np.concatenate([x.states[k] for k in GROUPS],axis=1), z['state'][t:t+1])
    restored=processor.unapply_action(processor.apply_action(x.actions,TAG.value,x.states),TAG.value,x.states)
    max_error=max(max_error,max(float(np.abs(restored[k]-x.actions[k]).max()) for k in GROUPS))
assert max_error<=1e-5
if mixed:
    assert len(checked)==len(release['by_task'])
    print(json.dumps(dict(tasks=sorted(t for t,_ in checked),episodes=len(rows),action_roundtrip_max_rad=max_error)))
else:
    print(json.dumps(dict(checked_scene_instruction_groups=len(checked),scenes=len({s for s,_ in checked}),
                      instructions=len({p for _,p in checked}),episodes=len(rows),action_roundtrip_max_rad=max_error)))
