"""Build the GR00T LeRobot view of a single audited task."""
import json,os
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ws=Path(os.environ['WS'])
root=ws/'assets/datasets/RUABench-Dexhand-clean/dataset'
cache=Path(os.environ.get('RUA_JOINT_CACHE', ws/'assets/cache/dex-sft/book-extract-clean-alltrain'))
out=Path(os.environ.get('RUA_LEROBOT_OUT', ws/'assets/datasets/ruabench-dexhand-gr00t/book-extract-clean'))
task_id=os.environ.get('RUA_TASK', 'BOOK-EXTRACT-01')
out.mkdir(exist_ok=False,parents=True)
(out/'meta').mkdir()
rows=json.loads((cache/'rows.json').read_text())
release=json.loads((root.parent/'manifest.json').read_text())
if task_id == 'all-eight':
    from collections import Counter
    assert Counter(r['task'] for r in rows)==release['by_task'] and all(r['split']=='train' for r in rows)
else:
    assert len(rows)==release['by_task'][task_id] and all(r['task']==task_id and r['split']=='train' for r in rows)
joints=json.loads((Path(__file__).resolve().parents[1]/'ruabench_cuda/joints.json').read_text())
info=json.loads(Path(__file__).with_name('lerobot-template.json').read_text())
def jsonfile(name,obj):
    (out/'meta'/name).write_text(json.dumps(obj,indent=2)+'\n')
def lines(name,ls):
    (out/'meta'/name).write_text(''.join(json.dumps(r)+'\n' for r in ls))
video=info['features']['observation.images.front']
v=release['video']
video.update(shape=[v['height'],v['width'],3])
video['info'].update({'video.height':v['height'],'video.width':v['width'],'video.fps':v['fps']})
for k in list(info['features']):
    if k.startswith('observation.images'):del info['features'][k]
for name in ('observation.state','action'):
    info['features'][name]={'dtype':'float32','shape':[29],'names':joints}
slices={'right_arm':{'start':0,'end':7},'right_hand':{'start':7,'end':29}}
modality=dict(state=slices,action=slices,video={},annotation={'human.task_description':{'original_key':'task_index'}})
cameras={'external':'external','right_wrist':'wrist'}
for camera in cameras:
    key='observation.images.'+camera
    info['features'][key]=video.copy()
    modality['video'][camera]={'original_key':key}
offset=0; tasks={}; episodes=[]
for i,r in enumerate(rows):
    ep=root/r['path']
    meta=json.loads((ep/'metadata.json').read_text())
    n=r['frames']
    assert meta['instruction']==r['prompt'] and meta['frame_count']==n
    task=tasks.setdefault(r['prompt'],len(tasks)); frame=np.arange(n)
    with np.load(cache/r['cache']/'joints.npz') as data:
        cols={key:pa.FixedSizeListArray.from_arrays(pa.array(data[src].reshape(-1)),29)
              for key,src in [('observation.state','state'),('action','action')]}
    cols.update(timestamp=pa.array((frame/20).astype('float32')),index=pa.array(offset+frame),frame_index=pa.array(frame),
                episode_index=pa.array(np.full(n,i,dtype='int64')),task_index=pa.array(np.full(n,task,dtype='int64')))
    f=out/info['data_path'].format(episode_chunk=0,episode_index=i)
    f.parent.mkdir(exist_ok=True,parents=True);pq.write_table(pa.table(cols),f)
    for dest,src in cameras.items():
        f=out/info['video_path'].format(episode_chunk=0,episode_index=i,video_key='observation.images.'+dest)
        f.parent.mkdir(exist_ok=True,parents=True); f.symlink_to((ep/'videos'/f'{src}.mp4').resolve(strict=True))
    offset+=n
    episodes.append(dict(episode_index=i,tasks=[r['prompt']],length=n))
assert offset==sum(r['frames'] for r in rows)
info.update(robot_type='fr3_wave',total_episodes=len(rows),total_frames=offset,total_tasks=len(tasks),total_videos=2*len(rows),total_chunks=1,splits={'train':f'0:{len(rows)}'},fps=20)
jsonfile('info.json',info);jsonfile('modality.json',modality)
lines('episodes.jsonl',episodes);lines('tasks.jsonl',[dict(task_index=i,task=t) for t,i in tasks.items()])
print(out, offset, len(rows), len(tasks))
