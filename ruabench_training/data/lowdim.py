from common import *
import hashlib,shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pyarrow as pa,pyarrow.parquet as pq
base=Path(os.environ.get('RUABENCH_META_TEMPLATE', Path(__file__).resolve().parent/'meta-template'))
info=json.loads((base/'info.json').read_text())
episodes=[]; tasks={}; manifest=[]; off=0;origins=[]
for src in sorted(S.glob('*/meta/info.json')):
 task=src.parents[1].name
 si=json.loads(src.read_text()); assert si['fps']==20 and si['robot_type']=='panda'
 labels={x['task_index']:x['task'] for x in rows(src.with_name('tasks.jsonl'))}
 eps=rows(src.with_name('episodes.jsonl'))
 for e,o in zip(eps,rows(src.parents[1]/'episode_sources.jsonl'),strict=True):
  i=len(manifest); j=e['episode_index'];label=o['training_instruction'];n=e['length']
  assert labels[o['task_index']]==label and e['tasks']==[label] and o['episode_index']==j and o['frames']==n and label.strip() and n>=16
  tid=tasks.setdefault(label,len(tasks)); f=src.parents[1]/si['data_path'].format(episode_index=j,episode_chunk=j//si['chunks_size'])
  st=f.stat(); manifest.append(dict(id=i,task=task,original=j,offset=off,n=n,path=str(f),finger=[st.st_size,st.st_mtime_ns],tid=tid,oldtid=o['task_index'],scene=o['scene'],seed=o['seed']))
  origins.append(dict(o,source_lerobot_episode=j,episode_index=i,task_index=tid));episodes.append(dict(e,episode_index=i));off+=n
assert (len(manifest),off,len(set(x['task'] for x in manifest)))==(3960,5891021,33)
mf=R/'manifest.jsonl'
if mf.exists():assert manifest==loadjobs(),'source changed after freeze'
else:save(mf,manifest,True)
for v in ('front','wrist'):info['features']['observation.images.'+v]['info']['video.pix_fmt']='yuv420p'
info.update(total_episodes=len(manifest),total_frames=off,total_tasks=len(tasks),total_videos=2*len(manifest),total_chunks=4,splits={'train':'0:3960'})
for path,data in [('meta/episodes.jsonl',episodes),('meta/tasks.jsonl',[dict(task_index=i,task=t) for t,i in tasks.items()]),('episode_sources.jsonl',origins)]:save(D/path,data,True)
save(D/'meta/info.json',info);shutil.copyfile(base/'modality.json',D/'meta/modality.json')
print('manifest frozen',len(manifest),off,flush=True)
def one(x):
 i=x['id'];n=x['n']; a=pq.read_table(x['path'],columns=['state','actions','timestamp','index','task_index','frame_index','episode_index'])
 assert len(a)==n and np.all(a['task_index'].to_numpy()==x['oldtid']) and np.all(a['episode_index'].to_numpy()==x['original'])
 np.testing.assert_array_equal(a['frame_index'].to_numpy(),np.arange(n))
 np.testing.assert_allclose(a['timestamp'].to_numpy(),np.arange(n)/20,atol=1e-5,rtol=0)
 for c in ['state','actions']:
  v=np.stack(a[c].to_pylist());assert v.shape==(n,8) and np.isfinite(v).all()
 a=a.rename_columns(['observation.state','action','timestamp','index','task_index','frame_index','episode_index']).replace_schema_metadata(None)
 for c,val in [('index',np.arange(n)+x['offset']),('task_index',np.full(n,x['tid'])),('episode_index',np.full(n,i))]:a=a.set_column(a.schema.get_field_index(c),c,pa.array(val,type=pa.int64()))
 f=D/rel(i); f.parent.mkdir(parents=True,exist_ok=True); tmp=f.with_suffix('.tmp');pq.write_table(a,tmp);assert pq.read_table(tmp).equals(a,check_metadata=False);tmp.replace(f)
with ThreadPoolExecutor(8) as pool:
 for i,_ in enumerate(pool.map(one,manifest),1):
  if i%250==0:print('lowdim',i,flush=True)
save(R/'lowdim.ready.json',dict(episodes=len(manifest),rows=off,windows=off-len(manifest)*15))
