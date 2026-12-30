from common import *
from io import BytesIO
import sys,time
import numpy as np,pyarrow.parquet as pq
from PIL import Image
from franka_relative import TAG,config
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
js=loadjobs(); tests=[];pilot='--pilot' in sys.argv
if pilot:
 for t in ['W-U07','W-U15']:
  while not (rs:=sorted((R/'receipts'/t).glob('*.json'))):time.sleep(4)
  tests.append(js[int(rs[0].stem)])
else:
 groups={}
 for x in js:groups.setdefault((x['task'],x['scene']),x)
 assert len(groups)==99
 tests=list(groups.values())
numeric='--numeric' in sys.argv
view={k:v for k,v in config.items() if k!='video'} if numeric else config
loader=LeRobotEpisodeLoader(D,view)
if not pilot:
 proc=Gr00tN1d7Processor.from_pretrained(str(Path(os.environ.get('GR00T_PROCESSOR', P/'models/RUABench-W-U01-Franka-relative-MVP-step10'))))
 stats=loader.get_dataset_statistics();proc.set_statistics({TAG.value:stats},override=True);sp=proc.state_action_processor
 assert sp.use_relative_action and not sp.use_percentiles
 for group in ('state','action','relative_action'):
  for k,v in stats[group].items():
   for stat,value in v.items():np.testing.assert_allclose(sp.statistics[TAG.value][group][k][stat],value)
report=[];labels=rows(D/'episode_sources.jsonl')
for x in tests:
 idx=x['id'];n=x['n'];ids=sorted({0,n//2,n-16,n-1})
 df=loader.load_episode(idx,lambda n:ids);worst=0.;color=0.
 pf=pq.ParquetFile(x['path']); cols=['image','wrist_image']
 at=0
 for b in ([] if numeric else pf.iter_batches(batch_size=24,columns=cols)):
  for i in ids:
   if at<=i<at+len(b):
    for cam,col in zip(['front','wrist'],cols):
     im=np.asarray(df['video.'+cam].iloc[i]);raw=np.asarray(Image.open(BytesIO(b[col][i-at].as_py()['bytes'])).convert('RGB'))
     assert im.shape==(480,640,3) and im.dtype==np.uint8
     mae=np.abs(im.astype('int16')-raw).mean();assert mae<8;color=max(color,float(mae))
  at+=len(b)
 for i in ids:
  s=extract_step_data(df,i,view,TAG,allow_padding=True);assert s.text==labels[idx]['training_instruction']
  for k in ('arm','gripper'):
   ref=np.stack(df['action.'+k].iloc[np.minimum(np.arange(i,i+16),n-1)])
   np.testing.assert_array_equal(s.actions[k],ref)
  if not pilot:
   back=sp.unapply_action(sp.apply_action(s.actions,TAG.value,s.states),TAG.value,s.states)
   for k in ('arm','gripper'):worst=max(worst,float(np.abs(s.actions[k]-back[k]).max()))
   assert worst<=1e-5,(idx,i,worst)
 report.append(dict(id=idx,scene=x['scene'],task=x['task'],path=str(D/vid(idx,'front')),max_mae=color,max_roundtrip=None if pilot else worst))
save(R/('pilot-verified.json' if pilot else ('numeric-loader-verified.json' if numeric else 'training-loader-verified.json')),report)
print(report[:2],len(report))
