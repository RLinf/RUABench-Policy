from common import *
import time,subprocess,sys
from collections import Counter
js=loadjobs();tasks=set(x['task'] for x in js)
while True:
 rc=list((R/'receipts').glob('*/*.json'))
 if len(rc)==len(js) and (R/'stat-audit.json').exists():break
 time.sleep(30)
episodes=frames=byte_count=0; task_report={}
for task in sorted(tasks):
 recs=[json.loads((R/'receipts'/task/f"{x['id']:06d}.json").read_text()) for x in js if x['task']==task]
 assert len(recs)==120
 for rec in recs:
  i=rec['id']; x=js[i]; assert rec['frames']==x['n'] and rec['finger']==x['finger']
  for c in ['front','wrist']:
   size=(D/vid(i,c)).stat().st_size;assert size==rec['cams'][c]['bytes'];byte_count+=size
  episodes+=1;frames+=x['n']
 task_report[task]=dict(episodes=120,dual_observations=sum(v['frames'] for v in recs),max_frame_mae=max(v['cams'][c]['worst_mae'] for v in recs for c in ('front','wrist')))
assert len(list((D/'videos').glob('*/*/*.mp4')))==2*episodes==7920 and frames==5891021
subprocess.run([sys.executable,str(R/'testloader.py')],check=True)
save(R/'dataset-verified.json',dict(tasks=task_report,episodes=episodes,videos=2*episodes,observations=frames,decoded_images=2*frames,bytes=byte_count))
