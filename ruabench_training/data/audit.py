from common import *
import tempfile,shutil,time,fcntl,sys
import numpy as np,pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view
js=loadjobs();n=sum(x['n'] for x in js);nw=n-15*len(js)
def check_stats():
 refs={}; start=time.monotonic()
 with tempfile.TemporaryDirectory(dir=R,prefix='numeric-audit-') as td:
  shapes={'observation.state':(n,8),'action':(n,8),'arm':(nw,16,7),'timestamp':(n,1)}
  maps={k:np.memmap(Path(td)/k,mode='w+',dtype='float32',shape=v) for k,v in shapes.items()}
  pos=0
  for x in js:
   a=pq.read_table(x['path'],columns=['state','actions','timestamp']);q=np.stack(a['state'].to_pylist());u=np.stack(a['actions'].to_pylist());ln=len(q); sl=slice(x['offset'],x['offset']+ln)
   maps['observation.state'][sl]=q;maps['action'][sl]=u;maps['timestamp'][sl,0]=a['timestamp'].to_numpy()
   windows=sliding_window_view(u[:,:7],16,axis=0).transpose(0,2,1)
   maps['arm'][pos:pos+ln-15]=windows-q[:ln-15,None,:7];pos+=ln-15
  assert pos==nw
  for k,a in maps.items():
   # Column-wise exact order statistics; double-precision accumulators.
   cols=a.reshape(len(a),-1);shape=a.shape[1:];allcols=[]
   for i in range(cols.shape[1]):
    v=np.array(cols[:,i]);lo,hi=np.quantile(v,[.01,.99])
    allcols.append([v.min(),v.max(),v.mean(dtype='float64'),v.std(dtype='float64'),lo,hi])
   refs[k]={m:arr.reshape(shape).tolist() for m,arr in zip(['min','max','mean','std','q01','q99'],np.array(allcols).T)}
   print('reference',k,flush=True)
 save(R/'reference-stats.json',refs)
 return refs
with (R/'reference.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 refs=json.loads((R/'reference-stats.json').read_text()) if (R/'reference-stats.json').exists() else check_stats()
if '--reference-only' in sys.argv:sys.exit(0)
errors={};corrections={}
for name,ks in [('stats.json',['timestamp','observation.state','action']),('relative_stats.json',['arm'])]:
 f=D/'meta'/name;raw= json.loads(f.read_text()); changes=[]
 for k in ks:
  for m,v in refs[k].items():
   dif=np.abs(np.array(raw[k][m])-v);errors[k+'/'+m]=float(dif.max())
   if not np.allclose(raw[k][m],v,rtol=1e-5,atol=1e-6):
    if m not in ('mean','std'):raise RuntimeError((k,m,errors[k+'/'+m]))
    changes.append(k+'/'+m);raw[k][m]=v
 if changes:
  original=R/('official-original-'+name)
  if not original.exists():shutil.copyfile(f,original)
  save(f,raw)
 corrections[name]=changes
 for k in ks:
  for m,v in refs[k].items():np.testing.assert_allclose(json.loads(f.read_text())[k][m],v,atol=1e-6,rtol=1e-5)
save(R/'stat-audit.json',dict(rows=n,windows=nw,official_max_abs_error=errors,float64_corrections=corrections))
