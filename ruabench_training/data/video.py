from common import *
from pathlib import Path
from fractions import Fraction
from contextlib import ExitStack
from io import BytesIO
import argparse,hashlib,shutil,subprocess,tempfile,time,sys
import numpy as np,pyarrow.parquet as pq,av
from PIL import Image
CAM=[('front','image'),('wrist','wrist_image')]
VERSION='libx264-fast-crf18-yuv420p-bt709-v1'
def rgb(row,col):
 v=np.asarray(Image.open(BytesIO(row[col]['bytes'])).convert('RGB'))
 assert v.shape==(480,640,3)
 return v
def episode(x):
 t=time.monotonic();f=Path(x['path']);idx=x['id'];n=x['n']
 assert [f.stat().st_size,f.stat().st_mtime_ns]==x['finger']
 rc=R/'receipts'/x['task']/f'{idx:06}.json'
 if rc.exists():
  v=json.loads(rc.read_text())
  if v['finger']==x['finger'] and v['version']==VERSION and all((D/vid(idx,c)).stat().st_size==v['cams'][c]['bytes'] for c,_ in CAM):return
 cols=['frame_index','timestamp']+[key for _,key in CAM]
 with tempfile.TemporaryDirectory(dir=D) as tmp:
  ffmpeg_bin=os.environ.get('FFMPEG_BIN') or shutil.which('ffmpeg') or 'ffmpeg'; temp=Path(tmp); args=[ffmpeg_bin,'-v','error','-nostdin','-f','rawvideo','-pixel_format','rgb24','-video_size','640x480','-framerate','20','-i','pipe:0','-filter_threads','1','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-threads','2','-crf','18','-preset','fast','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart']
  pf=pq.ParquetFile(f)
  with ExitStack() as st:
   procs=[st.enter_context(subprocess.Popen(args+[str(temp/(c+'.mp4'))],stdin=subprocess.PIPE)) for c,_ in CAM]
   try:
    count=0
    for batch in pf.iter_batches(batch_size=8,columns=cols):
     for row in batch.to_pylist():
      assert row['frame_index']==count and abs(row['timestamp']-count/20)<1e-5
      for (_,col),proc in zip(CAM,procs):proc.stdin.write(rgb(row,col).data)
      count+=1
   finally:
    for proc in procs:
     if not proc.stdin.closed:proc.stdin.close()
   assert count==n and all(p.wait()==0 for p in procs)
  metrics={c:dict(sum_mae=0.,worst_mae=0.) for c,_ in CAM}
  with ExitStack() as st:
   dec=[]
   for c,_ in CAM:
    co=st.enter_context(av.open(str(temp/(c+'.mp4'))));v=co.streams.video[0];v.thread_type='NONE';v.codec_context.thread_count=1
    assert v.format.name=='yuv420p' and (v.width,v.height)==(640,480) and v.average_rate==20 and v.codec_context.colorspace==1
    dec.append(iter(co.decode(video=0)))
   count=0
   for batch in pf.iter_batches(batch_size=8,columns=cols):
    for row in batch.to_pylist():
     for (c,col),stream in zip(CAM,dec):
      frame=next(stream);assert frame.pts*frame.time_base==Fraction(count,20)
      delta=np.abs(frame.to_ndarray(format='rgb24').astype('int16')-rgb(row,col));mae=float(delta.mean())
      if mae>8:raise ValueError((idx,c,count,'color MAE',mae))
      metrics[c]['sum_mae']+=mae;metrics[c]['worst_mae']=max(metrics[c]['worst_mae'],mae)
     count+=1
   assert count==n and all(next(v,None) is None for v in dec)
  for c,_ in CAM:
   dst=D/vid(idx,c); dst.parent.mkdir(parents=True,exist_ok=True);(temp/(c+'.mp4')).replace(dst)
   m=metrics[c];m['bytes']=dst.stat().st_size;m['mae']=m.pop('sum_mae')/count
  save(rc,dict(id=idx,task=x['task'],frames=count,version=VERSION,finger=x['finger'],cams=metrics,seconds=time.monotonic()-t))
def run(task,address):
 import ray
 ray.init(address=address,include_dashboard=False,log_to_driver=False)
 fn=ray.remote(num_cpus=1,max_retries=0)(episode)
 todo=[x for x in loadjobs() if x['task']==task];assert len(todo)==120
 work={fn.remote(x):x for x in todo};errors=[]
 while work:
  ready,_=ray.wait(list(work),num_returns=1);ref=ready[0];x=work.pop(ref)
  try:ray.get(ref)
  except Exception as e:
   errors.append(x['id']);save(R/'errors'/task/f"{x['id']}.json",dict(id=x['id'],error=str(e)))
  if len(work)%10==0:print(task,'remaining',len(work),'errors',len(errors),flush=True)
 ray.shutdown()
 assert not errors,errors
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
