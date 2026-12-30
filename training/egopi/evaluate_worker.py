"""Disjoint evaluation shards using the public seeds and action execution."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
from paths import REPO
sys.path.insert(0,str(REPO/'evaluation'))
import msgpack_numpy as mp
from websockets.sync.client import connect
from runtime import Runtime,PROTOCOL
from audit_native_replay import environment_fingerprint
from reference_environment import reference_mismatches
from provenance import evaluation_provenance
from absolute_execution import rollout, CONTRACT_SHA256
from absolute_codec import CODEC_SHA256, AbsoluteRuntime

def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def main(a):
    out=Path(a.output);out.mkdir(exist_ok=True,parents=True)
    fingerprint=environment_fingerprint();assert not reference_mismatches(fingerprint)
    provenance=evaluation_provenance(REPO)
    with connect(f'ws://127.0.0.1:{a.port}',compression=None,max_size=None,open_timeout=60,ping_interval=None) as ws:
        meta=mp.unpackb(ws.recv(timeout=60))
        assert meta['action_horizon']==25 and meta['action_dim']==80 and meta['representation']=='native_absolute'
        assert meta['trained_hands']==[a.hand]
        assert meta['action_encoding']=='absolute_target_ref6' and meta['codec_sha256']==CODEC_SHA256
        assert meta['diagnostic_only']==a.diagnostic
        if not a.diagnostic:assert meta['training_steps']==5000
        def infer(obs):
            ws.send(mp.packb(obs));reply=ws.recv(timeout=600)
            if isinstance(reply,str):raise RuntimeError(reply)
            actions=np.asarray(mp.unpackb(reply)['actions'])
            assert actions.dtype==np.float64 and actions.shape==(25,80) and np.isfinite(actions).all()
            return actions
        assignments=[(task,i) for task in PROTOCOL['tasks'] for i in range(150)]
        if a.diagnostic:assignments=[('pick_bucket',0),('bimanual_photograph',0)]
        rows=[]
        for counter,(task,index) in enumerate(assignments):
            if counter%a.workers!=a.worker:continue
            target=out/f'{task}__{a.hand}__{index:03d}.json'
            if target.exists():
                old=json.loads(target.read_text())
                assert old['server_metadata']==meta and old['execution_contract_sha256']==CONTRACT_SHA256
                assert old['scene_seed']==PROTOCOL['test_scene_seeds'][task][index]
                assert old['policy_seed']==PROTOCOL['policy_seeds'][task][index]
                assert old['index']==index and old['task']==task and old['hand']==a.hand
                assert old['diagnostic_only']==a.diagnostic
                rows.append(old);continue
            scene=PROTOCOL['test_scene_seeds'][task][index];policy_seed=PROTOCOL['policy_seeds'][task][index]
            runtime=AbsoluteRuntime(Runtime(task,a.hand,scene,'arm40_v1','native'),meta['references']);start=time.time()
            try:
                if a.diagnostic:
                    observation=runtime.observation();observation['initial_noise']=np.random.default_rng(42).standard_normal((25,80)).astype(np.float32)
                    first=infer(observation);np.testing.assert_array_equal(first,infer(observation))
                limit=16 if a.diagnostic else int(runtime.e.contract['max_episode_steps'])
                outcome=rollout(runtime,infer,np.random.default_rng(policy_seed),limit,action_horizon=25,execute=8)
                row=dict(task=task,hand=a.hand,index=index,repeat=1+index//50,scene_seed=scene,policy_seed=policy_seed,
                         action_horizon=25,execution_horizon=8,diagnostic_only=a.diagnostic,seconds=time.time()-start,
                         server_metadata=meta,reference_environment=fingerprint,provenance=provenance,**outcome)
                if a.diagnostic:
                    assert not row['numerical_failure'] and row['steps']==16
                    row['repeat_inference_exact']=True
                write(target,row);rows.append(row)
                print(json.dumps(dict(task=task,index=index,success=row['success'],steps=row['steps'],seconds=row['seconds'])),flush=True)
            finally:runtime.close()
        write(out/f'worker_{a.worker}_complete.json',dict(passed=True,episodes=len(rows),worker=a.worker,
              diagnostic_only=a.diagnostic,successes=sum(r['success'] for r in rows),time=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hand',required=True);p.add_argument('--port',type=int,required=True)
    p.add_argument('--output',required=True);p.add_argument('--worker',type=int,default=0)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--diagnostic',action='store_true')
    main(p.parse_args())
