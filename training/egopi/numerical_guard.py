"""Stop and score zero on simulator numerical failure; preserve normal execution."""
from pathlib import Path
import hashlib,json
import numpy as np
import mujoco
import execution_contract as original
BASE_SHA256=original.CONTRACT_SHA256
GUARD_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
CONTRACT_SHA256=hashlib.sha256(json.dumps({'base':BASE_SHA256,'numerical_guard':GUARD_SHA256},sort_keys=True).encode()).hexdigest()
WARNINGS={name:int(getattr(mujoco.mjtWarning,name)) for name in ['mjWARN_BADQPOS','mjWARN_BADQVEL','mjWARN_BADQACC']}
def safe_float(x):return float(x) if np.isfinite(x) else None
class CheckedRuntime:
 def __init__(self,runtime):self.runtime=runtime;self.failure=None;self.steps=0
 def __getattr__(self,key):return getattr(self.runtime,key)
 def step(self,action):
  before=float(self.runtime.d.time)
  warnings_before={name:int(self.runtime.d.warning[index].number) for name,index in WARNINGS.items()}
  result=self.runtime.step(action);self.steps+=1
  after=float(self.runtime.d.time)
  warnings_after={name:int(self.runtime.d.warning[index].number) for name,index in WARNINGS.items()}
  increased=[name for name in WARNINGS if warnings_after[name]>warnings_before[name]]
  reasons=[]
  if increased:reasons.append('mujoco_bad_state_warning')
  if not np.isfinite(after):reasons.append('nonfinite_simulation_time')
  elif after<before:reasons.append('simulation_time_reset')
  if not np.isfinite(self.runtime.d.qpos).all() or not np.isfinite(self.runtime.d.qvel).all():reasons.append('nonfinite_robot_state')
  if reasons:
   self.failure={'control_step':self.steps,'reasons':reasons,'time_before':safe_float(before),'time_after':safe_float(after),'new_warning_types':increased,'warning_counts_before':warnings_before,'warning_counts_after':warnings_after}
   return False,True,False,result[3],result[4]
  return result

def rollout(runtime,infer,rng,horizon,writer=None,action_horizon=30,execute=8):
 checked=CheckedRuntime(runtime)
 result=original.rollout(checked,infer,rng,horizon,writer,action_horizon,execute)
 result.update(numerical_failure=checked.failure is not None,numerical_failure_details=checked.failure,
  base_execution_contract_sha256=BASE_SHA256,numerical_guard_sha256=GUARD_SHA256,execution_contract_sha256=CONTRACT_SHA256)
 if checked.failure:assert result['success'] is False and result['terminated'] is True
 return result
