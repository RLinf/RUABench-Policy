"""FR3 + Wave01 adapter for the native GR00T N1.7 policy."""
import numpy as np
from gr00t.policy.gr00t_policy import Gr00tPolicy
from wave01_config import TAG

class WavePolicy:
    def __init__(self,checkpoint,device='cuda:0'):
        self.policy=Gr00tPolicy(TAG,str(checkpoint),device=device,strict=True)

    def predict(self,state,external_rgb,wrist_rgb,prompt):
        state=np.asarray(state,dtype=np.float32)
        if state.shape!=(29,) or not np.isfinite(state).all() or not prompt.strip():
            raise ValueError('Expected 29 measured joints and an instruction')
        video={}
        for name,rgb in [('external',external_rgb),('right_wrist',wrist_rgb)]:
            if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3:
                raise ValueError('Expected RGB uint8 HWC')
            video[name]=rgb[None,None]
        obs=dict(video=video,state={'right_arm':state[None,None,:7],'right_hand':state[None,None,7:]},
                 language={'annotation.human.task_description':[[prompt]]})
        decoded,_=self.policy.get_action(obs)
        targets=np.concatenate([np.asarray(decoded[k])[0] for k in ['right_arm','right_hand']],axis=-1)
        if targets.shape!=(25,29) or not np.isfinite(targets).all():
            raise ValueError(f'Invalid GR00T output {targets.shape}')
        return targets
