"""Independent geometric checks and per-action feedback regression checks."""
import numpy as np
from scipy.spatial.transform import Rotation
from absolute_codec import encode_source, decode_target, AbsoluteRuntime


def main():
    rng = np.random.default_rng(17)
    states = rng.normal(size=(128, 2, 31))
    states[:, :, 3:7] = Rotation.random(256, random_state=rng).as_quat(scalar_first=True).reshape(128, 2, 4)
    actions = rng.normal(scale=.1, size=(128, 2, 28))
    mask = np.ones(actions.shape, bool)
    mask[::2, 1] = False
    refs = {'task': {str(a): Rotation.random(random_state=rng).as_quat(scalar_first=True).tolist() for a in (0,1)}}
    targets, valid = encode_source(states, actions, mask, refs, 'task')
    for index in range(len(states)):
        poses = {}
        for arm, side in enumerate(('right','left')):
            if not mask[index, arm, 0]: continue
            tcp = np.eye(4); tcp[:3,3] = states[index,arm,:3]
            tcp[:3,:3] = Rotation.from_quat(states[index,arm,3:7],scalar_first=True).as_matrix()
            poses[side] = tcp
        readonly=targets[index].copy();readonly.setflags(write=False)
        actual = decode_target(readonly, poses, refs, 'task')
        for arm in (0,1):
            if not mask[index,arm,0]: continue
            np.testing.assert_allclose(actual[arm*40:arm*40+28],actions[index,arm],atol=1e-12,rtol=0)
    class Runtime:
        def __init__(self):
            self.e=self; self.task='task'; self._native_ctrl_ids={'right':[]};self.position=0.;self.commands=[]
        def tcp(self,side):
            result=np.eye(4);result[0,3]=self.position;return result
        def step(self,command):
            self.commands.append(command.copy());self.position+=command[0];return False,False,False,0,{}
    runtime=Runtime();wrapped=AbsoluteRuntime(runtime,{'task':{'0':[1,0,0,0]}})
    target=np.zeros(80);target[0]=.1
    wrapped.step(target);wrapped.step(target)
    np.testing.assert_allclose([c[0] for c in runtime.commands],[.1,0],atol=1e-12)
    print('PASS: geometric inverse, arm separation, inactive masks, per-action pose feedback')


if __name__=='__main__':main()
