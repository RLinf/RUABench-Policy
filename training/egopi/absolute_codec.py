"""World-frame wrist targets with a fixed task/hand orientation reference."""
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

CODEC_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
WRIST = np.r_[0:6, 40:46]


def reference_rotation(references, task, arm):
    return Rotation.from_quat(references[task][str(arm)], scalar_first=True)


def encode_source(states, actions, masks, references, task):
    """Encode released native deltas using the recorded pre-action wrist pose."""
    states = np.asarray(states, np.float64)
    actions = np.asarray(actions, np.float64)
    masks = np.asarray(masks, bool)
    assert states.ndim == actions.ndim == 3
    assert states.shape[:2] == actions.shape[:2] and actions.shape == masks.shape
    result = np.zeros((len(actions), 80), np.float64)
    valid = np.zeros(result.shape, bool)
    for arm, base in enumerate((0, 40)):
        active = masks[:, arm, 0]
        if not active.any():
            continue
        pose = states[active, arm]
        command = actions[active, arm]
        actual = Rotation.from_quat(pose[:, 3:7], scalar_first=True)
        goal = Rotation.from_rotvec(command[:, 3:6]) * actual
        result[active, base:base+3] = pose[:, :3] + command[:, :3]
        result[active, base+3:base+6] = (goal * reference_rotation(references, task, arm).inv()).as_rotvec()
        width = actions.shape[-1] - 6
        result[:, base+6:base+6+width] = actions[:, arm, 6:]
        valid[:, base:base+6] = active[:, None]
        valid[:, base+6:base+6+width] = masks[:, arm, 6:]
    return np.where(valid, result, 0), valid


def decode_target(target, actual_tcp, references, task):
    # MessagePack arrays can be read-only; SciPy's reference-runtime backend
    # requires a writable buffer even though this operation is conceptually read-only.
    target = np.array(target, dtype=np.float64, copy=True)
    assert target.shape == (80,) and np.isfinite(target).all()
    result = target.copy()
    for arm, side in enumerate(('right', 'left')):
        if side not in actual_tcp:
            continue
        base = arm * 40
        actual = np.asarray(actual_tcp[side], np.float64)
        goal = Rotation.from_rotvec(target[base+3:base+6]) * reference_rotation(references, task, arm)
        result[base:base+3] = target[base:base+3] - actual[:3, 3]
        result[base+3:base+6] = (goal * Rotation.from_matrix(actual[:3, :3]).inv()).as_rotvec()
    return result


class AbsoluteRuntime:
    """Decode against the current wrist pose before EACH executed action."""
    def __init__(self, runtime, references):
        self.runtime, self.references = runtime, references

    def __getattr__(self, name):
        return getattr(self.runtime, name)

    def step(self, target):
        poses = {side: self.runtime.e.tcp(side) for side in self.runtime.e._native_ctrl_ids}
        native = decode_target(target, poses, self.references, self.runtime.task)
        return self.runtime.step(native)
