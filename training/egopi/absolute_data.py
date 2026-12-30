"""Change only wrist action targets; reuse original images/state/hand labels."""
from functools import lru_cache
from pathlib import Path
import copy
import json
import os
import time
import numpy as np
from scipy.spatial.transform import Rotation
from data import CachedData as NativeData, DATA, TASKS, WORK as BASE, write
from dataset.tools.adapters import encode, statistics
from dataset.tools.normalization import normalize, denormalize, stabilize_scales
from examples.pi05.adapter import Native32
from examples.pi05.serve import sha256
from examples.pi05.training_v1 import package_identity
from absolute_codec import WRIST, CODEC_SHA256, encode_source, decode_target

from paths import WORK
SCHEMA = 'dexjocox_egopi_absolute_target_v1'


def prepare(hand):
    os.umask(0o002)
    source = NativeData(hand)
    root = WORK/'cache'/hand
    root.mkdir(parents=True, exist_ok=False)
    references = {}
    for row in source.rows:
        if row['task'] in references:
            continue
        with np.load(DATA/'bundle'/row['tensor']) as z:
            references[row['task']] = {str(arm): z['state'][0, arm, 3:7].astype(float).tolist()
                for arm in (0, 1) if z['action_mask'][0, arm, 0]}
    values, masks = [], []
    max_math_error = 0.
    for row in source.rows:
        with np.load(DATA/'bundle'/row['tensor']) as z:
            absolute, valid = encode_source(z['state'], z['action'], z['action_mask'], references, row['task'])
            native, native_mask = encode(z['action'], z['action_mask'], 'action', 'beingh05')
            np.testing.assert_array_equal(valid, native_mask[:, :80])
            for index in sorted({0, len(absolute)//2, len(absolute)-1}):
                poses = {}
                for arm, side in enumerate(('right', 'left')):
                    if not z['action_mask'][index, arm, 0]:
                        continue
                    pose = np.eye(4)
                    pose[:3, 3] = z['state'][index, arm, :3]
                    pose[:3, :3] = Rotation.from_quat(z['state'][index, arm, 3:7], scalar_first=True).as_matrix()
                    poses[side] = pose
                restored = decode_target(absolute[index], poses, references, row['task'])
                error = float(np.max(np.abs(restored-native[index, :80])))
                assert error < 1e-10, (row['task'], row['scene_id'], index, error)
                max_math_error = max(max_math_error, error)
            values.append(absolute); masks.append(valid)
    fresh = statistics(values, masks)
    lo, hi = np.array(fresh['q01']), np.array(fresh['q99'])
    near = hi-lo < 1e-4; mid = (lo+hi)/2
    fresh['q01'] = np.where(near, mid, lo).tolist()
    fresh['q99'] = np.where(near, mid, hi).tolist()
    fresh = stabilize_scales(fresh)
    stats = copy.deepcopy(source.stats)
    # Keep native finger normalization identical; absolute wrists have no delta bounds.
    stats['action'].pop('physical_bounds', None)
    for key in ('mean', 'std', 'min', 'max', 'q01', 'q99', 'count', 'label_scale_exponents'):
        for coordinate in WRIST:
            stats['action'][key][coordinate] = fresh[key][coordinate]
    stats['action']['label_scale_source'] = 'wrist_training_extrema_fingers_unchanged_native'
    max_label_error = 0.
    for i, row in enumerate(source.rows):
        original = source.arrays(i)
        arrays = {k: v.copy() for k, v in original.items()}
        normalized = normalize(values[i], masks[i], stats['action'])
        arrays['action'][:, WRIST] = normalized[:, WRIST]
        arrays['action_mask'] = masks[i]
        fingers = np.setdiff1d(np.arange(80), WRIST)
        np.testing.assert_array_equal(arrays['action'][:, fingers], original['action'][:, fingers])
        decoded = denormalize(arrays['action'], masks[i], stats['action'])
        error = float(np.max(np.abs(decoded[:, WRIST]-values[i][:, WRIST])))
        assert error < 2e-6, (row['task'], error)
        max_label_error = max(max_label_error, error)
        np.savez(root/(row['cache_id']+'.npz'), **arrays)
    write(root/'statistics.json', stats)
    write(root/'references.json', references)
    write(root/'rows.json', source.rows)
    write(root/'READY.json', dict(passed=True, hand=hand, episodes=len(source.rows),
        frames=int(source.ends[-1]), dataset=package_identity(), statistics_sha256=sha256(root/'statistics.json'),
        references_sha256=sha256(root/'references.json'), rows_sha256=sha256(root/'rows.json'),
        native_statistics_sha256=source.ready['statistics_sha256'], codec_sha256=CODEC_SHA256,
        action_encoding='absolute_target_ref6', unchanged=['images','state','finger_targets','token_layout','sampling'],
        math_roundtrip_max_abs=max_math_error, normalized_wrist_roundtrip_max_abs=max_label_error, time=time.time()))
    print(json.dumps(json.loads((root/'READY.json').read_text())), flush=True)


class CachedData(NativeData):
    def __init__(self, hand):
        super().__init__(hand)
        self.native_root = self.root
        self.root = WORK/'cache'/hand
        self.ready = json.loads((self.root/'READY.json').read_text())
        assert self.ready['passed'] and self.ready['dataset'] == package_identity()
        assert self.ready['codec_sha256'] == CODEC_SHA256
        assert sha256(self.root/'statistics.json') == self.ready['statistics_sha256']
        self.stats = json.loads((self.root/'statistics.json').read_text())
        self.references = json.loads((self.root/'references.json').read_text())
        self.layout = Native32('ego_interleave32', 25)

    @lru_cache(maxsize=48)
    def video(self, index, view):
        return np.load(self.native_root/self.rows[index]['cache_id']/(view+'.npy'), mmap_mode='r')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--hand', required=True)
    prepare(parser.parse_args().hand)
