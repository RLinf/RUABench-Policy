"""Read one sample per task through the training loader against the clean release."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from ruabench_cuda.data import CAMS, CachedData, letterbox


def check(cache, release):
    data = CachedData(cache)
    manifest = json.loads((release/'manifest.json').read_text())
    assert not data.ready['diagnostic'] and data.ready['split_counts'] == {'train': manifest['episodes']}
    assert Counter(r['task'] for r in data.rows) == manifest['by_task']
    assert int(data.ends[-1]) == manifest['frames']
    seen = {}
    for ep, row in enumerate(data.rows):
        task = row['task']
        if task in seen:
            continue
        source = release/'dataset'/row['path']
        item = data.item(int(data.ends[ep])-row['frames'])
        meta = json.loads((source/'metadata.json').read_text())
        assert item['prompt'] == (meta.get('instruction') or meta['runtime']['instruction']).strip()
        with h5py.File(source/'trajectory.hdf5') as traj:
            n = min(25, row['frames'])
            err = float(np.abs(data.decode(item['actions'])[:n] - traj['action'][:n,29:58]).max())
            assert err <= 2e-6 and item['action_mask'].sum() == n * 29
        for cam, key in CAMS.items():
            cap = cv2.VideoCapture(str(source/'videos'/f'{cam}.mp4'))
            try:
                ok, bgr = cap.read()
                assert ok and item['image_masks'][key]
                assert np.array_equal(item['images'][key], letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            finally:
                cap.release()
        assert not item['image_masks']['left_wrist_0_rgb']
        seen[task] = err
    return dict(episodes=len(data.rows), frames=int(data.ends[-1]), train_frames=data.ready['train_frames'],
                rgb_and_prompt_checked=sorted(seen), max_action_error_rad=max(seen.values()),
                statistics_sha256=data.ready['statistics_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('release', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.cache, args.release), indent=2))
