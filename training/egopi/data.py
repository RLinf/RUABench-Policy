"""Per-hand statistics and lossless frame cache for the public Training v1."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse
import json
import os
import time

import cv2
import numpy as np

from dataset.tools.adapters import encode, statistics, saved_training_labels, bind_action_bounds
from dataset.tools.normalization import normalize, denormalize, stabilize_scales
from examples.pi05.adapter import Native32
from examples.pi05.serve import sha256
from examples.pi05.training_v1 import TrainingV1Dataset, package_identity

from paths import BASE as WORK, DATA, REPO
TASKS = json.loads((REPO / 'evaluation/eval_protocol.json').read_text())['tasks']
KEYS = dict(front='base_0_rgb', wrist_left='left_wrist_0_rgb', wrist_right='right_wrist_0_rgb')

def write(path, value):
    path = Path(path); temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)); temp.replace(path)

def decode_video(job):
    row, view, dest = job
    dest.parent.mkdir(parents=True, exist_ok=True)
    source = DATA / 'bundle' / row['videos'][view]['path']
    digest = sha256(source)
    seal = dest.with_suffix('.json')
    if dest.exists() and seal.exists():
        info = json.loads(seal.read_text())
        if info['video_sha256'] == digest and info['steps'] == row['steps']:
            return
    cap = cv2.VideoCapture(str(source))
    ok, frame = cap.read(); assert ok, source
    height, width = frame.shape[:2]
    assert (height, width) == (256, 256), (source, frame.shape)
    temporary = dest.with_suffix('.partial.npy')
    out = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8,
                                  shape=(row['steps'], height, width, 3))
    for index in range(row['steps']):
        if index:
            ok, frame = cap.read()
        assert ok, (source, index)
        out[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    out.flush(); del out; cap.release()
    # Verify random-access reference decoding at three points, not just dimensions.
    check = np.load(temporary, mmap_mode='r')
    cap = cv2.VideoCapture(str(source))
    for index in sorted({0, row['steps'] // 2, row['steps'] - 1}):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index); ok, frame = cap.read(); assert ok
        np.testing.assert_array_equal(check[index], cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    del check; cap.release(); temporary.replace(dest)
    write(seal, dict(video_sha256=digest, steps=row['steps'], shape=[height, width, 3],
                     first_middle_last_exact=True))

def prepare(hand, workers=12):
    os.umask(0o002)
    cv2.setNumThreads(1)
    d = TrainingV1Dataset(DATA, hand, TASKS)
    out = WORK / 'cache' / hand; out.mkdir(parents=True, exist_ok=True)
    assert len(d.rows) == 300 and all(sum(r['task'] == task for r in d.rows) == 50 for task in TASKS)
    rows = d.rows
    values = {k: [] for k in ('state', 'action')}
    masks = {k: [] for k in values}
    bound_stats = None
    for row in rows:
        z = d.arrays(row)
        assert 'training_labels' in z
        saved_training_labels(z, row, d.stats[row['task'] + '/' + hand]['action'])
        for key in values:
            x, m = encode(z[key], z[key + '_mask'], key, 'beingh05')
            values[key].append(x[:, :80]); masks[key].append(m[:, :80])
        contract = json.loads((DATA / 'bundle' / row['contract']).read_text())
        if len(contract['actuator_ranges']) == 2:
            bound_stats = bind_action_bounds({'q01': [0] * 200}, contract)['physical_bounds']
    assert bound_stats is not None
    stats = {key: statistics(values[key], masks[key]) for key in values}
    # The original Ego-Pi recipe treats near-constant channels as centered values.
    # Preserve their variation without dividing by numerical-noise-sized spans.
    for stat in stats.values():
        lo, hi = np.asarray(stat['q01']), np.asarray(stat['q99'])
        near = (hi - lo) < 1e-4; midpoint = (lo + hi) / 2
        stat['q01'] = np.where(near, midpoint, lo).tolist()
        stat['q99'] = np.where(near, midpoint, hi).tolist()
        stat['near_constant_threshold'] = 1e-4
    stats['action']['physical_bounds'] = {k: v[:80] for k, v in bound_stats.items()}
    stats = {k: stabilize_scales(v) for k, v in stats.items()}
    max_error = 0.0
    for index, row in enumerate(rows):
        arrays = {}
        for key in values:
            x, m = values[key][index], masks[key][index]
            arrays[key] = normalize(x, m, stats[key]); arrays[key + '_mask'] = m
            if key == 'action':
                max_error = max(max_error, float(np.max(np.abs(denormalize(arrays[key], m, stats[key]) - x))))
        contract = json.loads((DATA / 'bundle' / row['contract']).read_text())
        row = dict(row, prompt=f"Embodiment: {hand}. {contract['instruction']}", cache_id=f'{index:04d}')
        rows[index] = row
        np.savez(out / f'{index:04d}.npz', **arrays)
    write(out / 'statistics.json', stats)
    write(out / 'rows.json', rows)
    write(out / 'preparation.json', dict(stage='decoding_videos', episodes=300, frames=len(d),
          source_saved_labels_verified=True, action_float32_roundtrip_max_abs=max_error,
          normalization_scope='one_hand_all_six_training_tasks', dataset=package_identity()))
    jobs = [(row, view, out / row['cache_id'] / (view + '.npy')) for row in rows for view in row['videos'] if view in KEYS]
    completed = 0
    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(decode_video, jobs):
            completed += 1
            if completed % 30 == 0:
                print(json.dumps(dict(hand=hand, decoded=completed, total=len(jobs))), flush=True)
    write(out / 'READY.json', dict(passed=True, hand=hand, episodes=300, frames=len(d), videos=len(jobs),
          dataset=package_identity(), statistics_sha256=sha256(out / 'statistics.json'),
          rows_sha256=sha256(out / 'rows.json'), action_roundtrip_max_abs=max_error, time=time.time()))

class CachedData:
    def __init__(self, hand):
        self.root = WORK / 'cache' / hand
        self.ready = json.loads((self.root / 'READY.json').read_text()); assert self.ready['passed']
        assert self.ready['dataset'] == package_identity()
        assert sha256(self.root / 'statistics.json') == self.ready['statistics_sha256']
        self.stats = json.loads((self.root / 'statistics.json').read_text())
        self.rows = json.loads((self.root / 'rows.json').read_text())
        self.ends = np.cumsum([r['steps'] for r in self.rows])
        self.layout = Native32('ego_interleave32', 25)

    @lru_cache(maxsize=300)
    def arrays(self, index):
        with np.load(self.root / (self.rows[index]['cache_id'] + '.npz')) as f:
            return dict(f)

    @lru_cache(maxsize=48)
    def video(self, index, view):
        return np.load(self.root / self.rows[index]['cache_id'] / (view + '.npy'), mmap_mode='r')

    def item(self, index):
        episode = int(np.searchsorted(self.ends, index, side='right'))
        t = index - (int(self.ends[episode - 1]) if episode else 0)
        row = self.rows[episode]; z = self.arrays(episode)
        n = min(25, row['steps'] - t)
        action = np.zeros((25, 80), np.float32); mask = np.zeros((25, 80), bool)
        action[:n] = z['action'][t:t+n]; mask[:n] = z['action_mask'][t:t+n]
        rgb, imask = {}, {}
        for view, key in KEYS.items():
            imask[key] = view in row['videos']
            rgb[key] = self.video(episode, view)[t].copy() if imask[key] else np.zeros((256,256,3), np.uint8)
        return dict(state=z['state'][t], actions=self.layout.noise(action),
                    action_mask=self.layout.noise(mask).astype(bool), images=rgb,
                    image_masks=imask, prompt=row['prompt'])

    def batch(self, step, rank, batch_size, seed=42):
        rng = np.random.default_rng(np.random.SeedSequence([seed, step, rank]))
        return [self.item(int(i)) for i in rng.integers(int(self.ends[-1]), size=batch_size)]

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('hands', nargs='+'); p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    for hand in a.hands:
        prepare(hand, a.workers)
