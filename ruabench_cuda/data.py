"""RUABench absolute joint commands in the official Ego-Pi interleaved token layout."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from dataset.tools.adapters import statistics
from dataset.tools.normalization import normalize, denormalize, stabilize_scales
from examples.pi05.adapter import Native32
from examples.pi05.serve import sha256

SCHEMA = 'ruabench_fr3_wave_absolute_joint_v1'
LAYOUT = Native32('ego_interleave32', 25)
RIGHT = np.arange(80) < 29
CAMS = {'external': 'base_0_rgb', 'wrist': 'right_wrist_0_rgb'}
JOINT_NAMES = json.loads(Path(__file__).with_name('joints.json').read_text())


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def letterbox(image):
    h, w = image.shape[:2]
    width, height = max(1, 224*w//max(w,h)), max(1, 224*h//max(w,h))
    dest = np.zeros((224,224,3), np.uint8)
    y, x = (224-height)//2, (224-width)//2
    dest[y:y+height, x:x+width] = cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
    return dest


def episode(job):
    raw, output, path, split, fallback = job
    source = raw / path
    meta = json.loads((source/'metadata.json').read_text())
    if meta['task_result']['status'] != 'success':
        raise ValueError(f'{path}: selected episode is not successful')
    if (meta['joint_slices'].get('right_arm') != [29,36] or meta['joint_slices'].get('right_hand') != [36,58]
            or meta['arm_names'] + meta['hand_names'] != JOINT_NAMES or meta['angle_units'] != 'rad'
            or float(meta['fps']) != 20 or meta['embodiment'] != 'fr3_wave'):
        raise ValueError(f'{path}: incompatible joint schema, units, embodiment, or frequency')
    task = meta['task_id']
    prompt = (meta.get('instruction') or meta['runtime'].get('instruction') or '').strip()
    if not prompt and fallback and fallback['task_id'] == task:
        prompt = fallback['instruction'].strip()
    if not prompt or not task:
        raise ValueError(f'{path}: missing task or instruction')
    cache = hashlib.sha256(path.encode()).hexdigest()[:24]
    directory = output / cache
    directory.mkdir(exist_ok=True)
    with h5py.File(source/'trajectory.hdf5') as f:
        n = int(f.attrs['committed_frames'])
        if n < 1 or n != meta['frame_count'] or not np.array_equal(f['frame_index'][:n].reshape(-1),np.arange(n)):
            raise ValueError(f'{path}: frame count/index mismatch')
        arrays = {}
        for dst, key in [('state','observation.state'),('action','action')]:
            values = f[key][:n,29:58]
            if values.shape != (n,29) or not np.isfinite(values).all() or not f[key+'.valid'][:n,29:58].all():
                raise ValueError(f'{path}: invalid {key}')
            arrays[dst] = values.astype(np.float32)
    np.savez(directory/'joints.npz', **arrays)
    cv2.setNumThreads(1)
    for cam in CAMS:
        cap = cv2.VideoCapture(str(source/'videos'/f'{cam}.mp4'))
        try:
            mmap = np.lib.format.open_memmap(directory/f'{cam}.npy', mode='w+', dtype=np.uint8, shape=(n,224,224,3))
            for i in range(n):
                ok,bgr = cap.read()
                if not ok:
                    raise ValueError(f'{path}: {cam} missing frame {i}')
                mmap[i] = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if cap.read()[0]:
                raise ValueError(f'{path}: {cam} has extra frames')
            mmap.flush()
            del mmap
        finally:
            cap.release()
    return dict(task=task, prompt=prompt, frames=n, path=path, cache=cache, split=split)


def prepare(raw, output, manifest, workers, diagnostic):
    if output.exists():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    raw = raw.resolve()
    if manifest:
        records = json.loads(manifest.read_text())
    elif diagnostic:
        records = [dict(path=str(p.parent.relative_to(raw)), split='train') for p in sorted(raw.rglob('metadata.json'))]
    else:
        raise ValueError('Formal preparation needs an independently checked episode/split manifest')
    paths = [r['path'] for r in records]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('Manifest is empty or contains duplicate episodes')
    if any(Path(p).is_absolute() or '..' in Path(p).parts for p in paths):
        raise ValueError('Expected episode paths relative to raw root')
    if any(r['split'] not in ('train','val','test') for r in records):
        raise ValueError('Unknown split')
    output.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(episode, [(raw,output,r['path'],r['split'],r.get('fallback_prompt')) for r in records]))
    train = [r for r in rows if r['split']=='train']
    if not train:
        raise ValueError('No training episodes')
    stats = {}
    for key in ('state','action'):
        values = []
        for r in train:
            with np.load(output/r['cache']/'joints.npz') as z:
                values.append(z[key])
        stat = statistics(values,[np.ones_like(v,bool) for v in values])
        lo,hi = np.array(stat['q01']),np.array(stat['q99'])
        near = hi-lo < 1e-4
        lo[near] = hi[near] = (lo[near]+hi[near])/2
        stat.update(q01=lo.tolist(),q99=hi.tolist())
        stats[key] = stabilize_scales(stat)
    counts = Counter()
    for r in train:
        counts[r['task']] += r['frames']
    max_error = 0.
    for r in rows:
        with np.load(output/r['cache']/'joints.npz') as z:
            for k in ('action','state'):
                x = z[k]
                m = np.ones_like(x,bool)
                restored = denormalize(normalize(x,m,stats[k]),m,stats[k])
                max_error = max(max_error,float(np.abs(x-restored).max()))
    if max_error > 2e-6:
        raise ValueError(f'Decode round-trip error {max_error}')
    write(output/'rows.json',rows)
    write(output/'statistics.json',stats)
    write(output/'READY.json', dict(schema=SCHEMA, diagnostic=diagnostic, joints=JOINT_NAMES, fps=20,
        train_frames=dict(counts), train_episodes=len(train), split_counts=dict(Counter(r['split'] for r in rows)),
        roundtrip_max_rad=max_error, rows_sha256=sha256(output/'rows.json'),
        statistics_sha256=sha256(output/'statistics.json')))
    print((output/'READY.json').read_text())


class CachedData:
    def __init__(self,root):
        self.root = Path(root)
        self.ready = json.loads((self.root/'READY.json').read_text())
        if self.ready['schema'] != SCHEMA or self.ready['joints'] != JOINT_NAMES:
            raise ValueError('Unexpected prepared dataset schema')
        for name in ('rows','statistics'):
            if sha256(self.root/f'{name}.json') != self.ready[name+'_sha256']:
                raise ValueError(f'Prepared {name} changed')
        self.stats = json.loads((self.root/'statistics.json').read_text())
        self.rows = [r for r in json.loads((self.root/'rows.json').read_text()) if r['split']=='train']
        self.ends = np.cumsum([r['frames'] for r in self.rows])

    @lru_cache(maxsize=128)
    def arrays(self,cache):
        with np.load(self.root/cache/'joints.npz') as z:
            return {k:normalize(z[k],np.ones_like(z[k],bool),self.stats[k]) for k in ('state','action')}

    @lru_cache(maxsize=48)
    def video(self,cache,cam):
        return np.load(self.root/cache/f'{cam}.npy',mmap_mode='r')

    def item(self,index):
        ep = int(np.searchsorted(self.ends,index,side='right'))
        row = self.rows[ep]
        t = index - (int(self.ends[ep-1]) if ep else 0)
        arrays = self.arrays(row['cache'])
        n = min(25,row['frames']-t)
        targets = np.zeros((25,80),np.float32)
        mask = np.zeros_like(targets,bool)
        targets[:n,:29] = arrays['action'][t:t+n]
        mask[:n,:29] = True
        rgb = {key:self.video(row['cache'],cam)[t].copy() for cam,key in CAMS.items()}
        rgb['left_wrist_0_rgb'] = np.zeros_like(rgb['base_0_rgb'])
        return dict(state=np.pad(arrays['state'][t],(0,51)), actions=LAYOUT.noise(targets),
            action_mask=LAYOUT.noise(mask).astype(bool), images=rgb,
            image_masks={k:k != 'left_wrist_0_rgb' for k in rgb}, prompt=row['prompt'])

    def batch(self,step,rank,batch_size,seed=42):
        rng = np.random.default_rng(np.random.SeedSequence([seed,step,rank]))
        return [self.item(i) for i in rng.integers(self.ends[-1],size=batch_size)]

    def decode(self,tokens):
        raw = LAYOUT.actions(tokens,RIGHT)[:,:29]
        return denormalize(raw,np.ones_like(raw,bool),self.stats['action'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--diagnostic',action='store_true')
    a = p.parse_args()
    prepare(a.raw,a.out,a.manifest,a.workers,a.diagnostic)
