"""Check a selected raw release before building the train-only statistics and RGB cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil

from ruabench_cuda.data import prepare


def verify_file(job):
    path, spec = job
    size = path.stat().st_size
    if size != spec['size']:
        raise ValueError(f'Wrong size: {path}')
    digest = hashlib.sha256() if 'sha256' in spec else hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            digest.update(block)
    expected = spec.get('sha256') or spec['git_blob']
    if digest.hexdigest() != expected:
        raise ValueError(f'Content hash mismatch: {path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw', required=True,type=Path)
    p.add_argument('--out', required=True,type=Path)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--workers',type=int,default=4)
    a = p.parse_args()
    rows=json.loads(a.manifest.read_text())
    jobs=[]
    frames=0
    for row in rows:
        ep = Path(row['path'])
        if ep.is_absolute() or '..' in ep.parts:
            raise ValueError('Expected relative episode path')
        for name,spec in row.get('files',{}).items():
            rel=Path(name)
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('Expected relative file path')
            jobs.append((a.raw/ep/rel,spec))
        frames += int(json.loads((a.raw/ep/'metadata.json').read_text())['frame_count'])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    needed=frames*(2*224*224*3+2*29*4)
    free=shutil.disk_usage(a.out.parent).free
    print(f'{len(rows)} episodes, {frames} frames, RGB + joints need {needed/2**30:.1f} GiB; free {free/2**30:.1f} GiB',flush=True)
    if free < needed:
        raise OSError('Insufficient cache disk space')
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for _ in pool.map(verify_file,jobs):
            pass
    prepare(a.raw,a.out,a.manifest,a.workers,False)


if __name__ == '__main__':
    main()
