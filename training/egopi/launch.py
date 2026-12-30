"""Launch eight-rank full fine-tuning with global batch 128."""
import subprocess
import sys
from pathlib import Path

if __name__ == '__main__':
    raise SystemExit(subprocess.call([
        sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=8',
        str(Path(__file__).with_name('train.py')), *sys.argv[1:]]))
