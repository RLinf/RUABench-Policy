"""Record execution stages without consuming model or sampler random numbers."""
from pathlib import Path
import hashlib
import json
import os
import time


class TrainingTrace:
    def __init__(self, output, rank, source):
        self.rank = rank
        self.pid = os.getpid()
        self.output = Path(output)
        self.folder = self.output / 'runtime_trace'
        self.folder.mkdir(exist_ok=True)
        self.stream = (self.folder / f'rank{rank}.jsonl').open('a', buffering=1)
        if rank == 0:
            report = dict(time=time.time(), checkpoint_interval=250,
                          retained_checkpoints=2, sync_after_metrics=True,
                          musa_launch_blocking=os.environ.get('MUSA_LAUNCH_BLOCKING'),
                          training_source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest())
            (self.output / 'runtime_execution.json').write_text(json.dumps(report, indent=2))

    def mark(self, step, stage):
        row = dict(time=time.time(), rank=self.rank, pid=self.pid, step=step, stage=stage)
        self.stream.write(json.dumps(row) + '\n')
        path = self.folder / f'rank{self.rank}.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(row))
        temporary.replace(path)

    def close(self):
        self.stream.close()
