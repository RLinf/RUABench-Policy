# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import runpy
import sys
import time
from pathlib import Path

from rlinf.runners.sft_runner import SFTRunner
from rlinf.utils.metric_logger import MetricLogger

metrics = Path(os.environ["FASTWAM_BENCH_STEP_LOG"])
expected_steps = int(os.environ["FASTWAM_BENCH_STEPS"])


def record_step(step):
    with metrics.open("a", encoding="utf-8") as fp:
        fp.write(
            json.dumps({"step": step, "wall": time.time(), "monotonic": time.monotonic()})
            + "\n"
        )


original_log = MetricLogger.log
original_run = SFTRunner.run


def checked_run(self):
    assert self.max_steps == expected_steps, (self.max_steps, expected_steps)
    return original_run(self)


def tracked_log(self, data, step, *args, **kwargs):
    if "time/step" in data:
        record_step(step + 1)
    return original_log(self, data, step, *args, **kwargs)


def skip_checkpoint(self, *args, **kwargs):
    pass


SFTRunner.run = checked_run
SFTRunner._save_checkpoint = skip_checkpoint
MetricLogger.log = tracked_log
entrypoint = Path(__file__).with_name("train_vla_sft.py")

sys.argv[0] = str(entrypoint)
runpy.run_path(str(entrypoint), run_name="__main__")
