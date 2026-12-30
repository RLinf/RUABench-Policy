import os
from pathlib import Path
from training.paths import REPO, WORKSPACE, DATA, RLINF

WORK = Path(os.environ.get('DEXJOCO_EGOPI_WORK', WORKSPACE / 'egopi')).resolve()
BASE = Path(os.environ.get('DEXJOCO_EGOPI_BASE', WORKSPACE / 'egopi/native')).resolve()
MODEL_DIR = Path(os.environ.get('DEXJOCO_PI05_MODEL_DIR', WORKSPACE / 'models/pi05')).resolve()
