"""Paths shared by the experiment launchers; no server-specific layout is required."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get('DEXJOCO_TRAIN_WORKSPACE', REPO / 'outputs/training')).resolve()
DATA = Path(os.environ.get('DEXJOCO_DATA_ROOT', WORKSPACE / 'data/training_v1')).resolve()
RLINF = Path(os.environ.get('DEXJOCO_RLINF_SOURCE', WORKSPACE / 'upstream/RLinf')).resolve()
BEINGH = Path(os.environ.get('DEXJOCO_BEINGH_SOURCE', WORKSPACE / 'upstream/Being-H')).resolve()


def check_source(path, commit):
    import subprocess
    import tempfile
    # The vendor image's Git 2.34 requires safe.directory in a global file.
    # Scope that file to this subprocess, without changing the user's Git config.
    with tempfile.NamedTemporaryFile() as config:
        subprocess.run(['git', 'config', '--file', config.name, '--add',
                        'safe.directory', str(path.resolve())], check=True)
        env = dict(os.environ, GIT_CONFIG_GLOBAL=config.name)
        git = ['git', '-C', str(path)]
        actual = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True, env=env).strip()
        if actual != commit:
            raise ValueError(f'{path}: expected {commit}, found {actual}')
        subprocess.run([*git, 'diff', '--exit-code', 'HEAD'], check=True, env=env)
