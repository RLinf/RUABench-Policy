"""Run an experiment component with the correct module search paths."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.paths import BEINGH, RLINF


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=['egopi', 'beingh'])
    parser.add_argument('component', help='Python file stem, e.g. data, train, serve')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    folder = ROOT / 'training' / args.family
    script = folder / (args.component + '.py')
    if script.parent != folder or not script.is_file():
        parser.error('Unknown component')
    env = os.environ.copy()
    search = [str(folder), str(ROOT)]
    if args.family == 'beingh':
        search.append(str(BEINGH / 'Being-H05'))
    if env.get('PYTHONPATH'):
        search.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(search)
    for key, value in {'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1',
                       'TOKENIZERS_PARALLELISM': 'false'}.items():
        env.setdefault(key, value)
    # Git 2.34 in the vendor image needs a scoped global safe-directory file for
    # bind-mounted, differently owned checkouts (including RLinf's own checks).
    with tempfile.NamedTemporaryFile() as config:
        for source in [ROOT, BEINGH, RLINF]:
            subprocess.run(['git', 'config', '--file', config.name, '--add',
                            'safe.directory', str(source.resolve())], check=True)
        env['GIT_CONFIG_GLOBAL'] = config.name
        return subprocess.call([sys.executable, str(script), *args.arguments], env=env, cwd=ROOT)


if __name__ == '__main__':
    raise SystemExit(main())
