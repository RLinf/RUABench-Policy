"""Download a reference episode, selected tasks or one full embodiment."""

import argparse
import os
from pathlib import Path

from . import snapshot
from .dataset import FOLDERS, add_format, input_format


def main():
    p = argparse.ArgumentParser(prog="python -m infra.download", description=__doc__, allow_abbrev=False)
    p.add_argument("embodiment", choices=FOLDERS)
    p.add_argument("--data", type=Path, default=os.getenv("RUA_DATA"), help="snapshot destination")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="all recordings for this embodiment")
    group.add_argument("--smoke", action="store_true", help="only the reference episode for this embodiment")
    group.add_argument("--task", action="append", help="all scenes for a task ID (repeatable)")
    p.add_argument("--dry-run", action="store_true")
    add_format(p)
    args = p.parse_args()
    args.format = input_format(p, args.format)
    try:
        snapshot.download(args)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
