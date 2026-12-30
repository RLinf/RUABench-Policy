"""Run GR00T episodes by task, execution mode, scene and seed."""

import sys
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parent
    if not __package__:
        # The documented direct script entry point must use this checkout.
        sys.path.insert(0, str(directory.parents[2]))
    from policy.common.batch_runner import run_batch

    run_batch(directory, with_modes=True)


if __name__ == "__main__":
    main()
