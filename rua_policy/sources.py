"""Fetch pinned Git revisions into fresh directories or check existing ones."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "third_party/sources.json").read_text())


def repo(name):
    if name not in LOCK:
        raise ValueError(f"Unknown dependency {name}")
    return Path(os.getenv(f"RUA_{name.upper()}_ROOT", ROOT / "third_party" / name)).expanduser().resolve()


def verify(name, fetch=False):
    path = repo(name)
    project, revision = LOCK[name]
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # An interrupted fetch must not turn the destination into a broken checkout.
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            for args in (
                ["init", "--quiet"],
                ["remote", "add", "origin", f"https://github.com/{project}.git"],
                ["fetch", "--depth=1", "origin", revision],
                ["checkout", "--detach", revision],
            ):
                subprocess.run(["git", *args], cwd=tmp, check=True)
            Path(tmp).rename(path)
    if not (path / ".git").exists():
        raise ValueError(f"Missing {name} checkout at {path}. Run python -m rua_policy.sources {name}")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    if head != revision:
        raise ValueError(f"{name} at {path} is {head}, expected {revision}")
    if subprocess.call(["git", "diff", "--quiet", "HEAD", "--"], cwd=path):
        raise ValueError(f"Tracked files changed under {path}. Use a clean checkout for reproducibility.")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rua_policy.sources", description=__doc__)
    parser.add_argument("--check", action="store_true", help="Never download")
    parser.add_argument("sources", nargs="+", choices=sorted(LOCK))
    args = parser.parse_args(argv)
    try:
        for name in args.sources:
            print(name, LOCK[name][1], verify(name, fetch=not args.check))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"rua_policy.sources: {exc}\n")


if __name__ == "__main__":
    main()
