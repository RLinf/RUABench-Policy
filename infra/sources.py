"""Fetch or verify source snapshots. Numeric GitHub IDs identify independently maintained forks.

The date selects a candidate from main. SHA-256 of the full Git tree listing locks its contents.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream_deps"
LOCK = json.loads((UPSTREAM / "sources.json").read_text())


def repo(name):
    if name not in LOCK:
        raise ValueError(f"Unknown dependency {name}")
    return Path(os.getenv(f"RUA_{name.upper()}_ROOT", UPSTREAM / name)).expanduser().resolve()


def _project(name):
    github = LOCK[name]["github"]
    if isinstance(github, str):
        return github
    request = Request(f"https://api.github.com/repositories/{github}")
    if token := os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN"):
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)["full_name"]
    except OSError as exc:
        raise ValueError(
            f"Cannot resolve {name} through GitHub ({exc}). For API limits, set GH_TOKEN "
            f"or point RUA_{name.upper()}_ROOT to a matching local checkout."
        ) from None


def _check_tree(name, path, ref):
    tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", ref], cwd=path)
    if hashlib.sha256(tree).hexdigest() != LOCK[name]["sha256"]:
        raise ValueError(
            f"Source fingerprint mismatch for {name}. Use the snapshot in upstream_deps/sources.json."
        )


def _fetch(name, path):
    url = f"https://github.com/{_project(name)}.git"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        # Download history without file bodies, then materialize only the verified snapshot.
        options = ["--filter=blob:none", "--no-checkout", "--single-branch", "-b", "main"]
        try:
            subprocess.run(
                ["git", "clone", "-q", *options, url, "."], cwd=tmp, stderr=subprocess.PIPE, check=True
            )
            ref = subprocess.check_output(
                ["git", "rev-list", "-1", "--until=" + LOCK[name]["until"], "HEAD"], cwd=tmp, text=True
            ).strip()
            if not ref:
                raise ValueError(f"No source snapshot found for {name}")
            _check_tree(name, tmp, ref)
            # On x86-64, GR00T needs neither the demo recordings nor the ARM deployment wheels.
            env = os.environ.copy()
            if name in ("gr00t", "wave_gr00t") and platform.machine() == "x86_64":
                env.setdefault("GIT_LFS_SKIP_SMUDGE", "1")
            subprocess.run(
                ["git", "checkout", "-q", "--detach", ref],
                cwd=tmp,
                env=env,
                stderr=subprocess.PIPE,
                check=True,
            )
        except subprocess.CalledProcessError:
            raise ValueError(f"Failed to fetch {name}. Check GitHub access and retry.") from None
        Path(tmp).rename(path)


def verify(name, fetch=False):
    path = repo(name)
    if fetch and not path.exists():
        _fetch(name, path)
    elif not (path / ".git").exists():
        raise ValueError(f"Missing {name} checkout at {path}. Run python -m infra.sources {name}")
    else:
        _check_tree(name, path, "HEAD")
    if subprocess.call(["git", "diff", "--quiet", "HEAD", "--"], cwd=path):
        raise ValueError(f"Tracked files changed under {path}. Use a clean checkout for reproducibility.")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m infra.sources", description=__doc__)
    parser.add_argument("--check", action="store_true", help="Never download")
    parser.add_argument("sources", nargs="+", choices=sorted(LOCK))
    args = parser.parse_args(argv)
    try:
        for name in args.sources:
            print(name, verify(name, fetch=not args.check))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"infra.sources: {exc}\n")


if __name__ == "__main__":
    main()
