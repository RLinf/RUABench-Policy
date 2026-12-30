"""Fetch pinned source commits or verify previously downloaded Git trees."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream_deps"
LOCK = json.loads((UPSTREAM / "sources.json").read_text())


def repo(name):
    if name not in LOCK:
        raise ValueError(f"Unknown dependency {name}")
    return Path(os.getenv(f"RUA_{name.upper()}_ROOT", UPSTREAM / name)).expanduser().resolve()


def _check_tree(name, path, ref):
    tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", ref], cwd=path)
    digest = hashlib.sha256(tree).hexdigest()
    entry = LOCK[name]
    # The complete DexJoCo-X tree is an accepted local cache only.
    if ref == "HEAD" and digest == entry.get("original_sha256"):
        return
    if digest != entry["sha256"]:
        raise ValueError(
            f"Source fingerprint mismatch for {name}. Use the snapshot in upstream_deps/sources.json."
        )


def _fetch(name, path):
    project = LOCK[name]["github"]
    ref = LOCK[name]["commit"]
    if not re.fullmatch(r"RLinf/[A-Za-z0-9_.-]+", project) or not re.fullmatch("[0-9a-f]{40}", ref):
        raise ValueError(f"Invalid source lock for {name}")
    url = f"https://github.com/{project}.git"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        # Skip upstream demos and deployment bundles. Linux ARM64 needs one local wheel.
        env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}

        def git(*args):
            subprocess.run(
                ["git", *args],
                cwd=tmp,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=True,
            )

        try:
            git("init", "-q")
            git("remote", "add", "origin", url)
            git("fetch", "-q", "--depth=1", "--no-tags", "origin", ref)
            _check_tree(name, tmp, ref)
            git("checkout", "-q", "--detach", ref)
        except subprocess.CalledProcessError:
            raise ValueError(
                f"Failed to fetch {name} at {project}@{ref}. Check GitHub access and retry."
            ) from None
        if (
            name in ("gr00t", "wave_gr00t")
            and platform.system() == "Linux"
            and platform.machine() == "aarch64"
        ):
            try:
                git("lfs", "install", "--local", "--skip-repo")
                git(
                    "-c",
                    "lfs.url=https://github.com/RLinf/Isaac-GR00T.git/info/lfs",
                    "lfs",
                    "pull",
                    "--include=scripts/deployment/dgpu/wheels/torchcodec-*.whl",
                )
            except subprocess.CalledProcessError:
                raise ValueError(
                    f"Failed to fetch the ARM64 TorchCodec wheel for {name}. Check Git LFS and GitHub access."
                ) from None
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
