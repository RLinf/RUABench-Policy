"""Exercise source pinning against a temporary, offline Git remote."""

import hashlib
import re
import subprocess

import pytest

from infra import sources


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def test_sources_are_pinned_to_rlinf():
    for name, entry in sources.LOCK.items():
        assert re.fullmatch(r"RLinf/[A-Za-z0-9_.-]+", entry["github"]), name
        assert re.fullmatch("[0-9a-f]{40}", entry["commit"]), name
        assert re.fullmatch("[0-9a-f]{64}", entry["sha256"]), name


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    remote = tmp_path / "upstream"
    remote.mkdir()
    git(remote, "init", "-q")
    for key in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{key}_NAME", "Fixture")
        monkeypatch.setenv(f"GIT_{key}_EMAIL", "fixture@example.org")
    for text in ("pinned", "latest"):
        (remote / "adapter.py").write_text(text)
        git(remote, "add", "adapter.py")
        git(remote, "-c", "commit.gpgsign=false", "commit", "-qm", text)
    project = "RLinf/fixture"
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{remote.as_uri()}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", f"https://github.com/{project}.git")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    target = tmp_path / "cached checkout"
    monkeypatch.setenv("RUA_FIXTURE_ROOT", str(target))
    entry = {
        "github": project,
        "commit": git(remote, "rev-parse", "HEAD^").decode().strip(),
        "sha256": hashlib.sha256(git(remote, "ls-tree", "-r", "-z", "HEAD^")).hexdigest(),
    }
    monkeypatch.setitem(sources.LOCK, "fixture", entry)
    return target, entry


def test_fetch_pinned_commit_and_reuse_offline(pinned, monkeypatch):
    target, entry = pinned
    assert sources.verify("fixture", fetch=True) == target.resolve()
    assert git(target, "rev-parse", "HEAD").decode().strip() == entry["commit"]
    assert (target / "adapter.py").read_text() == "pinned"
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "")
    assert sources.verify("fixture") == target.resolve()
    (target / "adapter.py").write_text("changed")
    with pytest.raises(ValueError, match="Tracked files changed"):
        sources.verify("fixture", fetch=True)
    assert (target / "adapter.py").read_text() == "changed"


def test_bad_fingerprint_does_not_install(pinned):
    target, entry = pinned
    entry["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        sources.verify("fixture", fetch=True)
    assert not target.exists()


def test_full_tree_fingerprint_only_allows_local_reuse(pinned):
    target, entry = pinned
    sources.verify("fixture", fetch=True)
    entry["original_sha256"] = entry["sha256"]
    entry["sha256"] = "0" * 64
    assert sources.verify("fixture") == target.resolve()
    target.rename(target.with_name("old checkout"))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        sources.verify("fixture", fetch=True)
    assert not target.exists()


@pytest.mark.parametrize(("field", "value"), [("github", "elsewhere/project"), ("commit", "main")])
def test_reject_external_or_unpinned_sources(pinned, field, value):
    target, entry = pinned
    entry[field] = value
    with pytest.raises(ValueError, match="Invalid source lock"):
        sources.verify("fixture", fetch=True)
    assert not target.exists()


def test_arm64_gr00t_requests_only_the_torchcodec_wheel(pinned, monkeypatch):
    target, entry = pinned
    monkeypatch.setitem(sources.LOCK, "wave_gr00t", entry)
    monkeypatch.setenv("RUA_WAVE_GR00T_ROOT", str(target))
    monkeypatch.setattr(sources.platform, "system", lambda: "Linux")
    monkeypatch.setattr(sources.platform, "machine", lambda: "aarch64")
    run = subprocess.run
    lfs = []

    def intercept(command, *args, **kwargs):
        if "lfs" in command:
            lfs.append(command)
            return subprocess.CompletedProcess(command, 0)
        return run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", intercept)
    sources.verify("wave_gr00t", fetch=True)
    assert "lfs.url=https://github.com/RLinf/Isaac-GR00T.git/info/lfs" in lfs[-1]
    assert lfs[-1][-2:] == ["pull", "--include=scripts/deployment/dgpu/wheels/torchcodec-*.whl"]
