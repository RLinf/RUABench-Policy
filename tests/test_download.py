"""A full download must be intentional and readable at the specified root."""

import json
import sys
from types import SimpleNamespace

import huggingface_hub
import pytest

from infra import dataset, download, snapshot
from infra.__main__ import parse
from infra.runner import Run


def test_full_download_requires_explicit_scope_and_snapshot_path(tmp_path, monkeypatch):
    monkeypatch.setenv("RUA_DATA", str(tmp_path))
    calls = []
    monkeypatch.setattr(snapshot, "_download", lambda *args: calls.append(args))
    body = "panda_gripper"
    folder = dataset.FOLDERS[body]
    for flags in (["--a"], ["--all", "--smoke"], ["--all", "--data", str(tmp_path / folder)]):
        monkeypatch.setattr(sys, "argv", ["download", body, *flags])
        with pytest.raises(SystemExit):
            download.main()
    root = tmp_path / "data" / folder
    monkeypatch.setattr(sys, "argv", ["download", body, "--format", "hdf5", "--all", "--data", str(root)])
    download.main()
    assert calls == [(root, dataset.BODIES[body], "data", None, None)]


def test_preview_uses_existing_revision_without_network(tmp_path, monkeypatch, capsys):
    flags = ["download", "panda_gripper", "--data", str(tmp_path), "--smoke", "--dry-run"]
    monkeypatch.setattr(sys, "argv", flags)
    download.main()
    assert capsys.readouterr().out.split()[1] == "main"
    layout = dataset.LAYOUTS["lerobot-v21"]
    manifest = tmp_path / layout / "single-arm-panda.json"
    manifest.parent.mkdir(parents=True)
    release = {"dataset": dataset.DATASET, "layout": layout, "revision": "pinned", "files": {}}
    manifest.write_text(json.dumps(release))
    download.main()
    assert capsys.readouterr().out.split()[1] == "pinned"


@pytest.mark.parametrize("fmt", ["hdf5", "hdf5-lossless", "hdf5-light"])
def test_failed_local_adoption_blocks_only_requested_episode(tmp_path, monkeypatch, fmt):
    flags = ["panda_gripper", "pi05", "prepare", "--data", str(tmp_path), "--format", fmt]
    args = parse([*flags, "--smoke"])
    root = Run(args).raw
    body = dataset.BODIES[args.embodiment]
    folder = root / body.SMOKE_EPISODE
    other = root / "OTHER/home/seed_000001"
    for episode in (folder, other):
        episode.mkdir(parents=True)
        for filename in body.INPUT_FILES:
            (episode / filename).write_bytes(b"data")
    local_args = parse([*flags, "--task", "OTHER"])
    original = dataset.hdf5_selection(root, local_args)
    (folder / "wrist.mp4").write_bytes(b"bad")

    def tree(self, path_in_repo, **kwargs):
        for name in body.INPUT_FILES:
            yield SimpleNamespace(path=f"{path_in_repo}/{name}", size=4)

    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda *a, **k: SimpleNamespace(sha="pinned"))
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_tree", tree)
    with pytest.raises(ValueError, match="size mismatch"):
        snapshot.download(args)
    with pytest.raises(ValueError, match="Incomplete download"):
        dataset.hdf5_selection(root, args)
    assert dataset.hdf5_selection(root, local_args) == original
    (folder / "wrist.mp4").write_bytes(b"data")
    snapshot.download(args)
    assert dataset.hdf5_selection(root, args)[0]["path"] == body.SMOKE_EPISODE


@pytest.mark.parametrize("revision", ["main", "a" * 40])
def test_extend_old_hdf5_manifest_without_relabeling_existing_files(tmp_path, monkeypatch, revision):
    flags = ["panda_gripper", "pi05", "prepare", "--data", str(tmp_path), "--format", "hdf5"]
    args = parse([*flags, "--smoke"])
    body = dataset.BODIES[args.embodiment]
    root = Run(args).raw
    folder = root / "OTHER/home/seed_000001"
    folder.mkdir(parents=True)
    files = {}
    for filename in body.INPUT_FILES:
        path = folder / filename
        path.write_bytes(b"local")
        files[path.relative_to(tmp_path).as_posix()] = "a" * 64
    manifest = tmp_path / f"{body.FOLDER}.json"
    manifest.write_text(json.dumps({"dataset": dataset.DATASET, "revision": revision, "files": files}))
    old = parse([*flags, "--task", "OTHER"])
    original = dataset.hdf5_selection(root, old)

    def tree(self, path_in_repo, revision, **kwargs):
        assert revision == dataset.HDF5_REVISION
        for name in body.INPUT_FILES:
            yield SimpleNamespace(path=f"{path_in_repo}/{name}", size=4)

    def fetch(filename, local_dir, revision, **kwargs):
        assert revision == dataset.HDF5_REVISION
        path = local_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"data")
        return path

    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_tree", tree)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    snapshot.download(args)
    assert dataset.hdf5_selection(root, args)[0]["revision"] == dataset.HDF5_REVISION
    assert dataset.hdf5_selection(root, old) == original
    assert "revision" not in original[0]
