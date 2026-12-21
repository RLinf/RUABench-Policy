"""A full download must be intentional and readable at the specified root."""

import sys

import pytest

from infra import download
from infra.dataset import FOLDERS


def test_full_download_requires_explicit_scope_and_snapshot_path(tmp_path, monkeypatch):
    monkeypatch.setenv("RUA_DATA", str(tmp_path))
    calls = []
    monkeypatch.setattr(download, "fetch", lambda *args: calls.append(args))
    body = "panda_gripper"
    folder = FOLDERS[body]
    for flags in (["--a"], ["--all", "--smoke"], ["--all", "--data", str(tmp_path / folder)]):
        monkeypatch.setattr(sys, "argv", ["download", body, *flags])
        with pytest.raises(SystemExit):
            download.main()
    monkeypatch.setattr(
        sys,
        "argv",
        ["download", body, "--format", "hdf5", "--all", "--data", str(tmp_path / "data" / folder)],
    )
    download.main()
    assert calls == [(tmp_path.resolve(), body, [f"data/{folder}/*"])]
