"""Exercise the shared launcher and unified recipe schemas without GPU libraries or network access."""

import json
from pathlib import Path

import pytest

from rua_policy import artifacts
from rua_policy.__main__ import Run, main, parse
from rua_policy.dataset import FOLDERS
from rua_policy.download import patterns

ROOT = Path(__file__).resolve().parents[1]


def test_all_recipes_conform_to_unified_schema_and_preview_cleanly(tmp_path, capsys):
    count = 0
    for body in FOLDERS:
        for model in ("pi05", "gr00t", "fastwam"):
            cmd = [body, model, "run", "--dry-run", "--smoke", "--output", str(tmp_path)]
            if body == "fr3_sharpa" and model == "fastwam":
                with pytest.raises(SystemExit):
                    parse(cmd)
                continue
            count += 1
            cfg = json.loads((ROOT / body / model / "recipe.json").read_text())
            assert cfg["embodiment"] == body and cfg["model"] == model
            assert cfg["control_hz"] == 20 and cfg["action_dim"] > 0 and cfg["horizon"] > 0
            assert isinstance(cfg["cameras"], dict) and cfg["cameras"]
            assert isinstance(cfg["train"], dict) and cfg["train"]
            assert isinstance(cfg["smoke"], dict) and cfg["smoke"]
            inf = cfg["inference"]
            assert inf["action_horizon"] == cfg["horizon"]
            assert 0 < inf["execute_steps"] <= cfg["horizon"]
            assert inf["checkpoint_layout"] and inf["ruabench_policy"]

            task = patterns(body, None, True)[0].split("/")[2]
            assert parse(cmd).task == [task]
            main(cmd)
            preview = capsys.readouterr().out
            if body != "fr3_sharpa":
                assert f"--tasks {task}" in preview
            assert f"smoke/{body}/{model}" in preview
            assert "[eval]" not in preview and "[serve]" not in preview
            assert "third_party/ruabench" not in preview
            assert (
                preview.index("[prepare]")
                < preview.index("[train]")
                < preview.index("[export]")
                < preview.index("[infer]")
            )
    assert count == 8
    assert not list(tmp_path.iterdir())


def test_run_never_reuses_an_old_checkpoint(tmp_path):
    root = tmp_path / "smoke/panda_gripper/pi05"
    root.mkdir(parents=True)
    marker = root / "trained.json"
    marker.write_text("{}")
    with pytest.raises(SystemExit, match="fresh"):
        main(["panda_gripper", "pi05", "run", "--smoke", "--data", str(tmp_path), "--output", str(tmp_path)])
    assert list(root.iterdir()) == [marker]


def test_reject_mismatched_video_and_dataset_revision(tmp_path):
    import hashlib

    from rua_policy import dataset

    args = parse(
        ["fr3_sharpa", "pi05", "prepare", "--smoke", "--data", str(tmp_path), "--output", str(tmp_path)]
    )
    ctx = Run(args)
    ctx.work.mkdir(parents=True)
    folder = ctx.raw / "W-U08/warehouse/episode_000001_seed_000000"
    folder.mkdir(parents=True)
    files = {}
    for name in ["trajectory.hdf5", "external.mp4", "wrist.mp4"]:
        f = folder / name
        f.write_bytes(name.encode())
        files[f.relative_to(tmp_path).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    path = tmp_path / "single-arm-sharpa.json"
    release = {"files": files, "dataset": dataset.DATASET, "revision": dataset.REVISION}
    path.write_text(json.dumps(release))
    assert dataset.prepare_selection(ctx, args) == ("W-U08",)
    (folder / "wrist.mp4").write_bytes(b"other.mp4")
    with pytest.raises(ValueError, match="wrist.mp4"):
        dataset.prepare_selection(ctx, args)
    path.write_text(json.dumps({**release, "revision": "wrong"}))
    with pytest.raises(ValueError, match="revision|describe"):
        dataset.prepare_selection(ctx, args)


def test_inference_only_gripper_cache_and_checkpoint(tmp_path, monkeypatch):
    shared = tmp_path / "lerobot"
    raw = tmp_path / "data/single-arm-panda/C-TR-01/warehouse/episode_000001_seed_000000"
    raw.mkdir(parents=True)
    (raw / "trajectory.hdf5").touch()
    args = ["--smoke", "--output", str(tmp_path / "output")]
    recipe = ["panda_gripper", "fastwam"]
    prepare = [*recipe, "prepare", *args, "--data", str(tmp_path), "--lerobot-dir", str(shared)]
    calls = []
    monkeypatch.setattr(Run, "repo", lambda self, name: tmp_path / name)
    monkeypatch.setattr(Run, "exec", lambda self, cmd, **kw: calls.append(cmd))
    main([*prepare, "--data-only"])
    assert len(calls) == 1 and "rua_policy.gripper_data" in calls[0] and str(shared) in calls[0]
    with pytest.raises(SystemExit, match="without --data-only"):
        main([*recipe, "train", *args])

    blob = tmp_path / "blob"
    blob.touch()
    checkpoint = tmp_path / "model.pt"
    checkpoint.symlink_to(blob)
    infer = [*recipe, "infer", *args, "--checkpoint", str(checkpoint)]
    main(infer)
    assert str(shared) in calls[-1] and "C-TR-01" in calls[-1]
    assert artifacts.checkpoint(Run(parse(infer))) == checkpoint
    with pytest.raises(SystemExit, match="LeRobot"):
        main([*infer, "--lerobot-dir", str(tmp_path / "other")])
    with pytest.raises(SystemExit):
        parse([*recipe, "run", *args, "--data-only", "--dry-run"])
    with pytest.raises(SystemExit):
        parse(["fr3_sharpa", "pi05", "prepare", "--lerobot-dir", str(shared), "--dry-run"])
