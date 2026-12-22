"""Exercise the shared launcher and unified recipe schemas without GPU libraries or network access."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest

from infra import artifacts, dataset, download
from infra.__main__ import main, parse
from infra.runner import Run, stage_module

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "options", [[], ["--format", "hdf5"], ["--format", "hdf5-light"], ["--format", "hdf5-lossless"]]
)
def test_all_recipes_conform_to_unified_schema_and_preview_cleanly(tmp_path, capsys, options):
    count = 0
    for body in dataset.FOLDERS:
        for model in ("pi05", "gr00t", "fastwam"):
            cmd = [body, model, "run", "--dry-run", "--smoke", "--output", str(tmp_path), *options]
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

            for stage in ("prepare", "train", "export", "infer"):
                assert callable(getattr(stage_module(cfg, stage), stage))
            parsed = parse(cmd)
            task = parsed.task[0]
            assert download.patterns(body, None, True) == [
                f"data/{dataset.FOLDERS[body]}/{parsed.reference}/*"
            ]
            main(cmd)
            preview = capsys.readouterr().out
            if body != "fr3_sharpa":
                assert f"--tasks {task}" in preview
                assert (
                    "shared.gripper.data" if parsed.format == "hdf5" else "shared.gripper.lerobot"
                ) in preview
            assert f"smoke/{body}/{model}" in preview
            assert "[eval]" not in preview and "[serve]" not in preview
            assert "upstream_deps/ruabench" not in preview
            assert (
                preview.index("[prepare]")
                < preview.index("[train]")
                < preview.index("[export]")
                < preview.index("[infer]")
            )
    assert count == 8
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "saved, default", [(None, "lerobot-v21"), ("lerobot-v21", "hdf5"), ("hdf5-light", "hdf5-lossless")]
)
def test_workspace_format_takes_precedence_over_environment(tmp_path, monkeypatch, saved, default):
    monkeypatch.setenv("RUA_DATA_FORMAT", default)
    flags = ["--output", str(tmp_path)]
    command = ["panda_gripper", "pi05", "prepare", "--data", str(tmp_path), *flags]
    run = Run(parse(command))
    assert run.format == default
    assert Run(parse([*command, "--format", saved or "hdf5"])).format == (saved or "hdf5")
    run.work.mkdir(parents=True)
    info = {"lerobot": str(run.lerobot), "tasks": ["C-TR-01"], "recipe": run.cfg}
    if saved:
        info["format"] = saved
    artifacts.write_json(run.work / "input.json", info)
    for args in (
        parse(["panda_gripper", "pi05", "train", *flags]),
        parse(["panda_gripper", "pi05", "export", *flags]),
        parse(flags, target="panda_gripper.pi05.infer"),
    ):
        job = Run(args)
        job.open_workspace(args)
        assert job.format == (saved or "hdf5")
    args = parse([*flags, "--format", default], target="panda_gripper.pi05.train")
    with pytest.raises(ValueError, match="Input format"):
        Run(args).open_workspace(args)


def test_scale_smoke_without_editing_the_source_recipe(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,3")
    monkeypatch.setattr(Run, "repo", lambda self, name: tmp_path / name)
    commands = []
    monkeypatch.setattr(Run, "exec", lambda self, cmd, **kw: commands.append(cmd))
    for body, model, batch_key in (
        ("panda_gripper", "pi05", "batch_size"),
        ("dual_arx5_gripper", "gr00t", "GLOBAL_BATCH_SIZE"),
        ("fr3_sharpa", "gr00t", "global_batch"),
        ("panda_gripper", "fastwam", "gpus_per_node"),
    ):
        args = parse([body, model, "train", "--smoke", "--smoke-gpus", "2", "--output", str(tmp_path)])
        run = Run(args)
        run.work.mkdir(parents=True)
        saved = {"lerobot": str(run.lerobot), "tasks": ["task"], "recipe": run.cfg}
        (run.work / "input.json").write_text(json.dumps(saved))
        run.execute(args)
        assert run.format == "hdf5"
        cmd = commands[-1]
        profile = Path(cmd[cmd.index("--recipe") + 1])
        assert profile == run.work / "train-recipe.json"
        scaled = json.loads(profile.read_text())
        assert scaled["smoke"][batch_key] == 2
        assert scaled["train"] == run.cfg["train"]
        assert json.loads((ROOT / body / model / "recipe.json").read_text()) == run.cfg
    with pytest.raises(SystemExit):
        parse(["panda_gripper", "pi05", "train", "--smoke", "--smoke-gpus", "4"])
    with pytest.raises(SystemExit):
        parse(["panda_gripper", "pi05", "train", "--smoke-gpus", "2"])


def test_run_never_reuses_an_old_checkpoint(tmp_path):
    root = tmp_path / "smoke/panda_gripper/pi05"
    root.mkdir(parents=True)
    marker = root / "trained.json"
    marker.write_text("{}")
    with pytest.raises(SystemExit, match="fresh"):
        main(["panda_gripper", "pi05", "run", "--smoke", "--data", str(tmp_path), "--output", str(tmp_path)])
    assert list(root.iterdir()) == [marker]


def test_original_hdf5_download_pins_the_release(tmp_path, monkeypatch):
    pinned = "9e2ee2ae2046d79d08cd3eb7724f62dfe2aee7cc"
    body = dataset.BODIES["panda_gripper"]
    folder = f"data/{body.FOLDER}/{body.SMOKE_EPISODE}"

    def tree(self, path_in_repo, revision, **kwargs):
        assert revision == pinned and path_in_repo == folder
        for name in body.INPUT_FILES:
            path = f"{folder}/{name}"
            lfs = SimpleNamespace(sha256=hashlib.sha256(path.encode()).hexdigest())
            yield SimpleNamespace(path=path, size=len(path), lfs=lfs)

    def fetch(filename, local_dir, revision, **kwargs):
        assert revision == pinned
        target = local_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(filename.encode())
        return target

    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_tree", tree)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    flags = ["--format", "hdf5", "--smoke", "--data", str(tmp_path / "data")]
    monkeypatch.setattr(sys, "argv", ["download", "panda_gripper", *flags])
    download.main()
    args = parse(["panda_gripper", "pi05", "prepare", *flags])
    root = Run(args).raw
    assert root == tmp_path / "data/single-arm-panda"
    (row,) = dataset.hdf5_selection(root, args)
    assert row["revision"] == pinned and set(row["sha256"]) == set(body.INPUT_FILES)

    manifest = tmp_path / "single-arm-panda.json"
    release = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**release, "revision": "main"}))
    (row,) = dataset.hdf5_selection(root, args)
    assert row["revision"] == "main"
    with pytest.raises(ValueError, match="fresh RUA_DATA"):
        download.fetch(tmp_path, "panda_gripper", [folder + "/*"])


def test_reject_mismatched_video_and_dataset_revision(tmp_path):
    args = parse(
        [
            "fr3_sharpa",
            "pi05",
            "prepare",
            "--format",
            "hdf5",
            "--smoke",
            "--data",
            str(tmp_path),
            "--output",
            str(tmp_path),
        ]
    )
    ctx = Run(args)
    ctx.work.mkdir(parents=True)
    folder = ctx.raw / "W-U08/warehouse/episode_000001_seed_000000"
    folder.mkdir(parents=True)
    earlier = ctx.raw / "W-U08/laboratory/episode_000001_seed_000042"
    earlier.mkdir(parents=True)
    (earlier / "trajectory.hdf5").touch()
    custom = parse(["fr3_sharpa", "pi05", "prepare", "--smoke", "--scene", "laboratory", "--dry-run"])
    assert custom.reference is None and custom.task == ["W-U08"]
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
    prepare = [
        *recipe,
        "prepare",
        "--format",
        "hdf5",
        *args,
        "--data",
        str(tmp_path),
        "--lerobot-dir",
        str(shared),
    ]
    calls = []
    monkeypatch.setattr(Run, "repo", lambda self, name: tmp_path / name)
    monkeypatch.setattr(Run, "exec", lambda self, cmd, **kw: calls.append(cmd))
    main([*prepare, "--data-only"])
    assert len(calls) == 1 and "shared.gripper.data" in calls[0] and str(shared) in calls[0]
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


@pytest.mark.parametrize(
    "options, expected",
    [([], "lerobot-v21"), (["--format", "hdf5"], "hdf5"), (["--format", "hdf5-light"], "hdf5-light")],
)
def test_replay_rejects_unverified_helper_and_passes_options(tmp_path, monkeypatch, options, expected):
    from infra import replay

    monkeypatch.chdir(tmp_path)
    recipe = Path("panda_gripper/pi05/recipe.json")
    recipe.parent.mkdir(parents=True)
    recipe.touch()
    helper = Path("ruabench/ckpt/prepare.py")
    helper.parent.mkdir(parents=True)
    helper.write_text("raise SystemExit(7)")
    args = ["panda_gripper/pi05", "--weights-only", "--local"]
    with pytest.raises(SystemExit) as stopped:
        replay.main(args)
    assert stopped.value.code == 2

    helper.write_text(
        f"import os, sys\nassert sys.argv[1:] == {args!r}\nassert os.environ['RUA_DATA_FORMAT'] == {expected!r}"
    )
    monkeypatch.setattr(replay, "HELPER_SHA256", replay.hashlib.sha256(helper.read_bytes()).hexdigest())
    with pytest.raises(SystemExit) as completed:
        replay.main([*args, *options])
    assert completed.value.code == 0
