"""CPU checks for the FastWAM training and export boundaries."""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from infra import artifacts
from panda_gripper.fastwam import infer as panda
from shared.gripper import data, fastwam, fastwam_prepare


@pytest.fixture(autouse=True)
def adapter(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/prepare_example.py").touch()


def recipe(robot):
    return json.loads((Path(__file__).resolve().parents[1] / robot / "fastwam/recipe.json").read_text())


def test_statistics_exclude_the_holdout_for_each_task(tmp_path):
    tasks = ["C-TR-01", "C-TR-02"]
    rows = [({"task_id": task, "episode_index": i}, None) for task in tasks for i in range(2)]
    config = SimpleNamespace(
        pretrained_norm_stats=tmp_path / "dataset_stats.json", val_set_proportion=0.5, num_frames=33
    )

    def split(indices):
        datasets = [
            SimpleNamespace(root=tmp_path / task, episodes=[i], meta=SimpleNamespace(episodes=[0, 1]))
            for task, i in zip(tasks, indices, strict=True)
        ]
        return SimpleNamespace(multi_dataset=SimpleNamespace(_datasets=datasets))

    train = split([1, 0])
    selected = fastwam_prepare.training_rows(rows, train, split([0, 1]), config)
    assert selected == [rows[1], rows[2]]
    with pytest.raises(ValueError, match="Invalid FastWAM episode split"):
        fastwam_prepare.training_rows(rows, train, split([0, 0]), config)


@pytest.mark.parametrize("robot,task", [("panda_gripper", "C-TR-01"), ("dual_arx5_gripper", "B-COFFEE-01")])
def test_fastwam_profiles(tmp_path, monkeypatch, robot, task):
    job = SimpleNamespace(
        cfg=recipe(robot),
        smoke=True,
        tasks=[task],
        lerobot=tmp_path / "task data",
        work=tmp_path,
        rlinf=tmp_path,
        repo=tmp_path,
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,4")
    monkeypatch.delenv("FASTWAM_GPUS", raising=False)
    arm = import_module(f"{robot}.fastwam.train").train.keywords["arm"]
    command, env = fastwam.train_args(job, tmp_path / "backbone.pt", arm)
    prefix = "SINGLE" if robot == "panda_gripper" else "DUAL"
    assert env[f"EXAMPLE_{prefix}_DATA_ROOT"] == str(job.lerobot)
    assert command[4] == "example_" + job.cfg["training_config"]
    assert command[2].endswith("/train_vla_sft.py")
    assert f"runner.save_interval={job.cfg['smoke']['steps']}" in command
    assert "actor.global_batch_size=2" in command
    assert 'cluster.component_placement.actor="2,4"' in command
    assert "+actor.fsdp_config.wrap_policy.module_classes_to_wrap=[Linear]" in command
    assert "data.train_data_paths=" + json.dumps([str(job.lerobot / task)], ensure_ascii=False) in command
    job.smoke = False
    job.cfg["train"].update(nodes=2, max_epochs=4, learning_rate=0.0002)
    full, _ = fastwam.train_args(job, tmp_path / "backbone.pt", arm)
    assert {"cluster.num_nodes=2", "runner.max_epochs=4", "actor.optim.lr=0.0002"} <= set(full)
    assert not any(arg.startswith(("runner.max_steps=", "cluster.component_placement.")) for arg in full)
    assert not any("wrap_policy" in arg for arg in full)


@pytest.mark.parametrize("video", [False, True])
def test_match_the_exported_checkpoint_to_its_dcp(tmp_path, monkeypatch, video):
    step = tmp_path / "global_step_3"
    dcp = step / "actor/dcp_checkpoint"
    dcp.mkdir(parents=True)
    (dcp / ".metadata").touch()
    with pytest.raises(FileNotFoundError, match="shards"):
        fastwam.dcp_directory(step)
    (dcp / "__0_0.distcp").touch()
    job = SimpleNamespace(
        cfg=recipe("panda_gripper"),
        work=tmp_path,
        lerobot=tmp_path,
        smoke=True,
        checkpoint=step,
        stage="export",
        repo=tmp_path,
    )
    origin = {
        "task_id": "C-TR-01",
        "episode_index": 0,
        "training_instruction": "Pick parcel 1.",
    }
    monkeypatch.setattr(
        data,
        "episodes",
        lambda job: iter([(origin, tmp_path / "frame.parquet")]),
    )

    if video:
        origin["videos"] = {"image": "front.mp4", "wrist_image": "wrist.mp4"}
        obs = {
            "main_rgb": np.zeros((480, 640, 3), dtype=np.uint8),
            "wrist_rgb": np.ones((480, 640, 3), dtype=np.uint8),
            "state": np.arange(8, dtype=np.float32),
            "prompt": origin["training_instruction"],
        }
        monkeypatch.setattr(data, "observation", lambda job, episode: obs)

    def verify(args):
        if video:
            assert "--episode" not in args
            with np.load(args[args.index("--observation") + 1]) as sample:
                assert sample["instruction"].item() == "Pick parcel 1."
                np.testing.assert_array_equal(sample["state"], obs["state"])
                np.testing.assert_array_equal(sample["image"], obs["main_rgb"])
                np.testing.assert_array_equal(sample["wrist_image"], obs["wrist_rgb"])
        else:
            assert args[args.index("--episode") + 1] == str(tmp_path / "frame.parquet")
        assert args[args.index("--dcp") + 1] == str(dcp)
        assert args[args.index("--seed") + 1] == "73"
        assert args[args.index("--denoise-steps") + 1] == str(job.cfg["inference"]["denoise_steps"])
        np.save(args[args.index("--output") + 1], np.ones((32, 8)))

    stub = SimpleNamespace(export_checkpoint=lambda source, dest: dest.write_bytes(b"test"), main=verify)
    monkeypatch.setitem(sys.modules, "example_infer", stub)
    monkeypatch.setenv("FASTWAM_INFERENCE_SEED", "73")
    monkeypatch.setattr(fastwam, "_environment", lambda job: None)
    panda.export(job)
    job.stage, job.checkpoint = "infer", None
    exported = artifacts.checkpoint(job)
    panda.infer(job)
    result = json.loads((tmp_path / "inference.json").read_text())
    assert result["checkpoint"] == str(exported) and result["inference_seed"] == 73
    assert result["exported_weights_match_dcp"] and result["shape"] == [32, 8]
