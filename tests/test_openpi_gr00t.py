"""CPU tests of the gripper data boundary and native checkpoint hand-off."""

import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from rua_policy import artifacts
from shared.gripper import data, gr00t, openpi

ROOT = Path(__file__).resolve().parents[1]


def test_dual_arm_joint_order_and_instruction(tmp_path):
    folder = tmp_path / "B-U01"
    meta = folder / "meta"
    meta.mkdir(parents=True)
    names = [f"joint{i}" for i in range(1, 7)] + ["finger_gap_m"]
    joint_order = [f"{arm}/{key}" for arm in ("left", "right") for key in names]
    features = {"dtype": "float32", "shape": [14], "names": joint_order}
    info = {
        "robot_type": "arx5_dual",
        "fps": 20,
        "codebase_version": "v2.1",
        "total_episodes": 1,
        "total_frames": 50,
        "chunks_size": 1000,
        "data_path": "episode_{episode_index}.parquet",
        "features": {"state": features, "actions": features},
    }
    origin = {
        "episode_index": 0,
        "task_index": 0,
        "task_id": folder.name,
        "frames": 50,
        "training_instruction": "Lift the tray.",
    }
    artifacts.write_json(meta / "info.json", info)
    (folder / "episode_sources.jsonl").write_text(json.dumps(origin))
    (meta / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "tasks": ["Lift the tray."], "length": 50})
    )
    (meta / "tasks.jsonl").write_text(json.dumps({"task": "Lift the tray.", "task_index": 0}))
    job = SimpleNamespace(cfg={"embodiment": "dual_arx5_gripper"}, tasks=[folder.name], lerobot=tmp_path)
    assert list(data.episodes(job)) == [(origin, folder / "episode_0.parquet")]
    (meta / "tasks.jsonl").write_text(json.dumps({"task": "__PENDING__", "task_index": 0}))
    with pytest.raises(ValueError, match="instruction"):
        list(data.episodes(job))
    features["names"] = joint_order[7:] + joint_order[:7]
    artifacts.write_json(meta / "info.json", info)
    with pytest.raises(ValueError, match="joint order"):
        list(data.episodes(job))


def test_openpi_exports_the_recorded_step_and_requires_matching_stats(tmp_path):
    cfg = json.loads((ROOT / "panda_gripper/pi05/recipe.json").read_text())
    job = SimpleNamespace(cfg=cfg, stage="export", smoke=True, checkpoint=None, work=tmp_path)
    step = tmp_path / "1"
    (step / "params").mkdir(parents=True)
    artifacts.trained(job, step, 2)
    (tmp_path / "9999").mkdir()
    with pytest.raises(ValueError, match="norm_stats"):
        openpi.export(job)
    stats = step / "assets" / cfg["asset_id"]
    stats.mkdir(parents=True)
    values = {key: [1.0] * 8 for key in ("mean", "std", "q01", "q99")}
    artifacts.write_json(stats / "norm_stats.json", {"norm_stats": {"state": values, "actions": values}})
    (step / "params/_METADATA").write_text("{}")
    (step / "params/manifest.ocdbt").write_bytes(b"manifest")
    with pytest.raises(ValueError, match="Incomplete Orbax"):
        openpi.export(job)
    data = step / "params/ocdbt.process_0/d"
    data.mkdir(parents=True)
    (data / "shard").write_bytes(b"test")
    openpi.export(job)
    job.stage = "infer"
    assert artifacts.checkpoint(job) == step
    job.smoke = False
    with pytest.raises(ValueError, match="mismatch"):
        artifacts.checkpoint(job)


def test_openpi_multi_host_launch_matches_recipe(monkeypatch):
    cfg = json.loads((ROOT / "panda_gripper/pi05/recipe.json").read_text())
    job = SimpleNamespace(cfg=cfg, smoke=False)
    monkeypatch.delenv("OPENPI_JAX_COORDINATOR", raising=False)
    with pytest.raises(ValueError, match="COORDINATOR"):
        openpi.training_rank(job)
    monkeypatch.setenv("OPENPI_JAX_COORDINATOR", "host:29626")
    monkeypatch.setenv("OPENPI_JAX_PROCESS_COUNT", "4")
    monkeypatch.setenv("OPENPI_JAX_PROCESS_ID", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="visible GPUs"):
        openpi.training_rank(job)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    assert openpi.training_rank(job) == 2


def test_gr00t_training_uses_min_max_without_changing_source(tmp_path):
    source = tmp_path / "nvidia"
    source.mkdir()
    config = {"processor_kwargs": {"use_percentiles": True, "use_relative_action": True}}
    artifacts.write_json(source / "processor_config.json", config)
    for name in ("config.json", "statistics.json", "embodiment_id.json", "model.safetensors"):
        (source / name).write_bytes(b"test")
    model = gr00t.training_model(source, tmp_path)
    assert json.loads((source / "processor_config.json").read_text()) == config
    assert (model / "model.safetensors").samefile(source / "model.safetensors")
    config["processor_kwargs"]["use_percentiles"] = False
    assert json.loads((model / "processor_config.json").read_text()) == config
    assert gr00t.training_model(model, tmp_path) == model


@pytest.mark.parametrize("embodiment,dim", [("panda_gripper", 8), ("dual_arx5_gripper", 14)])
def test_native_openpi_and_gr00t_infer_payloads(tmp_path, monkeypatch, embodiment, dim):
    import sys

    import numpy as np

    pi_cfg = json.loads((ROOT / embodiment / "pi05/recipe.json").read_text())
    gr_cfg = json.loads((ROOT / embodiment / "gr00t/recipe.json").read_text())

    panda = embodiment == "panda_gripper"
    views = ["main_rgb", "wrist_rgb"] if panda else ["main_rgb", "left_wrist_rgb", "right_wrist_rgb"]
    obs = {
        "episode_id": "T/0",
        "state": np.arange(dim, dtype=np.float32),
        "prompt": "Move the object.",
        **{view: np.full((480, 640, 3), i, dtype=np.uint8) for i, view in enumerate(views)},
    }
    monkeypatch.setattr(data, "observation", lambda job: obs)

    class StubPiPolicy:
        def infer(self, payload):
            assert payload["prompt"] == obs["prompt"]
            if panda:
                np.testing.assert_array_equal(payload["observation/state"], obs["state"])
                np.testing.assert_array_equal(payload["observation/image"], obs["main_rgb"])
                np.testing.assert_array_equal(payload["observation/wrist_image"], obs["wrist_rgb"])
            else:
                np.testing.assert_array_equal(payload["state"], obs["state"])
                for view, name in zip(views, ["cam_high", "cam_left_wrist", "cam_right_wrist"], strict=True):
                    np.testing.assert_array_equal(payload["images"][name], np.moveaxis(obs[view], -1, 0))
            return {"actions": np.tile(obs["state"], (50, 1))}

    monkeypatch.setitem(
        sys.modules,
        "openpi.policies.policy_config",
        SimpleNamespace(create_trained_policy=lambda cfg, path: StubPiPolicy()),
    )
    monkeypatch.setitem(sys.modules, "openpi.training.config", SimpleNamespace(get_config=lambda name: name))
    pi_job = SimpleNamespace(cfg=pi_cfg, smoke=True, work=tmp_path)
    monkeypatch.setattr(openpi, "checkpoint_files", lambda job: (tmp_path, None, None))
    import_module(f"{embodiment}.pi05.infer").infer(pi_job)
    pi_out = json.loads((tmp_path / "inference.json").read_text())
    np.testing.assert_array_equal(pi_out["actions"], np.tile(obs["state"], (50, 1)))

    class StubGrPolicy:
        processor = SimpleNamespace(use_relative_action=True, use_percentiles=False)

        def get_action(self, inputs):
            assert inputs["language"] == {"annotation.human.task_description": [[obs["prompt"]]]}
            names = ["front", "wrist"] if panda else ["front", "left_wrist", "right_wrist"]
            for view, name in zip(views, names, strict=True):
                np.testing.assert_array_equal(inputs["video"][name], obs[view][None, None])
            slices = (
                {"arm": (0, 7), "gripper": (7, 8)}
                if panda
                else {
                    "left_arm": (0, 6),
                    "left_gripper": (6, 7),
                    "right_arm": (7, 13),
                    "right_gripper": (13, 14),
                }
            )
            decoded = {}
            for name, (start, stop) in slices.items():
                values = obs["state"][None, None, start:stop]
                np.testing.assert_array_equal(inputs["state"][name], values)
                decoded[name] = np.repeat(values, 16, axis=1)
            return decoded, None

    monkeypatch.delenv("GR00T_COSMOS_ROOT", raising=False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=lambda seed: None))
    monkeypatch.setitem(
        sys.modules,
        "gr00t.policy.gr00t_policy",
        SimpleNamespace(Gr00tPolicy=lambda tag, p, device, strict: StubGrPolicy()),
    )
    gr_job = SimpleNamespace(cfg=gr_cfg, smoke=True, work=tmp_path)
    monkeypatch.setattr(gr00t, "checkpoint_files", lambda job: (tmp_path, []))
    import_module(f"{embodiment}.gr00t.infer").infer(gr_job)
    gr_out = json.loads((tmp_path / "inference.json").read_text())
    np.testing.assert_array_equal(gr_out["actions"], np.tile(obs["state"], (16, 1)))
