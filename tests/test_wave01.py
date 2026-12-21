"""Exercise the local Wave01 data boundary and SDK layout without loading weights."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import pytest

from fr3_sharpa import data
from fr3_sharpa.gr00t import infer as gr00t_infer
from fr3_sharpa.pi05 import infer as pi_infer
from fr3_sharpa.pi05 import train as pi_train


@pytest.fixture
def sample(tmp_path):
    joints = [f"joint{i}" for i in range(29)]
    dex = tmp_path / "dex"
    (dex / "wave_cuda").mkdir(parents=True)
    (dex / "wave_cuda/joints.json").write_text(json.dumps(joints))
    raw = tmp_path / "raw"
    rel = Path("BOOK-EXTRACT-01/laboratory/episode_000001_seed_000068")
    ep = raw / rel
    ep.mkdir(parents=True)
    record = {
        "path": str(rel),
        "task": rel.parts[0],
        "scene": rel.parts[1],
        "episode": "000001",
        "seed": "000068",
    }
    with h5py.File(ep / "trajectory.hdf5", "w") as f:
        f.attrs.update(
            task_id=record["task"],
            scene=record["scene"],
            seed=68,
            outcome="success",
            embodiment="single_arm_fr3_sharpa_dexhand",
            joint_layout="SharpaDex-v1.0",
            state_semantics="absolute 65D SharpaDex joint positions in rad",
            action_semantics="applied 65D joint position setpoints in rad for sampled physics tick",
            num_frames=25,
            fps=20,
            joint_slices=json.dumps({"right_arm": [29, 36], "right_hand": [36, 58]}),
            active_joint_names=json.dumps(joints),
            instruction="Pick up the book.",
        )
        f["timestamp"] = np.arange(25) / 20
        f["done"] = np.arange(25) == 24
        for i, key in enumerate(("observations/qpos", "action")):
            f[key] = np.tile(np.arange(65) + i, (25, 1)).astype("float32")
            f[key + "_valid"] = np.tile(np.isin(np.arange(65), np.arange(29, 58)), (25, 1))
    entries = tmp_path / "episodes.jsonl"
    entries.write_text(json.dumps(record))
    return dex, raw, rel, record, entries


def test_adapter_requires_a_unique_package(tmp_path):
    for name in ("one_cuda", "two_cuda"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "joints.json").touch()
    with pytest.raises(ValueError, match="exactly one"):
        data.cuda_package(tmp_path)


def test_selection_and_joint_order(sample, tmp_path):
    dex, raw, rel, _, entries = sample
    ep = raw / rel
    for view in ("external", "wrist"):
        video = cv2.VideoWriter(str(ep / f"{view}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (32, 24))
        for i in range(25):
            video.write(np.full((24, 32, 3), i, dtype=np.uint8))
        video.release()
    stage = tmp_path / "stage"
    data.prepare(raw, entries, dex, stage, cache_joints=True)
    release = stage / "assets/datasets/RUABench-Dexhand-clean"
    assert json.loads((release / "manifest.json").read_text())["by_task"] == {"BOOK-EXTRACT-01": 1}
    assert (release / "dataset" / rel / "videos/external.mp4").samefile(ep / "external.mp4")
    with h5py.File(release / "dataset" / rel / "trajectory.hdf5") as view:
        assert isinstance(view.get("observation.state", getlink=True), h5py.ExternalLink)
        np.testing.assert_array_equal(view["frame_index"][:], np.arange(25))
        np.testing.assert_array_equal(view["observation.state"][0, 29:58], np.arange(29, 58))
    with np.load(stage / "cache/000000/joints.npz") as arrays, np.load(stage / "sample.npz") as obs:
        assert str(obs["prompt"]) == "Pick up the book."
        assert int(obs["seed"]) == 68
        np.testing.assert_array_equal(obs["state"], np.arange(29, 58))
        np.testing.assert_array_equal(arrays["action"][0], np.arange(30, 59))


@pytest.mark.parametrize("fmt", ["hdf5-light", "hdf5-lossless"])
def test_short_terminal_interval_keeps_the_last_frame(sample, tmp_path, fmt):
    dex, raw, rel, record, _ = sample
    ep = raw / rel
    joints = json.loads((dex / "wave_cuda/joints.json").read_text())
    with h5py.File(ep / "trajectory.hdf5", "r+") as f:
        f.attrs["camera_names"] = '["agentview", "wrist"]'
        f["timestamp"][-1] = f["timestamp"][-2] + 0.01
    with pytest.raises(ValueError, match="timestamps"):
        data.read_episode(ep, record, joints, tmp_path)
    selected = {**record, "format": fmt}
    data.read_episode(ep, selected, joints, tmp_path)
    with h5py.File(tmp_path / "trajectory.hdf5") as view:
        np.testing.assert_array_equal(view["frame_index"][:], np.arange(25))
    for index, value in [(10, 0.49), (-1, 1.15), (-1, 1.21)]:
        with h5py.File(ep / "trajectory.hdf5", "r+") as f:
            f["timestamp"][10] = 0.5
            f["timestamp"][index] = value
        with pytest.raises(ValueError, match="timestamps"):
            data.read_episode(ep, selected, joints, tmp_path)


def test_reject_bad_episode(sample, tmp_path):
    dex, raw, rel, record, _ = sample
    ep = raw / rel
    args = ep, record, json.loads((dex / "wave_cuda/joints.json").read_text()), tmp_path
    path = ep / "trajectory.hdf5"
    with h5py.File(path, "r+") as f:
        f.attrs["outcome"] = "failure"
    with pytest.raises(ValueError, match="successful"):
        data.read_episode(*args)
    with h5py.File(path, "r+") as f:
        f.attrs["outcome"] = "success"
        f.attrs["instruction"] = ""
    with pytest.raises(ValueError, match="instruction"):
        data.read_episode(*args)
    with h5py.File(path, "r+") as f:
        f.attrs["instruction"] = "Pick up the book."
        f["action_valid"][2, 30] = False
    with pytest.raises(ValueError, match="action"):
        data.read_episode(*args)


@pytest.mark.parametrize("model", ["pi05", "gr00t"])
def test_publish_sdk_layout(model, tmp_path, monkeypatch):
    source = tmp_path / "training" / "step2"
    source.mkdir(parents=True)
    dex = tmp_path / "dex"
    for subpath in (
        "wave_cuda/joints.json",
        "wave_cuda/data.py",
        "wave_cuda/infer.py",
        "gr00t_book/infer.py",
        "gr00t_book/wave01_config.py",
    ):
        (dex / subpath).parent.mkdir(exist_ok=True, parents=True)
        (dex / subpath).touch()
    # A self-contained release takes precedence over training environment paths.
    monkeypatch.setenv("RUA_WAVE_PI05_BASE", str(tmp_path / "missing"))
    monkeypatch.setenv("RUA_WAVE_COSMOS", str(tmp_path / "missing"))
    (source / "paligemma_tokenizer.model").touch()
    (source / "nvidia/Cosmos-Reason2-2B").mkdir(parents=True)
    for name in (
        "model.safetensors",
        "contract.json",
        "config.json",
        "processor_config.json",
        "statistics.json",
        "embodiment_id.json",
    ):
        (source / name).write_text("{}")
    cfg = {"model": model, "embodiment": "fr3_sharpa"}
    job = SimpleNamespace(
        dex=dex,
        checkpoint=source,
        work=tmp_path,
        smoke=True,
        cfg=cfg,
        dexjoco=dex,
        rlinf=dex,
        gr00t=dex,
    )
    adapter = pi_infer if model == "pi05" else gr00t_infer
    adapter.export(job)
    sdk = Path(json.loads((tmp_path / "export.json").read_text())["checkpoint"])
    assert (sdk / "model.safetensors").samefile(source / "model.safetensors")
    for name in ("infer.py", "joints.json"):
        assert (sdk / ("wave_cuda" if model == "pi05" else "") / name).is_file()
    if model == "pi05":
        assert (sdk / "validation/base/paligemma_tokenizer.model").samefile(
            source / "paligemma_tokenizer.model"
        )
    else:
        assert (sdk / "nvidia/Cosmos-Reason2-2B").samefile(source / "nvidia/Cosmos-Reason2-2B")


def test_pi05_warm_start_is_explicit_and_smoke_only(sample, tmp_path, monkeypatch):
    dex, *_ = sample
    package = dex / "wave_cuda"
    schema = "wave_fr3_wave_absolute_joint_v1"
    adapter = f"SCHEMA = {schema!r}".encode()
    (package / "data.py").write_bytes(adapter)
    for file in ("train.py", "masked_view.py"):
        (package / file).touch()
    base = tmp_path / "sft"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    (base / "paligemma_tokenizer.model").write_bytes(b"tokenizer")
    contract = {
        "schema": schema,
        "adapter_sha256": hashlib.sha256(adapter).hexdigest(),
        "joints": json.loads((package / "joints.json").read_text()),
        "checkpoint_sha256": hashlib.sha256(b"weights").hexdigest(),
        "tokenizer_sha256": hashlib.sha256(b"tokenizer").hexdigest(),
        "training_steps": 12000,
    }
    (base / "contract.json").write_text(json.dumps(contract))
    monkeypatch.setenv("RUA_WAVE_PI05_BASE", str(base))
    monkeypatch.setenv("RUA_WAVE_PI05_WARM_START", "1")
    monkeypatch.setenv("NODE_RANK", "0")
    job = SimpleNamespace(dex=dex, dexjoco=dex, rlinf=dex, work=tmp_path, smoke=False)
    with pytest.raises(ValueError, match="--smoke"):
        pi_train.initialize(job, tmp_path)
    job.smoke = True
    root = tmp_path / "smoke"
    root.mkdir()
    pi_train.initialize(job, root)
    assert (root / "validation/base/weights.sha256").read_text() == contract["checkpoint_sha256"]
    assert json.loads((tmp_path / "initialization.json").read_text())["source"] == str(base.resolve())


def test_wave01_launch_checks_before_loading_weights(tmp_path, monkeypatch):
    cfg = json.loads((Path(__file__).resolve().parents[1] / "fr3_sharpa/pi05/recipe.json").read_text())
    job = SimpleNamespace(cfg=cfg, work=tmp_path, smoke=False, episodes=tmp_path / "episodes.jsonl")
    job.episodes.touch()
    prepared = tmp_path / "prepared.json"
    prepared.write_text(json.dumps(data.selection(job)))
    monkeypatch.setenv("NNODES", "4")
    monkeypatch.delenv("NODE_RANK", raising=False)
    with pytest.raises(ValueError, match="NODE_RANK"):
        pi_train.train(job)
    monkeypatch.setenv("NNODES", "1")
    monkeypatch.setenv("RUA_WAVE_GPUS_PER_NODE", "2")
    monkeypatch.setenv("RUA_WAVE_MICROBATCH", "3")
    with pytest.raises(ValueError, match="microbatch"):
        pi_train.train(job)
    job.smoke = True
    prepared.write_text(json.dumps(data.selection(job)))
    with pytest.raises(ValueError, match="global_batch=1"):
        pi_train.train(job)


@pytest.mark.parametrize("model", ["pi05", "gr00t"])
def test_wave01_native_infer_from_exported_sdk(tmp_path, monkeypatch, model):
    import sys

    cfg = json.loads((Path(__file__).resolve().parents[1] / "fr3_sharpa" / model / "recipe.json").read_text())
    sdk = tmp_path / "sdk"
    (sdk / "wave_cuda").mkdir(parents=True)
    (sdk / "DexJoCo-X").mkdir()
    (sdk / "Isaac-GR00T").mkdir()
    joints = [f"j{i}" for i in range(29)]
    (sdk / ("wave_cuda/joints.json" if model == "pi05" else "joints.json")).write_text(json.dumps(joints))

    data_dir = tmp_path / "work/data"
    data_dir.mkdir(parents=True)
    # Save native joints in reversed order to verify joint-name alignment during infer.
    np.savez(
        data_dir / "sample.npz",
        state=np.arange(29, dtype=np.float32)[::-1],
        external=np.zeros((24, 32, 3), dtype=np.uint8),
        wrist=np.zeros((24, 32, 3), dtype=np.uint8),
        prompt="Grasp the cup.",
        path="W-U08/warehouse/episode_000001_seed_000068",
        seed=68,
        joints=joints[::-1],
    )

    seen = {}
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(manual_seed=lambda s: seen.update(torch_seed=s))
    )
    monkeypatch.setattr(np.random, "seed", lambda s: seen.update(numpy_seed=s))

    class StubWaveModel:
        def __init__(self, checkpoint):
            seen["checkpoint"] = Path(checkpoint)

        def predict(self, state, external, wrist, prompt):
            seen["state"] = state
            seen["prompt"] = prompt
            return np.ones((25, 29), dtype=np.float32)

    if model == "pi05":
        monkeypatch.setitem(sys.modules, "wave_cuda", SimpleNamespace())
        monkeypatch.setitem(sys.modules, "wave_cuda.infer", SimpleNamespace(JointPolicy=StubWaveModel))
    else:
        monkeypatch.setitem(sys.modules, "infer", SimpleNamespace(WavePolicy=StubWaveModel))

    job = SimpleNamespace(
        cfg=cfg,
        work=tmp_path / "work",
        checkpoint=sdk,
        smoke=True,
        stage="infer",
    )
    adapter = pi_infer if model == "pi05" else gr00t_infer
    adapter.infer(job)
    out = json.loads((job.work / "inference.json").read_text())
    assert out["shape"] == [25, 29] and out["execute_steps"] == 8
    assert seen["torch_seed"] == seen["numpy_seed"] == out["inference_seed"] == 68
    np.testing.assert_array_equal(seen["state"], np.arange(29, dtype=np.float32))
    assert seen["prompt"] == "Grasp the cup."
