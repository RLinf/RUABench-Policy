"""Exercise both external-video releases without downloading recordings or model weights."""

import json
import sys
from types import SimpleNamespace

import av
import h5py
import huggingface_hub
import numpy as np
import pyarrow.parquet as pq
import pytest

from infra import dataset, download, lerobot, snapshot
from infra.__main__ import main, parse
from infra.runner import Run
from shared.gripper import data, hdf5_video


def write_video(path, lossless, value, frames=4):
    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264rgb" if lossless else "libx264", rate=20)
        video.width, video.height = 640, 480
        video.pix_fmt = "rgb24" if lossless else "yuv420p"
        video.options = {"crf": "0" if lossless else "20", "preset": "ultrafast"}
        for i in range(frames):
            rgb = np.full((480, 640, 3), value + i, dtype=np.uint8)
            out.mux(video.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        out.mux(video.encode())


def recording(root, body, rel):
    folder = root / rel
    folder.mkdir(parents=True)
    task, scene, episode = rel.split("/")
    joints = body.JOINTS
    with h5py.File(folder / "trajectory.hdf5", "w") as f:
        if body.ROBOT == "arx5_dual":
            joints = joints[7:] + joints[:7]
            f.attrs["arm_names"] = '["right","left"]'
        f.attrs.update(
            embodiment=body.EMBODIMENT,
            task_id=task,
            scene=scene,
            seed=int(episode.split("seed_")[1]),
            outcome="success",
            score=100,
            instruction=f"Move item {episode[-1]}.",
            fps=20,
            num_frames=4,
            joint_names=json.dumps(joints),
            camera_names=json.dumps(list(body.CAMERAS.values())),
        )
        f["done"] = [False, False, False, True]
        f["timestamp"] = np.arange(4) / 20
        x = np.arange(4 * len(joints), dtype=np.float32).reshape(4, -1)
        f["observations/qpos"] = x
        f["action"] = x + 1
    return folder


@pytest.mark.parametrize("fmt", ["hdf5-light", "hdf5-lossless"])
@pytest.mark.parametrize("name", ["panda_gripper", "dual_arx5_gripper"])
def test_training_cache(tmp_path, monkeypatch, fmt, name):
    monkeypatch.setenv("RUA_DATA_PYTHON", sys.executable)
    body = dataset.BODIES[name]
    raw = tmp_path / dataset.LAYOUTS[fmt] / body.FOLDER
    ep = recording(raw, body, body.SMOKE_EPISODE)
    for i, file in enumerate(body.INPUT_FILES[1:]):
        write_video(ep / file, fmt == "hdf5-lossless", 30 + 50 * i)
    cmd = [
        name,
        "pi05",
        "prepare",
        "--smoke",
        "--data-only",
        "--data",
        str(tmp_path),
        "--format",
        fmt,
        "--output",
        str(tmp_path / "run"),
    ]
    main(cmd)
    args = parse(cmd)
    job = Run(args)
    job.open_workspace(args)
    ((origin, path),) = data.episodes(job)
    assert origin["source"] == f"{body.SMOKE_EPISODE}/trajectory.hdf5"
    task = job.lerobot / origin["task_id"]
    table = pq.read_table(path)
    assert not body.CAMERAS.keys() & set(table.column_names)
    state = np.stack(table["state"].to_numpy())
    np.testing.assert_array_equal(
        state[:, 0], np.arange(4) * len(body.JOINTS) + (7 if len(body.JOINTS) == 14 else 0)
    )
    np.testing.assert_array_equal(np.stack(table["actions"].to_numpy()), state + 1)
    np.testing.assert_array_equal(table["timestamp"].to_numpy(), np.arange(4, dtype=np.float32) / 20)
    assert data.observation(job)["prompt"] == "Move item 0."
    info = json.loads((task / "meta/info.json").read_text())
    (stats,) = lerobot.lines(task / "meta/episodes_stats.jsonl")
    for column, filename in zip(body.CAMERAS, body.INPUT_FILES[1:], strict=True):
        assert (task / origin["videos"][column]).samefile(ep / filename)
        assert info["features"][column]["info"]["video.pix_fmt"] == (
            "gbrp" if fmt == "hdf5-lossless" else "yuv420p"
        )
        assert np.shape(stats["stats"][column]["mean"]) == (3, 1, 1)
    np.testing.assert_array_equal(stats["stats"]["state"]["mean"], state.mean(axis=0))
    write_video(ep / "external.mp4", fmt == "hdf5-lossless", 40, frames=3)
    with pytest.raises(SystemExit, match="synchronized"):
        main([*cmd, "--output", str(tmp_path / "short")])


@pytest.mark.parametrize("name", ["panda_gripper", "dual_arx5_gripper"])
def test_action_values_are_independent_of_description(tmp_path, name):
    body = dataset.BODIES[name]
    path = recording(tmp_path, body, body.SMOKE_EPISODE) / "trajectory.hdf5"
    (row,) = dataset.select(tmp_path, [], None, None, None)
    _, original, _ = hdf5_video.read_table(tmp_path, row, body)
    with h5py.File(path, "r+") as f:
        f.attrs["action_semantics"] = "absolute position target admitted at timestamp"
        f.attrs["state_semantics"] = "measured joint positions"
        _, values = data.read_episode(f, {**row, "task_id": row["task"], "source": str(path)}, body)
    np.testing.assert_array_equal(values["state"], np.stack(original["observation.state"].to_numpy()))
    np.testing.assert_array_equal(values["actions"], np.stack(original["action"].to_numpy()))
    _, labeled, _ = hdf5_video.read_table(tmp_path, row, body)
    assert labeled.equals(original)
    with h5py.File(path, "r+") as f:
        f["action"][0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid action"):
        hdf5_video.read_table(tmp_path, row, body)


@pytest.mark.parametrize(
    "fmt, layout",
    [
        ("hdf5-light", "data/RUABench_hdf5_video_compressed"),
        ("hdf5-lossless", "data/RUABench_hdf5_video"),
        ("hdf5", "data"),
    ],
)
def test_partial_download_and_sizes(tmp_path, monkeypatch, fmt, layout):
    body = dataset.BODIES["panda_gripper"]
    prefix = f"{layout}/{body.FOLDER}"
    pinned = dataset.HDF5_REVISION if fmt == "hdf5" else "pinned"
    second = "C-TR-01/laboratory/seed_000001"
    files = [f"{prefix}/{rel}/{file}" for rel in (body.SMOKE_EPISODE, second) for file in body.INPUT_FILES]
    requests = []

    def tree(self, path_in_repo, recursive, revision, **kwargs):
        assert recursive and revision == pinned
        requests.append(path_in_repo)
        for file in files:
            if file.startswith(path_in_repo + "/"):
                yield SimpleNamespace(path=file, size=len(file))

    def fetch(filename, local_dir, revision, **kwargs):
        assert revision == pinned
        if broken and second in filename and filename.endswith("wrist.mp4"):
            raise OSError("interrupted")
        path = local_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(filename.encode())
        return path

    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda *a, **k: SimpleNamespace(sha="pinned"))
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_tree", tree)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    flags = ["--format", fmt, "--data"]
    cmd = ["download", "panda_gripper", *flags]
    task = ["--task", "C-TR-01"]
    args = parse(["panda_gripper", "pi05", "prepare", *flags, str(tmp_path), *task])
    root = Run(args).raw
    assert root == tmp_path / prefix
    broken = True
    monkeypatch.setattr(sys, "argv", [*cmd, str(tmp_path), *task])
    with pytest.raises(SystemExit):
        download.main()
    with pytest.raises(ValueError, match="Incomplete download"):
        dataset.hdf5_selection(root, args)
    broken = False
    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda *a, **k: pytest.fail("repinned"))
    monkeypatch.setattr(sys, "argv", [*cmd, str(tmp_path / "data"), "--smoke"])
    download.main()
    assert requests == [prefix + "/C-TR-01", prefix + "/" + body.SMOKE_EPISODE]
    with pytest.raises(ValueError, match="Incomplete download"):
        dataset.hdf5_selection(root, args)
    monkeypatch.setattr(sys, "argv", [*cmd, str(root.parent), "--all"])
    download.main()
    assert requests[-1] == prefix
    assert len(dataset.hdf5_selection(root, args)) == 2
    (root / second / "trajectory.hdf5").write_bytes(b"bad")
    with pytest.raises(ValueError, match="size mismatch"):
        dataset.hdf5_selection(root, args)
    files.remove(f"{prefix}/{second}/external.mp4")
    with pytest.raises(ValueError, match="Missing external.mp4"):
        snapshot.download(args)
