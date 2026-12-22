"""Exercise published LeRobot inputs without Hub access or model environments."""

import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import cv2
import h5py
import huggingface_hub
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fr3_sharpa import data as wave
from infra import dataset, download, lerobot, snapshot
from infra.__main__ import main, parse
from infra.runner import Run
from shared.gripper import data as gripper
from shared.gripper import lerobot as adapter


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def release(root, body):
    """Create a sparse snapshot with two episodes separated by a different task."""
    folder = root / lerobot.LAYOUT / body.FOLDER
    meta = folder / "meta"
    meta.mkdir(parents=True)
    task, scene, name = body.SMOKE_EPISODE.split("/")
    fields = {"dtype": "float32", "shape": [len(body.JOINTS)], "names": body.JOINTS}
    features = {"observation.state": fields, "action": fields}
    for col in ("timestamp", "frame_index", "index", "episode_index", "task_index"):
        features[col] = {"shape": [1], "dtype": "float32" if col == "timestamp" else "int64"}
    for view in body.CAMERAS.values():
        features[f"observation.images.{view}"] = {"dtype": "video", "shape": [480, 640, 3]}
    info = {
        "codebase_version": "v2.1",
        "fps": 20,
        "robot_type": body.EMBODIMENT,
        "chunks_size": 2,
        "total_episodes": 4,
        "features": features,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    }
    (meta / "info.json").write_text(json.dumps(info))
    sources, labels, episodes, stats = [], [], [], []
    n = 26
    for i in range(4):
        loc = scene if i == 3 else "laboratory"
        episode = name if i == 3 else f"seed_{i:06d}"
        label, prompt = 3 - i, f"Move item {i}."
        sources.append(
            {
                "episode_index": i,
                "episode_name": episode,
                "length": n,
                "task_id": task if i % 2 else "OTHER",
                "scene": loc,
                "seed": 0 if i == 3 else i,
                "task_index": label,
                "instruction": prompt,
            }
        )
        labels.append({"task_index": label, "task": prompt})
        episodes.append({"episode_index": i, "tasks": [prompt], "length": n})
        stats.append({"episode_index": i, "stats": {k: {"count": [n]} for k in features}})
        if not i % 2:
            continue
        ids = {"episode_index": i, "episode_chunk": i // 2}
        path = folder / info["data_path"].format(**ids)
        path.parent.mkdir(parents=True, exist_ok=True)
        width = len(body.JOINTS)
        x = np.tile(np.arange(width, dtype=np.float32) + i, (n, 1))
        columns = {
            "observation.state": pa.FixedSizeListArray.from_arrays(x.flatten(), width),
            "action": pa.FixedSizeListArray.from_arrays((x + 1).flatten(), width),
            "timestamp": np.arange(n, dtype=np.float32) / 20,
            "frame_index": np.arange(n),
            "index": i * n + np.arange(n),
            "episode_index": [i] * n,
            "task_index": [label] * n,
            "next.done": np.arange(n) == n - 1,
        }
        if body == wave:
            mask = np.tile(np.isin(np.arange(65), np.arange(29, 58)), n)
            for key in ("observation.qpos_valid", "action_valid"):
                columns[key] = pa.FixedSizeListArray.from_arrays(mask, 65)
        pq.write_table(pa.table(columns), path)
        for j, cam in enumerate(body.CAMERAS.values()):
            video = folder / info["video_path"].format(**ids, video_key=f"observation.images.{cam}")
            video.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
            for _ in range(n):
                writer.write(np.full((480, 640, 3), (i + j) * 40, dtype=np.uint8))
            writer.release()
    for filename, rows in [
        ("episode_sources", sources),
        ("episodes", episodes),
        ("tasks", labels),
        ("episodes_stats", stats),
    ]:
        write_lines(meta / f"{filename}.jsonl", rows)
    return folder


@pytest.fixture
def hub(tmp_path, monkeypatch):
    body = dataset.BODIES["panda_gripper"]
    upstream = tmp_path / "upstream"
    release(upstream, body)
    seen = []

    def paths(self, paths, **kwargs):
        assert kwargs["revision"] == "pinned"
        return [SimpleNamespace(path=path, size=(upstream / path).stat().st_size) for path in paths]

    def fetch(filename, local_dir, **kwargs):
        assert kwargs["revision"] == "pinned"
        seen.append(filename)
        target = local_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        return shutil.copyfile(upstream / filename, target)

    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", lambda *a, **kw: SimpleNamespace(sha="pinned"))
    monkeypatch.setattr(huggingface_hub.HfApi, "get_paths_info", paths)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    return seen


def test_concurrent_downloads_keep_both_selections(tmp_path, monkeypatch, hub):
    output = tmp_path / "snapshot"
    flags = ["panda_gripper", "pi05", "prepare", "--data", str(output)]
    smoke = parse([*flags, "--smoke"])
    task = parse([*flags, "--task", "C-TR-01"])
    started, resume = Event(), Event()
    lookup = huggingface_hub.HfApi.get_paths_info

    def pause_smoke(self, paths, **kwargs):
        if paths[0].endswith("episode_000003.parquet"):
            started.set()
            assert resume.wait(10)
        return lookup(self, paths, **kwargs)

    monkeypatch.setattr(huggingface_hub.HfApi, "get_paths_info", pause_smoke)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(snapshot.download, smoke)
        assert started.wait(10)
        second = pool.submit(snapshot.download, task)
        try:
            with pytest.raises(TimeoutError):
                second.result(timeout=0.5)
        finally:
            resume.set()
        first.result()
        second.result()
    assert [r["episode_index"] for r in lerobot.local_selection(Run(task).raw, task)] == [1, 3]


@pytest.mark.parametrize("existing", [True, False])
def test_append_to_standalone_snapshot(tmp_path, hub, existing):
    output = tmp_path / "snapshot"
    ignore = None if existing else shutil.ignore_patterns("chunk-001")
    shutil.copytree(tmp_path / "upstream", output, ignore=ignore)
    flags = ["panda_gripper", "pi05", "prepare", "--data", str(output)]
    args = parse([*flags, "--task", "C-TR-01"])
    root = Run(args).raw
    before = lerobot.local_selection(root, args)
    snapshot.download(parse([*flags, "--smoke"]))
    after = lerobot.local_selection(root, args)
    assert [r["episode_index"] for r in after] == [1, 3]
    assert after[: len(before)] == before
    assert len(hub) == (0 if existing else 3)
    parquet = root / before[0]["parquet"]
    parked = parquet.rename(parquet.with_suffix(".missing"))
    with pytest.raises(FileNotFoundError, match="episode_000001"):
        lerobot.local_selection(root, args)
    parked.rename(parquet)
    (root / after[1]["videos"]["wrist"]).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="size mismatch"):
        lerobot.local_selection(root, args)


def test_standalone_snapshot_rejects_different_metadata(tmp_path, hub):
    output = tmp_path / "snapshot"
    shutil.copytree(tmp_path / "upstream", output)
    args = parse(["panda_gripper", "pi05", "prepare", "--data", str(output), "--smoke"])
    root = Run(args).raw
    meta = root / "meta/tasks.jsonl"
    before = lerobot.local_selection(root, args)
    original = meta.read_text()
    meta.write_text(original + "\n")
    with pytest.raises(ValueError, match="size mismatch"):
        snapshot.download(args)
    assert (root.parent / f"{root.name}.json").is_file()
    with pytest.raises(ValueError, match="Incomplete metadata"):
        lerobot.local_selection(root, args)
    meta.write_text(original)
    snapshot.download(args)
    assert lerobot.local_selection(root, args) == before
    assert not hub


def test_failed_local_video_check_blocks_selection_until_retry(tmp_path, hub):
    output = tmp_path / "snapshot"
    shutil.copytree(tmp_path / "upstream", output)
    flags = ["panda_gripper", "pi05", "prepare", "--data", str(output)]
    smoke = parse([*flags, "--smoke"])
    other = parse([*flags, "--scene", "laboratory"])
    root = Run(smoke).raw
    (row,) = lerobot.local_selection(root, smoke)
    video = root / row["videos"]["wrist"]
    video.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="size mismatch"):
        snapshot.download(smoke)
    with pytest.raises(ValueError, match="Incomplete download"):
        lerobot.local_selection(root, smoke)
    assert [r["episode_index"] for r in lerobot.local_selection(root, other)] == [1]
    shutil.copy2(tmp_path / "upstream" / video.relative_to(output), video)
    snapshot.download(smoke)
    assert [r["episode_index"] for r in lerobot.local_selection(root, smoke)] == [3]
    assert not hub


def test_interrupted_task_download_requires_completion(tmp_path, monkeypatch, hub):
    output = tmp_path / "snapshot"
    command = ["download", "panda_gripper", "--data", str(output)]
    task = ["--task", "C-TR-01"]
    args = parse(["panda_gripper", "pi05", "prepare", "--data", str(output), *task])
    root = Run(args).raw
    fetch = huggingface_hub.hf_hub_download

    def interrupted(filename, **kwargs):
        if filename.endswith("episode_000003.parquet"):
            raise OSError("Transfer interrupted")
        return fetch(filename, **kwargs)

    monkeypatch.setattr(sys, "argv", [*command, *task])
    with monkeypatch.context() as patch:
        patch.setattr(huggingface_hub, "hf_hub_download", interrupted)
        with pytest.raises(SystemExit):
            download.main()
    assert (root / "data/chunk-000/episode_000001.parquet").is_file()
    with pytest.raises(ValueError, match="Incomplete download"):
        lerobot.local_selection(root, args)
    monkeypatch.setattr(sys, "argv", [*command, "--smoke"])
    download.main()
    smoke = parse(["panda_gripper", "pi05", "prepare", "--data", str(output), "--smoke"])
    assert [row["episode_index"] for row in lerobot.local_selection(root, smoke)] == [3]
    with pytest.raises(ValueError, match="Incomplete download"):
        lerobot.local_selection(root, args)
    monkeypatch.setattr(sys, "argv", [*command, *task])
    download.main()
    assert [row["episode_index"] for row in lerobot.local_selection(root, args)] == [1, 3]


def test_download_task_files_and_smoke_reference(tmp_path, monkeypatch, hub):
    output = tmp_path / "snapshot"
    robot = output / "data/RUABench_lerobot_v21_video/single-arm-panda"
    monkeypatch.setattr(sys, "argv", ["download", "panda_gripper", "--data", str(robot), "--task", "C-TR-01"])
    download.main()
    assert len(hub) == 5 + 2 * 3
    assert all(name.startswith("data/RUABench_lerobot_v21_video/single-arm-panda/") for name in hub)
    assert {Path(f).stem for f in hub if f.endswith(".parquet")} == {"episode_000001", "episode_000003"}
    args = parse(["panda_gripper", "pi05", "prepare", "--data", str(output), "--smoke"])
    root = Run(args).raw
    assert root == robot
    (row,) = lerobot.local_selection(root, args)
    assert row["episode_index"] == 3 and row["instruction"] == "Move item 3."
    other = root / "data/chunk-000/episode_000001.parquet"
    other.rename(other.with_suffix(".missing"))
    full = parse(["panda_gripper", "pi05", "prepare", "--data", str(output), "--task", "C-TR-01"])
    with pytest.raises(FileNotFoundError, match="episode_000001"):
        lerobot.local_selection(root, full)
    (root / row["videos"]["wrist"]).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="size mismatch"):
        lerobot.local_selection(root, args)


@pytest.mark.parametrize("body", ["panda_gripper", "dual_arx5_gripper"])
def test_local_indices_labels_video_and_reuse(body, tmp_path, monkeypatch):
    monkeypatch.setenv("RUA_DATA_PYTHON", sys.executable)
    root = release(tmp_path, dataset.BODIES[body])
    command = [
        body,
        "pi05",
        "prepare",
        "--data",
        str(tmp_path),
        "--data-only",
        "--output",
        str(tmp_path / "run"),
    ]
    main(command)
    job = Run(parse(command))
    saved = json.loads((job.work / "input.json").read_text())
    assert saved["format"] == "lerobot-v21"
    job.tasks = saved["tasks"]
    sources = list(gripper.episodes(job))
    assert [r["source_index"] for r, _ in sources] == [1, 3]
    for i, (row, path) in enumerate(sources):
        table = pq.read_table(path)
        assert table["episode_index"].to_pylist() == [i] * 26
        assert table["index"][0].as_py() == i * 26
        assert table["actions"][0].as_py()[0] == 2 + i * 2
        assert not set(row["videos"]).intersection(table.column_names)
        for camera, source in dataset.BODIES[body].CAMERAS.items():
            video = job.lerobot / row["task_id"] / row["videos"][camera]
            assert video.samefile(
                root
                / "videos"
                / f"chunk-{i:03d}"
                / f"observation.images.{source}"
                / f"episode_{row['source_index']:06d}.mp4"
            )
    obs = gripper.observation(job)
    assert obs["prompt"] == "Move item 1."
    assert abs(obs["main_rgb"].mean() - 40) < 6
    with pytest.raises(SystemExit, match="Input format"):
        main([*command, "--format", "hdf5"])
    subset = job.work / "subset.jsonl"
    subset.write_text(job.episodes.read_text().splitlines()[0])
    with pytest.raises(FileExistsError, match="different sources"):
        adapter.prepare(root, subset, job.lerobot, body)
    adapter.prepare(root, job.episodes, job.lerobot, body)
    first, second = (origin for origin, _ in sources)
    column = job.cfg["cameras"]["main_rgb"]
    cache = job.lerobot / first["task_id"]
    video = cache / first["videos"][column]
    video.unlink()
    video.symlink_to((cache / second["videos"][column]).resolve())
    with pytest.raises(ValueError, match="Video source"):
        adapter.prepare(root, job.episodes, job.lerobot, body)
    with pytest.raises(ValueError, match="Video source"):
        gripper.observation(job)


@pytest.mark.parametrize(
    "change", ["task_index", "actions", "instruction", "missing parquet", "missing metadata", "source video"]
)
def test_cache_sources_on_reuse_and_read(tmp_path, change):
    body = "panda_gripper"
    root = release(tmp_path, dataset.BODIES[body])
    args = parse([body, "pi05", "prepare", "--data", str(tmp_path), "--output", str(tmp_path)])
    job = Run(args)
    job.work.mkdir(parents=True)
    job.tasks = dataset.prepare_selection(job, args)
    adapter.prepare(root, job.episodes, job.lerobot, body)
    (origin, first), (_, second) = gripper.episodes(job)
    cache = job.lerobot / job.tasks[0]
    if change in ("task_index", "actions"):
        table = pq.read_table(first)
        other = pq.read_table(second)[change]
        pq.write_table(table.set_column(table.column_names.index(change), change, other), first)
        error = "Cached table changed"
    elif change == "missing parquet":
        first.unlink()
        error = "episode_000000.parquet"
    elif change == "missing metadata":
        (cache / "meta/info.json").unlink()
        error = "info.json"
    elif change == "source video":
        (cache / origin["videos"]["image"]).resolve().write_bytes(b"truncated")
        error = "Source video changed"
    else:
        origins = cache / "episode_sources.jsonl"
        origins.write_text(origins.read_text().replace("Move item 1.", "Move item 3."))
        error = "instruction"
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        adapter.prepare(root, job.episodes, job.lerobot, body)
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        gripper.observation(job)


def test_wave01_links_and_projection(tmp_path):
    root = release(tmp_path, wave)
    dex = tmp_path / "wave_cuda"
    dex.mkdir()
    (dex / "joints.json").write_text(json.dumps([f"joint{i}" for i in range(29)]))
    args = parse(
        ["fr3_sharpa", "pi05", "prepare", "--data", str(tmp_path), "--smoke", "--output", str(tmp_path)]
    )
    ctx = Run(args)
    ctx.work.mkdir(parents=True)
    dataset.prepare_selection(ctx, args)
    stage = tmp_path / "stage"
    wave.prepare(root, ctx.episodes, tmp_path, stage, cache_joints=False)
    folder = stage / wave.RELEASE / "dataset" / wave.SMOKE_EPISODE
    with h5py.File(folder / "trajectory.hdf5") as file:
        np.testing.assert_array_equal(file["action"][0, 29:58], np.arange(33, 62))
    with np.load(stage / "sample.npz") as obs:
        assert obs["external"].mean() < obs["wrist"].mean()
        np.testing.assert_array_equal(obs["state"], np.arange(32, 61))
    stage = tmp_path / "gr00t"
    wave.prepare(root, ctx.episodes, tmp_path, stage, cache_joints=True)
    with np.load(stage / "cache/000000/joints.npz") as joints:
        assert joints["action"].shape == (26, 29)
    (row,) = lerobot.local_selection(root, args)
    path = root / row["parquet"]
    table = pq.read_table(path)
    mask = pa.FixedSizeListArray.from_arrays(np.zeros(26 * 65, dtype=bool), 65)
    pq.write_table(table.set_column(table.column_names.index("action_valid"), "action_valid", mask), path)
    with pytest.raises(ValueError, match="invalid action_valid"):
        wave.prepare(root, ctx.episodes, tmp_path, tmp_path / "bad", cache_joints=True)


def test_wrong_instruction_or_time_is_rejected(tmp_path):
    body = dataset.BODIES["panda_gripper"]
    root = release(tmp_path, body)
    (row,) = lerobot.select(root, body, [], body.SMOKE_EPISODE)
    path = root / row["parquet"]
    table = pq.read_table(path)
    for key, values in [("timestamp", [0.0] * 26), ("task_index", [1] * 26)]:
        pq.write_table(table.set_column(table.column_names.index(key), key, pa.array(values)), path)
        with pytest.raises(ValueError, match="Inconsistent episode"):
            lerobot.read_table(root, row, 8)
    labels = root / "meta/tasks.jsonl"
    labels.write_text(labels.read_text().replace("Move item 3.", "Move item 1."))
    with pytest.raises(ValueError, match="instruction"):
        lerobot.select(root, body, [], body.SMOKE_EPISODE)
