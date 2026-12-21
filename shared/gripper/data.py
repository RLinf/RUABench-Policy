"""Convert selected RUABench gripper trajectories to task-local LeRobot v2.1 datasets."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from infra.dataset import BODIES, selected_episodes

SHAPE = (480, 640, 3)
FPS = 20
SEMANTICS = "absolute position setpoint last applied before next_timestamp"


def sources(raw, selection):
    """Use the exact manifest order, keeping scene, seed and source identity distinct."""
    tasks = {}
    for row, rel in selected_episodes(selection):
        task, episode, seed = row["task"], row["episode"], row["seed"]
        file = rel / "trajectory.hdf5"
        with (raw / file).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if row.get("sha256") and digest != row["sha256"]["trajectory.hdf5"]:
            raise ValueError(f"SHA-256 mismatch for {file}")
        videos = {k: v for k, v in row.get("sha256", {}).items() if k.endswith(".mp4")}
        tasks.setdefault(task, []).append(
            {
                "source": str(file),
                "task_id": task,
                "scene": row["scene"],
                "source_episode": episode,
                "seed": seed,
                "source_sha256": digest,
                **({"video_sha256": videos} if videos else {}),
            }
        )
    if not tasks:
        raise ValueError("No gripper trajectories selected")
    return tasks


def read_episode(hdf, origin, body, *, external_video=False):
    import numpy as np

    attrs = hdf.attrs
    file = origin["source"]
    if (
        attrs.get("embodiment") != body.EMBODIMENT
        or (not external_video and attrs.get("action_semantics") != SEMANTICS)
        or attrs.get("state_semantics") != "measured arm joint radians + full finger gap meters"
        or attrs.get("fps") != FPS
        or attrs.get("task_id") != origin["task_id"]
        or attrs.get("scene") != origin["scene"]
        or attrs.get("seed") != int(origin["seed"])
        or attrs.get("outcome") != "success"
        or attrs.get("score") != 100
    ):
        raise ValueError(f"Incompatible or ineligible trajectory: {file}")
    text = attrs.get("instruction", "")
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    if not isinstance(text, str) or not text.strip() or text.strip().startswith("__PENDING__"):
        raise ValueError(f"Missing recorded instruction: {file}")
    n = int(attrs["num_frames"])
    t = hdf["timestamp"][:]
    done = hdf["done"][:]
    if n <= 0 or t.shape != (n,) or not np.allclose(t - t[0], np.arange(n) / FPS, atol=1e-4, rtol=0):
        raise ValueError(f"Expected {n} consecutive 20 Hz timestamps: {file}")
    if done.shape != (n,) or not done[-1] or done[:-1].any():
        raise ValueError(f"Expected one terminal frame at the end: {file}")
    names = json.loads(attrs["joint_names"])
    if names != body.joint_order(attrs):
        raise ValueError(f"Joint names disagree with arm layout: {file}")
    order = [names.index(j) for j in body.JOINTS]
    arrays = {}
    for key, column in (("state", "observations/qpos"), ("actions", "action")):
        x = np.asarray(hdf[column][:], dtype=np.float32)
        if x.shape != (n, len(order)) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {column}: {file}")
        arrays[key] = x[:, order]
    return text.strip(), arrays


def images(hdf, body, n):
    """Read the lossless images aligned with the 20 Hz state and action rows."""
    cameras = body.CAMERAS
    group = hdf["observations/images"]
    for camera in cameras.values():
        if camera not in group or group[camera].shape != (n, *SHAPE) or group[camera].dtype != "uint8":
            raise ValueError(f"Expected {n} RGB frames for {camera}: {hdf.filename}")
    for start in range(0, n, 16):
        batches = [group[view][start : min(start + 16, n)] for view in cameras.values()]
        for frames in zip(*batches, strict=True):
            yield dict(zip(cameras, frames, strict=True))


def append_episode(dataset, raw, origin, body):
    import h5py
    import numpy as np
    import pyarrow.parquet as pq

    index = dataset.meta.total_episodes
    with h5py.File(raw / origin["source"], "r") as hdf:
        text, values = read_episode(hdf, origin, body)
        n = len(values["state"])
        for i, frame in enumerate(images(hdf, body, n)):
            dataset.add_frame(
                {**frame, "state": values["state"][i], "actions": values["actions"][i], "task": text}
            )
    dataset.save_episode()
    # The v2.1 writer retains a copy of each episode's embedded images.
    dataset.hf_dataset = dataset.create_hf_dataset()
    task_index = dataset.meta.get_task_index(text)
    table = pq.read_table(
        dataset.root / dataset.meta.get_data_file_path(index),
        columns=["frame_index", "episode_index", "task_index", "timestamp", "state", "actions"],
    )
    np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(n))
    np.testing.assert_allclose(table["timestamp"].to_numpy(), np.arange(n) / FPS, atol=1e-4, rtol=0)
    for key, expected in (("episode_index", index), ("task_index", task_index)):
        np.testing.assert_array_equal(table[key].to_numpy(), np.full(n, expected))
    for key in values:
        np.testing.assert_array_equal(np.stack(table[key].to_numpy()), values[key])
    print(f"Converted {origin['source']} ({n} frames)", flush=True)
    return {
        **origin,
        "frames": n,
        "episode_index": index,
        "task_index": task_index,
        "training_instruction": text,
    }


def convert(raw, selection, output, embodiment):
    from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset

    if CODEBASE_VERSION != "v2.1":
        raise RuntimeError(f"Expected the pinned LeRobot v2.1 writer, got {CODEBASE_VERSION}")
    body = BODIES[embodiment]
    joints = body.JOINTS
    features = {
        k: {"dtype": "float32", "shape": (len(joints),), "names": joints} for k in ("state", "actions")
    }
    for key in body.CAMERAS:
        features[key] = {"dtype": "image", "shape": SHAPE, "names": ["height", "width", "channel"]}
    output.mkdir(parents=True, exist_ok=True)
    for task, origins in sources(raw, selection).items():
        dest = output / task
        if dest.exists():
            previous = _lines(dest / "episode_sources.jsonl")
            if len(origins) != len(previous) or any(
                any(old.get(k) != v for k, v in row.items())
                for row, old in zip(origins, previous, strict=True)
            ):
                raise FileExistsError(
                    f"Existing {dest} has different sources. Choose a new output directory."
                )
            print(f"Reusing {dest} ({len(origins)} episodes)", flush=True)
            continue
        with tempfile.TemporaryDirectory(dir=output) as scratch:
            root = Path(scratch) / task
            dataset = LeRobotDataset.create(
                repo_id=f"ruabench/{task}",
                root=root,
                fps=FPS,
                robot_type=body.ROBOT,
                features=features,
                use_videos=False,
                image_writer_threads=3,
            )
            try:
                with (root / "episode_sources.jsonl").open("w") as stream:
                    for origin in origins:
                        entry = append_episode(dataset, raw, origin, body)
                        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            finally:
                dataset.stop_image_writer()
            root.rename(dest)


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def episodes(job):
    """Resolve task-local IDs and reject mismatched labels before mixing datasets."""
    body = BODIES[job.cfg["embodiment"]]
    joints = body.JOINTS
    if not job.tasks or len(set(job.tasks)) != len(job.tasks):
        raise ValueError("Expected a nonempty list of distinct tasks")
    for task in job.tasks:
        root = job.lerobot / task
        meta = root / "meta"
        info = json.loads((meta / "info.json").read_text())
        if (info["codebase_version"], info["fps"], info["robot_type"]) != (
            "v2.1",
            20,
            body.ROBOT,
        ):
            raise ValueError(f"Wrong LeRobot version, frame rate or robot for {task}")
        for key in ("state", "actions"):
            feature = info["features"][key]
            if (
                feature["names"] != joints
                or feature["dtype"] != "float32"
                or feature["shape"] != [len(joints)]
            ):
                raise ValueError(f"Invalid {task} {key} joint order, dtype or dimension")
        labels = {r["task_index"]: r["task"] for r in _lines(meta / "tasks.jsonl")}
        origins = _lines(root / "episode_sources.jsonl")
        rows = _lines(meta / "episodes.jsonl")
        if (
            not origins
            or len(origins) != info["total_episodes"]
            or sum(r["frames"] for r in origins) != info["total_frames"]
        ):
            raise ValueError(f"Inconsistent {task} episode/frame counts")
        marker = root / "selection.json"
        if marker.is_file() or "videos" in origins[0]:
            from shared.gripper.lerobot import verify_sources

            source = json.loads(marker.read_text())
            verify_sources(root, body, info, source, origins)
        for i, (origin, row) in enumerate(zip(origins, rows, strict=True)):
            text = origin["training_instruction"]
            if (
                origin["task_id"] != task
                or row["episode_index"] != i
                or origin["episode_index"] != i
                or row["length"] != origin["frames"]
                or row["tasks"] != [text]
                or labels.get(origin["task_index"]) != text
                or not text.strip()
                or text.strip().startswith("__PENDING__")
            ):
                raise ValueError(f"Inconsistent episode metadata or training instruction at {task}/{i}")
            file = root / info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i)
            yield origin, file


def manifest(job, rows):
    """Bind preparation to the selected data, including episode order and instructions."""
    digest = hashlib.sha256()
    count = 0
    for count, (origin, file) in enumerate(rows, 1):
        for video in origin.get("videos", {}).values():
            stat = (job.lerobot / origin["task_id"] / video).stat()
            digest.update(json.dumps([video, stat.st_size, stat.st_mtime_ns]).encode())
        stat = file.stat()
        digest.update(
            json.dumps([origin, str(file), stat.st_size, stat.st_mtime_ns], sort_keys=True).encode()
        )
    return {"tasks": list(job.tasks), "episodes": count, "input_fingerprint": digest.hexdigest()}


def observation(job, episode=None):
    """Read the first recorded frame, state and instruction for native inference."""
    import io

    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    origin, file = episode if episode is not None else next(episodes(job))
    cameras = job.cfg["cameras"]
    columns = ["state"] if "videos" in origin else ["state", *cameras.values()]
    row = next(pq.ParquetFile(file).iter_batches(batch_size=1, columns=columns)).to_pylist()[0]
    state = np.asarray(row["state"], dtype=np.float32)
    if state.shape != (job.cfg["action_dim"],) or not np.isfinite(state).all():
        raise ValueError(f"Invalid state in {file}")
    obs = {
        "episode_id": f"{origin['task_id']}/{origin['episode_index']}",
        "state": state,
        "prompt": origin["training_instruction"],
    }
    for name, column in cameras.items():
        if "videos" in origin:
            import av

            path = job.lerobot / origin["task_id"] / origin["videos"][column]
            with av.open(str(path)) as container:
                frame = next(container.decode(video=0))
                obs[name] = frame.to_ndarray(format="rgb24")
            if obs[name].shape != SHAPE:
                raise ValueError(f"Expected 640x480 video for {column}")
            continue
        with Image.open(io.BytesIO(row[column]["bytes"])) as frame:
            if frame.size != (640, 480):
                raise ValueError(f"Expected 640x480 image for {column}")
            obs[name] = np.asarray(frame.convert("RGB"))
    return obs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("embodiment", choices=[k for k, v in BODIES.items() if v.prepare_lerobot])
    for name in ("raw", "episodes", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    convert(args.raw, args.episodes, args.output, args.embodiment)
