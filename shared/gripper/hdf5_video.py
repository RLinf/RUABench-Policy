"""Read 20 Hz numeric trajectories paired with the published camera videos."""

import json

from infra.lerobot import video_feature
from shared.gripper.data import FPS, read_episode


def metadata(body, recording):
    joints = {"dtype": "float32", "shape": [len(body.JOINTS)], "names": body.JOINTS}
    features = {"observation.state": joints, "action": joints}
    for name in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        features[name] = {"dtype": "float32" if name == "timestamp" else "int64", "shape": [1], "names": None}
    for camera in body.CAMERAS.values():
        features[f"observation.images.{camera}"] = video_feature(recording)
    return {
        "codebase_version": "v2.1",
        "fps": FPS,
        "chunks_size": 1000,
        "features": features,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    }


def read_table(raw, row, body):
    import h5py
    import numpy as np
    import pyarrow as pa

    origin = {**row, "source": f"{row['path']}/trajectory.hdf5", "task_id": row["task"]}
    with h5py.File(raw / origin["source"], "r") as hdf:
        text, arrays = read_episode(hdf, origin, body, external_video=True)
        if set(json.loads(hdf.attrs["camera_names"])) != set(body.CAMERAS.values()):
            raise ValueError(f"Unexpected cameras in {origin['source']}")
    n = len(arrays["state"])
    width = len(body.JOINTS)
    columns = {
        "observation.state": pa.FixedSizeListArray.from_arrays(arrays["state"].ravel(), width),
        "action": pa.FixedSizeListArray.from_arrays(arrays["actions"].ravel(), width),
        "timestamp": np.arange(n, dtype=np.float32) / FPS,
        "frame_index": np.arange(n, dtype=np.int64),
    }
    stats = {
        "observation.state": statistics(arrays["state"]),
        "action": statistics(arrays["actions"]),
        "timestamp": statistics(columns["timestamp"][:, None]),
        "frame_index": statistics(columns["frame_index"][:, None]),
    }
    return text, pa.table(columns), stats


def statistics(values, axis=0):
    return {
        "min": values.min(axis=axis).tolist(),
        "max": values.max(axis=axis).tolist(),
        "mean": values.mean(axis=axis, dtype="float64").tolist(),
        "std": values.std(axis=axis, dtype="float64").tolist(),
        "count": [len(values)],
    }


def video_stats(container):
    """Sample RGB channels for LeRobot statistics without writing decoded images."""
    import numpy as np

    video = container.streams.video[0]
    samples = []
    for i in np.linspace(0, video.frames - 1, min(16, video.frames), dtype=int):
        pts = (video.start_time or 0) + round(int(i) / FPS / video.time_base)
        container.seek(pts, stream=video)
        frame = next((f for f in container.decode(video=0) if f.pts >= pts), None)
        if frame is None or frame.pts != pts:
            raise ValueError(f"Missing frame {i} in {container.name}")
        samples.append(frame.to_ndarray(format="rgb24"))
    # Compute in byte space to avoid keeping a second float copy of the RGB frames.
    rgb = np.stack(samples).reshape(len(samples), -1, 3, 1, 1)
    stats = statistics(rgb, axis=(0, 1))
    for key in ("min", "max", "mean", "std"):
        stats[key] = (np.asarray(stats[key]) / 255).tolist()
    return stats
