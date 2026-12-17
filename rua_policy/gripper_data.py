"""Convert selected RUABench gripper trajectories to task-local LeRobot v2.1 datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from . import artifacts
from .dataset import selected_episodes

SHAPE = (480, 640, 3)
FPS = 20
ROBOT = {"panda_gripper": "panda", "dual_arx5_gripper": "arx5_dual"}
CAMERAS = {
    "panda": {"image": "agentview", "wrist_image": "wrist"},
    "arx5_dual": {"cam_high": "agentview", "cam_left_wrist": "wrist_left", "cam_right_wrist": "wrist_right"},
}
EMBODIMENT = {"panda": "single_arm_panda_gripper", "arx5_dual": "dual_arm_arx5_gripper"}
SEMANTICS = "absolute position setpoint last applied before next_timestamp"


def run(ctx):
    command = [
        ctx.python("data"),
        "-m",
        "rua_policy.gripper_data",
        ctx.embodiment,
        "--raw",
        str(ctx.raw),
        "--episodes",
        str(ctx.episodes),
        "--output",
        str(ctx.lerobot),
    ]
    ctx.exec(
        command,
        cwd=Path(__file__).resolve().parents[1],
        env={
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )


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


def read_episode(hdf, origin, robot):
    import numpy as np

    attrs = hdf.attrs
    file = origin["source"]
    if (
        attrs.get("embodiment") != EMBODIMENT[robot]
        or attrs.get("action_semantics") != SEMANTICS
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
    joints = artifacts.joint_names(robot)
    if robot == "arx5_dual":
        arms = json.loads(attrs["arm_names"])
        if sorted(arms) != ["left", "right"]:
            raise ValueError(f"Expected left and right ARX5 arms: {file}")
        if arms[0] == "right":
            joints = joints[7:] + joints[:7]
    if names != joints:
        raise ValueError(f"Joint names disagree with arm layout: {file}")
    order = [names.index(j) for j in artifacts.joint_names(robot)]
    arrays = {}
    for key, column in (("state", "observations/qpos"), ("actions", "action")):
        x = np.asarray(hdf[column][:], dtype=np.float32)
        if x.shape != (n, len(order)) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {column}: {file}")
        arrays[key] = x[:, order]
    return text.strip(), arrays


def images(hdf, robot, n):
    """Read the lossless images aligned with the 20 Hz state and action rows."""
    cameras = CAMERAS[robot]
    group = hdf["observations/images"]
    for camera in cameras.values():
        if camera not in group or group[camera].shape != (n, *SHAPE) or group[camera].dtype != "uint8":
            raise ValueError(f"Expected {n} RGB frames for {camera}: {hdf.filename}")
    for start in range(0, n, 16):
        batches = [group[view][start : min(start + 16, n)] for view in cameras.values()]
        for frames in zip(*batches, strict=True):
            yield dict(zip(cameras, frames, strict=True))


def append_episode(dataset, raw, origin, robot):
    import h5py
    import numpy as np
    import pyarrow.parquet as pq

    index = dataset.meta.total_episodes
    with h5py.File(raw / origin["source"], "r") as hdf:
        text, values = read_episode(hdf, origin, robot)
        n = len(values["state"])
        for i, frame in enumerate(images(hdf, robot, n)):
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
    robot = ROBOT[embodiment]
    joints = artifacts.joint_names(robot)
    features = {
        k: {"dtype": "float32", "shape": (len(joints),), "names": joints} for k in ("state", "actions")
    }
    for key in CAMERAS[robot]:
        features[key] = {"dtype": "image", "shape": SHAPE, "names": ["height", "width", "channel"]}
    output.mkdir(parents=True, exist_ok=True)
    for task, origins in sources(raw, selection).items():
        dest = output / task
        if dest.exists():
            previous = [
                json.loads(line) for line in (dest / "episode_sources.jsonl").read_text().splitlines()
            ]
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
                robot_type=robot,
                features=features,
                use_videos=False,
                image_writer_threads=3,
            )
            try:
                with (root / "episode_sources.jsonl").open("w") as stream:
                    for origin in origins:
                        entry = append_episode(dataset, raw, origin, robot)
                        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            finally:
                dataset.stop_image_writer()
            root.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("embodiment", choices=ROBOT)
    for name in ("raw", "episodes", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    convert(args.raw, args.episodes, args.output, args.embodiment)
