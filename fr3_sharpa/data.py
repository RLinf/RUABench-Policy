"""Build a local DexHand release view for one selection without touching raw data."""

import hashlib
import json
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

FOLDER = "single-arm-sharpa"
EMBODIMENT = "single_arm_fr3_sharpa_dexhand"
JOINTS = [f"sharpa_dof_{i:02d}" for i in range(65)]
CAMERAS = {"external": "agentview", "wrist": "wrist"}
SMOKE_EPISODE = "W-U08/warehouse/episode_000001_seed_000000"
INPUT_FILES = ("trajectory.hdf5", "external.mp4", "wrist.mp4")
prepare_lerobot = None
RELEASE = Path("assets/datasets/RUABench-Dexhand-clean")

# The DexHand loader uses the same 65 columns with different dataset names.
_FIELDS = {
    "observation.state": "observations/qpos",
    "observation.state.valid": "observations/qpos_valid",
    "action": "action",
    "action.valid": "action_valid",
}


def cuda_package(root: Path) -> Path:
    """Locate the unique Wave01 adapter in a verified DexHand checkout or its exported SDK."""
    joints = list(root.glob("*_cuda/joints.json"))
    if len(joints) != 1:
        raise ValueError(f"Expected exactly one *_cuda/joints.json under {root}")
    package = joints[0].parent
    if not package.name.isidentifier() or package.is_symlink() or joints[0].is_symlink():
        raise ValueError(f"Invalid Wave01 adapter directory: {package}")
    return package


def read_episode(source, selected, joints, dest):
    import h5py
    import numpy as np

    path = (source / "trajectory.hdf5").resolve(strict=True)
    with h5py.File(path, "r") as f:
        a = f.attrs
        n = int(a["num_frames"])
        slices = json.loads(a["joint_slices"])
        names = json.loads(a["active_joint_names"])
        if not (
            a["task_id"] == selected["task"]
            and a["scene"] == selected["scene"]
            and int(a["seed"]) == int(selected["seed"])
            and a["outcome"] == "success"
            and a["embodiment"] == EMBODIMENT
            and a["joint_layout"] == "SharpaDex-v1.0"
            and "absolute" in a["state_semantics"]
            and "in rad" in a["state_semantics"]
            and "setpoints in rad" in a["action_semantics"]
            and float(a["fps"]) == 20
            and names == joints
            and slices["right_arm"] == [29, 36]
            and slices["right_hand"] == [36, 58]
        ):
            raise ValueError(f"{source}: expected a matching successful FR3/Wave01 episode in radians")
        prompt = a["instruction"].strip()
        if not prompt or (selected.get("format") and prompt.startswith("__PENDING__")):
            raise ValueError(f"{source}: no recorded instruction")
        time = f["timestamp"][:]
        expected = np.arange(n) / 20
        if selected.get("format"):
            if set(json.loads(a["camera_names"])) != set(CAMERAS.values()):
                raise ValueError(f"{source}: unexpected cameras")
            # A successful episode may end between ticks. Its final row still has its own video frame.
            if n > 1 and time.shape == (n,) and time[-2] < time[-1] < expected[-1]:
                expected[-1] = time[-1]
        if (
            n < 1
            or time.shape != (n,)
            or not np.allclose(time, expected, rtol=0, atol=1e-5)
            or not np.array_equal(f["done"][:], np.arange(n) == n - 1)
            or any(f[key].shape != (n, 65) for key in _FIELDS.values())
        ):
            raise ValueError(f"{source}: inconsistent frame count, timestamps or trajectory shape")
        arrays = {}
        for name, key in (("state", "observations/qpos"), ("action", "action")):
            values = np.asarray(f[key][:, 29:58], dtype=np.float32)
            valid = f[key + "_valid"][:]
            if (
                not np.isfinite(values).all()
                or not valid[:, 29:58].all()
                or not (valid.sum(axis=1) == 29).all()
            ):
                raise ValueError(f"{source}: invalid {key} or validity mask")
            arrays[name] = values
        meta = {
            "task_id": a["task_id"],
            "scene": a["scene"],
            "seed": int(a["seed"]),
            "task_result": {"status": a["outcome"]},
            "instruction": prompt,
            "embodiment": "fr3_wave",
            "angle_units": "rad",
            "fps": float(a["fps"]),
            "frame_count": n,
            "joint_slices": slices,
            "arm_names": names[:7],
            "hand_names": names[7:],
        }
    # Only the index is materialized. The original arrays and masks stay in the HF snapshot.
    with h5py.File(dest / "trajectory.hdf5", "x") as view:
        view.attrs["committed_frames"] = n
        view["frame_index"] = np.arange(n, dtype=np.int64)
        for name, key in _FIELDS.items():
            view[name] = h5py.ExternalLink(str(path), "/" + key)
    return meta, arrays


def camera(path, frames, recording=None):
    if recording:
        import av

        from infra.lerobot import check_video

        with av.open(str(path)) as container:
            check_video(container.streams.video[0], path, frames, recording)
            return next(container.decode(video=0)).to_ndarray(format="rgb24")

    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(path))
    try:
        ok, bgr = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not ok or not np.isclose(fps, 20) or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != frames:
            raise ValueError(f"{path}: unreadable video or mismatched frame count/rate")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def selection(job):
    from infra.artifacts import identity

    return {**identity(job), "selection_sha256": hashlib.sha256(job.episodes.read_bytes()).hexdigest()}


@contextmanager
def staging(job, *, cache_joints=False):
    """Publish a selection only after the model's own preparation and checks succeed."""
    from infra.artifacts import write_json

    selected = selection(job)
    dest = job.work / "data"
    if dest.exists():
        raise FileExistsError(f"Use a fresh work directory: {dest} exists")
    with tempfile.TemporaryDirectory(dir=job.work) as temp:
        output = Path(temp) / "data"
        summary = prepare(job.raw, job.episodes, job.dex, output, cache_joints=cache_joints)
        yield output
        output.rename(dest)
    write_json(job.work / "prepared.json", {**selected, **summary})


def prepare(raw: Path, episodes: Path, dexhand: Path, output: Path, *, cache_joints: bool):
    """Stage only selected episodes. Preserve absolute references to both videos and HDF5."""
    import numpy as np

    from infra.dataset import selected_episodes

    joints = json.loads((cuda_package(dexhand) / "joints.json").read_text())
    if len(set(joints)) != 29 or len(joints) != 29:
        raise ValueError("Expected 29 distinct joints in the DexHand adapter")
    release = output / RELEASE
    by_task = Counter()
    records, rows = [], []
    shape = None
    total = 0
    for i, (selected, rel) in enumerate(selected_episodes(episodes)):
        task = selected["task"]
        src = raw / rel
        out = release / "dataset" / rel
        (out / "videos").mkdir(parents=True)
        if "parquet" in selected:
            from .lerobot import read_recording

            meta, arrays = read_recording(raw, selected, joints, out, cache_joints=cache_joints)
        else:
            meta, arrays = read_episode(src, selected, joints, out)
        if "videos" in selected:
            videos = {key: raw / selected["videos"][cam] for key, cam in CAMERAS.items()}
        else:
            videos = {key: src / f"{key}.mp4" for key in CAMERAS}
        n = meta["frame_count"]
        if cache_joints and n < 25:
            raise ValueError(f"{rel}: GR00T requires at least 25 frames")
        (out / "metadata.json").write_text(json.dumps(meta))
        images = {}
        for key, video in videos.items():
            images[key] = camera(video, n, selected.get("format"))
            shape = shape or images[key].shape
            if images[key].shape != shape:
                raise ValueError(f"{rel}: camera resolution mismatch")
            (out / "videos" / f"{key}.mp4").symlink_to(video.resolve(strict=True))
        if i == 0:
            np.savez(
                output / "sample.npz",
                state=arrays["state"][0],
                **images,
                prompt=meta["instruction"],
                path=str(rel),
                seed=meta["seed"],
                joints=joints,
            )
        records.append({"path": str(rel), "split": "train"})
        # GR00T reads only joint arrays from the shared schema. Avoid a second
        # full RGB cache and a dependency on the pi05 training environment.
        if cache_joints:
            slot = f"{i:06d}"
            target = output / "cache" / slot
            target.mkdir(parents=True)
            np.savez(target / "joints.npz", **arrays)
            rows.append(dict(records[-1], frames=n, task=task, prompt=meta["instruction"], cache=slot))
        by_task[task] += 1
        total += n
    if shape is None:
        raise ValueError("No FR3 episodes selected")
    summary = {
        "episodes": len(records),
        "frames": total,
        "by_task": by_task,
        "video": {"height": shape[0], "width": shape[1], "fps": 20},
    }
    (release / "manifest.json").write_text(json.dumps(summary))
    (output / "episodes.json").write_text(json.dumps(records))
    if rows:
        (output / "cache/rows.json").write_text(json.dumps(rows))
    print(json.dumps(summary))
    return summary
