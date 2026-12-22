"""Check raw trajectory identity, eligibility and physical joint order without a model environment."""

import json

import h5py
import numpy as np
import pytest

from infra import dataset
from shared.gripper import data as gripper_data


@pytest.mark.parametrize(
    "robot, name",
    [
        ("panda_gripper", "episode_000001_seed_000000"),
        ("dual_arx5_gripper", "seed_01234567890123"),
    ],
)
def test_raw_recording(tmp_path, robot, name):
    folder = tmp_path / "task" / "home" / name
    folder.mkdir(parents=True)
    file = folder / "trajectory.hdf5"
    seed = name.split("seed_")[1]
    body = dataset.BODIES[robot]
    dual = robot == "dual_arx5_gripper"
    joints = body.JOINTS
    if dual:
        joints = joints[7:] + joints[:7]  # Recorder enumerated the right arm first.
    with h5py.File(file, "w") as hdf:
        hdf.attrs.update(
            embodiment=body.EMBODIMENT,
            task_id="task",
            scene="home",
            seed=int(seed),
            outcome="success",
            score=100,
            instruction="Lift the tray.",
            fps=20,
            num_frames=2,
            joint_names=json.dumps(joints),
        )
        if dual:
            hdf.attrs["arm_names"] = '["right","left"]'
        hdf["done"] = [False, True]
        hdf["timestamp"] = [0, 0.05]
        x = np.tile(np.arange(len(joints), dtype=np.float32), (2, 1))
        hdf["observations/qpos"] = x
        hdf["action"] = x + 2
        for camera in body.CAMERAS.values():
            hdf.create_dataset(f"observations/images/{camera}", shape=(2, 480, 640, 3), dtype="u1")

    selection = tmp_path / "episodes.jsonl"
    (row,) = dataset.select(tmp_path, ["task"], "home", seed, 1)
    selection.write_text(json.dumps(row))
    (origin,) = gripper_data.sources(tmp_path, selection)["task"]
    assert origin["seed"] == seed
    with h5py.File(file, "r+") as hdf:
        text, values = gripper_data.read_episode(hdf, origin, body)
        assert text == "Lift the tray."
        frames = list(gripper_data.images(hdf, body, 2))
        assert len(frames) == 2 and frames[0].keys() == body.CAMERAS.keys()
        np.testing.assert_array_equal(values["state"][0, [0, 7]], [7, 0] if dual else [0, 7])
        np.testing.assert_array_equal(values["actions"], values["state"] + 2)
        hdf["done"][0] = True
        with pytest.raises(ValueError, match="terminal"):
            gripper_data.read_episode(hdf, origin, body)
        hdf["done"][0] = False
        hdf.attrs["outcome"] = "failure"
        with pytest.raises(ValueError, match="ineligible"):
            gripper_data.read_episode(hdf, origin, body)
    selection.write_text(json.dumps({**row, "files": origin["source_files"]}))
    file.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="Source recording changed"):
        gripper_data.sources(tmp_path, selection)
