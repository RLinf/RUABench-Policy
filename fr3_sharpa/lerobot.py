"""Project the published 65-column recording onto the Wave01 training layout."""

from infra.lerobot import read_table


def read_recording(root, row, joints, dest, *, cache_joints):
    import numpy as np

    table = read_table(root, row, 65)
    n = row["length"]
    fields = {}
    arrays = {}
    for key, column, mask in (
        ("state", "observation.state", "observation.qpos_valid"),
        ("action", "action", "action_valid"),
    ):
        values = np.stack(table[column].to_numpy())
        valid = np.stack(table[mask].to_numpy())
        if (
            valid.shape != (n, 65)
            or valid.dtype != bool
            or not valid[:, 29:58].all()
            or not (valid.sum(axis=1) == 29).all()
        ):
            raise ValueError(f"{row['path']}: invalid {mask} for FR3/Wave01")
        fields[column] = values
        fields[column + ".valid"] = valid
        arrays[key] = values[:, 29:58]

    meta = {
        "task_id": row["task"],
        "scene": row["scene"],
        "seed": int(row["seed"]),
        "instruction": row["instruction"],
        "embodiment": "fr3_wave",
        "angle_units": "rad",
        "fps": 20,
        "frame_count": n,
        "joint_slices": {"right_arm": [29, 36], "right_hand": [36, 58]},
        "arm_names": joints[:7],
        "hand_names": joints[7:],
    }
    if not cache_joints:
        import h5py

        # DexHand consumes a numeric HDF5 view. The published demo split has no per-episode status.
        meta["task_result"] = {"status": "success", "source": "RUABench demonstration split"}
        with h5py.File(dest / "trajectory.hdf5", "x") as view:
            view.attrs["committed_frames"] = n
            view["frame_index"] = table["frame_index"].to_numpy()
            for key, values in fields.items():
                view[key] = values
    return meta, arrays
