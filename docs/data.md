# Preparing RUABench data

Set `RUA_DATA` to a local [RLinf/RUABench](https://huggingface.co/datasets/RLinf/RUABench) snapshot, its `data/` directory or a single embodiment directory. The [selector](../infra/dataset.py) collects directories matching these layouts. For snapshots fetched through this project, it also records file checksums.

| Embodiment | Directory under `data/` | State and action layout |
| --- | --- | --- |
| [Panda gripper](../panda_gripper/data.py) | `single-arm-panda/` | 7 arm joints and full finger gap |
| [Dual ARX5 grippers](../dual_arx5_gripper/data.py) | `dual-arm-arx5/` | Left then right, each with 6 arm joints and full finger gap |
| FR3 Sharpa | `single-arm-sharpa/` | See [Wave01 data and videos](../fr3_sharpa/README.md#recording-format) |

Keep the original `<task>/<scene>/episode_<index>_seed_<seed>/` or `<task>/<scene>/seed_<seed>/` names, including leading zeros.

## Download only what you need

The [dataset](https://huggingface.co/datasets/RLinf/RUABench) is public. Activate the [launcher](../upstream_deps/README.md#launcher-and-pinned-sources) and run from the repository root. Change `panda_gripper` to `dual_arx5_gripper` or `fr3_sharpa` for another robot.

```bash
export RUA_DATA="$PWD/ruabench"
python -m infra.download panda_gripper --smoke
```

Choose **one** download mode. Add `--dry-run` to preview the download paths without transferring files.

| Mode | What it downloads |
| --- | --- |
| `--smoke` | One [reference recording](validation.md#reference-smoke-trajectories) |
| `--task C-TR-01 --task C-TR-02` | Every scene for the named tasks on the selected robot |
| `--all` | Every task for that robot. Check free space first. The [public dataset](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data) has 3,840 Panda, 1,560 dual ARX5 and 864 Wave01 recordings. |

For downloads, use a snapshot root, its `data/` directory or a folder inside it such as `data/single-arm-panda/`. Standalone embodiment directories can be used for local preparation only. Keep the checksum manifest with the snapshot. When upgrading from an older dataset snapshot, set `RUA_DATA` to a new directory to avoid mixing checksum manifests.

`prepare` and `run` select local episodes. Repeat `--task` and narrow the selection with `--scene`, `--seed` or `--limit` (per task). Without filters, `--smoke` uses the exact reference recording and full mode uses all local recordings. With filters, smoke mode defaults to one episode per selected task and to the reference task if no task is named. Use a fresh output and cache when changing selections.

## Gripper conversion

The three gripper models share a [CPU converter](../shared/gripper/data.py). If you already installed [OpenPI](../upstream_deps/README.md#openpi) with the pinned LeRobot writer, run `export RUA_DATA_PYTHON="$RUA_OPENPI_PYTHON"` and skip the installation below. Otherwise, create the converter environment from the repository root.

```bash
python -m infra.sources lerobot
uv venv --python 3.12 .venv-data
export RUA_DATA_PYTHON="$PWD/.venv-data/bin/python"
uv pip install --python "$RUA_DATA_PYTHON" --torch-backend cpu torch==2.9.0 torchvision==0.24.0
uv pip install --python "$RUA_DATA_PYTHON" datasets==3.6.0 pyarrow==20.0.0 numpy==1.26.4 \
  h5py==3.13.0 pillow==11.2.1 einops==0.8.1 huggingface-hub==0.32.3 draccus==0.10.0 \
  av==17.0.0 jsonlines packaging opencv-python-headless==4.11.0.86
uv pip install --python "$RUA_DATA_PYTHON" --no-deps "${RUA_LEROBOT_ROOT:-upstream_deps/lerobot}"
```

For released weights, continue with the [model setup](../README.md#run-a-released-policy). To test only the converter after downloading the Panda episode, check the conversion without installing OpenPI or loading a model.

```bash
export RUA_DATA="$PWD/ruabench"
python -m infra panda_gripper pi05 prepare --smoke --data-only --output runs/conversion
```

The converter reads synchronized RGB frames from `observations/images`, measured `observations/qpos`, absolute `action` targets and the recorded instruction in `trajectory.hdf5`. Keep the accompanying MP4 files for review and checksum verification. Each camera must contain one 640 × 480 RGB image per 20 Hz observation. The 200 Hz control trace is separate.

The converter checks the robot, task, scene, seed, sample count, timestamps and command semantics. An eligible episode has `outcome=success`, score 100 and a single terminal flag on the last frame. Joint angles are in radians and finger gaps in metres. Physical arm names determine the output order even when a recording lists the right arm first. Wrist cameras stay tied to the named arms.

The example creates `runs/conversion/smoke/panda_gripper/pi05/`. Check `episodes.jsonl` for the raw selection and `lerobot/<task>/episode_sources.jsonl` for the mapping from source paths, SHA-256 digests and recorded instructions to LeRobot episode and language IDs. Each Parquet episode contains float32 `state` and `actions` plus RGB images.

| Robot | Front | Wrist |
| --- | --- | --- |
| Panda | `agentview → image` | `wrist → wrist_image` |
| Dual ARX5 | `agentview → cam_high` | `wrist_left → cam_left_wrist`, `wrist_right → cam_right_wrist` |

The writer checks state, actions, timestamps and frame IDs after saving. It compares the trajectory checksum with the release manifest when supplied. Rerunning `prepare` can reuse the same source episodes. Choose a fresh `--output` if the data or selection changes.
