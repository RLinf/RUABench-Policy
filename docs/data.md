# Preparing RUABench data

The default input is [RUABench LeRobot v2.1](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data-lerobot-v2.1) (`--format lerobot-v21`). Each robot has one dataset with a Parquet file per episode and a lossless MP4 per camera and episode. Set `RUA_DATA` to the snapshot root, its `data-lerobot-v2.1/` folder or the robot folder under it. Use [`--format hdf5`](#original-hdf5-recordings) for the original release.

| Embodiment | Robot folder | State and action layout |
| --- | --- | --- |
| [Panda gripper](../panda_gripper/data.py) | `single-arm-panda/` | 7 arm joints and full finger gap |
| [Dual ARX5 grippers](../dual_arx5_gripper/data.py) | `dual-arm-arx5/` | Left then right, each with 6 arm joints and full finger gap |
| FR3 Sharpa | `single-arm-sharpa/` | See [Wave01 data and videos](../fr3_sharpa/README.md#recording-format) |

The [selector](../infra/lerobot.py) uses `task_id` in `meta/episode_sources.jsonl` to find episodes. The LeRobot `task_index` identifies an instruction. A benchmark task can have many such instructions. Preparation checks each instruction against `tasks.jsonl`, `episodes.jsonl` and the task index in every Parquet row.

## Download only what you need

The [dataset](https://huggingface.co/datasets/RLinf/RUABench) is public. Activate the [launcher](../upstream_deps/README.md#launcher-and-pinned-sources) and run from the repository root. Change `panda_gripper` to `dual_arx5_gripper` or `fr3_sharpa` for another robot.

```bash
export RUA_DATA="$PWD/ruabench"
python -m infra.download panda_gripper --smoke
# Or download the complete task, including all its parameterized instructions
python -m infra.download panda_gripper --task C-TR-01
```

Choose **one** download mode. Add `--dry-run` to preview the requested selection without transferring files.

| Mode | What it downloads |
| --- | --- |
| `--smoke` | One [reference recording](validation.md#reference-smoke-trajectories) |
| `--task C-TR-01 --task C-TR-02` | Every scene for the named tasks on the selected robot |
| `--all` | Every task for that robot. Check free space first. The [public dataset](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data-lerobot-v2.1) has 3,840 Panda, 1,560 dual ARX5 and 864 Wave01 recordings. |

LeRobot downloads fetch the robot's five metadata files and only the selected Parquet files and videos. The launcher pins one Hub commit and records checksums in `data-lerobot-v2.1/<robot-folder>.json`. Downloads to the same robot folder run one at a time. Other robot folders can download in parallel. If a download stops early, rerun the same command. Preparation checks the selected files against the manifest and rejects unfinished episodes.

You can also prepare a standalone local robot folder. The launcher identifies existing files by size and modification time. When adding recordings with `infra.download`, it checks the local metadata against the pinned release, verifies existing files in the requested selection and downloads only missing files. Other local episodes keep their original file information. Use a new snapshot root when changing revisions.

`prepare` and `run` select local episodes. Repeat `--task` and narrow the selection with `--scene`, `--seed` or `--limit` (per task). Without filters, `--smoke` uses the exact reference recording and full mode uses all local recordings. With filters, smoke mode defaults to one episode per selected task and to the reference task if no task is named. Use a fresh output and cache when changing selections or formats. Later stages read the saved format in `input.json`. Workspaces created before format selection use HDF5.

`infra.replay` accepts the same `--format` option. It predicts one action chunk from the first observation of the reference recording. This requires the 20 Hz data only. Set `RUA_DATA_FORMAT` to choose the default for download, prepare, run and replay. Train, export and infer ignore this variable and reject an explicit `--format` that conflicts with the saved workspace.

## Gripper conversion

The three gripper models share a [CPU adapter](../shared/gripper/lerobot.py). For LeRobot input, set up its environment from the repository root.

```bash
uv venv --python 3.12 .venv-data
export RUA_DATA_PYTHON="$PWD/.venv-data/bin/python"
uv pip install --python "$RUA_DATA_PYTHON" pyarrow==20.0.0 numpy==1.26.4 av==17.0.0
```

After downloading the Panda reference episode, check the conversion without loading a model.

```bash
python -m infra panda_gripper pi05 prepare --smoke --data-only --output runs/conversion
```

Inspect `runs/conversion/smoke/panda_gripper/pi05/episodes.jsonl` for the selection. In `lerobot/<task>/`, the adapter numbers episodes and language IDs locally, writes numeric Parquet columns (`state`, `actions`, timestamps and indices), and links the published MP4s. The mapping in `episode_sources.jsonl` preserves the original episode index and instruction.

Keep the source videos at the same paths on every host. The adapter checks that each cached video points to the original episode and camera before reuse. Use `--lerobot-dir` to share this prepared cache across gripper models for an identical selection. Point `--data` at the source snapshot.

For LeRobot inputs, the gripper adapter and GR00T converters record SHA-256 checksums of the generated Parquet files and metadata in `checksums.json`. If the cache has changed or predates these checksums, run `prepare` with a fresh `--output` and, if shared, a fresh `--lerobot-dir`. The source recordings can stay in place.

| Robot | Front | Wrist |
| --- | --- | --- |
| Panda | `agentview → image` | `wrist → wrist_image` |
| Dual ARX5 | `agentview → cam_high` | `wrist_left → cam_left_wrist`, `wrist_right → cam_right_wrist` |

For released weights, continue with the [model setup](../README.md#run-a-released-policy). Before training, run `prepare` without `--data-only` to build the model's training inputs and statistics.

## Original HDF5 recordings

Pass `--format hdf5` to download and prepare the [original release](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data) under `data/<robot-folder>/`. Keep the original `<task>/<scene>/episode_<index>_seed_<seed>/` or `<task>/<scene>/seed_<seed>/` names, including leading zeros. The separate light and lossless HDF5 + MP4 releases are outside this format.

```bash
python -m infra.download panda_gripper --format hdf5 --smoke
```

The original [gripper converter](../shared/gripper/data.py) uses the pinned LeRobot writer. If you already installed [OpenPI](../upstream_deps/README.md#openpi) with this writer, run `export RUA_DATA_PYTHON="$RUA_OPENPI_PYTHON"` and skip the installation below. Otherwise, create the converter environment from the repository root.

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

Prepare the HDF5 episode in a separate output directory.

```bash
python -m infra panda_gripper pi05 prepare --format hdf5 --smoke --data-only --output runs/hdf5
```

The converter reads synchronized RGB frames from `observations/images`, measured `observations/qpos`, absolute `action` targets and the recorded instruction in `trajectory.hdf5`. Keep the accompanying MP4 files for review and checksum verification. Each camera must contain one 640 × 480 RGB image per 20 Hz observation. The 200 Hz control trace is separate.

The converter checks the robot, task, scene, seed, sample count, timestamps and command semantics. An eligible episode has `outcome=success`, score 100 and a single terminal flag on the last frame. Joint angles are in radians and finger gaps in metres. Physical arm names determine the output order even when a recording lists the right arm first. Wrist cameras stay tied to the named arms.

The example creates `runs/hdf5/smoke/panda_gripper/pi05/`. Check `episodes.jsonl` for the raw selection and `lerobot/<task>/episode_sources.jsonl` for the mapping from source paths, SHA-256 digests and recorded instructions to LeRobot episode and language IDs. Each Parquet episode contains float32 `state` and `actions` plus RGB images.

The writer checks state, actions, timestamps and frame IDs after saving. It compares the trajectory checksum with the release manifest when supplied. Rerunning `prepare` can reuse the same source episodes. Choose a fresh `--output` if the data or selection changes.
