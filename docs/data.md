# Preparing RUABench data

The default input is [RUABench LeRobot v2.1](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data/RUABench_lerobot_v21_video) (`--format lerobot-v21`). Each robot has one dataset with a Parquet file per episode and a lossless MP4 per camera and episode. Set `RUA_DATA` to the snapshot root to share one directory across formats. You can also point it at `data/`, the selected format folder (e.g. `data/RUABench_lerobot_v21_video/`) or the robot folder inside it. See [HDF5 with external videos](#hdf5-with-external-videos) and [original HDF5 recordings](#original-hdf5-recordings) for other inputs.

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
| `--all` | Every task for that robot. Check free space first. The [public dataset](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data/RUABench_lerobot_v21_video) has 3,840 Panda, 1,560 dual ARX5 and 864 Wave01 recordings. |

LeRobot downloads fetch the robot's five metadata files and only the selected Parquet files and videos. For the three video releases, the first download records the Hub revision in the robot's manifest. Later downloads in the same directory use that revision, even when `main` changes. Use a separate snapshot root to fetch a newer release.

Downloads to the same robot folder run one at a time. If a transfer stops, rerun the same command. The launcher checks file sizes and keeps incomplete episodes out of preparation. You can also prepare a standalone local robot folder. When adding episodes, keep the existing files in place and use the same release.

`prepare` and `run` select local episodes. Repeat `--task` and narrow the selection with `--scene`, `--seed` or `--limit` (per task). Without filters, `--smoke` uses the exact reference recording and full mode uses all local recordings. With filters, smoke mode defaults to one episode per selected task and to the reference task if no task is named. Use a fresh output and cache when changing selections or formats. Later stages read the saved format in `input.json`. Workspaces created before format selection use HDF5.

`infra.replay` accepts the same `--format` option. It predicts one action chunk from the first observation of the reference recording. This requires the 20 Hz data only. Set `RUA_DATA_FORMAT` to choose the default for download, prepare, run and replay. Train, export and infer ignore this variable and reject an explicit `--format` that conflicts with the saved workspace.

## Gripper conversion

The three gripper models share a [CPU adapter](../shared/gripper/lerobot.py). For LeRobot or HDF5 with external videos, set up its environment from the repository root.

```bash
uv venv --python 3.12 .venv-data
export RUA_DATA_PYTHON="$PWD/.venv-data/bin/python"
uv pip install --python "$RUA_DATA_PYTHON" pyarrow==20.0.0 numpy==1.26.4 av==17.0.0 h5py==3.13.0
```

After downloading the Panda reference episode, check the conversion without loading a model.

```bash
python -m infra panda_gripper pi05 prepare --smoke --data-only --output runs/conversion
```

Inspect `runs/conversion/smoke/panda_gripper/pi05/episodes.jsonl` for the selection. In `lerobot/<task>/`, the adapter numbers episodes and language IDs locally, writes numeric Parquet columns (`state`, `actions`, timestamps and indices), and links the published MP4s. The mapping in `episode_sources.jsonl` preserves the source path, recorded instruction and original LeRobot index when available.

Keep the source videos at the same paths on every host. The adapter checks that each cached video points to the original episode and camera before reuse. Use `--lerobot-dir` to share this prepared cache across gripper models for an identical selection. Point `--data` at the source snapshot.

The launcher records file sizes and modification times so it can reuse a selection without rereading entire videos. Keep source files and prepared caches unchanged. If you replace a recording, use a fresh `--output` and, for a shared cache, a new `--lerobot-dir`.

| Robot | Front | Wrist |
| --- | --- | --- |
| Panda | `agentview → image` | `wrist → wrist_image` |
| Dual ARX5 | `agentview → cam_high` | `wrist_left → cam_left_wrist`, `wrist_right → cam_right_wrist` |

For released weights, continue with the [model setup](../README.md#run-a-released-policy). Before training, run `prepare` without `--data-only` to build the model's training inputs and statistics.

## HDF5 with external videos

Use the same format for download and preparation. Each release can be used independently. Set `RUA_DATA` to the snapshot root as above.

| Format | Snapshot folder | Camera video |
| --- | --- | --- |
| `hdf5-lossless` | [data/RUABench_hdf5_video/](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data/RUABench_hdf5_video) | Lossless RGB H.264 |
| `hdf5-light` | [data/RUABench_hdf5_video_compressed/](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data/RUABench_hdf5_video_compressed) | YUV 4:2:0 H.264, decoded pixels may differ |

```bash
python -m infra.download panda_gripper --format hdf5-lossless --smoke
python -m infra panda_gripper pi05 prepare --format hdf5-lossless --smoke --data-only --output runs/lossless

python -m infra.download dual_arx5_gripper --format hdf5-light --task B-COFFEE-01
python -m infra dual_arx5_gripper gr00t prepare --format hdf5-light --task B-COFFEE-01 --output runs/light
python -m infra dual_arx5_gripper gr00t train --output runs/light
```

Keep `trajectory.hdf5`, `external.mp4` and `wrist.mp4` together under `<robot-folder>/<task>/<scene>/<episode>/`. Dual ARX5 uses `wrist_left.mp4` and `wrist_right.mp4`. The downloader records the revision and file sizes in `<layout>/<robot-folder>.json`. Keep the source files available on every training host.

The adapters read `observations/qpos`, `action` and the recorded `instruction` from HDF5. Each row corresponds to a frame in every camera video. Training does not require `control/`, `final_observation/` or embedded images. The [gripper adapter](../shared/gripper/hdf5_video.py) writes the same numeric columns as the LeRobot input, samples up to 16 frames per camera for channel statistics and links the original MP4s without re-encoding. The sampled channel statistics can differ from those published with LeRobot. The linked videos retain their original pixels.

Both HDF5 layouts use the recorded joint order and numeric values in `observations/qpos` and `action`. The text of `state_semantics` and `action_semantics` is optional. [Wave01](../fr3_sharpa/README.md#recording-format) uses the same 29 active joints and model-specific caches as for LeRobot.

## Original HDF5 recordings

Pass `--format hdf5` to download and prepare the [original release at `9e2ee2a`](https://huggingface.co/datasets/RLinf/RUABench/tree/9e2ee2ae2046d79d08cd3eb7724f62dfe2aee7cc/data) under `data/<robot-folder>/`. The downloader pins this commit because the original recordings are no longer on `main`. Keep the original `<task>/<scene>/episode_<index>_seed_<seed>/` or `<task>/<scene>/seed_<seed>/` names, including leading zeros.

```bash
python -m infra.download panda_gripper --format hdf5 --smoke
```

You can continue using older local snapshots whose `<robot-folder>.json` lists `main`. New downloads of the original recordings use the pinned release.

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

The gripper converter reads synchronized RGB frames from `observations/images`, measured `observations/qpos`, absolute `action` targets and the recorded instruction in `trajectory.hdf5`. Each camera must contain one 640 × 480 RGB image per 20 Hz observation. The accompanying MP4 files are useful for review. The 200 Hz control trace is separate.

The converter checks the robot, task, scene, seed, sample count and timestamps. An eligible gripper episode has `outcome=success`, score 100 and a single terminal flag on the last frame. Joint angles are in radians and finger gaps in metres. Physical arm names determine the output order even when a recording lists the right arm first. Wrist cameras stay tied to the named arms.

The example creates `runs/hdf5/smoke/panda_gripper/pi05/`. Check `episodes.jsonl` for the raw selection and `lerobot/<task>/episode_sources.jsonl` for the mapping from source paths and recorded instructions to LeRobot episode and language IDs. Each Parquet episode contains float32 `state` and `actions` plus RGB images.

The writer checks state, actions, timestamps and frame IDs after saving. Rerunning `prepare` can reuse the same source episodes. Choose a fresh `--output` if the data or selection changes.
