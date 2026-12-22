# RUABench Policy

Train or replay eight policies on [official RUABench demonstrations](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data/RUABench_lerobot_v21_video). The [released checkpoints](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt) are public. Select a robot and model below. Each link opens its training and inference guide.

| Robot | π0.5 · VLA | GR00T N1.7 · VLA | FastWAM · WAM | Demonstrations |
| --- | --- | --- | --- | --- |
| [Panda](panda_gripper/) | [50 × 8](panda_gripper/pi05/) | [16 × 8](panda_gripper/gr00t/) | [32 × 8](panda_gripper/fastwam/) | 3,840 across 32 tasks |
| [Dual ARX5](dual_arx5_gripper/) | [50 × 14](dual_arx5_gripper/pi05/) | [16 × 14](dual_arx5_gripper/gr00t/) | [32 × 14](dual_arx5_gripper/fastwam/) | 1,560 across 13 tasks |
| [FR3 + Sharpa Wave01](fr3_sharpa/) | [25 × 29](fr3_sharpa/pi05/) | [25 × 29](fr3_sharpa/gr00t/) | — | 864 across 8 tasks |

Shapes are **predicted steps × action dimensions** at 20 Hz. Grippers execute the full prediction. Wave01 uses the first eight steps. The vision-language-action (VLA) models use OpenPI or GR00T. FastWAM is a world action model (WAM) with a Wan video backbone.

## Run a released policy

Use Linux, Bash, Git, [uv](https://docs.astral.sh/uv/), a CUDA GPU, FFmpeg with libx264 and storage that supports symlinks. Run all steps in the same shell. A single 24 GB GPU was sufficient for each reference prediction.

**1. Install the launcher.**

```bash
git clone https://github.com/RLinf/RUABench-Policy.git
cd RUABench-Policy
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e .
```

**2. Set up one model for your robot.** Follow the links in the matching cell from left to right, then return to step 3. Panda and dual ARX5 share environments for each model.

| Model | Panda or dual ARX5 | FR3 + Wave01 |
| --- | --- | --- |
| π0.5 | [Converter](docs/data.md#gripper-conversion) + [OpenPI](upstream_deps/README.md#openpi) | [PyTorch π0.5](fr3_sharpa/pi05/README.md#environment) |
| GR00T N1.7 | [Converter](docs/data.md#gripper-conversion) + [GR00T](upstream_deps/README.md#gr00t) + [Cosmos](upstream_deps/README.md#cosmos-backbone) | [Wave01 GR00T](fr3_sharpa/gr00t/README.md#environment) + [Cosmos](upstream_deps/README.md#cosmos-backbone) |
| FastWAM | [Converter](docs/data.md#gripper-conversion) + [FastWAM and Wan](panda_gripper/fastwam/README.md#published-weights-only) | — |

π0.5 fetches its tokenizer on demand. GR00T requires separate [Cosmos access](https://huggingface.co/nvidia/Cosmos-Reason2-2B) and `hf auth login`. FastWAM uses the Wan VAE, text encoder and tokenizer to encode the recorded instruction.

**3. Run one prediction.** Change the argument to any bundle below. The command downloads only the selected checkpoint and reference episode, verifies the files, converts the data, exports a Wave01 SDK when needed and runs native inference.

```bash
python -m infra.replay panda_gripper/pi05
```

| Robot | π0.5 | GR00T N1.7 | FastWAM |
| --- | --- | --- | --- |
| Panda | `panda_gripper/pi05` | `panda_gripper/gr00t` | `panda_gripper/fastwam` |
| Dual ARX5 | `dual_arx5_gripper/pi05` | `dual_arx5_gripper/gr00t` | `dual_arx5_gripper/fastwam` |
| FR3 + Wave01 | `fr3_sharpa/pi05` | `fr3_sharpa/gr00t` | — |

Weights are saved under `ruabench/ckpt/<bundle>/`. See [dataset formats](#dataset-formats) to choose the reference recording format.

The last line prints the result path and shape. Check `actions` and `execute_steps` in `runs/replay.*/smoke/<bundle>/inference.json`. This checks one recorded observation. For closed-loop evaluation, see [RUABench](https://github.com/RLinf/RUABench/tree/main/policy).

- Add `--weights-only` to download, verify and print the prepared checkpoint path without fetching an episode.
- Add `--local` to reuse cached files. Keep `ruabench/ckpt/`, the recording, tokenizer and model caches in place. New runs use separate output directories.
- Set `CUDA_VISIBLE_DEVICES` to select one free GPU. Use [the checkpoint guide](https://huggingface.co/datasets/RLinf/RUABench/blob/main/ckpt/README.md) for sizes and saved steps.

## Dataset formats

Use the same `--format` for `infra.download` and `prepare` or `run`. `infra.replay` accepts the same option.

| Recordings | Option | Snapshot folder |
| --- | --- | --- |
| [LeRobot v2.1 + lossless MP4](docs/data.md#download-only-what-you-need) (default) | `--format lerobot-v21` | `data/RUABench_lerobot_v21_video/` |
| [HDF5 + lossless MP4](docs/data.md#hdf5-with-external-videos) | `--format hdf5-lossless` | `data/RUABench_hdf5_video/` |
| [HDF5 + compressed MP4](docs/data.md#hdf5-with-external-videos) | `--format hdf5-light` | `data/RUABench_hdf5_video_compressed/` |
| [Original HDF5 with embedded images](docs/data.md#original-hdf5-recordings) | `--format hdf5` | `data/` (pinned Hub commit) |

The snapshot root defaults to `ruabench/`. Set `RUA_DATA` to change it. [Additional downloads](docs/data.md#download-only-what-you-need) reuse the recorded version for each robot and format.

To keep using the original HDF5 recordings with your existing commands, set the default once in your shell.

```bash
export RUA_DATA_FORMAT=hdf5
```

An explicit `--format` overrides `RUA_DATA_FORMAT`. Run `unset RUA_DATA_FORMAT` to return to LeRobot v2.1. The `train`, `export` and `infer` stages use the format saved by `prepare`.

## Fine-tune and evaluate

Open a model guide in the first table for base weights, [data selection](docs/data.md), training schedules and GPU requirements. Preview the four stages without downloading files or using a GPU.

```bash
python -m infra panda_gripper pi05 run --smoke --dry-run
```

`run` executes `prepare → train → export → infer`. Use a fresh `--output` for each run. `--smoke` uses a short schedule. Full training uses the selected local recordings and can require multiple hosts. [Check memory requirements](docs/validation.md#gpu-memory-and-launch-scope) before training.

[Source setup](upstream_deps/README.md) · [Environment variables](upstream_deps/README.md#environment-variables) · [Verify outputs](docs/validation.md#stage-verification-checklist) · [CPU tests](docs/validation.md#cpu-regression-tests)
