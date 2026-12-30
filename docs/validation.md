# Verifying Data Preparation, Training, and Inference

Each of the eight embodiment-model recipes writes stage artifacts under `<output>/<smoke|full>/<embodiment>/<model>/`. Use the [released-policy commands](../README.md#run-a-released-policy) to check data conversion and one native prediction. A training smoke test uses `run --smoke` with a fresh output directory. It also requires optimizer updates, checkpoint export and a new inference process using **that training run's checkpoint**.

## Reference smoke trajectories

All [input formats](data.md) select the same reference recordings. The paths below identify the source episodes in `meta/episode_sources.jsonl` for LeRobot v2.1 and the episode directories for each HDF5 release.

| Embodiment | Default `--smoke` trajectory | Frames | Predicted chunk (`H × D`) |
| --- | --- | ---: | --- |
| `panda_gripper` | `C-TR-01/warehouse/episode_000001_seed_000000` | 1,151 | `50 × 8` (π0.5), `16 × 8` (GR00T), `32 × 8` (FastWAM) |
| `dual_arx5_gripper` | `B-COFFEE-01/home/seed_000000` | 2,070 | `50 × 14` (π0.5), `16 × 14` (GR00T), `32 × 14` (FastWAM) |
| `fr3_sharpa` | `W-U08/warehouse/episode_000001_seed_000000` | 401 | `25 × 29` (π0.5), `25 × 29` (GR00T) |

Use [official weights](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt) for a single prediction. For a warm start, follow the model guide and use `--weights-only` to prepare the training input with verified statistics. FastWAM training initializes from [Wan2.2 TI2V](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B). Its published inference bundle does not include optimizer state.

## GPU memory and launch scope

The released models can each run one prediction on a 24 GB RTX 4090. Training has a different memory budget. The smoke profiles keep the upstream model sizes and trainable components.

- With the one-device gripper π0.5 smoke profile, XLA reported about 50 GiB for the input and output buffers of training state initialization on both robots. Allow extra memory for the training step.
- Wave01 π0.5 ran out of memory during distributed initialization. The pinned trainer uses FP32 with DDP and ZeRO-1. Its 3.35 billion trainable parameters and their gradients alone require about 25 GiB **per GPU**. Additional 24 GB cards cannot hold these replicas. Use GPUs with more memory for this recipe.
- Wave01 GR00T ran out of memory in the first backward pass on one RTX 4090. The [six-GPU example](../fr3_sharpa/gr00t/README.md#training) completed two optimizer updates using DeepSpeed ZeRO-2.
- FastWAM fine-tunes both experts. On six RTX 4090s, gathering the entire model for the first forward pass exhausted GPU memory. The smoke profile shards linear layers individually with RLinf FSDP2. The full profile uses the upstream wrapping policy. Allow about 60 GiB for a three-step distributed checkpoint plus space for the exported bundle. See [the six-GPU commands](../dual_arx5_gripper/fastwam/README.md#three-step-smoke-run).
- Run a full multi-host job as separate stages. Use the model guide for host and GPU counts. A `run` launched independently on every host would have each host preparing the same output directory.

## Multi-GPU smoke training

Use `--smoke-gpus N` with `train --smoke` or `run --smoke` on one host. It assigns one example per GPU and writes the effective training configuration to `train-recipe.json` in the run directory. The source recipe and full training schedule stay unchanged. If you set `CUDA_VISIBLE_DEVICES`, list exactly N distinct allocated devices. Otherwise the trainer uses devices 0 through N−1.

The commands below link to the setup and smoke steps for each recipe. They assume a single host with 24 GB RTX 4090s. Adjust GPU IDs to your allocation. Use a fresh output path per run.

| Recipe | GPUs | Training profile |
| --- | ---: | --- |
| π0.5 on [Panda](../panda_gripper/pi05/README.md#smoke-training) or [dual ARX5](../dual_arx5_gripper/pi05/README.md#smoke-training) | 4 | JAX FSDP with host memory paging |
| GR00T on [Panda](../panda_gripper/gr00t/README.md#smoke-training) or [dual ARX5](../dual_arx5_gripper/gr00t/README.md#smoke-training) | 2 | DeepSpeed ZeRO-2 with expandable allocator segments |
| FastWAM on [Panda](../panda_gripper/fastwam/README.md#three-step-smoke-run) or [dual ARX5](../dual_arx5_gripper/fastwam/README.md#three-step-smoke-run) | 6 | RLinf FSDP2 with linear layer sharding |
| [Wave01 GR00T](../fr3_sharpa/gr00t/README.md#training) | 6 | DeepSpeed ZeRO-2 |
| [Wave01 π0.5](../fr3_sharpa/pi05/README.md#training) | — | Needs more memory per GPU |

## Stage verification checklist

The table covers a training run. For gripper inference with existing weights, `prepare --data-only` stops after the verified LeRobot conversion. It skips model-specific training artifacts and statistics. Run a regular `prepare` before training. For a released FastWAM bundle, `exported_weights_match_dcp` is `null` unless the local distributed checkpoint was exported in this run.

Use the logs and saved files to check training updates. The launcher checks input and output contracts. Inspect optimizer state and parameter changes separately. A finite prediction on a recorded observation does not measure task success.

| Stage | Artifacts under `<work>/` | Pass condition |
| --- | --- | --- |
| `prepare` | `input.json`, `episodes.jsonl`, `prepare.log`, `prepared.json` (`mixed/prepared.json` for gripper GR00T), converted dataset | Selected recordings are complete and match the file sizes in the download manifest when available. Check camera frames, timestamps, joint order and recorded instructions. Verify that the training loader can read the selected data. |
| `train` | `train.log` (or `train.<rank>.log` when a host rank is set), `trained.json`, checkpoint directory | Loss and gradient/optimizer moments are finite, the target step checkpoint exists on disk, and trainable parameter tensors change relative to initialization. |
| `export` | `export.log`, `export.json`, indexed π0.5 or GR00T gripper directory, FastWAM `.pt` or Wave01 `sdk/` | Check the indexed files, `sha256` and `bytes`. Also keep any linked SDK resources, normalization statistics and text caches required by the model. |
| `infer` | `infer.log`, `inference.json` | A fresh process reloads the exported checkpoint without training state and predicts a finite `[H, D]` action chunk from a real recorded observation. For FastWAM runs with a local DCP, `exported_weights_match_dcp` must be `true` (zero-tolerance tensor and action parity). |

## Dataset and training notes

- **Dual-arm joint canonicalization.** Some raw `dual-arm-arx5` HDF5 recordings enumerate `arm_names` as `["right", "left"]`. The [converter](../shared/gripper/data.py) always canonicalizes both `state` and `actions` to **physical left arm (7-D) followed by physical right arm (7-D)** while keeping `cam_left_wrist` and `cam_right_wrist` aligned with their physical arms.
- **Source Panda final-frame label tolerance.** In the reference Panda recording, the final 20 Hz `action` label differs from the last 200 Hz physics control target by at most `0.000236 rad`. The converter preserves the official 20 Hz `action` labels verbatim.
- **Normalization statistics on small subsets.** Check `norm_stats.json` (OpenPI), `meta/stats.json` and `meta/relative_stats.json` (GR00T), `data/cache/statistics.json` (Wave01 π0.5), or `dataset_stats.json` (FastWAM). A single trajectory covers a narrow range of positions. Select a representative set for training. When replaying a released policy, use its own normalization statistics.
- **Short-run gradient diagnostics.** OpenPI and Wave01 π0.5 log per-step loss and gradient norms directly; FastWAM logs `train/loss`, `train/grad_norm`, and `train/optimizer_updates` to TensorBoard. GR00T can finish two updates before logging its first loss. Inspect the saved trainer step, parameter differences and optimizer state (including ZeRO shards when applicable). Check for finite moments and a nonzero second moment on trainable parameters.

## Comparing predictions across processes

Compare the same checkpoint, camera frames, ordered joint state, instruction and random seed on the same GPU. For gripper π0.5, two JAX processes can produce slightly different values with default GPU compilation settings. For strict comparisons, start **both** processes with the same XLA settings before importing JAX.

```bash
export XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true"
```

These flags are optional and can affect performance. The first JAX call also includes compilation time. FastWAM timing includes model loading and any missing prompt encoding. Use repeated calls after warm-up for latency measurements.

## CPU regression tests

```bash
uv pip install -e ".[test]"
python -m pytest -q
```

These tests verify pinned Git source downloads against a local fixture, offline cache integrity, CLI stage orchestration, unified `recipe.json` schemas, task selection from sparse LeRobot snapshots, download recovery, video links, recorded instructions, HDF5 conversion with embedded images or external videos, dual-arm joint canonicalization, FastWAM training/export contracts, and Wave01 SDK packaging without GPUs or network access.
