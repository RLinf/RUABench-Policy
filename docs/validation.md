# Verifying Data Preparation, Training, and Inference

Each of the eight embodiment-model recipes writes stage artifacts under `<output>/<smoke|full>/<embodiment>/<model>/`. Use `--smoke` to validate environment setup, data conversion, gradient updates, checkpoint export, and native model inference on one reference trajectory before launching a multi-node training job.

## Reference smoke trajectories

Smoke checks pull from the [pinned RUABench dataset release](https://huggingface.co/datasets/RLinf/RUABench/tree/9ce114c78024c1b47702dbff50fa52e2c0382135/data):

| Embodiment | Default `--smoke` trajectory | Frames | Predicted chunk (`H × D`) |
| --- | --- | ---: | --- |
| `panda_gripper` | `C-TR-01/warehouse/episode_000001_seed_000000` | 1,151 | `50 × 8` (π0.5), `16 × 8` (GR00T), `32 × 8` (FastWAM) |
| `dual_arx5_gripper` | `B-COFFEE-01/home/seed_000000` | 2,070 | `50 × 14` (π0.5), `16 × 14` (GR00T), `32 × 14` (FastWAM) |
| `fr3_sharpa` | `W-U08/warehouse/episode_000001_seed_000000` | 401 | `25 × 29` (π0.5), `25 × 29` (GR00T) |

For π0.5 and GR00T smoke checks, training can initialize either from base weights or from the [released SFT checkpoints](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73) (`pi05_rbench_jax_60000`, `pi05_rbench_dual_jax_60000`, `gr00t-n17-rbench-refresh-32tasks-100k`, `gr00t-n17-rbench-dual-arx5-b1280-40k`, `pi05-dexhand-8tasks-12k`, `gr00t-n17-dexhand-8tasks-42k`) with fresh optimizers. FastWAM initializes from [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e).

## Stage verification checklist

The table covers a training run. For gripper inference with existing weights, `prepare --data-only` stops after the verified LeRobot conversion. It skips model-specific training artifacts and statistics. Run a regular `prepare` before training. For a released FastWAM bundle, `exported_weights_match_dcp` is `null` unless the local distributed checkpoint was exported in this run.

Use the logs and saved files to check training updates. The launcher checks input and output contracts. It does not compare every parameter or score a benchmark task.

| Stage | Artifacts under `<work>/` | Pass condition |
| --- | --- | --- |
| `prepare` | `input.json`, `episodes.jsonl`, `prepare.log`, `prepared.json` (`mixed/prepared.json` for gripper GR00T), converted dataset | Dataset revision and LFS SHA-256 digests match the manifest. Camera frames, 20 Hz timestamps, joint orders, and recorded instructions agree, and the native framework data loader reads a valid training batch. |
| `train` | `train.log`, `trained.json`, saved checkpoint directory | Loss and gradient/optimizer moments are finite, the target step checkpoint exists on disk, and trainable parameter tensors change relative to initialization. |
| `export` | `export.log`, `export.json`, packaged weights (`.pt` or `sdk/`) | Normalization statistics, modality processors, and weight files are non-empty, verified, and hashed (`sha256` and `bytes`). |
| `infer` | `infer.log`, `inference.json` | A fresh process reloads the exported checkpoint without training state and predicts a finite `[H, D]` action chunk from a real recorded observation. For FastWAM runs with a local DCP, `exported_weights_match_dcp` must be `true` (zero-tolerance tensor and action parity). |

## Dataset and training notes

- **Dual-arm joint canonicalization.** Some raw `dual-arm-arx5` HDF5 recordings enumerate `arm_names` as `["right", "left"]`. `rua_policy.gripper_data` always canonicalizes both `state` and `actions` to **physical left arm (7-D) followed by physical right arm (7-D)** while keeping `cam_left_wrist` and `cam_right_wrist` aligned with their physical arms.
- **Source Panda final-frame label tolerance.** In the reference Panda recording, the final 20 Hz `action` label differs from the last 200 Hz physics control target by at most `0.000236 rad`. The converter preserves the official 20 Hz `action` labels verbatim.
- **Normalization statistics on small subsets.** `prepare` computes `norm_stats.json` (OpenPI), `statistics.json` (GR00T / Wave01), or `dataset_stats.json` (FastWAM) from the selected episodes and binds those statistics to the exported checkpoint. A single `--smoke` trajectory produces very narrow state and action bounds suitable only for pipeline verification; when fine-tuning published weights for downstream deployment, select enough trajectories to cover the robot workspace.
- **Short-run gradient diagnostics.** OpenPI and Wave01 π0.5 log per-step loss and gradient norms directly; FastWAM logs `train/loss`, `train/grad_norm`, and `train/optimizer_updates` to TensorBoard. Because the upstream GR00T trainer's default logging interval (10 steps) exceeds a 2-step smoke run, inspect parameter diffs and `optimizer.pt` (`step == 2`, finite `exp_avg`, nonzero `exp_avg_sq`) when auditing two-step GR00T smoke updates.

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

These tests verify CLI stage orchestration, unified `recipe.json` schemas, raw HDF5 validation, dual-arm joint canonicalization, FastWAM training/export contracts, and Wave01 SDK packaging without GPUs or network access.
