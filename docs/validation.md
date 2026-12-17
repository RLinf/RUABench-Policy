# Verifying Data Preparation, Training, and Inference

Each of the eight embodiment-model recipes writes stage artifacts under `<output>/<smoke|full>/<embodiment>/<model>/`. Use the [released-policy commands](../README.md#run-a-released-policy) to check data conversion and one native prediction. A training smoke test uses `run --smoke` with a fresh output directory. It also requires optimizer updates, checkpoint export and a new inference process using **that training run's checkpoint**.

## Reference smoke trajectories

Smoke checks pull from the [pinned RUABench dataset release](https://huggingface.co/datasets/RLinf/RUABench/tree/9ce114c78024c1b47702dbff50fa52e2c0382135/data):

| Embodiment | Default `--smoke` trajectory | Frames | Predicted chunk (`H × D`) |
| --- | --- | ---: | --- |
| `panda_gripper` | `C-TR-01/warehouse/episode_000001_seed_000000` | 1,151 | `50 × 8` (π0.5), `16 × 8` (GR00T), `32 × 8` (FastWAM) |
| `dual_arx5_gripper` | `B-COFFEE-01/home/seed_000000` | 2,070 | `50 × 14` (π0.5), `16 × 14` (GR00T), `32 × 14` (FastWAM) |
| `fr3_sharpa` | `W-U08/warehouse/episode_000001_seed_000000` | 401 | `25 × 29` (π0.5), `25 × 29` (GR00T) |

For π0.5 and GR00T smoke checks, training can initialize either from base weights or from the [released SFT checkpoints](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73) (`pi05_rbench_jax_60000`, `pi05_rbench_dual_jax_60000`, `gr00t-n17-rbench-refresh-32tasks-100k`, `gr00t-n17-rbench-dual-arx5-b1280-40k`, `pi05-dexhand-8tasks-12k`, `gr00t-n17-dexhand-8tasks-42k`) with fresh optimizers. FastWAM initializes from [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e).

## GPU memory and launch scope

The released models can each run one prediction on a 24 GB RTX 4090. Training has a different memory budget. The smoke profiles keep the upstream model sizes and trainable components.

- With the one-device gripper π0.5 smoke profile, XLA reported about 50 GiB for the input and output buffers of training state initialization on both robots. Allow extra memory for the training step.
- Wave01 π0.5 ran out of memory during distributed initialization. The pinned trainer uses FP32 with DDP and ZeRO-1. Its 3.35 billion trainable parameters and their gradients alone require about 25 GiB **per GPU**. Additional 24 GB cards cannot hold these replicas. Use GPUs with more memory for this recipe.
- Wave01 GR00T ran out of memory in the first backward pass on one RTX 4090. The [six-GPU example](../fr3_sharpa/gr00t/README.md#training) completed two optimizer updates using DeepSpeed ZeRO-2.
- FastWAM fine-tunes both experts. On six RTX 4090s, gathering the entire model for the first forward pass exhausted GPU memory. The smoke profile shards linear layers individually with RLinf FSDP2. The full profile uses the upstream wrapping policy. Allow about 60 GiB for a three-step distributed checkpoint plus space for the exported bundle. See [the six-GPU commands](../README.md#run-individual-stages).
- Run a full multi-host job as separate stages. Use the model guide for host and GPU counts. A `run` launched independently on every host would have each host preparing the same output directory.

## Multi-GPU smoke training

Use `--smoke-gpus N` with `train --smoke` or `run --smoke` on one host. It assigns one example per GPU and writes the effective training configuration to `train-recipe.json` in the run directory. The source recipe and full training schedule stay unchanged. If you set `CUDA_VISIBLE_DEVICES`, list exactly N distinct allocated devices. Otherwise the trainer uses devices 0 through N−1.

The examples below assume the [model environments](../third_party/README.md), the reference episode and the indicated model files are available. They use 24 GB RTX 4090 cards. Choose a fresh output directory for a repeat run.

### Gripper π0.5 on four GPUs

For this memory-constrained example, use one FSDP group of four and allow JAX to page into system RAM. Reserve sufficient host memory. These settings can slow training. The example warm-starts from the [Panda release](../panda_gripper/pi05/). To use dual ARX5, change `body` to `dual_arx5_gripper` and the parameter directory to `pi05_rbench_dual_jax_60000/params`.

```bash
body=panda_gripper
export RBENCH_PI05_BASE_PARAMS=/models/sft-ckpt/pi05_rbench_jax_60000/params
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_VISIBLE_DEVICES=0
python -m rua_policy "$body" pi05 prepare --smoke --output runs/pi-multi
CUDA_VISIBLE_DEVICES=0,1,2,3 TF_FORCE_UNIFIED_MEMORY=1 XLA_PYTHON_CLIENT_MEM_FRACTION=1.30 \
  python -m rua_policy "$body" pi05 train --smoke --smoke-gpus 4 --output runs/pi-multi
python -m rua_policy "$body" pi05 export --smoke --output runs/pi-multi
XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true" \
  python -m rua_policy "$body" pi05 infer --smoke --output runs/pi-multi
```

### Gripper GR00T on two GPUs

Use the [N1.7 base model](../panda_gripper/gr00t/README.md#training) and [Cosmos](../third_party/README.md#cosmos-backbone). The multi-GPU trainer uses DeepSpeed ZeRO-2. Expandable segments reduce fragmentation during the first AdamW step. To run dual ARX5, substitute `dual_arx5_gripper` for `panda_gripper`.

```bash
export GR00T_MODEL=/models/GR00T-N1.7-3B
export GR00T_COSMOS_ROOT=/models
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m rua_policy panda_gripper gr00t run --smoke --smoke-gpus 2 --output runs/gr00t-multi
```

## Stage verification checklist

The table covers a training run. For gripper inference with existing weights, `prepare --data-only` stops after the verified LeRobot conversion. It skips model-specific training artifacts and statistics. Run a regular `prepare` before training. For a released FastWAM bundle, `exported_weights_match_dcp` is `null` unless the local distributed checkpoint was exported in this run.

Use the logs and saved files to check training updates. The launcher checks input and output contracts. Inspect optimizer state and parameter changes separately. A finite prediction on a recorded observation does not measure task success.

| Stage | Artifacts under `<work>/` | Pass condition |
| --- | --- | --- |
| `prepare` | `input.json`, `episodes.jsonl`, `prepare.log`, `prepared.json` (`mixed/prepared.json` for gripper GR00T), converted dataset | For downloads with a manifest, the dataset revision and file hashes match. Check camera frames, 20 Hz timestamps, joint order and recorded instructions. Verify that the training loader can read the selected data. |
| `train` | `train.log` (or `train.<rank>.log` when a host rank is set), `trained.json`, checkpoint directory | Loss and gradient/optimizer moments are finite, the target step checkpoint exists on disk, and trainable parameter tensors change relative to initialization. |
| `export` | `export.log`, `export.json`, packaged weights (`.pt` or `sdk/`) | Check the indexed files, `sha256` and `bytes`. Also keep any linked SDK resources, normalization statistics and text caches required by the model. |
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

These tests verify CLI stage orchestration, unified `recipe.json` schemas, raw HDF5 validation, dual-arm joint canonicalization, FastWAM training/export contracts, and Wave01 SDK packaging without GPUs or network access.
