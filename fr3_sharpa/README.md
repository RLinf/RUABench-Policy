# FR3 + Sharpa Wave01 (`fr3_sharpa`)

[Repository Overview](../README.md) · [Environment Setup](../third_party/README.md) · [Wave01 Data Format](../data/fr3_sharpa/README.md) · [Verification Guide](../docs/validation.md)

Single-arm Franka Research 3 (7 arm joints) paired with a 22-DoF Sharpa Wave01 dexterous hand. Both policies consume external and right-wrist RGB views, a measured 29-joint state in radians (`SharpaDex-v1.0` active columns `29:58`), and the task instruction at **20 Hz**, predicting **25 × 29** absolute joint targets in radians (with an 8-step downstream execution window).

| Model | Recipe | Prediction (`H × D`) | Base weights | Full training schedule | Released SFT weights |
| --- | --- | --- | --- | --- | --- |
| [π0.5](pi05/README.md) | [`recipe.json`](pi05/recipe.json) | `25 × 29` | Converted RLinf π0.5 | 14,000 steps (eval snapshot at 12,000) · batch 512 · 4 × 8 GPUs | `Nuoya/sft-ckpt/pi05-dexhand-8tasks-12k` |
| [GR00T N1.7](gr00t/README.md) | [`recipe.json`](gr00t/recipe.json) | `25 × 29` | `GR00T-N1.7-3B` | 42,200 scheduled steps (`stop_after=42000`) · batch 512 · 4 × 8 GPUs | `Nuoya/sft-ckpt/gr00t-n17-dexhand-8tasks-42k` |

## Setup

Follow the [environment setup](../third_party/README.md) to fetch the pinned `dexhand`, `dexjoco`, `wave_rlinf`, or `wave_gr00t` repositories and read the [Wave01 recording contract](../data/fr3_sharpa/README.md). Keep the two model virtual environments separate; each requires `h5py`, `numpy`, OpenCV, and Pillow for data staging and native inference.

Configure the [Wave01 π0.5 environment](pi05/README.md) or [Wave01 GR00T N1.7 environment](gr00t/README.md) before running. Download the 401-frame `W-U08` recording from the repository root.

```bash
export RUA_DATA=/datasets/RUABench
python -m rua_policy.download fr3_sharpa --smoke
```

## Inference from a published checkpoint

Follow the [π0.5 12k](pi05/README.md#published-checkpoint) or [GR00T 42k](gr00t/README.md#published-checkpoint) commands. They run `prepare`, `export` and `infer` without training. `export` combines the published weights with the pinned inference code and creates a local SDK. Keep the source directories accessible because the SDK uses symlinks.

The prediction in `inference.json` contains all 25 steps in checkpoint joint order. The first observation uses the recording's episode seed, also saved as `inference_seed`. RUABench's evaluation client reorders the joints, applies the hand limits and executes the first 8 steps.

## Smoke training and native inference

Set the model's training environment variables first. Replace `pi05` with `gr00t` for GR00T and use a fresh output directory for each run.

```bash
python -m rua_policy fr3_sharpa pi05 run --smoke --output runs/demo
```

For step-by-step execution, replace `run` with an individual stage.

| Stage | Output & behavior |
| --- | --- |
| `prepare` | Validates the selected recordings, builds the model's dataset cache and statistics, saves `data/sample.npz` from the first frame, and checks one training sample per task with the upstream loader. |
| `train` | Runs two real optimizer updates in `--smoke` mode (single-GPU `--diagnostic` mode for π0.5) and records the saved checkpoint in `trained.json`. |
| `export` | Assembles a local SDK under `<work>/sdk/<checkpoint_name>` with weights, inference entry points (`JointPolicy` or `WavePolicy`), and `joints.json`. The path is recorded in `export.json`. |
| `infer` | Reloads the exported SDK bundle natively on `sample.npz` and writes the verified **25 × 29** radians prediction and latency to `inference.json`. |

## Full multi-node schedule

Omit `--smoke` and run `prepare` once on shared storage. Launch `train` on every node pointing to the same `--output` directory. Default cluster settings use 4 nodes × 8 GPUs with global batch 512 (`NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`, `RUA_WAVE_GPUS_PER_NODE`). Full π0.5 training requires at least 2 GPUs in total, with global batch divisible by `world_size × RUA_WAVE_MICROBATCH` (default `16`).

After training completes, run `export` and `infer` once. By default `export` packages the final step recorded in `trained.json`; pass `--checkpoint /path/to/training/checkpoint_012000` to `export` to package a specific step (such as the 12,000-step π0.5 snapshot), then hand off the exported `sdk/<name>` directory to [`RLinf/RUABench`](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) (`pi05-wave01` or `gr00t-wave01`) for Isaac Sim evaluation.
