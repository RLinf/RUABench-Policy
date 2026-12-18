# Dual ARX5 grippers · π0.5

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Shared implementation](../../shared/gripper/openpi.py)

[Dual ARX5 overview](../README.md) · [Repository setup](../../README.md)

OpenPI reads `cam_high`, `cam_left_wrist` and `cam_right_wrist` as CHW uint8 RGB images. Each **50 × 14** prediction lists the left arm first, then the right. Each arm has six angles in radians and one gap in metres. The JAX recipe uses arm deltas from the first state, absolute gaps and `q01`/`q99` normalization. Inference returns absolute targets at 20 Hz.

## Setup

Use the [OpenPI environment](../../upstream_deps/README.md#openpi) and [CPU converter](../../docs/data.md#gripper-conversion). OpenPI uses the PaliGemma tokenizer. For offline use, prefill its cache on a connected host.

```bash
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
mkdir -p "$OPENPI_DATA_HOME/big_vision"
curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
```

## Inference with released weights

Run from the repository root with the launcher active.

```bash
python -m infra.replay dual_arx5_gripper/pi05
```

The launcher downloads the [official checkpoint](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/dual_arx5_gripper/pi05) to `./ruabench/ckpt/dual_arx5_gripper/pi05` by default, verifies the files and converts one `B-COFFEE-01` recording. It prepares the Orbax `params/` and `assets/ruabench-arx5-pi05-h50/norm_stats.json` together. Keep the download and prepared files in place.

Check `runs/replay.*/smoke/dual_arx5_gripper/pi05/inference.json` for `shape: [50, 14]` and `execute_steps: 50`.

The first prediction includes JAX compilation. Match XLA settings when [comparing predictions](../../docs/validation.md#comparing-predictions-across-processes).

## Training

Choose one initialization. Both start a fresh optimizer.

**Base model.** Download the π0.5 parameters with `gsutil`.

```bash
export RUA_PI05_BASE_PARAMS="$PWD/.cache/backbones/pi05_base/params"
mkdir -p "$RUA_PI05_BASE_PARAMS"
gsutil -m cp -r 'gs://openpi-assets/checkpoints/pi05_base/params/*' "$RUA_PI05_BASE_PARAMS/"
```

**Fine-tune the public checkpoint.** Capture the prepared path without running inference.

```bash
WEIGHTS=$(python -m infra.replay dual_arx5_gripper/pi05 --weights-only)
export RUA_PI05_BASE_PARAMS="${WEIGHTS:?Checkpoint preparation failed}/params"
```

### Smoke training

The single-GPU default exceeded 24 GB during initialization. On four RTX 4090s, use one sample per GPU with FSDP and allow paging into host RAM. Reserve enough host memory and use a fresh output directory. This changes only the [smoke profile](../../docs/validation.md#multi-gpu-smoke-training).

```bash
export RUA_DATA="$PWD/ruabench"
python -m infra.download dual_arx5_gripper --smoke
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m infra dual_arx5_gripper pi05 prepare --smoke --output runs/demo
CUDA_VISIBLE_DEVICES=0,1,2,3 TF_FORCE_UNIFIED_MEMORY=1 XLA_PYTHON_CLIENT_MEM_FRACTION=1.30 \
  python -m dual_arx5_gripper.pi05.train --smoke --smoke-gpus 4 --output runs/demo
python -m infra dual_arx5_gripper pi05 export --smoke --output runs/demo
python -m dual_arx5_gripper.pi05.infer --smoke --output runs/demo
```

OpenPI updates all parameters twice and numbers saves from zero. The final checkpoint directory is `1`. On a single GPU with sufficient memory, use `python -m infra dual_arx5_gripper pi05 run --smoke --output runs/single` instead.

### Multi-host training

The dual-arm config uses eight FSDP devices. Train on 4 × 8 GPUs for 60,000 steps with global batch 256, EMA 0.99 and saves every 1,000 steps. AdamW warms up to `2.5e-5` in 1,000 steps and decays to `2.5e-6` by step 30,000.

**Prepare once on one host.** Use a fresh shared output path mounted identically on all hosts. The download below fetches all tasks for this robot. Skip it if you have a complete snapshot or [select tasks](../../docs/data.md#download-only-what-you-need) for a smaller run.

```bash
unset RUA_LEROBOT_DIR
export RUA_DATA="$PWD/ruabench"
python -m infra.download dual_arx5_gripper --all
python -m infra dual_arx5_gripper pi05 prepare --output runs/full-training
```

**Train on every host.** Use the same tokenizer and `RUA_PI05_BASE_PARAMS`. Set `MASTER_ADDR` to the rank 0 address and `NODE_RANK` to a unique rank from 0 to 3.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
OPENPI_JAX_COORDINATOR="${MASTER_ADDR:?}:29626" OPENPI_JAX_PROCESS_COUNT=4 \
OPENPI_JAX_PROCESS_ID="${NODE_RANK:?}" XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -m infra dual_arx5_gripper pi05 train --output runs/full-training
```

**Export and infer on one host** after all workers finish.

```bash
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m infra dual_arx5_gripper pi05 export --output runs/full-training
python -m infra dual_arx5_gripper pi05 infer --output runs/full-training
```

For [RUABench evaluation](https://github.com/RLinf/RUABench/tree/main/policy/vla/pi05), use the checkpoint directory from `export.json`, `--contract policy/vla/pi05/arx5_dual_14dof.yaml` and port 8780. For `--openpi-config`, read the registered `name` from `recipe()` in the upstream `src/openpi/training/*/arx5.py` module.
