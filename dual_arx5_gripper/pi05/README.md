# Dual ARX5 grippers · π0.5

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Shared implementation](../../shared/gripper/openpi.py)

[Dual ARX5 overview](../README.md) · [Repository setup](../../README.md) · [OpenPI configuration](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/src/openpi/training/rbench/arx5.py)

OpenPI reads `cam_high`, `cam_left_wrist` and `cam_right_wrist` as CHW uint8 RGB images. Each **50 × 14** prediction lists the left arm first, then the right. Each arm has six angles in radians and one gap in metres. The JAX config `pi05_rbench_arx5` uses arm deltas from the first state, absolute gaps and `q01`/`q99` normalization. Inference returns absolute targets at 20 Hz.

## Setup

[Activate the launcher and download one recording](../README.md#start-with-one-recording). Set up [OpenPI](../../upstream_deps/README.md#openpi) and the [CPU converter](../../docs/data.md#gripper-conversion) in the same shell.

OpenPI downloads its tokenizer on first use. For offline runs, populate the cache on a connected host and copy it to each host.

```bash
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$HOME/.cache/openpi}"
mkdir -p "$OPENPI_DATA_HOME/big_vision"
curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
```

## Inference with released weights

Keep `params/` and `assets/rbench-dual-pi05-h50/norm_stats.json` together in the [released checkpoint](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/pi05_rbench_dual_jax_60000).

```bash
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
hf download Nuoya/sft-ckpt --revision 971465930aed4f34c71ffd139f3cb6fa49ff2f73 \
  --include 'pi05_rbench_dual_jax_60000/*' --local-dir /models/sft-ckpt
python -m infra dual_arx5_gripper pi05 prepare --data-only --smoke --output runs/replay
XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true" \
  python -m infra dual_arx5_gripper pi05 infer --smoke --output runs/replay \
  --checkpoint /models/sft-ckpt/pi05_rbench_dual_jax_60000
```

For the first frame, check that `shape` is `[50, 14]` in `runs/replay/smoke/dual_arx5_gripper/pi05/inference.json`. The first call includes JAX compilation. Match XLA flags when [comparing predictions](../../docs/validation.md#comparing-predictions-across-processes).

## Training

The [upstream training recipe](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/docs/rbench/training.md) starts from π0.5 base. Cache it with `gsutil`. To fine-tune the release instead, skip this block and set `RBENCH_PI05_BASE_PARAMS` to `/models/sft-ckpt/pi05_rbench_dual_jax_60000/params`. Either choice starts a fresh optimizer.

```bash
export RBENCH_PI05_BASE_PARAMS=/models/pi05_base/params
mkdir -p "$RBENCH_PI05_BASE_PARAMS"
gsutil -m cp -r 'gs://openpi-assets/checkpoints/pi05_base/params/*' "$RBENCH_PI05_BASE_PARAMS/"
```

### Smoke training

The single-GPU default exceeded 24 GB during initialization. On four RTX 4090s, use one sample per GPU with FSDP and allow paging into host RAM. Reserve enough host memory and use a fresh output directory. This changes only the [smoke profile](../../docs/validation.md#multi-gpu-smoke-training).

```bash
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
python -m infra.download dual_arx5_gripper --all
python -m infra dual_arx5_gripper pi05 prepare --output runs/full-training
```

**Train on every host.** Use the same tokenizer and `RBENCH_PI05_BASE_PARAMS`. Set `MASTER_ADDR` to the rank 0 address and `NODE_RANK` to a unique rank from 0 to 3.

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

For [RUABench evaluation](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst), pass the checkpoint directory from `export.json` to `policy.vla.pi05.server` with `--checkpoint`, `--openpi-config pi05_rbench_arx5`, `--bimanual`, `--contract policy/vla/pi05/arx5_dual_14dof.yaml` and port 8780.
