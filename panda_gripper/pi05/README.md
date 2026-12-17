# Panda gripper · π0.5

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Shared implementation](../../shared/gripper/openpi.py)

[Panda overview](../README.md) · [Repository setup](../../README.md) · [OpenPI configuration](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/src/openpi/training/rbench/panda.py)

OpenPI uses the JAX config `pi05_rbench_panda`. Panda uses external and wrist RGB images. Each of the **50 × 8** predicted steps contains seven arm angles in radians followed by one finger gap in metres. Training uses arm deltas from the start of the window, absolute gaps and `q01`/`q99` quantile normalization. The policy returns absolute targets at 20 Hz.

## Setup

Complete the [environment setup](../../third_party/README.md) and [download the reference recording](../README.md#start-with-one-recording). Keep `RUA_DATA`, `RUA_DATA_PYTHON` and `RUA_OPENPI_PYTHON` set in your shell.

OpenPI fetches `gs://big_vision/paligemma_tokenizer.model` on first use, including inference. For offline runs, populate the cache on a connected host and copy it to the same path on each training host.

```bash
export OPENPI_DATA_HOME="$HOME/.cache/openpi"
mkdir -p "$OPENPI_DATA_HOME/big_vision"
curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
```

## Inference with released weights

Sign in with `hf auth login` using an account with access to the [published checkpoint](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/pi05_rbench_jax_60000). Keep `params/` and `assets/rbench-pi05-mixed-v2-h50/norm_stats.json` together.

```bash
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
hf download Nuoya/sft-ckpt --revision 971465930aed4f34c71ffd139f3cb6fa49ff2f73 \
  --include 'pi05_rbench_jax_60000/*' --local-dir /models/sft-ckpt
python -m rua_policy panda_gripper pi05 prepare --data-only --smoke --output runs/replay
XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true" \
  python -m panda_gripper.pi05.infer --smoke --output runs/replay \
  --checkpoint /models/sft-ckpt/pi05_rbench_jax_60000
```

Inspect `runs/replay/smoke/panda_gripper/pi05/inference.json`. The first prediction includes JAX compilation.

The example fixes XLA autotuning and requests deterministic GPU operations for comparisons across fresh processes. Apply the same flags to both processes.

## Training

The [pinned training recipe](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/docs/rbench/training.md) starts from `gs://openpi-assets/checkpoints/pi05_base/params`. Set `RBENCH_PI05_BASE_PARAMS` to the local **params directory** for offline training. On a connected host, download the parameters once with `gsutil` (Google Cloud CLI). The `params/` from a released SFT checkpoint can also initialize a new fine-tuning run with a fresh optimizer.

```bash
export RBENCH_PI05_BASE_PARAMS=/models/pi05_base/params
mkdir -p "$RBENCH_PI05_BASE_PARAMS"
gsutil -m cp -r 'gs://openpi-assets/checkpoints/pi05_base/params/*' "$RBENCH_PI05_BASE_PARAMS/"
```

This single-GPU command needs enough memory for the full model, gradients, AdamW state and EMA. A 24 GB RTX 4090 ran out of memory during initialization. For smaller GPUs, see [multi-GPU smoke training](../../docs/validation.md#multi-gpu-smoke-training).

```bash
export RBENCH_PI05_BASE_PARAMS=/models/pi05_base/params
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m rua_policy panda_gripper pi05 run --smoke --output runs/demo
```

The smoke profile computes statistics from one trajectory and runs two full-parameter updates with batch 1, one FSDP device and no loader workers. The trainer indexes saves from zero, so the second update appears in checkpoint directory `1`.

### Multi-host training

The pinned Panda config defaults to two FSDP devices. This recipe follows the 32-GPU experiment and selects eight. The full schedule uses four hosts, batch 256, 60,000 steps, EMA 0.99 and saves every 1,000 steps. AdamW warms up for 1,000 steps to `2.5e-5` and decays to `2.5e-6` by step 30,000.

Download the desired tasks and run `prepare` once on shared storage. Without task filters the launcher uses every locally available episode for this embodiment.

```bash
python -m rua_policy panda_gripper pi05 prepare --output runs/full-training
```

Run the following on all four hosts with the same `MASTER_ADDR` and a distinct `NODE_RANK` from 0 through 3. Each host needs the same dataset, tokenizer, base parameters and output paths.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OPENPI_JAX_COORDINATOR="${MASTER_ADDR:?}:29626"
export OPENPI_JAX_PROCESS_COUNT=4
export OPENPI_JAX_PROCESS_ID="${NODE_RANK:?}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m panda_gripper.pi05.train --output runs/full-training
```

Once all hosts finish, run `export` and `infer` on one host using the same output directory. For [RUABench evaluation](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst), use the checkpoint root recorded in `export.json` with `policy.vla.pi05.server`, `--contract policy/vla/pi05/panda_8dof.yaml` (port 8780).
