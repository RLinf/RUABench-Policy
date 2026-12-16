# Panda gripper · π0.5

[Recipe](recipe.json) · [Panda overview](../README.md) · [Repository setup](../../README.md) · [OpenPI configuration](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/src/openpi/training/rbench/panda.py)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Upstream trainer & config | OpenPI (JAX, Python 3.11) · `pi05_rbench_panda` (`asset_id`: `rbench-pi05-mixed-v2-h50`) |
| Visual & state inputs | `main_rgb → image`, `wrist_rgb → wrist_image` (640 × 480 RGB) · 8-D `[panda_joint1..7, finger_gap_m]` |
| Action space & normalization | 7 arm joint deltas relative to window start (rad) + 1 absolute gap (m) · quantile scaling using `q01` and `q99` from `norm_stats.json` |
| Prediction & inference | **50 × 8** absolute targets at 20 Hz (`execute_steps=50`) · JAX `create_trained_policy` |
| Full schedule (`train`) | 60,000 steps · global batch 256 · `fsdp_devices=8` (4 × 8 GPUs) · `peak_lr=2.5e-5` · `save_interval=1000` |
| Smoke schedule (`--smoke`) | 2 steps · batch 1 · `fsdp_devices=1` · `num_workers=0` · `save_interval=2` |
| Base / released SFT weights | `RBENCH_PI05_BASE_PARAMS` · released SFT: `Nuoya/sft-ckpt/pi05_rbench_jax_60000` |
| RUABench evaluation hand-off | Policy `pi05` · contract `policy/vla/pi05/panda_8dof.yaml` · default port `8780` |

## Inference with released weights

Set `RUA_DATA` to your local RUABench snapshot. OpenPI downloads `gs://big_vision/paligemma_tokenizer.model` on first use. For offline runs, place it under `$OPENPI_DATA_HOME/big_vision/` (default cache root `~/.cache/openpi`).

Pass the [released checkpoint](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/pi05_rbench_jax_60000) directory containing both `params/` and `assets/` to replay one recorded observation.

```bash
python -m rua_policy panda_gripper pi05 prepare --data-only --smoke --output runs/replay
python -m rua_policy panda_gripper pi05 infer --smoke --output runs/replay \
    --checkpoint /models/sft-ckpt/pi05_rbench_jax_60000
```

The action chunk is saved to `runs/replay/smoke/panda_gripper/pi05/inference.json`. The first `model_inference_s` value includes JAX compilation.

## Training and inference

Start in the repository root with `RUA_DATA` set and the pinned OpenPI Python 3.11 environment configured (`RUA_OPENPI_PYTHON`). Cache the PaliGemma tokenizer and π0.5 base parameters before offline execution:

```bash
export RBENCH_PI05_BASE_PARAMS=/models/pi05_base/params
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_VISIBLE_DEVICES=0
python -m rua_policy panda_gripper pi05 run --smoke --output runs/demo
```

The smoke profile fine-tunes on one GPU for two optimizer steps. Reserve sufficient GPU memory for full-parameter JAX training. To run individual stages, replace `run` with `prepare`, `train`, `export`, or `infer`:

- **Prepare** converts selected trajectories to LeRobot v2.1, computes `norm_stats.json` over states and actions, and validates one sample per task through OpenPI's loader and tokenizer.
- **Train** runs `pi05_rbench_panda`, modeling the seven arm joints as deltas relative to the start of each 50-step window while keeping gripper widths in absolute metres.
- **Export** verifies and hashes the checkpoint's `params/` directory and `assets/rbench-pi05-mixed-v2-h50/norm_stats.json` into `export.json` (OpenPI uses zero-based save indices, so step directory `1` holds the second update).
- **Infer** reloads the exported checkpoint natively via OpenPI and predicts **50 × 8** finite absolute targets from a recorded observation (`inference.json`).

For full 4 × 8 GPU training, run `prepare` once on shared storage, expose all eight GPUs per host, set `OPENPI_JAX_COORDINATOR=host:port`, `OPENPI_JAX_PROCESS_COUNT=4`, and `OPENPI_JAX_PROCESS_ID` (`0`..`3`), and launch `train` without `--smoke` on every host. Run `export` and `infer` once after training finishes, then pass the exported checkpoint directory to `policy.vla.pi05.server` in [`RLinf/RUABench`](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) for benchmark evaluation.
