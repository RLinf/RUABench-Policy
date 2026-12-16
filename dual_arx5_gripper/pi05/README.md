# Dual ARX5 grippers · π0.5

[Recipe](recipe.json) · [Dual ARX5 overview](../README.md) · [Repository setup](../../README.md) · [OpenPI configuration](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/src/openpi/training/rbench/arx5.py)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Upstream trainer & config | OpenPI (JAX, Python 3.11) · `pi05_rbench_arx5` (`asset_id`: `rbench-dual-pi05-h50`) |
| Visual & state inputs | `cam_high`, `cam_left_wrist`, `cam_right_wrist` (640 × 480 RGB) · 14-D (`left` 7-D then `right` 7-D) |
| Action space & normalization | Per-arm 6 joint deltas from window start (rad) + 1 absolute gap (m) · quantile scaling using `q01` and `q99` from `norm_stats.json` |
| Prediction & inference | **50 × 14** absolute targets at 20 Hz (`execute_steps=50`) · JAX `create_trained_policy` |
| Full schedule (`train`) | 60,000 steps · global batch 256 · `fsdp_devices=8` (4 × 8 GPUs) · `peak_lr=2.5e-5` · `save_interval=1000` |
| Smoke schedule (`--smoke`) | 2 steps · batch 1 · `fsdp_devices=1` · `num_workers=0` · `save_interval=2` |
| Base / released SFT weights | `RBENCH_PI05_BASE_PARAMS` · released SFT: `Nuoya/sft-ckpt/pi05_rbench_dual_jax_60000` |
| RUABench evaluation hand-off | Policy `pi05` · contract `policy/vla/pi05/arx5_dual_14dof.yaml` · default port `8780` |

## Inference with released weights

Set `RUA_DATA` to your local RUABench snapshot. OpenPI downloads `gs://big_vision/paligemma_tokenizer.model` on first use. For offline runs, place it under `$OPENPI_DATA_HOME/big_vision/` (default cache root `~/.cache/openpi`).

Pass the [released checkpoint](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/pi05_rbench_dual_jax_60000) directory containing both `params/` and `assets/` to replay one recorded observation.

```bash
python -m rua_policy dual_arx5_gripper pi05 prepare --data-only --smoke --output runs/replay
python -m rua_policy dual_arx5_gripper pi05 infer --smoke --output runs/replay \
    --checkpoint /models/sft-ckpt/pi05_rbench_dual_jax_60000
```

The action chunk is saved to `runs/replay/smoke/dual_arx5_gripper/pi05/inference.json`. The first `model_inference_s` value includes JAX compilation.

## Training and inference

From the repository root, set `RUA_DATA` and use the pinned Python 3.11 OpenPI environment (`RUA_OPENPI_PYTHON`) with cached PaliGemma tokenizer and π0.5 base parameters:

```bash
export RBENCH_PI05_BASE_PARAMS=/models/pi05_base/params
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_VISIBLE_DEVICES=0
python -m rua_policy dual_arx5_gripper pi05 run --smoke --output runs/demo
```

The smoke profile executes two full-parameter optimizer updates on one GPU. Replace `run` with `prepare`, `train`, `export`, or `infer` for individual stages:

| Field | ARX5 convention |
| --- | --- |
| Input images | `cam_high`, `cam_left_wrist`, `cam_right_wrist` (passed as `CHW` uint8 to OpenPI's bimanual transform) |
| State and target order | Left 6 arm joints (rad), left gap (m), right 6 arm joints (rad), right gap (m) |
| Action transform | Joint deltas relative to window start; absolute finger gaps in metres |
| Checkpoint layout | `params/` and `assets/rbench-dual-pi05-h50/norm_stats.json` |
| Prediction output | **50 × 14** finite absolute targets at 20 Hz (`inference.json`) |

For full 4 × 8 GPU training (60,000 updates, global batch 256), follow the [multi-host OpenPI launch procedure](../../panda_gripper/pi05/README.md) with `dual_arx5_gripper`. Pass the exported checkpoint directory to `policy.vla.pi05.server` (`--contract policy/vla/pi05/arx5_dual_14dof.yaml --bimanual`) in [`RLinf/RUABench`](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) when evaluating in Isaac Sim.
