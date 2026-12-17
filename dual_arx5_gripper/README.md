# Dual ARX5 with Parallel Grippers (`dual_arx5_gripper`)

Bimanual ARX5 tabletop system with two 6-DoF arms, two 1-DoF parallel grippers, and three 640 × 480 RGB cameras at **20 Hz**. The [pinned RUABench dataset release](https://huggingface.co/datasets/RLinf/RUABench/tree/9ce114c78024c1b47702dbff50fa52e2c0382135/data/dual-arm-arx5) provides **1,560 successful demonstrations across 13 tasks** under `data/dual-arm-arx5/`.

[Repository Overview](../README.md) · [Environment Setup](../upstream_deps/README.md) · [Data mapping](data.py) · [Data conversion](../docs/data.md) · [Verification Guide](../docs/validation.md)

## Embodiment specification

| Item | Convention |
| --- | --- |
| Raw dataset folder | `data/dual-arm-arx5/<task>/<scene>/seed_<seed>/` (or `episode_<index>_seed_<seed>/`) |
| State & action layout (14-D) | **Physical left arm first, then right arm** · `[left/joint1..6 (rad), left/finger_gap_m (m), right/joint1..6 (rad), right/finger_gap_m (m)]` |
| Arm-order canonicalization | When a raw recording lists `["right", "left"]` in `arm_names`, the [converter](../shared/gripper/data.py) reorders state and action columns to `left` then `right` while keeping wrist cameras tied to their physical arms |
| Camera mapping | `agentview` → `cam_high` / `main_rgb` · `wrist_left` → `cam_left_wrist` · `wrist_right` → `cam_right_wrist` |
| Control frequency | 20 Hz synchronized observations and bimanual action chunks |
| Default `--smoke` reference task | `B-COFFEE-01` · `home` (`seed_000000`) |

## Model recipes

| Model | Recipe | Prediction (`H × D`) | Internal action representation | Recipe schedule | Released SFT weights |
| --- | --- | --- | --- | --- | --- |
| [π0.5](pi05/README.md) | [`recipe.json`](pi05/recipe.json) | `50 × 14` | Per-arm 6 relative joint deltas + 1 absolute gap | 60,000 steps · batch 256 · 4 × 8 GPUs (JAX FSDP) | `Nuoya/sft-ckpt/pi05_rbench_dual_jax_60000` |
| [GR00T N1.7](gr00t/README.md) | [`recipe.json`](gr00t/recipe.json) | `16 × 14` | Per-arm 6 relative joint deltas + 1 absolute gap | 100,000 steps · batch 640 · 2 × 8 GPUs (DeepSpeed ZeRO-2) | `Nuoya/sft-ckpt/gr00t-n17-rbench-dual-arx5-b1280-40k` |
| [FastWAM](fastwam/README.md) | [`recipe.json`](fastwam/recipe.json) | `32 × 14` | 14 absolute joint & gap targets (`action_shift=5.0`) | 3 epochs · batch 256 · 4 × 8 GPUs (RLinf FSDP2) | `EDuoLong/fastwam/dual_arm/global_step_17500` |

The [GR00T release](gr00t/README.md) is a 40,000-step checkpoint from a separate training run. The table lists the defaults of the pinned training script.

## Start with one recording

Activate the [launcher](../upstream_deps/README.md#launcher-and-pinned-sources), request [dataset access](../docs/data.md#download-only-what-you-need) and run from the repository root. The same recording works for all three models.

```bash
hf auth login
export RUA_DATA=/datasets/RUABench
python -m infra.download dual_arx5_gripper --smoke
```

Follow the model link above for weights and commands. To share a conversion across models, set `RUA_LEROBOT_DIR` for one robot and one selection only. Use a fresh cache and output path when switching to full training.
