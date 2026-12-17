# Panda with a Parallel Gripper (`panda_gripper`)

Single-arm Franka Emika Panda equipped with a 1-DoF parallel-jaw gripper and two 640 × 480 RGB cameras at **20 Hz**. The [pinned RUABench dataset release](https://huggingface.co/datasets/RLinf/RUABench/tree/9ce114c78024c1b47702dbff50fa52e2c0382135/data/single-arm-panda) provides **3,840 successful demonstrations across 32 tasks** under `data/single-arm-panda/`.

[Repository Overview](../README.md) · [Environment Setup](../upstream_deps/README.md) · [Data mapping](data.py) · [Data conversion](../docs/data.md) · [Verification Guide](../docs/validation.md)

## Embodiment specification

| Item | Convention |
| --- | --- |
| Raw dataset folder | `data/single-arm-panda/<task>/<scene>/episode_<index>_seed_<seed>/` or `<task>/<scene>/seed_<seed>/` under the same root |
| State & action layout (8-D) | `[panda_joint1 .. panda_joint7 (rad), finger_gap_m (m)]` |
| Camera mapping | `agentview` → `image` / `main_rgb` · `wrist` → `wrist_image` / `wrist_rgb` |
| Control frequency | 20 Hz synchronized observations and action chunks |
| Default `--smoke` reference task | `C-TR-01` · `warehouse` (`episode_000001_seed_000000`) |

Three recordings in this release have only a seed in the directory name. Keep those paths as published. The converter preserves the seed and leaves the missing source episode number unset.

## Model recipes

| Model | Recipe | Prediction (`H × D`) | Internal action representation | Recipe schedule | Released SFT weights |
| --- | --- | --- | --- | --- | --- |
| [π0.5](pi05/README.md) | [`recipe.json`](pi05/recipe.json) | `50 × 8` | 7 relative arm deltas + 1 absolute gap | 60,000 steps · batch 256 · 4 × 8 GPUs (JAX FSDP) | `Nuoya/sft-ckpt/pi05_rbench_jax_60000` |
| [GR00T N1.7](gr00t/README.md) | [`recipe.json`](gr00t/recipe.json) | `16 × 8` | 7 relative arm deltas + 1 absolute gap | 100,000 steps · batch 640 · 4 × 8 GPUs (DeepSpeed ZeRO-2) | `Nuoya/sft-ckpt/gr00t-n17-rbench-refresh-32tasks-100k` |
| [FastWAM](fastwam/README.md) | [`recipe.json`](fastwam/recipe.json) | `32 × 8` | 8 absolute joint & gap targets (`action_shift=1.0`) | 3 epochs · batch 256 · 4 × 8 GPUs (RLinf FSDP2) | `EDuoLong/fastwam/single_arm/global_step_65877` |

## Start with one recording

Activate the [launcher](../upstream_deps/README.md#launcher-and-pinned-sources), request [dataset access](../docs/data.md#download-only-what-you-need) and run from the repository root. The same recording works for all three models.

```bash
hf auth login
export RUA_DATA=/datasets/RUABench
python -m infra.download panda_gripper --smoke
```

Follow the model link above for weights and commands. To share a conversion across models, set `RUA_LEROBOT_DIR` for one robot and one selection only. Use a fresh cache and output path when switching to full training.
