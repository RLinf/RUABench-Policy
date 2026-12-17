# Panda with a Parallel Gripper (`panda_gripper`)

Single-arm Franka Emika Panda equipped with a 1-DoF parallel-jaw gripper and two 640 × 480 RGB cameras at **20 Hz**. The [pinned RUABench dataset release](https://huggingface.co/datasets/RLinf/RUABench/tree/9ce114c78024c1b47702dbff50fa52e2c0382135/data/single-arm-panda) provides **3,840 successful demonstrations across 32 tasks** under `data/single-arm-panda/`.

[Repository Overview](../README.md) · [Environment Setup](../third_party/README.md) · [Data mapping](data.py) · [Data conversion](../docs/data.md) · [Verification Guide](../docs/validation.md)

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

Set up the [launcher and model environment](../third_party/README.md) and the [CPU converter](../docs/data.md#gripper-conversion). From the repository root, download the reference episode and preview your recipe.

```bash
export RUA_DATA=/datasets/RUABench
python -m rua_policy.download panda_gripper --smoke
python -m rua_policy panda_gripper pi05 run --smoke --dry-run
```

For a real run, follow [π0.5](pi05/README.md), [GR00T N1.7](gr00t/README.md) or [FastWAM](fastwam/README.md). Each guide covers checkpoint selection and the commands to predict actions or train a model.

The converter reads RGB frames from the trajectory HDF5 file. To reuse LeRobot v2.1 Parquet files across models, optionally set `RUA_LEROBOT_DIR` to a shared directory for **one embodiment and one episode selection**. When switching from smoke to full training, unset it or choose a new cache and output directory.
