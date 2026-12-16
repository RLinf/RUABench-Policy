# Panda with a Parallel Gripper (`panda_gripper`)

Single-arm Franka Emika Panda equipped with a 1-DoF parallel-jaw gripper and two 640 × 480 RGB cameras at **20 Hz**. The [pinned RUABench dataset release](https://huggingface.co/datasets/RLinf/RUABench/tree/9ce114c78024c1b47702dbff50fa52e2c0382135/data/single-arm-panda) provides **3,840 successful demonstrations across 32 tasks** under `data/single-arm-panda/`.

[Repository Overview](../README.md) · [Environment Setup](../third_party/README.md) · [Data Conversion](../data/README.md) · [Verification Guide](../docs/validation.md)

## Embodiment specification

| Item | Convention |
| --- | --- |
| Raw dataset folder | `data/single-arm-panda/<task>/<scene>/episode_<index>_seed_<seed>/` |
| State & action layout (8-D) | `[panda_joint1 .. panda_joint7 (rad), finger_gap_m (m)]` |
| Camera mapping | `agentview` (`external.mp4`) → `image` / `main_rgb`; `wrist` (`wrist.mp4`) → `wrist_image` / `wrist_rgb` |
| Control frequency | 20 Hz synchronized observations and action chunks |
| Default `--smoke` reference task | `C-TR-01` · `warehouse` (`episode_000001_seed_000000`) |

## Model recipes

| Model | Recipe | Prediction (`H × D`) | Internal action representation | Full training schedule | Released SFT weights |
| --- | --- | --- | --- | --- | --- |
| [π0.5](pi05/README.md) | [`recipe.json`](pi05/recipe.json) | `50 × 8` | 7 relative arm deltas + 1 absolute gap | 60,000 steps · batch 256 · 4 × 8 GPUs (JAX FSDP) | `Nuoya/sft-ckpt/pi05_rbench_jax_60000` |
| [GR00T N1.7](gr00t/README.md) | [`recipe.json`](gr00t/recipe.json) | `16 × 8` | 7 relative arm deltas + 1 absolute gap | 100,000 steps · batch 640 · 4 × 8 GPUs (PyTorch DDP) | `Nuoya/sft-ckpt/gr00t-n17-rbench-refresh-32tasks-100k` |
| [FastWAM](fastwam/README.md) | [`recipe.json`](fastwam/recipe.json) | `32 × 8` | 8 absolute joint & gap targets (`action_shift=1.0`) | 3 epochs · batch 256 · 4 × 8 GPUs (RLinf FSDP2) | `EDuoLong/fastwam/single_arm/global_step_65877` |

## Quick start and shared LeRobot conversion

All three Panda recipes read the same task-local LeRobot v2.1 Parquet datasets. Point `--lerobot-dir` (or `RUA_LEROBOT_DIR`) at a shared cache directory so `pi05`, `gr00t`, and `fastwam` reuse a single CPU conversion pass:

```bash
export RUA_DATA=/datasets/RUABench
export RUA_LEROBOT_DIR=/datasets/cache/panda_lerobot

# Download the C-TR-01 smoke trajectory (or pass --task <TASK_ID> for full tasks)
python -m rua_policy.download panda_gripper --smoke

# Preview the four-stage training & inference commands (prepare -> train -> export -> infer)
python -m rua_policy panda_gripper pi05    run --smoke --dry-run
python -m rua_policy panda_gripper gr00t   run --smoke --dry-run
python -m rua_policy panda_gripper fastwam run --smoke --dry-run
```

To run standalone inference with an existing or published checkpoint without training, run `prepare --data-only` once to stage a recorded observation and pass `--checkpoint` to `infer`:

```bash
python -m rua_policy panda_gripper pi05 prepare --data-only --smoke --output runs/check_pi05
python -m rua_policy panda_gripper pi05 infer   --smoke --output runs/check_pi05 \
  --checkpoint /models/sft-ckpt/pi05_rbench_jax_60000
```

Open [π0.5](pi05/README.md), [GR00T N1.7](gr00t/README.md), or [FastWAM](fastwam/README.md) for model-specific environment setup, multi-node launch instructions, and checkpoint hand-off details for [`RLinf/RUABench`](https://github.com/RLinf/RUABench).
