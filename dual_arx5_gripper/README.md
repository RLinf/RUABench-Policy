# Dual ARX5 with Parallel Grippers (`dual_arx5_gripper`)

Bimanual ARX5 tabletop system with two 6-DoF arms, two 1-DoF parallel grippers, and three 640 × 480 RGB cameras at **20 Hz**. The [pinned RUABench dataset release](https://huggingface.co/datasets/RLinf/RUABench/tree/9ce114c78024c1b47702dbff50fa52e2c0382135/data/dual-arm-arx5) provides **1,560 successful demonstrations across 13 tasks** under `data/dual-arm-arx5/`.

[Repository Overview](../README.md) · [Environment Setup](../third_party/README.md) · [Data Conversion](../data/README.md) · [Verification Guide](../docs/validation.md)

## Embodiment specification

| Item | Convention |
| --- | --- |
| Raw dataset folder | `data/dual-arm-arx5/<task>/<scene>/seed_<seed>/` (or `episode_<index>_seed_<seed>/`) |
| State & action layout (14-D) | **Physical left arm first, then right arm**: `[left/joint1..6 (rad), left/finger_gap_m (m), right/joint1..6 (rad), right/finger_gap_m (m)]` |
| Arm-order canonicalization | When a raw recording lists `["right", "left"]` in `arm_names`, `rua_policy.gripper_data` reorders state and action columns to `left` then `right` while keeping wrist cameras tied to their physical arms |
| Camera mapping | `agentview` (`external.mp4`) → `cam_high` / `main_rgb`; `wrist_left` (`wrist_left.mp4`) → `cam_left_wrist`; `wrist_right` (`wrist_right.mp4`) → `cam_right_wrist` |
| Control frequency | 20 Hz synchronized observations and bimanual action chunks |
| Default `--smoke` reference task | `B-COFFEE-01` · `home` (`seed_000000`) |

## Model recipes

| Model | Recipe | Prediction (`H × D`) | Internal action representation | Full training schedule | Released SFT weights |
| --- | --- | --- | --- | --- | --- |
| [π0.5](pi05/README.md) | [`recipe.json`](pi05/recipe.json) | `50 × 14` | Per-arm 6 relative joint deltas + 1 absolute gap | 60,000 steps · batch 256 · 4 × 8 GPUs (JAX FSDP) | `Nuoya/sft-ckpt/pi05_rbench_dual_jax_60000` |
| [GR00T N1.7](gr00t/README.md) | [`recipe.json`](gr00t/recipe.json) | `16 × 14` | Per-arm 6 relative joint deltas + 1 absolute gap | 100,000 steps · batch 640 · 2 × 8 GPUs (PyTorch DDP) | `Nuoya/sft-ckpt/gr00t-n17-rbench-dual-arx5-b1280-40k` |
| [FastWAM](fastwam/README.md) | [`recipe.json`](fastwam/recipe.json) | `32 × 14` | 14 absolute joint & gap targets (`action_shift=5.0`) | 3 epochs · batch 256 · 4 × 8 GPUs (RLinf FSDP2) | `EDuoLong/fastwam/dual_arm/global_step_17500` |

## Quick start and shared LeRobot conversion

All three dual-ARX5 recipes consume the same task-local LeRobot v2.1 Parquet datasets. Set `--lerobot-dir` (or `RUA_LEROBOT_DIR`) to convert raw trajectories once and reuse them across `pi05`, `gr00t`, and `fastwam` (keep this directory separate from `panda_gripper`'s cache when tasks share IDs such as `W-U08`):

```bash
export RUA_DATA=/datasets/RUABench
export RUA_LEROBOT_DIR=/datasets/cache/arx5_lerobot

# Download the B-COFFEE-01 smoke trajectory (or pass --task <TASK_ID> for full tasks)
python -m rua_policy.download dual_arx5_gripper --smoke

# Preview the four-stage training & inference commands (prepare -> train -> export -> infer)
python -m rua_policy dual_arx5_gripper pi05    run --smoke --dry-run
python -m rua_policy dual_arx5_gripper gr00t   run --smoke --dry-run
python -m rua_policy dual_arx5_gripper fastwam run --smoke --dry-run
```

To verify standalone inference with an existing or published checkpoint:

```bash
python -m rua_policy dual_arx5_gripper pi05 prepare --data-only --smoke --output runs/check_arx5_pi05
python -m rua_policy dual_arx5_gripper pi05 infer   --smoke --output runs/check_arx5_pi05 \
  --checkpoint /models/sft-ckpt/pi05_rbench_dual_jax_60000
```

Open [π0.5](pi05/README.md), [GR00T N1.7](gr00t/README.md), or [FastWAM](fastwam/README.md) for model-specific environment setup, multi-node training instructions, and checkpoint hand-off details for [`RLinf/RUABench`](https://github.com/RLinf/RUABench).
