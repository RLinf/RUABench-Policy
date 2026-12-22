# Dual ARX5 with Parallel Grippers (`dual_arx5_gripper`)

Bimanual ARX5 tabletop system with two 6-DoF arms, two 1-DoF parallel grippers, and three 640 × 480 RGB cameras at **20 Hz**. The [public RUABench dataset](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data/RUABench_lerobot_v21_video/dual-arm-arx5) provides **1,560 successful demonstrations across 13 tasks** under `data/RUABench_lerobot_v21_video/dual-arm-arx5/`.

[Repository Overview](../README.md) · [Environment Setup](../upstream_deps/README.md) · [Data mapping](data.py) · [Data conversion](../docs/data.md) · [Verification Guide](../docs/validation.md)

## Embodiment specification

| Item | Convention |
| --- | --- |
| Task selection | LeRobot uses `meta/episode_sources.jsonl`. HDF5 uses the task, scene and episode folders |
| State & action layout (14-D) | **Physical left arm first, then right arm** · `[left/joint1..6 (rad), left/finger_gap_m (m), right/joint1..6 (rad), right/finger_gap_m (m)]` |
| Arm-order canonicalization | LeRobot already uses this order. When an HDF5 recording lists `["right", "left"]` in `arm_names`, the [converter](../shared/gripper/data.py) reorders state and action columns to `left` then `right` while keeping wrist cameras tied to their physical arms |
| Camera mapping | `agentview` → `cam_high` / `main_rgb` · `wrist_left` → `cam_left_wrist` · `wrist_right` → `cam_right_wrist` |
| Control frequency | 20 Hz synchronized observations and bimanual action chunks |
| Default `--smoke` reference task | `B-COFFEE-01` · `home` (`seed_000000`) |

## Model recipes

| Model | Recipe | Prediction (`H × D`) | Internal action representation | Recipe schedule | Released step |
| --- | --- | --- | --- | --- | --- |
| [π0.5](pi05/README.md) | [`recipe.json`](pi05/recipe.json) | `50 × 14` | Per-arm 6 relative joint deltas + 1 absolute gap | 60,000 steps · batch 256 · 4 × 8 GPUs (JAX FSDP) | [60,000](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/dual_arx5_gripper/pi05) |
| [GR00T N1.7](gr00t/README.md) | [`recipe.json`](gr00t/recipe.json) | `16 × 14` | Per-arm 6 relative joint deltas + 1 absolute gap | 100,000 steps · batch 640 · 2 × 8 GPUs (DeepSpeed ZeRO-2) | [40,000](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/dual_arx5_gripper/gr00t) |
| [FastWAM](fastwam/README.md) | [`recipe.json`](fastwam/recipe.json) | `32 × 14` | 14 absolute joint & gap targets (`action_shift=5.0`) | 3 epochs · batch 256 · 4 × 8 GPUs (RLinf FSDP2) | [17,500](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/dual_arx5_gripper/fastwam) |

The [GR00T recipe](gr00t/README.md) uses a global batch of 640. The public checkpoint was saved at step 40,000. The training schedule targets 100,000 steps.

## Start with one recording

Follow [Run a released policy](../README.md#run-a-released-policy) to install the launcher, converter and model environment. Choose **one** command for the first observation. The recordings and policy weights are public. GR00T also needs [Cosmos](../upstream_deps/README.md#cosmos-backbone).

```bash
python -m infra.replay dual_arx5_gripper/pi05
```

```bash
python -m infra.replay dual_arx5_gripper/gr00t
```

```bash
python -m infra.replay dual_arx5_gripper/fastwam
```

The training guides above also work with the reference recording. To download the recording alone, run this from the repository root.

```bash
export RUA_DATA="$PWD/ruabench"
python -m infra.download dual_arx5_gripper --smoke
```

Keep `RUA_LEROBOT_DIR` specific to one robot and episode selection. Unset it when switching to full training.
