# Panda with a Parallel Gripper (`panda_gripper`)

Single-arm Franka Emika Panda equipped with a 1-DoF parallel-jaw gripper and two 640 × 480 RGB cameras at **20 Hz**. The [public RUABench dataset](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data/single-arm-panda) provides **3,840 successful demonstrations across 32 tasks** under `data/single-arm-panda/`.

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

| Model | Recipe | Prediction (`H × D`) | Internal action representation | Recipe schedule | Released step |
| --- | --- | --- | --- | --- | --- |
| [π0.5](pi05/README.md) | [`recipe.json`](pi05/recipe.json) | `50 × 8` | 7 relative arm deltas + 1 absolute gap | 60,000 steps · batch 256 · 4 × 8 GPUs (JAX FSDP) | [60,000](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/panda_gripper/pi05) |
| [GR00T N1.7](gr00t/README.md) | [`recipe.json`](gr00t/recipe.json) | `16 × 8` | 7 relative arm deltas + 1 absolute gap | 100,000 steps · batch 640 · 4 × 8 GPUs (DeepSpeed ZeRO-2) | [100,000](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/panda_gripper/gr00t) |
| [FastWAM](fastwam/README.md) | [`recipe.json`](fastwam/recipe.json) | `32 × 8` | 8 absolute joint & gap targets (`action_shift=1.0`) | 3 epochs · batch 256 · 4 × 8 GPUs (RLinf FSDP2) | [65,877](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/panda_gripper/fastwam) |

## Start with one recording

Follow [Run a released policy](../README.md#run-a-released-policy) to install the launcher, converter and model environment. Choose **one** command for the first observation. The recordings and policy weights are public. GR00T also needs [Cosmos](../upstream_deps/README.md#cosmos-backbone).

```bash
python -m infra.replay panda_gripper/pi05
```

```bash
python -m infra.replay panda_gripper/gr00t
```

```bash
python -m infra.replay panda_gripper/fastwam
```

The training guides above also work with the reference recording. To download the recording alone, run this from the repository root.

```bash
export RUA_DATA="$PWD/ruabench"
python -m infra.download panda_gripper --smoke
```

Keep `RUA_LEROBOT_DIR` specific to one robot and episode selection. Unset it when switching to full training.
