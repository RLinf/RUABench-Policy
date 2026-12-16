# Dual ARX5 grippers · GR00T N1.7

[Recipe](recipe.json) · [Dual ARX5 overview](../README.md) · [Repository setup](../../README.md) · [Upstream ARX5 code](https://github.com/Iron-Wph/Gr00t/tree/4f63d5baf663a54d99381b443f22f90a4b7442be/rbench_training/arx5_dual)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Upstream trainer & config | GR00T N1.7 (PyTorch, Python 3.12) · `arx5_dual/dual_config.py` + `arx5_dual/train.sh` |
| Visual & state inputs | `front ← cam_high`, `left_wrist ← cam_left_wrist`, `right_wrist ← cam_right_wrist` (640 × 480 @ 20 Hz) · 14-D state |
| Action space & normalization | Per-arm 6 relative joint targets (rad) + 1 absolute gap (m) · min/max statistics (`--no-use-percentiles`) |
| Prediction & inference | **16 × 14** absolute targets at 20 Hz (`execute_steps=16`) · `Gr00tPolicy` (`new_embodiment`) |
| Full schedule (`train`) | 100,000 steps · global batch 640 · `lr=1e-4` · 2 × 8 GPUs · `SAVE_STEPS=5000` |
| Smoke schedule (`--smoke`) | 2 steps · global batch 1 · 1 × 1 GPU · `SAVE_STEPS=2` |
| Base / released SFT weights | `GR00T_MODEL` (`GR00T-N1.7-3B` or `Nuoya/sft-ckpt/gr00t-n17-rbench-dual-arx5-b1280-40k`) + `GR00T_COSMOS_ROOT` |
| RUABench evaluation hand-off | Policy `gr00t` · contract `policy/vla/gr00t/arx5_dual_14dof.yaml` · default port `8779` |

## Inference with released weights

Use `GR00T_COSMOS_ROOT` for an offline Cosmos backbone. Set `RUA_DATA` to the local RUABench snapshot and use the [released checkpoint](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/gr00t-n17-rbench-dual-arx5-b1280-40k). Keep the model shards, their index and all top-level JSON files together, including `embodiment_id.json`.

```bash
python -m rua_policy dual_arx5_gripper gr00t prepare --data-only --smoke --output runs/replay
python -m rua_policy dual_arx5_gripper gr00t infer --smoke --output runs/replay \
    --checkpoint /models/sft-ckpt/gr00t-n17-rbench-dual-arx5-b1280-40k
```

The action chunk is saved to `runs/replay/smoke/dual_arx5_gripper/gr00t/inference.json`.

## Training and inference

The recipe follows the [pinned training script](https://github.com/Iron-Wph/Gr00t/blob/4f63d5baf663a54d99381b443f22f90a4b7442be/rbench_training/arx5_dual/train.sh) with 16 GPUs, batch 640 and 100,000 steps. The published 40k snapshot comes from a [separate run](https://huggingface.co/Nuoya/sft-ckpt/blob/971465930aed4f34c71ffd139f3cb6fa49ff2f73/gr00t-n17-rbench-dual-arx5-b1280-40k/experiment_cfg/config.yaml) configured for 32 GPUs, batch 1,280, a 50,000-step schedule and a learning rate of approximately `1.4142e-4`.

Start at the repository root with `RUA_DATA` set and the pinned GR00T Python 3.12 environment (`RUA_GR00T_PYTHON`), PyAV, PyArrow, Pillow, and FFmpeg 4–7 (`libx264` + TorchCodec-compatible libraries). Set `GR00T_COSMOS_ROOT` to the parent directory of `nvidia/Cosmos-Reason2-2B/` for offline execution:

```bash
export GR00T_MODEL=/models/GR00T-N1.7-3B
export GR00T_COSMOS_ROOT=/models  # parent of nvidia/Cosmos-Reason2-2B
export CUDA_VISIBLE_DEVICES=0
python -m rua_policy dual_arx5_gripper gr00t run --smoke --output runs/demo
```

Replace `run` with any individual stage name:

| Stage | Result |
| --- | --- |
| `prepare` | Builds `mixed/` with globally indexed episodes and verified `front`, `left_wrist`, and `right_wrist` H.264 videos, then checks a 16-step relative/absolute action round trip per `(task, scene)` pair. |
| `train` | Runs `arx5_dual/train.sh` with `dual_config.py` (`left_arm`, `left_gripper`, `right_arm`, `right_gripper`). |
| `export` | Verifies processor, statistics, modality groups, and weights (`checkpoint-2` in smoke mode) via `verify_checkpoint.py` and writes `export.json`. |
| `infer` | Reloads the checkpoint natively via `Gr00tPolicy` and predicts **16 × 14** finite absolute targets ordered left 7-D then right 7-D (`inference.json`). |

For full 2 × 8 GPU training (100,000 updates, global batch 640, saving every 5,000 updates), run `prepare` once on shared storage, expose eight GPUs per host, set `MASTER_ADDR`, `MASTER_PORT`, and `NODE_RANK` (`0` or `1`), and launch `train` without `--smoke` on each host. Pass the exported checkpoint to `policy.vla.gr00t.server` (`--contract policy/vla/gr00t/arx5_dual_14dof.yaml`) in [`RLinf/RUABench`](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) for benchmark evaluation.
