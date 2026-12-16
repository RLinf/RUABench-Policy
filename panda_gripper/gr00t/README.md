# Panda gripper · GR00T N1.7

[Recipe](recipe.json) · [Panda overview](../README.md) · [Repository setup](../../README.md) · [Upstream training scripts](https://github.com/Iron-Wph/Gr00t/tree/4f63d5baf663a54d99381b443f22f90a4b7442be/rbench_training)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Upstream trainer & config | GR00T N1.7 (PyTorch, Python 3.12) · `franka_relative.py` + `train-100k.sh` |
| Visual & state inputs | `front ← image`, `wrist ← wrist_image` (H.264 `yuv420p`, 640 × 480 @ 20 Hz) · 8-D state |
| Action space & normalization | 7 relative arm targets (rad) + 1 absolute gripper width (m) · min/max statistics (`--no-use-percentiles`) |
| Prediction & inference | **16 × 8** absolute targets at 20 Hz (`execute_steps=16`) · `Gr00tPolicy` (`new_embodiment`) |
| Full schedule (`train`) | 100,000 steps · global batch 640 · `lr=1e-4` · `warmup=0.05` · `wd=1e-5` · 4 × 8 GPUs · `SAVE_STEPS=5000` |
| Smoke schedule (`--smoke`) | 2 steps · global batch 1 · 1 × 1 GPU · `SAVE_STEPS=2` |
| Base / released SFT weights | `GR00T_MODEL` (`GR00T-N1.7-3B` or `Nuoya/sft-ckpt/gr00t-n17-rbench-refresh-32tasks-100k`) + `GR00T_COSMOS_ROOT` |
| RUABench evaluation hand-off | Policy `gr00t` · contract `policy/vla/gr00t/panda_8dof.yaml` · default port `8779` |

## Inference with released weights

Use `GR00T_COSMOS_ROOT` for an offline Cosmos backbone. Set `RUA_DATA` to the local RUABench snapshot and use the [released checkpoint](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/gr00t-n17-rbench-refresh-32tasks-100k). Keep the model shards, their index and all top-level JSON files together, including `embodiment_id.json`.

```bash
python -m rua_policy panda_gripper gr00t prepare --data-only --smoke --output runs/replay
python -m rua_policy panda_gripper gr00t infer --smoke --output runs/replay \
    --checkpoint /models/sft-ckpt/gr00t-n17-rbench-refresh-32tasks-100k
```

The action chunk is saved to `runs/replay/smoke/panda_gripper/gr00t/inference.json`.

## Training and inference

Use the pinned Python 3.12 GR00T environment (`RUA_GR00T_PYTHON`) with PyAV (`av`), Pillow, PyArrow, and FFmpeg 4–7 (`libx264` + TorchCodec-compatible shared libraries; set `FFMPEG_BIN` if outside `PATH`). Point `GR00T_COSMOS_ROOT` at the parent directory containing `nvidia/Cosmos-Reason2-2B/` for offline runs:

```bash
export GR00T_MODEL=/models/GR00T-N1.7-3B
export GR00T_COSMOS_ROOT=/models  # parent of nvidia/Cosmos-Reason2-2B
export CUDA_VISIBLE_DEVICES=0
python -m rua_policy panda_gripper gr00t run --smoke --output runs/demo
```

Replace `run` with `prepare`, `train`, `export`, or `infer` to inspect individual stages:

1. **Prepare** merges the selected LeRobot tasks into `mixed/`, recomputing global episode/language IDs and encoding verified `front` and `wrist` H.264 streams (minimum 16 frames per episode). The native GR00T loader validates language, image dimensions, and relative-to-absolute action round-tripping per `(task, scene)` pair.
2. **Train** launches `train-100k.sh` with `franka_relative.py` using relative arm targets, absolute gripper widths, and min/max normalization.
3. **Export** runs `verify_checkpoint.py` across the processor, statistics, modality contract, and weights (`checkpoint-2` in smoke mode) and hashes the files into `export.json`.
4. **Infer** reloads the verified checkpoint natively via `Gr00tPolicy` and predicts **16 × 8** finite absolute targets from a recorded observation (`inference.json`).

For full 4 × 8 GPU training, run `prepare` once on shared storage, expose eight GPUs per host, set `MASTER_ADDR`, `MASTER_PORT`, and `NODE_RANK` (`0`..`3`), and launch `train` without `--smoke` on every host. Run `export` and `infer` on one host after training finishes, then pass the checkpoint directory to `policy.vla.gr00t.server` in [`RLinf/RUABench`](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) for benchmark evaluation.
