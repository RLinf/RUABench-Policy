# Dual ARX5 grippers · GR00T N1.7

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Shared implementation](../../shared/gripper/gr00t.py)

[Dual ARX5 overview](../README.md) · [Repository setup](../../README.md) · [Upstream ARX5 code](https://github.com/Iron-Wph/Gr00t/tree/4f63d5baf663a54d99381b443f22f90a4b7442be/rbench_training/arx5_dual)

Dual ARX5 uses front, physical left-wrist and physical right-wrist RGB views. The `new_embodiment` processor encodes arm targets relative to the measured state and keeps gripper gaps absolute. It uses min/max statistics. The decoded **16 × 14** output contains absolute targets at 20 Hz, with six angles in radians and one gap in metres per arm, left arm first.

**Full training defaults to B640** (global batch 640), matching the [upstream training script](https://github.com/Iron-Wph/Gr00t/blob/4f63d5baf663a54d99381b443f22f90a4b7442be/rbench_training/arx5_dual/train.sh). The inference example uses a checkpoint from a separate B1280 run.

| Run | GPUs | Global batch | Learning rate | Training schedule |
| --- | ---: | ---: | ---: | --- |
| [Default training](recipe.json) | 16 | 640 | `1e-4` | 100,000 steps |
| [Published checkpoint](https://huggingface.co/Nuoya/sft-ckpt/blob/971465930aed4f34c71ffd139f3cb6fa49ff2f73/gr00t-n17-rbench-dual-arx5-b1280-40k/experiment_cfg/config.yaml) | 32 | 1,280 | `1.4142e-4` | 50,000 steps, released at step 40,000 |

## Setup

Follow the [GR00T environment instructions](../../third_party/README.md), [download the Cosmos backbone](../../third_party/README.md#cosmos-backbone) and [fetch the reference recording](../README.md#start-with-one-recording). Keep `RUA_DATA`, `RUA_DATA_PYTHON` and `RUA_GR00T_PYTHON` set. For offline runs, point `GR00T_COSMOS_ROOT` to the parent directory of `nvidia/Cosmos-Reason2-2B/`.

## Inference with released weights

Sign in with `hf auth login` using an account with [checkpoint access](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/gr00t-n17-rbench-dual-arx5-b1280-40k). Keep both model shards, the index and the JSON files together, including `embodiment_id.json`.

```bash
export CUDA_VISIBLE_DEVICES=0
export GR00T_COSMOS_ROOT=/models
hf download Nuoya/sft-ckpt --revision 971465930aed4f34c71ffd139f3cb6fa49ff2f73 \
  --include 'gr00t-n17-rbench-dual-arx5-b1280-40k/*' --local-dir /models/sft-ckpt
python -m rua_policy dual_arx5_gripper gr00t prepare --data-only --smoke --output runs/replay
python -m dual_arx5_gripper.gr00t.infer --smoke --output runs/replay \
  --checkpoint /models/sft-ckpt/gr00t-n17-rbench-dual-arx5-b1280-40k
```

Inspect `runs/replay/smoke/dual_arx5_gripper/gr00t/inference.json`. The launcher loads the released processor and its statistics for this prediction.

## Training

Training uses `arx5_dual/dual_config.py` and starts from [GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B). Point `GR00T_MODEL` at a local model directory. Using the released checkpoint here starts a new fine-tuning run from those weights with a fresh optimizer.

```bash
hf download nvidia/GR00T-N1.7-3B --revision 373d34e2723d928870157d07dc216a19a624b5bb \
  --local-dir /models/GR00T-N1.7-3B
export GR00T_MODEL=/models/GR00T-N1.7-3B
export GR00T_COSMOS_ROOT=/models
export CUDA_VISIBLE_DEVICES=0
python -m rua_policy dual_arx5_gripper gr00t run --smoke --output runs/demo
```

The NVIDIA processor defaults to percentile normalization. The pinned loader ignores the CLI override when restoring a processor, so the launcher follows the [upstream training notes](https://github.com/Iron-Wph/Gr00t/blob/4f63d5baf663a54d99381b443f22f90a4b7442be/rbench_training/source/data-report.md#L61). Each host uses a temporary copy of `processor_config.json` with `use_percentiles=false` and links to the original weights. The source checkpoint stays unchanged. Check the effective settings in `checkpoints/experiment_cfg/final_processor_config.json`.

The smoke profile requests two optimizer updates with batch 1 and a save at step 2. It uses the same trainable components as the full schedule. The single-GPU command needs enough memory for optimizer state. A 24 GB RTX 4090 ran out of memory at the first optimizer update. For smaller GPUs, see [multi-GPU smoke training](../../docs/validation.md#multi-gpu-smoke-training).

- `prepare` merges the selected LeRobot tasks, validates H.264 videos and checks a 16-step action round trip per task and scene. It requires PyAV, FFmpeg with libx264 and TorchCodec-compatible libraries. Set `FFMPEG_BIN` if the executable is outside `PATH`.
- `train` runs the pinned script with the projector and diffusion model trainable, the language and vision backbones frozen, and `--no-use-percentiles`.
- `export` checks the modality groups, processor, statistics and model files. It records the checkpoint and digest in `export.json`.
- `infer` reloads the checkpoint with `Gr00tPolicy` and saves the predicted actions from one recorded observation.

### Multi-host training

The B640 recipe uses DeepSpeed ZeRO-2 on 2 hosts with 8 GPUs each and 40 samples per GPU. It uses a warmup ratio of 0.05 and weight decay of `1e-5`, and saves every 5,000 steps.

Download the desired tasks and run `prepare` once on shared storage with a fresh output directory. Without task filters it selects every local episode for this embodiment.

```bash
python -m rua_policy dual_arx5_gripper gr00t prepare --output runs/full-training
```

Launch `train` on every host with the same shared paths, `MASTER_ADDR` and `MASTER_PORT`. Assign a distinct `NODE_RANK` from 0 through 1.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MASTER_ADDR="${MASTER_ADDR:?}" MASTER_PORT="${MASTER_PORT:-29552}" NODE_RANK="${NODE_RANK:?}"
python -m dual_arx5_gripper.gr00t.train --output runs/full-training
```

When all hosts finish, run `export` and `infer` once on one host using the same output directory. For [RUABench evaluation](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst), use `policy.vla.gr00t.server` with the checkpoint recorded in `export.json` and `--contract policy/vla/gr00t/arx5_dual_14dof.yaml` (port 8779).
