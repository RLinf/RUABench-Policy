# Dual ARX5 grippers · GR00T N1.7

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Shared implementation](../../shared/gripper/gr00t.py)

[Dual ARX5 overview](../README.md) · [Repository setup](../../README.md)

GR00T reads the front and both physical wrist cameras. Each **16 × 14** prediction lists the left arm first, then the right. Each arm has six angles in radians and one gap in metres. The `new_embodiment` processor uses relative arm targets, absolute gaps and min/max normalization. Inference returns absolute targets at 20 Hz.

**The default training recipe uses a global batch of 640.** The [public checkpoint](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/dual_arx5_gripper/gr00t) was saved at step 40,000. The recipe targets 100,000 updates at a learning rate of `1e-4`.

## Setup

Use the [GR00T environment](../../upstream_deps/README.md#gr00t) and [CPU converter](../../docs/data.md#gripper-conversion). [Download Cosmos](../../upstream_deps/README.md#cosmos-backbone) separately. Keep `GR00T_COSMOS_ROOT="$PWD/.cache/backbones"` set in the launcher shell.

## Inference with released weights

From the repository root, complete the [environment setup](../../README.md#run-a-released-policy) for this model. Keep the launcher active.

```bash
python -m infra.replay dual_arx5_gripper/gr00t
```

The launcher downloads the [official checkpoint](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/dual_arx5_gripper/gr00t) to `./ruabench/ckpt/dual_arx5_gripper/gr00t` by default, verifies the files and converts one `B-COFFEE-01` recording. The model uses both weight shards, the saved processor and normalization statistics.

Check `runs/replay.*/smoke/dual_arx5_gripper/gr00t/inference.json` for `shape: [16, 14]` and `execute_steps: 16`.

## Training

Choose one initialization. Both start a fresh optimizer.

**Base model.** Download [GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B).

```bash
export GR00T_MODEL="$PWD/.cache/backbones/nvidia/GR00T-N1.7-3B"
hf download nvidia/GR00T-N1.7-3B --local-dir "$GR00T_MODEL"
```

**Fine-tune the public checkpoint.** Capture the verified directory without running inference.

```bash
WEIGHTS=$(python -m infra.replay dual_arx5_gripper/gr00t --weights-only)
printf '%s\n' "$WEIGHTS"
export GR00T_MODEL="$WEIGHTS"
```

### Smoke training

The first optimizer step exceeded 24 GB on one RTX 4090. This [two-GPU example](../../docs/validation.md#multi-gpu-smoke-training) uses DeepSpeed ZeRO-2 and one sample per GPU. Choose a fresh output directory.

```bash
export RUA_DATA="$PWD/ruabench"
python -m infra.download dual_arx5_gripper --smoke
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m infra dual_arx5_gripper gr00t run --smoke --smoke-gpus 2 --output runs/demo
```

`run` merges LeRobot data, validates H.264 videos and checks a 16-step action round trip per task and scene. Set `FFMPEG_BIN` if FFmpeg with libx264 is outside `PATH`. Training updates the projector and diffusion model with frozen language and vision backbones. After two updates it exports and reloads `checkpoint-2` for inference.

The loader can override `--no-use-percentiles`. The launcher uses a temporary processor config when needed and leaves the source checkpoint intact. Verify `use_percentiles=false` in `checkpoints/experiment_cfg/final_processor_config.json`.

### Multi-host training

The default run uses DeepSpeed ZeRO-2 on 2 × 8 GPUs with 40 samples per GPU, warmup ratio 0.05, weight decay `1e-5` and saves every 5,000 steps.

**Prepare once on one host.** Use a fresh shared output path mounted identically on all hosts. The download below fetches all tasks for this robot. Skip it if you have a complete snapshot or [select tasks](../../docs/data.md#download-only-what-you-need) for a smaller run.

```bash
unset RUA_LEROBOT_DIR
export RUA_DATA="$PWD/ruabench"
python -m infra.download dual_arx5_gripper --all
python -m infra dual_arx5_gripper gr00t prepare --output runs/full-training
```

**Train on every host.** Set `GR00T_MODEL` and `GR00T_COSMOS_ROOT`. Share `MASTER_ADDR` (rank 0 address) and `MASTER_PORT` (default 29552). Assign a distinct `NODE_RANK` from 0 to 1.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
MASTER_ADDR="${MASTER_ADDR:?}" MASTER_PORT="${MASTER_PORT:-29552}" NODE_RANK="${NODE_RANK:?}" \
  python -m infra dual_arx5_gripper gr00t train --output runs/full-training
```

**Export and infer on one host** after all workers finish.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m infra dual_arx5_gripper gr00t export --output runs/full-training
python -m infra dual_arx5_gripper gr00t infer --output runs/full-training
```

For [RUABench evaluation](https://github.com/RLinf/RUABench/tree/main/policy/vla/gr00t), pass the checkpoint directory from `export.json` to `policy.vla.gr00t.server` with `--checkpoint`, `--contract policy/vla/gr00t/arx5_dual_14dof.yaml` and port 8779.
