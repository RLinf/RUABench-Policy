# Dual ARX5 grippers · GR00T N1.7

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Shared implementation](../../shared/gripper/gr00t.py)

[Dual ARX5 overview](../README.md) · [Repository setup](../../README.md) · [Upstream ARX5 code](https://github.com/Iron-Wph/Gr00t/tree/4f63d5baf663a54d99381b443f22f90a4b7442be/rbench_training/arx5_dual)

GR00T reads the front and both physical wrist cameras. Each **16 × 14** prediction lists the left arm first, then the right. Each arm has six angles in radians and one gap in metres. The `new_embodiment` processor uses relative arm targets, absolute gaps and min/max normalization. Inference returns absolute targets at 20 Hz.

**Training defaults to B640** as in the [upstream script](https://github.com/Iron-Wph/Gr00t/blob/4f63d5baf663a54d99381b443f22f90a4b7442be/rbench_training/arx5_dual/train.sh). The released weights come from a separate B1280 run.

| Run | GPUs | Global batch | Learning rate | Training schedule |
| --- | ---: | ---: | ---: | --- |
| [Default training](recipe.json) | 16 | 640 | `1e-4` | 100,000 steps |
| [Published checkpoint](https://huggingface.co/Nuoya/sft-ckpt/blob/971465930aed4f34c71ffd139f3cb6fa49ff2f73/gr00t-n17-rbench-dual-arx5-b1280-40k/experiment_cfg/config.yaml) | 32 | 1,280 | `1.4142e-4` | 50,000 steps, released at step 40,000 |

## Setup

[Activate the launcher and download one recording](../README.md#start-with-one-recording). Set up [GR00T](../../upstream_deps/README.md#gr00t) and the [CPU converter](../../docs/data.md#gripper-conversion) in the same shell.

[Download Cosmos](../../upstream_deps/README.md#cosmos-backbone) and keep `GR00T_COSMOS_ROOT` set to the directory containing `nvidia/Cosmos-Reason2-2B/` (for example `/models`).

## Inference with released weights

Keep both shards, their index and all JSON files, including `embodiment_id.json`, in the [released checkpoint](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/gr00t-n17-rbench-dual-arx5-b1280-40k).

```bash
export CUDA_VISIBLE_DEVICES=0
hf download Nuoya/sft-ckpt --revision 971465930aed4f34c71ffd139f3cb6fa49ff2f73 \
  --include 'gr00t-n17-rbench-dual-arx5-b1280-40k/*' --local-dir /models/sft-ckpt
python -m infra dual_arx5_gripper gr00t prepare --data-only --smoke --output runs/replay
python -m infra dual_arx5_gripper gr00t infer --smoke --output runs/replay \
  --checkpoint /models/sft-ckpt/gr00t-n17-rbench-dual-arx5-b1280-40k
```

For the first frame, check that `shape` is `[16, 14]` in `runs/replay/smoke/dual_arx5_gripper/gr00t/inference.json`. Inference uses the saved processor and statistics.

## Training

Training uses `arx5_dual/dual_config.py` and starts from [GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B). To fine-tune the release instead, skip this block and point `GR00T_MODEL` at `/models/sft-ckpt/gr00t-n17-rbench-dual-arx5-b1280-40k`. Either choice starts a fresh optimizer.

```bash
export GR00T_MODEL=/models/GR00T-N1.7-3B
hf download nvidia/GR00T-N1.7-3B --revision 373d34e2723d928870157d07dc216a19a624b5bb \
  --local-dir "$GR00T_MODEL"
```

### Smoke training

The first optimizer step exceeded 24 GB on one RTX 4090. This [two-GPU example](../../docs/validation.md#multi-gpu-smoke-training) uses DeepSpeed ZeRO-2 and one sample per GPU. Choose a fresh output directory.

```bash
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m infra dual_arx5_gripper gr00t run --smoke --smoke-gpus 2 --output runs/demo
```

`run` merges LeRobot data, validates H.264 videos and checks a 16-step action round trip per task and scene. Set `FFMPEG_BIN` if FFmpeg with libx264 is outside `PATH`. Training updates the projector and diffusion model with frozen language and vision backbones. After two updates it exports and reloads `checkpoint-2` for inference.

The pinned loader can override `--no-use-percentiles`. Following the [upstream notes](https://github.com/Iron-Wph/Gr00t/blob/4f63d5baf663a54d99381b443f22f90a4b7442be/rbench_training/source/data-report.md#L61), the launcher uses a temporary processor config when needed and leaves the source checkpoint intact. Verify `use_percentiles=false` in `checkpoints/experiment_cfg/final_processor_config.json`.

### Multi-host training

The B640 run uses DeepSpeed ZeRO-2 on 2 × 8 GPUs with 40 samples per GPU, warmup ratio 0.05, weight decay `1e-5` and saves every 5,000 steps.

**Prepare once on one host.** Use a fresh shared output path mounted identically on all hosts. The download below fetches all tasks for this robot. Skip it if you have a complete snapshot or [select tasks](../../docs/data.md#download-only-what-you-need) for a smaller run.

```bash
unset RUA_LEROBOT_DIR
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

For [RUABench evaluation](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst), pass the checkpoint directory from `export.json` to `policy.vla.gr00t.server` with `--checkpoint`, `--contract policy/vla/gr00t/arx5_dual_14dof.yaml` and port 8779.
