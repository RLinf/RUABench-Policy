# Dual ARX5 grippers · FastWAM

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Shared implementation](../../shared/gripper/fastwam.py)

[Dual ARX5 overview](../README.md) · [Repository setup](../../README.md) · [Shared FastWAM guide](../../panda_gripper/fastwam/README.md)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Trainer | RLinf FSDP2 · `task=rbench_dual_arx5` · `rbench_fastwam_arx5_dual` |
| Inputs | External RGB above the two wrist views (`384 × 320`) · UMT5-XXL (160 tokens) · 14-D state |
| Output at 20 Hz | **32 × 14** absolute targets · physical left arm then right · 6 joint angles (rad) and gripper width (m) per arm |
| Diffusion | `action_shift=5.0` · 10 denoising steps · default seed 42 |
| Full training | 4 nodes × 8 GPUs · 3 epochs · global batch 256 · microbatch 8 · LR `1e-4` · 5% held out per task |
| Smoke training | 1 node · 3 steps · 1 sample per GPU · no holdout |
| RUABench | `fastwam` · `policy/wam/fastwam/arx5_dual_14dof.yaml` · port `8781` |

## Setup

Follow the [shared FastWAM setup](../../panda_gripper/fastwam/README.md#environment-for-both-grippers). Keep the launcher active with `RUA_DATA`, `RUA_DATA_PYTHON` and `RUA_FASTWAM_PYTHON` set.

## Inference with published weights

Request access to [EDuoLong/fastwam](https://huggingface.co/EDuoLong/fastwam/tree/4f0e891df9148f7aa07f4f83e9e71abf5f18c760). The dual-arm bundle includes the exact `B-COFFEE-01` prompt. A single 24 GiB GPU can run this example.

```bash
export FASTWAM_BUNDLE=/models/fastwam
export DIFFSYNTH_MODEL_BASE_PATH="$FASTWAM_BUNDLE/wan"
hf download EDuoLong/fastwam --revision 4f0e891df9148f7aa07f4f83e9e71abf5f18c760 \
  --include 'wan/*' --include 'dual_arm/global_step_17500/*' --local-dir "$FASTWAM_BUNDLE"
python -m infra.download dual_arx5_gripper --smoke
python -m infra dual_arx5_gripper fastwam prepare --data-only --smoke --output runs/released
python -m dual_arx5_gripper.fastwam.infer --smoke --output runs/released \
  --checkpoint "$FASTWAM_BUNDLE/dual_arm/global_step_17500/fastwam_17500.pt"
```

Inspect `runs/released/smoke/dual_arx5_gripper/fastwam/inference.json` for **32 × 14** actions. The checkpoint supplies the normalization statistics. Published weights have no local distributed checkpoint (DCP), so `exported_weights_match_dcp` is `null`. For an uncached instruction, [download the Wan UMT5 encoder and tokenizer](../../panda_gripper/fastwam/README.md#uncached-instructions) before inference.

## Training and export

Complete the [training setup and Wan download](../../panda_gripper/fastwam/README.md#training-and-inference). Smoke training fine-tunes both experts with FSDP2 sharding each linear layer. [Allow about 60 GiB](../../docs/validation.md#gpu-memory-and-launch-scope) for the DCP alone.

### Three-step smoke run

Use a fresh output directory. Match `--smoke-gpus` to the number of allocated GPU IDs on one node.

```bash
python -m infra.download dual_arx5_gripper --smoke
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 FASTWAM_PREPROCESS_DEVICE=cpu \
  python -m infra dual_arx5_gripper fastwam run --smoke --smoke-gpus 6 --output runs/demo
```

`run` prepares `B-COFFEE-01` with `cam_high`, `cam_left_wrist` and `cam_right_wrist`, trains for three steps, exports `fastwam_global_step_3.pt` and compares it against the DCP at zero tolerance. Check `runs/demo/smoke/dual_arx5_gripper/fastwam/inference.json` for finite **32 × 14** actions and `exported_weights_match_dcp: true`.

### Full training

Each task needs at least two episodes for the 5% holdout. This example downloads one complete task. For all 13, use the full ARX5 snapshot and omit `--task` from `prepare`. Prepare once on shared storage. Unset `RUA_LEROBOT_DIR` if it points to the smoke cache.

```bash
python -m infra.download dual_arx5_gripper --task B-COFFEE-01
python -m infra dual_arx5_gripper fastwam prepare --task B-COFFEE-01 --output runs/train
```

Start the [four-node Ray cluster](../../panda_gripper/fastwam/README.md#four-node-ray-setup) with eight GPUs per node. Run these commands once on the head node.

```bash
python -m dual_arx5_gripper.fastwam.train --output runs/train
python -m infra dual_arx5_gripper fastwam export --output runs/train
python -m dual_arx5_gripper.fastwam.infer --output runs/train
```

For [RUABench evaluation](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst), pass the exported `.pt` bundle to `policy.wam.fastwam.server`. See [reusing weights and custom prompts](../../panda_gripper/fastwam/README.md#reusing-weights-and-custom-prompts) for the required sibling files, `FASTWAM_PROMPTS` and `FASTWAM_INFERENCE_SEED`.
