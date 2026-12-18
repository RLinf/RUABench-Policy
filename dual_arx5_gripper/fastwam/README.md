# Dual ARX5 grippers · FastWAM

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Shared implementation](../../shared/gripper/fastwam.py)

[Dual ARX5 overview](../README.md) · [Repository setup](../../README.md) · [Shared FastWAM guide](../../panda_gripper/fastwam/README.md)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Trainer | RLinf FSDP2 |
| Inputs | External RGB above the two wrist views (`384 × 320`) · UMT5-XXL (160 tokens) · 14-D state |
| Output at 20 Hz | **32 × 14** absolute targets · physical left arm then right · 6 joint angles (rad) and gripper width (m) per arm |
| Diffusion | `action_shift=5.0` · 10 denoising steps · default seed 42 |
| Full training | 4 nodes × 8 GPUs · 3 epochs · global batch 256 · microbatch 8 · LR `1e-4` · 5% held out per task |
| Smoke training | 1 node · 3 steps · 1 sample per GPU · no holdout |
| RUABench | `fastwam` · `policy/wam/fastwam/arx5_dual_14dof.yaml` · port `8781` |

## Setup

Follow the [shared FastWAM setup](../../panda_gripper/fastwam/README.md#environment-for-both-grippers). Keep `RUA_DATA_PYTHON`, `RUA_FASTWAM_PYTHON` and `DIFFSYNTH_MODEL_BASE_PATH` set.

## Inference with published weights

From the repository root, complete the [environment setup](../../README.md#run-a-released-policy) for this model. Keep the launcher active.

```bash
python -m infra.replay dual_arx5_gripper/fastwam
```

The launcher downloads the [official checkpoint](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/dual_arx5_gripper/fastwam) to `./ruabench/ckpt/dual_arx5_gripper/fastwam` by default, verifies the files and converts one `B-COFFEE-01` recording. FastWAM loads the saved statistics and uses Wan to encode the instruction into a new `text_cache/` in the run directory.

Check `runs/replay.*/smoke/dual_arx5_gripper/fastwam/inference.json` for `shape: [32, 14]` and `execute_steps: 32`.

To save the verified `fastwam.pt` path without inference, use `--weights-only`.

```bash
WEIGHTS=$(python -m infra.replay dual_arx5_gripper/fastwam --weights-only)
printf '%s\n' "$WEIGHTS"
```

The public bundle has no distributed optimizer state. For training, use the [RLinf environment and full Wan download](../../panda_gripper/fastwam/README.md#training-and-inference).

## Training and export

Smoke training fine-tunes both experts with FSDP2 sharding each linear layer. [Allow about 60 GiB](../../docs/validation.md#gpu-memory-and-launch-scope) for the DCP alone.

### Three-step smoke run

Use a fresh output directory. Match `--smoke-gpus` to the number of allocated GPU IDs on one node.

```bash
export RUA_DATA="$PWD/ruabench"
python -m infra.download dual_arx5_gripper --smoke
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 FASTWAM_PREPROCESS_DEVICE=cpu \
  python -m infra dual_arx5_gripper fastwam run --smoke --smoke-gpus 6 --output runs/demo
```

`run` prepares `B-COFFEE-01` with `cam_high`, `cam_left_wrist` and `cam_right_wrist`, trains for three steps, exports `fastwam_global_step_3.pt` and compares it against the DCP at zero tolerance. Check `runs/demo/smoke/dual_arx5_gripper/fastwam/inference.json` for finite **32 × 14** actions and `exported_weights_match_dcp: true`.

### Full training

Each task needs at least two episodes for the 5% holdout. This example downloads one complete task. For all 13, use the full ARX5 snapshot and omit `--task` from `prepare`. Prepare once on shared storage.

```bash
unset RUA_LEROBOT_DIR
export RUA_DATA="$PWD/ruabench"
python -m infra.download dual_arx5_gripper --task B-COFFEE-01
python -m infra dual_arx5_gripper fastwam prepare --task B-COFFEE-01 --output runs/train
```

Start the [four-node Ray cluster](../../panda_gripper/fastwam/README.md#four-node-ray-setup) with eight GPUs per node. Run these commands once on the head node.

```bash
python -m dual_arx5_gripper.fastwam.train --output runs/train
python -m infra dual_arx5_gripper fastwam export --output runs/train
python -m dual_arx5_gripper.fastwam.infer --output runs/train
```

For [RUABench evaluation](https://github.com/RLinf/RUABench/tree/main/policy/wam/fastwam), pass the exported `.pt` file to `policy.wam.fastwam.server`. See [reusing weights and custom prompts](../../panda_gripper/fastwam/README.md#reusing-weights-and-custom-prompts) for the required sibling files, `FASTWAM_PROMPTS` and `FASTWAM_INFERENCE_SEED`.
