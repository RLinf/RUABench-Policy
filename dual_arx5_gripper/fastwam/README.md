# FastWAM · Dual ARX5 grippers

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Shared implementation](../../shared/gripper/fastwam.py)

[Dual ARX5 overview](../README.md) · [Repository setup](../../README.md) · [Shared FastWAM guide](../../panda_gripper/fastwam/README.md)

[This recipe](recipe.json) places the external view above the two wrist views in a `384 × 320` mosaic, encodes instructions to 160 UMT5-XXL tokens, and uses an action shift of `5.0`. Each 20 Hz prediction returns **32 × 14** absolute targets ordered **physical left arm first, then right arm** (`6` joint angles in radians + `1` gripper width in metres per arm).

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Upstream trainer & config | RLinf FSDP2 + FastWAM · `task=rbench_dual_arx5` · `rbench_fastwam_arx5_dual` |
| Visual, text & state inputs | External-over-wrists 3-view mosaic (`384 × 320`) · UMT5-XXL (`context_length=160`) · 14-D (`left` 7-D, `right` 7-D) |
| Action space & diffusion | **32 × 14** absolute targets · `action_shift=5.0` · `denoise_steps=10` |
| Full schedule (`train`) | 3 epochs · global batch 256 (`micro=8`) · `lr=1e-4` · 4 × 8 GPUs (Ray FSDP2) · 5% validation split |
| Smoke schedule (`--smoke`) | 3 steps · single-node local Ray · `micro_batch_size=1` · `val_set_proportion=0.0` |
| Backbone & released weights | `DIFFSYNTH_MODEL_BASE_PATH` (`Wan-AI/Wan2.2-TI2V-5B`) · released bundle: `EDuoLong/fastwam/dual_arm/global_step_17500` |
| RUABench evaluation hand-off | Policy `fastwam` (`wam`) · contract `policy/wam/fastwam/arx5_dual_14dof.yaml` · default port `8781` |

## Inference with published weights

Follow the [shared FastWAM environment setup](../../panda_gripper/fastwam/README.md#environment-for-both-grippers) and obtain access to [`EDuoLong/fastwam`](https://huggingface.co/EDuoLong/fastwam/tree/4f0e891df9148f7aa07f4f83e9e71abf5f18c760). With `RUA_DATA` and the data and FastWAM interpreters configured, run the reference coffee episode using the released dual-arm checkpoint and its own normalization statistics.

```bash
export FASTWAM_BUNDLE=/models/fastwam
export DIFFSYNTH_MODEL_BASE_PATH="$FASTWAM_BUNDLE/wan"
hf download EDuoLong/fastwam --revision 4f0e891df9148f7aa07f4f83e9e71abf5f18c760 \
  --include 'wan/*' --include 'dual_arm/global_step_17500/*' --local-dir "$FASTWAM_BUNDLE"
python -m rua_policy.download dual_arx5_gripper --smoke
python -m rua_policy dual_arx5_gripper fastwam prepare --data-only --smoke --output runs/released
python -m dual_arx5_gripper.fastwam.infer --smoke --output runs/released \
  --checkpoint "$FASTWAM_BUNDLE/dual_arm/global_step_17500/fastwam_17500.pt"
```

Inspect `runs/released/smoke/dual_arx5_gripper/fastwam/inference.json` for the **32 × 14** prediction. The DCP parity field is `null` for published weights. The bundle includes the exact `B-COFFEE-01` reference prompt. For an uncached instruction, [download the Wan UMT5 encoder and tokenizer](../../panda_gripper/fastwam/README.md#inference-with-published-weights) before inference.

## Training and export

Follow the [shared training setup and Wan download](../../panda_gripper/fastwam/README.md#environment-for-both-grippers). The three-step smoke run trains about 6B parameters with FSDP2 sharding each linear layer. This example uses six GPUs on one node. A single 24 GiB GPU supports the published-weight inference example above.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export FASTWAM_PREPROCESS_DEVICE=cpu
python -m rua_policy.download dual_arx5_gripper --smoke
python -m rua_policy dual_arx5_gripper fastwam run --smoke --smoke-gpus 6 --output runs/demo
```

The smoke profile converts `B-COFFEE-01`, prepares `dataset_stats.json`, `resolved-config.yaml`, `action_dit.pt`, and `text_cache/` across `cam_high`, `cam_left_wrist`, and `cam_right_wrist`, runs three FSDP2 optimizer updates, exports `fastwam_global_step_3.pt`, and verifies a finite **32 × 14** prediction with zero-tolerance DCP parity (`exported_weights_match_dcp: true` in `inference.json`).

For individual stages, run `prepare`, `train`, `export`, then `infer`. Keep `--smoke-gpus` only for `train` and set it to the number of visible GPUs. Override diffusion noise with `FASTWAM_INFERENCE_SEED` (default `42`), and pre-cache extra prompts before `prepare` via `FASTWAM_PROMPTS` when needed (see [reusing weights and custom prompts](../../panda_gripper/fastwam/README.md#reusing-weights-and-custom-prompts)).

Omit `--smoke` and `--smoke-gpus` for the full 4-node, 32-GPU, 3-epoch training schedule with a 5% validation holdout per task. Hand off the exported `.pt` bundle (with its sibling `resolved-config.yaml`, `dataset_stats.json`, and `text_cache/`) to `policy.wam.fastwam.server` in [`RLinf/RUABench`](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) for bimanual benchmark evaluation.
