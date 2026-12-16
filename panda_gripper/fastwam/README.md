# FastWAM · Panda gripper

[Recipe](recipe.json) · [Panda overview](../README.md) · [Repository setup](../../README.md) · [RLinf FastWAM guide](https://github.com/Iron-Wph/RLinf_v0.4/blob/3978e47047a69722c1b5091c84578c8746a801b8/examples/sft/README_rbench_fastwam.md)

[This recipe](recipe.json) places the external and wrist RGB images side by side (`192 × 512`), encodes instructions to 128 UMT5-XXL tokens, and uses an action shift of `1.0`. Each 20 Hz prediction returns **32 × 8** absolute targets (`7` arm joint angles in radians and `1` gripper width in metres).

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Upstream trainer & config | RLinf FSDP2 + FastWAM · `task=rbench_official` · `rbench_fastwam_panda_single` |
| Visual, text & state inputs | Side-by-side external + wrist mosaic (`192 × 512`) · UMT5-XXL (`context_length=128`) · 8-D proprioception |
| Action space & diffusion | **32 × 8** absolute targets (`7 arm rad + 1 gap m`) · `action_shift=1.0` · `denoise_steps=10` |
| Full schedule (`train`) | 3 epochs · global batch 256 (`micro=8`) · `lr=1e-4` · 4 × 8 GPUs (Ray FSDP2) · 5% validation split |
| Smoke schedule (`--smoke`) | 3 steps · single-node local Ray · `micro_batch_size=1` · `val_set_proportion=0.0` |
| Backbone & released weights | `DIFFSYNTH_MODEL_BASE_PATH` (`Wan-AI/Wan2.2-TI2V-5B`) · released bundle: `EDuoLong/fastwam/single_arm/global_step_65877` |
| RUABench evaluation hand-off | Policy `fastwam` (`wam`) · contract `policy/wam/fastwam/panda_8dof.yaml` · default port `8781` |

## Environment for both grippers

Use the pinned `fastwam` and `rlinf` checkouts. The RLinf fork includes the [FSDP2 `bfloat16` gradient clipping fix](https://github.com/Iron-Wph/RLinf_v0.4/blob/3978e47047a69722c1b5091c84578c8746a801b8/rlinf/hybrid_engines/fsdp/utils.py#L786-L797). Share its CUDA environment across both `RUA_RLINF_PYTHON` and `RUA_FASTWAM_PYTHON`, passing `FASTWAM_PATH` during installation so RLinf imports the pinned FastWAM tree:

```bash
(cd "$RUA_RLINF_ROOT" && FASTWAM_PATH="$RUA_FASTWAM_ROOT" bash requirements/install.sh embodied --model fastwam)
export RUA_RLINF_PYTHON="$RUA_RLINF_ROOT/.venv/bin/python"
export RUA_FASTWAM_PYTHON="$RUA_RLINF_PYTHON"
export DIFFSYNTH_MODEL_BASE_PATH=/path/to/models
```

For training, place [`Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e) under `$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.2-TI2V-5B/` (including the DiT shards, `Wan2.2_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`, and `google/umt5-xxl/`). Set `FASTWAM_ACTION_DIT` to reuse an existing preprocessed ActionDiT backbone during `prepare`.

## Inference with published weights

Request access to [`EDuoLong/fastwam`](https://huggingface.co/EDuoLong/fastwam/tree/4f0e891df9148f7aa07f4f83e9e71abf5f18c760) and sign in with `hf auth login`. Set `RUA_DATA`, `RUA_DATA_PYTHON`, and `RUA_FASTWAM_PYTHON` as in [environment setup](../../third_party/README.md). The published embedding cache omits the exact instruction from the Panda `C-TR-01` reference episode. Download the Wan UMT5 encoder and tokenizer below so `infer` can encode that instruction once.

```bash
export FASTWAM_BUNDLE=/models/fastwam
export DIFFSYNTH_MODEL_BASE_PATH="$FASTWAM_BUNDLE/wan"
hf download EDuoLong/fastwam --revision 4f0e891df9148f7aa07f4f83e9e71abf5f18c760 \
  --include 'wan/*' --include 'single_arm/global_step_65877/*' --local-dir "$FASTWAM_BUNDLE"
hf download Wan-AI/Wan2.2-TI2V-5B --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
  --include 'models_t5_umt5-xxl-enc-bf16.pth' --include 'google/umt5-xxl/*' \
  --local-dir "$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.2-TI2V-5B"
python -m rua_policy.download panda_gripper --smoke
python -m rua_policy panda_gripper fastwam prepare --data-only --smoke --output runs/released
python -m rua_policy panda_gripper fastwam infer --smoke --output runs/released \
  --checkpoint "$FASTWAM_BUNDLE/single_arm/global_step_65877/fastwam_65877.pt"
```

`prepare --data-only` converts the recorded episode without initializing the training backbone or recomputing normalization statistics. `infer` reads the checkpoint's own cache first and stores newly encoded prompts under the run's `text_cache/`, leaving the published bundle unchanged. Check `runs/released/smoke/panda_gripper/fastwam/inference.json` for the prediction. A published `.pt` file has no local DCP to compare against, so `exported_weights_match_dcp` is `null`.

To replay this instruction with the [RUABench FastWAM server](https://github.com/RLinf/RUABench/blob/4defb6d2d73bb902bf30eced3d0bfa5df0ecc8fc/policy/wam/fastwam/server.py), pass `--text-cache runs/released/smoke/panda_gripper/fastwam/text_cache` alongside `--checkpoint`. That directory contains only prompts encoded in this run.

## Training and export

From the repository root, set `RUA_DATA` and allocate sufficient GPU memory for the 5B model and optimizer (`RAY_TMPDIR` can be set to a short writable directory if needed for Ray sockets):

```bash
export CUDA_VISIBLE_DEVICES=0
python -m rua_policy panda_gripper fastwam run --smoke --output runs/demo
```

Replace `run` with a stage name below to run step by step under `runs/demo/smoke/panda_gripper/fastwam/`:

| Stage | Result |
| --- | --- |
| `prepare` | Computes `dataset_stats.json` over the selected LeRobot tasks, writes `resolved-config.yaml`, prepares `action_dit.pt`, and caches UMT5-XXL embeddings in `text_cache/`. |
| `train` | Runs RLinf FSDP2 SFT (private local Ray session in `--smoke` mode) and records the saved distributed checkpoint (DCP) in `trained.json`. |
| `export` | Extracts `mot` and `proprio_encoder` tensors from the DCP into a standalone `fastwam_global_step_<N>.pt` bundle and records its SHA-256 in `export.json`. |
| `infer` | Reloads the exported `.pt` bundle (and compares against the local DCP at zero tolerance when present) to predict **32 × 8** actions on a recorded observation (`inference.json`). |

For full 4-node × 8-GPU training, omit `--smoke` (requires at least 2 episodes per task for the 5% validation split), run `prepare` once on shared storage, start a [4-node Ray cluster](https://github.com/Iron-Wph/RLinf_v0.4/blob/3978e47047a69722c1b5091c84578c8746a801b8/examples/sft/README_rbench_fastwam.md#L49) (`RAY_ADDRESS`, `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`, `RLINF_COMM_NET_DEVICES`), and launch `train` once from the head node.

## Reusing weights and custom prompts

- **Exporting or running another checkpoint.** Pass `--checkpoint /path/to/global_step_N` to `export`, or pass a standalone `.pt` file (`--checkpoint /path/to/model.pt`) to `infer` alongside its sibling `resolved-config.yaml` (or `resolved-fastwam.yaml`), `dataset_stats.json`, and `text_cache/`.
- **Diffusion seed and extra prompts.** `FASTWAM_INFERENCE_SEED` controls diffusion sampling noise during `infer` (default `42`). Because `text_cache/` uses exact-text SHA-256 lookups, set `FASTWAM_PROMPTS=/path/to/prompts.txt` (one UTF-8 instruction per line) before `prepare` if you plan to run downstream inference or [`RLinf/RUABench`](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) evaluation on additional instruction paraphrases.
