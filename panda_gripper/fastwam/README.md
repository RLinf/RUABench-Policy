# Panda gripper · FastWAM

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Shared implementation](../../shared/gripper/fastwam.py)

[Panda overview](../README.md) · [Repository setup](../../README.md) · [RLinf FastWAM guide](https://github.com/Iron-Wph/RLinf_v0.4/blob/3978e47047a69722c1b5091c84578c8746a801b8/examples/sft/README_rbench_fastwam.md)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Trainer | RLinf FSDP2 · `task=rbench_official` · `rbench_fastwam_panda_single` |
| Inputs | External and wrist RGB side by side (`192 × 512`) · UMT5-XXL (128 tokens) · 8-D state |
| Output at 20 Hz | **32 × 8** absolute targets · 7 joint angles (rad) and gripper width (m) |
| Diffusion | `action_shift=1.0` · 10 denoising steps · default seed 42 |
| Full training | 4 nodes × 8 GPUs · 3 epochs · global batch 256 · microbatch 8 · LR `1e-4` · 5% held out per task |
| Smoke training | 1 node · 3 steps · 1 sample per GPU · no holdout |
| RUABench | `fastwam` · `policy/wam/fastwam/panda_8dof.yaml` · port `8781` |

## Environment for both grippers

From the repository root, activate the [launcher](../../upstream_deps/README.md#launcher-and-pinned-sources), [sign in and set `RUA_DATA`](../../docs/data.md#download-only-what-you-need), and configure the [CPU converter](../../docs/data.md#gripper-conversion) (`RUA_DATA_PYTHON`). Keep the launcher active and choose one setup below. Replace `/models/fastwam` with a writable path.

### Published weights only

This example uses PyTorch 2.7.1 with CUDA 12.6 and imports FastWAM directly from the pinned checkout.

```bash
python -m infra.sources fastwam lerobot
uv venv --python 3.11 .venv-fastwam
export RUA_FASTWAM_PYTHON="$PWD/.venv-fastwam/bin/python"
uv pip install --python "$RUA_FASTWAM_PYTHON" torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu126
uv pip install --python "$RUA_FASTWAM_PYTHON" accelerate==1.12.0 av boto3 datasets==3.6.0 \
  einops gitpython hydra-core==1.3.2 imageio jsonlines numpy==1.26.4 pillow pyarrow==20.0.0 \
  rich sentencepiece termcolor transformers==4.53.2
```

### Training and inference

Use the RLinf fork with the [FSDP2 `bfloat16` gradient clipping fix](https://github.com/Iron-Wph/RLinf_v0.4/blob/3978e47047a69722c1b5091c84578c8746a801b8/rlinf/hybrid_engines/fsdp/utils.py#L786-L797). `FASTWAM_PATH` selects the pinned checkout during installation. Use this environment for all four stages.

```bash
python -m infra.sources fastwam rlinf lerobot
export RUA_RLINF_ROOT="${RUA_RLINF_ROOT:-$PWD/upstream_deps/rlinf}"
export RUA_FASTWAM_ROOT="${RUA_FASTWAM_ROOT:-$PWD/upstream_deps/fastwam}"
(cd "$RUA_RLINF_ROOT" && FASTWAM_PATH="$RUA_FASTWAM_ROOT" bash requirements/install.sh embodied --model fastwam)
export RUA_RLINF_PYTHON="$RUA_RLINF_ROOT/.venv/bin/python"
export RUA_FASTWAM_PYTHON="$RUA_RLINF_PYTHON"
export DIFFSYNTH_MODEL_BASE_PATH=/models/fastwam/wan
hf download Wan-AI/Wan2.2-TI2V-5B --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
  --include 'diffusion_pytorch_model*' --include 'Wan2.2_VAE.pth' \
  --include 'models_t5_umt5-xxl-enc-bf16.pth' --include 'google/umt5-xxl/*' \
  --local-dir "$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.2-TI2V-5B"
```

The [Wan base files](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e) total about 34 GB. To build the ActionDiT backbone in host memory, set `FASTWAM_PREPROCESS_DEVICE=cpu` before `prepare` (default `cuda:0`). To reuse a preprocessed backbone, set `FASTWAM_ACTION_DIT` to its absolute path.

### Four-node Ray setup

For full training, use identical shared paths on four hosts. Ray workers inherit the [environment at cluster startup](https://github.com/Iron-Wph/RLinf_v0.4/blob/3978e47047a69722c1b5091c84578c8746a801b8/docs/source-en/rst_source/guides/multi_node.rst#L14-L72). From the repository root in a separate shell on each host, set `HEAD_IP` to the reachable head address and `RLINF_NODE_RANK` to 0 on the head or a distinct value from 1 to 3 on the workers. On multi-interface hosts, select your network via `RLINF_COMM_NET_DEVICES`, `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` before startup.

```bash
export RUA_RLINF_ROOT="${RUA_RLINF_ROOT:-$PWD/upstream_deps/rlinf}"
source "$RUA_RLINF_ROOT/.venv/bin/activate"
export PYTHONPATH="$RUA_RLINF_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_NODE_RANK
python -c 'import rlinf, ray'
if [ "${RLINF_NODE_RANK:?Set the rank on each host}" = 0 ]; then
  ray start --head --port=6379 --node-ip-address="${HEAD_IP:?}"
else
  ray start --address="${HEAD_IP:?}:6379"
fi
```

Start the head first. For long paths, set `RAY_TMPDIR` to a short writable directory before starting Ray. In the head's launcher shell, set `HEAD_IP` again and run `export RAY_ADDRESS="${HEAD_IP:?}:6379"` before running `train`.

## Inference with published weights

Request access to [EDuoLong/fastwam](https://huggingface.co/EDuoLong/fastwam/tree/4f0e891df9148f7aa07f4f83e9e71abf5f18c760). Download the Panda bundle and Wan VAE.

```bash
export FASTWAM_BUNDLE=/models/fastwam
export DIFFSYNTH_MODEL_BASE_PATH="$FASTWAM_BUNDLE/wan"
hf download EDuoLong/fastwam --revision 4f0e891df9148f7aa07f4f83e9e71abf5f18c760 \
  --include 'wan/*' --include 'single_arm/global_step_65877/*' --local-dir "$FASTWAM_BUNDLE"
```

### Uncached instructions

The Panda release lacks the exact `C-TR-01` prompt. Download the Wan UMT5 encoder and tokenizer (11 GB) unless you already have the training weights here. Dual ARX5 only needs this download for cache misses.

```bash
hf download Wan-AI/Wan2.2-TI2V-5B --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
  --include 'models_t5_umt5-xxl-enc-bf16.pth' --include 'google/umt5-xxl/*' \
  --local-dir "$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.2-TI2V-5B"
```

### Predict on C-TR-01

`prepare --data-only` converts the reference episode. Inference uses the checkpoint's normalization statistics and caches missing prompts under the run directory, leaving the release unchanged.

```bash
python -m infra.download panda_gripper --smoke
python -m infra panda_gripper fastwam prepare --data-only --smoke --output runs/released
python -m panda_gripper.fastwam.infer --smoke --output runs/released \
  --checkpoint "$FASTWAM_BUNDLE/single_arm/global_step_65877/fastwam_65877.pt"
```

Check `runs/released/smoke/panda_gripper/fastwam/inference.json` for **32 × 8** actions. Published weights have no local distributed checkpoint (DCP), so `exported_weights_match_dcp` is `null`.

For the [RUABench FastWAM server](https://github.com/RLinf/RUABench/blob/4defb6d2d73bb902bf30eced3d0bfa5df0ecc8fc/policy/wam/fastwam/server.py), pass `--text-cache /path/to/RUABench-Policy/runs/released/smoke/panda_gripper/fastwam/text_cache` alongside `--checkpoint`. This cache contains only prompts encoded in this run.

## Training and export

Complete the [training setup](#training-and-inference). Smoke training fine-tunes the 5B video and 1B action experts on a private local Ray cluster. FSDP2 shards individual linear layers to reduce peak memory. A single 24 GiB GPU handled inference but [ran out of memory during training](../../docs/validation.md#gpu-memory-and-launch-scope).

### Three-step smoke run

Use a fresh output directory. Match `--smoke-gpus` to the number of allocated GPU IDs on one node. For long paths, set `RAY_TMPDIR` to a short writable directory.

```bash
python -m infra.download panda_gripper --smoke
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 FASTWAM_PREPROCESS_DEVICE=cpu \
  python -m infra panda_gripper fastwam run --smoke --smoke-gpus 6 --output runs/demo
```

`run` completes all four stages under `runs/demo/smoke/panda_gripper/fastwam/`. Allow about 60 GiB for the DCP alone.

| Stage | What to check |
| --- | --- |
| `prepare` | `dataset_stats.json`, `resolved-config.yaml`, `action_dit.pt` and UMT5 embeddings in `text_cache/` |
| `train` | `trained.json` points to the DCP at step 3 |
| `export` | `export.json` records the path and SHA-256 of `fastwam_global_step_3.pt` |
| `infer` | `inference.json` contains finite **32 × 8** actions and `exported_weights_match_dcp: true` after the exact DCP comparison |

### Full training

The full schedule uses upstream FSDP2 wrapping. Each task needs at least two episodes for the 5% holdout. This example downloads one complete task. For all 32, use the full Panda snapshot and omit `--task` from `prepare`. Prepare once on shared storage. Unset `RUA_LEROBOT_DIR` if it points to the smoke cache.

```bash
python -m infra.download panda_gripper --task C-TR-01
python -m infra panda_gripper fastwam prepare --task C-TR-01 --output runs/train
```

Start the [four-node Ray cluster](#four-node-ray-setup) with eight GPUs per node. Run these commands once on the head node.

```bash
python -m panda_gripper.fastwam.train --output runs/train
python -m infra panda_gripper fastwam export --output runs/train
python -m panda_gripper.fastwam.infer --output runs/train
```

## Reusing weights and custom prompts

- Pass `--checkpoint /path/to/global_step_N` to `export` in the matching training workspace. To use an existing `.pt`, pass its path to `infer --checkpoint`. Keep `dataset_stats.json`, `text_cache/` and `resolved-config.yaml` (released Panda uses `resolved-fastwam.yaml`) beside it.
- Set `FASTWAM_INFERENCE_SEED` to change diffusion noise. Text cache keys depend on exact wording. For additional [RUABench evaluation](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) prompts, set `FASTWAM_PROMPTS=/path/to/prompts.txt` (one UTF-8 instruction per line) before `prepare` without `--data-only`.
