# Panda gripper · FastWAM

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Shared implementation](../../shared/gripper/fastwam.py)

[Panda overview](../README.md) · [Repository setup](../../README.md)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Trainer | RLinf FSDP2 |
| Inputs | External and wrist RGB side by side (`192 × 512`) · UMT5-XXL (128 tokens) · 8-D state |
| Output at 20 Hz | **32 × 8** absolute targets · 7 joint angles (rad) and gripper width (m) |
| Diffusion | `action_shift=1.0` · 10 denoising steps · default seed 42 |
| Full training | 4 nodes × 8 GPUs · 3 epochs · global batch 256 · microbatch 8 · LR `1e-4` · 5% held out per task |
| Smoke training | 1 node · 3 steps · 1 sample per GPU · no holdout |
| RUABench | `fastwam` · `policy/wam/fastwam/panda_8dof.yaml` · port `8781` |

## Inference with published weights

From the repository root, complete the [environment setup](../../README.md#run-a-released-policy) for this model. Keep the launcher active.

```bash
python -m infra.replay panda_gripper/fastwam
```

The launcher downloads the [official checkpoint](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/panda_gripper/fastwam) to `./ruabench/ckpt/panda_gripper/fastwam` by default, verifies the files and converts one `C-TR-01` recording. FastWAM loads the saved statistics and uses Wan to encode the instruction into a new `text_cache/` in the run directory.

Check `runs/replay.*/smoke/panda_gripper/fastwam/inference.json` for `shape: [32, 8]` and `execute_steps: 32`.

To save the verified `fastwam.pt` path without inference, use `--weights-only`.

```bash
WEIGHTS=$(python -m infra.replay panda_gripper/fastwam --weights-only)
printf '%s\n' "$WEIGHTS"
```

The public bundle has no distributed optimizer state. For training, use the [RLinf environment and full Wan download](#training-and-inference).

## Environment for both grippers

Follow [Run a released policy](../../README.md#run-a-released-policy) for the launcher and [CPU converter](../../docs/data.md#gripper-conversion). Run from the repository root with the launcher active. Choose one environment below.

### Published weights only

Install this environment for inference with either gripper. The Wan VAE, text encoder and tokenizer are shared (14.20 GB).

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

```bash
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/.cache/backbones"
hf download Wan-AI/Wan2.2-TI2V-5B \
  --include 'Wan2.2_VAE.pth' --include 'models_t5_umt5-xxl-enc-bf16.pth' \
  --include 'google/umt5-xxl/*' \
  --local-dir "$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.2-TI2V-5B"
```

Continue to [Panda inference](#inference-with-published-weights) or [dual ARX5 inference](../../dual_arx5_gripper/fastwam/README.md#inference-with-published-weights).

### Training and inference

Use RLinf with FSDP2 gradient clipping for `bfloat16`. Set `FASTWAM_PATH` during installation to use the same FastWAM source for all four stages.

```bash
python -m infra.sources fastwam rlinf lerobot
export RUA_RLINF_ROOT="${RUA_RLINF_ROOT:-$PWD/upstream_deps/rlinf}"
export RUA_FASTWAM_ROOT="${RUA_FASTWAM_ROOT:-$PWD/upstream_deps/fastwam}"
(cd "$RUA_RLINF_ROOT" && FASTWAM_PATH="$RUA_FASTWAM_ROOT" bash requirements/install.sh embodied --model fastwam)
export RUA_RLINF_PYTHON="$RUA_RLINF_ROOT/.venv/bin/python"
export RUA_FASTWAM_PYTHON="$RUA_RLINF_PYTHON"
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/.cache/backbones"
hf download Wan-AI/Wan2.2-TI2V-5B \
  --include 'diffusion_pytorch_model*' --include 'Wan2.2_VAE.pth' \
  --include 'models_t5_umt5-xxl-enc-bf16.pth' --include 'google/umt5-xxl/*' \
  --local-dir "$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.2-TI2V-5B"
```

The [Wan base files](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) total about 34 GB. To build the ActionDiT backbone in host memory, set `FASTWAM_PREPROCESS_DEVICE=cpu` before `prepare` (default `cuda:0`). To reuse a preprocessed backbone, set `FASTWAM_ACTION_DIT` to the existing file.

### Four-node Ray setup

For full training, use identical shared paths on four hosts. Ray workers inherit the environment at startup. From the repository root in a separate shell on each host, set `HEAD_IP` to the reachable head address and `RLINF_NODE_RANK` to 0 on the head or a distinct value from 1 to 3 on the workers. On multi-interface hosts, select your network via `RLINF_COMM_NET_DEVICES`, `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` before startup.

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

## Training and export

Complete [training setup](#training-and-inference) first. Smoke training fine-tunes the 5B video and 1B action experts on one host with Ray. FSDP2 shards individual linear layers to reduce peak memory. A single 24 GiB GPU handled inference but [ran out of memory during training](../../docs/validation.md#gpu-memory-and-launch-scope).

### Three-step smoke run

Use a fresh output directory. Match `--smoke-gpus` to the number of allocated GPU IDs on one node. For long paths, set `RAY_TMPDIR` to a short writable directory.

```bash
export RUA_DATA="$PWD/ruabench"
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

The full schedule uses upstream FSDP2 wrapping. Each task needs at least two episodes for the 5% holdout. This example downloads one complete task. For all 32, use the full Panda snapshot and omit `--task` from `prepare`. Prepare once on shared storage.

```bash
unset RUA_LEROBOT_DIR
export RUA_DATA="$PWD/ruabench"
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

- To export an existing distributed checkpoint (DCP), use `export --checkpoint` with the training step directory in its original workspace. To run an exported model, pass the `.pt` file to `infer --checkpoint` and keep `dataset_stats.json` and `resolved-config.yaml` beside it.
- To encode extra prompts before evaluation, set `FASTWAM_PROMPTS` to a UTF-8 file containing one instruction per line, then run `prepare` without `--data-only`. The cache key depends on the exact wording. Use `FASTWAM_INFERENCE_SEED` to change the diffusion noise.
