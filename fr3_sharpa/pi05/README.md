# FR3 + Wave01 · π0.5

[Wave01 setup](../README.md#setup) · [Recording format](../README.md#recording-format) · [Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [SDK](../sdk.py)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Trainer and adapter | RLinf PyTorch π0.5 + DexJoCo-X with the DexHand adapter |
| Inputs | External + right wrist RGB, masked left wrist, 29 joint angles in radians and task instruction |
| Output | **25 × 29** absolute joint targets at 20 Hz · 8 execution steps · 5 inference steps · 50 action tokens · `max_token_len=384` |
| Full training | 14,000 updates · 12,000-step evaluation snapshot · peak LR `1e-4` · global batch 512 · microbatch 16 · 4 × 8 GPUs · save every 500 from step 1,500 |
| Smoke training | 2 updates · single-GPU `--diagnostic` mode · global batch and microbatch 1 |
| RUABench server | `pi05-wave01` · `policy.vla.pi05_wave01.server` · port `8787` |

## Environment

Use the [launcher](../../upstream_deps/README.md#launcher-and-pinned-sources) from the repository root. These packages match the tested Python 3.12 environment for Wave01 π0.5.

```bash
python -m infra.sources dexhand dexjoco wave_rlinf
export RUA_DEXHAND_ROOT="${RUA_DEXHAND_ROOT:-$PWD/upstream_deps/dexhand}"
uv venv --python 3.12 .venv-wave-pi05
export RUA_DEXHAND_PYTHON="$PWD/.venv-wave-pi05/bin/python"
uv pip install --python "$RUA_DEXHAND_PYTHON" --torch-backend cu128 torch==2.9.0 torchvision==0.24.0
uv pip install --python "$RUA_DEXHAND_PYTHON" numpy==1.26.4 pillow==12.2.0 safetensors==0.7.0 \
  h5py==3.16.0 scipy==1.15.3 sentencepiece==0.2.2 einops==0.8.1 transformers==4.57.3 \
  opencv-python-headless==4.11.0.86 requests==2.34.2
"$RUA_DEXHAND_PYTHON" -c 'import cv2, h5py, torch, sentencepiece, transformers'
```

## Published checkpoint

From the repository root, complete the [environment setup](../../README.md#run-a-released-policy) for this model. Keep the launcher active.

```bash
python -m infra.replay fr3_sharpa/pi05
```

The launcher downloads the [official checkpoint](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/fr3_sharpa/pi05) to `./ruabench/ckpt/fr3_sharpa/pi05` by default, verifies the files and converts one `W-U08` recording. It verifies the tokenizer, adapter and joint order, prepares the contract locally and exports an SDK. The release remains unchanged.

Check `runs/replay.*/smoke/fr3_sharpa/pi05/inference.json` for `shape: [25, 29]` and `execute_steps: 8`.

To prepare the 12,000-step release for smoke training, capture the verified directory without running inference.

```bash
WEIGHTS=$(python -m infra.replay fr3_sharpa/pi05 --weights-only)
printf '%s\n' "$WEIGHTS"
```

Keep the source weights and tokenizer cache in place. For a local training checkpoint without a tokenizer, `export` reads it from `RUA_WAVE_PI05_BASE`.

## Training

For a two-step smoke run, warm-start from the [12k download](#published-checkpoint) with a fresh optimizer. This mode requires `--smoke` and records the source in `initialization.json`.

**GPU memory.** A 24 GB RTX 4090 ran out of memory during DDP initialization. FP32 parameters and gradients alone need [about 25 GiB per GPU](../../docs/validation.md#gpu-memory-and-launch-scope). ZeRO-1 shards optimizer state only. Use a larger-memory GPU.

```bash
export RUA_DATA="$PWD/ruabench"
python -m infra.download fr3_sharpa --smoke
export RUA_WAVE_PI05_BASE="${WEIGHTS:?Run the weights-only command above first}"
export RUA_WAVE_PI05_WARM_START=1
python -m infra fr3_sharpa pi05 prepare --smoke --output runs/demo
python -m fr3_sharpa.pi05.train --smoke --output runs/demo
python -m infra fr3_sharpa pi05 export --smoke --output runs/demo
python -m fr3_sharpa.pi05.infer --smoke --output runs/demo
```

### Full training

Start from `gs://openpi-assets/checkpoints/pi05_base` on shared storage. Follow `training/README.md` in the DexJoCo checkout and the [OpenPI PyTorch conversion guide](https://github.com/Physical-Intelligence/openpi#converting-jax-models-to-pytorch) using the JAX directory containing `params/`. Save the converted `model.safetensors` as `$PWD/.cache/backbones/pi05-base/pi05_base_openpi.safetensors`.

On one host, convert to RLinf and verify the expected SHA-256 before training.

```bash
unset RUA_WAVE_PI05_WARM_START
export model=pi05
export RUA_WAVE_PI05_BASE="$PWD/.cache/backbones/pi05-base"
export DEXJOCO_TRAIN_WORKSPACE="$PWD/runs/pi05-conversion"
export DEXJOCO_RLINF_SOURCE="${RUA_WAVE_RLINF_ROOT:-$PWD/upstream_deps/wave_rlinf}"
export DEXJOCO_PI05_MODEL_DIR="$RUA_WAVE_PI05_BASE"
curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$RUA_WAVE_PI05_BASE/paligemma_tokenizer.model"
"$RUA_DEXHAND_PYTHON" "${RUA_DEXJOCO_ROOT:-$PWD/upstream_deps/dexjoco}/training/run.py" egopi convert_base
printf '%s  %s\n' "$(cat "$RUA_DEXHAND_ROOT/validation/base/weights.sha256")" \
  "$RUA_WAVE_PI05_BASE/pi05_base_rlinf.safetensors" | sha256sum --check
```

On every host, unset `RUA_WAVE_PI05_WARM_START`, set `RUA_WAVE_PI05_BASE` to the verified directory and follow the [multi-node schedule](../README.md#full-multi-node-schedule) with `model=pi05`.
