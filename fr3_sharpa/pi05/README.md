# FR3 + Wave01 · π0.5

[Wave01 setup](../README.md#setup) · [Recording format](../README.md#recording-format) · [Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [SDK](../sdk.py)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Trainer and adapter | RLinf PyTorch π0.5 + DexJoCo-X · DexHand `rbench_cuda/train.py` and `rbench_cuda/infer.py` |
| Inputs | External + right wrist RGB, masked left wrist, 29 joint angles in radians and task instruction |
| Output | **25 × 29** absolute joint targets at 20 Hz · 8 execution steps · 5 inference steps · 50 action tokens · `max_token_len=384` |
| Full training | 14,000 updates · 12,000-step evaluation snapshot · peak LR `1e-4` · global batch 512 · microbatch 16 · 4 × 8 GPUs · save every 500 from step 1,500 |
| Smoke training | 2 updates · single-GPU `--diagnostic` mode · global batch and microbatch 1 |
| RUABench server | `pi05-wave01` · `policy.vla.pi05_wave01.server` · port `8787` |

## Environment

Complete [Wave01 setup](../README.md#setup) once. From the repository root, keep the launcher active while creating a separate Python 3.12 environment. The model verifies the pinned RLinf commit and tracked files.

```bash
python -m infra.sources dexhand dexjoco wave_rlinf
export RUA_DEXHAND_ROOT="${RUA_DEXHAND_ROOT:-$PWD/upstream_deps/dexhand}"
uv venv --python 3.12 .venv-wave-pi05
export RUA_DEXHAND_PYTHON="$PWD/.venv-wave-pi05/bin/python"
uv pip install --python "$RUA_DEXHAND_PYTHON" --torch-backend cu128 \
  -r "$RUA_DEXHAND_ROOT/evaluation/pi05-requirements.txt"
"$RUA_DEXHAND_PYTHON" -c 'import cv2, h5py, torch, sentencepiece, transformers'
export CUDA_VISIBLE_DEVICES=0
```

[DexHand's requirements](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/evaluation/pi05-requirements.txt) resolved with PyTorch 2.11.0 and Transformers 4.57.6. The RTX 4090 replay used Python 3.12, PyTorch 2.9.0+cu128, TorchVision 0.24.0+cu128 and Transformers 4.57.3.

## Published checkpoint

Download the [12k release](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/pi05-dexhand-8tasks-12k) for replay or smoke training. For [full training](#full-training), skip the release.

```bash
name=pi05-dexhand-8tasks-12k
sft_root=/models/sft-ckpt
hf download Nuoya/sft-ckpt "$name/contract.json" "$name/model.safetensors" \
  "$name/paligemma_tokenizer.model" --revision 971465930aed4f34c71ffd139f3cb6fa49ff2f73 \
  --local-dir "$sft_root"
pi05_weights="$sft_root/$name"
```

Run native inference using the bundled tokenizer. For a trained checkpoint without a tokenizer, `export` reads it from `RUA_WAVE_PI05_BASE`.

```bash
python -m infra fr3_sharpa pi05 prepare --smoke --output runs/published
python -m infra fr3_sharpa pi05 export --smoke --output runs/published --checkpoint "$pi05_weights"
python -m fr3_sharpa.pi05.infer --smoke --output runs/published
```

Check [the prediction and SDK path](../README.md#inference-from-a-published-checkpoint) under `runs/published/smoke/fr3_sharpa/pi05/`.

## Training

For a two-step smoke run, warm-start from the [12k download](#published-checkpoint) with a fresh optimizer. This mode requires `--smoke` and records the source in `initialization.json`.

**GPU memory.** A 24 GB RTX 4090 ran out of memory during DDP initialization. FP32 parameters and gradients alone need [about 25 GiB per GPU](../../docs/validation.md#gpu-memory-and-launch-scope). ZeRO-1 shards optimizer state only. Use a larger-memory GPU.

```bash
export RUA_WAVE_PI05_BASE="$pi05_weights"
export RUA_WAVE_PI05_WARM_START=1
python -m infra fr3_sharpa pi05 prepare --smoke --output runs/demo
python -m fr3_sharpa.pi05.train --smoke --output runs/demo
python -m infra fr3_sharpa pi05 export --smoke --output runs/demo
python -m fr3_sharpa.pi05.infer --smoke --output runs/demo
```

### Full training

Start from `gs://openpi-assets/checkpoints/pi05_base`. Follow [DexJoCo's initialization instructions](https://github.com/dexjoco-x/DexJoCo-X-public/blob/47f2c990cd06a9e45743121b5c4dd86e5f9ff0b2/training/README.md#L44-L49) and the [OpenPI PyTorch conversion guide](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/README.md#converting-jax-models-to-pytorch). Use the JAX checkpoint directory containing `params/`. Save the resulting `model.safetensors` as `/models/pi05-base/pi05_base_openpi.safetensors` on shared storage.

On one host, convert to RLinf and verify the [DexHand digest](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/validation/base/weights.sha256). The trainer checks this digest before loading the base.

```bash
unset RUA_WAVE_PI05_WARM_START
export model=pi05
export RUA_WAVE_PI05_BASE=/models/pi05-base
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
