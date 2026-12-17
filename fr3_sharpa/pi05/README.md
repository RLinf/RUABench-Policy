# FR3 + Wave01 · π0.5

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Wave01 SDK](../sdk.py)

[FR3 + Wave01 overview](../README.md) · [Repository setup](../../README.md) · [Recording format](../README.md#recording-format)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Upstream trainer & adapter | RLinf PyTorch π0.5 + DexJoCo-X (`RUABench-DexHand`) · `rbench_cuda/train.py` & `rbench_cuda/infer.py` |
| Visual & state inputs | External + right wrist RGB (left wrist masked) · 29-D (`right_arm` 7-D + `right_hand` 22-D in rad, SharpaDex `29:58`) |
| Action space & inference | **25 × 29** absolute joint targets (rad) at 20 Hz (`execute_steps=8`, `inference_steps=5`, `token_horizon=50`, `max_token_len=384`) |
| Full schedule (`train`) | 14,000 steps (eval snapshot at 12,000) · `lr=1e-4` · global batch 512 · `microbatch=16` · 4 × 8 GPUs (`save_from=1500`, `save_every=500`) |
| Smoke schedule (`--smoke`) | 2 steps · single-GPU `--diagnostic` mode · global batch 1 · `microbatch=1` |
| Base / released SFT weights | `RUA_WAVE_PI05_BASE` (`pi05_base_rlinf.safetensors`, or `Nuoya/sft-ckpt/pi05-dexhand-8tasks-12k` with `RUA_WAVE_PI05_WARM_START=1`) |
| RUABench evaluation hand-off | Policy `pi05-wave01` · `policy.vla.pi05_wave01.server` · default port `8787` |

## Environment

From the repository root, activate the [launcher](../../third_party/README.md#launcher-and-pinned-sources). Create a separate Python 3.12 environment from [DexHand's CUDA requirements](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/evaluation/pi05-requirements.txt). Keep the pinned RLinf Git checkout clean because the model checks its commit and tracked files at load time.

```bash
python -m rua_policy.sources dexhand dexjoco wave_rlinf
export RUA_DEXHAND_ROOT="${RUA_DEXHAND_ROOT:-$PWD/third_party/dexhand}"
uv venv --python 3.12 .venv-wave-pi05
export RUA_DEXHAND_PYTHON="$PWD/.venv-wave-pi05/bin/python"
uv pip install --python "$RUA_DEXHAND_PYTHON" --torch-backend cu128 \
  -r "$RUA_DEXHAND_ROOT/evaluation/pi05-requirements.txt"
"$RUA_DEXHAND_PYTHON" -c 'import cv2, h5py, torch, sentencepiece, transformers'
export CUDA_VISIBLE_DEVICES=0
```

The upstream requirements pin PyTorch 2.11.0 and Transformers 4.57.6. Dependency resolution passed for that set. The RTX 4090 replay below was verified with an existing Python 3.12 environment using PyTorch 2.9.0+cu128, TorchVision 0.24.0+cu128 and Transformers 4.57.3.

## Published checkpoint

[Fetch the reference recording](../README.md#setup), then download the [12k release](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/pi05-dexhand-8tasks-12k) and run native inference without training.

```bash
name=pi05-dexhand-8tasks-12k
hf download Nuoya/sft-ckpt "$name/contract.json" "$name/model.safetensors" \
  "$name/paligemma_tokenizer.model" --revision 971465930aed4f34c71ffd139f3cb6fa49ff2f73 \
  --local-dir /models/sft-ckpt
weights="/models/sft-ckpt/$name"
python -m rua_policy fr3_sharpa pi05 prepare --smoke --output runs/published
python -m rua_policy fr3_sharpa pi05 export --smoke --output runs/published --checkpoint "$weights"
python -m fr3_sharpa.pi05.infer --smoke --output runs/published
```

The SDK prefers the bundled tokenizer and falls back to `RUA_WAVE_PI05_BASE` for a training checkpoint. Pass the SDK directory in `runs/published/smoke/fr3_sharpa/pi05/export.json` to the RUABench server. Keep the original model, tokenizer and source directories in place.

## Training

For a two-step [smoke run](../README.md#smoke-training-and-native-inference), warm-start from the downloaded checkpoint. Use a GPU with enough memory for a full FP32 copy of the parameters, gradients and training buffers. A 24 GB RTX 4090 ran out of memory during DDP initialization. See the [memory estimate](../../docs/validation.md#gpu-memory-and-launch-scope).

```bash
export RUA_WAVE_PI05_BASE=/models/sft-ckpt/pi05-dexhand-8tasks-12k
export RUA_WAVE_PI05_WARM_START=1
python -m rua_policy fr3_sharpa pi05 run --smoke --output runs/demo
```

This initializes a new optimizer, records the starting checkpoint in `initialization.json` and is available only with `--smoke`.

For the [full schedule](../README.md#full-multi-node-schedule), start from `gs://openpi-assets/checkpoints/pi05_base`. Follow [DexJoCo's initialization instructions](https://github.com/dexjoco-x/DexJoCo-X-public/blob/47f2c990cd06a9e45743121b5c4dd86e5f9ff0b2/training/README.md#L44-L49) to obtain the [OpenPI PyTorch weights](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/README.md#converting-jax-models-to-pytorch). Save the converted file as `/models/pi05-base/pi05_base_openpi.safetensors`. Run DexJoCo's strict OpenPI-to-RLinf conversion once and verify the result against the [DexHand digest](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/validation/base/weights.sha256).

```bash
unset RUA_WAVE_PI05_WARM_START
export RUA_WAVE_PI05_BASE=/models/pi05-base
export DEXJOCO_TRAIN_WORKSPACE="$PWD/runs/pi05-conversion"
export DEXJOCO_RLINF_SOURCE="${RUA_WAVE_RLINF_ROOT:-$PWD/third_party/wave_rlinf}"
export DEXJOCO_PI05_MODEL_DIR="$RUA_WAVE_PI05_BASE"
curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$RUA_WAVE_PI05_BASE/paligemma_tokenizer.model"
"$RUA_DEXHAND_PYTHON" "${RUA_DEXJOCO_ROOT:-$PWD/third_party/dexjoco}/training/run.py" egopi convert_base
printf '%s  %s\n' "$(cat "$RUA_DEXHAND_ROOT/validation/base/weights.sha256")" \
  "$RUA_WAVE_PI05_BASE/pi05_base_rlinf.safetensors" | sha256sum --check
```
