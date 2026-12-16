# FR3 + Wave01 · π0.5

[Recipe](recipe.json) · [FR3 + Wave01 overview](../README.md) · [Repository setup](../../README.md) · [Recording format](../../data/fr3_sharpa/README.md)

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

## Usage

Use the [DexHand CUDA environment](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/evaluation/pi05-requirements.txt) (`RUA_DEXHAND_PYTHON`) with the pinned [DexJoCo-X](https://github.com/dexjoco-x/DexJoCo-X-public/tree/47f2c990cd06a9e45743121b5c4dd86e5f9ff0b2) and [RLinf](https://github.com/RLinf/RLinf/tree/e1d1bac185fc8d2718c25df9ae8a9089893c46c2) checkouts (keep RLinf in a clean Git checkout because its commit SHA is verified at model load).

```bash
python -m rua_policy.sources dexhand dexjoco wave_rlinf
export RUA_DEXHAND_PYTHON=/envs/wave-pi05/bin/python
export CUDA_VISIBLE_DEVICES=0
```

## Published checkpoint

With access to the [12k release](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/pi05-dexhand-8tasks-12k), download `contract.json`, `model.safetensors` and `paligemma_tokenizer.model` to one directory. After [fetching the reference episode](../README.md#setup), use the following commands to run inference without training.

```bash
weights=/models/pi05-dexhand-8tasks-12k
python -m rua_policy fr3_sharpa pi05 prepare --smoke --output runs/published
python -m rua_policy fr3_sharpa pi05 export --smoke --output runs/published --checkpoint "$weights"
python -m rua_policy fr3_sharpa pi05 infer --smoke --output runs/published
```

The SDK reads the tokenizer from the published checkpoint when `RUA_WAVE_PI05_BASE` is unset. Pass the SDK directory recorded in `runs/published/smoke/fr3_sharpa/pi05/export.json` to the RUABench server.

## Training

For a two-step smoke check, warm-start from the published weights.

```bash
export RUA_WAVE_PI05_BASE=/models/pi05-dexhand-8tasks-12k
export RUA_WAVE_PI05_WARM_START=1
python -m rua_policy fr3_sharpa pi05 run --smoke --output runs/demo
```

`RUA_WAVE_PI05_WARM_START=1` resets the optimizer, records provenance in `initialization.json`, and is permitted only with `--smoke`.

For training from the converted base model, unset `RUA_WAVE_PI05_WARM_START` and point `RUA_WAVE_PI05_BASE` at a directory containing `pi05_base_rlinf.safetensors` matching [the upstream SHA-256](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/validation/base/weights.sha256) and `paligemma_tokenizer.model`.

`export` assembles `<work>/sdk/<checkpoint_name>` containing `contract.json`, `model.safetensors`, `rbench_cuda/infer.py`, `rbench_cuda/joints.json`, and links to `DexJoCo-X`, `RLinf`, and `paligemma_tokenizer.model`. `infer` loads `JointPolicy` directly from that SDK bundle and writes the verified **25 × 29** prediction to `inference.json`. Pass the same `sdk/<checkpoint_name>` directory to `policy.vla.pi05_wave01.server` in [`RLinf/RUABench`](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) for benchmark evaluation.
