# FR3 + Wave01 · GR00T N1.7

[Recipe](recipe.json) · [FR3 + Wave01 overview](../README.md) · [Repository setup](../../README.md) · [Recording format](../../data/fr3_sharpa/README.md)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Upstream trainer & adapter | NVIDIA Isaac-GR00T (`wave01_config.py`, `NEW_EMBODIMENT`) · `gr00t_book/stop_after.py` & `gr00t_book/infer.py` |
| Visual & state inputs | External + right wrist MP4 videos (20 Hz) · 29-D (`right_arm` 7-D + `right_hand` 22-D in rad) |
| Action space & inference | **25 × 29** absolute joint targets (rad) at 20 Hz (`execute_steps=8`) · normalization from the checkpoint processor |
| Full schedule (`train`) | 42,200 scheduled steps (`stop_after=42000`) · `lr=1e-4` · `warmup=0.05` · `wd=1e-5` · global batch 512 · 4 × 8 GPUs (`save_every=500`) |
| Smoke schedule (`--smoke`) | 2 steps · 1 × 1 GPU · global batch 1 · tunes LLM, visual, projector, and diffusion model |
| Base / released SFT weights | `RUA_WAVE_GR00T_BASE` (`GR00T-N1.7-3B` or `Nuoya/sft-ckpt/gr00t-n17-dexhand-8tasks-42k`) + `RUA_WAVE_COSMOS` |
| RUABench evaluation hand-off | Policy `gr00t-wave01` · `policy.vla.gr00t_wave01.server` · default port `8786` |

## Usage

Use the [pinned NVIDIA Isaac-GR00T environment](https://github.com/NVIDIA/Isaac-GR00T/tree/708617f5716c63fc0a327391492ea2b91977ae90) (`RUA_WAVE_GR00T_PYTHON`) with PyArrow and the dependencies listed in the [FR3 + Wave01 setup](../README.md#setup).

```bash
python -m rua_policy.sources dexhand wave_gr00t
export RUA_WAVE_GR00T_PYTHON=/envs/wave-gr00t/bin/python
export RUA_WAVE_COSMOS=/models/nvidia/Cosmos-Reason2-2B
export CUDA_VISIBLE_DEVICES=0
```

## Published checkpoint

With access to the [42k release](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/gr00t-n17-dexhand-8tasks-42k), download both model shards, their index and all top-level JSON files. Point `RUA_WAVE_COSMOS` to the bundled `nvidia/Cosmos-Reason2-2B` directory or a shared local snapshot. After [fetching the reference episode](../README.md#setup), run inference without training.

```bash
weights=/models/gr00t-n17-dexhand-8tasks-42k
python -m rua_policy fr3_sharpa gr00t prepare --smoke --output runs/published
python -m rua_policy fr3_sharpa gr00t export --smoke --output runs/published --checkpoint "$weights"
python -m rua_policy fr3_sharpa gr00t infer --smoke --output runs/published
```

The released processor uses `use_percentiles=true` and a padded model horizon of 40. Its Wave01 action configuration selects 25 steps. Pass the SDK directory recorded in `runs/published/smoke/fr3_sharpa/gr00t/export.json` to the RUABench server.

## Training

The [upstream training command](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/README.md#gr00t-n17) sets `--no-use-percentiles`. Inference always uses the exported processor settings.

```bash
export RUA_WAVE_GR00T_BASE=/models/GR00T-N1.7-3B
python -m rua_policy fr3_sharpa gr00t run --smoke --output runs/demo
```

For a smoke run starting from the [published Wave01 GR00T checkpoint](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/gr00t-n17-dexhand-8tasks-42k), point `RUA_WAVE_GR00T_BASE` at that directory (and `RUA_WAVE_COSMOS` at its bundled `nvidia/Cosmos-Reason2-2B` subdirectory or a shared local Cosmos snapshot).

The [Wave01 modality configuration](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/gr00t_book/wave01_config.py) registers `NEW_EMBODIMENT` with `external` and `right_wrist` views and encodes both state and action as 7 right-arm angles followed by 22 hand angles in absolute radians.

`export` assembles `<work>/sdk/<checkpoint_name>` containing `config.json`, `processor_config.json`, `statistics.json`, `embodiment_id.json`, `model*.safetensors`, `infer.py`, `wave01_config.py`, `joints.json`, and links to `Isaac-GR00T` and `nvidia/Cosmos-Reason2-2B`. `infer` loads `WavePolicy` directly from that SDK bundle and writes the verified **25 × 29** prediction to `inference.json`. Pass the same `sdk/<checkpoint_name>` directory to `policy.vla.gr00t_wave01.server` in [`RLinf/RUABench`](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) for benchmark evaluation.
