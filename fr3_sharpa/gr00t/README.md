# FR3 + Wave01 · GR00T N1.7

[Wave01 setup](../README.md#setup) · [Recording format](../README.md#recording-format) · [Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [SDK](../sdk.py)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Trainer and adapter | NVIDIA Isaac-GR00T · DexHand `gr00t_book/stop_after.py`, `infer.py` and `wave01_config.py` (`NEW_EMBODIMENT`) |
| Inputs | External + right wrist RGB, 29 joint angles in radians and task instruction |
| Output | **25 × 29** absolute joint targets at 20 Hz · 8 execution steps · normalization from the checkpoint processor |
| Full training | 42,200 scheduled steps · stop at 42,000 · LR `1e-4` · warmup 5% · weight decay `1e-5` · global batch 512 · 4 × 8 GPUs |
| Smoke training | 2 updates · one sample per GPU · tunes LLM, vision, projector and diffusion model |
| RUABench server | `gr00t-wave01` · `policy.vla.gr00t_wave01.server` · port `8786` |

## Environment

Complete [Wave01 setup](../README.md#setup) once. Install FFmpeg 4–7 shared libraries for TorchCodec. From the repository root, keep the launcher active while setting up the pinned [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/708617f5716c63fc0a327391492ea2b91977ae90) environment. The recording adapter also needs h5py.

```bash
python -m infra.sources dexhand wave_gr00t
export RUA_WAVE_GR00T_ROOT="${RUA_WAVE_GR00T_ROOT:-$PWD/upstream_deps/wave_gr00t}"
(cd "$RUA_WAVE_GR00T_ROOT" && uv sync --frozen --python 3.12)
export RUA_WAVE_GR00T_PYTHON="$RUA_WAVE_GR00T_ROOT/.venv/bin/python"
uv pip install --python "$RUA_WAVE_GR00T_PYTHON" h5py==3.16.0
"$RUA_WAVE_GR00T_PYTHON" -c 'import h5py, pyarrow, torchcodec, cv2'
export CUDA_VISIBLE_DEVICES=0
```

[Download the Cosmos backbone](../../upstream_deps/README.md#cosmos-backbone) and keep `RUA_WAVE_COSMOS` pointing directly to `/models/nvidia/Cosmos-Reason2-2B`. The SDK prefers a bundled `nvidia/Cosmos-Reason2-2B/` if present.

## Published checkpoint

Download the [42k release](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/gr00t-n17-dexhand-8tasks-42k) for replay or smoke training. For [full training](#full-training), skip the release.

```bash
name=gr00t-n17-dexhand-8tasks-42k
sft_root=/models/sft-ckpt
hf download Nuoya/sft-ckpt "$name/config.json" "$name/processor_config.json" \
  "$name/statistics.json" "$name/embodiment_id.json" "$name/joints.json" \
  "$name/model.safetensors.index.json" "$name/model-00001-of-00002.safetensors" \
  "$name/model-00002-of-00002.safetensors" --revision 971465930aed4f34c71ffd139f3cb6fa49ff2f73 \
  --local-dir "$sft_root"
gr00t_weights="$sft_root/$name"
```

Run native inference. The [Wave01 configuration](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/gr00t_book/wave01_config.py) maps the cameras to `external` and `right_wrist` and selects 25 targets from the 40-step padded model output.

```bash
python -m infra fr3_sharpa gr00t prepare --smoke --output runs/published
python -m infra fr3_sharpa gr00t export --smoke --output runs/published --checkpoint "$gr00t_weights"
python -m fr3_sharpa.gr00t.infer --smoke --output runs/published
```

Check [the prediction and SDK path](../README.md#inference-from-a-published-checkpoint) under `runs/published/smoke/fr3_sharpa/gr00t/`.

## Training

Start from the [42k download](#published-checkpoint) with a fresh optimizer. Allow about 60 GiB of additional disk space for training. Smoke training recomputes statistics from the selected episode, which can change predictions even when weight updates are small.

**GPU memory.** One RTX 4090 ran out of memory during backpropagation. Six RTX 4090s completed two updates with DeepSpeed ZeRO-2 and global batch six. Choose six available IDs on one Linux x86-64 host. For a single larger-memory GPU, expose one device and omit `--smoke-gpus 6`.

```bash
export RUA_WAVE_GR00T_BASE="$gr00t_weights"
python -m infra fr3_sharpa gr00t prepare --smoke --output runs/demo
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m fr3_sharpa.gr00t.train --smoke --smoke-gpus 6 --output runs/demo
python -m infra fr3_sharpa gr00t export --smoke --output runs/demo
python -m fr3_sharpa.gr00t.infer --smoke --output runs/demo
```

The override is saved in `runs/demo/smoke/fr3_sharpa/gr00t/train-recipe.json`. The trainer retains the 42,200-step learning-rate schedule and stops after update 2. Check `training/checkpoint-2/EVAL_READY` and `trained.json` in that workspace.

### Full training

Download [NVIDIA GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B/tree/373d34e2723d928870157d07dc216a19a624b5bb) once on shared storage.

```bash
export model=gr00t
export RUA_WAVE_GR00T_BASE=/models/GR00T-N1.7-3B
hf download nvidia/GR00T-N1.7-3B --revision 373d34e2723d928870157d07dc216a19a624b5bb \
  --local-dir "$RUA_WAVE_GR00T_BASE"
```

Set `RUA_WAVE_GR00T_BASE` and `RUA_WAVE_COSMOS` on every host and follow the [multi-node schedule](../README.md#full-multi-node-schedule) with `model=gr00t`.

- The [upstream launch example](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/README.md#gr00t-n17) saves every 500 steps from step 1,500. This recipe keeps that interval throughout. The original experiment later switched to 2,000-step intervals.
- The example passes `--no-use-percentiles`. The [pinned processor loader](https://github.com/NVIDIA/Isaac-GR00T/blob/708617f5716c63fc0a327391492ea2b91977ae90/gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py#L901-L925) preserves the checkpoint setting during fine-tuning. Both the base and 42k processor use `use_percentiles=true`. Check `training/experiment_cfg/final_processor_config.json` for the effective value.
