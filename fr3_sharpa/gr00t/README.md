# FR3 + Wave01 · GR00T N1.7

[Recipe](recipe.json) · [Training](train.py) · [Inference](infer.py) · [Wave01 SDK](../sdk.py)

[FR3 + Wave01 overview](../README.md) · [Repository setup](../../README.md) · [Recording format](../README.md#recording-format)

## Configuration summary

| Parameter | Setting |
| --- | --- |
| Upstream trainer & adapter | NVIDIA Isaac-GR00T (`wave01_config.py`, `NEW_EMBODIMENT`) · `gr00t_book/stop_after.py` & `gr00t_book/infer.py` |
| Visual & state inputs | External + right wrist MP4 videos (20 Hz) · 29-D (`right_arm` 7-D + `right_hand` 22-D in rad) |
| Action space & inference | **25 × 29** absolute joint targets (rad) at 20 Hz (`execute_steps=8`) · normalization from the checkpoint processor |
| Full schedule (`train`) | 42,200 scheduled steps (`stop_after=42000`) · `lr=1e-4` · `warmup=0.05` · `wd=1e-5` · global batch 512 · 4 × 8 GPUs (`save_every=500`) |
| Smoke schedule (`--smoke`) | 2 steps · one sample per GPU · tunes LLM, visual, projector and diffusion model |
| Base / released SFT weights | `RUA_WAVE_GR00T_BASE` (`GR00T-N1.7-3B` or `Nuoya/sft-ckpt/gr00t-n17-dexhand-8tasks-42k`) + `RUA_WAVE_COSMOS` |
| RUABench evaluation hand-off | Policy `gr00t-wave01` · `policy.vla.gr00t_wave01.server` · default port `8786` |

## Environment

From the repository root, activate the [launcher](../../third_party/README.md#launcher-and-pinned-sources). Install FFmpeg 4–7 shared libraries for TorchCodec, then create a separate Python 3.12 environment. The pinned [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/708617f5716c63fc0a327391492ea2b91977ae90) environment supplies PyArrow and TorchCodec. The recording adapter also needs h5py.

```bash
python -m rua_policy.sources dexhand wave_gr00t
export RUA_WAVE_GR00T_ROOT="${RUA_WAVE_GR00T_ROOT:-$PWD/third_party/wave_gr00t}"
(cd "$RUA_WAVE_GR00T_ROOT" && uv sync --frozen --python 3.12)
export RUA_WAVE_GR00T_PYTHON="$RUA_WAVE_GR00T_ROOT/.venv/bin/python"
uv pip install --python "$RUA_WAVE_GR00T_PYTHON" h5py==3.16.0
"$RUA_WAVE_GR00T_PYTHON" -c 'import h5py, pyarrow, torchcodec, cv2'
export CUDA_VISIBLE_DEVICES=0
```

[Fetch the reference recording](../README.md#setup) and [download the Cosmos backbone](../../third_party/README.md#cosmos-backbone). Keep `RUA_DATA` and `RUA_WAVE_COSMOS` set. The latter points directly to `/models/nvidia/Cosmos-Reason2-2B`.

## Published checkpoint

Download the [42k release](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/gr00t-n17-dexhand-8tasks-42k) and run native inference without training. If your snapshot already includes `nvidia/Cosmos-Reason2-2B/`, the SDK uses the bundled files automatically.

```bash
name=gr00t-n17-dexhand-8tasks-42k
hf download Nuoya/sft-ckpt "$name/config.json" "$name/processor_config.json" \
  "$name/statistics.json" "$name/embodiment_id.json" "$name/joints.json" \
  "$name/model.safetensors.index.json" "$name/model-00001-of-00002.safetensors" \
  "$name/model-00002-of-00002.safetensors" --revision 971465930aed4f34c71ffd139f3cb6fa49ff2f73 \
  --local-dir /models/sft-ckpt
weights="/models/sft-ckpt/$name"
python -m rua_policy fr3_sharpa gr00t prepare --smoke --output runs/published
python -m rua_policy fr3_sharpa gr00t export --smoke --output runs/published --checkpoint "$weights"
python -m fr3_sharpa.gr00t.infer --smoke --output runs/published
```

The [Wave01 modality configuration](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/gr00t_book/wave01_config.py) maps the cameras to `external` and `right_wrist` and selects 25 absolute targets from the 40-step padded model output. Pass the SDK directory in `runs/published/smoke/fr3_sharpa/gr00t/export.json` to the RUABench server. Keep the original model, Cosmos and source directories in place.

## Training

Start from the downloaded 42k checkpoint and use a fresh output directory. The trainer initializes a new optimizer. On a single RTX 4090 the default smoke run exceeded device memory during backpropagation. The following six-GPU run completed two updates using the upstream trainer's DeepSpeed ZeRO-2 path.

Choose six available GPU IDs on one host. The example uses one sample per GPU, so the global batch is six. Keep about 60 GiB of free space for the model, optimizer shards and final save, in addition to the downloaded resources.

```bash
export RUA_WAVE_GR00T_BASE=/models/sft-ckpt/gr00t-n17-dexhand-8tasks-42k
python -m rua_policy fr3_sharpa gr00t prepare --smoke --output runs/demo
CUDA_VISIBLE_DEVICES=0,3,4,5,6,7 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m fr3_sharpa.gr00t.train --smoke --smoke-gpus 6 --output runs/demo
python -m rua_policy fr3_sharpa gr00t export --smoke --output runs/demo
CUDA_VISIBLE_DEVICES=0 python -m fr3_sharpa.gr00t.infer --smoke --output runs/demo
```

The override is recorded in `runs/demo/smoke/fr3_sharpa/gr00t/train-recipe.json`. The 42,200-step learning-rate schedule stays in effect and the trainer stops at update 2. Check `training/checkpoint-2/EVAL_READY` and `trained.json` before using the exported SDK. For a single GPU with enough memory, omit `--smoke-gpus 6` and expose one device.

The smoke checkpoint uses state and action statistics from the selected episode. Its predictions can differ from the 42k release even when weight changes are small. For benchmark evaluation, use the published checkpoint or train on the full dataset.

For the [full schedule](../README.md#full-multi-node-schedule), start from [NVIDIA GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B/tree/373d34e2723d928870157d07dc216a19a624b5bb) and keep `RUA_WAVE_COSMOS` set.

```bash
export RUA_WAVE_GR00T_BASE=/models/GR00T-N1.7-3B
hf download nvidia/GR00T-N1.7-3B --revision 373d34e2723d928870157d07dc216a19a624b5bb \
  --local-dir "$RUA_WAVE_GR00T_BASE"
```

The [upstream launch example](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/README.md#gr00t-n17) saves every 500 steps from step 1,500. This recipe keeps that interval throughout. The original experiment later switched to 2,000-step intervals.

The same example passes `--no-use-percentiles`. The [pinned processor loader](https://github.com/NVIDIA/Isaac-GR00T/blob/708617f5716c63fc0a327391492ea2b91977ae90/gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py#L901-L925) preserves the checkpoint's normalization setting during fine-tuning. Both the base and the 42k processor use `use_percentiles=true`. Check `training/experiment_cfg/final_processor_config.json` for the effective value.
