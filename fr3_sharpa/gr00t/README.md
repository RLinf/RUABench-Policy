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

Use the [launcher](../../upstream_deps/README.md#launcher-and-pinned-sources) from the repository root. Install FFmpeg 4–7 shared libraries for TorchCodec before setting up the Wave01 GR00T environment.

```bash
python -m infra.sources dexhand wave_gr00t
export RUA_WAVE_GR00T_ROOT="${RUA_WAVE_GR00T_ROOT:-$PWD/upstream_deps/wave_gr00t}"
(cd "$RUA_WAVE_GR00T_ROOT" && uv sync --frozen --python 3.12)
export RUA_WAVE_GR00T_PYTHON="$RUA_WAVE_GR00T_ROOT/.venv/bin/python"
uv pip install --python "$RUA_WAVE_GR00T_PYTHON" h5py==3.16.0
"$RUA_WAVE_GR00T_PYTHON" -c 'import h5py, pyarrow, torchcodec, cv2'
```

[Download Cosmos](../../upstream_deps/README.md#cosmos-backbone) separately. Set `RUA_WAVE_COSMOS` to `$PWD/.cache/backbones/nvidia/Cosmos-Reason2-2B`.

## Published checkpoint

From the repository root, complete the [environment setup](../../README.md#run-a-released-policy) for this model. Keep the launcher active.

```bash
python -m infra.replay fr3_sharpa/gr00t
```

The launcher downloads the [official checkpoint](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/fr3_sharpa/gr00t) to `./ruabench/ckpt/fr3_sharpa/gr00t` by default, verifies the files and converts one `W-U08` recording. It exports a local SDK and selects 25 targets from the padded 40-step output.

Check `runs/replay.*/smoke/fr3_sharpa/gr00t/inference.json` for `shape: [25, 29]` and `execute_steps: 8`.

To prepare the 42,000-step release for smoke training, capture the verified directory without running inference.

```bash
WEIGHTS=$(python -m infra.replay fr3_sharpa/gr00t --weights-only)
printf '%s\n' "$WEIGHTS"
```

## Training

Start from the [42k download](#published-checkpoint) with a fresh optimizer. Allow about 60 GiB of additional disk space for training. Smoke training recomputes statistics from the selected episode, which can change predictions even when weight updates are small.

**GPU memory.** One RTX 4090 ran out of memory during backpropagation. Six RTX 4090s completed two updates with DeepSpeed ZeRO-2 and global batch six. Choose six available IDs on one Linux x86-64 host. For a single larger-memory GPU, expose one device and omit `--smoke-gpus 6`.

```bash
export RUA_DATA="$PWD/ruabench"
python -m infra.download fr3_sharpa --smoke
export RUA_WAVE_GR00T_BASE="${WEIGHTS:?Run the weights-only command above first}"
python -m infra fr3_sharpa gr00t prepare --smoke --output runs/demo
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m fr3_sharpa.gr00t.train --smoke --smoke-gpus 6 --output runs/demo
python -m infra fr3_sharpa gr00t export --smoke --output runs/demo
python -m fr3_sharpa.gr00t.infer --smoke --output runs/demo
```

The override is saved in `runs/demo/smoke/fr3_sharpa/gr00t/train-recipe.json`. The trainer retains the 42,200-step learning-rate schedule and stops after update 2. Check `training/checkpoint-2/EVAL_READY` and `trained.json` in that workspace.

### Full training

Download [NVIDIA GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B) once on shared storage.

```bash
export model=gr00t
export RUA_WAVE_GR00T_BASE="$PWD/.cache/backbones/nvidia/GR00T-N1.7-3B"
hf download nvidia/GR00T-N1.7-3B \
  --local-dir "$RUA_WAVE_GR00T_BASE"
```

Set `RUA_WAVE_GR00T_BASE` and `RUA_WAVE_COSMOS` on every host and follow the [multi-node schedule](../README.md#full-multi-node-schedule) with `model=gr00t`.

The recipe saves every 500 steps from step 1,500. It passes `--no-use-percentiles`, but the processor loader preserves the checkpoint setting during fine-tuning. Both the base and the 42,000-step processor use `use_percentiles=true`. Confirm the effective value in `training/experiment_cfg/final_processor_config.json`.
