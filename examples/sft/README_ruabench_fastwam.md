# RUABench FastWAM FSDP2 Training (Single-Arm Panda & Dual-Arm ARX5)

This guide covers end-to-end distributed FSDP2 supervised fine-tuning (SFT) of FastWAM on RUABench using RLinf v0.4, paired with the RUABench FastWAM model/data/evaluation repository (`upstream_deps/fastwam`, provisioned via [`RLinf/RUABench-Policy`](https://github.com/RLinf/RUABench-Policy)).

## Overview

| Variant | Config | Launcher | Tasks | Embodiment / DoF | GPUs (Nodes) | Batch (`micro` / `global`) | Schedule | Action Shift |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :--- | :---: |
| Single-Arm Panda | `examples/sft/config/ruabench_fastwam_panda_single.yaml` | `examples/sft/run_ruabench_fastwam_panda_single.sh` | 32 | `panda_gripper` (8D `joint_abs`) | 32 (4 × 8) | `8` / `256` | 3 epochs (`save_interval=2500`, 65,877 steps on full 32-task split) | `1.0` |
| Dual-Arm ARX5 | `examples/sft/config/ruabench_fastwam_arx5_dual.yaml` | `examples/sft/run_ruabench_fastwam_arx5_dual.sh` | 13 | `arx5_bimanual` (14D `joint_abs`) | 32 (4 × 8) | `8` / `256` | 3 epochs (`save_interval=2500`, 17,500+ steps on full 13-task split) | `5.0` |

Both recipes use:
- FSDP2 (`strategy: fsdp2`, `sharding_strategy: full_shard`, root-only MoT wrapping via `wrap_policy.no_split_names: ["__none__"]`) with `bf16` autocast (`amp_autocast.enabled: true`, `grad_scaler.enabled: false`).
- Optimizer: AdamW (`lr: 1e-4`, `betas: (0.9, 0.95)`, `weight_decay: 0.01`, `clip_grad: 1.0`) with `fastwam_cosine` (5% linear warmup, cosine decay to 1% of peak LR).
- Verified runtime stability fixes included on this branch:
  - FSDP2 `bfloat16` clipped gradient writeback (`rlinf/hybrid_engines/fsdp/utils.py`).
  - `actor.model.fastwam.cudnn_sdpa: false` (`rlinf/models/embodiment/fastwam/__init__.py`) to avoid cuDNN SDPA backward issues on certain GPU/driver combinations.
  - `runner.require_optimizer_step: true` (`rlinf/workers/sft/fsdp_sft_worker.py`) to verify every optimizer step executes once with finite gradients.

## 1. Prerequisites & Asset Preparation

1. **Install RLinf and FastWAM** (provision `upstream_deps/fastwam` via [`RLinf/RUABench-Policy`](https://github.com/RLinf/RUABench-Policy) `python -m infra.sources fastwam`, or use an existing local FastWAM checkout at `/path/to/FastWAM`):
   ```bash
   bash requirements/install.sh embodied --model fastwam
   ```

2. **Download Wan2.2 base weights and preprocess the ActionDiT backbone**:
   ```bash
   huggingface-cli download Wan-AI/Wan2.2-TI2V-5B \
     --local-dir /path/to/wan-models/Wan-AI/Wan2.2-TI2V-5B
   huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B \
     --include "google/umt5-xxl/*" \
     --local-dir /path/to/wan-models/Wan-AI/Wan2.1-T2V-1.3B

   export DIFFSYNTH_MODEL_BASE_PATH=/path/to/wan-models
   python /path/to/FastWAM/scripts/preprocess_action_dit_backbone.py \
     --model-config /path/to/FastWAM/configs/model/fastwam.yaml \
     --output /path/to/action_dit.pt \
     --device cuda --dtype bfloat16
   ```

3. **Prepare RUABench LeRobot datasets, `dataset_stats.json`, and precomputed T5 text embeddings**:
   - In your FastWAM checkout (`scripts/prepare_ruabench.py` and `experiments/ruabench/README.md`), generate:
     - `dataset_stats.json`
     - `text/` (precomputed Wan2.2 T5 text embedding cache)
     - For dual-arm ARX5: `resolved-config.yaml` in `$RUABENCH_DUAL_FASTWAM_ARTIFACTS` (or override `actor.model.fastwam.config_dir=$RUABENCH_FASTWAM_ROOT/configs actor.model.fastwam.config_name=ruabench_dual_arx5`).

4. **Start a Ray cluster** across your training nodes (4 nodes × 8 GPUs = 32 GPUs for the default config) and export `RAY_ADDRESS` along with your network interface variables (`NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`, `RLINF_COMM_NET_DEVICES`).

## 2. Single-Arm Panda Training (32 Tasks, 8-DoF)

Export the required environment variables:

```bash
export RUABENCH_FASTWAM_ROOT=/path/to/FastWAM
export RUABENCH_SINGLE_DATA_ROOT=/path/to/ruabench-single-lerobot-32tasks
export RUABENCH_SINGLE_FASTWAM_ARTIFACTS=/path/to/ruabench-single-fastwam-artifacts
export RUABENCH_SINGLE_ACTION_DIT_PATH=/path/to/action_dit.pt
export RUABENCH_SINGLE_RUN_DIR=/path/to/runs/fastwam-panda-single
export DIFFSYNTH_MODEL_BASE_PATH=/path/to/wan-models
export HF_DATASETS_CACHE=/path/to/hf-datasets-cache
```

### 1-Node (8-GPU) Smoke Test

Set `RUABENCH_SMOKE_EPISODES` to a JSON episode-subset manifest (supported by the RUABench FastWAM dataset adapter) and run 10 steps:

```bash
export RUABENCH_SMOKE_EPISODES=/path/to/smoke-episodes.json
bash examples/sft/run_ruabench_fastwam_panda_single.sh --smoke
```

### Full 32-GPU (4-Node) Training

```bash
bash examples/sft/run_ruabench_fastwam_panda_single.sh --train
```

To resume from a saved checkpoint:

```bash
bash examples/sft/run_ruabench_fastwam_panda_single.sh --train \
  runner.resume_dir=/path/to/runs/fastwam-panda-single/ruabench_fastwam_panda_single/checkpoints/global_step_25000
```

## 3. Dual-Arm ARX5 Training (13 Tasks, 14-DoF)

Export the required environment variables:

```bash
export RUABENCH_FASTWAM_ROOT=/path/to/FastWAM
export RUABENCH_DUAL_DATA_ROOT=/path/to/ruabench-dual-lerobot-13tasks
export RUABENCH_DUAL_FASTWAM_ARTIFACTS=/path/to/ruabench-dual-fastwam-artifacts
export RUABENCH_DUAL_ACTION_DIT_PATH=/path/to/action_dit.pt
export RUABENCH_DUAL_RUN_DIR=/path/to/runs/fastwam-arx5-dual
export DIFFSYNTH_MODEL_BASE_PATH=/path/to/wan-models
export HF_DATASETS_CACHE=/path/to/hf-datasets-cache
```

### 1-Node (8-GPU) Smoke Test

```bash
export RUABENCH_SMOKE_EPISODES=/path/to/smoke-episodes.json
bash examples/sft/run_ruabench_fastwam_arx5_dual.sh --smoke
```

### Full 32-GPU (4-Node) Training

```bash
bash examples/sft/run_ruabench_fastwam_arx5_dual.sh --train
```

To resume from a saved checkpoint (for example, `global_step_10000`):

```bash
bash examples/sft/run_ruabench_fastwam_arx5_dual.sh --train \
  runner.resume_dir=/path/to/runs/fastwam-arx5-dual/ruabench_fastwam_arx5_dual/checkpoints/global_step_10000
```

## 4. Exporting DCP Checkpoints to `.pt` for `fastwam.eval.server`

Both training configs save sharded PyTorch Distributed Checkpoints (`save_full_model_weights: false`) under:
`<RUN_DIR>/<experiment_name>/checkpoints/global_step_<STEP>/actor/dcp_checkpoint`.

### Option A: Export for `fastwam.eval.server` (Recommended)

Use `scripts/ruabench_infer.py export` in the RUABench FastWAM checkout, which extracts the trainable FastWAM weights (`mot` + `proprio_encoder`) directly into the standalone `.pt` format expected by `fastwam.eval.server`:

```bash
cd /path/to/FastWAM
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python scripts/ruabench_infer.py export \
  --dcp /path/to/checkpoints/global_step_65877/actor/dcp_checkpoint \
  --checkpoint /path/to/export/fastwam_65877.pt
```

Then serve the exported checkpoint for closed-loop RUABench evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 \
DIFFSYNTH_MODEL_BASE_PATH=/path/to/wan-models \
DIFFSYNTH_SKIP_DOWNLOAD=true \
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python -u -m fastwam.eval.server \
  --checkpoint /path/to/export/fastwam_65877.pt \
  --port 8781 --device cuda:0 --denoise-steps 10 --seed 42
```

### Option B: Generic RLinf DCP-to-`state_dict` Conversion

If you need the full RLinf `fsdp_checkpoint.model` state dict in a single `.pt` file, use RLinf's built-in converter:

```bash
python rlinf/utils/ckpt_convertor/fsdp_convertor/convert_dcp_to_pt.py \
  --dcp_path /path/to/checkpoints/global_step_65877/actor/dcp_checkpoint \
  --output_path /path/to/export/model_state_dict.pt
```
