# FR3 + Sharpa Wave01 (`fr3_sharpa`)

[Repository Overview](../README.md) · [Environment Setup](../third_party/README.md) · [Recording format](#recording-format) · [Data adapter](data.py) · [SDK](sdk.py) · [Verification Guide](../docs/validation.md)

Single-arm Franka Research 3 (7 arm joints) paired with a 22-DoF Sharpa Wave01 dexterous hand. Both policies consume external and right-wrist RGB views, a measured 29-joint state in radians (`SharpaDex-v1.0` active columns `29:58`), and the task instruction at **20 Hz**, predicting **25 × 29** absolute joint targets in radians (with an 8-step downstream execution window).

| Model | Recipe | Prediction (`H × D`) | Base weights | Full training schedule | Released SFT weights |
| --- | --- | --- | --- | --- | --- |
| [π0.5](pi05/README.md) | [`recipe.json`](pi05/recipe.json) | `25 × 29` | Converted RLinf π0.5 | 14,000 steps (eval snapshot at 12,000) · batch 512 · 4 × 8 GPUs | `Nuoya/sft-ckpt/pi05-dexhand-8tasks-12k` |
| [GR00T N1.7](gr00t/README.md) | [`recipe.json`](gr00t/recipe.json) | `25 × 29` | `GR00T-N1.7-3B` | 42,200 scheduled steps (`stop_after=42000`) · batch 512 · 4 × 8 GPUs | `Nuoya/sft-ckpt/gr00t-n17-dexhand-8tasks-42k` |

## Setup

Activate the [launcher](../third_party/README.md#launcher-and-pinned-sources) from the repository root. Set up one model environment using the [π0.5](pi05/README.md#environment) or [GR00T](gr00t/README.md#environment) commands. Follow the [dataset access instructions](../docs/data.md#download-only-what-you-need) to download the 401-frame `W-U08` recording.

```bash
export RUA_DATA=/datasets/RUABench
python -m rua_policy.download fr3_sharpa --smoke
```

## Inference from a published checkpoint

Request access to [Nuoya/sft-ckpt](https://huggingface.co/Nuoya/sft-ckpt) separately from the dataset, then follow the [π0.5 12k](pi05/README.md#published-checkpoint) or [GR00T 42k](gr00t/README.md#published-checkpoint) commands. They run `prepare`, `export` and `infer` without training. `export` combines the published weights with the pinned inference code and creates a local SDK. Keep the source directories accessible because the SDK uses symlinks.

The prediction in `inference.json` contains all 25 steps in checkpoint joint order. The first observation uses the recording's episode seed, also saved as `inference_seed`. RUABench's evaluation client reorders the joints, applies the hand limits and executes the first 8 steps.

The camera names, control rate, action layout and inference settings in `recipe.json` describe the pinned adapters and released checkpoints. Change training settings under `train` or `smoke` before `prepare`. The SDK reads its inference settings from the model contract or processor.

## Smoke training and native inference

A smoke run still fine-tunes every parameter. A single 24 GB RTX 4090 ran inference for both released checkpoints. For training, choose a configuration that fits the model.

- [GR00T](gr00t/README.md#training) completed two updates on six RTX 4090s with `--smoke-gpus 6`. The upstream trainer uses DeepSpeed ZeRO-2 on multiple GPUs. The default single-GPU run ran out of memory during backpropagation on this card.
- [π0.5](pi05/README.md#training) needs more memory per GPU. Its trainer shards the optimizer and keeps a copy of the FP32 parameters and gradients on every GPU. These alone require about 25 GiB, so adding more 24 GB cards cannot fit this recipe.

On a larger-memory GPU, set the π0.5 training variables and choose a fresh output directory.

```bash
python -m rua_policy fr3_sharpa pi05 run --smoke --output runs/demo
```

For step-by-step execution, replace `run` with an individual stage.

| Stage | Output & behavior |
| --- | --- |
| `prepare` | Validates the selected recordings, builds the model's dataset cache and statistics, saves `data/sample.npz` from the first frame, and checks one training sample per task with the upstream loader. |
| `train` | Runs two real optimizer updates in `--smoke` mode (single-GPU `--diagnostic` mode for π0.5) and records the saved checkpoint in `trained.json`. |
| `export` | Assembles a local SDK under `<work>/sdk/<checkpoint_name>` with weights, inference entry points (`JointPolicy` or `WavePolicy`), and `joints.json`. The path is recorded in `export.json`. |
| `infer` | Reloads the exported SDK bundle natively on `sample.npz` and writes the verified **25 × 29** radians prediction and latency to `inference.json`. |

## Full multi-node schedule

Set the model's base weights as described in [π0.5 training](pi05/README.md#training) or [GR00T training](gr00t/README.md#training). Use the same absolute paths on all nodes. On one host, fetch the eight tasks and run `prepare` once. The full selection should contain 864 episodes. Check the counts in `prepared.json` before allocating GPUs.

```bash
export model=pi05  # or gr00t
export output=/shared/runs/wave01
python -m rua_policy.download fr3_sharpa \
  --task BOOK-EXTRACT-01 --task COLD-RETRIEVE-01 --task CUP-SEARCH-01 --task D-LEAK-02 \
  --task W-U02 --task W-U08 --task W-U15 --task WORD-ASSEMBLY-01
python -m rua_policy fr3_sharpa "$model" prepare --output "$output"
cat "$output/full/fr3_sharpa/$model/prepared.json"
```

Launch `train` once on **each** host with the same model, output, base model environment and rendezvous address. Replace `node0` with the address of the first host and assign a different `NODE_RANK` from 0 to 3 on each host. Expose all eight allocated GPUs on each node.

```bash
export model=pi05 output=/shared/runs/wave01
export NNODES=4 RUA_WAVE_GPUS_PER_NODE=8
export NODE_RANK=0 MASTER_ADDR=node0 MASTER_PORT=29500
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m rua_policy fr3_sharpa "$model" train --output "$output"
```

The global batch (512) must be divisible by the total GPU count. Full π0.5 training needs at least two GPUs and a global batch divisible by `world_size × RUA_WAVE_MICROBATCH` (default microbatch 16). Use `train.<NODE_RANK>.log` to inspect each node.

After all hosts finish, run `export` and `infer` once on a single host.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m rua_policy fr3_sharpa "$model" export --output "$output"
python -m rua_policy fr3_sharpa "$model" infer --output "$output"
```

By default, `export` packages the final step in `trained.json`. To use the 12,000-step π0.5 snapshot, add `--checkpoint "$output/full/fr3_sharpa/pi05/training/checkpoint_012000"` to the export command. Pass the SDK path recorded in `export.json` to [RUABench](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) (`pi05-wave01` or `gr00t-wave01`) for Isaac Sim evaluation.

## Recording format

Use the [single-arm-sharpa release](https://huggingface.co/datasets/RLinf/RUABench/tree/9ce114c78024c1b47702dbff50fa52e2c0382135/data/single-arm-sharpa) under `$RUA_DATA/data/`. Each episode needs `trajectory.hdf5`, `external.mp4` and `wrist.mp4`.

The adapter reads the instruction and success outcome directly from HDF5 attributes. The task, scene and seed must match the selected episode. It checks the SharpaDex joint layout, radians, 20 Hz frame times, terminal frame and both videos.

| HDF5 dataset | Meaning |
| --- | --- |
| `observations/qpos` | Measured 65-column joint state |
| `action` | Applied 65-column absolute joint setpoints |
| `observations/qpos_valid`, `action_valid` | Per-frame masks marking the 29 active columns |
| `timestamp`, `done` | Sample time in seconds and terminal flag |

The right arm uses columns `29:36` and the hand uses `36:58`. The 29 active values must be finite and their names must match the [DexHand joint order](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/rbench_cuda/joints.json).

### Preparation outputs

Each model gets its own workspace. The adapter translates the HDF5 attributes into DexHand metadata, creates a frame index from the timestamps and links the source datasets under the names required by the [upstream loader](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/rbench_cuda/data.py#L40-L86). It links the two videos and saves the first observation for inference. Keep the downloaded files in place.

- π0.5 uses DexHand's RGB and joint cache with training-set normalization and a masked left wrist.
- GR00T uses DexHand's LeRobot v2.1 converter, linked videos and native statistics. Each episode needs at least 25 frames.
