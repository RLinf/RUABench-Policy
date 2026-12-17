# FR3 + Sharpa Wave01 (`fr3_sharpa`)

[Repository overview](../README.md) · [Recording format](#recording-format) · [Data adapter](data.py) · [SDK](sdk.py) · [Verification guide](../docs/validation.md)

Both policies take external and right-wrist RGB images, 29 measured joint angles (7 arm + 22 hand) and a task instruction. Each prediction contains **25 × 29** absolute joint targets in radians at **20 Hz**. RUABench reorders the joints, applies hand limits and executes the first 8 steps before requesting another prediction.

| Model | Recipe | Published checkpoint | Full training (4 × 8 GPUs, global batch 512) |
| --- | --- | --- | --- |
| [π0.5](pi05/README.md) | [recipe.json](pi05/recipe.json) | [12k](pi05/README.md#published-checkpoint) | Converted RLinf π0.5 · 14,000 steps |
| [GR00T N1.7](gr00t/README.md) | [recipe.json](gr00t/recipe.json) | [42k](gr00t/README.md#published-checkpoint) | GR00T-N1.7-3B · 42,200 scheduled steps, stop at 42,000 |

## Setup

Activate the [launcher](../upstream_deps/README.md#launcher-and-pinned-sources) and run all commands from the repository root. Request access to the [dataset](../docs/data.md#download-only-what-you-need) and, for replay or warm-start training, [Nuoya/sft-ckpt](https://huggingface.co/Nuoya/sft-ckpt) separately. Replace the example paths with writable directories.

Download the 401-frame `W-U08` recording once for both models. For full training, set `RUA_DATA` on shared storage and use the [eight-task download](#full-multi-node-schedule) instead.

```bash
hf auth login
export RUA_DATA=/datasets/RUABench
python -m infra.download fr3_sharpa --smoke
```

Keep the launcher active and follow one model guide from **Environment** onward. Each guide sets a separate Python interpreter for the model.

- [π0.5 environment](pi05/README.md#environment) → [12k replay](pi05/README.md#published-checkpoint) → [training](pi05/README.md#training)
- [GR00T environment](gr00t/README.md#environment) → [42k replay](gr00t/README.md#published-checkpoint) → [training](gr00t/README.md#training)

## Inference from a published checkpoint

Both releases ran on one 24 GB RTX 4090. Use `prepare`, `export --checkpoint <weights-directory>` and `infer` in order. If you already have an SDK, run `prepare` followed by `infer --checkpoint <sdk-directory>`. Keep the recordings, weights and upstream checkouts in place because the cache and SDK use links.

Check `runs/published/smoke/fr3_sharpa/<model>/inference.json` for `shape: [25, 29]`, the action chunk in checkpoint joint order and the episode seed (`inference_seed`). This replays the first observation. For Isaac Sim evaluation, pass the SDK path in `export.json` to the [RUABench server](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst) for `pi05-wave01` or `gr00t-wave01`.

## Smoke training and native inference

A smoke run fine-tunes all parameters for two updates. [GR00T](gr00t/README.md#training) completed both updates on six RTX 4090s using DeepSpeed ZeRO-2. [π0.5](pi05/README.md#training) needs more memory per device even with multiple GPUs. Both exceeded memory on a single RTX 4090.

Use a fresh `--output` for each new run and keep it unchanged across stages. The smoke examples write to `runs/demo/smoke/fr3_sharpa/<model>/`. Change training settings in `recipe.json` before `prepare`. The SDK reads inference settings from the checkpoint contract or processor.

| Stage | Result |
| --- | --- |
| `prepare` | Validates recordings, builds the cache and statistics, checks one training sample per task and saves the first observation in `data/sample.npz`. |
| `train` | Records the saved checkpoint and completed updates in `trained.json`. |
| `export` | Packages weights, joint order and native inference code under `sdk/<checkpoint_name>/` and records the SDK path in `export.json`. |
| `infer` | Runs `JointPolicy` or `WavePolicy` on the saved sample and writes the finite prediction and latency to `inference.json`. |

## Full multi-node schedule

First follow the base-weight instructions for [π0.5](pi05/README.md#full-training) or [GR00T](gr00t/README.md#full-training). On **each host**, use the same model environment, base weights, `RUA_DATA` and shared output path. Keep `model=pi05` or `model=gr00t` as set in the selected guide.

```bash
export output=/shared/runs/wave01
```

On **one host**, download the eight tasks and run `prepare` once. Check that `prepared.json` lists all eight tasks and 864 episodes before starting training.

```bash
python -m infra.download fr3_sharpa --all
python -m infra fr3_sharpa "$model" prepare --output "$output"
cat "$output/full/fr3_sharpa/$model/prepared.json"
```

On **each host**, replace `node0` with the first host's address, assign a unique `NODE_RANK` from 0 to 3 and start training once. Each host writes `train.<NODE_RANK>.log`.

```bash
export NNODES=4 RUA_WAVE_GPUS_PER_NODE=8
export NODE_RANK=0 MASTER_ADDR=node0 MASTER_PORT=29500
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m infra fr3_sharpa "$model" train --output "$output"
```

The global batch (512) must be divisible by the total GPU count. Full π0.5 training requires at least two GPUs and a global batch divisible by `world_size × RUA_WAVE_MICROBATCH` (default microbatch 16).

After all hosts finish, run the last two stages on **one host**. By default, `export` uses the final checkpoint in `trained.json`. For the 12,000-step π0.5 snapshot, add `--checkpoint "$output/full/fr3_sharpa/pi05/training/checkpoint_012000"` to `export`.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m infra fr3_sharpa "$model" export --output "$output"
python -m infra fr3_sharpa "$model" infer --output "$output"
```

## Recording format

Each episode in the [single-arm-sharpa release](https://huggingface.co/datasets/RLinf/RUABench/tree/9ce114c78024c1b47702dbff50fa52e2c0382135/data/single-arm-sharpa) needs `trajectory.hdf5`, `external.mp4` and `wrist.mp4`. The adapter reads the instruction and success outcome from HDF5 attributes and checks task, scene, seed, joint layout, timestamps and both videos.

| HDF5 dataset | Meaning |
| --- | --- |
| `observations/qpos` | Measured 65-column joint state |
| `action` | Applied 65-column absolute joint setpoints |
| `observations/qpos_valid`, `action_valid` | Per-frame masks marking the 29 active columns |
| `timestamp`, `done` | Sample time in seconds and terminal flag |

In `SharpaDex-v1.0`, the right arm uses columns `29:36` and the hand uses `36:58`. The active values must be finite and follow the [DexHand joint order](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/rbench_cuda/joints.json).

### Preparation outputs

Each model has its own workspace. The adapter translates HDF5 attributes into DexHand metadata, creates a frame index and links the source datasets and videos under the names required by the [upstream loader](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/rbench_cuda/data.py#L40-L86).

- π0.5 uses DexHand's RGB and joint cache with training-set normalization and a masked left wrist.
- GR00T uses DexHand's LeRobot v2.1 converter, linked videos and native statistics. Each episode needs at least 25 frames.
