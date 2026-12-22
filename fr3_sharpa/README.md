# FR3 + Sharpa Wave01 (`fr3_sharpa`)

[Repository overview](../README.md) · [Recording format](#recording-format) · [Data adapter](data.py) · [SDK](sdk.py) · [Verification guide](../docs/validation.md)

Both policies take external and right-wrist RGB images, 29 measured joint angles (7 arm + 22 hand) and a task instruction. Each prediction contains **25 × 29** absolute joint targets in radians at **20 Hz**. RUABench reorders the joints, applies hand limits and executes the first 8 steps before requesting another prediction.

| Model | Recipe | Published checkpoint | Full training (4 × 8 GPUs, global batch 512) |
| --- | --- | --- | --- |
| [π0.5](pi05/README.md) | [recipe.json](pi05/recipe.json) | [12,000](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/fr3_sharpa/pi05) | Converted RLinf π0.5 · 14,000 steps |
| [GR00T N1.7](gr00t/README.md) | [recipe.json](gr00t/recipe.json) | [42,000](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt/fr3_sharpa/gr00t) | GR00T-N1.7-3B · 42,200 scheduled steps, stop at 42,000 |

## Setup

Start with [Run a released policy](../README.md#run-a-released-policy) and choose [π0.5](pi05/README.md#environment) or [GR00T](gr00t/README.md#environment). Keep the launcher active in the repository root. Both policies use the same public 401-frame `W-U08` recording. GR00T requires [Cosmos](../upstream_deps/README.md#cosmos-backbone) separately.

## Inference from a published checkpoint

Run **one** command for your installed model.

```bash
python -m infra.replay fr3_sharpa/pi05
```

```bash
python -m infra.replay fr3_sharpa/gr00t
```

Each command verifies the released weights, converts the reference episode, exports an SDK and runs one prediction. In `runs/replay.*/smoke/fr3_sharpa/<model>/`, check `inference.json` for `shape: [25, 29]` and `execute_steps: 8`. The SDK path is in `export.json`. Keep the downloads and upstream sources in place because the SDK uses links.

For training, follow the [π0.5](pi05/README.md#training) or [GR00T](gr00t/README.md#training) smoke example or the [eight-task schedule](#full-multi-node-schedule).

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
export RUA_DATA="$PWD/ruabench"
export output="$PWD/runs/wave01"
```

On **one host**, download the eight tasks and run `prepare` once. Check that `prepared.json` lists all eight tasks and 864 episodes before starting training.

```bash
python -m infra.download fr3_sharpa --all
python -m infra fr3_sharpa "$model" prepare --output "$output"
cat "$output/full/fr3_sharpa/$model/prepared.json"
```

On **each host**, set `MASTER_ADDR` to the first host's address and `NODE_RANK` to a unique value from 0 to 3. Start training once per host. Each host writes `train.<NODE_RANK>.log`.

```bash
export NNODES=4 RUA_WAVE_GPUS_PER_NODE=8
export NODE_RANK="${NODE_RANK:?}" MASTER_ADDR="${MASTER_ADDR:?}" MASTER_PORT="${MASTER_PORT:-29500}"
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

The [LeRobot v2.1 release](https://huggingface.co/datasets/RLinf/RUABench/tree/main/data/RUABench_lerobot_v21_video/single-arm-sharpa) provides one Parquet file per episode and two MP4s (`agentview` and `wrist`). The [adapter](lerobot.py) verifies 20 Hz timing, the recorded instruction and both validity masks. It selects columns `29:58` of `observation.state` and `action` in DexHand order.

For [HDF5 with external videos](../docs/data.md#hdf5-with-external-videos), choose `--format hdf5-lossless` or `--format hdf5-light`. Use [`--format hdf5`](../docs/data.md#original-hdf5-recordings) for the original recordings. Each HDF5 episode needs `trajectory.hdf5`, `external.mp4` and `wrist.mp4`. The adapter reads the instruction and success outcome from HDF5 attributes and checks task, scene, seed, joint layout, timestamps and both videos.

| HDF5 dataset | Meaning |
| --- | --- |
| `observations/qpos` | Measured 65-column joint state |
| `action` | Applied 65-column absolute joint setpoints |
| `observations/qpos_valid`, `action_valid` | Per-frame masks marking the 29 active columns |
| `timestamp`, `done` | Sample time in seconds and terminal flag |

Some successful recordings end between two 20 Hz ticks. For all three HDF5 inputs, the adapter keeps that terminal sample and its corresponding video frame. Earlier timestamps must follow the 20 Hz grid.

In `SharpaDex-v1.0`, the right arm uses columns `29:36` and the hand uses `36:58`. The active values must be finite and follow the DexHand joint order in the exported SDK.

### Preparation outputs

Each model has its own workspace. The adapter links the source videos under the names required by the upstream loader. Keep the snapshot accessible to all training hosts.

- π0.5 uses DexHand's RGB and joint cache with training-set normalization and a masked left wrist. For LeRobot, the adapter writes a small numeric HDF5 file in the workspace for the pinned DexHand reader. Its required success flag comes from membership in the published demonstration split. The LeRobot files have no per-episode outcome, so use this path only for that split. Budget about 240 GB for two 224 × 224 RGB views of all 795,597 frames.
- GR00T uses DexHand's LeRobot v2.1 converter, linked videos and native statistics. Each episode needs at least 25 frames.
