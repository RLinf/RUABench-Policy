# RUABench VLA/WAM Training and Inference

Train and run Vision-Language-Action (VLA) and World-Action Model (WAM) policies on [official RUABench demonstrations](https://huggingface.co/datasets/RLinf/RUABench). Select a model for your robot to see its setup and commands. Each link shows **predicted steps × action dimensions** at 20 Hz.

| Robot embodiment | π0.5 (VLA) | GR00T N1.7 (VLA) | FastWAM (WAM) | Official demonstrations |
| --- | --- | --- | --- | --- |
| [Panda with a parallel gripper](panda_gripper/) | [50 × 8](panda_gripper/pi05/) | [16 × 8](panda_gripper/gr00t/) | [32 × 8](panda_gripper/fastwam/) | 32 tasks · 3,840 episodes |
| [Dual ARX5 with parallel grippers](dual_arx5_gripper/) | [50 × 14](dual_arx5_gripper/pi05/) | [16 × 14](dual_arx5_gripper/gr00t/) | [32 × 14](dual_arx5_gripper/fastwam/) | 13 tasks · 1,560 episodes |
| [FR3 with a Sharpa Wave01 hand](fr3_sharpa/) | [25 × 29](fr3_sharpa/pi05/) | [25 × 29](fr3_sharpa/gr00t/) | — | 8 tasks · 864 episodes |

Gripper policies return the full chunk for execution. The Wave01 controller executes the first 8 of 25 predicted steps before requesting another prediction.

[Install upstream dependencies](upstream/README.md) · [Environment variables](upstream/README.md#environment-variables) · [Prepare the dataset](docs/data.md) · [Verify a run](docs/validation.md) · [Evaluate in Isaac Sim](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst)

Each model directory contains its schedule and policy settings (`recipe.json`), data preparation and training (`train.py`), checkpoint export and inference (`infer.py`), and a command guide (`README.md`).

Each robot defines its recording format in `data.py`. Panda and dual ARX5 share [conversion and model code](shared/gripper/). The two Wave01 models share [SDK utilities](fr3_sharpa/sdk.py). [`runtime/`](runtime/) runs the same stages for all eight recipes and manages data selection and run artifacts. [`upstream/`](upstream/) holds the pinned dependencies and local checkouts.

## Preview a recipe

Run commands from the repository root with Python 3.11 or newer. The preview prints stage commands without checking your environment, downloading weights or using a GPU.

```bash
python -m runtime panda_gripper pi05 run --smoke --dry-run
```

## Run a released policy

1. Install the [launcher and pinned model environment](upstream/README.md) for your model. For Panda and dual ARX5 also install the [CPU converter](docs/data.md#gripper-conversion). Keep the launcher active and set the interpreter paths in the same shell.
2. Request [dataset access](https://huggingface.co/datasets/RLinf/RUABench) and any gated weights listed on the model page. Run `hf auth login` on the download host.
3. Follow the model page for its checkpoint and commands. Use writable data and model directories outside the checkout. The examples use `/datasets` and `/models`.

The following example uses [Panda π0.5](panda_gripper/pi05/) and its [released checkpoint](https://huggingface.co/Nuoya/sft-ckpt/tree/971465930aed4f34c71ffd139f3cb6fa49ff2f73/pi05_rbench_jax_60000). Adjust the paths for your machine.

```bash
export RUA_DATA=/datasets/RUABench
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m runtime.download panda_gripper --smoke
hf download Nuoya/sft-ckpt --revision 971465930aed4f34c71ffd139f3cb6fa49ff2f73 \
  --include 'pi05_rbench_jax_60000/*' --local-dir /models/sft-ckpt
python -m runtime panda_gripper pi05 prepare --data-only --smoke --output runs/released
XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true" \
  python -m runtime panda_gripper pi05 infer --smoke --output runs/released \
  --checkpoint /models/sft-ckpt/pi05_rbench_jax_60000
```

The optional [XLA settings](docs/validation.md#comparing-predictions-across-processes) apply only to this prediction.

Open `runs/released/smoke/panda_gripper/pi05/inference.json` to inspect the recorded instruction, checkpoint path and 50 × 8 action array. This verifies a prediction on one recorded observation. Task success requires a separate rollout in [RUABench](https://github.com/RLinf/RUABench).

| Starting point | Stages to run |
| --- | --- |
| Gripper π0.5 or GR00T directory, or a FastWAM `.pt` bundle | `prepare --data-only` then `infer --checkpoint <path>` |
| FastWAM distributed checkpoint | `prepare`, `export --checkpoint <path>` then `infer` |
| Published Wave01 weights | `prepare`, `export --checkpoint <path>` to assemble the SDK, then `infer`. See [π0.5](fr3_sharpa/pi05/) or [GR00T](fr3_sharpa/gr00t/). |
| Existing Wave01 SDK | `prepare` then `infer --checkpoint <sdk-directory>` |

## Fine-tune and run inference

Use a fresh output directory for each `run`. This example starts a new optimizer from the released Panda weights downloaded above. For the original training initialization, point `RBENCH_PI05_BASE_PARAMS` to the [π0.5 base parameters](panda_gripper/pi05/).

**Plan GPU memory separately for training.** A smoke run reduces the batch and number of updates. It still loads the model, gradients and optimizer state. A single 24 GB card can run the released policies but cannot fit all of the training recipes. For smaller cards, see the [multi-GPU examples](docs/validation.md#multi-gpu-smoke-training) using `--smoke-gpus N` on one host.

```bash
export RBENCH_PI05_BASE_PARAMS=/models/sft-ckpt/pi05_rbench_jax_60000/params
python -m runtime panda_gripper pi05 run --smoke --output runs/panda-finetune
```

`run` prepares the selected data, trains the model, exports or indexes its checkpoint, and reloads it in a separate process for inference. To train on more data, use `python -m runtime.download <embodiment> --task <ID>` and follow the multi-node instructions for your model.

## Run individual stages

Use `python -m runtime <embodiment> <model> <stage>` for any stage. For `train` and `infer` you can also call the model directly. Both forms read the same recipe and run just the selected stage.

```bash
python -m panda_gripper.pi05.train --smoke --dry-run
python -m panda_gripper.pi05.infer --smoke --dry-run
```

Prepare the data before training or inference. For inference, export a checkpoint first or pass a compatible `--checkpoint` as described in the model guide.

Keep the embodiment, model, `--output`, and `--smoke` flag consistent across stages. Data filtering flags (`--task`, `--scene`, `--seed`, `--limit`) apply to `prepare` or `run`. The selected episodes are saved in `episodes.jsonl` and the setup in `input.json`. The [dual ARX5 FastWAM](dual_arx5_gripper/fastwam/) example builds the ActionDiT backbone on CPU, trains on six GPUs and runs inference on one. Substitute your allocated GPU IDs.

```bash
python -m runtime.download dual_arx5_gripper --smoke
CUDA_VISIBLE_DEVICES=0 FASTWAM_PREPROCESS_DEVICE=cpu \
  python -m runtime dual_arx5_gripper fastwam prepare --smoke --output runs/coffee
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  python -m runtime dual_arx5_gripper fastwam train --smoke --smoke-gpus 6 --output runs/coffee
python -m runtime dual_arx5_gripper fastwam export --smoke --output runs/coffee
CUDA_VISIBLE_DEVICES=0 python -m runtime dual_arx5_gripper fastwam infer --smoke --output runs/coffee
```

Use `--lerobot-dir /path/to/cache` to share a conversion across models for one gripper embodiment. Keep a separate cache per embodiment and data selection. On shared storage, finish one conversion before launching other jobs against that cache.

For full training, omit `--smoke` and run `prepare` once. Follow the model guide to launch `train` (one process per host for OpenPI and GR00T, one Ray driver for FastWAM), then run `export` and `infer` on one host. Choose a representative dataset because training preparation computes normalization statistics from the selected episodes.

## Evaluate in RUABench

Use the checkpoint recorded in `export.json` with the [RUABench policy servers and Isaac Sim evaluation CLI](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst). Each recipe records the downstream policy name and port. Gripper recipes also list the contract YAML. You can run all stages here without installing RUABench or Isaac Sim.
