# RUABench VLA/WAM Training and Inference

Choose a robot and click a model cell for setup, released checkpoints and training commands. Each cell shows **predicted steps × action dimensions** at 20 Hz.

| Robot embodiment | π0.5 (VLA) | GR00T N1.7 (VLA) | FastWAM (WAM) | Official demonstrations |
| --- | --- | --- | --- | --- |
| [Panda with a parallel gripper](panda_gripper/) | [50 × 8](panda_gripper/pi05/) | [16 × 8](panda_gripper/gr00t/) | [32 × 8](panda_gripper/fastwam/) | 32 tasks · 3,840 episodes |
| [Dual ARX5 with parallel grippers](dual_arx5_gripper/) | [50 × 14](dual_arx5_gripper/pi05/) | [16 × 14](dual_arx5_gripper/gr00t/) | [32 × 14](dual_arx5_gripper/fastwam/) | 13 tasks · 1,560 episodes |
| [FR3 with a Sharpa Wave01 hand](fr3_sharpa/) | [25 × 29](fr3_sharpa/pi05/) | [25 × 29](fr3_sharpa/gr00t/) | — | 8 tasks · 864 episodes |

Gripper policies return the full action chunk. Wave01 executes 8 of 25 steps before predicting again.

## Preview a recipe

From the repository root with Python 3.11+, preview the four stages without downloading data or using a GPU.

```bash
python -m infra panda_gripper pi05 run --smoke --dry-run
```

## Run a released policy

1. [Install the launcher](upstream_deps/README.md#launcher-and-pinned-sources) and the environment for your model. Panda and dual ARX5 also need the [CPU converter](docs/data.md#gripper-conversion).
2. Request access to the [official dataset](https://huggingface.co/datasets/RLinf/RUABench) and the weights linked in your model guide. Run `hf auth login`. Replace `/datasets` and `/models` with writable paths.
3. Follow the model guide for a reference episode and checkpoint. For example, [Panda π0.5](panda_gripper/pi05/README.md#inference-with-released-weights) produces a `[50, 8]` action array in `runs/replay/smoke/panda_gripper/pi05/inference.json`.

| Starting point | Stages |
| --- | --- |
| Gripper π0.5 or GR00T directory, FastWAM `.pt` bundle | `prepare --data-only` → `infer --checkpoint <path>` |
| Distributed FastWAM checkpoint or published Wave01 weights | `prepare` → `export --checkpoint <path>` → `infer` |
| Wave01 SDK | `prepare` → `infer --checkpoint <sdk-directory>` |

A prediction uses one recorded observation. For closed-loop task evaluation, use the [RUABench Isaac Sim servers](https://github.com/RLinf/RUABench/blob/main/docs/source-en/policies/baselines.rst).

## Fine-tune and run inference

`run` executes `prepare → train → export → infer` in a fresh `--output` directory. `--smoke` selects one reference episode and a short schedule. **Training needs more memory than inference.** Check the [GPU requirements and multi-GPU examples](docs/validation.md#gpu-memory-and-launch-scope) before starting.

For full training, [download the intended tasks](docs/data.md#download-only-what-you-need) and use the multi-host instructions in your model guide. Omitting `--smoke` trains on the selected local data, which may still be just one episode.

## Run individual stages

Use `python -m infra <embodiment> <model> <stage>`. Keep `--output` and `--smoke` consistent across stages. Choose episodes during `prepare`. You can also invoke `train` and `infer` directly after preparing the workspace.

```bash
python -m panda_gripper.pi05.train --smoke --dry-run
python -m panda_gripper.pi05.infer --smoke --dry-run
```

Each model directory contains `recipe.json`, `train.py`, `infer.py` and its guide. Each robot defines its recording layout in `data.py`. [Shared implementations](shared/) serve multiple robots, [infra](infra/) runs the stages and [upstream_deps](upstream_deps/) pins external sources.

[Environment variables](upstream_deps/README.md#environment-variables) · [Verify outputs](docs/validation.md#stage-verification-checklist) · [CPU tests](docs/validation.md#cpu-regression-tests)
