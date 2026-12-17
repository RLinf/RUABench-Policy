# Upstream dependencies and environment setup

Use a Linux GPU machine with Git, Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/). Keep separate Python virtual environments for the lightweight launcher, the CPU LeRobot converter, and each model framework. Commands assume the repository root.

## Launcher and pinned sources

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e .
```

Fetch only the repositories listed for your model below. [`sources.json`](sources.json) pins the revision of each dependency. The launcher checks the revision and tracked files before running a stage. Use `python -m runtime.sources --check openpi lerobot` to verify existing checkouts without downloading anything.

By default, each checkout lives in `upstream/<name>`. Set `RUA_<NAME>_ROOT` to reuse any clean checkout, for example `export RUA_OPENPI_ROOT=/src/openpi`.

**Upgrading an existing checkout?** Reinstall the launcher with `uv pip install -e .` and change `python -m rua_policy` to `python -m runtime` in your scripts, including `.download` and `.sources`. The `rua-policy`, `rua-policy-download` and `rua-policy-sources` commands are unchanged. To keep an existing dependency in place, set its root before setup, for example `export RUA_OPENPI_ROOT="$PWD/third_party/openpi"`.

| Recipe family | Arguments for `python -m runtime.sources` | Python interpreter variables |
| --- | --- | --- |
| Gripper π0.5 | `openpi lerobot` | `RUA_OPENPI_PYTHON`, `RUA_DATA_PYTHON` |
| Gripper GR00T N1.7 | `gr00t lerobot` | `RUA_GR00T_PYTHON`, `RUA_DATA_PYTHON` |
| Gripper FastWAM | `fastwam rlinf lerobot` | `RUA_RLINF_PYTHON`, `RUA_FASTWAM_PYTHON`, `RUA_DATA_PYTHON` |
| Wave01 π0.5 | `dexhand dexjoco wave_rlinf` | `RUA_DEXHAND_PYTHON` |
| Wave01 GR00T N1.7 | `dexhand wave_gr00t` | `RUA_WAVE_GR00T_PYTHON` |

Keep `.venv` active. Set each `RUA_*_PYTHON` variable to an absolute interpreter path. Unset variables fall back to the active launcher interpreter. Both gripper embodiments share [the CPU LeRobot v2.1 converter](../docs/data.md#gripper-conversion) (`RUA_DATA_PYTHON`).

## Model environments

**Gripper π0.5.** Install [OpenPI](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/docs/rbench/installation.md) and verify both JAX training configurations. The [upstream training guide](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/docs/rbench/training.md) describes base parameters. For offline inference, follow the [tokenizer cache instructions](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/docs/rbench/evaluation.md) and set `OPENPI_DATA_HOME` before running OpenPI.

```bash
python -m runtime.sources openpi lerobot
export RUA_OPENPI_ROOT="${RUA_OPENPI_ROOT:-$PWD/upstream/openpi}"
(cd "$RUA_OPENPI_ROOT" && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11)
export RUA_OPENPI_PYTHON="$RUA_OPENPI_ROOT/.venv/bin/python"
"$RUA_OPENPI_PYTHON" -c 'from openpi.training.config import get_config as get; print(get("pi05_rbench_panda").name, get("pi05_rbench_arx5").name)'
```

**Gripper GR00T N1.7.** Use the pinned GR00T Python 3.12 environment with FFmpeg 4–7 (`libx264`) and compatible PyAV / TorchCodec decoder libraries. Set `GR00T_MODEL` to the local N1.7 model directory and `GR00T_COSMOS_ROOT` to the parent directory of `nvidia/Cosmos-Reason2-2B/` for [offline execution](#cosmos-backbone).

```bash
python -m runtime.sources gr00t lerobot
export RUA_GR00T_ROOT="${RUA_GR00T_ROOT:-$PWD/upstream/gr00t}"
(cd "$RUA_GR00T_ROOT" && uv sync --frozen --python 3.12)
export RUA_GR00T_PYTHON="$RUA_GR00T_ROOT/.venv/bin/python"
uv pip install --python "$RUA_GR00T_PYTHON" av==17.0.0
"$RUA_GR00T_PYTHON" -c 'import av, torchcodec, pyarrow'
```

**Gripper FastWAM.** The `train` stage needs the RLinf checkout. For inference with a published bundle, fetch `fastwam` and `lerobot` and set `RUA_FASTWAM_PYTHON`. For training, define the RLinf and FastWAM checkout paths, then follow the [shared installation and Wan2.2 weight guide](../panda_gripper/fastwam/README.md#environment-for-both-grippers). Both `RUA_RLINF_PYTHON` and `RUA_FASTWAM_PYTHON` use the same RLinf CUDA environment importing the pinned FastWAM checkout:

```bash
export RUA_RLINF_ROOT="${RUA_RLINF_ROOT:-$PWD/upstream/rlinf}"
export RUA_FASTWAM_ROOT="${RUA_FASTWAM_ROOT:-$PWD/upstream/fastwam}"
```

**FR3 + Sharpa Wave01.** Use the dedicated [Wave01 π0.5](../fr3_sharpa/pi05/) or [Wave01 GR00T N1.7](../fr3_sharpa/gr00t/) environment. Note that Wave01 π0.5 uses RLinf's PyTorch checkpoint layout whereas gripper π0.5 uses OpenPI's JAX layout, and Wave01 GR00T registers its own 29-DoF modality configuration.

## Cosmos backbone

For offline GR00T, request access to [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B), sign in with `hf auth login`, and download it once. Both GR00T environments can use this directory. The gripper adapter expects its parent above `nvidia/`, while Wave01 reads the processor files directly.

```bash
export GR00T_COSMOS_ROOT=/models
export RUA_WAVE_COSMOS="$GR00T_COSMOS_ROOT/nvidia/Cosmos-Reason2-2B"
hf download nvidia/Cosmos-Reason2-2B --revision 9ce19a195e423419c349abfc86fd07178b230561 \
  --local-dir "$RUA_WAVE_COSMOS"
```

## Benchmark evaluation

Closed-loop Isaac Sim evaluation is managed separately in [`RLinf/RUABench`](https://github.com/RLinf/RUABench/blob/main/docs/source-en/start/installation.rst). Once `export` and `infer` succeed in this repository, pass the checkpoint recorded in `export.json` to the baseline policy servers in `RLinf/RUABench`.

## Environment variables

| Scope | Variable | Purpose |
| --- | --- | --- |
| **Data & shared cache** | `RUA_DATA` | Local `RLinf/RUABench` dataset snapshot root (or pass `--data`) |
| | `RUA_DATA_PYTHON` | Python executable for the CPU LeRobot v2.1 gripper converter |
| | `RUA_LEROBOT_DIR` | Optional shared LeRobot v2.1 directory across gripper models (same as `--lerobot-dir`) |
| **Gripper π0.5** | `RUA_OPENPI_PYTHON` | OpenPI (Python 3.11, JAX) interpreter |
| | `OPENPI_DATA_HOME` | Optional cache root containing `big_vision/paligemma_tokenizer.model` |
| | `RBENCH_PI05_BASE_PARAMS` | Local π0.5 JAX base `params/` directory (or published SFT `params/`) |
| **Gripper GR00T** | `RUA_GR00T_PYTHON` | GR00T (Python 3.12, PyTorch + FFmpeg/PyAV) interpreter |
| | `GR00T_MODEL` | Local `GR00T-N1.7-3B` base model or published SFT directory |
| | `GR00T_COSMOS_ROOT` | Parent directory containing `nvidia/Cosmos-Reason2-2B/` for offline runs |
| **Gripper FastWAM** | `RUA_RLINF_PYTHON` / `RUA_FASTWAM_PYTHON` | Shared RLinf FSDP2 + FastWAM interpreter |
| | `DIFFSYNTH_MODEL_BASE_PATH` | Parent directory containing `Wan-AI/Wan2.2-TI2V-5B/` |
| | `FASTWAM_PREPROCESS_DEVICE` | Optional device for training data preparation (use `cpu` when GPU memory is limited) |
| | `FASTWAM_INFERENCE_SEED` | Diffusion noise seed for `infer` (defaults to `42`) |
| **Wave01 π0.5** | `RUA_DEXHAND_PYTHON` | DexHand + RLinf PyTorch interpreter |
| | `RUA_WAVE_PI05_BASE` | Directory holding `pi05_base_rlinf.safetensors` (or warm-start SFT weights) and `paligemma_tokenizer.model` |
| | `RUA_WAVE_PI05_WARM_START` | Set to `1` to initialize training from a released Wave01 π0.5 checkpoint |
| **Wave01 GR00T** | `RUA_WAVE_GR00T_PYTHON` | NVIDIA Isaac-GR00T interpreter |
| | `RUA_WAVE_GR00T_BASE` | Local `GR00T-N1.7-3B` or published Wave01 GR00T directory |
| | `RUA_WAVE_COSMOS` | Directory directly containing the `Cosmos-Reason2-2B` processor files |
