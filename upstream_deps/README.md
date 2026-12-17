# Upstream dependencies and environment setup

Use Linux, Git and [uv](https://docs.astral.sh/uv/). Run commands from the repository root. Keep the launcher active and use a separate environment for each model framework.

## Launcher and pinned sources

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e .
```

Pick one row. The linked setup commands fetch the [pinned revisions](sources.json) under `upstream_deps/`. Set each interpreter to an absolute path. Unset interpreters fall back to the launcher.

| Policy | Environment | Additional setup |
| --- | --- | --- |
| Gripper π0.5 | [OpenPI](#openpi) | [CPU converter](../docs/data.md#gripper-conversion) |
| Gripper GR00T | [GR00T](#gr00t) | [CPU converter](../docs/data.md#gripper-conversion) and [Cosmos](#cosmos-backbone) |
| Gripper FastWAM | [Published inference](../panda_gripper/fastwam/README.md#published-weights-only) or [training](../panda_gripper/fastwam/README.md#training-and-inference) | [CPU converter](../docs/data.md#gripper-conversion) |
| Wave01 π0.5 | [DexHand and RLinf](../fr3_sharpa/pi05/README.md#environment) | [FR3 recordings](../fr3_sharpa/README.md#setup) |
| Wave01 GR00T | [Isaac-GR00T](../fr3_sharpa/gr00t/README.md#environment) | [FR3 recordings](../fr3_sharpa/README.md#setup) and [Cosmos](#cosmos-backbone) |

To reuse clean checkouts, set `RUA_<NAME>_ROOT` before setup, e.g. `export RUA_OPENPI_ROOT=/src/openpi`. Verify without downloading with `python -m infra.sources --check openpi lerobot`.

**Upgrading?** Run `uv pip install -e .` again and replace `python -m runtime` or `python -m rua_policy` with `python -m infra` in scripts. The installed `rua-policy`, `rua-policy-download` and `rua-policy-sources` commands keep their names.

## Model environments

### OpenPI

Install [OpenPI](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/docs/rbench/installation.md) and verify both JAX training configurations. The [upstream training guide](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/docs/rbench/training.md) describes base parameters. For offline inference, follow the [tokenizer cache instructions](https://github.com/Iron-Wph/openpi/blob/948ebd40d0a8d99a15d0688a2228b52e6e1550b2/docs/rbench/evaluation.md) and set `OPENPI_DATA_HOME` before running OpenPI.

```bash
python -m infra.sources openpi lerobot
export RUA_OPENPI_ROOT="${RUA_OPENPI_ROOT:-$PWD/upstream_deps/openpi}"
(cd "$RUA_OPENPI_ROOT" && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11)
export RUA_OPENPI_PYTHON="$RUA_OPENPI_ROOT/.venv/bin/python"
"$RUA_OPENPI_PYTHON" -c 'from openpi.training.config import get_config as get; print(get("pi05_rbench_panda").name, get("pi05_rbench_arx5").name)'
```

### GR00T

Use the pinned GR00T Python 3.12 environment with FFmpeg 4–7 (`libx264`) and compatible PyAV / TorchCodec decoder libraries. Set `GR00T_MODEL` to the local N1.7 model directory and `GR00T_COSMOS_ROOT` to the parent directory of `nvidia/Cosmos-Reason2-2B/` for [offline execution](#cosmos-backbone).

```bash
python -m infra.sources gr00t lerobot
export RUA_GR00T_ROOT="${RUA_GR00T_ROOT:-$PWD/upstream_deps/gr00t}"
(cd "$RUA_GR00T_ROOT" && uv sync --frozen --python 3.12)
export RUA_GR00T_PYTHON="$RUA_GR00T_ROOT/.venv/bin/python"
uv pip install --python "$RUA_GR00T_PYTHON" av==17.0.0
"$RUA_GR00T_PYTHON" -c 'import av, torchcodec, pyarrow'
```

## Cosmos backbone

For offline GR00T, request access to [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B), sign in with `hf auth login`, and download it once. Both GR00T environments can use this directory. The gripper adapter expects its parent above `nvidia/`, while Wave01 reads the processor files directly.

```bash
export GR00T_COSMOS_ROOT=/models
export RUA_WAVE_COSMOS="$GR00T_COSMOS_ROOT/nvidia/Cosmos-Reason2-2B"
hf download nvidia/Cosmos-Reason2-2B --revision 9ce19a195e423419c349abfc86fd07178b230561 \
  --local-dir "$RUA_WAVE_COSMOS"
```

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
| **Gripper FastWAM** | `RUA_RLINF_PYTHON` / `RUA_FASTWAM_PYTHON` | RLinf for training and FastWAM for other stages. For a released bundle only the FastWAM interpreter is needed |
| | `DIFFSYNTH_MODEL_BASE_PATH` | Parent directory containing `Wan-AI/Wan2.2-TI2V-5B/` |
| | `FASTWAM_PREPROCESS_DEVICE` | Optional device for training data preparation (use `cpu` when GPU memory is limited) |
| | `FASTWAM_INFERENCE_SEED` | Diffusion noise seed for `infer` (defaults to `42`) |
| **Wave01 π0.5** | `RUA_DEXHAND_PYTHON` | DexHand + RLinf PyTorch interpreter |
| | `RUA_WAVE_PI05_BASE` | Directory holding `pi05_base_rlinf.safetensors` (or warm-start SFT weights) and `paligemma_tokenizer.model` |
| | `RUA_WAVE_PI05_WARM_START` | Set to `1` to initialize training from a released Wave01 π0.5 checkpoint |
| **Wave01 GR00T** | `RUA_WAVE_GR00T_PYTHON` | NVIDIA Isaac-GR00T interpreter |
| | `RUA_WAVE_GR00T_BASE` | Local `GR00T-N1.7-3B` or published Wave01 GR00T directory |
| | `RUA_WAVE_COSMOS` | Directory directly containing the `Cosmos-Reason2-2B` processor files |
