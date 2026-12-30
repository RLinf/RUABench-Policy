# Upstream dependencies and environment setup

Use Linux, Git and [uv](https://docs.astral.sh/uv/). Run commands from the repository root. Keep the launcher active and use a separate environment for each model framework.

## Launcher and pinned sources

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e .
```

Choose your [model and environment](../README.md#run-a-released-policy). The commands fetch only the sources required by that recipe under `upstream_deps/`. Keep the launcher active when installing the separate environments.

[The source lock](sources.json) pins all nine checkouts to full commit IDs under the RLinf organization. LeRobot and Wave01 RLinf use the corresponding RLinf repositories. The [source archive](https://github.com/RLinf/RUABench-Policy/tree/deps/ruabench-sources-v1) keeps the other seven snapshots and their provenance. Keep this branch available so the pinned commits remain reachable.

The installer fetches the requested commit directly with Git and verifies the SHA-256 of its file list, modes and content IDs before checkout. Weights and datasets are downloaded separately.

- Git LFS downloads for upstream demos and tests are skipped. On Linux ARM64, install Git LFS before fetching either GR00T checkout. The installer downloads only its required TorchCodec wheel from RLinf/Isaac-GR00T.
- The DexJoCo-X snapshot contains the Wave01 π0.5 training and adapter sources, supporting metadata and notices. A clean checkout of the original full tree still passes local verification using its recorded fingerprint.

To reuse a clean checkout, set `RUA_<NAME>_ROOT` before setup. For example, set `RUA_OPENPI_ROOT` to the OpenPI directory and run `python -m infra.sources --check openpi`.

## Model environments

### OpenPI

Use JAX for both grippers. The command below redirects OpenPI's frozen LeRobot URL to the verified local RLinf checkout for this installation only. The replay command downloads the PaliGemma tokenizer into `.cache/openpi` on first use. Set `OPENPI_DATA_HOME` to reuse an existing cache.

```bash
python -m infra.sources openpi lerobot
export RUA_OPENPI_ROOT="${RUA_OPENPI_ROOT:-$PWD/upstream_deps/openpi}"
lerobot_root=$(cd "${RUA_LEROBOT_ROOT:-upstream_deps/lerobot}" && pwd)
(cd "$RUA_OPENPI_ROOT" && \
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.file://$lerobot_root.insteadOf" \
  GIT_CONFIG_VALUE_0=https://github.com/huggingface/lerobot \
  GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11)
export RUA_OPENPI_PYTHON="$RUA_OPENPI_ROOT/.venv/bin/python"
"$RUA_OPENPI_PYTHON" -c 'import av, jax, openpi.training.config'
```

For LeRobot or HDF5 with external videos, install FFmpeg shared libraries compatible with the decoder in the OpenPI environment. Test the decoder on the selected recording before starting distributed training.

### GR00T

Use the pinned GR00T Python 3.12 environment with FFmpeg 4–7 (`libx264`) and compatible PyAV / TorchCodec decoder libraries. Download the [Cosmos backbone](#cosmos-backbone). Training also uses `GR00T_MODEL` for initialization.

```bash
python -m infra.sources gr00t
export RUA_GR00T_ROOT="${RUA_GR00T_ROOT:-$PWD/upstream_deps/gr00t}"
(cd "$RUA_GR00T_ROOT" && uv sync --frozen --python 3.12)
export RUA_GR00T_PYTHON="$RUA_GR00T_ROOT/.venv/bin/python"
uv pip install --python "$RUA_GR00T_PYTHON" av==17.0.0
"$RUA_GR00T_PYTHON" -c 'import av, torchcodec, pyarrow'
```

## Cosmos backbone

For offline GR00T, request access to [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B), sign in with `hf auth login`, and download it once. Both GR00T environments can use this directory. The gripper adapter expects its parent above `nvidia/`, while Wave01 reads the processor files directly.

```bash
hf auth login
export GR00T_COSMOS_ROOT="$PWD/.cache/backbones"
export RUA_WAVE_COSMOS="$GR00T_COSMOS_ROOT/nvidia/Cosmos-Reason2-2B"
hf download nvidia/Cosmos-Reason2-2B \
  --local-dir "$RUA_WAVE_COSMOS"
```

## Environment variables

| Scope | Variable | Purpose |
| --- | --- | --- |
| **Data & shared cache** | `RUA_DATA` | Local `RLinf/RUABench` dataset snapshot root (or pass `--data`) |
| | `RUA_DATA_FORMAT` | [Recording format](../docs/data.md) for new runs and downloads (`lerobot-v21` by default, `hdf5-lossless`, `hdf5-light` or the original `hdf5`). `--format` takes precedence. |
| | `RUA_DATA_PYTHON` | Python executable for the CPU LeRobot v2.1 gripper converter |
| | `RUA_LEROBOT_DIR` | Optional prepared cache shared across gripper models for the same selection and input format (same as `--lerobot-dir`) |
| **Gripper π0.5** | `RUA_OPENPI_PYTHON` | OpenPI (Python 3.11, JAX) interpreter |
| | `OPENPI_DATA_HOME` | Optional cache root containing `big_vision/paligemma_tokenizer.model` |
| | `RUA_PI05_BASE_PARAMS` | Local π0.5 JAX base `params/` directory (or published SFT `params/`) |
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
