# Training v1 baseline training

**English** | [中文](README.zh.md)

This directory contains the training code used for the [Training v1 results](https://github.com/dexjoco-x/DexJoCo-X-public/issues/2#issuecomment-6791780058). It includes data preparation, full fine-tuning, checkpoint/resume, and matching policy servers. These are the November rebenchmark recipes; the [small CUDA example](../examples/pi05/README.md) remains available separately.

| Recipe | Training scope | Global batch | Updates | Action chunk / executed |
|---|---|---:|---:|---:|
| π₀.₅ (Ego-Pi), absolute wrist | One model per hand, six tasks, 300 demonstrations | 128 | 5,000 | 25 / 8 |
| Being-H0.5, Native / FAAS / DexLatent | One model per representation, seven hands, six tasks, 2,100 demonstrations | 64 | 90,000 | 30 / 8 |

The recorded platform is **8 × MTT S5000, Python 3.10, PyTorch / Torch-MUSA 2.7.1**. These launchers use MUSA; they are not CUDA launchers. Model weights are not included. Source pins, environment versions, and original source hashes are in [environment](environment/) and [provenance](provenance/).

## 1. Environment and paths

Start from the vendor runtime recorded in [runtime.json](environment/runtime.json). Keep the policy environment separate from the [reference simulator environment](../docs/REPLAY_REPAIR.md). For example, from this repository:

```bash
export DEXJOCO_TRAIN_WORKSPACE=/absolute/path/to/training-workspace
mkdir -p "$DEXJOCO_TRAIN_WORKSPACE"
docker run --rm -it --runtime mthreads --network host --shm-size 64g \
  -e MTHREADS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e DEXJOCO_TRAIN_WORKSPACE=/workspace \
  -v "$PWD":/repo -v "$DEXJOCO_TRAIN_WORKSPACE":/workspace -w /repo \
  --entrypoint /bin/bash \
  registry.mthreads.com/mcconline/inference/sglang:v0.5.2-ph1-4.3.5-torch2.7.1-glm-20260703

# Inside the container:
python3 -m venv --system-site-packages --without-pip /workspace/venv
source /workspace/venv/bin/activate
python -m pip install -c training/environment/vendor-constraints.txt \
  -r training/environment/requirements-musa.txt
python training/bootstrap.py
export DEXJOCO_DATA_ROOT=/workspace/data/training_v1
python tools/dataset_packages.py download --tasks all --data-root "$DEXJOCO_DATA_ROOT"
```

`bootstrap.py` fetches fixed Being-H and RLinf revisions without changing their source. The vendor image supplies Torch-MUSA, torchvision, MATE/FlashAttention and Triton; the requirements file installs the Python overlay. [python-packages.txt](environment/python-packages.txt) is an environment record, not an installation command. The vendor runtime must be available through your Moore Threads deployment.

For an existing installation, set `DEXJOCO_DATA_ROOT`, `DEXJOCO_RLINF_SOURCE`, `DEXJOCO_BEINGH_SOURCE`, `DEXJOCO_PI05_MODEL_DIR`, and `DEXJOCO_BEINGH_MODEL_DIR` as needed. Otherwise all data, caches, models, and outputs live beneath `DEXJOCO_TRAIN_WORKSPACE`. Run commands below from the repository root.

## 2. π₀.₅ (Ego-Pi): absolute wrist

Obtain the official `gs://openpi-assets/checkpoints/pi05_base` initialization through [OpenPI](https://github.com/Physical-Intelligence/openpi#base-models), and convert it to the OpenPI PyTorch layout using its conversion tools. Put that file at `$DEXJOCO_TRAIN_WORKSPACE/models/pi05/pi05_base_openpi.safetensors`. The pinned [RLinf converter documentation](https://github.com/RLinf/RLinf/blob/e1d1bac185fc8d2718c25df9ae8a9089893c46c2/rlinf/utils/ckpt_convertor/openpi/README.md) describes the layouts. Our converter below performs the OpenPI PyTorch → RLinf step and checks a strict model load and exact save/reload.

```bash
curl -L https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$DEXJOCO_TRAIN_WORKSPACE/models/pi05/paligemma_tokenizer.model"
python training/run.py egopi convert_base
python training/run.py egopi data inspire --workers 12
python training/run.py egopi absolute_data --hand inspire
python training/run.py egopi launch --hand inspire --name inspire_absolute
```

Repeat for `allegro inspire leap linkerhand_l20 sharpa_wave wuji xhand`. Each hand uses all six tasks. Data preparation decodes the original videos into lossless RGB memory maps; allow substantially more cache space than the compressed dataset. The second preparation step changes only the wrist targets to absolute poses and preserves finger targets and masks.

The model retains a 32-dimensional action head and alternates left/right tokens: 50 tokens represent 25 physical steps. It uses front and available wrist cameras, full fine-tuning, FP32 parameters with BF16 compute, AdamW ZeRO-1, cosine decay from `5e-5` to `5e-6`, five warmup updates, and seed 42. Statistics are pooled over the six tasks for the selected hand. The mathematical codec is kept byte-for-byte from the experiment.

Checkpoints are written every 250 updates and at the requested stopping point. Two complete checkpoints are retained. Resume with the same name:

```bash
python training/run.py egopi launch --hand inspire --name inspire_absolute --resume
```

For a short train/save/resume test, use a separate name and `--diagnostic --stop-after 1`, then `--diagnostic --stop-after 2 --resume`. The global batch remains 128; `--microbatch` can reduce per-GPU memory through accumulation.

Serve in the policy environment:

```bash
MUSA_VISIBLE_DEVICES=0 python training/run.py egopi serve \
  --checkpoint "$DEXJOCO_TRAIN_WORKSPACE/egopi/outputs/inspire_absolute/checkpoint_005000" --port 8300
```

In the reference simulator environment, run:

```bash
python training/run.py egopi evaluate_worker --hand inspire --port 8300 \
  --output ./outputs/egopi_inspire_evaluation
```

This evaluator converts each absolute wrist target into a command using the current wrist pose at every control step. Use it with the absolute-wrist server; the generic relative-action evaluator does not perform that conversion. It runs three 50-episode repeats per task. Optional `--workers N --worker i` partitions the same 900 test episodes without changing their seeds.

## 3. Being-H0.5: seven-hand joint training

Download the pinned upstream base into `$DEXJOCO_TRAIN_WORKSPACE/models/Being-H05-2B`:

```bash
hf download BeingBeyond/Being-H05-2B \
  --revision bb31ffcf7d67a8d5ec82d715d5e1678581ef6374 \
  --local-dir "$DEXJOCO_TRAIN_WORKSPACE/models/Being-H05-2B"
python training/run.py beingh prepare_native
python training/run.py beingh prepare_faas
```

These exporters produce separate training views under `$DEXJOCO_DATA_ROOT/prepared/`; they keep the original Training v1 bundle. **All three representations use statistics pooled across the seven hands and six tasks.** The original per-hand/task Native statistics are not the final joint-training baseline.

Train one representation at a time on eight visible GPUs:

```bash
python training/run.py beingh train --representation native --name native
python training/run.py beingh train --representation faas --name faas
```

The recipe uses eight samples per GPU, 90,000 updates, action horizon 30, learning rate `1e-4` with cosine decay to `1e-7`, 2,000 warmup updates, and seed 42. See [config.json](beingh/config.json) for the full settings. The loader carries valid-action masks through packing. The MUSA adapter preserves the pretrained token vocabulary, loads all pretrained tensors strictly, uses dense attention with isolated packed samples, and supports FSDP `SHARD_GRAD_OP` optimizer restoration.

The recorded runs first completed a 1,000-update check, then resumed to 90,000 with the full-length learning-rate schedule:

```bash
python training/run.py beingh train --representation native --name native \
  --steps 1000 --save-every 1000
python training/run.py beingh train --representation native --name native \
  --resume "$DEXJOCO_TRAIN_WORKSPACE/beingh/outputs/native/0000999"
```

Choose either a fresh uninterrupted run or the two-stage recipe above; do not launch both with the same name. Resume restores model, optimizer, scheduler and per-rank RNG state. The upstream iterable-loader cursor is re-created rather than restored bit-for-bit. For a short diagnostic, use a new name with `--diagnostic --steps 1 --save-every 1`, then resume `0000000` to `--steps 2` with the same diagnostic flag.

Serve one GPU per process, then evaluate in the reference simulator environment:

```bash
MUSA_VISIBLE_DEVICES=0 python training/run.py beingh serve --representation native \
  --checkpoint "$DEXJOCO_TRAIN_WORKSPACE/beingh/outputs/native/0089999" --port 8400

# Reference simulator environment; use the same DATA_ROOT with the prepared view:
python training/run.py beingh evaluate --server ws://127.0.0.1:8400 \
  --layout arm40_v1 --representation native --hand all --task all --episodes 150 \
  --action-horizon 30 --execution-horizon 8 --output ./outputs/beingh_native_evaluation
```

For FAAS, change `native` to `faas` in both commands.

### DexLatent

The policy training path is included. It takes a **frozen, separately fitted codec** in `DEXJOCO_CODEC_DIR` (default: `$DEXJOCO_TRAIN_WORKSPACE/models/dexlatent`), containing `selected.pt` and its matching `frozen_seal.json`. Codec/model weights are not distributed here. The historical codec identity is recorded in [model_sources.json](provenance/model_sources.json); using a different codec is a new experiment.

```bash
python training/run.py beingh prepare_dexlatent
python training/run.py beingh train --representation dexlatent --name dexlatent
```

Serve the codec with `python training/run.py beingh serve_codec` in a separate policy-environment process. Serve the policy as above with `--representation dexlatent`, then evaluate with the same representation. The codec proxy keeps PyTorch outside the reference physics process. For a separately fitted codec, set `DEXJOCO_CODEC_SHA256` to its sealed checkpoint hash in the evaluator environment.
