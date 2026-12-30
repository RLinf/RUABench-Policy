# Training v1 基线训练

[English](README.md) | **中文**

这里是 [Training v1 最新结果](https://github.com/dexjoco-x/DexJoCo-X-public/issues/2#issuecomment-6791780058)实际使用的训练代码，包含数据准备、完整微调、保存与续训、配套推理接口。它对应 11 月重新开展的实验；原有的 [CUDA 入门示例](../examples/pi05/README.zh.md)继续保留。

| 方法 | 训练范围 | 全局 batch | 更新步数 | 预测 / 执行步数 |
|---|---|---:|---:|---:|
| π₀.₅（Ego-Pi），绝对腕部 | 每只手一个模型，六任务、300 条示范 | 128 | 5,000 | 25 / 8 |
| Being-H0.5，Native / FAAS / DexLatent | 每种表征一个模型，七手六任务、2,100 条示范 | 64 | 90,000 | 30 / 8 |

实际训练平台为 **8 张 MTT S5000，Python 3.10，PyTorch / Torch-MUSA 2.7.1**。这里的训练入口使用 MUSA，不能直接作为 CUDA 启动器。模型权重不随代码发布。上游版本、环境信息和原始源码哈希见 [environment](environment/) 与 [provenance](provenance/)。

## 1. 环境和目录

使用 [runtime.json](environment/runtime.json) 记录的摩尔线程镜像。训练与推理使用独立环境，仿真继续使用[参考环境](../docs/REPLAY_REPAIR.zh-CN.md)。从仓库根目录执行：

```bash
export DEXJOCO_TRAIN_WORKSPACE=/absolute/path/to/training-workspace
mkdir -p "$DEXJOCO_TRAIN_WORKSPACE"
docker run --rm -it --runtime mthreads --network host --shm-size 64g \
  -e MTHREADS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e DEXJOCO_TRAIN_WORKSPACE=/workspace \
  -v "$PWD":/repo -v "$DEXJOCO_TRAIN_WORKSPACE":/workspace -w /repo \
  --entrypoint /bin/bash \
  registry.mthreads.com/mcconline/inference/sglang:v0.5.2-ph1-4.3.5-torch2.7.1-glm-20260703

# 容器内：
python3 -m venv --system-site-packages --without-pip /workspace/venv
source /workspace/venv/bin/activate
python -m pip install -c training/environment/vendor-constraints.txt \
  -r training/environment/requirements-musa.txt
python training/bootstrap.py
export DEXJOCO_DATA_ROOT=/workspace/data/training_v1
python tools/dataset_packages.py download --tasks all --data-root "$DEXJOCO_DATA_ROOT"
```

`bootstrap.py` 下载固定提交的 Being-H 和 RLinf，不改动上游源码。镜像提供 Torch-MUSA、torchvision、MATE/FlashAttention、Triton，其余 Python 包由 requirements 安装。[python-packages.txt](environment/python-packages.txt) 是环境记录，不是安装清单；镜像需由你的摩尔线程部署环境提供。

已有安装可通过 `DEXJOCO_DATA_ROOT`、`DEXJOCO_RLINF_SOURCE`、`DEXJOCO_BEINGH_SOURCE`、`DEXJOCO_PI05_MODEL_DIR`、`DEXJOCO_BEINGH_MODEL_DIR` 指向相应目录。默认数据、缓存、模型和训练输出都放在 `DEXJOCO_TRAIN_WORKSPACE` 下。以下命令均从仓库根目录执行。

## 2. π₀.₅（Ego-Pi）：绝对腕部

通过 [OpenPI](https://github.com/Physical-Intelligence/openpi#base-models) 获取官方 `gs://openpi-assets/checkpoints/pi05_base` 初始化权重，并使用上游工具转换成 OpenPI PyTorch 格式，保存为 `$DEXJOCO_TRAIN_WORKSPACE/models/pi05/pi05_base_openpi.safetensors`。[固定版本 RLinf 转换文档](https://github.com/RLinf/RLinf/blob/e1d1bac185fc8d2718c25df9ae8a9089893c46c2/rlinf/utils/ckpt_convertor/openpi/README.md)说明了各格式的区别。下面的转换器完成 OpenPI PyTorch → RLinf，并验证严格加载与保存后重读的一致性。

```bash
curl -L https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$DEXJOCO_TRAIN_WORKSPACE/models/pi05/paligemma_tokenizer.model"
python training/run.py egopi convert_base
python training/run.py egopi data inspire --workers 12
python training/run.py egopi absolute_data --hand inspire
python training/run.py egopi launch --hand inspire --name inspire_absolute
```

七种手的参数是 `allegro inspire leap linkerhand_l20 sharpa_wave wuji xhand`，分别训练，每个模型均包含六任务。第一步数据准备将原视频解码成无损 RGB 内存映射缓存，所需磁盘空间明显大于压缩数据包；第二步只改变腕部动作目标，保留手指目标和掩码。

模型保留 32 维动作头，以交替的左右手 token 表示动作：50 个 token 对应 25 个物理时间步。使用前视和可用的腕部相机、全量微调、FP32 参数与 BF16 计算、AdamW ZeRO-1，学习率从 `5e-5` 余弦下降至 `5e-6`，warmup 为 5 步，seed 为 42。统计量在该手的全部六任务上共同计算。几何编码器与原实验逐字节一致。

每 250 步和停止时保存检查点，保留最近两个完整检查点。断点续训：

```bash
python training/run.py egopi launch --hand inspire --name inspire_absolute --resume
```

短程检查使用单独名字，先加 `--diagnostic --stop-after 1`，再加 `--diagnostic --stop-after 2 --resume`。全局 batch 仍为 128；可减小 `--microbatch`，通过梯度累积降低单卡显存需求。

在策略环境启动服务：

```bash
MUSA_VISIBLE_DEVICES=0 python training/run.py egopi serve \
  --checkpoint "$DEXJOCO_TRAIN_WORKSPACE/egopi/outputs/inspire_absolute/checkpoint_005000" --port 8300
```

在参考仿真环境评测：

```bash
python training/run.py egopi evaluate_worker --hand inspire --port 8300 \
  --output ./outputs/egopi_inspire_evaluation
```

这个评测器每个控制步都根据当前腕部姿态将绝对目标转换成环境指令；不能换成普通的相对动作评测器。每个任务执行三次、每次 50 回合，共 900 回合。可用 `--workers N --worker i` 将相同的回合与种子分给多个进程。

## 3. Being-H0.5：七手联合训练

获取固定版本的上游基础模型：

```bash
hf download BeingBeyond/Being-H05-2B \
  --revision bb31ffcf7d67a8d5ec82d715d5e1678581ef6374 \
  --local-dir "$DEXJOCO_TRAIN_WORKSPACE/models/Being-H05-2B"
python training/run.py beingh prepare_native
python training/run.py beingh prepare_faas
```

转换器在 `$DEXJOCO_DATA_ROOT/prepared/` 下生成独立训练视图，原始 Training v1 bundle 保留。**三种动作表征均使用七手六任务共享的统计量**；原来按手–任务分别统计的 Native 视图不是最终联合训练基线。

每次用八张可见 GPU 训练一种表征：

```bash
python training/run.py beingh train --representation native --name native
python training/run.py beingh train --representation faas --name faas
```

每卡 8 个样本，90,000 步，动作块长 30，学习率从 `1e-4` 余弦下降至 `1e-7`，warmup 为 2,000 步，seed 为 42；完整参数见 [config.json](beingh/config.json)。读取器将有效动作掩码带入 token packing。MUSA 适配器保留预训练词表、严格加载权重、隔离不同样本的注意力，并支持 FSDP `SHARD_GRAD_OP` 的优化器恢复。

原实验先进行 1,000 步检查，再保持 90,000 步的学习率计划续训：

```bash
python training/run.py beingh train --representation native --name native \
  --steps 1000 --save-every 1000
python training/run.py beingh train --representation native --name native \
  --resume "$DEXJOCO_TRAIN_WORKSPACE/beingh/outputs/native/0000999"
```

选择一次完整训练或上述两阶段流程，不要用同名目录重复启动。续训恢复模型、优化器、学习率调度器和每卡随机数状态；上游迭代读取器的游标重新创建，不是逐位恢复。短程检查使用新名字，加 `--diagnostic --steps 1 --save-every 1`，再保留 diagnostic 参数，从 `0000000` 续训到 `--steps 2`。

策略服务每个进程只暴露一张卡；评估在参考仿真环境执行：

```bash
MUSA_VISIBLE_DEVICES=0 python training/run.py beingh serve --representation native \
  --checkpoint "$DEXJOCO_TRAIN_WORKSPACE/beingh/outputs/native/0089999" --port 8400

# 参考仿真环境；DATA_ROOT 指向包含对应 prepared 视图的数据：
python training/run.py beingh evaluate --server ws://127.0.0.1:8400 \
  --layout arm40_v1 --representation native --hand all --task all --episodes 150 \
  --action-horizon 30 --execution-horizon 8 --output ./outputs/beingh_native_evaluation
```

FAAS 将两条命令中的 `native` 改成 `faas`。

### DexLatent

已包含策略训练接入代码。先在 `DEXJOCO_CODEC_DIR`（默认 `$DEXJOCO_TRAIN_WORKSPACE/models/dexlatent`）中提供**单独训练后冻结的编码器**：`selected.pt` 和匹配的 `frozen_seal.json`。编码器和策略权重不在此仓库发布。历史编码器哈希见 [model_sources.json](provenance/model_sources.json)；更换编码器属于新的实验。

```bash
python training/run.py beingh prepare_dexlatent
python training/run.py beingh train --representation dexlatent --name dexlatent
```

在策略环境的独立进程运行 `python training/run.py beingh serve_codec`，再按照上面的方式启动 `--representation dexlatent` 策略服务和评测。编码器代理让 PyTorch 与参考物理进程分离。使用自行拟合的编码器时，在评测环境设置 `DEXJOCO_CODEC_SHA256` 为其封存的权重哈希。
