# RUABench · FR3 + Wave01

八任务混训与评测代码审核稿。训练数据使用 RUABench-DexHand clean 的 864 条轨迹，清单在 `ruabench_cuda/multitask/episodes.json`。输入为外部与右腕 RGB、29 维实测关节角和指令。两模型均预测 25 步绝对关节目标，每次执行 8 步，控制频率 20 Hz。

| 模型 | 训练入口 | 送评步数 | 推理适配器 |
|---|---|---:|---|
| π0.5 | ruabench_cuda/train.py | 12,000 | ruabench_cuda/infer.py |
| GR00T N1.7 | gr00t_book/stop_after.py 调用原生 launch_finetune | 42,000 | gr00t_book/infer.py |

## 训练

以下是原实验的主要参数。两个实验均为四节点各八卡、全量微调、全局 batch 512、峰值学习率 1e-4。平台申请资源、SSH 保活、自动关机、上传流程均已省略。权重、分词器、仿真资产和训练数据需单独提供。

### π0.5

从 OpenPI pi05_base 转换的 RLinf 权重开始。将 DexJoCo-X 和 RLinf 的源码放在项目根目录下对应名称的子目录中。源码版本如下。

- dexjoco-x/DexJoCo-X-public，目录 DexJoCo-X，47f2c990cd06a9e45743121b5c4dd86e5f9ff0b2
- RLinf/RLinf，目录 RLinf，e1d1bac185fc8d2718c25df9ae8a9089893c46c2

`validation/base/` 放置 pi05_base_rlinf.safetensors 和 paligemma_tokenizer.model。weights.sha256 记录转换后基座的摘要。使用已安装依赖的 CUDA Python 设置 DEX_PYTHON。从项目根目录准备数据。

```bash
source ruabench_cuda/env.sh
export RUA_JOINT_CACHE="$WS/assets/cache/dex-sft/all-eight-clean"
"$DEX_PYTHON" -m ruabench_cuda.prepare --raw "$WS/assets/datasets/RUABench-Dexhand-clean/dataset" \
  --manifest ruabench_cuda/multitask/episodes.json --out "$RUA_JOINT_CACHE"
```

每台节点设置 NODE_RANK、MASTER_ADDR、MASTER_PORT、RDZV_ID 和相同的 RUN_NAME、共享 OUTPUT_ROOT。训练日程 14,000 步，1,500 步开始保存，随后每 500 步一次。历史运行在 1,500 步切换训练进程，当前 train.py 与所选 12,000 步 checkpoint 记录的 trainer_sha256 一致。以下为训练参数示例。

```bash
export EXPECTED_GPUS=32 NNODES=4 MICROBATCH=16 TRAIN_STEPS=14000
export DATA_CACHE="$RUA_JOINT_CACHE" EXPECT_TASKS_FILE="$PWD/ruabench_cuda/multitask/tasks.json"
bash ruabench_cuda/launch.sh --global-batch 512 --peak-lr 1e-4 --save-from 1500 --save-every 500 \
  --probe-masked-view --rotate-optimizer
```

### GR00T N1.7

使用 NVIDIA Isaac-GR00T 的 708617f5716c63fc0a327391492ea2b91977ae90 版本及其 Python 环境。基座为 GR00T-N1.7-3B。先按上一节生成关节缓存，再设置 WS、RUA_JOINT_CACHE、RUA_TASK=all-eight 和 RUA_LEROBOT_OUT。运行 `python gr00t_book/prepare.py` 创建 LeRobot 数据目录。按上游流程生成统计量，使用 `python gr00t_book/check_adapter.py` 检查数据。wave01_config.py 定义相机和动作分组。

训练调度上限 42,200 步，实际在 42,000 步停止。早段从 1,500 到 8,500 每 500 步保存，后段从 10,000 到 42,000 每 2,000 步保存。下例展示训练参数，未还原中途节点切换及恢复流程。

```bash
export PYTHONPATH="$PWD/gr00t_book:$PWD/Isaac-GR00T:${PYTHONPATH:-}"
python -m torch.distributed.run --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" gr00t_book/stop_after.py \
  --stop-after 42000 --save-from 1500 --full-state-every 4000 \
  --base-model-path "$GROOT_BASE" --dataset-path "$RUA_LEROBOT_OUT" --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path "$PWD/gr00t_book/wave01_config.py" --num-gpus 32 --global-batch-size 512 \
  --gradient-accumulation-steps 1 --max-steps 42200 --learning-rate 1e-4 --warmup-ratio 0.05 \
  --weight-decay 1e-5 --no-use-percentiles --dataloader-num-workers 4 --tune-llm --tune-visual \
  --tune-projector --tune-diffusion-model --save-steps 500 --save-total-limit 0 \
  --no-resume-from-checkpoint --output-dir "$OUTPUT_ROOT/$RUN_NAME"
```

## 评测

见 [评测说明](evaluation/README.md)。模型服务读取独立发布的 checkpoint 包内 SDK 和推理文件。此处代码供审核，未重新训练或重跑完整仿真。
