# FR3 + Wave01 评测

两个模型共用 `engine/policy/common/wave01.py`。服务端入口在 `engine/policy/vla/{pi05,gr00t}_wave01/server.py`。official_pi05.py 和 official_gr00t.py 提供当时使用的 FR3 注册。screening-plan.json 保存原始布局计划。模型依赖版本见 pi05-requirements.txt 和 gr00t-runtime.json。

## 版本

- engine 保存 RUABench 8927d97b32a6d8da91f14510e27634397fbe526c 的 ruabench 和 policy 源码。保留原 LICENSE 和第三方说明。
- π0.5 部分回合使用 76349b018ef443961015c29d1eec3af77969e193。对应差异见 patches/pi20.patch。GR00T 后期补测的本地差异见 patches/gr00t-retest.patch。两份补丁分别基于原始 engine。逐回合判分频率、触觉、实际布局和补测配置以日志为准。
- 原始布局快照修订为 60e21e8c3d995658d6c4d8ba5c0d496549ad1b45，资产快照修订为 051114abadf82657950490d5918451a203711fc0（公开归档于 RLinf/RUABench）。仿真使用 Isaac Sim 5.1，物理 200 Hz、相机和策略控制 20 Hz。
- 送评包分别为 pi05-eight-task-clean-1796725015-step-012000 和 gr00t-n17-all-eight-clean-32gpu-s42-1796727684-step-042000。CKPT 指向完整发布目录，包括模型文件、配置及相应的推理依赖。训练代码和模型服务运行在各自的依赖环境。

## 单回合命令

从本目录进入 engine。两个终端分别使用模型和仿真环境。先在两端设置相同的 FAMILY、CKPT、PORT，模型服务和仿真使用分开的 GPU。示例使用 GR00T，π0.5 对应 FAMILY=pi05。

```bash
cd engine
export PYTHONPATH="$PWD:$PWD/.." FAMILY=gr00t PORT=22886
export NO_PROXY=127.0.0.1,localhost
```

第一终端启动模型。

```bash
CUDA_VISIBLE_DEVICES="$MODEL_GPU" "$MODEL_PYTHON" -m "policy.vla.${FAMILY}_wave01.server" \
  --checkpoint "$CKPT" --port "$PORT"
```

第二终端运行原版 Offline 单局。LAYOUTS 指向布局数据根目录，ASSETS 指向资产目录 assets，OUT 为新建结果目录。正式保存版本回执时须在有 Git 版本信息的工作树中执行并保留所用补丁。

```bash
"$ISAAC_PYTHON" -m ruabench eval --spec "official_$FAMILY" --suite "$LAYOUTS" \
  --embodiment fr3_sharpa --speeds offline --checkpoint "$(basename "$CKPT")" \
  --asset-root "$ASSETS" --env-python "$ISAAC_PYTHON" --output "$OUT" \
  --robot-config "$PWD/ruabench/configs/robots/fr3/sharpa.yaml" --tactile-feedback \
  --gpu "$SIM_GPU" --tasks BOOK-EXTRACT-01 --scene laboratory --layout-index 0 \
  --endpoint "http://127.0.0.1:$PORT" --cpu-threads 3 --startup-timeout-s 900 --run
```

smoke.py 用模拟回包检查两个模型的本机 HTTP 接口、输入和动作形状。从 engine 运行 `python ../smoke.py`，需沿用上方 PYTHONPATH 和 NO_PROXY。
