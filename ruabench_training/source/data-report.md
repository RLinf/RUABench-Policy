# GR00T N1.7 混合训练集转换结果

/path/to/ruabench-gr00t-n17-v21-mixed

33 个任务，3,960 个回合，7,920 个视频，11,782,042 张解码图像，视频共 41.37 GiB。
全局统计覆盖 5,891,021 行状态与动作、5,831,621 个 16 步窗口。官方处理器抽查 99 个任务／场景组合，最大动作还原误差 2.38377407e-09。
采用 float64 修正的统计字段见 stat-audit.json。

| 任务 | 回合 | 双视角观测数 | 转换耗时（分） | 状态 |
|---|---:|---:|---:|---|
| BALL-REFLECT-01 | 120 | 142668 | 16.7 | Completed |
| BASKET-RECOVER-01 | 120 | 75755 | 7.8 | Completed |
| BOOK-EXTRACT-01 | 120 | 273528 | 25.0 | Completed |
| C-TR-01 | 120 | 72033 | 8.9 | Completed |
| C-TR-02 | 120 | 198474 | 24.4 | Completed |
| CARTON-SHIP-01 | 120 | 268782 | 28.2 | Completed |
| COLD-RETRIEVE-01 | 120 | 196833 | 26.6 | Completed |
| CUP-SEARCH-01 | 120 | 96099 | 13.0 | Completed |
| D-LEAK-02 | 120 | 93907 | 13.0 | Completed |
| D-ROLL-02 | 120 | 179565 | 21.4 | Completed |
| F-DEV-01 | 120 | 127418 | 15.3 | Completed |
| L-CARBONATE-01 | 120 | 113400 | 13.3 | Completed |
| L-DISTILL-01 | 120 | 240584 | 23.8 | Completed |
| L-EXTRACT-01 | 120 | 160319 | 16.7 | Completed |
| L-TITRATE-01 | 120 | 174427 | 17.3 | Completed |
| LID-PROP-01 | 120 | 246605 | 24.1 | Completed |
| PANCAKE-FLIP-01 | 120 | 155729 | 18.0 | Completed |
| R-ELECTRORECOVERY-01 | 120 | 228261 | 21.7 | Completed |
| R-FOAM-01 | 120 | 288000 | 26.8 | Completed |
| R-IRON-OXYGEN-01 | 120 | 284180 | 25.9 | Completed |
| R-PICKLE-01 | 120 | 128430 | 15.4 | Completed |
| TRACK-CLEAR-01 | 120 | 250663 | 22.9 | Completed |
| W-U01 | 120 | 183266 | 27.2 | Completed |
| W-U02 | 120 | 252716 | 27.3 | Completed |
| W-U03 | 120 | 144282 | 18.8 | Completed |
| W-U07 | 120 | 35569 | 3.7 | Completed |
| W-U08 | 120 | 160614 | 16.6 | Completed |
| W-U12 | 120 | 78143 | 8.5 | Completed |
| W-U14 | 120 | 116772 | 15.7 | Completed |
| W-U15 | 120 | 434731 | 44.7 | Completed |
| W-U17 | 120 | 222675 | 27.2 | Completed |
| WIND-SHIELD-01 | 120 | 100920 | 11.4 | Completed |
| WORD-ASSEMBLY-01 | 120 | 165673 | 19.3 | Completed |

## 全局统计精度与训练输入核验（2026-11-20）

本次对 5,891,021 行状态和绝对动作、5,831,621 个完整动作窗口复算。官方原始结果保存在本目录的 official-original-stats.json 和 official-original-relative_stats.json，独立结果见 reference-stats.json，逐字段差异见 stat-audit.json。

正式目录 meta/stats.json 仅替换 observation.state 和 action 的 mean、std；meta/relative_stats.json 仅替换 arm 的 mean、std。复算使用 float64 累加。状态、绝对动作逐维均值的最大差值分别为 0.040665、0.041301 rad。min、max、q01、q99 与独立结果一致。此次修正不会改变指定 min/max 配置下同一输入的归一化结果。没有运行训练效果 A/B 对照。

训练使用 NEW_EMBODIMENT 与 franka_relative.py。输入为当前双相机 RGB、语言、7 维实测关节角和 1 维实测夹爪开度。每个 16 步动作窗口以起点实测关节角为参考，前 7 维训练相对目标，末维训练绝对夹爪开度。全局统计按同一混合训练集计算。正式训练入口应指定本报告顶部的混合目录、--no-use-percentiles、对应 Franka 配置，确认处理器实际加载混合统计。旧 MVP 的 launch.sh 仍指向两回合数据；其中统计生成命令也不应直接覆盖已复核的正式统计。

现有 MVP checkpoint 的 config.json 中 use_percentiles=true，而 processor_config.json 及本次实际加载处理器均为 false。只读模型配置不能确认数据预处理。正式训练启动后应再次核对生效的处理器和保存的 checkpoint。

官方处理器先前覆盖 99 组任务／场景并检查语言、图像、动作窗口与还原，最大数值往返误差 2.384e-9。本次用同一处理器注入正式全局统计并切到训练模式，取 33 个任务各一个回合的最后一个完整窗口。每个样本动作掩码形状 [40,132]，仅前 16 行、前 8 列为 1，共 128 项，填充目标和掩码均为零。按实际打包的 float32 目标解码，最大往返误差 1.810e-7。两个真实样本通过官方图像、文本与低维输入的组批，掩码形状 [2,40,132]。脚本 check_training_mask.py，结果 training-mask-audit.json。官方动作损失按该掩码计算并除以有效元素数。模型和处理器的 strict_action_padding_mask 都为 false，此项另控制模型内部对填充区域的处理。官方训练分片按完整动作窗口采样。

本次覆盖数据、处理器、组批及损失代码核查。此前 10 步微调限于 W-U01 两回合；本报告没有验证正式混合数据上的优化器更新或闭环表现。

## 正式训练的基础模型入口

直接使用本地 `/path/to/GR00T-N1.7-3B` 模型目录。两个权重分片与官方 373d34e2 快照分别为同一文件。项目入口单独保存 processor_config.json，并将 use_percentiles 设为 false，官方缓存仍为 true。以此入口加载 NEW_EMBODIMENT、franka_relative.py 和混合数据统计后，正式数据回合 0 首个完整窗口有 128 个有效动作元素，实际训练张量还原的最大绝对误差为 8.45e-8。此次核验覆盖处理器与单个窗口，未启动多机训练。
