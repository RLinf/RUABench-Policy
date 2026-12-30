# B-KIT-COMPLETE-01: 开盒检查并补齐缺件

双 ARX5：根据工位显示屏（类比 `W-U14`）所示的所需匹配组套，左臂通过箱盖顶部居中标准把手打开并扶住移动工具箱盖，右臂在揭盖后选择同规格、另一种类的缺件，在传送带移动窗口内放入盒内并撤离，最后左臂合上箱盖并双臂干净松手。

## 场景与随机化

- **显示屏**：桌面左侧 `[-0.22, -0.52, 0.80]` 放置 `W-U14` 同款工单显示屏（`assets/dual_arm_v1/external_assets/kit_screen/v1`），按当前 episode 抽样规格通过 UV 图集动态展示所需完整匹配件（`L` 显示黄色螺丝 + 黄色螺母/垫圈，`S` 显示蓝色螺丝 + 蓝色螺母/垫圈）。
- **箱体与标准顶把手**：使用共享蓝色钢制工具箱与箱盖（`assets/dual_arm_v1/external_assets/kit_box/v2/lid`，移除多余侧抓环，保留与 `LID-PROP-01` 一致的单居中顶部 U 型把手，仅适配铰链阻尼与质量）。
- **盒内预置与备件**：盒内初始预置一件 `S/L` 螺钉或垫圈；后方桌面提供四种备件（`S` 为蓝色，`L` 为黄色/橙色）。每个 seed 随机选择盒内物件并打乱四个备件摆位。
- **动态传送带与标准相机视角**：使用完整共享仓库输送工位，启用动态盒体与父体铰链（`hinge_parent: box`），带速 `0.038 m/s`，箱体从 `y = -0.36 m` 入场，可操作区间 `[-0.42, 0.36] m`，时间窗口 `21.0 s`。主相机采用居中抬高俯角视角（`position_m: [1.28, 0.0, 1.80]`，`target_m: [-0.12, 0.0, 0.97]`，`vertical_fov_degrees: 44.0`），兼顾盒内配件、后方备件与工位显示屏的无遮挡可见性。

## 成功与失败

- 盖角至少 `1.05 rad` 连续保持 `0.2 s` 才揭示；揭盖前触碰或推动备件判 `spare_taken_before_reveal`。
- 右臂持件期间左臂必须保持开盖与双指接触；箱体脱离带面支撑判 `box_left_conveyor`。
- 盒内原件与补件必须构成同规格一螺钉一垫圈（按全部真实碰撞顶点检查容纳），速度 `<= 0.05 m/s`，**且箱盖重新合拢（`|lid_angle_rad| <= 0.08 rad`）**，箱盖与全部零件无夹指接触，保持 `0.5 s` 后判 `kit_completed`。
- 错件放盒、零件掉落、原件移出、未合盖、超时或越过出口均不判成功（或直接判失败）。

## 运行与验证

```bash
python -m pytest -q tests/unit/test_b_kit_complete.py tests/unit/test_arm_expert.py
python -m ruabench run --task B-KIT-COMPLETE-01 --check-config
python -m ruabench run --task B-KIT-COMPLETE-01 --expert --camera --seed 0 --output outputs/kit09-s0
```

## 重建局部资产

```bash
python -m scripts.build_assets.author_kit_parts assets/dual_arm_v1/external_assets/kit_parts/v1
python -m scripts.build_assets.author_kit_box assets/dual_arm_v1/external_assets/kit_box/v2
python -m scripts.build_assets.author_kit_screen assets/dual_arm_v1/external_assets/kit_screen/v1
python -m scripts.build_assets.author_kit_conveyor assets/dual_arm_v1/external_assets/kit_conveyor/v1
python -m scripts.build_assets.author_kit_collisions assets/dual_arm_v1/external_assets/kit_parts/v1 assets/dual_arm_v1/external_assets/kit_parts/v3
python -m scripts.build_assets.author_kit_workcell --gpu 1
```
