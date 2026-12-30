# B-ORDER-KIT-01: 双臂按工单双件组套

双 ARX5：短传送带从上游导流罩送出一个两格敞口小盒；盒体完全进入工位视野并稳定保持后，工位中央显示屏（类比 `W-U14`）亮起当前工单，左臂从备件区选择对应接口形状（`TRIANGLE` / `SQUARE` / `CIRCLE`）的法兰接头放入上游格，右臂并行选择对应规格（`SMALL WASHER` / `LARGE WASHER`）的垫圈，在移动窗口内放入下游格；最后双臂松手。

## 场景与随机化

- 每个 episode 按 seed 在 6 种工单组合 `(tri | sq | cir) × (S | L)` 中抽样，通过 `asset_choices` 加载对应两格盒资产 `box_{tri,sq,cir}_{s,l}`（纯蓝色双格敞口盒，仅保留中心实体隔板，无盒侧/盒沿贴牌与 `"L"` 字符）。
- 工位中央操作台 `[-0.23, 0.0, 0.80]` 放置复用自 `W-U14` 风格的工单显示屏 `order_screen`（基于 `order_laptop` 资产，7 页 UV 图集 `orders.png`：第 0 页为 `STANDBY` 待机页，揭示后切换至对应工单页，直观展示目标法兰接头与垫圈图卡及 `LEFT SLOT / RIGHT SLOT` 槽位说明）。
- 后方操作台左区随机排列三种法兰接头（`conn_tri` 翠绿、`conn_sq` 绯红、`conn_cir` 琥珀，上端统一 30 mm 圆柱抓握凸台），右区随机排列两种贯通圆环垫圈（`washer_s` 蓝、`washer_l` 橙），叠加 `±6 mm` 平面抖动与 `105 mm` 最小中心距检查；全部槽位排布在标准相机视角下完全无遮挡。
- 输送工位复用共享仓库输送带完整场景，皮带物理表面速度 **0.048 m/s（48 mm/s）**。两格盒从 `y = -0.56 m`（`y ∈ [-0.94, -0.42] m` 镂空 U 型导流罩内）快速入场，盒中心达 `reveal_y_m = -0.38 m` 并保持 `0.10 s` 后工单揭示（约 `4.0 s`），导流罩顶部指示灯由琥珀色切为翠绿色，同时 `order_screen` 由 `STANDBY` 切为当前工单。可操作区间 `[-0.62, 0.42] m`，总时间窗口 `25.0 s`，要求真实位移 `>= 0.25 m` 且持续受带面支撑。
- 主相机采用与基准绝大多数任务一致的标准仓库视角：`position_m = [1.14, 0.0, 1.96]`，看向 `[-0.12, 0.0, 1.00]`，垂直视场 `44.0°`；左腕 `link6` 配置固定手眼相机。双臂在揭示后同步取件并采用单弧无停顿搬运（`lift_after_grasp: false` + 100 Hz 速度前馈），左臂在左工位投入上游格后以关节目标顺滑归位，右臂在 `washer_ready_y_m = -0.22 m` 处无缝衔接长弧平滑滑行至下游格投放并归位（全程零悬停等待、零二次追赶跳步，约 `13.6 s` 完成）。

## 原资产与局部适配

- **工位**：直接复用 `assets/dual_arm_v1/external_assets/kit_conveyor/v3/workcell`（相对 USD 引用 `assets/scenes/warehouse/conveyor/asset.usd`）。
- **两格盒**：`assets/dual_arm_v1/external_assets/order_kit/v3/boxes/box_*` 通过相对 USD 引用共享 `toolbox/variants/blue_steel_rolled_hinges/v5`，仅局部增加 6 mm 实体中心隔板。
- **工单显示屏**：`assets/dual_arm_v1/external_assets/order_kit/v3/order_screen` 通过相对 USD 引用共享 `order_laptop`（`artvip_samples/v1 -> artvip_s4/v1`），类比 `W-U14` 使用单面片 UV 图集 `order_page` 实时切换待机页与 6 套工单页。
- **垫圈**：直接复用 `assets/dual_arm_v1/external_assets/kit_parts/v3/washer_{s,l}`（32 段贯通凸环碰撞）。
- **法兰接头与导流罩**：由 `scripts/build_assets/author_order_kit.py` 生成在 `assets/dual_arm_v1/external_assets/order_kit/v3/`，接头由底法兰与上抓握柱两个 `convexHull` 碰撞体组成；导流罩顶部 `status_lamp` 绑定显式 `UsdPreviewSurface` 材质。

## 成功与失败

- 工单揭示前任意备件位移超过 `25 mm` 立即判 `spare_taken_before_reveal`；`state_fields()` 始终屏蔽真实工单键值，揭示前显示屏仅展示 `STANDBY`。
- 按接头与垫圈全部真实碰撞顶点检查分格容纳：目标接头全在左格（上游格 `x_local ∈ [0.003, 0.125] m`），目标垫圈全在右格（下游格 `x_local ∈ [-0.125, -0.003] m`）。
- 非工单件入盒、放反格位、零件跌落、盒离带面、超窗或超时均判失败；双件各在正确格、相对盒体速度 `<= 0.05 m/s`、全实体零夹指接触保持 `0.50 s` 后判 `order_kit_completed`。

## 运行与验证

```bash
python -m pytest -q tests/unit/test_b_order_kit.py
python -m ruabench run --task B-ORDER-KIT-01 --check-config
python -m ruabench run --task B-ORDER-KIT-01 --expert --mode offline --camera --seed 0 --output outputs/order-kit-seed0
```

## 重建局部资产

需先拥有 `kit_conveyor/v3` 与 `kit_parts/v3`（见 `B-KIT-COMPLETE-01/README.md`），再在仓库根目录执行：

```bash
python -m scripts.build_assets.author_order_kit assets/dual_arm_v1/external_assets/order_kit/v3
```
