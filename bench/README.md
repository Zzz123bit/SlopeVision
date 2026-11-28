# 精度基准（benchmark）

把同一次拍摄分别交给不同的重建后端，用**与重建无关的真值**打分，输出一张可以直接放进申报书 / 论文的表和几张图。

脚本只有 `benchmark.py` 一个，它复用 `slopevision.pipeline`，不重复实现任何分析逻辑 —— 你测到的就是系统实际会输出的数字。

## 1. 先跑基线（不需要照片、不需要 GPU）

```bash
python bench/benchmark.py --synth --out bench/runs/synth
```

合成数据走完整条分析链，但没有 VGGT / COLMAP 参与，所以它衡量的是**分析链自身**的误差：

- 体积被低估约 15% —— 阈值 + 形态学开运算会吃掉浅层侵蚀；
- 深度在沟槽中心被压浅约 15% —— 5 mm 栅格再加平滑，窄沟会被抹平；
- 三条解析冲沟全部检出，坍塌也检出，但质心会偏。

这条基线很有用：答辩被问「误差从哪来」时，可以把**重建误差**和**分析误差**分开讲，而不是笼统说「有误差」。

## 2. 跑真实数据

```bash
python bench/benchmark.py \
  --session data/s1 \
  --layout data/s1/layout.json \
  --truth bench/truth/s1.json \
  --backends vggt,colmap \
  --out bench/runs/s1
```

- `--session`：一期一个子文件夹（`T0_0h/`、`T1_0.5h/` …），文件夹名末尾的数字就是小时数；
- `--backends`：`vggt`（GPU）、`colmap`（纯 CPU）、`omega`（门控权重）；
- `--max-images` / `--conf-pct`：透传给 VGGT，默认 6 张 / 不过滤置信度；
- `--reuse`：复用已跑过的 `results.json`，只重新打分，改真值文件时不用重跑重建。

## 3. 真值文件怎么写

现场用 `docs/试验记录简表.xlsx` 记录（一页 A4，一行一个时相：拍摄 + 集沙槽称重 + 6 个测点 + 冲沟/坍塌汇总，体积自动算）；
需要逐点、逐条特征的明细时再用 `docs/试验记录表.xlsx`（8 张明细表）。回来照下面的格式抄成 JSON 即可 ——
表里的字段和 `truth.json` 是一一对应的。

照 `bench/truth/` 下的示例。**坐标单位是米，从标定板原点量起**（和 `layout.json` 同一个坐标系），不是从报告图上的 0 点量起 —— 流水线会把坡面旋转到拟合平面上、并把 ROI 角点平移到原点，脚本会用 `dems.npz` 里保存的变换自动换算。若你手头只有报告图上的读数，把 `coord_mode` 写成 `"roi"` 即可。

```json
{
  "session": "s1",
  "baseline": "T0_0h",
  "coord_mode": "board",
  "volume": [
    {"epoch": "T1_0.5h", "erosion_L": 1.23,
     "method": "集沙槽：烘干 1650 g，干密度 1.35 g/cm³"}
  ],
  "depth_points": [
    {"epoch": "T1_0.5h", "x": 0.35, "y": 0.61, "depth_mm": -18.0, "note": "钢直尺 + 基准横尺"}
  ],
  "gullies":   [{"epoch": "T1_0.5h", "count": 1, "length_m": 0.42}],
  "collapses": [{"epoch": "T1_0.5h", "x": 0.55, "y": 0.60, "depth_mm": -20.0, "tol_m": 0.10}]
}
```

几个约定：

- `depth_mm` **负值表示下沉（侵蚀）**，正值表示堆积；
- `gullies` 里 `count` 用于计数比对；`length_m` 可以省略，省了就不算长度误差，不会瞎猜；
- `collapses` 的 `tol_m` 是命中容差，默认 0.10 m（斑块质心会随 3 mm 边界的伸缩而漂移）；
- **任何真值缺失的指标都会显示 `—`，不会被悄悄跳过当成绩。**

### 真值从哪来（对应 `docs/数据采集规范.md`）

| 指标 | 独立真值来源 |
|---|---|
| 冲刷体积 | 坡脚集沙槽收全部泥沙 → 烘干称重 → 除以干密度得体积。**这是最硬的独立检验** |
| 单点深度 | 钢直尺 + 横跨土箱的基准横尺，同一个点每期测一次 |
| 体积量程检验 | 挖一个已知体积的标定坑（100 mL 左右），看系统报多少 |
| 冲沟长度 / 宽度 | 卷尺量沟口两端与最宽处 |
| 坍塌 | 位置（板坐标）+ 最深点 |

## 4. 输出

```
bench/runs/<name>/
  table.md           # 四张表：体积 / 深度 / 特征检出 / 总览，直接贴进申报书
  accuracy.xlsx      # 同样内容的 Excel，方便排版
  metrics.csv        # 长表，画图或二次统计用
  benchmark.json     # 全部中间量 + 真值原文
  fig_volume.png     # 实测 vs 真值（按后端分组）
  fig_depth.png      # 测点散点 + 1:1 线 + 每后端 RMSE
  fig_summary.png    # 体积误差 / 深度 RMSE 对比
```

每张图都是 160 dpi 的 PNG，可直接进 PPT 或报告；`table.md` 里的数字带真值来源，答辩被问到能立刻指回去。

## 5. 已知口径

- 体积真值只应积分**分析范围内**（标志点围成的 ROI）的部分，否则会被多算 —— `bench/truth/rendered_close.json` 就是按 ROI 积分的；
- 合成基线里 `make_epoch` 自带 1.5 mm 点噪声、3 mm 重采样，所以那条基线是分析误差的**下限**，不是零；
- `--synth` 不覆盖重建误差；真实数据上 VGGT 与 COLMAP 的差距，才是这个基准最想显出来的东西。
