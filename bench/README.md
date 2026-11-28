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

## 6. 用公开点云数据（跳过重建与标定）

`bench/from_sfm_clouds.py` 把**已经配准好、带地理参考的稠密点云**打包成流水线认的每期 `.npz`，这样没有原始照片、没有 ArUco 板也能把整套分析跑通。

公开数据里最对口的是 TU Dresden 的跨尺度数据集（[OPARA-1038](https://doi.org/10.25532/OPARA-1038)，CC BY 4.0，对应 [ESSD 18, 1275–1286](https://essd.copernicus.org/articles/18/1275/2026/)）：plot scale 里有人工降雨期间的原始影像、GCP 坐标、**泥沙输移时间序列**，以及处理好的稠密点云与 M3C2 变化检测结果。全库 3.86 TB，先用样例包 `00_B_sample_plot.7z`（3.08 GB）。

```bash
# 每期一个子文件夹（或用 --flat --pattern "*.ply"）
python bench/from_sfm_clouds.py --epochs <数据目录> --out bench/runs/field \
  --times 0,0.5,1,1.5 --cell 0.005 --voxel 0.002 --run
```

它做的事：以**首期点云包围盒的四个角**作为恒等锚点，同时写进 `layout.json` 和每期的 `markers`，于是 Umeyama 解出单位变换、ROI 自动等于整个测区。因此它验证的是**分析链**（坡面坐标系、DEM、稳定区配准、变化检测、冲沟/坍塌、报告），**不验证 VGGT 与标志板标定**——这两块仍然只能靠自己的照片。

注意：

- 各期点云必须**在同一个坐标系里**（地理参考或已配准），否则恒等锚点会把错位当形变；
- 支持 `.ply` / `.txt` / `.xyz` / `.csv` / `.asc`；`.las`、`.laz`、`.e57` 需要先导出成 `.ply`（CloudCompare 或 laspy/pye57），脚本会直接提示；
- `--cell` 建议按点密度调，野外小区用 0.01 更稳；`--z-gate`、`--plane-gate` 在坡面粗糙时可放大；
- 自测：拿一份 4 期点云跑一遍，结果应与原始流程一致（本项目实测 2.673 L / 25.9 mm / 3 冲沟 / 1 坍塌）。

### 7.1 下载样例包

TU Dresden 的服务器**把每个连接限速在约 16 KB/s**，单线程下 3.08 GB 要 50 小时；带宽随连接数线性叠加，所以用并行分段下载：

```bash
python bench/fetch_sample.py --out data/opara/00_B_sample_plot.7z --parts 24   # 约 370 KB/s，2.5 小时
```

每个分片写在 `.partNN`，中断后重跑同一条命令即续传；全部完成后自动合并并校验总大小。第三方镜像没有，`00_B_sample_plot` 已是最小可用包（完整 `III_plot.7z` 是 1.06 TB）。

### 7.2 包内结构（据随包 `Data-description-template.pdf`）

```
III_plot/<降雨试验日期>/
  III_plot_0_raw/          GCPs(.txt,.jpg) · Protocol_fieldwork(.csv，含 discharge/sediment 时间序列) · SLR(.jpg 原始影像)
  III_plot_1_processed/    Camera_calibration(.xml) · SfM_timelapse(.ply 稠密点云, .txt 精度图与 M3C2 变化检测)
```

只需要解压点云和元数据，`.jpg` 原始影像与本流程无关（要走 VGGT 时才需要）。`bsdtar` 读 7z 无需装 7-Zip：

```bash
tar -tf data/opara/00_B_sample_plot.7z | grep -i "\.ply$"        # 先看有哪些点云
tar -xf data/opara/00_B_sample_plot.7z -C data/opara/plot "*.ply" "*.csv" "*.txt"
```

解压出的目录一般一期一个子文件夹，时间从文件名里的日期时间推，喂给 `from_sfm_clouds.py --flat` 或直接按子文件夹模式处理。

### 7.3 第一次真实野外数据的结果（2021-07-21 第一场降雨，7 帧）

真值来自他们自己的集沙槽：`time.series.csv` 逐分钟 runoff × sediment 浓度积分 = 8468 g 泥沙，
按容重 1.50 g/cm³ 换算 **5.65 L**（按 1.38 为 6.14 L）。

| 设置 | ROI | 覆盖率 | 冲刷体积 | 与真值 | 冲沟 | 坍塌 |
|---|---|---|---|---|---|---|
| 边界留 3 cm | 1.35 × 3.03 m | 83% | 6.80 L | +20% | 4 | 29 |
| 边界留 10 cm | 1.19 × 2.87 m | 89% | **5.50 L** | **−2.6%** | 3 | 14 |

读法：

- **体积对得上**，但结果对「边界留多宽」敏感（5.5–6.8 L 夹住真值）——土框边缘的 DEM 本来就不可靠，
  这个敏感性要在报告里如实写出来，不要只报碰巧最准的那一档；
- **真实冲沟找到了**：检出两条 51 cm / 94 cm 的冲沟，位置与变化图上的红色侵蚀带一致；
- **坍塌误检仍多**（14 处集中在土框右边缘）——现有判据只看「紧凑连通域 + 深度」，缺一条「离 ROI 边界至少 N cm」的约束；
- **帧时间未知**：`dense_4…dense_10` 只有帧号，`time.series.csv` 是分钟级，两者没有对应关系，
  所以本次按帧序当时间轴，报告里的速率列没有物理意义，体积与深度不受影响。
