# 坡镜智安 SlopeVision

**用手机记录雨前雨后的坡面，重建三维形状，估算冲刷深度和体积。** 坡镜智安面向水土保持试验和小范围边坡复测。采集可以沿用普通手机，重建和量测在电脑上完成。

[打开实拍三维模型](https://zzz123bit.github.io/SlopeVision/demo-recon3d.html) · [查看冲刷报告](https://zzz123bit.github.io/SlopeVision/demo-photos.html) · [用自己的手机照片](#处理自己的照片) · [本地运行](#本地运行) · [验证进展](#验证进展)

| 想了解什么 | 需要准备什么 | 结果怎么看 |
| --- | --- | --- |
| **沟槽在哪里** | 从不同位置拍摄同一片坡面，建议 8–12 张，相邻画面重叠约 70% | 用 **VGGT-1B** 预览纹理网格和点云。单期无标定模型只反映相对形状。 |
| **冲走多少土** | 拍摄前固定标志、测定坐标，在冲刷前后按同一范围复拍，保留稳定区 | 用 **COLMAP + SGBM** 重建并对齐两期坡面。分别累计下切和抬升体积，相减得到净流失量。 |
| **结果能否复核** | 保留原图、标志布局和分析范围 | 在报告中对照高程变化图、标定残差、共同覆盖率和噪声阈值。 |

[![Cryolab Ex61 实拍土槽三维点云和两期冲淤图](docs/images/demo-photos.png)](https://zzz123bit.github.io/SlopeVision/demo-photos.html)

**实拍案例**　Cryolab 土槽在约 33 分钟内拍摄了两期照片，每期 23 张。矩形选区内估计冲刷 **299.9 cm³**，堆积 **40.0 cm³**，净流失 **259.9 cm³**。照片来自 Canon EOS 600D。文献中的 356 cm³ 覆盖全坡，不能与选区直接计算偏差。[查看原始统计](examples/real_soilbox_cryolab/cryolab_summary.json)

## 四项量测结果

| 验证数据 | 指标 | 结果 | 含义 |
| --- | --- | ---: | --- |
| [渲染土箱](docs/images/colmap-upgrade.png) | 两期共同覆盖率 | **100%** | 两期都能在整个分析区得到有效高程。 |
| 同一渲染土箱 | 冲刷体积相对偏差 | **−5.6%** | 真值 147.7 cm³，估计 139.4 cm³，低估约 8.3 cm³。 |
| 同一渲染土箱 | 18 点深度均方根误差 | **1.63 mm** | 比较 18 个位置的重建高程变化与已知真值。 |
| [USDA 降雨试验](examples/real_erosion_walnut/walnut_6runs_summary.json) | 净流失体积与出口集沙质量的相关系数 | **r = 0.967** | 6 组试验的 22 对累计观测，分别来自激光扫描和称重。 |

前三项来自 COLMAP + SGBM 对每期 6 张渲染图的归档测试。最后一项反映两种累计量的变化趋势。**手机实拍的现场量测精度仍待独立验证**，计划使用已知体积的标定坑检验不同机型和操作人员的复测误差。

## 在线演示

[打开演示主页](https://zzz123bit.github.io/SlopeVision/) 查看预先生成的场景与报告。土槽样例采用 Canon 相机照片，手机实拍的测量精度仍待独立验证。

| 页内位置 | 数据来源 | 可以看到什么 |
| --- | --- | --- |
| **[多视图 3D 浏览器](https://zzz123bit.github.io/SlopeVision/demo-recon3d.html)** | [Cryolab Ex61](https://doi.org/10.5281/zenodo.13364645) 土槽（Canon EOS 600D，CC BY 4.0）、[Wietrznia 岩坡](https://github.com/merkato/odm_wietrznia)（15 张 DJI 航片，MIT）和 [USDA 降雨土箱](https://doi.org/10.5281/zenodo.11478054)（激光高程，CC BY 4.0） | 首个场景用 12 张实拍照片和 VGGT-1B 重建土槽。旋转查看纹理网格，切到点云检查覆盖，点击缩略图回到拍摄机位。第二个场景展示 COLMAP 两期冲淤差值 ΔZ。另有两种后端的航拍岩坡和 USDA 降雨冲刷场景。 |
| **[真实土槽量测报告](https://zzz123bit.github.io/SlopeVision/demo-photos.html)** | Cryolab Ex61 冲刷前后各 23 张照片，6 枚环形编码标志 | COLMAP + SGBM 两期共同覆盖 99.2%，稳定区噪声 1.20 mm。矩形分析区内估计冲刷体积 **299.9 ± 2.3 cm³**。文献的 **356 cm³** 覆盖全坡，统计范围不同。 |
| 真实降雨坡度对比（#erosion） | **USDA-ARS Walnut Gulch 真实降雨土箱**（CC BY 4.0），20% 陡坡 Run 1 vs 5% 缓坡 Run 3 | 用三维实体剖切块并排对比 20% 陡坡强冲刷（0→9.27 h，182.6 L / 249 kg，最大下切 44.1 mm）与 5% 缓坡早期细沟和局部堆积（0→2.35 h，24.4 L / 38 kg，抬升 >3 mm 占 6.1%）。 |
| **真实降雨冲刷三维报告（[demo-real-erosion.html](https://zzz123bit.github.io/SlopeVision/demo-real-erosion.html)）** | **USDA-ARS Walnut Gulch Run 1 真实激光实测**（20% 陡坡，4 个时相，0→9.27 h） | 转动 2.0×6.1 m 真实降雨土箱坡面、切换 4 个实测时相、查看细沟与冲淤热图。20 mm 网格流水线复算净流失 184.9 L（原生 5 mm 全区 182.6 L，出口实测集沙 249 kg）。 |
| 验证进展（#validation） | 合成、渲染与四大真实公开数据集 | 对照已知真值、实拍照片和独立称重，区分各项结果的适用范围。 |

这些单文件 HTML 可下载后离线打开，三维浏览器需要 WebGL2。处理新照片请启动[本地服务](#本地运行)。

![USDA-ARS Walnut Gulch Run 1 真实降雨土箱（20% 陡坡，0 → 9.27 h）三维冲刷实测](docs/images/demo-standard.png)

## 技术方案

1. **重建单期模型**。VGGT-1B 从多视图照片估计相机位姿和三维点。打开浏览器查看模型，确认坡脚、沟壁等位置是否需要补拍。 [重建](slopevision/recon.py) · [3D 浏览器](slopevision/viewer3d.py)
2. **标定多期照片**。在固定边框上布设 8 个已知坐标的 ArUco 标志。用 COLMAP + SGBM 逐期重建，以标志中心求解相似变换，统一到物理坐标系，再用截尾 ICP 微调。 [标定与对齐](slopevision/align.py)
3. **测量多时相变化**。拟合坡面坐标系并生成默认 5 mm 高程网格（DEM），用稳定区约束修正漂移。按稳健噪声阈值筛选高程差，积分得到冲刷和堆积体积。 [高程网格](slopevision/dem.py) · [稳定区配准](slopevision/register.py) · [高程差分析](slopevision/change.py)
4. **识别坡面特征**。用几何规则提取冲沟和局部坍塌候选。可选的 SlopeWatch 模型将多视角图像分割投影到同一高程网格，按视觉类别统计面积和冲淤量。 [几何特征](slopevision/semantic.py) · [启用照片分割](#slopewatch-照片分割)
5. **查看报告**。多期任务输出 `report.html`、`viewer3d.html` 和 `results.json`，可回看三维表面、冲淤变化、时序曲线和可信度提示。 [报告生成](slopevision/viz.py) · [报告版面](docs/images/report_overview.png)

![从多期拍摄、标志板标定到冲刷巡检报告的技术框架](docs/images/framework.png)

<p align="center">
  <img src="docs/images/change_map.png" width="48%" alt="USDA-ARS Walnut Gulch 真实降雨土箱 20% 陡坡 vs 5% 缓坡高程变化对比">
  <img src="docs/images/timeline.png" width="50%" alt="USDA-ARS Walnut Gulch 全部 6 组 22 期 DoD 净流失演化与出口实测集沙回归">
</p>

## 验证进展

| 数据与验证环节 | 当前结果 |
| --- | --- |
| **合成高程基线**，直接测分析链 | 三个变化时相的冲刷体积低估 10.7% 至 16.6%（稳态噪声 σ = 0.38 mm，报告附 1σ 体积不确定度）。加入模拟漂移时，稳定区校正把末期冲刷估计从 1.51 L 提升到 1.96 L（平面）与 2.73 L（非刚性，真值 3.16 L）。 [漂移试验](test_drift.py) |
| **渲染土箱影像**，对比两套重建后端 | **COLMAP + SGBM（量测校核，纯 CPU）**：宽画幅立体校正 + 交会角选对升级后，两期共同有效覆盖率 **100.0%**，冲刷体积偏差 **−5.6%**（0.139 vs 0.148 L），测点深度 RMSE **1.63 mm**（18/18 点，R² = 0.928），冲沟长度 MAE 1.9 cm。**VGGT-1B（首选三维重建）**：覆盖率 100%，体积偏差 −91.3%，测点深度 RMSE 7.49 mm（18 点）。 [改造前后对比](docs/images/colmap-upgrade.png) |
| **室内土槽多视图实拍**（[Cryolab Ex61](https://doi.org/10.5281/zenodo.13364645)，Lotsari 等，CC BY 4.0） | VGGT-1B 用冲刷后 12 张照片重建模型。独立的 COLMAP + SGBM 量测使用两期各 23 张原图，均注册 23/23 个机位，各匹配到 4 枚标志，重投影误差 0.45 / 0.60 px，标志配准 RMSE 1.52 / 0.93 mm。标志配准误差仅反映控制点吻合程度。 [量测结果](examples/real_soilbox_cryolab/cryolab_summary.json) · [数据说明](examples/real_soilbox_cryolab/LICENSE.md) |
| **真实户外高陡岩坡航拍重建**（[Wietrznia](https://github.com/merkato/odm_wietrznia)，MIT） | 15 张真实 DJI 无人机航片（1440×1080，3 条航带），COLMAP+SGBM 注册 **15/15** 机位，重投影误差 **0.88 px**，28/28 立体对产出 **22.1M → 150K** 稠密点，EXIF GPS 相似变换配准残差 **1.17 m**，完整还原 **190×144 m** 采石场与 **18.6 m** 陡崖；同图集 VGGT-1B（12 机位）GPU 推理完成快速三维普查。 [3D 实拍浏览器](https://zzz123bit.github.io/SlopeVision/demo-recon3d.html) |
| **真实室内降雨土箱 6 组 22 对累计观测**（[USDA-ARS Walnut Gulch](https://doi.org/10.5281/zenodo.11478054)，CC BY 4.0） | 已复现全部 **6 组（20% / 12% / 5% 坡度）28 期扫描、22 个非初始时刻**（2.0×6.1 m 砾质砂壤土，5 mm TLS 激光 DEM）。全区 DoD 净流失体积（L）与出口独立称重集沙量（kg）呈正相关：**Pearson $r = 0.967$（$R^2 = 0.935$）**，中位表观密度 **1.20 kg/L**（因原数据集未公布土体干密度，如实保留 L 与 kg 单位）；其中 20% 陡坡 Run 1（0→9.27 h）净流失 182.6 L / 称重 249 kg / 最大下切 44.1 mm，5% 缓坡 Run 3 早期（0→2.35 h）净流失 24.4 L / 称重 38 kg / 局部堆积占比 6.1%，并已作为零 GPU 真实样例内置本地控制台与 `demo-real-erosion.html`。 [数据与复现](docs/真实土箱数据.md) |
| **[DCCRP 户外双目与 RTK](https://doi.org/10.5281/zenodo.21441791)** | 13 根测杆受控移位。仅用首期 14 个控制点和 636 对背景特征标定，后 5 期共 65 个点次盲测。双目三维定位 MAE **5.87 cm**，位移模长 MAE **3.37 cm**。这项试验核验测杆位置和位移。 [实测回放截图](docs/images/live-dccrp-mode.png) |
| **第三方野外点云**，检查预配准输入的处理流程 | 已完成从导入点云到生成报告。样本帧与降雨记录缺少对应时间，目前只能确认流程可运行。 |
| **手机实拍与独立量测** | 待验证。计划对照已知体积标定坑与集沙干重验证体积误差。 |

体积偏差为 `(估计值 − 真值) / 真值`，负值表示低估。网格尺寸是分析参数。真实土箱测量精度需以独立真值验证。 [验证框架](docs/images/validation.png) · [可复现的基准与数据说明](bench/README.md) · [数据采集规范](docs/数据采集规范.md)

### 专项验证 · 静止边坡的昼夜光流

DCCRP 拍摄了同一静止坡面在正午、傍晚和午夜的三张照片。光流在静止场景中检测到的移动称为虚假位移。P95 是像素位移长度的第 95 百分位数，单位为像素。这里没有统计报警次数。

| 照片对 | 原始全图 P95 | 归一化全图 P95 | 筛选后 P95 | 保留像素 |
| --- | ---: | ---: | ---: | ---: |
| 正午与傍晚 | 3.97 | 4.22 | 4.07 | 93.6% |
| 傍晚与午夜 | 2.56 | 2.79 | 2.39 | 89.2% |
| 正午与午夜 | 59.79 | 7.10 | 5.10 | 70.9% |

正午与午夜照片的平均灰度相差 85.9%。在相同的全图范围内，归一化后 P95 降低 **88.1%**，另外两对照片的全图 P95 略有上升。再按前后向一致性和纹理筛选后，5.10 px 仅代表保留的 70.9% 像素。这组照片无法验证连续滑坡预警能力。[数据与计算说明](docs/真实土箱数据.md) · [计算脚本](bench/dccrp_rtk.py)

### 扩展功能 · 固定机位视频位移分析

固定机位视频用于观察两次拍照之间的坡面位移。`slopevision/flow.py` 使用 ArUco 边框提供米制尺度（亚像素角点 + ≥5 标志 RANSAC 单应性防外点），逐帧矫正为正射图，经 **5×5 中值去高光 + 局部高斯 Z-score 光度归一化（`znorm`）** 消除降雨润湿变暗与水膜反光影响，再结合 **双帧梯度门控 + 前后向光流一致性滤波（`calc_flow_fb`）** 剔除前景遮挡与暗部噪点，输出位移云图、U95 与速率；针对起伏较大的户外自然边坡，`slopevision/stereo.py` 进一步提供 **单目 2.5D 地形射线求交** 与 **双目 SIFT 对极+物理先验联合平差**。

合成基准（900 mm 土箱、已知高斯形变场、叠加手持式相机抖动）与降雨压力基准（42% 润湿变暗 + 闪烁 + 水膜反光 + 20° 斜拍 + 标志遮挡）结果：

| 工况与方案 | U95 RMSE | U95 峰值（真值 28.84 mm） | 速率峰值（真值 3.04 mm/s） | 预警触发（真值 3.3 s） |
| --- | --- | --- | --- | --- |
| 常规抖动基准（`znorm`） | **0.38 mm** | 29.38 mm | 3.54 mm/s | 3.8 s |
| 降雨压力基准 · 原版 `raw` | 29.64 mm（失效） | 118.15 mm | 125.70 mm/s | 3.4 s |
| **降雨压力基准 · 升级 `znorm`** | **0.26 mm** | **29.19 mm** | **3.73 mm/s** | **3.4 s** |

![固定机位 2D 位移反演降雨压力消融](docs/images/flow-stress-compare.png)

```bash
python bench/flow_demo.py                         # 常规抖动基准
python bench/flow_demo.py --stress                # 降雨压力基准（润湿变暗 + 反光 + 斜拍 + 遮挡）
python bench/dccrp_rtk.py                         # 第三方户外真实边坡 RTK 真值与昼夜照度评测
python -m slopevision.flow --video clip.mp4 --layout markers.json --fps 10 --report flow.png
```

已知边界：单目平面模式需要标志可见且受大离面起伏影响（在 DCCRP 63.5° 掠射坡面上切换为 `stereo.py` 双目平差可将 2D 误差降低 67.1%）；速率平滑会带来约 0.5 s 滞后。看板已支持固定机位回放（`/live?src=flow`）与 **DCCRP 户外真实 RTK 对标回放（`/live?src=dccrp`）**，完整用法见 [固定机位位移反演](docs/固定机位位移反演.md)。

## 本地运行

建议使用 Python 3.12。在电脑上安装基础依赖。要用 VGGT-1B，还需按[照片重建后端](#照片重建后端)安装 CUDA 版 PyTorch 和 VGGT。没有可用的 GPU 时，选择 COLMAP + SGBM 在 CPU 上重建。

```bash
python -m pip install -r requirements.txt
```

在 Windows 的 Orca 工作树里，从仓库根目录启动服务。脚本读取当前工作树的 `.orca-port` 并设置 OpenMP 环境变量。直接运行其他 Python 脚本前，在 PowerShell 中先执行 `$env:KMP_DUPLICATE_LIB_OK='TRUE'`。

```powershell
.\scripts\orca_verify.ps1 -Tier Serve
```

在其他环境可运行 `python -m uvicorn slopevision.api:app --host 127.0.0.1 --port 0` 自动分配端口。用同一台电脑的浏览器打开终端打印的本地地址。

| 入口 | 用途 |
| --- | --- |
| `/` | 选取手机照片做单期重建，或选择带标志布局的多期目录量测冲刷。可先运行 Cryolab 土槽、USDA 降雨土箱等样例。 |
| `/recon` | 浏览 VGGT 土槽、COLMAP 冲淤、岩坡航拍和 USDA 激光高程场景。也可直接指定本地照片目录重建并下载 PLY 点云和离线 HTML。 |
| `/live` | 轮播 DCCRP 的 6 期实拍照片，逐杆核对双目估计与 RTK 测量。按 F 展示，空格暂停。运行 `python scripts/export_rtk_board.py` 可生成离线看板。光流合成试验可单独打开 `/live?src=flow`。 |
| `/docs` | 查看 REST API 的参数与返回值。 |

只需浏览演示时可直接打开 `docs/demo-recon3d.html`。如需重建发布页，在 `release/*` 工作树单独运行以下命令，同一时间只运行一个 GPU 任务。

```bash
python bench/build_recon_demo.py   # 重新构建 docs/demo-recon3d.html 与 web/recon.html
```

![本地控制台的多时相量测、光流与 DCCRP 户外 RTK 实测面板](docs/images/web_ui.png)

![实时监测看板户外 RTK 实测模式（/live?src=dccrp）](docs/images/live-dccrp-mode.png)

### 实时监测看板

打开本地服务的 `/live` 页面，看板默认加载 **户外 RTK 实测（DCCRP）**（展示 Zenodo 21441791 真实自然边坡 6 期 CHCNAV i50 RTK 三维真值、双目平差反演点与实拍帧对标），并支持切换至 **位移反演回放**（`slopevision.flow` 的 2D 反演结果，`/live?src=flow`）。

每次正式运行也会在 run 目录下写出 `board.html`：同一套看板布局，但四个面板全部由该次运行的逐期 DEM 与差分结果驱动（三维坡面按时相演化、高程变化图、变化云图、冲刷量与速率），并把结果风险等级与可信度告警显示在标题栏。它和 `report.html` 一样是自包含单文件，可离线打开；本地网页的结果摘要旁有「监测看板」入口。

### 照片重建后端

- **VGGT-1B** 是手机和相机单期照片的首选重建后端。推理在电脑上运行。安装支持 CUDA 的 PyTorch，再在仓库根目录执行以下命令。首次使用需要下载 `facebook/VGGT-1B` 权重。如需离线演示，请提前跑通一次。多期命令行也可指定 `--backend vggt`，默认每期最多取 12 张。
  ```bash
  git clone https://github.com/facebookresearch/vggt
  python -m pip install --no-deps -e ./vggt
  python -m pip install einops safetensors huggingface_hub
  ```
- **COLMAP + SGBM** 是有标志多期量测的默认后端（`--backend colmap`），也可在没有独立显卡的电脑上重建单期照片。它使用 `pycolmap` 求解相机位姿，再用 OpenCV SGBM 做稠密匹配。`requirements.txt` 已列出所需依赖。
- **VGGT-Omega**（`--backend omega`）。先接受 `facebook/VGGT-Omega` 的权重许可，再用 `huggingface-cli login` 登录。
- **缓存重放**（`--backend npz`）。使用已经保存的逐期 `.npz` 重建结果重跑分析。缓存包含 `points`、`colors`、`markers`。

### 复现基准

```bash
python test_synth.py
python bench/benchmark.py --synth --out bench/runs/synth
```

基准脚本复用正式分析链，可在同一组输入上对比后端并生成表格、图片和长表指标。需要 Excel 输出时，额外安装 `openpyxl`。 [真值格式、运行参数与公开点云数据](bench/README.md)

### 处理自己的照片

**先用手机拍一组，查看三维形状**

1. 用同一部手机的主摄拍 8–12 张。沿坡面移动，补拍不同俯角，相邻画面至少重叠 70%。保持焦距和曝光一致，尽量避开积水、反光和移动物体。
2. 将原图传到电脑，在本地首页一次选取 3–24 张 JPG、JPEG 或 PNG 静态照片（每张 ≤6400 万像素、≤20 MiB，合计 ≤120 MiB）。HEIC 请先导出为 JPEG。VGGT-1B 会从中均匀选取最多 12 张，也可手动选用 CPU 版 COLMAP。
3. 打开重建结果，检查坡脚和沟壁有无空洞，必要时换角度补拍。可导出 PLY 点云。**未标定的单期结果只表示相对三维形状，不能据此读出毫米深度或冲刷体积。**

**有标志的多期量测**

1. 运行 `python make_markers.py`，按 100% 比例打印 `markers_sheet.png`，将 8 枚标志固定在土箱刚性边框。量取各标志中心的坐标（单位 m），按 `layout_template.json` 填写 `layout.json`。
2. 在 `workspace/s1/` 中放入布局文件，按时相建立 `T0_0h/`、`T1_0.5h/` 等子目录，每期拍摄 20–30 张，每张至少拍到 3 枚标志。先检查照片，再用 COLMAP + SGBM 重建并计算冲淤。 [完整采集流程与量测记录](docs/数据采集规范.md)
   ```bash
   python check_photos.py workspace/s1 --layout workspace/s1/layout.json --all
   python -m slopevision.cli run --root workspace/s1 --layout workspace/s1/layout.json --backend colmap
   ```
3. 也可以在本地网页选择会话根目录和布局文件。量测时核对两期共同覆盖、标志配准残差、稳定区噪声和报告中的可信度提示。

**REST API**

- 单期照片用 `POST /api/recon/photos`，按 `multipart/form-data` 发送，每张图片单独使用一次 `files` 字段，`backend` 可选 `vggt` 或 `colmap`。照片已在本地目录时也可用 `POST /api/recon/quick`。
- 用 `GET /api/jobs/{id}` 查询任务状态。单期任务完成后，在 `/recon?job={id}` 浏览模型，或从 `/api/jobs/{id}/file/cloud.ply` 和 `/api/jobs/{id}/file/viewer3d.html` 下载结果。
- 多期任务用 `POST /api/jobs/folder`（`root`、`layout`、`backend`），完成后可取 `/api/jobs/{id}/file/report.html`。固定机位视频和图像序列用 `POST /api/jobs/flow`。

### SlopeWatch 照片分割

将 SlopeWatch 的 ONNX 权重下载到本地，例如 `workspace/slopewatch/segmentation.onnx`。OpenCV 在 CPU 上执行推理。 [下载 segmentation.onnx](https://github.com/Zzz123bit/slopewatch/blob/c6f704a9797c463becff47a4f5608735f22cf97a/models/segmentation.onnx)

```bash
python -m slopevision.cli run --root examples/rendered_close --layout examples/rendered_close/layout.json --backend colmap --segmentation-model workspace/slopewatch/segmentation.onnx
```

也可在本地网页的「SlopeWatch 分割模型」字段填写权重路径，或在 `POST /api/jobs/folder` 请求中传入 `segmentation_model`。`vggt`、`colmap` 和 `omega` 照片后端均可接收该参数。

系统将多视角分割投票到同一米制高程网格，在两期共同覆盖区域用后一期标签统计面积，并用现有高程差阈值计算各类冲刷量和堆积量。`results.json` 的 `visual_segmentation` 包含每次对比的统计，`dems.npz` 的 `visual_labels` 按时相保存分类栅格。类别编号为 `0` 其他、`1` 冲沟候选、`2` 坍塌候选、`3` 防护区、`4` 未防护对照区、`255` 未分类。原版模型基于合成图像训练，实拍坡面上的分类精度仍待验证。

## 资料与许可

- [项目介绍与交互演示](https://zzz123bit.github.io/SlopeVision/) · [答辩材料构建说明](tools/defense/README.md)
- 模块职责、算法与技术选型。 [模块与技术框架](docs/模块与技术框架.md)
- 缺少标注数据时的自监督方案与原型实验。 [自监督标注框架](docs/自监督标注框架.md)
- 实验设计、采集质量检查与测量记录。 [数据采集规范](docs/数据采集规范.md) · [试验记录简表](docs/试验记录简表.xlsx)
- 公开真实土箱数据、复现步骤和可验证范围。 [数据检索与核验](docs/真实土箱数据.md)
- 仓库采用 MIT 许可。第三方重建代码和权重遵循各自许可。 [LICENSE](LICENSE)
