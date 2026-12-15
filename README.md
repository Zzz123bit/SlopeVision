# 坡镜智安 SlopeVision

坡镜智安是面向室内土箱降雨试验的视觉量测原型。它将多时相照片重建为米制三维坡面，用高程差测量冲刷与堆积，并在浏览器中展示冲沟、局部坍塌和测量可信度。启用 SlopeWatch 分割后，报告还会显示各识别区域的面积与冲淤体积。

**[在线演示](https://zzz123bit.github.io/SlopeVision/)** · **[60fps 3D 重建浏览器](https://zzz123bit.github.io/SlopeVision/demo-recon3d.html)** · [本地运行](#本地运行) · [验证进展](#验证进展)

[![坡镜智安 60fps 原生 WebGL2 交互式三维点云重建浏览器](docs/images/demo-recon3d.png)](https://zzz123bit.github.io/SlopeVision/demo-recon3d.html)

## 在线演示

**<https://zzz123bit.github.io/SlopeVision/>** —— 只有一个入口，60fps 3D 重建浏览器、三维报告、方法示意和验证进展都在这一页。

| 页内位置 | 数据来源 | 可以看到什么 |
| --- | --- | --- |
| **60fps 3D 重建浏览器（[demo-recon3d.html](https://zzz123bit.github.io/SlopeVision/demo-recon3d.html)）** | 两期渲染土箱照片（每期 6 张），COLMAP + SGBM 与 VGGT-1B 对比 | 原生 WebGL2 实时渲染 12 万点彩色三维点云；切换 T0/T1/VGGT 场景与时相轮播，GPU 实时切换真实 RGB / 冲淤变化 ΔZ / 坡面高程 / 置信度热力图，实时拖动置信度飞点滤波、点大小与 Z 放大；显示 ArUco 标定框、三维相机视锥与轨迹，点击底部缩略图平滑飞入拍摄机位，支持 WASD/QE 漫游。 |
| 冲淤分布示意（#erosion） | 标准合成坡面，0–1.5 h | 用同一三维视角并排查看冲沟、局部坍塌候选区和坡脚堆积。 |
| 标准三维报告（#demos） | 合成降雨场景，4 个时相 | 转动坡面、切换时相、查看冲淤热图与防护分区。末期报告标出 3 条冲沟和 1 处坍塌候选区，估计冲刷体积 2.73 L、最大下切深度 25.6 mm。 |
| 照片重建报告（#demos） | 同一渲染土箱的两期影像，每期 6 张 | 查看 VGGT 重建保留的影像纹理、标志、三维坡面和配准质量。该样例的重建误差见下方验证结果。 |
| SlopeWatch 分割报告（#demos） | 两期渲染土箱照片，COLMAP + SGBM | 查看投影到高程网格的分割图，以及各识别类别的面积和冲淤体积。 |
| 静态图表报告（#demos） | 早期合成样例 | 查看平面变化图、剖面和时序曲线，适合打印或三维视图加载困难时使用。 |
| 验证进展（#validation） | 合成、渲染与真实土箱数据 | 四层证据链各自的结果与仍未完成的环节。 |

报告都是预先生成的单文件 HTML，可以从首页打开，也可以单独下载离线阅读；每份报告左下角有「← 演示集」返回入口。三维面板需要 WebGL，静态图表可直接查看。处理新照片请用本地网页、命令行或 REST API。 [本地运行](#本地运行)

![标准合成降雨样例的三维交互报告](docs/images/demo-standard.png)

## 技术方案

1. **恢复物理尺度**。在固定边框上布设 8 个已知坐标的 ArUco 标志。逐期重建点云，用标志中心求解相似变换，将各期统一到标志板的物理坐标系，再用截尾 ICP 微调。 [重建](slopevision/recon.py) · [标定与对齐](slopevision/align.py)
2. **测量多时相变化**。拟合坡面坐标系并生成默认 5 mm 高程网格（DEM），用稳定区约束修正漂移。按稳健噪声阈值筛选高程差，积分得到冲刷和堆积体积。 [高程网格](slopevision/dem.py) · [稳定区配准](slopevision/register.py) · [高程差分析](slopevision/change.py)
3. **识别坡面特征**。用几何规则提取冲沟和局部坍塌候选。可选的 SlopeWatch 模型将多视角图像分割投影到同一高程网格，按视觉类别统计面积和冲淤量。 [几何特征](slopevision/semantic.py) · [启用照片分割](#slopewatch-照片分割)
4. **报告、60fps 3D 浏览与可信度**。输出包含三维表面、高程变化、时序曲线和可信度提示的单文件 `report.html`，并自动生成基于原生 WebGL2 的 `viewer3d.html`（含三维相机视锥、底部照片飞入机位与实时 GPU ΔZ 着色），同时保存配套图表和 `results.json`。 [报告生成](slopevision/viz.py) · [3D 重建浏览器](slopevision/viewer3d.py) · [报告版面](docs/images/report_overview.png)

![从多期拍摄、标志板标定到冲刷巡检报告的技术框架](docs/images/framework.png)

<p align="center">
  <img src="docs/images/change_map.png" width="46%" alt="合成降雨样例的侵蚀与堆积分区">
  <img src="docs/images/timeline.png" width="52%" alt="合成降雨样例的冲刷、堆积与下切深度时序">
</p>

## 验证进展

| 数据与验证环节 | 当前结果 |
| --- | --- |
| **合成高程基线**，直接测分析链 | 三个变化时相的冲刷体积低估 10.7% 至 16.6%（稳态噪声 σ = 0.38 mm，报告附 1σ 体积不确定度）。加入模拟漂移时，稳定区校正把末期冲刷估计从 1.51 L 提升到 1.96 L（平面）与 2.73 L（非刚性，真值 3.16 L）。 [漂移试验](test_drift.py) |
| **渲染土箱影像**，对比两套重建后端 | **COLMAP + SGBM（默认，纯 CPU）**：宽画幅立体校正 + 交会角选对升级后，两期共同有效覆盖率 **100.0%**，冲刷体积偏差 **−5.6%**（0.139 vs 0.148 L），测点深度 RMSE **1.63 mm**（18/18 点，R² = 0.928），冲沟长度 MAE 1.9 cm。**VGGT-1B（快速普查）**：覆盖率 100%，体积偏差 −91.3%，测点深度 RMSE 7.49 mm（18 点）。 [改造前后对比](docs/images/colmap-upgrade.png) |
| **真实室内土箱激光高程图**，外部几何测试 | 已复现 USDA Walnut Gulch 降雨前后差分，发布边界内两期共同有效覆盖 99.96%。原始与中位数居中两种设置显示结果对全局高程偏移敏感。 [数据与复现](docs/真实土箱数据.md) |
| **第三方真实户外边坡双目 + RTK 真值**（DCCRP，Zenodo `21441791`） | 3.4 × 9.5 m 自然边坡（倾角 42.4°，视距 6.96 m，掠射角 63.5°），仅用首期 14 个 RTK 点 + 636 对背景 SIFT 标定，在后 5 期 **65 个盲测 RTK 点**上：新增 `slopevision/stereo.py` 将坡面 2D 定位 MAE 从单目平面单应的 14.98 cm 降至 **11.83 cm**（单目+2.5D 地形求交）与 **4.93 cm**（双目 SIFT 对极+物理先验平差，**−67.1%**），盲测三维定位 MAE **5.87 cm**（中位 **4.54 cm**，优于论文 GP 回归盲测 6.70 cm），位移模长 **MAE 3.37 cm（$r = 0.918, R^2 = 0.830$）**；同场正午→午夜（−85.9% 照度骤降）静止坡面虚假位移 U95 由 `raw` 的 59.8 px 压至 **5.1 px（−91.5%）**。 [实测四宫格图](docs/images/dccrp-rtk-validation.png) |
| **第三方野外点云**，检查预配准输入的处理流程 | 已完成从导入点云到生成报告。样本帧与降雨记录缺少对应时间，目前只能确认流程可运行。 |
| **自采真实土箱体积闭环**，独立量测 | 待验证（DCCRP 已闭环户外相机三维定位与昼夜光流稳定性，但测杆移位不能替代连续土面 DoD 体积）。计划对照已知体积标定坑与集沙干重验证体积误差。 |

体积偏差为 `(估计值 − 真值) / 真值`，负值表示低估。网格尺寸是分析参数。真实土箱测量精度需以独立真值验证。 [验证框架](docs/images/validation.png) · [可复现的基准与数据说明](bench/README.md) · [数据采集规范](docs/数据采集规范.md)

### 固定机位高频轨道（2D 位移反演）

多期照片能测毫米级体积，但两次到访之间是盲区——而失稳恰恰发生在那段时间。`slopevision/flow.py` 用一部固定相机补上这一轨：ArUco 边框提供米制尺度（亚像素角点 + ≥5 标志 RANSAC 单应性防外点），逐帧矫正为正射图，经 **5×5 中值去高光 + 局部高斯 Z-score 光度归一化（`znorm`）** 消除降雨润湿变暗与水膜反光影响，再结合 **双帧梯度门控 + 前后向光流一致性滤波（`calc_flow_fb`）** 剔除前景遮挡与暗部噪点，输出位移云图、U95 与速率；针对起伏较大的户外自然边坡，`slopevision/stereo.py` 进一步提供 **单目 2.5D 地形射线求交** 与 **双目 SIFT 对极+物理先验联合平差**。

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

建议使用 Python 3.12。在仓库根目录运行以下命令。合成样例不需要照片或 GPU。

```bash
python -m pip install -r requirements.txt
python -m uvicorn slopevision.api:app --port 8000
```

用浏览器打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)。升级后的本地巡检控制台同时集成**四大交互入口**：① **多时相三维冲刷量测样例与实拍目录处理**（`/`）；② **60fps WebGL2 3D 重建浏览器与一键实拍重建**（`/recon`，支持直接选本地照片目录用 VGGT-1B 或 COLMAP+SGBM 重建、交互漫游并下载 `.ply` 与离线 `viewer3d.html`）；③ **固定机位高频光流与降雨压力一键消融**（`POST /api/demo/flow` / `POST /api/jobs/flow`）；④ **DCCRP 户外真实边坡 65 点 RTK 盲测对标面板**（`GET /api/benchmarks/dccrp` / `POST /api/jobs/dccrp`）。交互图表与 WebGL2 引擎全部零外链自包含，现场断网可用。

```bash
python bench/build_recon_demo.py   # 重新构建 docs/demo-recon3d.html 与 web/recon.html
```

![升级后的本地巡检控制台（轨道一多时相量测、轨道二高频光流与 DCCRP 户外 RTK 实测面板）](docs/images/web_ui.png)

![实时监测看板户外 RTK 实测模式（/live?src=dccrp）](docs/images/live-dccrp-mode.png)

### 实时监测看板

```bash
python -m uvicorn slopevision.api:app --port 8000
```

打开 [http://127.0.0.1:8000/live](http://127.0.0.1:8000/live)（[演示片](docs/media/live-board-demo.mp4)，11 秒，由同一页面的时间轴截帧合成）。看板在顶部支持切换**三套数据源**：**模拟演示**（`slopevision/live.py` 合成）、**位移反演回放**（`slopevision.flow` 的 2D 反演结果，`/live?src=flow`）以及 **户外 RTK 实测（DCCRP）**（`/live?src=dccrp`，展示 Zenodo 21441791 真实自然边坡 6 期 CHCNAV i50 RTK 三维真值、双目平差反演点与实拍帧对标）。模拟演示这一源用 `slopevision/live.py` 生成的时间序列演示四块内容：三维土箱**实体块体**（封闭网格 + 光照，形变按相对初始形貌放大，冲刷越深土色越暗；可切换 VGGT 重建点云）、固定机位相机帧、累计冲刷云图与大字指标（U95 / 速率 / 体积）、随播放逐段生长的速率曲线与常驻预警条；右上角阶段条标出当前阶段。合成演示源明确标注“模拟演示 · 非实测”，户外实测源标注“第三方户外实测 · RTK 真值”。

01 面板的三维模型不是画出来的曲面，而是**重建出来的块体**：`bench/live_recon.py` 把场景渲染成多视角照片，走项目自己的重建后端（VGGT）得到彩色点云，再用土面点的法向把顶面摆正。逐帧重建做不到实时——VGGT 每期约 25 秒——所以时间轴上的若干时刻各重建一块（默认 0 / 30 / 60 / 90 s 四个关键帧），播放时按当前时刻切换；独立重建各自落在不同的世界坐标系里，因此每块都会先做一次 ICP 配准到首帧，再统一缩放居中；相邻关键帧之间用**平滑位移场**插值（每点沿邻域平均位移移动，避免逐点匹配导致的点云"散开"），所以播放时块体是连续变形的，而不是硬切。页面上可在「重建块体 / 演化曲面」之间切换——前者是重建结果，后者是按时相演化的分析曲面（含降雨、树木、坡脚汇流等示意元素）。

```bash
python bench/live_recon.py --epochs 0,30,60,90 --views 8    # 约 70 秒，重新生成关键帧
```

每次正式运行也会在 run 目录下写出 `board.html`：同一套看板布局，但四个面板全部由该次运行的逐期 DEM 与差分结果驱动（三维坡面按时相演化、高程变化图、变化云图、冲刷量与速率），并把结果风险等级与可信度告警显示在标题栏。它和 `report.html` 一样是自包含单文件，可离线打开；本地网页的结果摘要旁有「监测看板」入口。

### 照片重建后端

- **COLMAP + SGBM**（默认量测后端，`--backend colmap`）。纯 CPU 运行，使用 `pycolmap` 求解带全局光束法平差的相机位姿，再以宽画幅立体校正（`alpha=1.0` + 垂直基线 90° 旋转支持）与基于三角化交会角/重叠率的像对筛选执行 OpenCV SGBM 稠密匹配。依赖 `pycolmap` 已列在 `requirements.txt`。
- **VGGT-1B**（快速普查后端，`--backend vggt`）。安装支持 CUDA 的 PyTorch，再在仓库根目录执行以下命令。首次使用会下载 `facebook/VGGT-1B` 权重。默认每期处理 12 张照片（`--max-images 12 --conf-pct 0`，8 GB 显存实测峰值 5.57 GB）。
  ```bash
  git clone https://github.com/facebookresearch/vggt
  python -m pip install --no-deps -e ./vggt
  python -m pip install einops safetensors huggingface_hub
  ```
- **VGGT-Omega**（`--backend omega`）。先接受 `facebook/VGGT-Omega` 的权重许可，再用 `huggingface-cli login` 登录。
- **缓存重放**（`--backend npz`）。使用已经保存的逐期 `.npz` 重建结果重跑分析。缓存包含 `points`、`colors`、`markers`。

### 复现基准

```bash
python test_synth.py
python bench/benchmark.py --synth --out bench/runs/synth
```

基准脚本复用正式分析链，可在同一组输入上对比后端并生成表格、图片和长表指标。需要 Excel 输出时，额外安装 `openpyxl`。 [真值格式、运行参数与公开点云数据](bench/README.md)

### 处理自己的照片

1. 运行 `python make_markers.py`，按 100% 比例打印 `markers_sheet.png`，将 8 枚标志固定在土箱刚性边框。实测各标志**中心**坐标（单位 m），按 `layout_template.json` 填写 `layout.json`。
2. 每个时相用一个子目录，命名形如 `data/s1/T0_0h/`、`data/s1/T1_0.5h/`。按采集规范每期拍摄 20–30 张，固定照明，相邻画面重叠 70% 以上，每张至少拍到 3 枚标志。用 `python check_photos.py data/s1/T0_0h --layout layout.json` 检查单期，或用 `python check_photos.py data/s1 --layout layout.json --all` 检查整场。 [完整采集流程与量测记录](docs/数据采集规范.md)
3. 在本地网页点 **浏览…** 选择会话根目录，页面会列出每个时相的照片数与时相时刻、检查布局文件是否找得到；也可以用 `?root=<目录>` 直接带路径打开。或在命令行指定后端运行。
   ```bash
   python -m slopevision.cli run --root data/s1 --layout layout.json --backend colmap
   ```
4. REST API 提供 `POST /api/demo/synthetic`、`POST /api/jobs/folder`（输入 `root`、`layout`、`backend`）、`POST /api/recon/quick`（单目录一键 3D 重建，返回 `scene.json`、`cloud.ply` 与 `viewer3d.html`）、`POST /api/jobs/flow`（固定机位视频/图像序列位移反演）、`GET /api/jobs/{id}`、`GET /api/jobs/{id}/file/report.html` 与 `GET /api/jobs/{id}/file/viewer3d.html`。本地服务启动后可查看 [接口文档](http://127.0.0.1:8000/docs) 或打开 [3D 重建浏览器](http://127.0.0.1:8000/recon)。

### SlopeWatch 照片分割

将 SlopeWatch 的 ONNX 权重下载到本地，例如 `workspace/slopewatch/segmentation.onnx`。OpenCV 在 CPU 上执行推理。 [下载 segmentation.onnx](https://github.com/Zzz123bit/slopewatch/blob/c6f704a9797c463becff47a4f5608735f22cf97a/models/segmentation.onnx)

```bash
python -m slopevision.cli run --root examples/rendered_close --layout examples/rendered_close/layout.json --backend colmap --segmentation-model workspace/slopewatch/segmentation.onnx
```

也可在本地网页的「SlopeWatch 分割模型」字段填写权重路径，或在 `POST /api/jobs/folder` 请求中传入 `segmentation_model`。`vggt`、`colmap` 和 `omega` 照片后端均可接收该参数。

系统将多视角分割投票到同一米制高程网格，在两期共同覆盖区域用后一期标签统计面积，并用现有高程差阈值计算各类冲刷量和堆积量。`results.json` 的 `visual_segmentation` 包含每次对比的统计，`dems.npz` 的 `visual_labels` 按时相保存分类栅格。类别编号为 `0` 其他、`1` 冲沟候选、`2` 坍塌候选、`3` 防护区、`4` 未防护对照区、`255` 未分类。原版模型基于合成图像训练，实拍坡面上的分类精度仍待验证。

## 资料与许可

- 答辩材料：设计版 PDF（18 页，含 COLMAP+SGBM 宽画幅立体校正升级、DCCRP 户外真实边坡 65 点 RTK 盲测与昼夜光流验证、降雨压力光流消融、监测看板与自监督验证）与可编辑 Word（完整版）。 [答辩材料 PDF](docs/slopevision-defense.pdf) · 重新生成见 [构建说明](tools/defense/README.md) · [可编辑 Word](docs/slopevision-defense.docx)
- 模块职责、算法与技术选型。 [模块与技术框架](docs/模块与技术框架.md)
- 缺少标注数据时的自监督方案与原型实验。 [自监督标注框架](docs/自监督标注框架.md)
- 实验设计、采集质量检查与测量记录。 [数据采集规范](docs/数据采集规范.md) · [试验记录简表](docs/试验记录简表.xlsx)
- 公开真实土箱数据、复现步骤和可验证范围。 [数据检索与核验](docs/真实土箱数据.md)
- 申报书结构与待补验证证据。 [申报书大纲](docs/申报书大纲.md)
- 仓库采用 MIT 许可。第三方重建代码和权重遵循各自许可。 [LICENSE](LICENSE)
