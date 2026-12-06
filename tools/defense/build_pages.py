# -*- coding: utf-8 -*-
"""Render the two new pages (self-supervision, failure record) in the house style of the designed PDF."""
import base64
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "workspace", "defense", "rebuild")
CHROME = os.environ.get("CHROME", r"C:\Program Files\Google\Chrome\Application\chrome.exe")
FIG_UPGRADE = os.path.join(ROOT, "docs", "images", "colmap-upgrade.png")
FIG_SUP = os.path.join(ROOT, "docs", "images", "selfsup-student.png")
FIG_BOARD = os.path.join(ROOT, "docs", "images", "live-board-poster.jpg")
FIG_FLOW = os.path.join(ROOT, "docs", "images", "flow-stress-compare.png")
FIG_DCCRP = os.path.join(ROOT, "docs", "images", "dccrp-rtk-validation.png")

CSS = """
@page { size: 595.28pt 841.89pt; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body { font-family: "DengXian", "Microsoft YaHei", sans-serif; color: #172d37; }
.page { position: relative; width: 595.28pt; height: 841.89pt; overflow: hidden;
        page-break-after: always; background: #ffffff; }
.page:last-child { page-break-after: auto; }
.hdr { position: absolute; top: 22pt; left: 45pt; right: 45pt; display: flex;
       justify-content: space-between; font-size: 10pt; }
.hdr .l { font-weight: 700; color: #1f635d; }
.hdr .r { color: #4c6370; }
.title { position: absolute; top: 59pt; left: 45pt; font-size: 28.5pt; font-weight: 700;
         color: #142f40; letter-spacing: 0.4pt; }
.sub { position: absolute; top: 104pt; left: 45pt; right: 45pt; font-size: 11.4pt; color: #4c6370;
       line-height: 1.5; }
.body { position: absolute; top: 136pt; left: 45pt; right: 45pt; }
.foot { position: absolute; top: 786pt; left: 45pt; right: 45pt; }
.foot .rule { border-top: 0.7pt solid #d6e3e1; }
.foot .row { display: flex; justify-content: space-between; margin-top: 11pt; font-size: 8.8pt;
             color: #4c6370; }
.foot .links { display: flex; gap: 10pt; }
.foot .links b { color: #1f635d; font-weight: 700; }
.foot .num { font-weight: 700; font-size: 9pt; color: #4c6370; }
h2 { font-size: 15.5pt; font-weight: 700; color: #142f40; margin: 0 0 8pt 0; }
h3 { font-size: 13.2pt; font-weight: 700; color: #1f635d; margin: 0 0 6pt 0; }
p { margin: 0 0 6pt 0; font-size: 11pt; line-height: 1.62; color: #172d37; }
.two { display: flex; gap: 18pt; }
.card { background: #f5f8f7; border: 0.7pt solid #dfe9e7; border-radius: 3pt; padding: 11pt 13pt; }
.card.tint { background: #e8f1ef; }
.card p { font-size: 10.6pt; line-height: 1.55; margin-bottom: 4pt; }
.card .big { font-size: 12.6pt; font-weight: 700; color: #1f635d; }
.hr-note { background: #eef4f2; border-left: 3pt solid #1f635d; padding: 8pt 11pt; font-size: 10.4pt;
           line-height: 1.55; color: #172d37; }
table { width: 100%; border-collapse: collapse; font-size: 10pt; }
th { background: #142f40; color: #ffffff; font-weight: 700; text-align: left; padding: 5pt 8pt; font-size: 10pt; }
td { border-bottom: 0.7pt solid #dfe9e7; padding: 5pt 8pt; vertical-align: top; line-height: 1.5; }
td.k { font-weight: 700; color: #172d37; width: 26%; }
tr:nth-child(even) td { background: #f7faf9; }
.dense h2 { font-size: 14.4pt !important; margin-top: 9pt !important; margin-bottom: 5pt !important; }
.dense table { font-size: 9.5pt; }
.dense th { font-size: 9.5pt; padding: 4pt 8pt; }
.dense td { padding: 4pt 8pt; line-height: 1.45; }
.dense .card { padding: 8pt 11pt; }
.dense .card p { font-size: 10pt; line-height: 1.5; margin-bottom: 3pt; }
.dense .hr-note { font-size: 10pt; padding: 7pt 10pt; line-height: 1.5; }
.cap { font-size: 9pt; color: #4c6370; margin-top: 5pt; line-height: 1.5; }
figure { margin: 0; }
figure img { width: 100%; display: block; border: 0.7pt solid #dfe9e7; border-radius: 3pt; }
"""


def img_b64(path):
    mime = "image/jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "image/png"
    with open(path, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode()


PAGE_UPGRADE = f"""
<div class="page dense">
  <div class="hdr"><span class="l">坡镜智安  /  SlopeVision</span><span class="r">核心算法升级 · 覆盖与精度突破</span></div>
  <div class="title">从 37% 残缺到 100% 全覆盖量测</div>
  <div class="sub">针对早期 COLMAP+SGBM 在环绕拍摄中覆盖仅 37%、冲刷体积低估 45.6% 的瓶颈，重构立体校正、像对选择与稳定区差分链路，在同一组 6 张/期渲染照片（纯 CPU）上实现精度与覆盖的双重突破。</div>
  <div class="body">
    <figure>
      <img src="{img_b64(FIG_UPGRADE)}" alt="COLMAP+SGBM before and after upgrade">
      <div class="cap">图 6　同一组 6 张/期照片的 COLMAP+SGBM 改造前后对比：左为原版 alpha=0 裁切导致的 X 形 37% 残缺覆盖，中为宽画幅立体校正 + 交会角选对后的 100% 完整高程变化图，右为 18 处独立测点实测与真值散点对比（R² = 0.928）。</div>
    </figure>
    <h2 style="margin-top:10pt">三项关键算法改进</h2>
    <div class="two">
      <div class="card" style="flex:1">
        <h3>宽画幅校正 + 垂直基线旋转</h3>
        <p>将 <code>stereoRectify</code> 改为 <code>alpha=1.0</code> 配合 1.25× 扩展画幅保留全视野，并增加有效源图腐蚀掩膜；对垂直基线像对施加 −90° 刚体旋转映射（三维往返误差 &lt;10⁻¹² m），消除 95% 斜向裁切损失。</p>
      </div>
      <div class="card tint" style="flex:1">
        <h3>交会角像对筛选 + 稳定区不确定度</h3>
        <p>以共视稀疏点三角化交会角（4°–32°）、基高比与重叠率替代单一光轴夹角，兼容环绕与平推扫描；DoD 改扣稳定区中位数（保护面蚀），并输出 1σ 体积不确定度与非刚性四象限防外推保护。</p>
      </div>
    </div>
    <h2 style="margin-top:10pt">同口径基准实测（examples/rendered_close · 6 张/期 · 纯 CPU）</h2>
    <table>
      <thead><tr><th>指标</th><th>VGGT-1B（普查）</th><th>COLMAP+SGBM（原版）</th><th>COLMAP+SGBM（升级默认）</th></tr></thead>
      <tbody>
        <tr><td class="k">两期共同 DEM 覆盖率</td><td>100.0%</td><td>37.0%</td><td><b>100.0%</b>（+63.0 pp）</td></tr>
        <tr><td class="k">冲刷体积误差（真值 0.148 L）</td><td>−91.3%</td><td>−45.6%（0.080 L）</td><td><b>−5.6%（0.139 ± 0.002 L）</b></td></tr>
        <tr><td class="k">有效深度测点 / RMSE / R²</td><td>18/18 · 7.49 mm</td><td>9/18 · 2.97 mm · 0.795</td><td><b>18/18 · 1.63 mm · 0.928</b></td></tr>
        <tr><td class="k">冲沟长度 MAE（真值 36 cm）</td><td>未检出</td><td>22.2 cm</td><td><b>1.9 cm</b>（误差降 11.7×）</td></tr>
        <tr><td class="k">可信度评级 / 合成链误差</td><td>告警 / —</td><td>LOW（缺测告警）</td><td><b>OK（无告警）</b> / −10.7%~−16.6%</td></tr>
      </tbody>
    </table>
    <div class="hr-note" style="margin-top:8pt">
      结论：升级后的 COLMAP+SGBM 已成为默认量测后端，在不依赖 GPU、不增加照片张数的前提下同时满足“全覆盖 + 毫米级精度 + 可信度闭环”。
    </div>
  </div>
  <div class="foot">
    <div class="rule"></div>
    <div class="row">
      <span class="links"><span>资料</span><b>recon_colmap.py</b><b>change.py</b><b>test_upgrades.py</b></span>
      <span class="num">12 / 18</span>
    </div>
  </div>
</div>
"""


PAGE_DCCRP = f"""
<div class="page dense">
  <div class="hdr"><span class="l">坡镜智安  /  SlopeVision</span><span class="r">户外真实边坡验证 · RTK 真值与昼夜光流</span></div>
  <div class="title">走出合成数据：65 点户外 RTK 盲测</div>
  <div class="sub">引入公开数据集 DCCRP（Zenodo 21441791，3.4×9.5 m 户外植被斜坡，视距 6.96 m，掠射角 63.5°）的 RTK 真值与昼夜实拍，定位单目离面视差瓶颈并落地三项零机器学习改进。</div>
  <div class="body">
    <figure style="width:92%;margin:0 auto">
      <img src="{img_b64(FIG_DCCRP)}" alt="DCCRP outdoor RTK validation" style="max-height:242pt;object-fit:contain;background:#fbfbf9">
      <div class="cap">图 6b　DCCRP 户外真实斜坡四维实测：(a) 65 个盲测点四级几何消融；(b) 单目误差与离面起伏呈 r = 0.80 强相关；(c) 双目 SIFT 平差三维位移回归（R² = 0.830）；(d) 正午→午夜（−85.9% 照度骤降）静止坡面光流误报压降 91.5%。</div>
    </figure>
    <h2 style="margin-top:8pt">单期标定外推盲测（仅 Epoch 1 的 14 点 + 636 对背景 SIFT → 后 5 期 65 盲测点）</h2>
    <table>
      <thead><tr><th>几何与光流方案</th><th>坡面 2D 定位 MAE</th><th>三维定位 MAE（中位）</th><th>三维位移模长 MAE</th><th>相关性 r / R²</th></tr></thead>
      <tbody>
        <tr><td class="k">单目平面单应（flow.py 原基线）</td><td>14.98 cm</td><td>—（无深度）</td><td>6.30 cm</td><td>0.763 / 0.466</td></tr>
        <tr><td class="k">改进 1：单目 + 2.5D 基准地形求交</td><td>11.83 cm（−21.0%）</td><td>13.51 cm（10.94 cm）</td><td>5.80 cm</td><td>0.802 / 0.533</td></tr>
        <tr><td class="k">对比：双目鲁棒 DLT 三角化</td><td>5.58 cm</td><td>6.43 cm（5.30 cm）</td><td>3.89 cm</td><td>0.905 / 0.802</td></tr>
        <tr><td class="k"><b>改进 2：双目 SIFT 对极+物理先验平差</b></td><td><b>4.93 cm（−67.1%）</b></td><td><b>5.87 cm（4.54 cm）</b></td><td><b>3.37 cm</b></td><td><b>0.918 / 0.830</b></td></tr>
      </tbody>
    </table>
    <div class="hr-note" style="margin-top:7pt">
      <b>昼夜极限与科学边界：</b>改进 3（双帧梯度 + 前后向一致性门控）在正午→午夜（灰度 168.8→23.8）静止坡面上将虚假位移 U95 从 59.8 px 压至 <b>5.1 px（−91.5%）</b>；6 折留一盲测（5.72 cm）亦优于论文 GP 机器学习回归（6.70 cm）。诚实边界：DCCRP 移动测杆闭环了户外三维几何与光照鲁棒性，连续冲蚀体积仍需室内标定坑称重验证。
    </div>
  </div>
  <div class="foot">
    <div class="rule"></div>
    <div class="row">
      <span class="links"><span>资料</span><b>slopevision/stereo.py</b><b>bench/dccrp_rtk.py</b><b>Zenodo 21441791</b></span>
      <span class="num">13 / 18</span>
    </div>
  </div>
</div>
"""


PAGE_BOARD = f"""
<div class="page">
  <div class="hdr"><span class="l">坡镜智安  /  SlopeVision</span><span class="r">七、监测看板</span></div>
  <div class="title">把量测结果接到巡检看板</div>
  <div class="sub">同一套 DEM 与差分结果驱动四个面板：三维重建块体、相机图像与全场冲刷、速率与失稳预警。</div>
  <div class="body">
    <figure>
      <img src="{img_b64(FIG_BOARD)}" alt="monitoring board" style="width:100%;max-height:206pt;object-fit:cover;object-position:center top">
      <div class="cap">图 7　监测看板（模拟演示）：左侧为实体块体与阶段条，右侧为机位图像、累计冲刷云图、大字指标与速率预警。</div>
    </figure>
    <h2 style="margin-top:11pt">四个面板</h2>
    <div class="two">
      <div class="card" style="flex:1">
        <h3>01 三维块体</h3>
        <p>高程场生成封闭实体块体（土面 + 岩壁 + 基底，带光照），形变按相对初始形貌放大显示，冲刷越深土色越暗。</p>
        <p>也可切到 VGGT 重建点云：6 个关键帧，独立重建先按土面摆正、ICP 对齐，再用位移场插值。</p>
      </div>
      <div class="card tint" style="flex:1">
        <h3>02 相机图像 → 全场冲刷</h3>
        <p>同一时刻的机位图像与累计冲刷云图并排对照，色标 0–60 mm，红色为冲刷集中区。</p>
        
      </div>
    </div>
    <div class="two" style="margin-top:9pt">
      <div class="card" style="flex:1">
        <h3>03 速率与预警</h3>
        <p>速率曲线随播放逐段生长，预警竖线与游标分开绘制；超阈值并持续 2 s 触发红色告警（本样例 58.65 s）。</p>
        <p>状态条常驻，触发即切红；阈值需按试验标定。</p>
      </div>
      <div class="card" style="flex:1">
        <h3>04 三数据源切换与离线交付</h3>
        <p><b>/live</b> 顶部支持切换「模拟演示 / 位移反演回放 / <b>户外 RTK 实测（DCCRP）</b>」三套数据源，实测页实时回放 6 期 RTK 真值与双目反演点。</p>
        <p>每次运行同步写出单文件 <b>board.html</b>，断网即开。</p>
      </div>
    </div>
    <div class="hr-note" style="margin-top:11pt">
      看板只负责呈现：块体与云图都由流水线产物驱动，演示数据标注“模拟演示 · 非实测”；
      逐帧重建做不到实时（VGGT 每期约 25 s），因此用关键帧 + 位移场插值。
    </div>
  </div>
  <div class="foot">
    <div class="rule"></div>
    <div class="row">
      <span class="links"><span>资料</span><b>监测看板实现</b><b>重建脚本</b><b>演示片</b></span>
      <span class="num">12 / 15</span>
    </div>
  </div>
</div>
"""


PAGE_FLOW = f"""
<div class="page dense">
  <div class="hdr"><span class="l">坡镜智安  /  SlopeVision</span><span class="r">八、固定机位位移反演</span></div>
  <div class="title">两次到访之间，谁来盯着坡面</div>
  <div class="sub">固定机位 + ArUco RANSAC 单应性 + 5×5 中值去高光 + 局部高斯 Z-score 光度归一化（znorm）+ DIS 稠密光流，在真实降雨润湿变暗与反光条件下仍保持亚毫米级位移跟踪与秒级预警。</div>
  <div class="body">
    <figure style="width:94%;margin:0 auto">
      <img src="{img_b64(FIG_FLOW)}" alt="rainfall stress optical flow ablation">
      <div class="cap">图 8　降雨压力消融（42% 渐进润湿变暗 + 闪烁 + 水膜高光 + 20° 斜拍 + 4.0–4.6 s 标志遮挡）：原版 raw 在润湿阶段飙升至 118 mm / 125.7 mm/s；升级 znorm 全程贴合真值（RMSE 0.26 mm），预警 3.4 s 对真值 3.3 s。</div>
    </figure>
    <div class="two" style="margin-top:10pt">
      <div style="flex:1.05">
        <h2>抗降雨退化高频轨</h2>
        <table>
          <tbody>
            <tr><td class="k">稳健单应性</td><td>亚像素 ArUco 角点 + ≥5 标志 RANSAC 抗反光外点，超 6 px 残差自动沿用上一有效位姿</td></tr>
            <tr><td class="k">光度与遮挡门控</td><td>5×5 中值 + 局部 Z-score 归一化 + 双帧梯度/前后向一致性滤波（1.5 px），户外昼夜骤暗 −85.9% 误报降 91.5%</td></tr>
            <tr><td class="k">预警与接口</td><td>ROI 内 U95 平滑求导，超阈值持续 2 s 触发；已接入 CLI、<code>POST /api/jobs/flow</code> 与 <code>/live?src=flow</code></td></tr>
          </tbody>
        </table>
      </div>
      <div style="flex:0.95">
        <h2>与多期轨的分工</h2>
        <div class="two">
          <div class="card" style="flex:1">
            <h3>低频 · 三维量测</h3>
            <p>COLMAP+SGBM 测米制体积（−5.6%）、冲沟与坍塌；附 1σ 不确定度与可信度告警。</p>
          </div>
          <div class="card tint" style="flex:1">
            <h3>高频 · 固定机位</h3>
            <p>秒级全场 2D 位移与失稳预警；补齐两次巡检之间的时间盲区。</p>
          </div>
        </div>
      </div>
    </div>
    <h2 style="margin-top:9pt">常规抖动与降雨压力消融结果（150 帧 · 10 fps）</h2>
    <table>
      <thead><tr><th>工况与方案</th><th>U95 RMSE</th><th>U95 峰值（真值 28.84 mm）</th><th>速率峰值（真值 3.04 mm/s）</th><th>预警触发（真值 3.3 s）</th></tr></thead>
      <tbody>
        <tr><td class="k">常规抖动 · 升级 znorm</td><td><b>0.38 mm</b></td><td>29.38 mm</td><td>3.54 mm/s</td><td>3.8 s</td></tr>
        <tr><td class="k">降雨压力 · 原版 raw</td><td>29.64 mm（失效）</td><td>118.15 mm</td><td>125.70 mm/s</td><td>3.4 s（虚假尖峰）</td></tr>
        <tr><td class="k"><b>降雨压力 · 升级 znorm</b></td><td><b>0.26 mm（降 115×）</b></td><td><b>29.19 mm</b></td><td><b>3.73 mm/s</b></td><td><b>3.4 s</b></td></tr>
      </tbody>
    </table>
    <div class="hr-note" style="margin-top:6pt">
      边界：标志需可见（短暂遮挡自动沿用上一位姿）；只测平面位移不做三维；真实降雨视频采集与独立真值验证待完成。
    </div>
  </div>
  <div class="foot">
    <div class="rule"></div>
    <div class="row">
      <span class="links"><span>资料</span><b>slopevision/flow.py</b><b>bench/flow_demo.py --stress</b><b>docs/固定机位位移反演.md</b></span>
      <span class="num">14 / 17</span>
    </div>
  </div>
</div>
"""


PAGE_SUP = f"""
<div class="page">
  <div class="hdr"><span class="l">坡镜智安  /  SlopeVision</span><span class="r">九、自监督标注</span></div>
  <div class="title">没有标注，先让几何给答案</div>
  <div class="sub">缺少像素级标注时，系统自身的三样几何量可以当监督信号：多视对应、时序高程差、双后端一致性。</div>
  <div class="body">
    <div class="two">
      <div class="card" style="flex:1">
        <h3>多视对应 → 对比学习</h3>
        <p>同一三维点在两视角的 patch 是天然正样本，训练 InfoNCE 编码器，无需任何人工标注。</p>
        <p class="big">检索 recall@1：1.3% → 73.7%</p>
        <p>两次到访外观不同（曝光、白平衡、模糊）时仍有 62.0%；recall@5 为 96.3%。</p>
      </div>
      <div class="card tint" style="flex:1">
        <h3>高程差 → 伪标签 → 学生模型</h3>
        <p>用带噪声的高程差生成伪标签并做门控，训练变化分割学生，在留出场景上打分。</p>
        <p class="big">学生 IoU 0.357 / 全监督 0.365</p>
        <p>保留 98% 的监督能力；教师噪声较大时学生 0.446，反超教师自身 0.368。</p>
      </div>
    </div>
    <figure style="margin-top:12pt">
      <img src="{img_b64(FIG_SUP)}" alt="teacher label vs student prediction">
      <div class="cap">图 9　同一场景：真值（中）只标出冲沟与坍坑；教师伪标签（右一）带大量椒盐噪点；
        学生（右二）压掉噪点并保住两处变化。这就是“学生反超噪声教师”的直观来源。</div>
    </figure>
    <h2 style="margin-top:13pt">两条硬约束</h2>
    <div class="two">
      <div class="card" style="flex:1">
        <p><b>阈值必须约为教师噪声的 3 倍。</b>伪标签阈值取 max(3 mm, 3σ) 才能挡住噪声。VGGT 深度 RMSE
          7.5 mm 会把阈值推到 22.5 mm，超过这块土箱的最大变化（≤16 mm），标签为空——因此 VGGT 不能当教师，
          只能用 COLMAP（3.15 mm，可标注 ≥9.5 mm 的变化）。</p>
      </div>
      <div class="card" style="flex:1">
        <p><b>学生看不到几何。</b>干净教师靠测量能到 0.84 IoU，学生只能从图像明暗推断，上限约 0.36。
          扩到 24 个场景、加差分输入后，仍低于手工差分基线（0.385 对 0.506）——瓶颈在模型侧，不在标签侧。</p>
      </div>
    </div>
    <h2 style="margin-top:13pt">三样信号分别接在哪里</h2>
    <div class="two">
      <div class="card" style="flex:1">
        <p><b>多视对应</b><br>配准初值、遮挡补全、跨期同名点；补上 SIFT 在弱纹理处失效的缺口。</p>
      </div>
      <div class="card" style="flex:1">
        <p><b>时序高程差</b><br>变化伪标签、训练辅助模型、给报告补充“哪些区域需要复核”。</p>
      </div>
      <div class="card" style="flex:1">
        <p><b>双后端一致</b><br>置信度排序：两个后端都认为变的地方，优先送人工确认。</p>
      </div>
    </div>
    <div class="hr-note" style="margin-top:12pt">
      当前定位：自监督解决的是“配准与表示”，不是替代几何量测。失败记录与改进顺序见附录。
    </div>
  </div>
  <div class="foot">
    <div class="rule"></div>
    <div class="row">
      <span class="links"><span>资料</span><b>自监督标注框架</b><b>对比学习实现</b><b>学生模型实验</b></span>
      <span class="num">12 / 14</span>
    </div>
  </div>
</div>
"""

PAGE_FAIL = f"""
<div class="page dense">
  <div class="hdr"><span class="l">坡镜智安  /  SlopeVision</span><span class="r">附录</span></div>
  <div class="title">走不通的路，更正过的说法</div>
  <div class="sub">这些尝试没有进入正文的成绩，但它们决定了技术路线的取舍，也留在了仓库里。</div>
  <div class="body">
    <h2 style="margin-top:2pt">附录 B　试过但没走通的路线</h2>
    <table>
      <tr><th style="width:26%">尝试</th><th style="width:42%">实际结果</th><th>处理方式</th></tr>
      <tr><td class="k">单用 VGGT 做量测</td><td>RMSE 7.49 mm；冲刷 −91.3%；塌陷压浅</td>
          <td>降级普查；量测默认升级版 COLMAP（1.63 mm）</td></tr>
      <tr><td class="k">原版 alpha=0 校正</td><td>斜拍裁掉 95% 画面，覆盖 37%、体积 −45.6%</td>
          <td>改宽画幅 alpha=1.0 + 交会角选对（100% / −5.6%）</td></tr>
      <tr><td class="k">原始灰度 DIS 光流</td><td>润湿反光 RMSE 29.64 mm；昼夜骤暗 U95 59.8 px</td>
          <td>局部 Z-score + 前后向门控（0.26 mm / 5.1 px）</td></tr>
      <tr><td class="k">单目单应测起伏斜坡</td><td>63.5° 掠射下受离面视差主导（r=0.80，14.98 cm）</td>
          <td>改双目 SIFT 对极+物理先验平差（降至 4.93 cm）</td></tr>
      <tr><td class="k">SimCLR“自动标注”</td><td>只学表示不产标签；随机增强破坏几何对应</td>
          <td>改为几何对应对比学习（recall@1: 1.3%→73.7%）</td></tr>
      <tr><td class="k">扩场景学生模型</td><td>24 场景 + 差分输入，全监督 0.385 &lt; 基线 0.506</td>
          <td>暂停该线，保持几何量测为对外定量主线</td></tr>
    </table>
    <h2 style="margin-top:8pt">附录 C　被我们纠正过的结论</h2>
    <table>
      <tr><th style="width:30%">旧结论</th><th style="width:38%">问题所在</th><th>更正后</th></tr>
      <tr><td class="k">“8 帧就爆显存”</td><td>基于上游旧版本的一个内存 bug</td>
          <td>修复后 16 帧仅 5.74 GB、90 s</td></tr>
      <tr><td class="k">“OPARA 误差 −2.6%”</td><td>把单场估计与两场合计真值相比</td>
          <td>实测 +99%／−45%，缺帧时间戳，不主张精度</td></tr>
      <tr><td class="k">“语义分割可用于定量”</td><td>原模型基于合成图像训练</td>
          <td>报告只作辅助参考，不参与精度结论</td></tr>
    </table>
    <h2 style="margin-top:8pt">一条路走不通的判据</h2>
    <div class="two">
      <div class="card" style="flex:1"><p><b>有独立真值对照</b><br>没有真值时只能确认“能跑”，不能确认“跑得对”。</p></div>
      <div class="card" style="flex:1"><p><b>换实现可复现</b><br>同一批数据换后端仍得同一结论，才不是偶然。</p></div>
      <div class="card" style="flex:1"><p><b>误差能归因</b><br>能说清是几何、阈值还是数据问题，才值得继续投入。</p></div>
    </div>
    <h2 style="margin-top:8pt">下一步的三个候选</h2>
    <div class="two">
      <div class="card tint" style="flex:1"><p><b>真实标定坑闭环</b><br>桌面微缩土箱 + 量杯挖坑，先补真实照片体积真值。</p></div>
      <div class="card tint" style="flex:1"><p><b>多视混合重建</b><br>融合 VGGT 弱纹理先验与 COLMAP 高精度几何。</p></div>
      <div class="card tint" style="flex:1"><p><b>便携标定框实物</b><br>刚性防水标定框 + 固定支架，增强现场演示质感。</p></div>
    </div>
    <div class="hr-note" style="margin-top:8pt">
      答辩时主动讲这一页：评委最容易追问“哪里不行”，把问题发现、算法升级与边界判断摊开，比声称“全线完美”更经得起追问。
    </div>
  </div>
  <div class="foot">
    <div class="rule"></div>
    <div class="row">
      <span class="links"><span>资料</span><b>自监督标注框架</b><b>基准与真值格式</b><b>项目 README</b></span>
      <span class="num">14 / 14</span>
    </div>
  </div>
</div>
"""


def main():
    html = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{PAGE_UPGRADE}{PAGE_DCCRP}{PAGE_BOARD}{PAGE_FLOW}{PAGE_SUP}{PAGE_FAIL}</body></html>"
    os.makedirs(OUT, exist_ok=True)
    html_path = os.path.join(OUT, "new_pages.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    pdf_path = os.path.join(OUT, "new_pages.pdf")
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
           f"--print-to-pdf={pdf_path}", "--no-first-run",
           "--user-data-dir=" + os.path.join(OUT, "chrome_profile"),
           "file:///" + html_path.replace("\\", "/").replace(" ", "%20")]
    subprocess.run(cmd, check=True, capture_output=True)
    print("rendered", pdf_path, os.path.getsize(pdf_path), "bytes")


if __name__ == "__main__":
    main()
