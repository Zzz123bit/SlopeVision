# -*- coding: utf-8 -*-
"""Render the two new pages (self-supervision, failure record) in the house style of the designed PDF."""
import base64
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "workspace", "defense", "rebuild")
CHROME = os.environ.get("CHROME", r"C:\Program Files\Google\Chrome\Application\chrome.exe")
FIG_SUP = os.path.join(ROOT, "docs", "images", "selfsup-student.png")
FIG_BOARD = os.path.join(ROOT, "docs", "images", "live-board-poster.jpg")
FIG_FLOW = os.path.join(ROOT, "docs", "images", "flow-bench.png")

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
        <h3>04 输出与入口</h3>
        <p>每次运行在输出目录写 <b>board.html</b>（自包含、可离线打开），与 report.html 并列。</p>
        <p><b>/live</b> 为可交互演示；报告、命令行与 API 共用同一条分析链。</p>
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
  <div class="sub">多期照片能测毫米级体积，但两次到访之间是盲区——而失稳常发生在那段时间。固定机位 + ArUco 尺度 + 稠密光流，补上秒级位移与预警。</div>
  <div class="body">
    <figure style="width:66%;margin:0 auto">
      <img src="{img_b64(FIG_FLOW)}" alt="fixed-camera displacement benchmark">
      <div class="cap">图 8　合成基准（900 mm 土箱、已知高斯形变场、叠加手持式相机抖动）：左上反演场与右上真值场一致；右下为速率与预警触发对比。</div>
    </figure>
    <div class="two" style="margin-top:12pt">
      <div style="flex:1.02">
        <h2>一条高频轨</h2>
        <table>
          <tbody>
            <tr><td class="k">米制尺度</td><td>ArUco 边框给出毫米坐标，逐帧单应性把画面矫正为正射图</td></tr>
            <tr><td class="k">稠密位移</td><td>DIS 光流对首帧求累积位移，得到全场 U(x, y, t)（mm）</td></tr>
            <tr><td class="k">指标</td><td>ROI 内 U95，平滑求导得速率 v95(t)</td></tr>
            <tr><td class="k">预警</td><td>速率超阈值并持续 2 s 触发，与多期轨共用同一判据</td></tr>
          </tbody>
        </table>
      </div>
      <div style="flex:1">
        <h2>与多期轨的分工</h2>
        <div class="two">
          <div class="card" style="flex:1">
            <h3>低频 · 多期照片</h3>
            <p>米制体积、冲沟长度、最大下切；按次更新，精度受配准与阈值影响。</p>
          </div>
          <div class="card tint" style="flex:1">
            <h3>高频 · 固定机位</h3>
            <p>秒级全场位移与预警；只测垂直于光轴的方向，不做三维。</p>
          </div>
        </div>
      </div>
    </div>
    <h2 style="margin-top:10pt">合成基准结果</h2>
    <table>
      <thead><tr><th>指标</th><th>反演</th><th>真值</th></tr></thead>
      <tbody>
        <tr><td class="k">U95 位移峰值</td><td>29.41 mm</td><td>28.84 mm</td></tr>
        <tr><td class="k">U95 RMSE</td><td>0.39 mm</td><td>—</td></tr>
        <tr><td class="k">位移场相关系数</td><td>0.986</td><td>—</td></tr>
        <tr><td class="k">速率峰值</td><td>3.52 mm/s</td><td>3.04 mm/s</td></tr>
        <tr><td class="k">预警触发</td><td>3.8 s</td><td>3.3 s</td></tr>
      </tbody>
    </table>
    <div class="hr-note" style="margin-top:6pt">
      边界：标志必须可见；只测平面位移，不做三维；速率平滑带来约 0.5 s 滞后。当前为合成基准，真实视频采集与验证待完成。
    </div>
  </div>
  <div class="foot">
    <div class="rule"></div>
    <div class="row">
      <span class="links"><span>资料</span><b>位移反演实现</b><b>合成基准</b><b>数据采集规范</b></span>
      <span class="num">13 / 16</span>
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
      <tr><th style="width:27%">尝试</th><th style="width:47%">实际结果</th><th>处理方式</th></tr>
      <tr><td class="k">单用 VGGT 做量测</td><td>深度 RMSE 7.49 mm；冲刷量 −91.3%；20 mm 塌陷只测到 8–13 mm</td>
          <td>降级为快速普查后端，量测默认 COLMAP</td></tr>
      <tr><td class="k">SimCLR 式“自动标注”</td><td>对比学习只学表示、不产标签；随机增强还破坏几何对应</td>
          <td>改为几何对应监督的对比学习</td></tr>
      <tr><td class="k">用 VGGT 当几何教师</td><td>按 3σ 规则阈值需 22.5 mm，超过土箱全部变化，标签为空</td>
          <td>教师改用 COLMAP（3.15 mm）</td></tr>
      <tr><td class="k">扩场景训练学生模型</td><td>24 场景 + 差分输入后，全监督 0.385 仍低于手工基线 0.506</td>
          <td>暂停该线，改差分先验与中心线任务</td></tr>
      <tr><td class="k">LightGlue + BA 混合重建</td><td>依赖安装与联调未完成</td><td>列为 P1 路线，尚未做</td></tr>
    </table>
    <h2 style="margin-top:13pt">附录 C　被我们纠正过的结论</h2>
    <table>
      <tr><th style="width:30%">旧结论</th><th style="width:38%">问题所在</th><th>更正后</th></tr>
      <tr><td class="k">“8 帧就爆显存”</td><td>基于上游旧版本的一个内存 bug</td>
          <td>修复后 16 帧仅 5.74 GB、90 s</td></tr>
      <tr><td class="k">“OPARA 误差 −2.6%”</td><td>把单场估计与两场合计真值相比</td>
          <td>实测 +99%／−45%，且缺帧时间戳，不主张精度</td></tr>
      <tr><td class="k">“语义分割可用于定量”</td><td>原模型基于合成图像训练</td>
          <td>报告只作辅助参考，不参与精度结论</td></tr>
    </table>
    <h2 style="margin-top:13pt">一条路走不通的判据</h2>
    <div class="two">
      <div class="card" style="flex:1"><p><b>有独立真值对照</b><br>没有真值时只能确认“能跑”，不能确认“跑得对”。</p></div>
      <div class="card" style="flex:1"><p><b>换实现可复现</b><br>同一批数据换后端仍得同一结论，才不是训练偶然。</p></div>
      <div class="card" style="flex:1"><p><b>误差能归因</b><br>能说清是几何、阈值还是数据问题，才值得继续投入。</p></div>
    </div>
    <h2 style="margin-top:12pt">下一步的三个候选</h2>
    <div class="two">
      <div class="card tint" style="flex:1"><p><b>差分先验 + 残差学习</b><br>不从头学，只学手工差分的修正量，最可能先超过 0.506 基线。</p></div>
      <div class="card tint" style="flex:1"><p><b>多视明暗与阴影输入</b><br>把每视的光照变化作为额外通道，补上正视正射图丢失的信息。</p></div>
      <div class="card tint" style="flex:1"><p><b>改为中心线任务</b><br>从逐像素分割改为冲沟中心线与连通域，避开细边界评测。</p></div>
    </div>
    <div class="hr-note" style="margin-top:12pt">
      答辩时主动讲这一页：评委最容易追问“哪里不行”，把失败记录、旧结论的更正和判断依据摊开，
      比声称“全线成功”更经得起追问。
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
    html = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{PAGE_BOARD}{PAGE_FLOW}{PAGE_SUP}{PAGE_FAIL}</body></html>"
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
