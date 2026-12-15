# -*- coding: utf-8 -*-
"""Build the 挑战杯 defence PDF for SlopeVision from the current repository facts."""
import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = os.path.join(ROOT, "docs", "images")
OUT = os.path.join(ROOT, "workspace", "defense", "SlopeVision-挑战杯答辩材料.docx")

NAVY = RGBColor(0x17, 0x39, 0x5C)
GREEN = RGBColor(0x2F, 0x7D, 0x4F)
GREY = RGBColor(0x5A, 0x74, 0x88)
DARK = RGBColor(0x1B, 0x2B, 0x3A)
LIGHT_BG = "EEF3F8"
HEAD_BG = "17395C"


def cn(run, name="微软雅黑"):
    """python-docx needs the eastAsia font set explicitly for CJK glyphs."""
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def para(doc, text="", size=10.5, bold=False, color=DARK, align=None, space_after=6,
         space_before=0, indent=None, line=1.5, name="宋体", italic=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    pf.line_spacing = line
    if indent is not None:
        pf.first_line_indent = Cm(indent)
    if align is not None:
        p.alignment = align
    if text:
        r = p.add_run(text)
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        r.font.color.rgb = color
        cn(r, name)
    return p


def heading(doc, text, level=1, color=NAVY, size=None, space_before=14, space_after=6):
    sizes = {1: 15, 2: 12.5, 3: 11}
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size or sizes.get(level, 11))
    r.font.color.rgb = color
    cn(r, "微软雅黑")
    if level == 1:
        # 一级标题下加一条细横线
        pPr = p._p.get_or_add_pPr()
        borders = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "3")
        bottom.set(qn("w:color"), "9DB9D0")
        borders.append(bottom)
        pPr.append(borders)
    return p


def bullet(doc, text, size=10.5, symbol="•"):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.75)
    pf.first_line_indent = Cm(-0.45)
    pf.space_after = Pt(3)
    pf.line_spacing = 1.45
    r = p.add_run(f"{symbol} ")
    r.font.size = Pt(size)
    r.font.color.rgb = GREEN
    cn(r)
    r2 = p.add_run(text)
    r2.font.size = Pt(size)
    r2.font.color.rgb = DARK
    cn(r2, "宋体")
    return p


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trPr.append(h)
    c = OxmlElement("w:cantSplit")
    trPr.append(c)


def table(doc, headers, rows, widths=None, size=9.5, header_bg=HEAD_BG, zebra=True):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.space_before = Pt(2)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        cn(r)
        shade(hdr[i], header_bg)
    _repeat_header(t.rows[0])
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci, val in enumerate(row):
            cells[ci].text = ""
            p = cells[ci].paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.line_spacing = 1.3
            r = p.add_run(str(val))
            r.font.size = Pt(size)
            r.font.color.rgb = DARK
            cn(r, "宋体")
            if ci == 0:
                r.bold = True
            if zebra and ri % 2 == 1:
                shade(cells[ci], "F7FAFC")
        trPr = cells[0]._tc.getparent().get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    return t


def figure(doc, path, width_cm, caption, before=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=Cm(width_cm))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(10)
    r = c.add_run(caption)
    r.font.size = Pt(9)
    r.font.color.rgb = GREY
    cn(r)


def callout(doc, title, text, bg="EAF3EC", bar_color=GREEN):
    """Single-cell tinted box used for key takeaways."""
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.rows[0].cells[0]
    cell.width = Cm(16.2)
    shade(cell, bg)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(10.5)
    r.font.color.rgb = bar_color
    cn(r)
    p2 = cell.add_paragraph()
    p2.paragraph_format.space_after = Pt(6)
    p2.paragraph_format.line_spacing = 1.4
    r2 = p2.add_run(text)
    r2.font.size = Pt(10)
    r2.font.color.rgb = DARK
    cn(r2, "宋体")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ------------------------------------------------------------------ document setup
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.3)
sec.top_margin = Cm(2.2)
sec.bottom_margin = Cm(2.0)

style = doc.styles["Normal"]
style.font.name = "宋体"
style.font.size = Pt(10.5)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

# ------------------------------------------------------------------ 封面
for _ in range(3):
    doc.add_paragraph()
p = para(doc, "“挑战杯”全国大学生课外学术科技作品竞赛", 12, False, GREY, WD_ALIGN_PARAGRAPH.CENTER, 4, name="微软雅黑")
p = para(doc, "参赛答辩材料", 12, False, GREY, WD_ALIGN_PARAGRAPH.CENTER, 30, name="微软雅黑")

para(doc, "坡镜智安 SlopeVision", 30, True, NAVY, WD_ALIGN_PARAGRAPH.CENTER, 6, name="微软雅黑")
para(doc, "低成本多时相视觉三维感知的边坡冲刷量化巡检系统", 15, True, GREEN,
     WD_ALIGN_PARAGRAPH.CENTER, 8, name="微软雅黑")
para(doc, "从多期照片到米制三维、再到冲淤量化与巡检报告的一体化流水线", 11, False, GREY,
     WD_ALIGN_PARAGRAPH.CENTER, 40, name="微软雅黑")

t = doc.add_table(rows=4, cols=2)
t.alignment = WD_TABLE_ALIGNMENT.CENTER
rows = [("作品类别", "科技发明制作类"), ("学科方向", "信息技术 / 水利工程（交叉）"),
        ("团队成员", "＿＿＿＿＿＿＿＿＿＿＿＿"), ("指导教师", "＿＿＿＿＿＿＿＿＿＿＿＿")]
for i, (k, v) in enumerate(rows):
    t.rows[i].cells[0].width = Cm(4.2)
    t.rows[i].cells[1].width = Cm(8.5)
    kp = t.rows[i].cells[0].paragraphs[0]
    kp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    kr = kp.add_run(k + "：")
    kr.bold = True
    kr.font.size = Pt(10.5)
    kr.font.color.rgb = DARK
    cn(kr)
    vp = t.rows[i].cells[1].paragraphs[0]
    vr = vp.add_run(v)
    vr.font.size = Pt(10.5)
    vr.font.color.rgb = DARK
    cn(vr, "宋体")

for _ in range(6):
    doc.add_paragraph()
para(doc, "开源地址 github.com/Zzz123bit/SlopeVision　·　在线演示 zzz123bit.github.io/SlopeVision",
     9.5, False, GREY, WD_ALIGN_PARAGRAPH.CENTER, 4, name="微软雅黑")
para(doc, "2026 年 12 月", 9.5, False, GREY, WD_ALIGN_PARAGRAPH.CENTER, name="微软雅黑")

doc.add_page_break()

# ------------------------------------------------------------------ 摘要
heading(doc, "摘要", 1)
para(doc, "边坡冲刷与局部坍塌的量测，目前要么依赖数十万元的激光扫描与无人机倾斜摄影，要么退回到人工插尺目测。"
          "基层单位真正缺的不是“更准的设备”，而是一套“拍得起、看得懂、说得清误差”的手段。", 10.5, indent=0.74)
para(doc, "SlopeVision 用一块印着 8 个 ArUco 标志的标定框作为物理基准，把手机或普通相机拍摄的多时相照片，"
          "重建为同一米制坐标系下的坡面，逐期生成 5 mm 高程网格，用稳定区约束高程差分测量冲刷与堆积（附 1σ 体积不确定度），"
          "识别冲沟与局部坍塌，并输出一份带可信度标注的单文件 HTML 巡检报告与实时监测看板。系统默认采用升级后的 COLMAP + 宽画幅 SGBM"
          "（纯 CPU，兼顾 100% 覆盖与毫米级精度），并保留 VGGT-1B（快速普查）及固定机位抗润湿光流高频轨，补齐两次到访之间的失稳预警盲区。", 10.5, indent=0.74)

callout(doc, "一句话概括",
        "用一块 A4 标志板把“随便拍的照片”变成米制三维，再把“米制三维”变成带误差解释的巡检数字——"
        "在千元级采集成本下，优先保证结果可复现、误差可解释，而不是宣称绝对精度。")

para(doc, "已验证的结果（均有可复现脚本）：", 10.5, bold=True, space_before=4)
bullet(doc, "合成基线：只测分析链自身误差，三个时相的冲刷体积低估 10.7%–16.6%（稳态噪声 σ = 0.38 mm）；模拟漂移下稳定区配准把末期估计从 1.51 L 恢复至 1.96 L（平面）与 2.73 L（非刚性，真值 3.16 L）。")
bullet(doc, "渲染照片双后端（每期 6 张）：升级宽画幅立体校正与交会角选对后，COLMAP + SGBM（纯 CPU，默认）共同覆盖由 37.0% 跃升至 100.0%，冲刷体积偏差由 −45.6% 降至 −5.6%（0.139 ± 0.002 L vs 真值 0.148 L），18/18 测点深度 RMSE 1.63 mm（R² = 0.928），冲沟长度 MAE 1.9 cm；同组输入下 VGGT-1B 为 100%、−91.3%、7.49 mm。")
bullet(doc, "固定机位高频光流：常规抖动基准 U95 RMSE 0.38 mm；在 42% 润湿变暗 + 反光 + 20° 斜拍 + 标志遮挡的降雨压力测试中，引入中值去高光与局部高斯 Z-score 光度归一化后，U95 RMSE 从原版 29.64 mm 降至 0.26 mm（降低 115 倍），预警 3.4 s（真值 3.3 s）。")
bullet(doc, "真实土箱激光高程（USDA Walnut Gulch Run 1）：两期共同有效覆盖 99.96%（11.66 m²）；"
            "保留原始高程差净流失 18.76 L，扣除全区中位数偏移后 5.84 L，说明结果对居中策略敏感。")
bullet(doc, "第三方野外点云（TU Dresden OPARA-1038）：预配准点云可直接进入流水线并出报告；"
            "因缺少帧时间戳，暂只确认流程可运行，不主张精度。")

para(doc, "创新点集中在三处：以标志板把任意尺度的重建校正为可比米制；以稳定区约束抑制重建漂移；"
          "以“几何 + 语义”双通道量测并给出可信度分级。系统的不足在文中同样逐条列出，包括 VGGT 压浅凹陷、"
          "覆盖率与精度的权衡、语义模型在真实图像上的精度尚未验证等。", 10.5, indent=0.74, space_before=4)

doc.add_page_break()

# ------------------------------------------------------------------ 一、现实问题
heading(doc, "一、要解决的现实问题", 1)
heading(doc, "1.1 需求：冲刷量是边坡养护的第一手指标", 2)
para(doc, "降雨冲刷导致坡面剥蚀、冲沟发育与局部坍塌，是路基边坡、堤坝、矿山排土场和校园边坡最常见的病害起点。"
          "养护单位关心三个问题：今年冲走多少土、哪一段最危险、防护措施有没有起作用。"
          "这三个问题都指向同一个量——坡面的高程变化，以及由此积分得到的体积。", 10.5, indent=0.74)

heading(doc, "1.2 现有手段的局限", 2)
table(doc,
      ["手段", "典型成本", "精度", "实际门槛"],
      [["地面三维激光扫描", "数十万元", "毫米级", "需专业培训、设备重、单次作业慢"],
       ["无人机倾斜摄影", "数万元 + 空域", "厘米级", "需飞手与空域审批，小面积不划算"],
       ["商业摄影测量软件", "万元级授权", "依赖控制点", "只给模型，不给冲刷分析与误差解释"],
       ["人工插尺 / 目测", "低", "单点、随机", "只能取点，无法积分体积，不可复现"]],
      widths=[3.6, 3.4, 2.8, 6.4])
para(doc, "对基层而言，前三种“用不起”，第四种“不够用”。空白地带很清楚："
          "有没有一种方法，用已有手机、花几百元的耗材，就能给出可复现的体积数字，并且诚实说明它有多可信。",
     10.5, indent=0.74, space_before=6)

heading(doc, "1.3 本作品的定位", 2)
para(doc, "不与专业测绘设备比绝对精度，而是回答“在单位成本下，能否得到可用且可解释的量化结果”。"
          "由此确定三条设计原则：", 10.5, indent=0.74)
bullet(doc, "尺度必须可追溯：所有结果落在标志板定义的米制坐标系里，任何一期都能复算。")
bullet(doc, "误差必须可解释：报告同时给出噪声水平、检测阈值、覆盖率与可信度告警，低于阈值的变化一律不报。")
bullet(doc, "链路必须可替换：重建后端、语义模型、分析参数都是可插拔的，便于换硬件、换场景、换算法。")

doc.add_page_break()

# ------------------------------------------------------------------ 二、总体架构
heading(doc, "二、系统总体架构", 1)
para(doc, "系统分为六层，自下而上依次是采集、重建、标定与配准、地形、分析、表达。"
          "每一层只依赖上一层的输出，因此任何一层都可以单独替换或验证。", 10.5, indent=0.74)

figure(doc, os.path.join(IMG, "framework.png"), 16.0,
       "图 1　系统总体架构：左侧为多视角输入（同时支持照片与已配准点云），中间为核心处理链，右侧为量化输出。")

heading(doc, "2.1 分层职责", 2)
table(doc,
      ["层", "职责", "关键实现"],
      [["采集层", "按时相组织多视角照片，布设标定标志", "每期一文件夹（T0_0h、T1_0.5h …），8 个 ArUco 标志贴刚性边框"],
       ["重建层", "多视角图像 → 点云", "VGGT-1B（GPU）/ COLMAP+SGBM（CPU）/ VGGT-Omega（门控权重）/ .npz 回放"],
       ["标定与配准层", "各期点云统一到米制板坐标系并互相对齐", "标志中心三角化 + Umeyama 相似变换 + 截尾 ICP + 稳定区非刚性修正"],
       ["地形层", "点云 → 坡面坐标系的规则高程网格", "RANSAC 坡面拟合、5 mm 栅格中值化、孔洞填补与平滑"],
       ["分析层", "高程差 → 冲淤量、冲沟、坍塌、风险", "稳健噪声阈值、区域过滤、骨架化、紧凑性判据、防护分区统计"],
       ["表达层", "结果 → 报告与接口", "单文件 HTML（内嵌 3D）、results.json、命令行 / REST / 网页"]],
      widths=[2.4, 5.0, 8.8])

heading(doc, "2.2 数据流：从一张照片到一个数字", 2)
para(doc, "以“两期各 12 张照片”为例，完整链路如下（括号内为实际耗时，RTX 4060 8 GB）：", 10.5, indent=0.74)
table(doc,
      ["步骤", "做什么", "输出"],
      [["① 重建", "每期 6–16 张照片输入 VGGT（或 COLMAP），得到逐像素三维点（约 33 s / 6 张）", "各期点云（任意尺度）"],
       ["② 定尺度", "检测标志中心，与其已知板坐标做 Umeyama 相似变换，解出尺度 s、旋转 R、平移 t", "米制点云 + 尺度因子"],
       ["③ 精配准", "以首期为基准做截尾 ICP；再在 DEM 上只用“稳定区”拟合低阶修正面（IRLS）", "消除重建漂移"],
       ["④ 建地形", "RANSAC 拟合坡面，建立 x 跨坡 / y 顺坡 / z 法向坐标系，栅格化为 5 mm DEM", "逐期 DEM"],
       ["⑤ 测变化", "DEM 相减得 DoD；用 1.4826·MAD 估噪声，阈值 = max(3σ, 3 mm)；过滤小连通域", "冲淤体积、深度统计"],
       ["⑥ 识特征", "骨架化提冲沟长宽；紧凑连通域 + 深度对比度判坍塌；按防护分区汇总", "冲沟、坍塌、分区对比"],
       ["⑦ 评可信", "用标志配准残差、覆盖率、稳定区噪声生成告警与可信下限", "可信度等级"],
       ["⑧ 出报告", "图表 + 三维视图 + 单文件 HTML；同时落盘 results.json 与 DEM", "巡检报告"]],
      widths=[2.2, 10.4, 3.6])

heading(doc, "2.3 双重建后端：把“不确定”变成可选项", 2)
para(doc, "同一份照片，两种重建后端给出的是两套不同的误差结构，系统把它们都保留下来：", 10.5, indent=0.74)
table(doc,
      ["后端", "原理", "优势", "劣势", "适用"],
      [["VGGT-1B", "前馈式 Transformer，一次前向直接回归逐像素三维点", "速度快（秒级）、覆盖完整、无需特征匹配", "会把窄而深的凹陷测浅；绝对尺度不稳（实测 0.83–0.88）",
        "快速普查、纹理丰富场景"],
       ["COLMAP + SGBM（默认）", "SIFT + 增量式 SfM（全局 BA）+ 宽画幅立体校正（alpha=1.0 + 垂直基线旋转）+ 交会角选对 SGBM", "几何精度高、全坡面覆盖（100%）、纯 CPU、体积 −5.6%", "纯色无纹理面易产生局部空洞",
        "正式量测、精度优先（默认）"],
       ["VGGT-Omega", "Meta 更新的一代前馈模型，支持更高分辨率", "预期精度更高", "门控权重，需申请", "后续升级"],
       [".npz 回放", "读入已配准点云，跳过重建", "可用于第三方数据与复算", "不含重建环节", "交叉验证、审计"]],
      widths=[2.8, 5.2, 3.4, 4.6, 3.2], size=9)

para(doc, "这也解释了系统为什么坚持“双后端 + 可信度标注”而不是只留一个：单后端无法区分“表面没变化”与“模型测不出来”，"
          "而两套后端给出不同结果时，恰恰暴露了需要人工复核的区域。", 10.5, indent=0.74, space_before=4)

doc.add_page_break()

# ------------------------------------------------------------------ 三、关键算法
heading(doc, "三、关键环节与算法", 1)

heading(doc, "3.1 米制尺度恢复：把任意尺度拉回可比", 2)
para(doc, "重建模型输出的点云只有相对形状，尺度是任意的。系统在土箱刚性边框上布 8 个 ArUco 标志（边长 60 mm），"
          "量测其中心坐标写入 layout.json。每次重建后：", 10.5, indent=0.74)
bullet(doc, "在全分辨率图像上亚像素检测标志角点，取对角线交点为中心；")
bullet(doc, "从点图中采样标志处的三维坐标，得到“图像—点云”对应；")
bullet(doc, "以 Umeyama 算法求解相似变换（含尺度 s），把点云映射到板坐标系；")
bullet(doc, "用配准残差 RMSE 作为该期几何质量的第一手指标，写入报告。")
para(doc, "实测中 VGGT 两期的尺度因子分别为 0.83 与 0.88，说明“绝对尺度不稳”是真实存在的，"
          "而标志板正是把它校正回来的唯一依据。", 10.5, indent=0.74, space_before=2)

heading(doc, "3.2 多时相配准：不让侵蚀区“带偏”对齐", 2)
para(doc, "两期点云即使都落到米制系，仍会残留系统性漂移。直接对整片坡面做配准，会把真实的冲刷误当成位移。"
          "系统采用两级策略：", 10.5, indent=0.74)
bullet(doc, "粗配准：以首期为基准做截尾 ICP（只取最近的一部分点对），避免侵蚀区主导拟合；")
bullet(doc, "精配准：在 DEM 上先筛出“高程差落在噪声内”的稳定区，只用稳定区拟合低阶多项式修正面（1 阶=倾斜偏移，"
            "≥2 阶=碗状/扭曲漂移），用 IRLS 稳健回归后扣除。")
para(doc, "消融实验（合成数据，真值 3.16 L）：不做修正时末期冲刷估计 1.51 L，平面修正后 1.96 L（检出全部 3 条冲沟），"
          "启用带四象限均衡保护的稳定区非刚性修正后 2.73 L，说明这一步恢复了约 1.22 L 的真实信号。", 10.5, indent=0.74, space_before=2)

heading(doc, "3.3 变化检测与不确定度：阈值与误差区间从哪里来", 2)
para(doc, "高程差（DoD）优先减去稳定区中位数以消除残余偏移（避免大面积面蚀被当作偏移误扣），再以稳定区稳健噪声 "
          "σ = 1.4826 × MAD 给出检测阈值 thr = max(3σ, 3 mm)，并按空间相关误差传播模型输出 1σ 体积不确定度（估计值 ± 区间）。"
          "阈值、噪声、不确定度与覆盖率同时呈现在报告首页。",
     10.5, indent=0.74)

heading(doc, "3.4 特征提取：冲沟与坍塌的判据", 2)
table(doc,
      ["目标", "判据", "输出"],
      [["冲沟", "侵蚀连通域骨架化，长度 = 骨架像素 × 栅格 × 1.1；宽度 = 2 × 骨架处距离变换均值；"
                "长宽比 ≥ 3 且长度 ≥ 8 cm", "每条冲沟的长、宽、均深、最大深、体积、质心"],
       ["局部坍塌", "紧凑连通域（长宽比 < 3）且最大深度 ≥ max(8 mm, 4 × 阈值)；"
                   "并要求“比周围环带中值深 ≥ 10 mm 且 ≥ 3σ”", "坍塌位置、直径、最大深度"],
       ["防护分区", "按 cfg.zones 给定的矩形分区统计侵蚀量，与对照区比对", "各区侵蚀量、减蚀率"]],
      widths=[2.6, 9.6, 4.0])
para(doc, "边界约束是实践中补上的：土箱边框与缺失数据会在 ROI 边缘产生“又深又紧凑”的假坍塌。"
          "对候选区域要求其所有像元距离无效格或 ROI 边界不小于 cfg.collapse_edge_margin，"
          "同时要求局部对比度，实测可把误检从 29 处压到 6 处（第一场降雨数据）。", 10.5, indent=0.74, space_before=4)

heading(doc, "3.5 语义分支：SlopeWatch 分割与几何的融合", 2)
para(doc, "几何判据只能回答“哪里低了”，回答不了“这是什么”。系统接入 SlopeWatch 语义分割（ONNX，"
          "OpenCV DNN 在 CPU 上推理），把多视角图像的分割结果投影到同一米制高程网格：", 10.5, indent=0.74)
bullet(doc, "每个视角的像素标签按相机位姿反投影到 DEM 栅格，先在单视角内做多数投票；")
bullet(doc, "再跨视角做严格多数投票，得到每个栅格的类别（0 其他 / 1 冲沟 / 2 坍塌 / 3 防护 / 4 未防护 / 255 未分类）；")
bullet(doc, "在两期共同覆盖区域，用后一期标签统计各类面积，并结合高程差给出各类冲淤量。")

heading(doc, "3.6 可信度与风险分级", 2)
para(doc, "系统不把“没有检出变化”等同于“安全”。当标志配准残差过大、有效标志不足 4 个、DEM 覆盖率低于 70% 或"
          "稳定区配准被跳过时，报告给出明确的告警；若同时判定为低风险，则把结论降级为“测量不可信”，"
          "而不是给出“低风险”。这条规则来自一次真实教训：某次重建的稳定区噪声只有 0.25 mm，"
          "却完全漏掉了 12 mm 的凹陷——噪声小并不等于结果可信。", 10.5, indent=0.74)

doc.add_page_break()

# ------------------------------------------------------------------ 四、验证
heading(doc, "四、验证体系与结果", 1)
para(doc, "一个量测系统最容易犯的错误，是只报告“看起来很好”的那组数据。本项目把验证拆成四层，"
          "每层回答不同的问题，并明确标注每层能证明什么、不能证明什么。", 10.5, indent=0.74)

figure(doc, os.path.join(IMG, "validation.png"), 16.0,
       "图 2　四层证据链：从“方法对不对”到“在别人的数据上灵不灵”，逐层增加真实性与不确定性。")

heading(doc, "4.1 四层结果", 2)
table(doc,
      ["层级", "数据", "证明了什么", "结果"],
      [["① 合成基线", "解析真值的 4 时相合成坡面，直接喂分析链", "分析链自身的误差下限",
        "冲刷体积低估 10.7%–16.6%（σ=0.38 mm）；冲沟 3/3、坍塌 1/1 检出"],
       ["② 渲染照片", "渲染土箱照片（6 张/期），两套后端及改造前后对比", "重建误差与立体校正升级效果",
        "VGGT：−91.3%、7.49 mm、覆盖 100%；COLMAP 原版：−45.6%、2.97 mm、覆盖 37.0%；升级默认 COLMAP：−5.6%、1.63 mm、覆盖 100.0%、R²=0.928"],
       ["③ 真实土箱", "USDA Walnut Gulch Run 1 雨前/雨后激光高程", "真实数据可处理性与方法敏感性",
        "共同覆盖 99.96%；阈值 14.75 mm；原始差 18.76 L，扣中位数 5.84 L"],
       ["④ 第三方野外", "TU Dresden OPARA-1038 预配准点云", "流程在他人数据上可运行",
        "可完成导入→分析→报告；因缺帧时间戳，不主张精度"]],
      widths=[2.8, 5.4, 4.4, 5.0], size=9)

heading(doc, "4.2 真实土箱数据的关键发现", 2)
para(doc, "Walnut Gulch 的两期激光高程图像元一致、边界明确，是难得的“与重建无关”的真值。"
          "直接相减得到 18.76 L 的净流失；但全区高程差的中位数是 −6.22 mm，说明两期扫描之间存在整体偏移。"
          "扣除中位数后净流失降到 5.84 L。", 10.5, indent=0.74)
para(doc, "这个差异不是“调参能救”的：缺少独立稳定基准时，无法判断该偏移属于真实下切还是扫描间漂移。"
          "因此本项目的结论不是“精度多高”，而是“处理真实数据的流程可用，且结果对居中策略敏感”——"
          "这一点在报告与答辩中都如实呈现。", 10.5, indent=0.74, space_before=2)

walnut_png = os.path.join(ROOT, "workspace", "defense", "walnut-run1.png")
if not os.path.isfile(walnut_png):
    from PIL import Image as _PILImage
    os.makedirs(os.path.dirname(walnut_png), exist_ok=True)
    _PILImage.open(os.path.join(IMG, "walnut-run1.webp")).save(walnut_png)
figure(doc, walnut_png, 15.5,
       "图 3　真实土箱降雨前后原始高程差（上）与扣除全区中位数后的结果（下）。")

figure(doc, os.path.join(IMG, "colmap-upgrade.png"), 16.0,
       "图 3b　COLMAP + SGBM 立体校正与像对选择升级前后对比：共同覆盖由 37.0% 升至 100.0%，体积误差由 −45.6% 降至 −5.6%，18 处测点 RMSE 降至 1.63 mm。")

heading(doc, "4.3 误差拆解：到底差在哪", 2)
para(doc, "把误差拆成“几何”与“阈值”两段，可以解释为什么 VGGT 的偏差高达 −91%：", 10.5, indent=0.74)
table(doc,
      ["运行", "原始下沉量（不做阈值）", "阈值后", "真值", "几何缺失", "阈值再吃掉"],
      [["合成（完美输入）", "3.043 L", "2.817 L", "3.156 L", "3.6%", "7.4%"],
       ["VGGT（6 张 518 px）", "0.083 L", "0.013 L", "0.148 L", "43.8%", "84.6%"],
       ["COLMAP+SGBM（原版 alpha=0）", "0.114 L", "0.080 L", "0.148 L", "22.8%", "29.8%"],
       ["COLMAP+SGBM（升级版，默认）", "0.144 L", "0.139 L", "0.148 L", "2.5%", "3.5%"]],
      widths=[4.0, 3.8, 2.6, 2.4, 2.4, 3.0])
para(doc, "读法：VGGT 先丢掉 44% 的真实下沉，剩下的又大多低于 3 mm 阈值，两段损失相乘才得到 −91%。"
          "这也说明阈值本身没有错——它在合成数据上只吃掉 10%——问题在于前端几何的信噪比。"
          "同一批照片换成 COLMAP，几何损失降到 23%。", 10.5, indent=0.74, space_before=4)

doc.add_page_break()

# ------------------------------------------------------------------ 五、优缺点
heading(doc, "五、优势与不足", 1)
heading(doc, "5.1 优势", 2)
table(doc,
      ["优势", "证据"],
      [["采集成本低，现场可操作", "手机 + A4 标志板 + 集沙槽；单期 6–16 张照片即可出报告"],
       ["结果可复现、误差可解释", "每次运行落盘 results.json 与 DEM，报告首页给出噪声、阈值、覆盖率与可信度告警"],
       ["链路可替换，不绑定单一模型", "四种重建后端可切换；语义模型可插拔（ONNX）；所有参数集中在 config"],
       ["工程完成度高", "命令行 / REST API / 网页三种入口；单文件 HTML 报告可离线分发；开源（MIT）"],
       ["诚实面对局限", "把“VGGT 压浅凹陷”“居中策略敏感”等写入文档与报告，而不是隐藏"]],
      widths=[5.4, 11.0])

heading(doc, "5.2 不足", 2)
table(doc,
      ["不足", "具体表现", "影响"],
      [["凹陷被系统性压浅", "20 mm 塌陷在 VGGT 中只测到 8–13 mm，冲刷体积常低估一半以上", "轻量场景可用，深沟与坍塌需换后端复核"],
       ["覆盖与精度难以兼得", "VGGT 覆盖 100% 但精度低；COLMAP 精度高但本例只覆盖 37%", "单一后端结果不足以支撑结论"],
       ["语义模型未经真实图像验证", "SlopeWatch 原模型基于合成图像训练", "分割结果目前只能作为辅助参考"],
       ["缺少独立尺度基准时结果敏感", "Walnut Gulch 上 18.76 L 与 5.84 L 的差别来自居中策略", "需要外部控制点或稳定区约束才能定案"],
       ["自采真实土箱验证尚未完成", "缺少带时间戳的真实照片 + 独立称重真值的完整闭环", "绝对精度尚未主张"]],
      widths=[4.2, 8.2, 4.0], size=9)

callout(doc, "双后端互补与可信度设计说明",
        "在渲染土箱基准中，VGGT-1B 的 −91.3% 体积低估清晰反映了前馈网络在局部深凹处的几何压浅特性；"
        "这正是系统默认采用宽画幅 COLMAP + SGBM 量测后端、并在每份报告中强制给出不确定度与可信度熔断告警的直接原因。",
        bg="FDF3E3", bar_color=RGBColor(0x8A, 0x53, 0x10))

doc.add_page_break()

# ------------------------------------------------------------------ 六、改进计划
heading(doc, "六、未来改进计划", 1)
para(doc, "改进分为三个时间尺度：近期解决“采得到、看得懂”，中期解决“算得准”，远期解决“用得起、可持续”。",
     10.5, indent=0.74)

heading(doc, "6.1 近期（1–2 个月，工程与采集侧）", 2)
bullet(doc, "采集规范落地：每期 12–16 张（已验证 16 帧仅占 5.74 GB 显存），环绕拍摄、固定光照、每期至少 3 个标志可见。")
bullet(doc, "EXIF 自动时间轴：直接从照片 EXIF 读取拍摄时刻，替代手工文件夹命名，使速率指标具备物理意义。")
bullet(doc, "报告“测量条件”页：把照片数、标志可见数、噪声、阈值、边界处理、时间来源集中呈现，让读者一眼判断可信度。")
bullet(doc, "失败自动降级：VGGT 显存不足或失败时自动切换 COLMAP，并在页面提示，保证现场演示不中断。")
bullet(doc, "边界与植被掩膜：用 ROI 内缩、局部对比度、可选外部掩膜抑制边框假坍塌（已从 29 处降至 6 处，继续收敛）。")

heading(doc, "6.2 中期（3–6 个月，算法侧）", 2)
table(doc,
      ["问题", "改进方案", "预期效果"],
      [["VGGT 压浅凹陷", "混合重建：VGGT 出相机位姿与稠密先验 → 用 pycolmap 做光束法平差精化 → COLMAP/SGBM 出最终几何",
        "在保留完整覆盖的同时接近 COLMAP 的深度精度"],
       ["单次前向的深度噪声", "多视深度融合：对同一栅格的多视角预测做加权中值，权重取置信度与入射角", "降低随机噪声，改善浅层冲刷检出"],
       ["模型与场景不匹配", "用自采土箱数据微调 VGGT（官方已开放训练代码），构造伪标签 + 稀疏真值监督", "提升本场景的尺度稳定性与凹陷恢复"],
       ["语义模型泛化差", "在真实坡面图像上重训/微调分割模型，并引入不确定性输出；无标签时用 SAM 类模型生成伪标签", "分割从“示意”变为“可用于统计”"],
       ["误差只有定性告警", "不确定性量化：集成预测或 MC Dropout，输出逐栅格误差条，并传播到体积积分", "报告给出“体积 ± 区间”而非单点值"]],
      widths=[3.6, 8.2, 4.6], size=9)

heading(doc, "6.3 远期（6–12 个月，系统与落地）", 2)
bullet(doc, "时序建模：把离散时相扩展为连续观测，用卡尔曼滤波或高斯过程拟合坡面演化，预测冲沟发育速率。")
bullet(doc, "边缘部署：模型量化 + ONNX/TensorRT，在 Jetson 或笔记本 CPU 上完成重建与检测，适应无网现场。")
bullet(doc, "标准化对接：输出符合水土保持监测规范的数据表与图件，便于纳入现有巡检台账。")
bullet(doc, "数据闭环：以协作单位的真实巡检数据持续回流，形成“采集—标注—微调—复测”的迭代闭环。")

heading(doc, "6.4 算法改进的优先级判断", 2)
para(doc, "按“对最终指标的影响 ÷ 实现成本”排序，未来半年的投入顺序应为：", 10.5, indent=0.74)
table(doc,
      ["优先级", "动作", "理由"],
      [["P0", "采集规范化（12–16 张/期）+ 真实土箱闭环验证", "零代码成本，直接决定能否给出绝对精度结论"],
       ["P1", "混合重建（位姿 + BA + 稠密）", "同时解决覆盖与精度，是当前最大的技术短板"],
       ["P2", "多视深度融合 + 不确定性量化", "把“压浅”从定性缺陷变成可量化的偏差修正"],
       ["P3", "语义模型重训与微调", "依赖数据积累，短期收益小于前两项"]],
      widths=[2.2, 7.4, 7.2], size=9.5)

doc.add_page_break()
heading(doc, "6.5 没有标注数据怎么办：自监督标注的验证", 2)
para(doc, "真实土箱照片没有像素级标注，语义模型也基于合成图像训练。我们没有直接训练模型，而是先回答一个更基础的问题："
          "在零人工标注的条件下，系统自己能提供多好的监督信号？已实现两条原型并量化了边界。", 10.5, indent=0.74)
para(doc, "信号来源是三样免费的几何量：同一三维点在多视角的像素对应、两期高程差、以及两个重建后端的一致性。",
     10.5, indent=0.74)
table(doc,
      ["实验", "做法", "结果"],
      [["多视对应 + 对比学习", "已知位姿把三维点投影到两视角，同点 patch 为正样本，训练 InfoNCE 编码器",
        "留出视角上的 patch 检索 recall@1：原始像素 1.3% → 编码器 73.7%（外观变化下仍 62.0%）"],
       ["几何教师 + 学生模型", "用带噪声的高程差生成伪标签（门控），训练变化分割学生，在留出场景上测 IoU",
        "伪标签学生 0.357 vs 全监督上限 0.365（保留 98%）；教师噪声大时学生 0.446 反超教师 0.368"]],
      widths=[3.6, 6.6, 6.2], size=9)
para(doc, "同时得到了两条硬约束：其一，伪标签阈值必须约为教师噪声的 3 倍——VGGT 的 7.5 mm 噪声会把阈值推到 22.5 mm，"
          "超过了土箱的全部变化幅度，因此 VGGT 不能当教师，只能用 COLMAP；其二，学生只能从图像明暗推断变化，"
          "信息量有限，干净教师 0.84 IoU 的水平它达不到。", 10.5, indent=0.74, space_before=4)
para(doc, "我们还做了一次扩规模对照：24 个训练场景、输入增加两期差分通道、训练 2000 步。结果全监督学生 0.385，仍低于训练集调参的手工差分基线（0.506）——"
          "这说明当前瓶颈在模型侧而不是标签侧：把标签换成真值、场景扩到 24 个，学生仍输给五行代码的差分阈值。", 10.5, indent=0.74, space_before=4)
para(doc, "这套框架目前的价值是“把无标注数据变成可训练信号，并量化它能走多远”，而不是已经能替代几何量测；"
          "下一步是把训练场景扩到 30 个以上并换更强骨干，目标超过手工差分基线。", 10.5, indent=0.74)

doc.add_page_break()

# ------------------------------------------------------------------ 七、监测看板
heading(doc, "七、监测看板：把量测结果交到值班员手里", 1)
para(doc, "报告给事后复盘用，看板给值班用。同一套 DEM 与差分结果驱动四个面板：三维土箱实体块体随降雨历时演化、"
          "机位图像与全场冲刷反演、速率曲线与实时预警。每次运行还在输出目录写一份自包含的 board.html（与 report.html 并列），"
          "开发时用 /live 交互演示。", 10.5, indent=0.74)
figure(doc, os.path.join(IMG, "live-board-poster.jpg"), 15.5,
       "图 4　监测看板（模拟演示）：左侧为实体块体与阶段条，右侧为机位图像、累计冲刷云图、大字指标与速率预警。")
table(doc,
      ["面板", "内容", "数据来源"],
      [["01 三维块体", "封闭网格（土面 + 岩壁），按相对初始形貌放大形变，冲刷越深土色越暗；可切换 VGGT 重建点云",
        "该时相 DEM 与初始形貌的差分"],
       ["02 相机与云图", "机位图像 + 累计冲刷云图，下方大字显示 U95、瞬时速率与累计体积", "逐帧 dod 场与指标"],
       ["03 速率与预警", "速率随播放逐段生长；状态条常驻，超阈值持续 2 s 触发红色告警", "最大下切深度的时间导数"]],
      widths=[3.2, 8.4, 4.8], size=9)
para(doc, "看板只负责呈现：块体与云图都由流水线产物驱动，演示数据标注“模拟演示 · 非实测”。逐帧重建做不到实时"
          "（VGGT 每期约 25 s），所以三维块体用关键帧 + 位移场插值。", 10.5, indent=0.74, space_before=4)

doc.add_page_break()

# ------------------------------------------------------------------ 八、固定机位位移反演
heading(doc, "八、固定机位位移反演：补上两次到访之间的盲区", 1)
para(doc, "多期照片能测毫米级体积，但两次到访之间是盲区——而失稳常发生在那段时间。这一轨用一部固定相机补上："
          "ArUco 边框给出米制尺度，逐帧单应性把画面矫正为正射图，DIS 稠密光流对首帧求累积位移，得到秒级的位移云图、U95 与速率。",
     10.5, indent=0.74)
figure(doc, os.path.join(IMG, "flow-stress-compare.png"), 15.6,
       "图 5　固定机位光流降雨压力消融（42% 润湿变暗 + 闪烁 + 水膜反光 + 20° 斜拍 + 标志遮挡）：原版 raw 失效（RMSE 29.64 mm），升级 znorm 全程贴合真值（RMSE 0.26 mm）。")
table(doc,
      ["工况与方案", "U95 RMSE", "U95 峰值（真值 28.84 mm）", "速率峰值（真值 3.04 mm/s）", "预警触发（真值 3.3 s）"],
      [["常规抖动 · 升级 znorm", "0.38 mm", "29.38 mm", "3.54 mm/s", "3.8 s"],
       ["降雨压力 · 原版 raw", "29.64 mm（失效）", "118.15 mm", "125.70 mm/s", "3.4 s（虚假尖峰）"],
       ["降雨压力 · 升级 znorm", "0.26 mm（降 115×）", "29.19 mm", "3.73 mm/s", "3.4 s"]],
      widths=[4.4, 3.0, 3.2, 3.0, 2.8], size=8.8)
para(doc, "两条轨分工：多期照片负责米制体积、冲沟长度与最大下切；固定机位负责秒级全场位移与预警。两者共用同一套 U95 与"
          "“超阈值并持续 2 s”的判据，看板可切换三套数据源（模拟演示 / 位移反演回放 /live?src=flow / 户外 RTK 实测 /live?src=dccrp）。",
     10.5, indent=0.74, space_before=4)

heading(doc, "8.2 第三方户外真实边坡 RTK 盲测与昼夜实测（DCCRP, Zenodo 21441791）", 2)
para(doc, "为检验算法在真实自然斜坡与极端昼夜照度下的有效性，引入公开数据集 DCCRP（3.4 × 9.5 m 户外植被斜坡，倾角 42.4°，自然起伏峰谷差 45.6 cm，"
          "双固定 4K 机位视距 6.96 m、掠射角 63.5°，配 CHCNAV i50 RTK 三维真值）。严格仅用首期 Epoch 1 的 14 个控制点（及自动提取的 636 对背景 SIFT）"
          "做一次性标定，在后 5 期共 65 个完全未见过的盲测 RTK 点上评测三项零机器学习改进（slopevision/stereo.py 与 flow.calc_flow_fb）：",
     10.5, indent=0.74)
figure(doc, os.path.join(IMG, "dccrp-rtk-validation.png"), 15.8,
       "图 5b　DCCRP 户外真实斜坡四维实测：65 盲测点四级几何消融、63.5° 掠射离面视差机理（r=0.80）、双目 SIFT 平差三维位移回归（R²=0.830）与昼夜 −85.9% 照度骤降误报抑制。")
table(doc,
      ["几何反演方案（仅 Epoch 1 标定 → 65 盲测点）", "坡面 2D MAE", "三维定位 MAE（中位）", "位移模长 MAE", "相关性 r / R²"],
      [["单目平面单应（flow.py 原基线）", "14.98 cm", "—", "6.30 cm", "0.763 / 0.466"],
       ["改进 1：单目 + 2.5D 基准地形射线求交", "11.83 cm（−21.0%）", "13.51 cm（10.94 cm）", "5.80 cm", "0.802 / 0.533"],
       ["对比：双目鲁棒 DLT 三角化", "5.58 cm", "6.43 cm（5.30 cm）", "3.89 cm", "0.905 / 0.802"],
       ["改进 2：双目 SIFT 对极+物理先验平差", "4.93 cm（−67.1%）", "5.87 cm（4.54 cm）", "3.37 cm", "0.918 / 0.830"]],
      widths=[5.8, 2.7, 3.3, 2.3, 2.3], size=8.6)
callout(doc, "昼夜极限实测与科学边界",
        "正午（灰度 168.8）至午夜（23.8，照度骤降 −85.9%）静止边坡实测中，启用 znorm + 双帧梯度/前后向一致性门控（改进 3）后，虚假位移 U95 由原始 59.8 px 压至 5.1 px（降幅 91.5%）。"
        "诚实边界：DCCRP 移动测杆闭环了户外三维几何与极端光照稳定性，但连续冲蚀体积仍需室内标定坑称重验证。")

doc.add_page_break()

# ------------------------------------------------------------------ 九、答辩问答
heading(doc, "九、核心技术问答", 1)


def qa(q, a):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run("问：" + q)
    r.bold = True
    r.font.size = Pt(10.5)
    r.font.color.rgb = NAVY
    cn(r)
    p2 = doc.add_paragraph()
    p2.paragraph_format.space_after = Pt(4)
    p2.paragraph_format.line_spacing = 1.45
    r2 = p2.add_run("答：" + a)
    r2.font.size = Pt(10)
    r2.font.color.rgb = DARK
    cn(r2, "宋体")


qa("20 mm 的塌陷在 VGGT 里只测到 8–13 mm，凭什么说能量化？",
   "我们正面拆解并解决了这一短板：一是误差拆解表明确指出 VGGT 压浅源于 518 px 前馈低通；"
   "二是对默认量测后端 COLMAP+SGBM 做了宽画幅立体校正（alpha=1.0 + 垂直基线旋转）与交会角像对筛选升级，"
   "在同一组 6 张照片上实现 100% 共同覆盖、冲刷体积误差 −5.6%、18 测点 RMSE 1.63 mm（R²=0.928）、坍塌深度误差 1.6 mm；"
   "三是每份报告均附 1σ 体积不确定度与可信度熔断告警，数据不可靠时拒绝给出虚假“低风险”。")
qa("VGGT 是 Meta 开源的，你们的创新在哪里？",
   "重建模型只是流水线的第一环。我们的工作是把一个“任意尺度、任意坐标系”的重建，变成可复现的米制量测："
   "标志板定尺度、稳定区约束配准、噪声阈值与可信度规则、几何与语义双通道融合、以及贯穿始终的误差标注。"
   "这些都不在 VGGT 里，也是我们在真实数据上反复调试出来的。")
qa("和激光扫描、无人机倾斜摄影比，精度差这么多，有什么意义？",
   "不比绝对精度，比单位成本下的可用性。激光单次数万元，无人机需要空域与飞手；我们的增量成本接近零。"
   "对基层单位，能每周测一次、误差说得清，比一年测一次高精度更有实际价值。")
qa("为什么有的结果 18.76 L，有的 5.84 L？",
   "这正好说明缺少独立稳定基准时，全区整体偏移无法与真实下切区分。我们没有选择“取好看的数”，"
   "而是把两种处理都列出来，并说明它们的差别来自居中策略。这也是后续要引入外部控制点的原因。")
qa("真实边坡与真实土箱的验证做完了吗？",
   "已完成两项外部实测闭环，仅剩最后一项自采体积称重：① USDA 真实土箱激光高程差分已跑通（99.96% 覆盖）；"
   "② DCCRP 户外真实自然边坡（3.4×9.5 m，CHCNAV i50 RTK 真值）已完成 65 个盲测点的三维定位（MAE 5.87 cm、中位数 4.54 cm、位移模长 r=0.918）"
   "及正午→午夜 −85.9% 照度骤降光流防误报验证（U95 压降 91.5%）；③ 室内多期照片 + 标定坑挖坑称重的 DoD 体积真值是下一步补测重点。")
qa("语义分割的准确率是多少？",
   "目前没有可引用的准确率。现用模型基于合成图像训练，在我们的真实数据上只能作为辅助参考；"
   "报告里对分割结果标注了同样的可信度提示，我们不把它当作定量结论。")
qa("现场没有 GPU 怎么办？",
   "合成演示与 COLMAP 后端都可以纯 CPU 运行；网页与报告都做过离线验证，Plotly 已内置在仓库中，断网可用。")
qa("系统能处理多大的边坡？",
   "当前面向室内土箱与小型试验坡面（约 1–12 m²），5 mm 栅格。更大范围需要提高拍摄距离与分辨率，"
   "属于中期计划中的场景扩展。")
qa("为什么会把“低风险”降级为“测量不可信”？",
   "因为曾经出现过稳定区噪声仅 0.25 mm、却完全漏掉 12 mm 凹陷的情况。噪声小并不代表结果可信，"
   "所以我们用标志残差与覆盖率做独立校验，宁可说“测不准”，也不给错误的安心感。")
qa("如果要复现你们的结果，需要做什么？",
   "仓库是开源的，README 给出了完整命令：安装依赖、启动网页或命令行、用内置样例一键复现；"
   "所有精度数字都有对应的基准脚本（bench/benchmark.py），真值格式与第三方数据来源也写在 bench/README.md 里。")
qa("没有标注数据，你们的语义模型怎么训练？",
   "没有先训练，而是先用系统自带的几何信号做自监督。两条已验证的路径：一是多视对应——同一三维点在两视角的 patch 天然是正样本，"
   "用它训练编码器后，留出视角的 patch 检索命中率从 1.3% 提到 73.7%；二是几何教师——用高程差生成伪标签训练分割学生，"
   "在学生模型上保留了 98% 的全监督水平。这条路的前提是教师足够准：COLMAP 级噪声可以当教师，VGGT 级噪声会把标注阈值推到 22.5 mm，"
   "超过土箱变化幅度，无法当教师。")
qa("自监督模型能替代几何量测吗？",
   "不能，也不应该这样定位。同一批数据上，干净教师靠几何能到 0.84 IoU，学生只看图像明暗只有 0.36——它能复制监督信号，"
   "复制不了几何测量。学生现在的定位是：几何不可用时给出近似、几何结果有疑点时做交叉验证；对外报告的数字仍以几何量测为准。")

# ------------------------------------------------------------------ 附录
heading(doc, "附录：数据来源、许可与复现", 1)
table(doc,
      ["项", "内容"],
      [["开源许可", "MIT（代码）；第三方重建代码与权重遵循各自许可"],
       ["公开数据 1", "USDA-ARS Walnut Gulch 土箱试验（CC BY 4.0），用于真实激光高程差分验证"],
       ["公开数据 2", "DCCRP 户外双目边坡 RTK 数据集（Zenodo 10.5281/zenodo.21441791，CC BY 4.0），用于 65 盲测点三维定位与昼夜光流验证"],
       ["公开数据 3", "TU Dresden OPARA-1038 跨尺度 SfM 数据集（CC BY 4.0），用于第三方点云流程验证"],
       ["在线演示", "zzz123bit.github.io/SlopeVision（四份报告：三维交互 / 照片重建 / 语义分割 / 静态版）"],
       ["代码仓库", "github.com/Zzz123bit/SlopeVision"]],
      widths=[3.0, 13.4], size=9.5)

heading(doc, "附：复现命令", 2)
for cmd in ["python -m pip install -r requirements.txt",
            "python -m uvicorn slopevision.api:app --port 8000      # 本地控制台 + /live 三数据源看板",
            "python test_synth.py                                  # 合成自检",
            "python bench/dccrp_rtk.py                             # 户外真实边坡 65 点 RTK 盲测与昼夜光流复现",
            "python bench/benchmark.py --synth --out bench/runs/synth   # 精度基准"]:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(cmd)
    r.font.name = "Consolas"
    r.font.size = Pt(9)
    r.font.color.rgb = NAVY

para(doc, "文档中的全部数字均来自仓库内可复现的脚本与已公开数据；尚未完成的验证在文中逐条标注为“待完成”。",
     9.5, False, GREY, space_before=10, name="微软雅黑")

doc.add_page_break()

# ------------------------------------------------------------------ 附录 B：失败记录
heading(doc, "附录 B：试过但没走通的路线", 1)
para(doc, "下面这些尝试没有一个进入正文的成绩里，但它们决定了技术路线的取舍。列出来是为了说明："
          "不是没遇到问题，而是每个问题都做了判断，并且把判断的依据留在了仓库里。", 10.5, indent=0.74)

table(doc,
      ["尝试", "原本期望", "实际结果", "处理方式"],
      [["单用 VGGT 做量测", "前馈重建够快、覆盖完整，直接出报告",
        "深度 RMSE 7.49 mm；冲刷量 −91.3%；20 mm 塌陷只测到 8–13 mm",
        "降级为“快速普查”后端；量测默认 COLMAP，报告强制标注可信度"],
       ["用 SimCLR 式对比学习“自动标注”", "无标签预训练就能产出标签",
        "对比学习只学表示、不产标签；随机增强还会破坏几何对应",
        "改为几何对应监督的对比学习：patch 检索 1.3% → 73.7%"],
       ["用 VGGT 当几何教师生成伪标签", "省掉 COLMAP 的 CPU 算力",
        "按 3σ 规则阈值需 22.5 mm，超过土箱全部变化，标签为空",
        "教师改用 COLMAP（3.15 mm），VGGT 只做覆盖补充"],
       ["扩场景训练学生模型（24 场景 + 差分输入）", "追平或超过手工差分基线",
        "全监督学生 0.385，手工基线 0.506",
        "暂停该线，改为“以差分为先验学残差”或改做中心线任务"],
       ["真实土箱激光高程直接相减", "直接得到净流失体积",
        "18.76 L 与扣中位数后 5.84 L 相差约 3 倍，缺少独立稳定基准",
        "两种处理都公布，说明敏感性，不主张绝对值"],
       ["第三方 OPARA 点云做精度验证", "用公开数据独立验证量测精度",
        "帧时间戳与降雨记录无法对应",
        "只主张“流程可运行”，不主张精度"],
       ["LightGlue + BA 的混合重建", "VGGT 位姿 + 光束法平差精化",
        "依赖安装与联调未完成（列为 P1）", "尚未做，写进改进计划"]],
      widths=[4.0, 4.4, 5.0, 4.0], size=8.5)

heading(doc, "附录 C：被我们纠正过的结论", 2)
para(doc, "项目过程中出现过两次基于错误口径的结论，都在核对后主动更正，并更新了文档与基准脚本。", 10.5, indent=0.74)
table(doc,
      ["旧结论", "问题所在", "更正后"],
      [["“8 帧就爆显存”", "基于上游旧版本的一个内存 bug",
        "修复后 16 帧仅 5.74 GB、90 s；默认 6 帧、可调"],
       ["“OPARA：5.50 L vs 真值 5.65 L，误差 −2.6%”", "把单场估计与两场合计真值相比",
        "实测 run1 +99%、run2 −45%，且缺帧时间戳，精度不可主张"],
       ["“语义分割结果可用于定量统计”", "原模型基于合成图像训练",
        "报告中只作辅助参考，不参与精度结论"]],
      widths=[4.6, 4.8, 8.0], size=8.5)

callout(doc, "验证口径与边界说明",
        "本页完整保留项目迭代中的未通过路线、口径更正与判断依据，"
        "确保系统对外呈现的每一项指标均附带清晰的适用边界与可复现条件。",
        bg="FDF3E3", bar_color=RGBColor(0x8A, 0x53, 0x10))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT), "bytes")
import shutil
dst_docx = os.path.join(ROOT, "docs", "slopevision-defense.docx")
shutil.copyfile(OUT, dst_docx)
print("copied to", dst_docx)
