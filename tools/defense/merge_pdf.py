# -*- coding: utf-8 -*-
"""Rebuild the defence PDF: 12 designed pages + the 5 pages rendered by build_pages.py.

Pipeline (run from the repo root):
    python tools/defense/build_pages.py      # renders new_pages.pdf (upgrade, board, flow, self-sup, failure)
    python tools/defense/merge_pdf.py        # base-pages.pdf + new pages -> 17 pages, footers re-stamped
    copy the result to docs/slopevision-defense.pdf

base-pages.pdf keeps the designed pages that are not regenerated: 11 body pages and the appendix with the
demo links and data sources (page 12). Everything after them is rendered from HTML.
"""
import os
import shutil

import fitz

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "tools", "defense", "base-pages.pdf")
NEW = os.path.join(ROOT, "workspace", "defense", "rebuild", "new_pages.pdf")
OUT = os.path.join(ROOT, "output", "pdf", "SlopeVision-挑战杯答辩材料-图文精简版-v4.pdf")
FONT = os.environ.get("FONT_BOLD", r"C:\Windows\Fonts\Dengb.ttf")
GREY = (0.298, 0.388, 0.439)

base = fitz.open(BASE)
new = fitz.open(NEW)
if len(base) < 12 or len(new) < 6:
    raise SystemExit(f"unexpected inputs: base={len(base)} new={len(new)}")

doc = fitz.open()
doc.insert_pdf(base, from_page=0, to_page=10)   # 设计版 1-11（封面 … 未来改进计划）
doc.insert_pdf(new, from_page=0, to_page=4)     # 核心算法升级；户外RTK实测；七、监测看板；八、固定机位；九、自监督标注
doc.insert_pdf(base, from_page=11, to_page=11)  # 附录：演示、数据来源与复现
doc.insert_pdf(new, from_page=5, to_page=5)     # 附录 B/C：失败记录与被纠正的结论
total = len(doc)
print("pages:", total)

font = fitz.Font(fontfile=FONT)
for i, page in enumerate(doc):
    label = f"{i + 1:02d} / {total}"
    rect = fitz.Rect(495, 792, 590, 820)
    page.add_redact_annot(rect, fill=(1, 1, 1))
    page.apply_redactions()
    w = font.text_length(label, fontsize=9)
    page.insert_font(fontname="DengBoldFoot", fontfile=FONT)
    page.insert_text((550.3 - w, 810.3), label, fontname="DengBoldFoot", fontsize=9, color=GREY)

try:
    doc.subset_fonts(verbose=False)
except Exception as exc:
    print("subset_fonts skipped:", exc)

doc.set_metadata({"title": "坡镜智安 SlopeVision — 挑战杯答辩材料（图文精简版 v4）",
                  "author": "坡镜智安 SlopeVision", "subject": "挑战杯答辩材料"})
os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT, garbage=4, deflate=True)
print("saved", OUT, os.path.getsize(OUT), "bytes")

dst = os.path.join(ROOT, "docs", "slopevision-defense.pdf")
shutil.copyfile(OUT, dst)
print("copied to", dst)
