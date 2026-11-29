# -*- coding: utf-8 -*-
"""Add a floating "back to the report collection" link to published report files.

The generated reports are standalone single-file HTML with no navigation. When several of them are served
from one site, a reader who lands on a report has no way back to the index. This inserts a small fixed pill
(print-hidden) at the top of the document, and is idempotent: files that already carry the marker are left
alone.

    python bench/link_reports.py --dir docs --target "index.html#demos"

Reports generated later can carry the link themselves: pass `report_home_url` in the run config and
`viz.write_report` will emit the same markup.
"""
import argparse
import glob
import os

MARKER = 'class="sv-home"'

PILL = (
    '<style>@media print{{.sv-home{{display:none}}}}</style>'
    '<a class="sv-home" href="{target}" title="返回演示集" '
    'style="position:fixed;left:12px;bottom:12px;z-index:9999;background:#17395c;color:#fff;'
    'text-decoration:none;font:13px/1 Microsoft YaHei,Segoe UI,Arial;padding:9px 13px;border-radius:20px;'
    'box-shadow:0 2px 10px rgba(0,0,0,.25)">← 演示集</a>'
)


def inject(path, target):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    if MARKER in src[:4000]:
        return False
    head_end = src.find("\n")
    insert_at = head_end + 1 if head_end > 0 else 0
    out = src[:insert_at] + PILL.format(target=target) + "\n" + src[insert_at:]
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="docs", help="folder holding the published report html files")
    ap.add_argument("--target", default="index.html#demos", help="href of the collection page")
    ap.add_argument("--pattern", default="report-*.html")
    args = ap.parse_args()
    changed = 0
    for p in sorted(glob.glob(os.path.join(args.dir, args.pattern))):
        if inject(p, args.target):
            changed += 1
            print(f"linked  {os.path.basename(p)}")
        else:
            print(f"skipped {os.path.basename(p)} (already linked)")
    print(f"{changed} file(s) updated")


if __name__ == "__main__":
    main()
