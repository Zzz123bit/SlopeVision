# 答辩材料构建

用于重新生成 `docs/slopvision-defense.pdf`（16 页设计版）与 `docs/slopvision-defense.docx`（19 页可编辑版）。

## 文件

| 文件 | 作用 |
| --- | --- |
| `base-pages.pdf` | 不重新渲染的设计页：正文 1–11 页 + 附录「演示、数据来源与复现」（第 12 页）。这是构建的基座，**不要从最终 PDF 反向生成**，否则页面会重复。 |
| `build_pages.py` | 把新增的 4 页（监测看板、固定机位位移反演、自监督标注、失败记录）渲染成 PDF：HTML → Chrome headless `--print-to-pdf`，输出到 `workspace/defense/rebuild/new_pages.pdf`。 |
| `merge_pdf.py` | 按固定顺序拼接：基座 1–11 → 新增页 1–3 → 基座第 12 页（附录） → 新增页 4（失败记录），并把每页页脚重盖为 `/16`。输出到 `output/pdf/` 并复制到 `docs/`。 |
| `build_defense.py` | 生成 19 页可编辑 Word：正文各章 + 监测看板 + 固定机位位移反演 + 答辩问答 + 附录。输出到 `workspace/defense/`。 |

## 依赖

- Python 3.10+、`PyMuPDF`（merge）、`python-docx`（Word）
- Chrome（渲染新增页；可用环境变量 `CHROME` 覆盖路径）
- 字体：页脚用 `C:\Windows\Fonts\Dengb.ttf`（等线 Bold），可用 `FONT_BOLD` 覆盖；正文用 DengXian

## 步骤

```bash
python tools/defense/build_pages.py      # 渲染 4 页新增页
python tools/defense/merge_pdf.py        # 合并为 16 页，写入 docs/slopvision-defense.pdf
python tools/defense/build_defense.py    # 生成 Word
cp workspace/defense/SlopeVision-挑战杯答辩材料.docx docs/slopvision-defense.docx
```

`build_defense.py` 需要 `python-docx`，若系统 Python 没装，可用带该库的解释器执行。

## 当前结构（16 页）

```
1  封面
2  摘要与现实问题        7  验证体系：同一组照片，两种重建误差
3  系统总体架构          8  验证体系：四层证据与误差拆解
4  关键环节：米制标定与配准  9  验证体系：真实土箱差分对居中敏感
5  关键环节：高程差与体积   10 优势与不足
6  关键环节：几何与语义对照 11 未来改进计划
12 七、监测看板          13 八、固定机位位移反演
14 九、自监督标注         15 附录：演示、数据来源与复现
16 附录 B/C：失败记录与被纠正的结论
```

## 踩过的坑

- **基座错位**：早期版本把「合并后的成品」当基座再合并，导致自监督页重复、附录页丢失。现在基座固定为 `base-pages.pdf`（12 页），与成品解耦。
- **空白页**：新增页内容正好顶满时，节尾分页符会多出一页；调小图片宽度或精简段落后重新渲染。
- **图片路径**：各脚本都用 `ROOT` 推导相对路径，换机器只需保证仓库结构不变。
