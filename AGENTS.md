# SlopeVision Agent 工程规范（Orca 双引擎：Codex + Gemini）

本文件适用于在本仓库及其任意 Orca Git Worktree 中运行的 Agent（`codex` 与 `antigravity` / Gemini）。开始修改代码前请先遵守以下约束。

---

## 1. 本地运行环境（Windows）
- **Python 解释器**：`D:\anacondada\ana\python.exe`（Python 3.12.7，已预装 `pycolmap`、`torch+cu126`、可编辑 `vggt`、`PyMuPDF`、`python-docx`、`openpyxl`）。
- **OpenMP 环境变量**：运行任何调用 PyTorch / OpenCV / pycolmap 的命令前必须设置 `$env:KMP_DUPLICATE_LIB_OK='TRUE'`（使用 `.\scripts\orca_verify.ps1` 会自动处理）。
- **端口隔离（严禁硬编码 8000）**：每个 Worktree 由 `scripts/orca_setup.ps1` 分配独立端口并写入 `.orca-port`（主仓保留 `8000`，子 Worktree 为 `8001–8099`）。启动服务请使用：
  ```powershell
  .\scripts\orca_verify.ps1 -Tier Serve
  ```
- **目录所有权**：
  - `data/` 为跨 Worktree 共享的**只读大数据集目录**（含 DCCRP、后续自采照片），**严禁原地修改或删除其中文件**。
  - `workspace/`、`output/`、`bench/runs/` 为当前 Worktree 独立输出目录，可安全写入。

---

## 2. 五泳道文件边界（避免并发 Worktree 冲突）

| 分支/Worktree 前缀 | 负责范围 | 推荐引擎 |
| --- | --- | --- |
| `algo/*` | `slopevision/recon*.py`, `align.py`, `register.py`, `dem.py`, `change.py`, `semantic.py`, `config.py`, `pipeline.py`, `test_*.py` | `codex` 实现 → `antigravity` (Gemini) 交叉审校 |
| `flow/*` | `slopevision/flow.py`, `stereo.py`, `bench/flow_demo.py`, `bench/dccrp_rtk.py`, `test_upgrades.py` | `codex` 实现 → `antigravity` (Gemini) 审校 |
| `web/*` | `slopevision/api.py`, `service.py`, `live.py`, `board.py`, `viewer3d.py`, `web/index.html`, `web/live.html` | `antigravity` (Gemini) 实现与浏览器验收 → `codex` 测 API |
| `exp/*` | `bench/benchmark.py`, `bench/truth/*`, `bench/from_sfm_clouds.py`, `check_photos.py`, `docs/真实土箱数据.md`, `docs/数据采集规范.md` | `codex` 跑数 + `antigravity` 核验结论 |
| `release/*` | `web/recon.html`, `docs/demo-*.html`, `docs/index.html`, `docs/images/*`, `tools/defense/*`, `docs/slopevision-defense.pdf/.docx`, `README.md` | `antigravity` (Gemini) 对齐口径 + 串行重建脚本 |

---

## 3. 分级验证与精度红线（提交前按改动等级必跑）

一键脚本：`.\scripts\orca_verify.ps1 -Tier L0|L1|L2|Serve`

| 等级 | 触发范围 | 必跑命令 | 通过红线 |
| --- | --- | --- | --- |
| **L0 秒级单测** | 任何代码改动（< 5s） | `.\scripts\orca_verify.ps1 -Tier L0` | `test_visual_semantic.py` + `test_upgrades.py` 全部 PASS |
| **L1 合成+光流** | 改动 `slopevision/` 算法或配置（~30s） | `.\scripts\orca_verify.ps1 -Tier L1` | `test_synth.py` 断言全过；`test_drift.py` 稳定区正常；`bench/flow_demo.py --stress` 的 `znorm` U95 RMSE ≤ **0.35 mm** |
| **L2 CPU 实景/RTK** | 改动 `recon_colmap.py`、`align.py`、`register.py`、`stereo.py`、`flow.py`（~1–2 min） | `.\scripts\orca_verify.ps1 -Tier L2` | COLMAP 共同覆盖 = **100%**、体积偏差 ∈ **[-8%, +8%]**、深度 RMSE ≤ **1.80 mm**；DCCRP 双目 3D MAE ≤ **6.0 cm**、昼夜 U95 ≤ **6.0 px** |
| **L3 单 GPU 关卡** | 改动 `vggt`、`live_recon.py` 或 `release/*` 全量重建 | `python test_vggt_e2e.py` 或 `python bench/build_recon_demo.py` | **本机 RTX 4060 仅 8 GB 显存，全机一次只允许 1 个 GPU 任务！** 纯前端/WebGL2 调试请传 `python bench/build_recon_demo.py --no-vggt` |

---

## 4. 前端与 WebGL2 视觉验收规范（`web/*` 与 `release/*`）
1. 用 `.\scripts\orca_verify.ps1 -Tier Serve` 启动本 Worktree 专属端口服务，并通过 `orca ports --json` 确认监听地址。
2. 用 Orca 内置浏览器分屏打开页面检查：`orca browser tab create --url "http://127.0.0.1:<PORT>/recon" --split right --json`（依次覆盖 `/`、`/live`、`/live?src=dccrp`、`/recon`）。
3. 验收必查：`orca browser console --limit 50` 确认 **0 JS/WebGL2 报错**；`orca browser network --limit 50` 确认 **零外链依赖**（支持现场断网演示）；保存 `screenshot` 作为汇报证据。
4. 若用户在页面留下批注，先调用 `orca browser tab annotations` 读取再修改。

---

## 5. 严禁触碰的硬红线
1. **大产物单口重建**：非 `release/*` 分支严禁重新生成或提交 `docs/demo-*.html`、`web/recon.html`、`docs/slopevision-defense.pdf`、`docs/slopevision-defense.docx`。
2. **答辩基座保护**：`tools/defense/base-pages.pdf` 是固定 12 页设计基座，**绝对禁止**从最终 `docs/slopevision-defense.pdf` 反向生成。重编答辩材料必须严格按 `tools/defense/build_pages.py` → `merge_pdf.py` → `build_defense.py` 顺序执行。
3. **不直接脏改 `main`**：所有功能开发与实验都在 Orca Worktree 完成；每个关键节点用 `orca worktree set --worktree active --comment "<进展与关键指标>" --json` 同步卡片状态。
