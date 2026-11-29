# -*- coding: utf-8 -*-
"""Accuracy benchmark: run the same session through one or more reconstruction backends, compare the
pipeline's numbers against independent ground truth, and emit a table plus figures for a report.

Two modes
---------
photos (default)   real or rendered photo folders, one per epoch, plus a layout.json and a truth file:
    python bench/benchmark.py --session examples/rendered_close \
        --layout examples/rendered_close/layout.json --truth bench/truth/rendered_close.json \
        --backends vggt,colmap --out bench/runs/rendered_close

synth              no photos and no GPU: the pipeline is fed epochs straight from slopevision.synth, so no
                   reconstruction (VGGT / COLMAP) error is involved and the numbers show the *analysis
                   chain's own* error. The generator still adds 1.5 mm point noise and resamples at 3 mm,
                   so read the result as a lower bound on chain error. Also a smoke test of this harness:
    python bench/benchmark.py --synth --out bench/runs/synth

Truth file (JSON)
-----------------
    {
      "session": "rendered_close",
      "baseline": "T0_0h",
      "volume":        [{"epoch": "T1_0.5h", "erosion_L": 0.148, "method": "known excavation volume"},
                        {"epoch": "T1_0.5h", "net_loss_L": 0.120, "method": "sediment trap: 162 g dry @1.35 g/cm3"}],
      "depth_points":  [{"epoch": "T1_0.5h", "x": 0.32, "y": 0.61, "z": 0.24, "depth_mm": -18.0, "note": "ruler 1"}],
      "gullies":       [{"epoch": "T1_0.5h", "length_m": 0.42, "width_m": 0.05}],
      "collapses":     [{"epoch": "T1_0.5h", "x": 0.55, "y": 0.60, "z": 0.25, "depth_mm": -20.0}]
    }

Conventions
-----------
* `depth_mm` is a signed elevation change: **negative = surface lowered (erosion)**, positive = deposition.
* `x`, `y` and optional `z` (height of the reference point, default 0) are metres from the **board origin**, the same frame
  as layout.json. The pipeline rotates onto the fitted slope plane and re-origins the grid at the ROI corner,
  so the benchmark converts with the transform saved in dems.npz. `coord_mode` also accepts "roi" (already
  ROI-relative, as printed on the report figures) or "slope_abs".
* `erosion_L` is gross erosion. `net_loss_L` is signed erosion minus deposition over the same area and period.
  Use sediment-trap volume for net loss when the catchment and time span match the measured interval.
* Every metric whose truth entry is absent is skipped and reported as "—", never silently scored.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from slopevision import pipeline, service, synth          # noqa: E402

STAGES = [0.0, 0.35, 0.7, 1.0]                            # synthetic stages used by test_synth.py
SYNTH_EPOCHS = ["T0_0h", "T1_0.5h", "T2_1h", "T3_1.5h"]


# --------------------------------------------------------------------------- runners
def run_photos(session, layout_path, backend, out_dir, max_images, conf_pct, cell, reuse):
    """Run one backend over a photo session. Mirrors service.folder_job without the job registry."""
    if reuse and os.path.isfile(os.path.join(out_dir, "results.json")):
        with open(os.path.join(out_dir, "results.json"), encoding="utf-8") as f:
            print(f"[{backend}] reuse {out_dir}")
            return json.load(f), None
    lay = json.load(open(layout_path, encoding="utf-8"))
    cfg = {"markers": lay["markers"], **lay.get("config", {})}
    if cell:
        cfg["cell"] = cell
    kw = {}
    if backend == "vggt":
        kw = {"max_images": max_images, "conf_pct": conf_pct}
    elif backend == "colmap":
        kw = {"log": print}
    print(f"[{backend}] reconstructing {session}")
    t0 = time.time()
    eps = service.epochs_from_folder(session, backend, **kw)
    res = pipeline.run(eps, cfg, out_dir, print)
    dt = time.time() - t0
    print(f"[{backend}] done in {dt:.0f}s -> {out_dir}")
    return res, dt


def run_synth(out_dir, cell, reuse):
    """Synthetic epochs from synth: no reconstruction step, but the generator adds 1.5 mm noise of its own."""
    if reuse and os.path.isfile(os.path.join(out_dir, "results.json")):
        with open(os.path.join(out_dir, "results.json"), encoding="utf-8") as f:
            print(f"[synth] reuse {out_dir}")
            return json.load(f), None
    epochs = []
    for k, s in enumerate(STAGES):
        e = synth.make_epoch(s, seed=10 + k)
        e.update(name=SYNTH_EPOCHS[k], time_h=k * 0.5)
        epochs.append(e)
    cfg = {"markers": synth.marker_layout(), "cell": cell or 0.005}
    print("[synth] running the analysis chain on synthetic input (no reconstruction)")
    t0 = time.time()
    res = pipeline.run(epochs, cfg, out_dir, print)
    dt = time.time() - t0
    print(f"[synth] done in {dt:.0f}s -> {out_dir}")
    return res, dt


# --------------------------------------------------------------------------- truth
def synth_truth(n_features=12, n_random=6, seed=7, min_sep=0.06):
    """Ground truth for the synthetic run, straight from the generator.

    Sample points go where the change is: the deepest cells (gully floors, the collapse) plus a few
    random ones as a stable-region sanity check - a ruler in the field also goes to the erosion.
    """
    gx = np.arange(0.02, 0.98, 0.005)
    gy = np.arange(0.20, 1.20, 0.005)
    GX, GY = np.meshgrid(gx, gy)
    low1, dep1 = synth.depth_field(GX, GY, 1.0)
    order = np.argsort(-np.abs(((dep1 - low1) * 1000.0).ravel()))
    picks = []
    for k in order:
        x, y = float(GX.ravel()[k]), float(GY.ravel()[k])
        if all((x - px) ** 2 + (y - py) ** 2 >= min_sep ** 2 for px, py in picks):
            picks.append((x, y))
        if len(picks) >= n_features:
            break
    rng = np.random.default_rng(seed)
    while len(picks) < n_features + n_random:
        picks.append((float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.22, 1.15))))

    volume, depth_points, gullies, collapses = [], [], [], []
    px = np.array([p[0] for p in picks])[:, None]
    py = np.array([p[1] for p in picks])[:, None]
    for k, s in enumerate(STAGES[1:], start=1):
        name = SYNTH_EPOCHS[k]
        volume.append({"epoch": name, "erosion_L": synth.true_erosion_litres(s),
                       "method": "synth.true_erosion_litres（解析真值）"})
        low, dep = synth.depth_field(px, py, s)
        for (x, y), d in zip(picks, (dep - low)[:, 0] * 1000.0):
            depth_points.append({"epoch": name, "x": x, "y": y, "depth_mm": float(d),
                                 "note": "synthetic sample"})
        gullies.append({"epoch": name, "count": 3,
                        "note": "三条解析沟槽（x=0.18/0.42/0.80），无独立长度/宽度真值"})
        collapses.append({"epoch": name, "x": 0.62, "y": 0.55, "depth_mm": -30.0 * s,
                          "note": "解析局部坍塌"})
    return {"session": "synth", "baseline": SYNTH_EPOCHS[0], "coord_mode": "board",
            "volume": volume, "depth_points": depth_points, "gullies": gullies, "collapses": collapses}


# --------------------------------------------------------------------------- metrics
def load_dems(out_dir, res):
    z = np.load(os.path.join(out_dir, "dems.npz"))
    dems = z["dems"]
    roi = tuple(float(v) for v in z["roi"])
    cell = float(z["cell"])
    origin = np.asarray(z["origin"], float) if "origin" in z else np.zeros(3)
    R = np.asarray(z["R"], float) if "R" in z else np.eye(3)
    names = [e["name"] for e in res["epochs"]]
    return dems, roi, cell, names, origin, R


def dod(dems, names, baseline, epoch):
    """Same arithmetic as change.compare: dem1 - dem0, minus the residual global offset."""
    diff = dems[names.index(epoch)] - dems[names.index(baseline)]
    return diff - np.nanmedian(diff)


def to_roi_xy(x, y, coord_mode, roi, origin, R, z=0.0):
    """Bring a truth point into the ROI frame the DEM lives in.

    "board"    : metres from the board origin, as measured in the lab (or from the analytic model).
                 The pipeline re-origins the slope frame at the ROI corner and rotates onto the fitted
                 plane, so convert with the saved transform instead of guessing offsets.
    "roi"      : already ROI-relative, taken as is.
    "slope_abs": absolute slope-frame metres, shifted by the ROI origin.
    """
    if coord_mode == "board":
        q = (np.array([x, y, 0.0 if z is None else z], float) - origin) @ R
        return float(q[0]), float(q[1])
    if coord_mode == "slope_abs":
        return x - roi[0], y - roi[2]
    return x, y


def sample(diff, cell, x, y, coord_mode, roi, origin, R, z=0.0):
    x, y = to_roi_xy(x, y, coord_mode, roi, origin, R, z)
    col = int(np.floor(x / cell))
    row = int(np.floor(y / cell))
    if not (0 <= row < diff.shape[0] and 0 <= col < diff.shape[1]):
        return None
    v = diff[row, col]
    return None if np.isnan(v) else float(v * 1000.0)


def interval(res, epoch, baseline=None):
    for iv in res["intervals"]:
        if iv["to"] == epoch and (baseline is None or iv.get("from", baseline) == baseline):
            return iv
    return None


def depth_stats(meas, true):
    m, t = np.asarray(meas, float), np.asarray(true, float)
    if len(m) < 2:
        return {"n": int(len(m))}
    err = m - t
    ss_res = float((err ** 2).sum())
    ss_tot = float(((t - t.mean()) ** 2).sum())
    return {"n": int(len(m)), "bias_mm": float(err.mean()), "mae_mm": float(np.abs(err).mean()),
            "rmse_mm": float(np.sqrt((err ** 2).mean())),
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
            "meas": m.tolist(), "true": t.tolist()}


def score_backend(label, res, out_dir, truth, dt):
    dems, roi, cell, names, origin, R = load_dems(out_dir, res)
    baseline = truth.get("baseline") or names[0]
    coord_mode = truth.get("coord_mode", "roi")
    rows = {"label": label, "out_dir": out_dir, "roi_m": roi, "cell_m": cell,
            "runtime_s": dt, "coverage_pct": float(np.mean([e["dem_coverage_pct"] for e in res["epochs"]])),
            "volume": [], "depth": [], "detect": []}
    baseline_valid = np.isfinite(dems[names.index(baseline)])
    rows["coverage"] = [
        {"epoch": name, "common_coverage_pct": float(100 * (baseline_valid & np.isfinite(dem)).mean())}
        for name, dem in zip(names, dems)
        if name != baseline
    ]

    for v in truth.get("volume", []):
        iv = interval(res, v["epoch"], baseline)
        if iv is None:
            continue
        for group, truth_key, measured_key in (
            ("volume", "erosion_L", "erosion_vol_L"),
            ("net_loss", "net_loss_L", "net_loss_L"),
        ):
            if v.get(truth_key) is None or measured_key not in iv:
                continue
            t = float(v[truth_key])
            m = float(iv[measured_key])
            denominator = t if group == "volume" else abs(t)
            no_relative_error = float("nan") if group == "volume" else None
            rows.setdefault(group, []).append({
                "epoch": v["epoch"], "meas_L": m, "true_L": t,
                **({"err_L": m - t} if group == "net_loss" else {}),
                "err_pct": 100.0 * (m - t) / denominator if denominator else no_relative_error,
                "method": v.get("method", ""),
            })

    by_epoch = {}
    for p in truth.get("depth_points", []):
        by_epoch.setdefault(p["epoch"], {"meas": [], "true": []})
        val = sample(dod(dems, names, baseline, p["epoch"]), cell, p["x"], p["y"], coord_mode, roi, origin, R,
                     p.get("z", 0.0))
        if val is None:
            continue
        by_epoch[p["epoch"]]["meas"].append(val)
        by_epoch[p["epoch"]]["true"].append(float(p["depth_mm"]))
    for epoch, d in by_epoch.items():
        rows["depth"].append({"epoch": epoch, **depth_stats(d["meas"], d["true"])})

    for epoch in sorted({v["epoch"] for v in truth.get("volume", [])}
                        | {p["epoch"] for p in truth.get("depth_points", [])}
                        | {g["epoch"] for g in truth.get("gullies", [])}
                        | {c["epoch"] for c in truth.get("collapses", [])}):
        iv = interval(res, epoch, baseline)
        if iv is None:
            continue
        tg = [g for g in truth.get("gullies", []) if g["epoch"] == epoch]
        tc = [c for c in truth.get("collapses", []) if c["epoch"] == epoch]
        n_true_g = int(sum(int(g.get("count", 1)) for g in tg))
        n_true_c = int(sum(int(c.get("count", 1)) for c in tc))
        det_g, det_c = iv["gullies"], iv["collapses"]

        hit_c = 0
        for c in tc:
            if c.get("x") is None or c.get("y") is None:
                continue
            tx, ty = to_roi_xy(float(c["x"]), float(c["y"]), coord_mode, roi, origin, R, c.get("z", 0.0))
            for dc in det_c:
                cx, cy = dc["centroid_m"]
                tol = float(c.get("tol_m", 0.10))         # a blob's centroid moves with its 3 mm boundary
                if abs(cx - tx) <= tol and abs(cy - ty) <= tol:
                    hit_c += 1
                    break

        have_len = bool(tg) and all(g.get("length_m") is not None for g in tg)
        length_mae = (float(np.mean([abs(d["length_m"] - t["length_m"])
                                     for d, t in zip(sorted(det_g, key=lambda g: -g["length_m"]), tg)]))
                      if have_len and det_g else float("nan"))
        depth_pairs = [(d["max_depth_mm"], abs(t["depth_mm"])) for d, t in zip(det_c, tc)
                       if t.get("depth_mm") is not None]
        depth_err = float(np.mean([abs(a - b) for a, b in depth_pairs])) if depth_pairs else float("nan")

        rows["detect"].append({
            "epoch": epoch,
            "gullies_meas": len(det_g), "gullies_true": n_true_g,
            "collapse_meas": len(det_c), "collapse_true": n_true_c, "collapse_hits": hit_c,
            "gully_len_mae_m": length_mae, "collapse_depth_err_mm": depth_err})
    return rows


# --------------------------------------------------------------------------- tables
def fmt(v, nd=2, unit=""):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.{nd}f}{unit}"


def mean_absolute_volume_error(row, group):
    errors = [abs(v["err_pct"]) for v in row.get(group, ()) if v["err_pct"] is not None and np.isfinite(v["err_pct"])]
    return float(np.mean(errors)) if errors else None


def write_tables(rows, out_dir):
    lines = ["# 精度对比（benchmark）", "",
             f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}", ""]

    has_net_loss = any(r.get("net_loss") for r in rows)
    headings = [("volume", "## 1. 冲刷体积")]
    if has_net_loss:
        lines += ["## 1. 体积", ""]
        headings = [("volume", "### 冲刷体积"), ("net_loss", "### 净流失量")]
    for group, heading in headings:
        if has_net_loss and not any(r.get(group) for r in rows):
            continue
        net_column = "差值 (L) | " if group == "net_loss" else ""
        lines += [heading, "", f"| 后端 | 时相 | 实测 (L) | 真值 (L) | {net_column}相对误差 | 真值来源 |",
                  "|---|---|---|---|---|---|---|" if net_column else "|---|---|---|---|---|---|"]
        for r in rows:
            for v in r.get(group, ()):
                difference = f"{fmt(v['err_L'], 3)} | " if net_column else ""
                lines.append(f"| {r['label']} | {v['epoch']} | {fmt(v['meas_L'], 3)} | {fmt(v['true_L'], 3)} | "
                             f"{difference}{fmt(v['err_pct'], 1, '%')} | {v['method'] or '—'} |")
        if has_net_loss:
            lines.append("")

    lines += ["", "## 2. 深度（测点对比）", "",
              "| 后端 | 时相 | 测点 n | 偏差 (mm) | MAE (mm) | RMSE (mm) | R² |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        for d in r["depth"]:
            lines.append(f"| {r['label']} | {d['epoch']} | {d.get('n', 0)} | {fmt(d.get('bias_mm'))} | "
                         f"{fmt(d.get('mae_mm'))} | {fmt(d.get('rmse_mm'))} | {fmt(d.get('r2'), 3)} |")

    lines += ["", "## 3. 特征检出", "",
              "| 后端 | 时相 | 冲沟 (检出/真值) | 冲沟长度 MAE | 坍塌 (检出/真值/命中) | 坍塌深度误差 |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        for d in r["detect"]:
            lines.append(f"| {r['label']} | {d['epoch']} | {d['gullies_meas']}/{d['gullies_true']} | "
                         f"{fmt(d['gully_len_mae_m'], 3)} m | "
                         f"{d['collapse_meas']}/{d['collapse_true']}/{d['collapse_hits']} | "
                         f"{fmt(d['collapse_depth_err_mm'], 1)} mm |")

    volume_headings = "冲刷体积误差 | 净流失量误差 | " if has_net_loss else "体积误差 | "
    lines += ["", "## 4. 总览", "", f"| 后端 | DEM 覆盖率 | 耗时 (s) | {volume_headings}深度 RMSE |",
              "|---|---|---|---|---|---|" if has_net_loss else "|---|---|---|---|---|"]
    for r in rows:
        erosion_error = fmt(mean_absolute_volume_error(r, "volume"), 1, "%")
        net_loss_error = f"{fmt(mean_absolute_volume_error(r, 'net_loss'), 1, '%')} | " if has_net_loss else ""
        dr = [d["rmse_mm"] for d in r["depth"] if d.get("rmse_mm") is not None]
        lines.append(f"| {r['label']} | {fmt(r['coverage_pct'], 1, '%')} | "
                     f"{fmt(r['runtime_s'], 0)} | {erosion_error} | {net_loss_error}"
                     f"{fmt(np.mean(dr), 2, ' mm') if dr else '—'} |")
    if any(r.get("coverage") for r in rows):
        lines += ["", "## 5. 与基准期共同 DEM 覆盖率", "",
                  "| 后端 | 时相 | 共同有效网格占比 |", "|---|---|---|"]
        for r in rows:
            for c in r.get("coverage", ()):
                lines.append(f"| {r['label']} | {c['epoch']} | {fmt(c['common_coverage_pct'], 1, '%')} |")
    lines.append("")
    open(os.path.join(out_dir, "table.md"), "w", encoding="utf-8").write("\n".join(lines))
    return lines


def write_csv(rows, out_dir):
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["backend", "kind", "epoch", "metric", "measured", "truth", "error", "unit"])
        for r in rows:
            for group, metric in (("volume", "erosion_L"), ("net_loss", "net_loss_L")):
                for v in r.get(group, ()):
                    w.writerow([r["label"], "volume", v["epoch"], metric, v["meas_L"], v["true_L"], v["err_pct"], "%"])
                    if group == "net_loss":
                        w.writerow([r["label"], "volume", v["epoch"], "net_loss_diff_L", "", "", v["err_L"], "L"])
            for d in r["depth"]:
                for k in ("bias_mm", "mae_mm", "rmse_mm", "r2"):
                    if k in d:
                        w.writerow([r["label"], "depth", d["epoch"], k, d[k], "", "", "mm"])
            for d in r["detect"]:
                w.writerow([r["label"], "detect", d["epoch"], "gullies", d["gullies_meas"],
                            d["gullies_true"], "", "count"])
                w.writerow([r["label"], "detect", d["epoch"], "collapses", d["collapse_meas"],
                            d["collapse_true"], d["collapse_hits"], "count"])
            for c in r.get("coverage", ()):
                w.writerow([r["label"], "coverage", c["epoch"], "common_coverage_pct",
                            c["common_coverage_pct"], "", "", "%"])


def write_xlsx(rows, out_dir):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except Exception:
        print("openpyxl not installed; skipping xlsx")
        return
    wb = Workbook()
    ws = wb.active
    ws.title = "总览"
    has_net_loss = any(r.get("net_loss") for r in rows)
    groups = [("volume", "体积", "体积误差 %")]
    if has_net_loss:
        groups = [("volume", "体积", "冲刷体积误差 %"), ("net_loss", "净流失量", "净流失量误差 %")]
    ws.append(["后端", "DEM 覆盖率 %", "耗时 s", *[heading for _, _, heading in groups], "深度 RMSE mm", "备注"])
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        volume_errors = [mean_absolute_volume_error(r, group) for group, _, _ in groups]
        dr = [d["rmse_mm"] for d in r["depth"] if d.get("rmse_mm") is not None]
        ws.append([r["label"], r["coverage_pct"], r["runtime_s"], *volume_errors,
                   float(np.mean(dr)) if dr else None, r["out_dir"]])
    for group, sheet_name, _ in groups:
        if has_net_loss and not any(r.get(group) for r in rows):
            continue
        ws2 = wb.create_sheet(sheet_name)
        net_heading = ["差值 L"] if group == "net_loss" else []
        ws2.append(["后端", "时相", "实测 L", "真值 L", *net_heading, "误差 %", "真值来源"])
        for r in rows:
            for v in r.get(group, ()):
                difference = [v["err_L"]] if net_heading else []
                ws2.append([r["label"], v["epoch"], v["meas_L"], v["true_L"], *difference, v["err_pct"], v["method"]])
    ws3 = wb.create_sheet("深度")
    ws3.append(["后端", "时相", "n", "偏差 mm", "MAE mm", "RMSE mm", "R2"])
    for r in rows:
        for d in r["depth"]:
            ws3.append([r["label"], d["epoch"], d.get("n", 0), d.get("bias_mm"), d.get("mae_mm"),
                        d.get("rmse_mm"), d.get("r2")])
    if any(r.get("coverage") for r in rows):
        coverage_sheet = wb.create_sheet("共同覆盖率")
        coverage_sheet.append(["后端", "时相", "共同有效网格 %"])
        for r in rows:
            for c in r.get("coverage", ()):
                coverage_sheet.append([r["label"], c["epoch"], c["common_coverage_pct"]])
    wb.save(os.path.join(out_dir, "accuracy.xlsx"))


# --------------------------------------------------------------------------- figures
def setup_font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def write_figures(rows, out_dir):
    if not any(r["volume"] or r.get("net_loss") or r["depth"] for r in rows):
        return []
    plt = setup_font()
    made = []
    colors = ["#2f6c95", "#3f8b62", "#a4532f", "#6b4c9a"]

    # 1) measured vs truth volume, grouped by epoch
    for group, title, filename in (
        ("volume", "冲刷体积", "fig_volume.png"),
        ("net_loss", "净流失量", "fig_net_loss.png"),
    ):
        epochs = sorted({v["epoch"] for r in rows for v in r.get(group, ())})
        if not epochs:
            continue
        fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
        width = 0.8 / (len(rows) + 1)
        x = np.arange(len(epochs))
        truth_vals = []
        for e in epochs:
            t = next((v["true_L"] for r in rows for v in r.get(group, ()) if v["epoch"] == e), np.nan)
            truth_vals.append(t)
        ax.bar(x - 0.4 + width / 2, truth_vals, width, label="真值", color="#9aa7b4")
        for i, r in enumerate(rows):
            vals = [next((v["meas_L"] for v in r.get(group, ()) if v["epoch"] == e), np.nan) for e in epochs]
            ax.bar(x - 0.4 + width * (i + 1.5), vals, width, label=r["label"], color=colors[i % len(colors)])
        ax.set_xticks(x)
        ax.set_xticklabels(epochs)
        ax.set_ylabel(f"累计{title} (L)")
        ax.set_title(f"{title}：实测 vs 独立真值")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.25)
        fig.tight_layout()
        p = os.path.join(out_dir, filename)
        fig.savefig(p)
        plt.close(fig)
        made.append(p)

    # 2) depth scatter, measured vs true, one series per backend
    fig, ax = plt.subplots(figsize=(5.4, 5.0), dpi=160)
    drew = False
    allv = []
    for i, r in enumerate(rows):
        m = [v for d in r["depth"] for v in d.get("meas", [])]
        t = [v for d in r["depth"] for v in d.get("true", [])]
        if not m:
            continue
        drew = True
        allv += m + t
        rmse = float(np.sqrt(np.mean((np.array(m) - np.array(t)) ** 2)))
        ax.scatter(t, m, s=26, alpha=.8, label=f"{r['label']}  (RMSE {rmse:.1f} mm)",
                   color=colors[i % len(colors)], edgecolor="white", linewidth=.4)
    if drew:
        lo = min(allv) * 1.1
        hi = max(allv) * 1.1
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1")
        ax.set_xlabel("真值高程变化 (mm，负=侵蚀)")
        ax.set_ylabel("实测高程变化 (mm)")
        ax.set_title("测点深度：实测 vs 真值")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.25)
        fig.tight_layout()
        p = os.path.join(out_dir, "fig_depth.png")
        fig.savefig(p)
        made.append(p)
    plt.close(fig)

    # 3) summary bars: mean absolute relative volume errors and depth RMSE
    if rows:
        volume_groups = [("volume", "体积相对误差")]
        if any(r.get("net_loss") for r in rows):
            volume_groups = [("volume", "冲刷体积相对误差"), ("net_loss", "净流失量相对误差")]
            volume_groups = [(group, title) for group, title in volume_groups if any(r.get(group) for r in rows)]
        panels = [
            ([mean_absolute_volume_error(r, group) for r in rows], title, "%")
            for group, title in volume_groups
        ]
        dr = [
            [d["rmse_mm"] for d in r["depth"] if d.get("rmse_mm") is not None]
            for r in rows
        ]
        panels.append(([float(np.mean(values)) if values else None for values in dr], "深度 RMSE", "mm"))
        fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.8), dpi=160)
        labels = [r["label"] for r in rows]
        for ax, (vals, title, unit) in zip(axes, panels):
            xs = np.arange(len(labels))
            ax.bar(xs, [np.nan if v is None else v for v in vals],
                   color=[colors[i % len(colors)] for i in range(len(labels))])
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, fontsize=9)
            ax.set_title(f"{title}（{unit}，越低越好）")
            ax.grid(axis="y", alpha=.25)
            for i, v in enumerate(vals):
                if v is not None:
                    ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        p = os.path.join(out_dir, "fig_summary.png")
        fig.savefig(p)
        plt.close(fig)
        made.append(p)
    return made


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="SlopeVision backend accuracy benchmark")
    ap.add_argument("--session", help="session folder: one sub-folder of photos per epoch")
    ap.add_argument("--layout", help="layout.json with the marker coordinates")
    ap.add_argument("--truth", help="ground-truth json (see the module docstring)")
    ap.add_argument("--backends", default="vggt,colmap", help="comma separated: vggt,colmap,omega")
    ap.add_argument("--out", required=True, help="output folder for this benchmark run")
    ap.add_argument("--synth", action="store_true", help="run on perfect synthetic input instead of photos")
    ap.add_argument("--max-images", type=int, default=6, help="VGGT: photos per epoch")
    ap.add_argument("--conf-pct", type=float, default=0.0, help="VGGT: confidence percentile filter")
    ap.add_argument("--cell", type=float, default=None, help="DEM cell size in metres (default: from layout)")
    ap.add_argument("--reuse", action="store_true", help="reuse results.json in each backend folder")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    if args.synth:
        truth = args.truth and json.load(open(args.truth, encoding="utf-8")) or synth_truth()
        res, dt = run_synth(os.path.join(args.out, "synth"), args.cell, args.reuse)
        rows = [score_backend("合成数据（无重建误差）", res, os.path.join(args.out, "synth"), truth, dt)]
    else:
        if not (args.session and args.layout and args.truth):
            ap.error("--session, --layout and --truth are required unless --synth is used")
        truth = json.load(open(args.truth, encoding="utf-8"))
        rows = []
        for backend in [b.strip() for b in args.backends.split(",") if b.strip()]:
            out_dir = os.path.join(args.out, backend)
            os.makedirs(out_dir, exist_ok=True)
            res, dt = run_photos(args.session, args.layout, backend, out_dir,
                                 args.max_images, args.conf_pct, args.cell, args.reuse)
            rows.append(score_backend(backend, res, out_dir, truth, dt))

    with open(os.path.join(args.out, "benchmark.json"), "w", encoding="utf-8") as f:
        json.dump({"truth": truth, "rows": rows}, f, ensure_ascii=False, indent=1, default=str)
    write_csv(rows, args.out)
    write_xlsx(rows, args.out)
    lines = write_tables(rows, args.out)
    figs = write_figures(rows, args.out)

    print("\n" + "\n".join(lines))
    print("\nfigures:", ", ".join(os.path.basename(p) for p in figs) or "none")
    print("written to", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
