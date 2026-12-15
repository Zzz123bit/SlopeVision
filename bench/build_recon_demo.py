# -*- coding: utf-8 -*-
"""Build the 60fps native WebGL2 3D Reconstruction Studio pages for both GitHub Pages and local /recon.

Runs the real `examples/rendered_close` photos (T0_0h, T1_0.5h; 6 views each) through COLMAP+SGBM
(metric alignment, real camera frustums, photo thumbnails, registered DoD ΔZ) and optionally adds
VGGT-1B T1_0.5h in the exact same metric slope frame for 60fps side-by-side backend comparison.

Outputs:
  - docs/demo-recon3d.html  (standalone zero-dependency GitHub Pages showcase)
  - web/recon.html          (local FastAPI /recon studio with instant local-folder 3D reconstruction)
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from slopevision import align, change, dem, pipeline, recon, register, semantic, service, viewer3d
from slopevision.config import make_config


def build_scenes(max_points=120000, include_vggt=True):
    ex_root = ROOT / "examples" / "rendered_close"
    layout = service.load_layout(str(ex_root / "layout.json"))
    cfg = make_config({"markers": layout["markers"], **layout.get("config", {})})

    print("[1/3] Reconstructing examples/rendered_close with COLMAP+SGBM (CPU)...")
    eps = service.epochs_from_folder(str(ex_root), backend="colmap", log=lambda m: print("  ", m))
    eps = sorted(eps, key=lambda e: (e.get("time_h") is None, e.get("time_h") or 0))

    prep = [pipeline.prepare_epoch(eps[0], cfg)]
    for ep in eps[1:]:
        prep.append(pipeline.prepare_epoch(ep, cfg, baseline_board=prep[0]["board"]))

    frame, roi = dem.setup_frame(prep[0]["board"], cfg)
    dems = [dem.rasterize(dem.to_slope(p["board"], frame), roi, cfg["cell"], cfg["min_pts"], cfg["z_gate"],
                          cfg.get("dem_stat", "median")) for p in prep]
    regs = [None]
    for i in range(1, len(dems)):
        dems[i], rinfo = register.refine(dems[0], dems[i], cfg, roi)
        regs.append(rinfo)

    cmps, intervals = [], []
    for i in range(1, len(prep)):
        reg_i = regs[i] or {}
        st_mask = reg_i.get("stable_mask") if not reg_i.get("skipped") else None
        c = change.compare(dems[0], dems[i], cfg, stable_mask=st_mask)
        c["zones"] = change.zone_stats(c, cfg, roi)
        c["labels"] = semantic.build_labels(c, cfg)
        c["fusion"] = semantic.fuse(c, c["labels"], cfg)
        c["risk"], c["risk_reasons"] = change.risk_level(c, prep[i]["time_h"] - prep[0]["time_h"])
        c["confidence"] = change.assess_confidence(c, prep[0]["align"], prep[i]["align"], regs[i], cfg)
        cmps.append(c)
        intervals.append(pipeline.summarise(c, prep[0]["name"], prep[i]["name"], prep[i]["time_h"] - prep[0]["time_h"]))

    results = {
        "epochs": [{"name": p["name"], "time_h": p["time_h"], "align": p["align"],
                    "dem_coverage_pct": float(100 * (~np.isnan(dems[i])).mean())} for i, p in enumerate(prep)],
        "intervals": intervals,
    }
    scenes = viewer3d.build_pipeline_scenes(prep, dems, cmps, frame, roi, cfg, results, max_points=max_points)
    scenes[0]["label"] = "T0 基准期 · COLMAP"
    scenes[1]["label"] = "T1 冲刷后 · COLMAP (默认)"
    scenes[1]["initColorMode"] = 0  # open in vivid photo-true RGB, ΔZ one click away!

    if include_vggt:
        try:
            import torch
            if torch.cuda.is_available():
                print("[2/3] Adding VGGT-1B (GPU) comparison scene on T1_0.5h...")
                v_ep = recon.reconstruct_vggt(str(ex_root / "T1_0.5h"), max_images=6, conf_pct=0, max_width=518)
                v_ep.update(name="T1_0.5h", time_h=0.5)
                vp = pipeline.prepare_epoch(v_ep, cfg, baseline_board=prep[0]["board"])
                v_dem = dem.rasterize(dem.to_slope(vp["board"], frame), roi, cfg["cell"], cfg["min_pts"], cfg["z_gate"],
                                      cfg.get("dem_stat", "median"))
                v_dem, v_reg = register.refine(dems[0], v_dem, cfg, roi)
                v_st = v_reg.get("stable_mask") if not v_reg.get("skipped") else None
                v_cmp = change.compare(dems[0], v_dem, cfg, stable_mask=v_st)

                cx, cy = 0.5 * (roi[0] + roi[1]), 0.5 * (roi[2] + roi[3])
                shift = np.array([cx, cy, 0.0], dtype=np.float64)
                Ps = dem.to_slope(vp["board"], frame)
                v_dz = viewer3d.sample_point_dz_mm(Ps, v_cmp.get("diff"), roi, cfg["cell"])
                v_cams = []
                for c in (vp.get("cameras") or []):
                    ps = dem.to_slope(np.asarray(c["pos"], dtype=np.float64).reshape(1, 3), frame)[0] - shift
                    v_cams.append({
                        "name": c.get("name", ""), "thumb": c.get("thumb", ""),
                        "pos": ps.tolist(),
                        "right": (np.asarray(c["right"], dtype=np.float64) @ frame["R"]).tolist(),
                        "down": (np.asarray(c["down"], dtype=np.float64) @ frame["R"]).tolist(),
                        "forward": (np.asarray(c["forward"], dtype=np.float64) @ frame["R"]).tolist(),
                    })
                scenes.append(viewer3d.pack_scene(
                    scene_id="epoch_1_vggt",
                    label="T1 普查 · VGGT-1B 对比",
                    pts=(Ps - shift).astype(np.float32),
                    rgb=vp.get("colors"),
                    conf=vp.get("conf"),
                    dz_mm=v_dz,
                    cameras=v_cams,
                    markers=scenes[1]["markers"],
                    roi_box=scenes[1]["roiBox"],
                    metrics=[
                        {"k": "DEM 覆盖", "v": f"{100 * (~np.isnan(v_dem)).mean():.1f}%"},
                        {"k": "标定残差", "v": f"{vp['align']['rmse_mm']:.2f} mm"},
                        {"k": "冲刷体积", "v": f"{v_cmp['erosion_vol_L']:.3f} L (压浅)"},
                        {"k": "推理耗时", "v": f"{vp.get('infer_sec', 0):.2f}s ({vp.get('peak_gb', 0):.1f} GB)"},
                    ],
                    subtitle=f"{len(v_cams)} 机位 · VGGT-1B (GPU {vp.get('infer_sec', 0):.2f}s · 快速普查对比)",
                    init_conf_pct=15,
                    init_color_mode=0,
                    max_points=max_points,
                    dz_lim_mm=22.0,
                    metric_units=True,
                ))
        except Exception as exc:
            print(f"      Skipped VGGT comparison scene ({exc})")

    return scenes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-points", type=int, default=120000)
    ap.add_argument("--no-vggt", action="store_true")
    args = ap.parse_args()

    scenes = build_scenes(max_points=args.max_points, include_vggt=not args.no_vggt)

    print("[3/3] Writing docs/demo-recon3d.html and web/recon.html...")
    docs_out = ROOT / "docs" / "demo-recon3d.html"
    docs_html = viewer3d.render_viewer_html(
        scenes,
        title="坡镜智安 SlopeVision · 60fps WebGL2 三维重建浏览器",
        back_href="index.html#demos",
        back_label="← 返回项目主页",
        server_mode=False,
        default_scene_idx=1,
    )
    docs_out.write_text(docs_html, encoding="utf-8")

    web_out = ROOT / "web" / "recon.html"
    web_html = viewer3d.render_viewer_html(
        scenes,
        title="坡镜智安 SlopeVision · 本地 60fps WebGL2 3D 重建工作室",
        server_mode=True,
        default_scene_idx=1,
    )
    web_out.write_text(web_html, encoding="utf-8")

    print(f"  Saved {docs_out} ({docs_out.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"  Saved {web_out} ({web_out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
