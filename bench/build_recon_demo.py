# -*- coding: utf-8 -*-
"""Build the 60fps native WebGL2 3D Reconstruction Studio pages + real multi-view photo report.

Scenes embedded (zero-dependency offline HTML, 100% real-world public datasets):
  1. Real indoor soilbox multi-view photos (`examples/real_soilbox_cryolab`, Canon EOS 600D, 23 views/epoch,
     CC BY 4.0 — Lotsari et al. Cryolab Ex61, Zenodo 13364645) reconstructed via VGGT-1B (default textured terrain)
     and an independent COLMAP+SGBM T0->T1 erosion comparison with physical 3D circular markers.
  2. Real outdoor high-steep rock slope (`examples/real_slope_wietrznia`, 15 DJI aerial photos,
     MIT License — Wietrznia quarry cut-slope, Kielce, Poland) reconstructed via COLMAP+SGBM
     and VGGT-1B (GPU rapid survey), calibrated to true meters via EXIF GPS ENU.
  3. Real multi-epoch rainfall soilbox TLS validation (`examples/real_erosion_walnut`, USDA-ARS Walnut Gulch
     Run 1, 2.0x6.1 m, 20% steep slope, CC BY 4.0) with registered 0->9.27 h DoD ΔZ heatmap.

Outputs:
  - docs/demo-recon3d.html  (standalone zero-dependency GitHub Pages 3D showcase)
  - web/recon.html          (local FastAPI /recon studio with instant local-folder 3D reconstruction)
  - docs/demo-photos.html   (standalone real multi-view soilbox photo inspection report)
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.ndimage import binary_closing, binary_erosion, binary_opening, label as cc_label

from slopevision import change, dem, pipeline, recon, recon_colmap, register, semantic, service, viewer3d
from slopevision.config import make_config


def _align_to_gps_enu(res, gps_map):
    """Calibrate an outdoor SfM/VGGT cloud to real-world ENU meters using camera GPS + nadir prior."""
    cams = res.get("cameras") or []
    pts_sfm, pts_gps, dirs_sfm = [], [], []
    for c in cams:
        if c["name"] in gps_map:
            pts_sfm.append(np.asarray(c["pos"], dtype=np.float64))
            pts_gps.append(np.asarray(gps_map[c["name"]], dtype=np.float64))
            dirs_sfm.append(np.asarray(c["forward"], dtype=np.float64))
    P = np.asarray(pts_sfm)
    Q = np.asarray(pts_gps)
    F = np.asarray(dirs_sfm)

    ratios = []
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            dp = np.linalg.norm(P[i] - P[j])
            dg = np.linalg.norm(Q[i] - Q[j])
            if dp > 1e-4 and dg > 5.0:
                ratios.append(dg / dp)
    s = float(np.median(ratios))

    # Constrain downward optical axes (+forward -> -Z) so flat-altitude strips cannot flip upside down.
    arm = 30.0
    P_aug = np.vstack([P * s, P * s + F * arm])
    Q_aug = np.vstack([Q, Q + np.array([[0.0, 0.0, -arm]])])
    mu_p, mu_q = P_aug.mean(axis=0), Q_aug.mean(axis=0)
    U, _, Vt = np.linalg.svd((P_aug - mu_p).T @ (Q_aug - mu_q))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = Q.mean(axis=0) - (s * P.mean(axis=0)) @ R.T
    gps_err = float(np.median(np.linalg.norm((s * P) @ R.T + t - Q, axis=1)))

    pts_w = (s * res["points"].astype(np.float64)) @ R.T + t
    z_med = float(np.median(pts_w[:, 2]))
    pts_w[:, 2] -= z_med
    # Center XY at median terrain position for clean WebGL2 precision and centered grid
    xy_ctr = np.median(pts_w[:, :2], axis=0)
    pts_w[:, 0] -= xy_ctr[0]
    pts_w[:, 1] -= xy_ctr[1]

    cams_w = []
    for c in cams:
        pos = (s * np.asarray(c["pos"], dtype=np.float64)) @ R.T + t
        pos[0] -= xy_ctr[0]
        pos[1] -= xy_ctr[1]
        pos[2] -= z_med
        cams_w.append({
            "name": c["name"],
            "thumb": c["thumb"],
            "pos": pos.tolist(),
            "right": (np.asarray(c["right"], dtype=np.float64) @ R.T).tolist(),
            "down": (np.asarray(c["down"], dtype=np.float64) @ R.T).tolist(),
            "forward": (np.asarray(c["forward"], dtype=np.float64) @ R.T).tolist(),
        })
    return pts_w.astype(np.float32), cams_w, gps_err


def _clean_outdoor_cloud(pts, rgb, conf=None, cell_m=2.0, min_pts_per_cell=12, z_range=(-26.0, 28.0)):
    """Remove isolated edge speckles and vertical floaters while preserving steep cliff walls."""
    ok = np.isfinite(pts).all(axis=1) & (pts[:, 2] >= z_range[0]) & (pts[:, 2] <= z_range[1])
    if conf is not None:
        ok &= np.isfinite(conf)
    pts = pts[ok]
    rgb = rgb[ok]
    conf = conf[ok] if conf is not None else None
    if len(pts) < 1000:
        return pts, rgb, conf

    # Trim extreme XY tails (0.5%..99.5%) and keep the largest spatially connected multi-view footprint
    x0, x1 = np.percentile(pts[:, 0], [0.5, 99.5])
    y0, y1 = np.percentile(pts[:, 1], [0.5, 99.5])
    in_box = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    pts = pts[in_box]
    rgb = rgb[in_box]
    conf = conf[in_box] if conf is not None else None

    ix = np.floor((pts[:, 0] - x0) / cell_m).astype(np.int32)
    iy = np.floor((pts[:, 1] - y0) / cell_m).astype(np.int32)
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    grid_cnt = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(grid_cnt, (iy, ix), 1)
    occ = grid_cnt >= min_pts_per_cell
    occ = binary_opening(occ, structure=np.ones((2, 2)))
    occ = binary_closing(occ, structure=np.ones((3, 3)))
    occ = binary_erosion(occ, structure=np.ones((2, 2)))
    lbl, n_cc = cc_label(occ)
    if n_cc > 0:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        main_mask = lbl == int(np.argmax(sizes))
        keep = main_mask[iy, ix]
        if keep.sum() > 2000:
            pts = pts[keep]
            rgb = rgb[keep]
            conf = conf[keep] if conf is not None else None

    # Local 4 m column robust-Z filter: removes sky/sub-surface SGBM floaters without trimming real cliffs
    col_m = 4.0
    cx = np.floor((pts[:, 0] - pts[:, 0].min()) / col_m).astype(np.int64)
    cy = np.floor((pts[:, 1] - pts[:, 1].min()) / col_m).astype(np.int64)
    cids = cy * (int(cx.max()) + 1) + cx
    order = np.lexsort((pts[:, 2], cids))
    z_sorted = pts[order, 2]
    starts = np.r_[0, np.flatnonzero(np.diff(cids[order])) + 1]
    counts = np.diff(np.r_[starts, len(pts)])
    i15 = starts + (counts * 15) // 100
    i85 = np.minimum(starts + counts - 1, starts + (counts * 85) // 100)
    z_lo = np.repeat(z_sorted[i15] - 3.5, counts)
    z_hi = np.repeat(z_sorted[i85] + 3.5, counts)
    z_ok_sorted = (z_sorted >= z_lo) & (z_sorted <= z_hi)
    z_ok = np.empty(len(pts), dtype=bool)
    z_ok[order] = z_ok_sorted
    if z_ok.sum() > 2000:
        pts = pts[z_ok]
        rgb = rgb[z_ok]
        conf = conf[z_ok] if conf is not None else None

    return pts, rgb, conf


def build_real_slope_scenes(include_vggt=True):
    """Build GPS-metric real outdoor high-steep rock-slope scenes from examples/real_slope_wietrznia."""
    real_root = ROOT / "examples" / "real_slope_wietrznia"
    img_dir = real_root / "images"
    gps_file = real_root / "gps_enu.json"
    if not img_dir.is_dir() or not gps_file.is_file():
        print("  [RealSlope] examples/real_slope_wietrznia not found, skipping.")
        return []

    gps_meta = json.loads(gps_file.read_text(encoding="utf-8"))
    gps_map = gps_meta["gps_enu_m"]
    scenes = []

    print("[3/5] Reconstructing real rock slope (Wietrznia quarry, 15 DJI photos) with COLMAP+SGBM...")
    col = recon_colmap.reconstruct_colmap(
        str(img_dir),
        max_image_size=1440,
        tri_min=4.0,
        tri_max=40.0,
        min_overlap=0.22,
        max_pairs_per_view=4,
        max_pairs=32,
        log=lambda m: print("  ", m),
    )
    pts_c, cams_c, gps_err_c = _align_to_gps_enu(col, gps_map)
    pts_c, rgb_c, conf_c = _clean_outdoor_cloud(pts_c, col["colors"], col.get("conf"), cell_m=2.0, min_pts_per_cell=25)
    z_lo, z_hi = np.percentile(pts_c[:, 2], [2, 98])
    relief_c = float(z_hi - z_lo)
    span_x = float(np.ptp(pts_c[:, 0]))
    span_y = float(np.ptp(pts_c[:, 1]))
    # Default oblique 3/4 view framing BOTH the 19m limestone cliff wall AND the 3-strip drone frustums above
    init_cam = {
        "target": [0.0, -4.0, 14.0],
        "yaw": -1.14,
        "pitch": 0.43,
        "dist": max(185.0, float(max(span_x, span_y)) * 1.36),
    }
    scenes.append(viewer3d.pack_scene(
        scene_id="real_slope_colmap",
        label="岩坡航拍 · COLMAP",
        pts=pts_c,
        rgb=rgb_c,
        conf=conf_c,
        cameras=cams_c,
        metrics=[
            {"k": "实拍场景", "v": "Wietrznia 岩坡"},
            {"k": "覆盖范围", "v": f"{span_x:.0f} × {span_y:.0f} m"},
            {"k": "陡崖高差", "v": f"{relief_c:.1f} m"},
            {"k": "重投影误差", "v": f"{col['stats']['reproj_px']:.2f} px"},
            {"k": "GPS 配准", "v": f"{gps_err_c:.2f} m (15 机位)"},
            {"k": "原始稠密点", "v": f"{len(col['points']) / 1e6:.1f}M → 150K"},
        ],
        subtitle=f"{len(cams_c)} 实拍机位 · COLMAP+SGBM · GPS 米制 · {col['infer_sec']:.1f}s (MIT)",
        init_conf_pct=0,
        init_color_mode=0,
        max_points=150000,
        metric_units=True,
        init_camera=init_cam,
        voxel_sample=True,
    ))

    if include_vggt:
        try:
            import torch
            if torch.cuda.is_available():
                print("[4/5] Reconstructing same real rock slope with VGGT-1B (GPU rapid survey)...")
                v_out = recon.reconstruct_vggt(str(img_dir), max_images=12, conf_pct=0, max_width=518)
                pts_v, cams_v, gps_err_v = _align_to_gps_enu(v_out, gps_map)
                pts_v, rgb_v, conf_v = _clean_outdoor_cloud(pts_v, v_out["colors"], v_out.get("conf"), cell_m=2.5, min_pts_per_cell=6)
                vz_lo, vz_hi = np.percentile(pts_v[:, 2], [2, 98])
                relief_v = float(vz_hi - vz_lo)
                scenes.append(viewer3d.pack_scene(
                    scene_id="real_slope_vggt",
                    label="岩坡航拍 · VGGT-1B",
                    pts=pts_v,
                    rgb=rgb_v,
                    conf=conf_v,
                    cameras=cams_v,
                    metrics=[
                        {"k": "实拍场景", "v": "Wietrznia 岩坡"},
                        {"k": "陡崖高差", "v": f"{relief_v:.1f} m (快速普查)"},
                        {"k": "推理耗时", "v": f"{v_out.get('infer_sec', 0):.1f} s"},
                        {"k": "GPS 配准", "v": f"{gps_err_v:.2f} m ({len(cams_v)} 机位)"},
                    ],
                    subtitle=f"{len(cams_v)} 实拍机位 · VGGT-1B · 航拍重建",
                    init_conf_pct=8,
                    init_color_mode=0,
                    max_points=110000,
                    metric_units=True,
                    init_camera=init_cam,
                    voxel_sample=True,
                ))
        except Exception as exc:
            print(f"      Skipped VGGT real slope scene ({exc})")

    return scenes


def build_real_erosion_scene(max_points=110000):
    """Build real multi-epoch rainfall soilbox erosion ΔZ scene (USDA-ARS Walnut Gulch Run 1, CC BY 4.0)."""
    wal_root = ROOT / "examples" / "real_erosion_walnut"
    dem_path = wal_root / "walnut_dems_10mm.npz"
    sum_path = wal_root / "walnut_6runs_summary.json"
    if not dem_path.is_file() or not sum_path.is_file():
        return []

    print("      Adding real rainfall soilbox erosion ΔZ scene (USDA Walnut Gulch Run 1, 2.0x6.1m)...")
    npz = np.load(dem_path)
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    r1_meta = next(r for r in summary["runs"] if r["run"] == "Run1")
    ep_last = r1_meta["epochs"][-1]
    dems = npz["run1_dems"]  # (4, ny, nx) in meters relative to baseline median
    cell = float(npz["run1_cell"])
    d0, d3 = dems[0].astype(np.float64), dems[-1].astype(np.float64)
    ny, nx = d0.shape
    yy, xx = np.indices((ny, nx), dtype=np.float64)
    x = (xx - 0.5 * (nx - 1)) * cell
    y = (0.5 * (ny - 1) - yy) * cell  # +y upslope, -y downslope toe
    ok = np.isfinite(d0) & np.isfinite(d3)

    # Detrend the 20% box tilt into slope-normal elevation (so z is real surface relief in m)
    A = np.column_stack([x[ok], y[ok], np.ones(int(ok.sum()))])
    coef, _, _, _ = np.linalg.lstsq(A, d0[ok], rcond=None)
    plane = coef[0] * x + coef[1] * y + coef[2]
    z_slope = (d3 - plane)
    dz_mm = ((d3 - d0) * 1000.0)

    pts = np.column_stack([x[ok], y[ok], z_slope[ok]]).astype(np.float32)
    dz_vals = dz_mm[ok].astype(np.float32)
    # Realistic gravel sandy loam shading modulated by micro-relief & scour depth
    zt = np.clip((pts[:, 2] - np.percentile(pts[:, 2], 2)) / max(float(np.percentile(pts[:, 2], 98) - np.percentile(pts[:, 2], 2)), 1e-4), 0.0, 1.0)
    scour = np.clip(-dz_vals / 30.0, 0.0, 1.0)
    rgb = np.column_stack([
        142 + 48 * zt - 34 * scour,
        116 + 42 * zt - 36 * scour,
        88 + 34 * zt - 30 * scour,
    ]).clip(0, 255).astype(np.uint8)

    w_half = 0.5 * (nx - 1) * cell
    l_half = 0.5 * (ny - 1) * cell
    init_cam = {
        "target": [0.0, 0.0, 0.0],
        "yaw": -0.72,
        "pitch": 0.62,
        "dist": 7.6,
    }
    return [viewer3d.pack_scene(
        scene_id="real_erosion_walnut",
        label="真实降雨 ΔZ · USDA",
        pts=pts,
        rgb=rgb,
        dz_mm=dz_vals,
        roi_box=[-w_half, w_half, -l_half, l_half],
        metrics=[
            {"k": "实测土箱", "v": "USDA Run1 (20%)"},
            {"k": "土箱尺度", "v": "2.0 × 6.1 m (5 mm)"},
            {"k": "DoD 净流失", "v": f"{ep_last['dod_net_L']:.1f} L"},
            {"k": "出口实测集沙", "v": f"{ep_last['cum_loss_kg']:.0f} kg (4 期)"},
            {"k": "最大下切", "v": f"{ep_last['max_cut_mm']:.1f} mm"},
            {"k": "6 组称重相关", "v": f"r = {summary['correlation']['pearson_r']:.3f}"},
        ],
        subtitle="USDA-ARS Walnut Gulch · 20% 陡坡 0 → 9.27 h · 真实 TLS 激光 DoD (CC BY 4.0)",
        init_conf_pct=0,
        init_color_mode=1,
        max_points=max_points,
        dz_lim_mm=30.0,
        metric_units=True,
        init_camera=init_cam,
    )]


def build_real_soilbox_scenes(max_points=115000, include_vggt=True, write_photos_report=True):
    """Build real multi-view indoor soilbox scenes (Cryolab Ex61, Canon EOS 600D, CC BY 4.0)
    with VGGT-1B (default) and COLMAP+SGBM (multi-epoch), plus docs/demo-photos.html."""
    ex_root = ROOT / "examples" / "real_soilbox_cryolab"
    layout = service.load_layout(str(ex_root / "layout.json"))
    cfg = make_config({"markers": layout["markers"], **layout.get("config", {}),
                       "report_home_url": "index.html#demos"})

    print("[1/5] Reconstructing real indoor soilbox multi-view photos (Cryolab Ex61, 23 views/epoch) with COLMAP+SGBM...")
    rkw = service.recon_kwargs_from_cfg(cfg, "colmap", {"log": lambda m: print("  ", m)})
    eps = service.epochs_from_folder(str(ex_root), backend="colmap", **rkw)
    eps = sorted(eps, key=lambda e: (e.get("time_h") is None, e.get("time_h") or 0))

    out_dir = ROOT / "workspace" / "cryolab_report_build"
    res = pipeline.run(eps, cfg, str(out_dir), lambda m: print("  ", m))
    if write_photos_report:
        rep_src = out_dir / "report.html"
        rep_dst = ROOT / "docs" / "demo-photos.html"
        shutil.copyfile(rep_src, rep_dst)
        print(f"  Updated {rep_dst} ({rep_dst.stat().st_size / 1024 / 1024:.2f} MB) from real Cryolab multi-view photos")

    iv = res["intervals"][-1]
    summary_out = {
        "dataset": "Cryolab Ex61 (HQ_M3.7_To-0.1_Ta1.1_Tw4.4, Zenodo 13364645, CC BY 4.0)",
        "published_metashape_erosion_cm3": 356.0,
        "published_metashape_rmse_mm": [1.51, 1.46],
        "epochs": res["epochs"],
        "interval": {k: iv[k] for k in (
            "from", "to", "dt_h", "erosion_vol_L", "erosion_vol_unc_L", "deposition_vol_L",
            "net_loss_L", "mean_depth_mm", "max_depth_mm", "noise_mm", "thr_mm",
            "common_coverage_pct", "valid_area_m2", "n_gullies", "n_collapses", "risk", "confidence"
        )},
        "reproj_px": [e.get("stats", {}).get("reproj_px") for e in eps],
        "n_images": [e.get("n_images") for e in eps],
    }
    (ex_root / "cryolab_summary.json").write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8")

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
    cmps = []
    for i in range(1, len(prep)):
        reg_i = regs[i] or {}
        st_mask = reg_i.get("stable_mask") if not reg_i.get("skipped") else None
        c = change.compare(dems[0], dems[i], cfg,
                           remove_global_offset=bool(cfg.get("remove_global_offset", True)),
                           stable_mask=st_mask)
        cmps.append(c)

    scenes = viewer3d.build_pipeline_scenes(prep, dems, cmps, frame, roi, cfg, res, max_points=max_points)
    sc1 = scenes[1]
    sc1["showHelpers"] = False
    sc1["id"] = "real_soilbox_colmap"
    sc1["label"] = "土槽 ΔZ · COLMAP"
    sc1["initColorMode"] = 1
    sc1["dzLimMm"] = 28.0
    reproj_t1 = eps[1].get("stats", {}).get("reproj_px", 0.60)
    sc1["subtitle"] = (f"Canon EOS 600D · {len(sc1['cameras'])} 实拍机位 · COLMAP+SGBM · "
                       f"T0→T1 · 0.55 h · 矩形测区 ΔZ · CC BY 4.0")
    sc1["metrics"] = [
        {"k": "实拍土槽", "v": "Cryolab Ex61"},
        {"k": "多视图机位", "v": f"{eps[1]['n_images']} 张 ({reproj_t1:.2f} px)"},
        {"k": "标志 RMSE", "v": f"{res['epochs'][1]['align']['rmse_mm']:.2f} mm ({res['epochs'][1]['align']['n_markers']} 枚)"},
        {"k": "共同覆盖", "v": f"{iv['common_coverage_pct']:.1f}%"},
        {"k": "冲刷体积", "v": f"{iv['erosion_vol_L']*1000:.0f} cm³ (测区)"},
        {"k": "稳定区噪声", "v": f"{iv['noise_mm']:.2f} mm"},
    ]
    soil_cam = {"target": [0.0, 0.003, 0.012], "yaw": 1.18, "pitch": 0.77, "dist": 0.49}
    sc1["initCamera"] = soil_cam
    keep_scenes = [sc1]

    if include_vggt:
        import torch
        from slopevision import align, surface
        if not torch.cuda.is_available():
            raise RuntimeError("VGGT demo build needs CUDA. Use --no-vggt for a CPU preview.")
        print("[2/5] Reconstructing Cryolab T1 with VGGT-1B and original-photo textures...")
        vkw = service.recon_kwargs_from_cfg(cfg, "vggt", {"max_images": 12, "conf_pct": 0,
                                                         "max_width": 518, "return_views": True})
        rec = recon.reconstruct_vggt(str(ex_root / "T1_0.55h"), **vkw)
        # Only VGGT outputs and the physical control points define this scene.
        # Never compute a change map between the COLMAP baseline and VGGT T1.
        board, info, tr = align.align_to_board(rec["points"], rec["markers"], cfg["markers"], True)
        vframe, vroi = dem.setup_frame(board, cfg)
        x0, x1, y0, y1 = vroi
        shift = np.array([.5 * (x0 + x1), .5 * (y0 + y1), 0.])
        pts = (dem.to_slope(board, vframe) - shift).astype(np.float32)
        # Include the channel and a narrow contextual strip of its physical frame.
        bounds = [-.167, .16, -.093, .104]
        x, y, z = pts.T
        keep = ((x >= bounds[0]) & (x <= bounds[1]) & (y >= bounds[2]) &
                (y <= bounds[3]) & (np.abs(z) < cfg["z_gate"]))
        cams = align.transform_cameras(rec["cameras"], *tr)
        for c in cams:
            c["pos"] = dem.to_slope(np.asarray(c["pos"]), vframe) - shift
            for k in ("right", "down", "forward"):
                c[k] = np.asarray(c[k]) @ vframe["R"]
        vg = viewer3d.pack_scene(
            scene_id="real_soilbox_vggt", label="实拍土槽 · VGGT-1B",
            pts=pts[keep], rgb=rec["colors"][keep], conf=rec["conf"][keep],
            cameras=cams, markers=sc1["markers"], roi_box=sc1["roiBox"],
            metrics=[
                {"k": "实拍土槽", "v": "Cryolab Ex61"},
                {"k": "输入照片", "v": f"{len(cams)} 张 · 冲刷后"},
                {"k": "标志配准 RMSE", "v": f"{info['rmse_mm']:.2f} mm ({info['n_markers']} 枚)"},
                {"k": "模型推理", "v": f"{rec['infer_sec']:.2f} s"},
            ],
            subtitle="Canon EOS 600D · VGGT-1B · 多视图纹理融合 · CC BY 4.0",
            init_conf_pct=15, max_points=190000, init_camera=soil_cam,
        )
        vg["surface"] = surface.build_surface(rec["views"], pts[keep], keep, bounds=bounds)
        if vg["surface"] is None:
            raise RuntimeError("Cryolab VGGT reconstruction has insufficient texture coverage")
        keep_scenes.insert(0, vg)
    return keep_scenes


def build_scenes(max_points=115000, include_vggt=True, write_photos_report=True):
    soil_scenes = build_real_soilbox_scenes(max_points=max_points, include_vggt=include_vggt,
                                            write_photos_report=write_photos_report)
    slope_scenes = build_real_slope_scenes(include_vggt=include_vggt)
    erosion_scenes = build_real_erosion_scene(max_points=110000)
    return soil_scenes + slope_scenes + erosion_scenes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-points", type=int, default=115000)
    ap.add_argument("--no-vggt", action="store_true")
    ap.add_argument("--skip-photos-report", action="store_true")
    args = ap.parse_args()

    scenes = build_scenes(max_points=args.max_points, include_vggt=not args.no_vggt,
                          write_photos_report=not args.skip_photos_report)
    default_idx = 0

    print("[5/5] Writing docs/demo-recon3d.html and web/recon.html...")
    docs_out = ROOT / "docs" / "demo-recon3d.html"
    docs_html = viewer3d.render_viewer_html(
        scenes,
        title="坡镜智安 SlopeVision · 多视图三维重建浏览器",
        back_href="index.html#demos",
        back_label="← 返回项目主页",
        server_mode=False,
        default_scene_idx=default_idx,
    )
    docs_out.write_text(docs_html, encoding="utf-8")

    web_out = ROOT / "web" / "recon.html"
    web_html = viewer3d.render_viewer_html(
        scenes,
        title="坡镜智安 SlopeVision · 本地 多视图 3D 重建工作室",
        server_mode=True,
        default_scene_idx=default_idx,
    )
    web_out.write_text(web_html, encoding="utf-8")

    print(f"  Saved {docs_out} ({docs_out.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"  Saved {web_out} ({web_out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
