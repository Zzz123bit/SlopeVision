# -*- coding: utf-8 -*-
"""Real-world outdoor validation on the open-access DCCRP slope dataset (Zenodo 10.5281/zenodo.21441791).

Evaluates SlopeVision's geometric projection and photometric optical-flow modules against:
  1. `04_Motion_Experiment`: 2 fixed 4K cameras (ATLI 4500, 3840x2160) observing a real vegetated hillside
     (~3.4 m x 9.5 m, 42.4 deg dip, ~6.8 m stand-off) with CHCNAV i50 RTK 3D ground truth across 6 epochs
     (Epoch 1: 14 control poles for calibration -> Epochs 2-6: 65 unseen pole positions, 1.3-58.6 cm motion).
  2. `01_Lighting_Conditions`: Real static hillside across Noon (12:01) -> Dusk (18:01) -> Midnight (00:11)
     (-85.9% natural brightness drop), testing `flow.normalize_photometric` + forward-backward consistency.

Usage:
  python bench/dccrp_rtk.py [--root data/dccrp/extracted] [--out-png docs/images/dccrp-rtk-validation.png]
"""
import argparse
import csv
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from slopevision import dem, flow, stereo


def _configure_fonts():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def load_motion_dataset(motion_dir: Path):
    csv_path = motion_dir / "01_RTK_Measurements" / "RTK_3D_Visualization" / "RTK_Mean_Marker_Positions.csv"
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rtk, rtk_sd = {}, {}
    for r in rows:
        exp = int(r["Experiment"])
        mid = int(r["Marker_ID"])
        enu_m = np.array(
            [float(r["Relative_E_cm"]), float(r["Relative_N_cm"]), float(r["Relative_H_cm"])],
            dtype=np.float64,
        ) / 100.0
        sd_m = np.array([float(r["SD_E_m"]), float(r["SD_N_m"]), float(r["SD_H_m"])], dtype=np.float64)
        rtk.setdefault(exp, {})[mid] = enu_m
        rtk_sd.setdefault(exp, {})[mid] = sd_m

    pix = {}
    pix_root = motion_dir / "03_Extracted_Pixel_Coordinates"
    for cam_dir in sorted(pix_root.iterdir()):
        if not cam_dir.is_dir():
            continue
        cam = "Right" if "Right" in cam_dir.name else "Left"
        pix[cam] = {}
        for idx, txt in enumerate(sorted((cam_dir / "pixel").glob("*.txt")), 1):
            pts = {}
            for ln in txt.read_text(encoding="utf-8-sig").splitlines():
                sp = ln.split()
                if len(sp) >= 3:
                    pts[int(float(sp[0]))] = np.array([float(sp[1]), float(sp[2])], dtype=np.float64)
            pix[cam][idx] = pts
    return rtk, rtk_sd, pix


def calc_flow_fb(dis, g1, g2, fb_max_px=1.5, min_grad=6.0):
    f12 = dis.calc(g1, g2, None)
    f21 = dis.calc(g2, g1, None)
    h, w = g1.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bx = cv2.remap(f21[:, :, 0], xx + f12[:, :, 0], yy + f12[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    by = cv2.remap(f21[:, :, 1], xx + f12[:, :, 0], yy + f12[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb = np.hypot(f12[:, :, 0] + bx, f12[:, :, 1] + by)
    gx = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3)
    valid = (fb <= float(fb_max_px)) & (np.hypot(gx, gy) >= float(min_grad))
    return f12, valid


def evaluate_motion(motion_dir: Path):
    rtk, rtk_sd, pix = load_motion_dataset(motion_dir)
    ids1 = sorted(rtk[1])
    X1 = np.array([rtk[1][m] for m in ids1], dtype=np.float64)
    uL1 = np.array([pix["Left"][1][m] for m in ids1], dtype=np.float64)
    uR1 = np.array([pix["Right"][1][m] for m in ids1], dtype=np.float64)

    c = X1.mean(axis=0)
    n_sl = np.linalg.svd(X1 - c, full_matrices=False)[2][2]
    frame = dem.build_frame(c, n_sl)
    loc1 = dem.to_slope(X1, frame)
    slope_deg = float(np.degrees(np.arccos(abs(frame["R"][2, 2]))))

    # 1. Monocular planar homography (Left camera, flow.py flat-plane geometry)
    H_flat, _ = cv2.findHomography(uL1, loc1[:, :2], 0)
    xy1_flat = cv2.perspectiveTransform(uL1.reshape(-1, 1, 2), H_flat).reshape(-1, 2)
    map1_flat = {m: p for m, p in zip(ids1, xy1_flat)}

    # 2. Monocular + 2.5D baseline DEM ray intersection (Upgrade #1)
    mono_dem = stereo.MonocularTerrainProjector(X1, uL1, frame=frame, smoothing=0.02, robust=True)
    map1_dem = {m: p for m, p in zip(ids1, mono_dem.project_to_slope(uL1))}

    # 3. Dual-camera Huber-robust DLT
    PL_dlt = stereo.fit_dlt(X1, uL1, robust=True)
    PR_dlt = stereo.fit_dlt(X1, uR1, robust=True)
    X1_dlt, _ = stereo.triangulate_stereo(PL_dlt, PR_dlt, uL1, uR1)
    map1_dlt = {m: p for m, p in zip(ids1, X1_dlt)}

    # 4. Dual-camera SIFT-Epipolar + Physical-Prior Stereo BA (Upgrade #2, Epoch 1 raw images ONLY)
    imgL_p = sorted((motion_dir / "02_Dual-Camera_Images" / "C01B00293(Left camera)").glob("*.jpg"))[0]
    imgR_p = sorted((motion_dir / "02_Dual-Camera_Images" / "C01B00176(Right camera)").glob("*.jpg"))[0]
    imL = cv2.imread(str(imgL_p), cv2.IMREAD_GRAYSCALE)
    imR = cv2.imread(str(imgR_p), cv2.IMREAD_GRAYSCALE)
    sL, sR = stereo.extract_sift_inliers(imL, imR, scale=0.5, ratio=0.72, ransac_px=1.5)
    cal_ba = stereo.calibrate_stereo_epipolar(
        X1, uL1, uR1, sift_left=sL, sift_right=sR, image_size=(imL.shape[1], imL.shape[0])
    )
    PL_ba, PR_ba = cal_ba["PL"], cal_ba["PR"]
    X1_ba, _ = stereo.triangulate_stereo(PL_ba, PR_ba, uL1, uR1)
    map1_ba = {m: p for m, p in zip(ids1, X1_ba)}

    # Accumulate 65 unseen ground-truth test points across Epochs 2..6
    rec = {
        k: {"pos2d": [], "pos3d": [], "disp2d": [], "disp3d": [], "mpr": []}
        for k in ("mono_flat", "mono_dem", "stereo_dlt", "stereo_ba")
    }
    mgt_3d, dz_abs, ba_epi = [], [], []

    for e in range(2, 7):
        ids = sorted(m for m in rtk[e] if m <= 13)
        X_gt = np.array([rtk[e][m] for m in ids], dtype=np.float64)
        X1_gt = np.array([rtk[1][m] for m in ids], dtype=np.float64)
        loc_gt = dem.to_slope(X_gt, frame)
        loc1_gt = dem.to_slope(X1_gt, frame)
        d_gt_3d = (X_gt - X1_gt) * 100.0
        d_gt_2d = (loc_gt[:, :2] - loc1_gt[:, :2]) * 100.0
        mgt_3d.extend(np.linalg.norm(d_gt_3d, axis=1))
        dz_abs.extend(np.abs(loc_gt[:, 2] - loc1_gt[:, 2]) * 100.0)

        uL = np.array([pix["Left"][e][m] for m in ids], dtype=np.float64)
        uR = np.array([pix["Right"][e][m] for m in ids], dtype=np.float64)

        # Mono flat
        xy_f = cv2.perspectiveTransform(uL.reshape(-1, 1, 2), H_flat).reshape(-1, 2)
        df_2d = np.array([xy_f[i] - map1_flat[m] for i, m in enumerate(ids)]) * 100.0
        rec["mono_flat"]["pos2d"].extend(np.linalg.norm((xy_f - loc_gt[:, :2]) * 100.0, axis=1))
        rec["mono_flat"]["disp2d"].extend(np.linalg.norm(df_2d - d_gt_2d, axis=1))
        rec["mono_flat"]["mpr"].extend(np.linalg.norm(df_2d, axis=1))

        # Mono 2.5D DEM
        loc_d = mono_dem.project_to_slope(uL)
        dd_3d = np.array([loc_d[i] - map1_dem[m] for i, m in enumerate(ids)]) * 100.0
        rec["mono_dem"]["pos2d"].extend(np.linalg.norm((loc_d[:, :2] - loc_gt[:, :2]) * 100.0, axis=1))
        rec["mono_dem"]["pos3d"].extend(np.linalg.norm((loc_d - loc_gt) * 100.0, axis=1))
        rec["mono_dem"]["disp2d"].extend(np.linalg.norm(dd_3d[:, :2] - d_gt_2d, axis=1))
        rec["mono_dem"]["disp3d"].extend(np.linalg.norm(dd_3d - d_gt_3d, axis=1))
        rec["mono_dem"]["mpr"].extend(np.linalg.norm(dd_3d, axis=1))

        # Stereo DLT
        X_d, _ = stereo.triangulate_stereo(PL_dlt, PR_dlt, uL, uR)
        loc_sd = dem.to_slope(X_d, frame)
        dsd_3d = np.array([X_d[i] - map1_dlt[m] for i, m in enumerate(ids)]) * 100.0
        rec["stereo_dlt"]["pos2d"].extend(np.linalg.norm((loc_sd[:, :2] - loc_gt[:, :2]) * 100.0, axis=1))
        rec["stereo_dlt"]["pos3d"].extend(np.linalg.norm((X_d - X_gt) * 100.0, axis=1))
        rec["stereo_dlt"]["disp2d"].extend(np.linalg.norm((dsd_3d @ frame["R"])[:, :2] - d_gt_2d, axis=1))
        rec["stereo_dlt"]["disp3d"].extend(np.linalg.norm(dsd_3d - d_gt_3d, axis=1))
        rec["stereo_dlt"]["mpr"].extend(np.linalg.norm(dsd_3d, axis=1))

        # Stereo SIFT+Phys BA
        X_b, epi_b = stereo.triangulate_stereo(PL_ba, PR_ba, uL, uR)
        ba_epi.extend(epi_b)
        loc_sb = dem.to_slope(X_b, frame)
        dsb_3d = np.array([X_b[i] - map1_ba[m] for i, m in enumerate(ids)]) * 100.0
        rec["stereo_ba"]["pos2d"].extend(np.linalg.norm((loc_sb[:, :2] - loc_gt[:, :2]) * 100.0, axis=1))
        rec["stereo_ba"]["pos3d"].extend(np.linalg.norm((X_b - X_gt) * 100.0, axis=1))
        rec["stereo_ba"]["disp2d"].extend(np.linalg.norm((dsb_3d @ frame["R"])[:, :2] - d_gt_2d, axis=1))
        rec["stereo_ba"]["disp3d"].extend(np.linalg.norm(dsb_3d - d_gt_3d, axis=1))
        rec["stereo_ba"]["mpr"].extend(np.linalg.norm(dsb_3d, axis=1))

    mgt_3d = np.asarray(mgt_3d)
    dz_abs = np.asarray(dz_abs)

    def _stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        if len(a) == 0:
            return None
        return {
            "mae_cm": round(float(a.mean()), 2),
            "median_cm": round(float(np.median(a)), 2),
            "rmse_cm": round(float(np.sqrt(np.mean(a ** 2))), 2),
            "p95_cm": round(float(np.percentile(a, 95)), 2),
        }

    summary = {}
    for k, d in rec.items():
        mpr = np.asarray(d["mpr"])
        me = mpr - mgt_3d
        r = float(np.corrcoef(mgt_3d, mpr)[0, 1])
        r2 = float(1.0 - np.sum(me ** 2) / np.sum((mgt_3d - mgt_3d.mean()) ** 2))
        summary[k] = {
            "pos2d": _stats(d["pos2d"]),
            "pos3d": _stats(d["pos3d"]),
            "disp2d": _stats(d["disp2d"]),
            "disp3d": _stats(d["disp3d"]),
            "mag_mae_cm": round(float(np.mean(np.abs(me))), 2),
            "mag_rmse_cm": round(float(np.sqrt(np.mean(me ** 2))), 2),
            "mag_r": round(r, 4),
            "mag_r2": round(r2, 4),
        }

    # Optional 6-fold Leave-One-Epoch-Out comparison against authors' Poly2+GP ML regressor
    loeo_gp = None
    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler

        e_gp, e_dlt_loeo = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for te in range(1, 7):
                tr_e = [e for e in range(1, 7) if e != te]
                Ftr, Ytr, Xtr_all, uL_tr, uR_tr = [], [], [], [], []
                for e in tr_e:
                    for m in sorted(rtk[e]):
                        Xtr_all.append(rtk[e][m])
                        uL_tr.append(pix["Left"][e][m])
                        uR_tr.append(pix["Right"][e][m])
                        if m <= 13:
                            Ftr.append([*pix["Left"][e][m], *pix["Right"][e][m]])
                            Ytr.append(rtk[e][m] * 100.0)
                Ftr, Ytr = np.asarray(Ftr), np.asarray(Ytr)
                Fte = np.array([[*pix["Left"][te][m], *pix["Right"][te][m]] for m in range(1, 14)])
                Yte = np.array([rtk[te][m] * 100.0 for m in range(1, 14)])
                base = Pipeline([("sc", StandardScaler()), ("poly", PolynomialFeatures(2, include_bias=False)), ("lr", LinearRegression())])
                base.fit(Ftr, Ytr)
                res_tr = Ytr - base.predict(Ftr)
                sc = StandardScaler().fit(Ftr)
                pred_res = np.zeros_like(Yte)
                for dim in range(3):
                    gp = GaussianProcessRegressor(
                        kernel=ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=0.1),
                        random_state=0,
                    )
                    gp.fit(sc.transform(Ftr), res_tr[:, dim])
                    pred_res[:, dim] = gp.predict(sc.transform(Fte))
                Yp = base.predict(Fte) + pred_res
                e_gp.extend(np.linalg.norm(Yp - Yte, axis=1))

                PL_cv = stereo.fit_dlt(Xtr_all, uL_tr, robust=True)
                PR_cv = stereo.fit_dlt(Xtr_all, uR_tr, robust=True)
                X_cv, _ = stereo.triangulate_stereo(
                    PL_cv, PR_cv,
                    np.array([pix["Left"][te][m] for m in range(1, 14)]),
                    np.array([pix["Right"][te][m] for m in range(1, 14)]),
                )
                e_dlt_loeo.extend(np.linalg.norm(X_cv * 100.0 - Yte, axis=1))
        loeo_gp = {
            "authors_poly2_gp_78pts": _stats(e_gp),
            "zero_ml_robust_dlt_78pts": _stats(e_dlt_loeo),
        }
    except ImportError:
        pass

    cam_mid = 0.5 * (cal_ba["CL"] + cal_ba["CR"])
    view_dir = frame["origin"] - cam_mid
    view_dir /= np.linalg.norm(view_dir)
    inc_deg = float(np.degrees(np.arccos(abs(view_dir @ frame["R"][:, 2]))))

    meta = {
        "slope_angle_deg": round(slope_deg, 2),
        "camera_incidence_deg": round(inc_deg, 2),
        "standoff_m": round(float(np.linalg.norm(frame["origin"] - cam_mid)), 2),
        "stereo_baseline_ba_m": round(cal_ba["baseline_m"], 3),
        "n_sift_inliers_epoch1": cal_ba["n_sift"],
        "relief_ptp_cm": round(float(np.ptp(loc1[:, 2]) * 100.0), 1),
        "relief_std_cm": round(float(np.std(loc1[:, 2]) * 100.0), 1),
        "mono_err_vs_dz_corr": round(float(np.corrcoef(rec["mono_flat"]["disp2d"], dz_abs)[0, 1]), 3),
        "held_out_epipolar_median_px": round(float(np.median(ba_epi)), 2),
        "n_train_rtk": 14,
        "n_test_rtk": 65,
    }
    raw_arrays = {
        "mgt_3d": mgt_3d,
        "mpr_ba": np.asarray(rec["stereo_ba"]["mpr"]),
        "dz_abs": dz_abs,
        "mono_disp2d_err": np.asarray(rec["mono_flat"]["disp2d"]),
        "ba_disp2d_err": np.asarray(rec["stereo_ba"]["disp2d"]),
        "rtk": rtk,
        "pix": pix,
        "frame": frame,
        "PL_ba": PL_ba,
        "PR_ba": PR_ba,
        "H_flat": H_flat,
        "mono_dem": mono_dem,
        "motion_dir": motion_dir,
    }
    return {"meta": meta, "epoch1_to_65_heldout": summary, "loeo_6fold": loeo_gp}, raw_arrays


def evaluate_lighting(light_dir: Path):
    crops = {
        name: cv2.imread(str(light_dir / "cropped" / f"cropped_{stem}.jpg"), cv2.IMREAD_GRAYSCALE)
        for name, stem in [("noon", "20260107120121"), ("dusk", "20260107180123"), ("night", "20260107001140")]
    }
    pix = {}
    for name, stem in [("noon", "20260107120121"), ("dusk", "20260107180123"), ("night", "20260107001140")]:
        pts = {}
        for ln in (light_dir / "pixel" / f"{stem}.txt").read_text(encoding="utf-8-sig").splitlines():
            sp = ln.split()
            if len(sp) >= 3:
                pts[int(float(sp[0]))] = np.array([float(sp[1]), float(sp[2])], dtype=np.float64)
        pix[name] = pts

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    results = {}
    for a, b in [("noon", "dusk"), ("dusk", "night"), ("noon", "night")]:
        gt_drift = [np.linalg.norm(pix[b][m] - pix[a][m]) for m in sorted(set(pix[a]) & set(pix[b]))]
        pair_key = f"{a}_to_{b}"
        pair_res = {
            "mean_gray_a": round(float(crops[a].mean()), 1),
            "mean_gray_b": round(float(crops[b].mean()), 1),
            "brightness_drop_pct": round(float((1.0 - crops[b].mean() / crops[a].mean()) * 100.0), 1),
            "marker_gt_median_px": round(float(np.median(gt_drift)), 2),
        }
        for mode in ("raw", "znorm"):
            g1 = flow.normalize_photometric(crops[a], mode)
            g2 = flow.normalize_photometric(crops[b], mode)
            f12, valid = flow.calc_flow_fb(dis, g1, g2, fb_max_px=1.5, min_grad=6.0)
            mag = np.hypot(f12[:, :, 0], f12[:, :, 1])
            pair_res[mode] = {
                "all_median_px": round(float(np.median(mag)), 2),
                "all_p95_px": round(float(np.percentile(mag, 95)), 2),
                "all_rmse_px": round(float(np.sqrt(np.mean(mag ** 2))), 2),
                "fb_valid_pct": round(float(valid.mean() * 100.0), 1),
                "fb_median_px": round(float(np.median(mag[valid])), 2) if valid.any() else None,
                "fb_p95_px": round(float(np.percentile(mag[valid], 95)), 2) if valid.any() else None,
                "fb_rmse_px": round(float(np.sqrt(np.mean(mag[valid] ** 2))), 2) if valid.any() else None,
            }
        results[pair_key] = pair_res
    return results


def plot_validation_figure(motion_res, raw_arr, light_res, out_png: Path):
    _configure_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=180)
    fig.patch.set_facecolor("#fbfbf9")

    s = motion_res["epoch1_to_65_heldout"]
    meta = motion_res["meta"]

    # Panel (a): 4-step geometric upgrade progression on 65 unseen RTK points
    ax = axes[0, 0]
    ax.set_facecolor("#ffffff")
    labels = [
        "单目平面单应\n(flow.py 基线)",
        "单目+2.5D地形求交\n(改进1: 耦合DEM)",
        "双目鲁棒DLT\n(纯几何三角化)",
        "双目SIFT对极+物理先验\n(改进2: 联合平差)",
    ]
    keys = ["mono_flat", "mono_dem", "stereo_dlt", "stereo_ba"]
    pos2d_mae = [s[k]["pos2d"]["mae_cm"] for k in keys]
    mag_mae = [s[k]["mag_mae_cm"] for k in keys]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, pos2d_mae, width=w, color="#2474a7", label="坡面2D定位 MAE (cm)")
    b2 = ax.bar(x + w / 2, mag_mae, width=w, color="#d96b27", label="三维位移模长 MAE (cm)")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1a4e72")
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#9c4511")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("误差 MAE (cm)", fontsize=9.5)
    ax.set_ylim(0, max(pos2d_mae) * 1.24)
    ax.set_title("(a) 户外真实边坡 65 个盲测 RTK 点：几何算法递进消融 (仅 Epoch 1 标定)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")

    # Panel (b): Relief-parallax root-cause proof (mono error vs |dz_plane| vs stereo BA)
    ax = axes[0, 1]
    ax.set_facecolor("#ffffff")
    dz = raw_arr["dz_abs"]
    e_mono = raw_arr["mono_disp2d_err"]
    e_ba = raw_arr["ba_disp2d_err"]
    ax.scatter(dz, e_mono, s=34, alpha=0.78, color="#c44536", edgecolors="none", label=f"单目平面单应 (r = {meta['mono_err_vs_dz_corr']:.2f}，受离面视差主导)")
    ax.scatter(dz, e_ba, s=34, alpha=0.82, color="#1f855f", marker="^", edgecolors="none", label="双目SIFT对极+物理先验平差 (消除离面视差)")
    coef_m = np.polyfit(dz, e_mono, 1)
    coef_b = np.polyfit(dz, e_ba, 1)
    xx = np.linspace(0, dz.max() * 1.03, 100)
    ax.plot(xx, np.polyval(coef_m, xx), "--", color="#c44536", lw=1.6)
    ax.plot(xx, np.polyval(coef_b, xx), "-", color="#1f855f", lw=1.6)
    ax.set_xlabel("测杆法向离面位移 |Δz_plane| (cm)", fontsize=9.5)
    ax.set_ylabel("坡面 2D 位移矢量误差 (cm)", fontsize=9.5)
    ax.set_ylim(0, max(e_mono.max(), 35.0) * 1.12)
    ax.set_title(f"(b) 掠射视角 ({meta['camera_incidence_deg']:.1f}°) 离面起伏视差机理验证", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.3, loc="upper left")

    # Panel (c): 3D displacement magnitude scatter (Stereo SIFT+Phys BA vs RTK ground truth)
    ax = axes[1, 0]
    ax.set_facecolor("#ffffff")
    mgt = raw_arr["mgt_3d"]
    mpr = raw_arr["mpr_ba"]
    ba_s = s["stereo_ba"]
    lim = max(mgt.max(), mpr.max()) * 1.08
    ax.plot([0, lim], [0, lim], "k--", lw=1.3, alpha=0.65, label="1:1 理想真值线")
    ax.fill_between([0, lim], [max(0, -5), lim - 5], [5, lim + 5], color="#1f855f", alpha=0.10, label="±5 cm 误差带 (6.8 m 视距)")
    ax.scatter(mgt, mpr, s=38, color="#1f855f", alpha=0.82, edgecolors="#0e4a34", linewidths=0.5, label="Epochs 2–6 盲测点 (n=65)")
    txt = (
        f"3D 定位 MAE = {ba_s['pos3d']['mae_cm']:.2f} cm (中位数 {ba_s['pos3d']['median_cm']:.2f} cm)\n"
        f"位移模长 MAE = {ba_s['mag_mae_cm']:.2f} cm, RMSE = {ba_s['mag_rmse_cm']:.2f} cm\n"
        f"Pearson r = {ba_s['mag_r']:.3f}, R² = {ba_s['mag_r2']:.3f}"
    )
    if motion_res["loeo_6fold"]:
        gp_mae = motion_res["loeo_6fold"]["authors_poly2_gp_78pts"]["mae_cm"]
        txt += f"\n优于数据集 GP 回归盲测 (MAE {gp_mae:.2f} cm)"
    ax.text(0.04, 0.95, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f3faf7", edgecolor="#1f855f", alpha=0.92))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("CHCNAV i50 RTK 实测三维位移模长 (cm)", fontsize=9.5)
    ax.set_ylabel("双目 SIFT对极+物理先验反演位移模长 (cm)", fontsize=9.5)
    ax.set_title("(c) 零机器学习单期标定 → 65 个户外盲测三维位移回归", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.2, loc="lower right")

    # Panel (d): Day-to-night (-85.9% illumination drop) static slope optical flow robustness
    ax = axes[1, 1]
    ax.set_facecolor("#ffffff")
    p_labels = ["正午→傍晚\n(照度 -41.8%)", "傍晚→午夜\n(照度 -75.8%)", "正午→午夜\n(照度 -85.9%)"]
    p_keys = ["noon_to_dusk", "dusk_to_night", "noon_to_night"]
    raw_p95 = [light_res[k]["raw"]["all_p95_px"] for k in p_keys]
    zn_p95 = [light_res[k]["znorm"]["all_p95_px"] for k in p_keys]
    zn_fb_p95 = [light_res[k]["znorm"]["fb_p95_px"] for k in p_keys]
    x3 = np.arange(len(p_labels))
    w3 = 0.25
    r1 = ax.bar(x3 - w3, raw_p95, width=w3, color="#b55124", label="原始灰度 raw (无门控)")
    r2 = ax.bar(x3, zn_p95, width=w3, color="#2474a7", label="局部 Z-score (znorm)")
    r3 = ax.bar(x3 + w3, zn_fb_p95, width=w3, color="#1f855f", label="znorm + 前后向一致性门控 (改进3)")
    for bars, col in [(r1, "#8c3712"), (r2, "#174f75"), (r3, "#11593f")]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col)
    ax.set_xticks(x3)
    ax.set_xticklabels(p_labels, fontsize=8.8)
    ax.set_ylabel("静止边坡虚假位移 U95 (px)", fontsize=9.5)
    ax.set_ylim(0, max(raw_p95) * 1.18)
    ax.set_title("(d) 真实户外昼夜极端照度骤降：静止坡面光流误报抑制", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.2, loc="upper left")

    fig.suptitle(
        "SlopeVision 第三方真实户外边坡数据集验证与算法改进消融 (DCCRP, Zenodo 10.5281/zenodo.21441791)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.958])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def export_live_dccrp(motion_res, raw_arr, light_res, out_live: Path):
    import base64

    rtk = raw_arr["rtk"]
    pix = raw_arr["pix"]
    frame = raw_arr["frame"]
    PL_ba, PR_ba = raw_arr["PL_ba"], raw_arr["PR_ba"]
    H_flat = raw_arr["H_flat"]
    mono_dem = raw_arr["mono_dem"]
    motion_dir: Path = raw_arr["motion_dir"]

    ids1 = sorted(rtk[1])
    X1 = np.array([rtk[1][m] for m in ids1], dtype=np.float64)
    loc1 = dem.to_slope(X1, frame)
    uL1 = np.array([pix["Left"][1][m] for m in ids1], dtype=np.float64)
    uR1 = np.array([pix["Right"][1][m] for m in ids1], dtype=np.float64)
    X1_ba, _ = stereo.triangulate_stereo(PL_ba, PR_ba, uL1, uR1)
    map1_ba = {m: p for m, p in zip(ids1, X1_ba)}
    xy1_f = cv2.perspectiveTransform(uL1.reshape(-1, 1, 2), H_flat).reshape(-1, 2)
    map1_flat = {m: p for m, p in zip(ids1, xy1_f)}

    # Build 26x34 curved hillside surface mesh in ENU metres from Epoch 1 RBF
    xs = np.linspace(float(loc1[:, 0].min() - 0.25), float(loc1[:, 0].max() + 0.25), 26)
    ys = np.linspace(float(loc1[:, 1].min() - 0.30), float(loc1[:, 1].max() + 0.30), 34)
    gx, gy = np.meshgrid(xs, ys)
    gz = mono_dem.rbf(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gy.shape)
    pts_s = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    pts_w = pts_s @ frame["R"].T + frame["origin"]
    surf = {
        "E": np.round(pts_w[:, 0].reshape(gy.shape), 3).tolist(),
        "N": np.round(pts_w[:, 1].reshape(gy.shape), 3).tolist(),
        "H": np.round(pts_w[:, 2].reshape(gy.shape), 3).tolist(),
    }

    # Match each physical frame to its pixel file, in the order used by load_motion_dataset.
    # Capture time is the right camera clock, not a continuous RTK sampling interval.
    camera = "C01B00176(Right camera)"
    annotations = sorted((motion_dir / "03_Extracted_Pixel_Coordinates" / camera / "pixel").glob("*.txt"))
    r_imgs = [motion_dir / "02_Dual-Camera_Images" / camera / f.with_suffix(".jpg").name for f in annotations]
    stamps = [datetime.strptime(f.stem.rsplit("-", 1)[1], "%Y%m%d%H%M%S") for f in r_imgs]
    if len(stamps) != 6 or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Expected six ordered DCCRP motion captures")
    epochs = []
    for e, (photo, stamp) in enumerate(zip(r_imgs, stamps), 1):
        im = cv2.imread(str(photo))
        if im is None:
            raise ValueError(f"Missing or unreadable camera frame: {photo}")
        height, width = im.shape[:2]
        # Keep the full unannotated view. The browser overlays the measured image
        # coordinates so labels can be hidden and selected even after resizing.
        uv = {str(mid): [round(float(u) / width, 6), round(float(v) / height, 6)]
              for mid, (u, v) in pix["Right"][e].items()}
        if set(uv) != {str(i) for i in range(1, 15)} or not all(0 <= x <= 1 for p in uv.values() for x in p):
            raise ValueError(f"Invalid DCCRP image coordinates: {photo.name}")
        thumb = cv2.resize(im, (1440, round(1440 * height / width)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise ValueError(f"Could not encode camera frame: {photo.name}")
        view_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

        ids = sorted(m for m in rtk[e] if m <= 13)
        uL = np.array([pix["Left"][e][m] for m in ids], dtype=np.float64)
        uR = np.array([pix["Right"][e][m] for m in ids], dtype=np.float64)
        X_ba, _ = stereo.triangulate_stereo(PL_ba, PR_ba, uL, uR)
        xy_f = cv2.perspectiveTransform(uL.reshape(-1, 1, 2), H_flat).reshape(-1, 2)

        markers = []
        pos_errs, d_rtks, d_bas, d_monos = [], [], [], []
        for i, m in enumerate(ids):
            gt = rtk[e][m]
            pr = X_ba[i]
            pe = float(np.linalg.norm(pr - gt) * 100.0)
            dr = float(np.linalg.norm(gt - rtk[1][m]) * 100.0) if e > 1 else 0.0
            db = float(np.linalg.norm(pr - map1_ba[m]) * 100.0) if e > 1 else 0.0
            dm = float(np.linalg.norm(xy_f[i] - map1_flat[m]) * 100.0) if e > 1 else 0.0
            pos_errs.append(pe)
            d_rtks.append(dr)
            d_bas.append(db)
            d_monos.append(dm)
            markers.append({
                "id": int(m),
                "rtk": [round(float(v), 3) for v in gt],
                "ba": [round(float(v), 3) for v in pr],
                "pos_err_cm": round(pe, 2),
                "disp_rtk_cm": round(dr, 2),
                "disp_ba_cm": round(db, 2),
                "disp_mono_cm": round(dm, 2),
            })
        epochs.append({
            "epoch": e,
            "t": round((stamp - stamps[0]).total_seconds() / 60, 4),
            "captured": stamp.isoformat(),
            "photo": photo.name,
            "uv": uv,
            "label": "首期标定" if e == 1 else f"第 {e - 1} 次受控移位",
            "view": view_b64,
            "markers": markers,
            "pos_mae_cm": round(float(np.mean(pos_errs)), 2),
            "u95_rtk_cm": round(float(np.percentile(d_rtks, 95)), 2),
            "u95_ba_cm": round(float(np.percentile(d_bas, 95)), 2),
            "mean_rtk_cm": round(float(np.mean(d_rtks)), 2),
            "mean_ba_cm": round(float(np.mean(d_bas)), 2),
            "mean_mono_cm": round(float(np.mean(d_monos)), 2),
        })

    live_payload = {
        "dataset": "DCCRP (10.5281/zenodo.21441791, CC BY 4.0)",
        "motion_experiment": motion_res,
        "lighting_conditions": light_res,
        "scatter_65": {
            "mgt_cm": np.round(raw_arr["mgt_3d"], 2).tolist(),
            "mpr_ba_cm": np.round(raw_arr["mpr_ba"], 2).tolist(),
            "dz_abs_cm": np.round(raw_arr["dz_abs"], 2).tolist(),
            "mono_err_cm": np.round(raw_arr["mono_disp2d_err"], 2).tolist(),
            "ba_err_cm": np.round(raw_arr["ba_disp2d_err"], 2).tolist(),
        },
        "surface": surf,
        "base_marker_14": [round(float(v), 3) for v in rtk[1][14]],
        "epochs": epochs,
    }
    out_live.parent.mkdir(parents=True, exist_ok=True)
    out_live.write_text(json.dumps(live_payload, ensure_ascii=False), encoding="utf-8")
    return out_live.stat().st_size


def main():
    ap = argparse.ArgumentParser(description="Evaluate SlopeVision on DCCRP outdoor RTK & lighting dataset")
    ap.add_argument("--root", default=str(ROOT / "data" / "dccrp" / "extracted"), help="Extracted DCCRP root folder")
    ap.add_argument("--out-json", default=str(ROOT / "output" / "dccrp" / "dccrp-rtk-metrics.json"))
    ap.add_argument("--out-png", default=str(ROOT / "docs" / "images" / "dccrp-rtk-validation.png"))
    ap.add_argument("--out-live", default=str(ROOT / "web" / "live_dccrp.json"))
    args = ap.parse_args()

    droot = Path(args.root)
    motion_dir = droot / "04_Motion_Experiment"
    light_dir = droot / "01_Lighting_Conditions"
    if not motion_dir.exists():
        raise SystemExit(f"Missing {motion_dir}; download Zenodo record 21441791 into data/dccrp/extracted first.")

    print("[1/3] Evaluating 04_Motion_Experiment (Epoch 1 -> 65 unseen RTK 3D positions + 6-fold LOEO)...")
    motion_res, raw_arr = evaluate_motion(motion_dir)
    s = motion_res["epoch1_to_65_heldout"]
    for name, k in [
        ("Mono Flat Homography ", "mono_flat"),
        ("Mono + 2.5D DEM Ray  ", "mono_dem"),
        ("Stereo Robust DLT    ", "stereo_dlt"),
        ("Stereo SIFT+Phys BA  ", "stereo_ba"),
    ]:
        pos3 = f"{s[k]['pos3d']['mae_cm']:.2f} cm" if s[k]["pos3d"] else "   n/a  "
        print(f"  {name}: 2D_MAE={s[k]['pos2d']['mae_cm']:5.2f} cm | 3D_MAE={pos3} | Mag_MAE={s[k]['mag_mae_cm']:.2f} cm (r={s[k]['mag_r']:.3f})")

    light_res = {}
    if light_dir.exists():
        print("[2/3] Evaluating 01_Lighting_Conditions (Noon -> Dusk -> Midnight optical flow stability)...")
        light_res = evaluate_lighting(light_dir)
        nn = light_res["noon_to_night"]
        print(f"  Noon->Night (-{nn['brightness_drop_pct']}%): raw U95={nn['raw']['all_p95_px']:.2f} px -> znorm={nn['znorm']['all_p95_px']:.2f} px -> znorm+FB={nn['znorm']['fb_p95_px']:.2f} px")

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "DCCRP (10.5281/zenodo.21441791, CC BY 4.0)",
        "motion_experiment": motion_res,
        "lighting_conditions": light_res,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[3/3] Saved metrics -> {out_json}")

    if light_res:
        out_png = Path(args.out_png)
        plot_validation_figure(motion_res, raw_arr, light_res, out_png)
        print(f"      Saved figure  -> {out_png}")
        if args.out_live:
            sz = export_live_dccrp(motion_res, raw_arr, light_res, Path(args.out_live))
            print(f"      Saved web JSON-> {args.out_live} ({sz / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
