# -*- coding: utf-8 -*-
"""Fixed-camera dense displacement inversion: the high-frequency monitoring track.

The multitemporal pipeline measures millimetres from photos taken at different visits. Between visits it is
blind - and that is exactly when a slope fails. This module covers the gap with one fixed camera:

    ArUco frame on the board  ->  per-frame homography  ->  metric orthophoto
    ->  dense displacement against the first frame (DIS optical flow)  ->  U95 / rate / warning

Everything downstream is in millimetres. The marker frame gives the metric scale, so no "pixels per
second" guesswork is involved, and the per-frame homography removes handheld jitter.

Public API
    detect_markers(img)                              -> {id: (4,2) corners, px}
    marker_centres(corners)                          -> {id: (2,) centre, px}
    board_homography(corners, markers_mm)            -> (H, rms_px, n_markers)   board mm -> image px
    metric_warp(img, H, roi_mm, mm_per_px)           -> orthophoto
    invert(frames, markers, fps=..., ...)            -> result dict (fields in mm, metrics, warning)
    save_report(result, out_png)                     -> figure

Units: the marker layout is given in millimetres in the board frame (x right, y down), matching the image
convention. `markers` may also be a layout JSON path (see `load_layout`).
"""
import json
import os

import cv2
import numpy as np

WARNING = {"rate_mm_s": 0.85, "hold_s": 2.0}      # same rule as the synthetic board, needs field calibration


# --------------------------------------------------------------------------------------------- markers
def _aruco_detector(dict_name="DICT_4X4_50", subpix=True):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    prm = cv2.aruco.DetectorParameters()
    if subpix:
        prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, prm)


def detect_markers(img, dict_name="DICT_4X4_50", detector=None):
    """Return {id: corners(4,2)} for the ArUco markers visible in a BGR or grey image."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = detector if detector is not None else _aruco_detector(dict_name)
    corners, ids, _ = det.detectMarkers(img)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def marker_centres(corners, perspective=False):
    """Return {id: (2,) centre}. Defaults to corner mean (lowest variance under border noise);
    set perspective=True to use exact diagonal intersection under severe foreshortening."""
    out = {}
    for i, c in corners.items():
        pts = c.reshape(4, 2).astype(np.float64)
        if perspective:
            A = np.stack([pts[2] - pts[0], pts[1] - pts[3]], 1)
            if abs(np.linalg.det(A)) > 1e-9:
                t = np.linalg.solve(A, pts[1] - pts[0])[0]
                out[i] = pts[0] + t * (pts[2] - pts[0])
                continue
        out[i] = pts.mean(0)
    return out


def load_layout(path):
    """Load a marker layout JSON: {"units": "mm"|"m", "dict": "DICT_4X4_50", "markers": {id: [x, y]}}."""
    with open(path, encoding="utf-8") as f:
        lay = json.load(f)
    scale = 1.0 if lay.get("units", "mm") == "mm" else 1000.0
    markers = {int(k): (float(v[0]) * scale, float(v[1]) * scale) for k, v in lay["markers"].items()}
    return lay.get("dict", "DICT_4X4_50"), markers


def normalise_markers(markers):
    """Accept {id: [x, y]} in metres or millimetres, or a layout path. Returns (dict_name, {id: (x_mm, y_mm)})."""
    if isinstance(markers, str):
        return load_layout(markers)
    vals = [abs(float(v[0])) for v in markers.values()] + [abs(float(v[1])) for v in markers.values()]
    scale = 1000.0 if vals and max(vals) < 10.0 else 1.0        # metres vs millimetres
    out = {int(k): (float(v[0]) * scale, float(v[1]) * scale) for k, v in markers.items()}
    return "DICT_4X4_50", out


def board_homography(corners, markers_mm, dict_name="DICT_4X4_50", ransac_px=3.0, max_rms_px=6.0):
    """Homography board-millimetres -> image pixels from the marker centres in view.

    Uses RANSAC when >=5 markers are visible (rejects glare/occluded outlier markers) and refits on inliers.
    """
    det = marker_centres(corners)
    common = [i for i in det if i in markers_mm]
    if len(common) < 4:
        return None, float("nan"), len(common)
    src = np.array([markers_mm[i] for i in common], np.float32)
    dst = np.array([det[i] for i in common], np.float32)
    if len(common) >= 5:
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
        if H is None or mask is None or int(mask.sum()) < 4:
            return None, float("nan"), len(common)
        inl = mask.ravel().astype(bool)
        if inl.sum() >= 4:
            H_ref, _ = cv2.findHomography(src[inl], dst[inl], 0)
            if H_ref is not None:
                H = H_ref
        src_eval, dst_eval, n_used = src[inl], dst[inl], int(inl.sum())
    else:
        H, _ = cv2.findHomography(src, dst, 0)                  # exact with 4 points
        src_eval, dst_eval, n_used = src, dst, len(common)
    if H is None:
        return None, float("nan"), len(common)
    proj = cv2.perspectiveTransform(src_eval.reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(((proj - dst_eval) ** 2).sum(1).mean()))
    if max_rms_px is not None and rms > max_rms_px:
        return None, rms, n_used
    return H, rms, n_used


def board_bounds(markers_mm):
    xs = [v[0] for v in markers_mm.values()]
    ys = [v[1] for v in markers_mm.values()]
    return min(xs), max(xs), min(ys), max(ys)


def metric_warp(img, H, bounds_mm, mm_per_px, margin_mm=0.0):
    """Warp to a metric orthophoto. Returns (ortho, (W, H)) where the ortho covers the marker bbox + margin."""
    x0, x1, y0, y1 = bounds_mm
    x0 -= margin_mm
    y0 -= margin_mm
    x1 += margin_mm
    y1 += margin_mm
    W = max(8, int(round((x1 - x0) / mm_per_px)))
    Hh = max(8, int(round((y1 - y0) / mm_per_px)))
    A = np.array([[1.0 / mm_per_px, 0.0, -x0 / mm_per_px],
                  [0.0, 1.0 / mm_per_px, -y0 / mm_per_px],
                  [0.0, 0.0, 1.0]], np.float64)
    # H maps board millimetres -> image pixels, while warpPerspective needs image -> orthophoto, hence H^-1
    M = A @ np.linalg.inv(H)
    return cv2.warpPerspective(img, M, (W, Hh), flags=cv2.INTER_LINEAR), (W, Hh)


def _roi_mask(shape, margin_px):
    H, W = shape
    m = np.zeros((H, W), np.uint8)
    m[margin_px:H - margin_px, margin_px:W - margin_px] = 1
    return m.astype(bool)


# --------------------------------------------------------------------------------------------- flow
def _rate(u95, t, fps):
    """Rate of the U95 displacement: smooth over ~0.6 s, differentiate, then median-filter the spikes.

    A raw frame-to-frame gradient is dominated by optical-flow noise and fires the warning state machine on
    start-up; the time-window smooth plus median keeps the real acceleration and drops those spikes.
    """
    u95 = np.asarray(u95, float)
    t = np.asarray(t, float)
    if len(u95) < 4:
        return np.zeros_like(u95)
    win = max(3, int(round(0.6 * fps)) | 1)
    us = _smooth(u95, win)
    vs = np.gradient(us, t)
    if len(vs) >= 5:
        vs = np.array([np.median(vs[max(0, i - 2):i + 3]) for i in range(len(vs))])
    vs = np.maximum(vs, 0.0)                            # displacement only grows down-slope
    head = min(len(vs), win)
    if head > 1:
        vs[:head] = 0.0                                 # no rate while the smoother is still filling
    return vs


def _smooth(x, win=5):
    x = np.asarray(x, float)
    if len(x) < win:
        return x
    k = np.ones(win) / win
    pad = win // 2
    return np.convolve(np.pad(x, pad, mode="edge"), k, mode="valid")


def normalize_photometric(gray, mode="znorm", sigma=15.0, eps=8.0):
    """Illumination-invariant preprocessing for optical flow on wet/raining soil surfaces.

    `znorm` (default): 5x5 median suppresses sharp water specular glints, followed by local Gaussian Z-score
    normalisation so multiplicative albedo darkening (soil wetting) and smooth shadow/exposure drift cancel out.
    `raw`: legacy 5x5 Gaussian blur (sensitive to brightness shifts, kept for ablation comparison).
    """
    if mode == "raw":
        return cv2.GaussianBlur(gray, (5, 5), 0)
    g = cv2.medianBlur(gray, 5).astype(np.float32)
    mu = cv2.GaussianBlur(g, (0, 0), sigma)
    sq = cv2.GaussianBlur(g * g, (0, 0), sigma)
    sd = np.sqrt(np.maximum(sq - mu * mu, 0.0) + eps * eps)
    return np.clip(128.0 + 42.0 * (g - mu) / sd, 0.0, 255.0).astype(np.uint8)


def calc_flow_fb(dis, ref_gray, cur_gray, fb_max_px=1.5, min_grad=5.0):
    """Forward-backward consistency + texture gradient gating for dense optical flow.

    Suppresses false displacement spikes caused by foreground occlusions (operators, raindrops,
    wind-blown leaves) and low-SNR night shadows while preserving smooth slope deformation.
    """
    f12 = dis.calc(ref_gray, cur_gray, None)
    if fb_max_px is None or fb_max_px <= 0:
        return f12, np.ones(ref_gray.shape, dtype=bool)
    f21 = dis.calc(cur_gray, ref_gray, None)
    h, w = ref_gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bx = cv2.remap(f21[:, :, 0], xx + f12[:, :, 0], yy + f12[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    by = cv2.remap(f21[:, :, 1], xx + f12[:, :, 0], yy + f12[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb = np.hypot(f12[:, :, 0] + bx, f12[:, :, 1] + by)
    valid = fb <= float(fb_max_px)
    if min_grad is not None and min_grad > 0:
        gx1 = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy1 = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        gx2 = cv2.Sobel(cur_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy2 = cv2.Sobel(cur_gray, cv2.CV_32F, 0, 1, ksize=3)
        thr = float(min_grad)
        valid &= (np.hypot(gx1, gy1) >= thr) & (np.hypot(gx2, gy2) >= thr)
    return f12, valid


def _complete_flow(field, valid):
    """Interpolate small FB holes from measured vectors only, without changing confidence."""
    if valid.all():
        return field
    measured = np.where(valid[..., None], field, 0.0)
    window = (15, 15)
    support = cv2.boxFilter(valid.astype(np.float32), -1, window, normalize=False,
                            borderType=cv2.BORDER_CONSTANT)
    total = cv2.boxFilter(measured, -1, window, normalize=False, borderType=cv2.BORDER_CONSTANT)
    fill = ~valid & (support >= 8)
    measured[fill] = total[fill] / support[fill, None]
    return measured


def invert(frames, markers, fps=10.0, mm_per_px=1.0, margin_mm=0.0, dict_name=None,
           warning=None, progress=True, out_fields=64, photometric="znorm", fb_max_px=1.5):
    """Invert displacement from a fixed-camera sequence.

    frames : list of BGR arrays (or a video path / directory of images)
    markers: {id: [x, y]} in mm (or metres, auto-detected) or a layout JSON path
    photometric: 'znorm' (illumination/wetting invariant, default) | 'raw' (legacy Gaussian blur)
    fb_max_px: forward-backward consistency threshold in px (None to disable occlusion gating)
    Returns dict with per-frame {t, u95, mean, peak, rate, valid_ratio, field (out_fields^2, mm), markers}
    and the warning state. The displacement field is measured against the first frame, in millimetres.
    """
    layout_dict, markers_mm = normalise_markers(markers)
    dict_name = dict_name or layout_dict
    warning = dict(warning or WARNING)

    frames = _as_frames(frames)
    if not frames:
        raise ValueError("no frames")
    bounds = board_bounds(markers_mm)

    ref_ortho, shape = None, None
    roi = None
    out = {"frames": [], "meta": {"fps": fps, "mm_per_px": mm_per_px, "n_frames": len(frames),
                                  "photometric": photometric, "fb_max_px": fb_max_px,
                                  "markers": {str(k): list(v) for k, v in markers_mm.items()},
                                  "warning": warning}, "warning": None}
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setUseSpatialPropagation(True)
    detector = _aruco_detector(dict_name)
    H_last = None
    n_reused = 0
    for k, img in enumerate(frames):
        corners = detect_markers(img, dict_name, detector=detector)
        H, rms, n_used = board_homography(corners, markers_mm, dict_name)
        reused = H is None
        if H is None:
            H = H_last                                  # keep the last good pose rather than dropping the frame
        else:
            H_last = H
        if H is None:
            continue
        if reused:
            n_reused += 1
        ortho, shape = metric_warp(img, H, bounds, mm_per_px, margin_mm)
        gray = cv2.cvtColor(ortho, cv2.COLOR_BGR2GRAY)
        cur = normalize_photometric(gray, mode=photometric)
        if ref_ortho is None:
            ref_ortho = cur
            roi = _roi_mask(gray.shape, max(2, int(0.04 * min(gray.shape))))
        flow_px, valid = calc_flow_fb(dis, ref_ortho, cur, fb_max_px=fb_max_px)
        valid_ratio = float(valid[roi].mean())
        U = _complete_flow(flow_px, valid) * mm_per_px
        mag = np.hypot(U[..., 0], U[..., 1])
        vals = mag[roi]
        step = max(1, gray.shape[0] // out_fields)
        field = mag[::step, ::step][:out_fields, :out_fields]
        out["frames"].append({
            "t": k / float(fps),
            "u95": float(np.percentile(vals, 95)),
            "mean": float(vals.mean()),
            "peak": float(vals.max()),
            "valid_ratio": round(valid_ratio, 4),
            "markers": int(n_used),
            "pose_reused": bool(reused),
            "rms_px": None if np.isnan(rms) else float(rms),
            "field": np.round(field, 2).tolist(),
            "U": np.stack([U[::step, ::step][:out_fields, :out_fields, 0],
                           U[::step, ::step][:out_fields, :out_fields, 1]], -1).round(2).tolist(),
        })
        if progress and (k % 10 == 0 or k == len(frames) - 1):
            print(f"  frame {k + 1}/{len(frames)}  U95={out['frames'][-1]['u95']:.2f} mm  "
                  f"markers={n_used}  rms={rms:.2f} px" if not np.isnan(rms) else
                  f"  frame {k + 1}/{len(frames)}  U95={out['frames'][-1]['u95']:.2f} mm", flush=True)

    t = np.array([f["t"] for f in out["frames"]])
    u95 = np.array([f["u95"] for f in out["frames"]])
    vs = _rate(u95, t, fps)
    for f, v in zip(out["frames"], vs):
        f["rate"] = float(v)

    # warning state machine: rate >= threshold held for hold_s seconds
    held, trig = 0.0, None
    for f in out["frames"]:
        if f["rate"] >= warning["rate_mm_s"]:
            held += 1.0 / fps
            if held >= warning["hold_s"] and trig is None:
                trig = f["t"]
        else:
            held = 0.0
    out["warning"] = {"rule": warning, "time": trig}
    out["meta"]["duration"] = float(t[-1]) if len(t) else 0.0
    out["meta"]["pose_reused_frames"] = int(n_reused)
    return out


def _as_frames(frames):
    """Accept a list/array of images, a video path, or a directory of images."""
    if isinstance(frames, (list, tuple)):
        return list(frames)
    if isinstance(frames, np.ndarray) and frames.ndim == 3:
        return [frames]
    path = str(frames)
    if os.path.isdir(path):
        files = sorted(os.path.join(path, f) for f in os.listdir(path)
                       if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")))
        return [cv2.imread(f, cv2.IMREAD_COLOR) for f in files]
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


# --------------------------------------------------------------------------------------------- report
def save_report(result, out_png, title="固定机位位移反演"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fr = result["frames"]
    if not fr:
        raise ValueError("empty result")
    t = np.array([f["t"] for f in fr])
    u95 = np.array([f["u95"] for f in fr])
    rate = np.array([f["rate"] for f in fr])
    peak = int(np.argmax(u95))
    H = np.array(fr[peak]["U"], float)
    mag = np.hypot(H[..., 0], H[..., 1])

    fig = plt.figure(figsize=(11.5, 4.2))
    ax1 = fig.add_subplot(1, 3, 1)
    im = ax1.imshow(mag, cmap="inferno")
    ax1.set_title(f"t = {t[peak]:.1f} s  位移幅值 (mm)", fontsize=10)
    ax1.set_xticks([]); ax1.set_yticks([])
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(t, u95, color="#1f3b57", lw=2)
    ax2.set_title("U95 位移 (mm)", fontsize=10); ax2.grid(alpha=.25)
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(t, rate, color="#b3261e", lw=2)
    ax3.axhline(result["warning"]["rule"]["rate_mm_s"], color="#b3261e", ls=":", lw=1)
    if result["warning"]["time"] is not None:
        ax3.axvline(result["warning"]["time"], color="#b3261e", lw=1.2)
    ax3.set_title("速率 (mm/s) 与阈值", fontsize=10); ax3.grid(alpha=.25)
    fig.suptitle(title, fontsize=12, color="#142f40")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="fixed-camera displacement inversion (ArUco + DIS optical flow)")
    ap.add_argument("--video", required=True, help="video path or directory of images")
    ap.add_argument("--layout", required=True, help="marker layout JSON ({units, markers:{id:[x,y]}})")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--mm-per-px", type=float, default=1.0)
    ap.add_argument("--photometric", default="znorm", choices=["znorm", "raw"],
                    help="znorm: illumination/wetting invariant (default); raw: Gaussian blur only")
    ap.add_argument("--out", default=None, help="result JSON path")
    ap.add_argument("--report", default=None, help="report PNG path")
    args = ap.parse_args(argv)

    res = invert(args.video, args.layout, fps=args.fps, mm_per_px=args.mm_per_px, photometric=args.photometric)
    out = args.out or os.path.splitext(args.video.rstrip("\\/"))[0] + "_flow.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"meta": res["meta"], "warning": res["warning"],
                   "frames": [{k: v for k, v in fr.items() if k not in ("U",)} for fr in res["frames"]]}, f)
    print("saved", out)
    if args.report:
        print("report", save_report(res, args.report))
    print("U95 peak %.2f mm, rate peak %.2f mm/s, warning at %s" % (
        max(f["u95"] for f in res["frames"]), max(f["rate"] for f in res["frames"]),
        res["warning"]["time"]))
    return res


if __name__ == "__main__":
    main()
