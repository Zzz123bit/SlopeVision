# -*- coding: utf-8 -*-
"""Benchmark the fixed-camera displacement inversion on a sequence with known ground truth.

A soil-textured board with four ArUco markers is rendered under a growing Gaussian scour field, plus
handheld-style camera jitter (rotation, translation, scale). `slopevision.flow` has to recover the metric
displacement, so the benchmark can report the actual error instead of a plausible-looking cloud.

Run:  python bench/flow_demo.py [--frames 150] [--fps 10]
Out:  output/flow/flow-bench.json, output/flow/flow-bench.png, output/flow/frames/*.png (a few samples)
"""
import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np

from slopevision import flow

PX_PER_MM = 1.0
SIDE_MM = 900.0
MARKER_MM = 60.0
MARKER_IDS = [0, 1, 2, 3]
MARKER_XY = {0: (80, 80), 1: (820, 80), 2: (820, 820), 3: (80, 820)}


def make_texture(seed=3):
    """Soil-like board: multi-scale brown noise with visible grain, stones, a rill.

    The grain matters: optical flow cannot estimate displacement where the texture is smooth, so a board of
    only low-frequency noise would make the benchmark measure the texture rather than the algorithm."""
    rng = np.random.default_rng(seed)
    n = int(SIDE_MM * PX_PER_MM)
    layers, weights = [], []
    for sigma, w in ((0.6, 1.6), (1.5, 1.4), (4, 1.0), (14, 0.8), (45, 0.6)):
        base = rng.normal(0, 1, (n, n)).astype(np.float32)
        layers.append(cv2.GaussianBlur(base, (0, 0), sigma) * w)
        weights.append(w)
    tex = sum(layers)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    col = np.zeros((n, n, 3), np.uint8)
    col[..., 2] = (55 + 70 * tex).clip(0, 255)          # BGR: brown
    col[..., 1] = (70 + 78 * tex).clip(0, 255)
    col[..., 0] = (90 + 95 * tex).clip(0, 255)
    # gravel: many small high-contrast stones give the flow local structure
    for _ in range(900):
        cx, cy = rng.integers(4, n - 4, 2)
        r = int(rng.integers(1, 5))
        g = int(rng.integers(110, 200))
        cv2.circle(col, (int(cx), int(cy)), r, (g, g + 8, g + 14), -1)
    for _ in range(160):
        cx, cy = rng.integers(20, n - 20, 2)
        r = int(rng.integers(4, 12))
        cv2.circle(col, (int(cx), int(cy)), r, (150, 160, 170), -1)
        cv2.circle(col, (int(cx), int(cy)), max(1, r - 3), (120, 130, 140), -1)
    # a rill (dark groove) to give the flow something anisotropic to track
    pts = np.array([[140, 300], [280, 380], [420, 430], [620, 470], [760, 560]], np.int32)
    cv2.polylines(col, [pts], False, (55, 60, 70), 14, cv2.LINE_AA)
    return col


def make_marker_layer():
    """Markers sit on the rigid frame, so they are composited *after* the soil deforms and follow only the
    camera. Drawing them into the soil texture would let the homography absorb the real displacement."""
    n = int(SIDE_MM * PX_PER_MM)
    layer = np.zeros((n, n, 3), np.uint8)
    mask = np.zeros((n, n), np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    msize = int(MARKER_MM * PX_PER_MM)
    for i in MARKER_IDS:
        img = np.dstack([cv2.aruco.generateImageMarker(d, i, msize)] * 3)
        cx, cy = MARKER_XY[i]
        x0, y0 = int(cx - msize / 2), int(cy - msize / 2)
        layer[y0:y0 + msize, x0:x0 + msize] = img
        cv2.rectangle(layer, (x0 - 5, y0 - 5), (x0 + msize + 5, y0 + msize + 5), (25, 25, 25), 3)
        mask[y0 - 6:y0 + msize + 6, x0 - 6:x0 + msize + 6] = 255
    return layer, mask


def gt_field(n_frames, fps, amp_mm=34.0, sigma_mm=150.0):
    """Ground-truth displacement: one growing Gaussian bump, relative to frame 0."""
    n = int(SIDE_MM * PX_PER_MM)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    cx, cy = 470.0, 560.0
    g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma_mm ** 2))).astype(np.float32)
    out = []
    for k in range(n_frames):
        s = k / max(n_frames - 1, 1)
        a = amp_mm * (0.5 - 0.5 * np.cos(np.pi * s))       # smooth 0 -> amp
        out.append(np.stack([np.zeros_like(g), a * g], -1))  # (H,W,2) mm, direction +y (downhill)
    return out


def jitter(n_frames, fps, seed=5):
    """Handheld-style camera motion: small rotation + translation + scale per frame."""
    rng = np.random.default_rng(seed)
    n = int(SIDE_MM * PX_PER_MM)
    center = np.array([[1, 0, n / 2], [0, 1, n / 2], [0, 0, 1]], np.float64)
    inv = np.linalg.inv(center)
    Hs = []
    for k in range(n_frames):
        t = k / max(n_frames - 1, 1)
        ang = np.deg2rad(0.55 * np.sin(2 * np.pi * t * 2.2 + 0.4)) + np.deg2rad(0.15) * rng.normal()
        s = 1.0 + 0.008 * np.sin(2 * np.pi * t * 1.7)
        dx, dy = 7 * np.sin(2 * np.pi * t * 1.3), 6 * np.cos(2 * np.pi * t * 0.9)
        R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]]) * s
        T = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)
        Hs.append(T @ center @ R @ inv)
    return Hs


def render(texture, gts, Hs, fps, stress=False, seed=9):
    frames = []
    rng = np.random.default_rng(seed)
    n = texture.shape[1]
    if stress:
        # Printed ArUco markers sit on a white quiet zone so oblique perspective detection remains reliable
        layer = np.zeros((n, n, 3), np.uint8)
        mask = np.zeros((n, n), np.uint8)
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        msize = int(MARKER_MM * PX_PER_MM)
        pad = 12
        for i in MARKER_IDS:
            img = np.dstack([cv2.aruco.generateImageMarker(d, i, msize)] * 3)
            cx, cy = MARKER_XY[i]
            x0, y0 = int(cx - msize / 2), int(cy - msize / 2)
            layer[y0 - pad:y0 + msize + pad, x0 - pad:x0 + msize + pad] = 245
            layer[y0:y0 + msize, x0:x0 + msize] = img
            mask[y0 - pad:y0 + msize + pad, x0 - pad:x0 + msize + pad] = 255
        src_q = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
        dst_q = np.float32([[110, 80], [n - 110, 65], [n - 30, n - 45], [35, n - 55]])
        H_oblique = cv2.getPerspectiveTransform(src_q, dst_q)
    else:
        layer, mask = make_marker_layer()
        H_oblique = np.eye(3, dtype=np.float64)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    for k, (gt, Hc) in enumerate(zip(gts, Hs)):
        # soil displaced by gt -> sample the texture at (x - u)
        map_x = xx - gt[..., 0] * PX_PER_MM
        map_y = yy - gt[..., 1] * PX_PER_MM
        fr = cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if stress:
            s = k / max(len(gts) - 1, 1)
            fr = fr.astype(np.float32)
            # Progressive wetting darkening front + exposure flicker + scour darkening + water specular glints
            front = 1.0 / (1.0 + np.exp(-(yy - (100 + 800 * s)) / 70.0))
            wet_gain = 1.0 - 0.42 * (1.0 - front) - 0.12 * s
            flicker = 1.0 + 0.08 * np.sin(2 * np.pi * s * 3.7)
            scour_dark = np.clip(1.0 - 0.01 * np.hypot(gt[..., 0], gt[..., 1]), 0.72, 1.0)
            fr = fr * (wet_gain * flicker * scour_dark)[..., None]
            if k > 5:
                for _ in range(14):
                    gx, gy = int(rng.integers(140, n - 140)), int(rng.integers(140, n - 140))
                    cv2.ellipse(fr, (gx, gy), (int(rng.integers(3, 9)), int(rng.integers(2, 4))),
                                float(rng.uniform(0, 180)), 0, 360, (245, 245, 250), -1)
            fr = np.clip(fr, 0, 255).astype(np.uint8)
        H_tot = Hc @ H_oblique
        fr = cv2.warpPerspective(fr, H_tot, (n, n), flags=cv2.INTER_LINEAR)
        ml = cv2.warpPerspective(layer, H_tot, (n, n), flags=cv2.INTER_LINEAR)
        mm = cv2.warpPerspective(mask, H_tot, (n, n), flags=cv2.INTER_NEAREST)
        fr[mm > 0] = ml[mm > 0]
        if stress and 40 <= k <= 46:
            p0 = cv2.perspectiveTransform(np.array([[[80.0, 80.0]]], np.float32), H_tot)[0, 0]
            cv2.circle(fr, (int(p0[0]), int(p0[1])), 55, (70, 70, 70), -1)
        fr = cv2.GaussianBlur(fr, (3, 3), 0)
        noise = np.random.default_rng(k).normal(0, 3.5 if stress else 3.0, fr.shape)
        fr = np.clip(fr + noise, 0, 255).astype(np.uint8)
        frames.append(fr)
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "flow"))
    ap.add_argument("--stress", action="store_true",
                    help="rainfall stress benchmark: wetting darkening, glints, oblique tilt and marker occlusion")
    ap.add_argument("--photometric", default="znorm", choices=["znorm", "raw"],
                    help="photometric mode passed to slopevision.flow.invert")
    ap.add_argument("--emit-board", action="store_true",
                    help="also write web/live_flow.json for the /live board (fields base64-encoded)")
    args = ap.parse_args()

    out_dir = args.out
    os.makedirs(os.path.join(out_dir, "frames"), exist_ok=True)
    mode_tag = "rainfall stress" if args.stress else "clean jitter"
    print(f"[1/4] rendering {args.frames} frames ({SIDE_MM:.0f} mm board, {PX_PER_MM} px/mm, {mode_tag})")
    tex = make_texture()
    gts = gt_field(args.frames, args.fps)
    Hs = jitter(args.frames, args.fps)
    frames = render(tex, gts, Hs, args.fps, stress=args.stress)
    for k in (0, args.frames // 2, args.frames - 1):
        cv2.imwrite(os.path.join(out_dir, "frames", f"frame_{k:03d}.png"), frames[k])

    print(f"[2/4] inverting displacement (ArUco homography + DIS optical flow, photometric={args.photometric})")
    res = flow.invert(frames, {str(i): MARKER_XY[i] for i in MARKER_IDS},
                      fps=args.fps, mm_per_px=1.0, photometric=args.photometric, progress=True)

    print("[3/4] scoring against ground truth")
    # score against the *same* region the inverse sees: the orthophoto covers the marker bbox (80..820 mm)
    x0, x1, y0, y1 = flow.board_bounds({int(i): v for i, v in MARKER_XY.items()})
    cy0, cx0 = int(y0), int(x0)
    cy1, cx1 = int(y1), int(x1)
    true_u95, true_peak = [], []
    for gt in gts[:len(res["frames"])]:
        mag = np.hypot(gt[..., 0], gt[..., 1])[cy0:cy1, cx0:cx1]
        m = int(0.04 * min(mag.shape))
        true_u95.append(float(np.percentile(mag[m:-m, m:-m], 95)))
        true_peak.append(float(mag.max()))
    true_u95 = np.array(true_u95)
    rec_u95 = np.array([f["u95"] for f in res["frames"]])
    t = np.array([f["t"] for f in res["frames"]])
    err = rec_u95 - true_u95
    scale = max(true_u95.max(), 1e-6)

    # warning comparison: first time each curve holds above the rule for hold_s
    def trig_time(curve):
        rule = res["warning"]["rule"]
        ft = t[1] - t[0] if len(t) > 1 else 1.0
        held = 0.0
        for ti, v in zip(t, curve):
            if v >= rule["rate_mm_s"]:
                held += ft
                if held >= rule["hold_s"]:
                    return float(ti)
            else:
                held = 0.0
        return None

    true_rate = np.gradient(true_u95, t)
    rec_rate = np.array([f["rate"] for f in res["frames"]])
    stats = {
        "n_frames": len(res["frames"]),
        "true_u95_peak_mm": float(true_u95.max()),
        "rec_u95_peak_mm": float(rec_u95.max()),
        "u95_rmse_mm": float(np.sqrt((err ** 2).mean())),
        "u95_mae_mm": float(np.abs(err).mean()),
        "u95_rel_error_peak": float(abs(err[np.argmax(true_u95)]) / scale),
        "zero_frame_bias_mm": float(rec_u95[0]),
        "true_rate_peak_mm_s": float(true_rate.max()),
        "rec_rate_peak_mm_s": float(rec_rate.max()),
        "warning_time_rec_s": trig_time(rec_rate),
        "warning_time_true_s": trig_time(true_rate),
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    print("[4/4] report")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(12.5, 7.2))
    ax = fig.add_subplot(2, 2, 1)
    mid = len(res["frames"]) // 2
    rec_field = np.hypot(np.array(res["frames"][mid]["U"])[..., 0], np.array(res["frames"][mid]["U"])[..., 1])
    im = ax.imshow(rec_field, cmap="inferno")
    ax.set_title(f"反演位移幅值 t={res['frames'][mid]['t']:.1f}s (mm)", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
    ax2 = fig.add_subplot(2, 2, 2)
    im2 = ax2.imshow(np.hypot(gts[mid][..., 0], gts[mid][..., 1]), cmap="inferno")
    ax2.set_title(f"真值位移幅值 t={res['frames'][mid]['t']:.1f}s (mm)", fontsize=10)
    ax2.set_xticks([]); ax2.set_yticks([]); fig.colorbar(im2, ax=ax2, fraction=.046, pad=.03)
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(t, true_u95, color="#142f40", lw=2.4, label="真值")
    ax3.plot(t, rec_u95, color="#b3261e", lw=1.8, ls="--", label="反演")
    ax3.set_title("U95 对比 (mm)", fontsize=10); ax3.grid(alpha=.25); ax3.legend(fontsize=9)
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(t, rec_rate, color="#b3261e", lw=1.8, label="反演速率")
    ax4.plot(t, true_rate, color="#142f40", lw=2.0, ls="--", label="真值速率")
    ax4.axhline(res["warning"]["rule"]["rate_mm_s"], color="#b3261e", ls=":", lw=1)
    for tt, cc, lb, dy in ((stats["warning_time_true_s"], "#142f40", "真值触发", 20),
                           (stats["warning_time_rec_s"], "#b3261e", "反演触发", -16)):
        if tt is not None:
            ax4.axvline(tt, color=cc, lw=1.1)
            ax4.annotate(f"{lb} {tt:.1f} s", (tt, res["warning"]["rule"]["rate_mm_s"]), fontsize=8,
                         color=cc, xytext=(6, dy), textcoords="offset points")
    ax4.set_title("速率 (mm/s) 与预警阈值", fontsize=10); ax4.grid(alpha=.25); ax4.legend(fontsize=9)
    title_mode = (f"降雨压力基准（润湿变暗 + 反光 + 斜拍 + 遮挡，{args.photometric}）"
                  if args.stress else f"合成基准（相机抖动 + 已知形变场，{args.photometric}）")
    fig.suptitle(f"固定机位 2D 位移反演 · {title_mode}", fontsize=12, color="#142f40")
    fig.tight_layout()
    png = os.path.join(out_dir, "flow-bench.png")
    fig.savefig(png, dpi=135); plt.close(fig)

    with open(os.path.join(out_dir, "flow-bench.json"), "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "meta": res["meta"], "warning": res["warning"],
                   "u95_true": true_u95.round(3).tolist(), "u95_rec": rec_u95.round(3).tolist(),
                   "rate_true": true_rate.round(3).tolist(), "rate_rec": rec_rate.round(3).tolist()},
                  f, ensure_ascii=False, indent=1)
    print("saved", png, "and flow-bench.json")

    if args.emit_board:
        emit_board(res, frames, fps=args.fps, out=os.path.join(ROOT, "web", "live_flow.json"))
        print("board asset: web/live_flow.json")


def emit_board(res, frames, fps, out, view_every=5, view_px=320):
    """Write the payload the /live board consumes when its source is switched to the flow track.

    Fields are uint16 at 1/10 mm (base64) so 150 frames still fit in about a megabyte; camera frames are
    JPEG thumbnails sampled every `view_every` frames, as the board's image panel expects.
    """
    import base64

    fr_out = []
    for k, f in enumerate(res["frames"]):
        field = np.asarray(f["field"], np.float32)          # mm, already downsampled by flow.invert
        q = np.clip(field * 10, 0, 65535).astype(np.uint16)
        item = {"t": round(float(f["t"]), 2), "u95": round(float(f["u95"]), 2),
                "rate": round(float(f["rate"]), 3), "peak": round(float(f["peak"]), 2),
                "w": 10,
                "f": base64.b64encode(q.tobytes()).decode()}
        if k % view_every == 0 and k < len(frames):
            img = frames[k]
            h, w = img.shape[:2]
            s = view_px / max(w, h)
            small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            ok, enc = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            if ok:
                item["view"] = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode()
        fr_out.append(item)

    payload = {"meta": {"source": "flow", "label": "位移反演回放（合成基准）",
                        "duration": res["meta"].get("duration", fr_out[-1]["t"]),
                        "fps": fps, "n_frames": len(fr_out), "mm_per_px": res["meta"]["mm_per_px"],
                        "board_mm": SIDE_MM, "view_px": view_px,
                        "warning": res["warning"]["rule"]},
               "warning": res["warning"],
               "frames": fr_out}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print("saved", out, round(os.path.getsize(out) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
