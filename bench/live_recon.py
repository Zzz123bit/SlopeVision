# -*- coding: utf-8 -*-
"""Reconstruct the live board's 3D scene at several moments of the erosion timeline.

True per-frame reconstruction is not real time (VGGT costs ~25 s per epoch), so the board plays a set of
reconstructed keyframes and switches between them as the timeline advances. Each keyframe goes through the
same path a field survey would:

    render N photographs from a camera ring -> VGGT -> drop sky points -> level by the soil plane
    -> ICP-align onto the first keyframe (independent runs land in different world frames)

Run:  python bench/live_recon.py --epochs 0,15,30,45,60,75,90 --views 10
Out:  web/live_scene_series.json  (base64 float32 xyz + uint8 rgb per keyframe)
      web/live_scene.json         (the middle keyframe, kept for the single-cloud fallback)
"""
import argparse
import base64
import json
import os
import shutil
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np

from slopevision import live

SKY = np.array([86.0, 94.0, 104.0])


def scene_surface(epoch_t):
    x, y, z0 = live.base_surface()
    tex = live.textured_color(x, y)
    shapes, soil = live.unit_shapes(x, y)
    vol = live.volume_curve(epoch_t)
    pit = live.pit_progress(epoch_t)
    shape = 0.72 * shapes["gully"] + 0.28 * pit * shapes["pit"]
    if shape.sum() == 0:
        shape = shapes["gully"]
    d = (vol / 1000.0) * shape + (live.V_DEP * vol / 1000.0) * shapes["fan"]
    return z0 - d, tex


def render_views(epoch_t, views, out_dir, width=640, height=480):
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(out_dir, f))
    h, tex = scene_surface(epoch_t)
    radius, height_ = 1.55, 0.95
    for i in range(views):
        az = np.deg2rad(20 + 320 * i / views)
        eye = (radius * np.sin(az), -radius * np.cos(az), height_)
        r = live.Renderer(eye=eye, target=(0.0, 0.0, 0.02), focal=330, width=width, height=height)
        img = r.render(h, tex)
        cv2.imwrite(os.path.join(out_dir, f"view_{i:02d}.png"),
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def level_and_filter(rec, n_points):
    """Sky removal, levelling by the soil top, decimation. Returns (points, colours)."""
    pts = np.asarray(rec["points"], np.float32)
    cols = np.asarray(rec["colors"], np.uint8)
    finite = np.isfinite(pts).all(1)
    pts, cols = pts[finite], cols[finite]
    keep = np.linalg.norm(cols.astype(np.float32) - SKY, axis=1) > 24.0
    centre = pts[keep].mean(0) if keep.any() else pts.mean(0)
    radius = np.linalg.norm(pts - centre, axis=1)
    keep &= radius < np.percentile(radius, 98.5)
    pts, cols = pts[keep], cols[keep]

    r, g, b = cols[:, 0].astype(np.float32), cols[:, 1].astype(np.float32), cols[:, 2].astype(np.float32)
    brown = (r > 92) & (r > g + 6) & (r > b + 18)
    if brown.sum() > 200:
        top = pts[brown]
        c0 = top.mean(0)
        _, _, vt = np.linalg.svd(top - c0, full_matrices=False)
        n = vt[2]
        if n[2] < 0:
            n = -n
        z = np.array([0.0, 0.0, 1.0])
        v = np.cross(n, z)
        s = np.linalg.norm(v)
        cth = float(n @ z)
        if s > 1e-8:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R = np.eye(3) + vx + vx @ vx * ((1 - cth) / (s * s))
        else:
            R = np.eye(3) if cth > 0 else np.diag([1.0, -1.0, -1.0])
        pts = (pts - c0) @ R.T + c0
        if np.median((pts - c0)[:, 2]) > 0:
            pts = np.stack([pts[:, 0], pts[:, 1], 2 * c0[2] - pts[:, 2]], 1)

    if len(pts) > n_points:
        idx = np.linspace(0, len(pts) - 1, n_points).astype(int)
        pts, cols = pts[idx], cols[idx]
    return pts.astype(np.float32), cols


def _best_fit(a, b):
    ca, cb = a.mean(0), b.mean(0)
    H = (a - ca).T @ (b - cb)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    return R, cb - R @ ca


def icp(src, dst, iters=30):
    """Point-to-point ICP: independent VGGT runs land in different world frames, so every keyframe is
    registered onto the first one before the board can interpolate or switch between them."""
    from scipy.spatial import cKDTree
    tree = cKDTree(dst)
    cur = src.copy()
    for _ in range(iters):
        d, i = tree.query(cur)
        keep = d < np.percentile(d, 80)
        if keep.sum() < 50:
            break
        R, t = _best_fit(cur[keep], dst[i[keep]])
        cur = cur @ R.T + t
    return cur


def _b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", default="0,15,30,45,60,75,90")
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--points", type=int, default=18000)
    args = ap.parse_args()
    epochs = [float(v) for v in args.epochs.split(",") if v.strip()]

    from slopevision import recon

    views_dir = os.path.join(ROOT, "workspace", "live_views")
    t0 = time.time()
    frames, clouds, base_pts = [], [], None
    base_centre = base_span = None
    for k, t in enumerate(epochs):
        print(f"[{k+1}/{len(epochs)}] t={t:g}s: rendering {args.views} views", flush=True)
        render_views(t, args.views, views_dir)
        rec = recon.reconstruct_vggt(views_dir, max_images=args.views, max_width=392)
        pts, cols = level_and_filter(rec, args.points)
        if base_pts is None:
            base_centre = pts.mean(0)
            base_span = float(np.percentile(np.abs(pts - base_centre), 99.5))
            base_ref = pts[:: max(1, len(pts) // 6000)].copy()
            base_pts = pts.copy()
        else:
            sub = pts[:: max(1, len(pts) // 6000)]
            aligned = icp(sub, base_ref, iters=25)
            R, tt = _best_fit(sub, aligned)
            pts = pts @ R.T + tt
        p = (pts - base_centre) / max(base_span, 1e-6)
        frames.append({"t": t,
                       "p": _b64(p.astype(np.float32)),
                       "c": _b64(cols.astype(np.uint8)),
                       "n": int(len(p))})
        clouds.append(np.asarray(p, np.float32))
        print(f"      {len(p)} points  ({time.time()-t0:.0f}s elapsed)", flush=True)

    # adjacent-keyframe morph. Point-to-point matching is locally inconsistent: neighbouring points can be
    # assigned to unrelated targets, and the block then looks like it explodes during the transition. So
    # the displacement to the next keyframe is smoothed over each point's neighbourhood, which keeps the
    # motion coherent while still bending the surface where it actually changed.
    from scipy.spatial import cKDTree
    links = []
    for i in range(len(clouds) - 1):
        A, B = clouds[i], clouds[i + 1]
        tree_b = cKDTree(B)
        _, nn = tree_b.query(A)
        disp = B[nn] - A
        tree_a = cKDTree(A)
        k = min(24, len(A))
        _, nbr = tree_a.query(A, k=k)
        disp = disp[nbr].mean(axis=1)              # neighbourhood-averaged displacement field
        scale = 20000.0
        q = np.clip(disp * scale, -32000, 32000).astype(np.int16)
        links.append({"a": i, "b": i + 1, "d": _b64(q), "scale": scale})
        mag = np.linalg.norm(disp, axis=1)
        print(f"      morph {i}->{i+1}  median |d| {np.median(mag):.4f}  "
              f"p95 {np.percentile(mag, 95):.4f}", flush=True)

    out = os.path.join(ROOT, "web", "live_scene_series.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"meta": {"epochs": epochs, "views": args.views, "backend": "vggt",
                              "n": args.points}, "frames": frames, "links": links}, f)
    print(f"saved {out}  {os.path.getsize(out)/1e6:.2f} MB")

    # single-cloud fallback (middle keyframe) for older pages / the JSON the board used before
    mid = frames[len(frames) // 2]
    p = np.frombuffer(base64.b64decode(mid["p"]), np.float32).reshape(-1, 3)
    c = np.frombuffer(base64.b64decode(mid["c"]), np.uint8).reshape(-1, 3)
    out2 = os.path.join(ROOT, "web", "live_scene.json")
    with open(out2, "w", encoding="utf-8") as f:
        json.dump({"points": np.round(p, 3).tolist(), "colors": c.tolist(),
                   "meta": {"backend": "vggt", "epoch": mid["t"], "views": args.views}},
                  f, separators=(",", ":"))
    print(f"saved {out2}  {os.path.getsize(out2)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
