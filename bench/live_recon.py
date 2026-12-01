# -*- coding: utf-8 -*-
"""Reconstruct the live board's 3D scene with the photogrammetry backends.

The board used to draw an analytic heightfield surface. This script instead renders the same scene from a
ring of cameras (the images a field crew would take), runs the project's own VGGT/COLMAP reconstruction on
them, and stores the resulting coloured point cloud for the board to display. That makes the 3D panel a
reconstruction result rather than a plot of the generator's inner state.

Run:  python bench/live_recon.py --epoch 72 --views 10
Out:  web/live_scene.npz   (points, colors, extent metadata)
      workspace/live_views/ (the rendered photographs, kept for inspection)
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np

from slopevision import live


def render_views(epoch_t, views, out_dir, width=640, height=480):
    """Photographs of the scene from a ring of cameras - the input a field survey would provide."""
    import torch
    os.makedirs(out_dir, exist_ok=True)
    x, y, z0 = live.base_surface()
    tex = live.textured_color(x, y)
    shapes, soil = live.unit_shapes(x, y)
    vol = live.volume_curve(epoch_t)
    p = live.pit_progress(epoch_t)
    shape = 0.72 * shapes["gully"] + 0.28 * p * shapes["pit"]
    if shape.sum() == 0:
        shape = shapes["gully"]
    d = (vol / 1000.0) * shape + (live.V_DEP * vol / 1000.0) * shapes["fan"]
    h = z0 - d

    radius, height_ = 1.55, 0.95
    paths = []
    for i in range(views):
        az = np.deg2rad(20 + 320 * i / views)
        eye = (radius * np.sin(az), -radius * np.cos(az), height_)
        r = live.Renderer(eye=eye, target=(0.0, 0.0, 0.02), focal=330, width=width, height=height)
        img = r.render(h, tex)
        path = os.path.join(out_dir, f"view_{i:02d}.png")
        cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        paths.append(path)
        print(f"  rendered view {i} -> {os.path.basename(path)}", flush=True)
    return paths, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=float, default=72.0, help="timeline second whose surface to reconstruct")
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--backend", default="vggt", choices=["vggt", "colmap"])
    ap.add_argument("--max-points", type=int, default=42000)
    args = ap.parse_args()

    from slopevision import recon

    views_dir = os.path.join(ROOT, "workspace", "live_views")
    t0 = time.time()
    print(f"[1/3] rendering {args.views} views at t={args.epoch}s", flush=True)
    paths, h = render_views(args.epoch, args.views, views_dir)

    print("[2/3] reconstructing", flush=True)
    if args.backend == "vggt":
        rec = recon.reconstruct_vggt(views_dir, max_images=args.views, max_width=392)
    else:
        from slopevision.recon_colmap import reconstruct_colmap
        rec = reconstruct_colmap(views_dir)
    pts = np.asarray(rec["points"], np.float32)
    cols = np.asarray(rec["colors"], np.uint8)
    print(f"      {len(pts)} points in {time.time()-t0:.0f}s", flush=True)

    # drop background: the renderer paints the sky a flat grey, and VGGT happily reconstructs it
    finite = np.isfinite(pts).all(1)
    pts, cols = pts[finite], cols[finite]
    sky = np.array([86.0, 94.0, 104.0])
    keep = np.linalg.norm(cols.astype(np.float32) - sky, axis=1) > 24.0
    centre0 = pts[keep].mean(0) if keep.any() else pts.mean(0)
    radius = np.linalg.norm(pts - centre0, axis=1)
    keep &= radius < np.percentile(radius, 98.5)
    pts, cols = pts[keep], cols[keep]
    print(f"      kept {len(pts)} object points after the background filter", flush=True)
    if len(pts) > args.max_points:
        idx = np.linspace(0, len(pts) - 1, args.max_points).astype(int)
        pts, cols = pts[idx], cols[idx]

    # orient for display: the soil top should be horizontal. The soil points are the brown ones, so fit a
    # plane through them and rotate its normal onto +z. This is more reliable than PCA: a block is roughly
    # cubic, so its principal axes are not meaningful, while "which way is up" is exactly where the soil is.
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
        # the body must hang below the soil plane; if it sits above, the block is upside down
        rel = pts - c0
        if np.median(rel[:, 2]) > 0:
            pts = np.stack([pts[:, 0], pts[:, 1], 2 * c0[2] - pts[:, 2]], 1)
        print(f"      levelled the top face with {int(brown.sum())} soil points", flush=True)

    # centre and normalise the display scale
    centre = pts.mean(0)
    p = pts - centre
    span = float(np.percentile(np.abs(p), 99.5))
    p = p / max(span, 1e-6)

    out = os.path.join(ROOT, "web", "live_scene.npz")
    np.savez_compressed(out, points=p.astype(np.float32), colors=cols.astype(np.uint8),
                        meta=json.dumps({"backend": args.backend, "epoch": args.epoch,
                                         "views": args.views, "centre": centre.tolist(),
                                         "span": span}).encode())
    out_json = os.path.join(ROOT, "web", "live_scene.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"points": np.round(p, 3).tolist(), "colors": cols.tolist(),
                   "meta": {"backend": args.backend, "epoch": args.epoch, "views": args.views}},
                  f, separators=(",", ":"))
    print(f"[3/3] saved {out}  {os.path.getsize(out)/1e6:.2f} MB  ({len(p)} points)")
    print(f"      json {os.path.getsize(out_json)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
