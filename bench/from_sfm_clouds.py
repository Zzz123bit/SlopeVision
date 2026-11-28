# -*- coding: utf-8 -*-
"""Turn already-georeferenced point clouds into the epoch .npz format the pipeline replays.

Why this exists
---------------
Public soil-erosion datasets (e.g. the TU Dresden OPARA-1038 SfM cross-scale set) ship dense,
already-registered point clouds but no ArUco board. The pipeline's metric step expects markers, so this
converter writes an *identity anchor*: four points at the XY bounding-box corners of the first epoch, copied
unchanged into both ``layout.json`` and every epoch's ``markers`` dict. Umeyama then resolves to scale 1,
rotation I, translation 0, and the ROI (derived from the marker box) becomes the full survey extent.

The result runs the whole analysis chain - slope frame, DEM, stable-zone registration, change detection,
gullies, collapses, report - on real data, with reconstruction and marker calibration bypassed. That is the
point: it validates the analysis half on field data, not the acquisition half.

Inputs
------
``--epochs DIR`` with either one sub-folder per epoch, or ``--flat`` plus ``--pattern`` for files.
Supported formats: ``.ply`` (trimesh), ``.txt/.xyz/.csv/.asc`` (whitespace or comma separated,
``x y z [r g b]`` or ``x,y,z,r,g,b``). ``.las/.laz/.e57`` must be converted first
(CloudCompare or laspy/pye57) - the error message says so.

Usage
-----
    python bench/from_sfm_clouds.py --epochs <dir> --out <dir> --times 0,0.5,1,1.5 --cell 0.005
    python bench/from_sfm_clouds.py --epochs <dir> --pattern "*.ply" --flat --out <dir> --run

Then look at <out>/report.html (with --run) or hand <out> to the pipeline / benchmark as an npz session.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

POINT_SUFFIXES = (".ply", ".txt", ".xyz", ".csv", ".asc", ".pts")
UNSUPPORTED = {".las": "laspy", ".laz": "laspy", ".e57": "pye57"}


# --------------------------------------------------------------------------- loading
def load_cloud(path):
    """Return (points Nx3 float64, colors Nx3 uint8 or None)."""
    low = path.lower()
    for suf, lib in UNSUPPORTED.items():
        if low.endswith(suf):
            raise SystemExit(
                f"{path}: {suf} is not read directly. Convert it first, e.g.\n"
                f"  CloudCompare: open, then Save as .ply\n"
                f"  python:       pip install {lib}  # then export to .ply\n"
                f"Then rerun with the converted files.")
    if low.endswith(".ply"):
        import trimesh
        obj = trimesh.load(path, process=False)
        if isinstance(obj, trimesh.Scene):
            obj = trimesh.util.concatenate(tuple(obj.geometry.values()))
        pts = np.asarray(obj.vertices, dtype=np.float64)
        col = None
        vis = getattr(obj, "visual", None)
        vc = getattr(vis, "vertex_colors", None)
        if vc is not None and len(vc) == len(pts):
            col = np.asarray(vc, dtype=np.uint8)
        return pts, col
    # text formats
    raw = np.genfromtxt(path, delimiter=None if low.endswith((".txt", ".xyz", ".asc", ".pts")) else ",",
                        comments="#", dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] < 3:
        raise SystemExit(f"{path}: expected at least 3 columns (x y z), got shape {raw.shape}")
    pts = raw[:, :3]
    col = raw[:, 3:6].astype(np.uint8) if raw.shape[1] >= 6 else None
    return pts, col


def ensure_colors(colors, n):
    if colors is None:
        return np.full((n, 3), 170, dtype=np.uint8)
    colors = np.asarray(colors)
    if colors.max(initial=0) <= 1.0:                       # float 0..1 colours
        colors = np.clip(colors * 255.0, 0, 255)
    return colors.astype(np.uint8)


def voxel_downsample(pts, cols, voxel):
    """Keep one point per voxel - enough for a DEM, far cheaper than the full cloud."""
    if not voxel or voxel <= 0:
        return pts, cols
    key = np.floor((pts - pts.min(0)) / voxel).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    idx = np.sort(idx)
    return pts[idx], (cols[idx] if cols is not None else None)


# --------------------------------------------------------------------------- epoch discovery
def natural_key(name):
    """Sort dense_2 < dense_10 instead of the lexicographic dense_10 < dense_2 - frames arrive numbered."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def discover(epochs_dir, flat, pattern):
    if flat:
        files = sorted(glob.glob(os.path.join(epochs_dir, pattern)), key=lambda p: natural_key(os.path.basename(p)))
        if not files:
            raise SystemExit(f"no file matched {pattern!r} under {epochs_dir}")
        return [(os.path.splitext(os.path.basename(f))[0], f) for f in files]
    out = []
    for name in sorted(os.listdir(epochs_dir), key=natural_key):
        p = os.path.join(epochs_dir, name)
        if not os.path.isdir(p):
            continue
        cand = sorted([f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(POINT_SUFFIXES)],
                      key=lambda f: natural_key(os.path.basename(f)))
        if not cand:
            continue
        if len(cand) > 1:                                  # merge everything in the folder
            print(f"  {name}: {len(cand)} files, merging")
        out.append((name, cand))
    if not out:
        raise SystemExit(f"no epoch sub-folders with cloud files under {epochs_dir}")
    return out


def load_epoch_files(spec):
    """spec: path string or list of paths. Returns merged points/colors."""
    files = spec if isinstance(spec, list) else [spec]
    pts, cols = [], []
    for f in files:
        p, c = load_cloud(f)
        if len(p) == 0:
            continue
        pts.append(p)
        cols.append(ensure_colors(c, len(p)))
    if not pts:
        raise SystemExit(f"no points loaded from {files}")
    return np.vstack(pts), np.vstack(cols)


# --------------------------------------------------------------------------- time axis
def resolve_times(names, args):
    if args.times:
        vals = [float(v) for v in args.times.split(",") if v.strip() != ""]
        if len(vals) != len(names):
            raise SystemExit(f"--times has {len(vals)} values but {len(names)} epochs were found")
        return vals
    if args.time_file:
        vals = [float(x) for x in open(args.time_file, encoding="utf-8").read().split()]
        if len(vals) != len(names):
            raise SystemExit(f"{args.time_file} has {len(vals)} values but {len(names)} epochs were found")
        return vals
    out = []
    for name in names:
        m = re.search(r"_(\d+(?:\.\d+)?)h", name)
        out.append(float(m.group(1)) if m else float(len(out)))
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Pack georeferenced point clouds into pipeline-ready epoch npz files")
    ap.add_argument("--epochs", required=True, help="folder of per-epoch sub-folders (or files with --flat)")
    ap.add_argument("--out", required=True, help="output folder for the npz session")
    ap.add_argument("--pattern", default="*.ply", help="glob when using --flat (default *.ply)")
    ap.add_argument("--flat", action="store_true", help="treat --epochs as a folder of files, not sub-folders")
    ap.add_argument("--times", default=None, help="comma separated epoch times in hours, e.g. 0,0.5,1")
    ap.add_argument("--time-file", default=None, help="text file with one time (hours) per line")
    ap.add_argument("--cell", type=float, default=0.005, help="DEM cell size in metres (default 0.005)")
    ap.add_argument("--roi-margin", type=float, default=0.02, help="margin inside the anchor box (m)")
    ap.add_argument("--voxel", type=float, default=0.0, help="voxel pre-downsample size in metres (0 = off)")
    ap.add_argument("--max-points", type=int, default=4_000_000, help="random cap per epoch (0 = no cap)")
    ap.add_argument("--z-gate", type=float, default=0.10, help="keep points within +/- this of the fitted plane")
    ap.add_argument("--plane-gate", type=float, default=0.05, help="RANSAC inlier gate for the slope plane")
    ap.add_argument("--min-thr", type=float, default=0.003, help="detection threshold floor in metres")
    ap.add_argument("--run", action="store_true", help="run the pipeline right after converting and write a report")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    stale = [f for f in glob.glob(os.path.join(args.out, "*.npz"))]
    for f in stale:
        os.remove(f)
    if stale:
        print(f"cleared {len(stale)} stale epoch file(s) from {args.out}")
    epochs = discover(args.epochs, args.flat, args.pattern)
    print(f"found {len(epochs)} epochs")

    # first pass: load epoch 0 to define the anchor frame
    names = [n for n, _s in epochs]
    print(f"origin epoch: {names[0]}")
    p0, c0 = load_epoch_files(epochs[0][1])
    origin = p0.min(axis=0)
    p0 = p0 - origin
    print(f"  {len(p0):,} points, extent {np.ptp(p0, axis=0).round(3)} m")

    lo = p0.min(axis=0)
    hi = p0.max(axis=0)
    z_ref = float(np.median(p0[:, 2]))
    # identity anchor: four XY corners of the first epoch, z at the median surface level
    anchor = {str(i): [float(x), float(y), z_ref] for i, (x, y) in enumerate(
        [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])])}
    cfg = {"cell": args.cell, "marker_size": 0.0, "roi_margin": args.roi_margin,
           "z_gate": args.z_gate, "plane_gate": args.plane_gate, "min_thr": args.min_thr,
           # the anchor only defines the metric frame; the survey footprint is not a rectangle
           # aligned with it, so let the ROI come from the data (auto percentiles) instead.
           "roi_from_markers": False}
    layout = {"markers": anchor, "config": cfg}
    with open(os.path.join(args.out, "layout.json"), "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=1)
    print(f"anchor frame: {np.ptp(p0[:, :2], axis=0).round(3)} m, z_ref {z_ref:.3f}")

    times = resolve_times(names, args)
    rng = np.random.default_rng(0)
    for k, ((name, spec), t_h) in enumerate(zip(epochs, times)):
        pts, cols = load_epoch_files(spec)
        pts = pts - origin
        pts, cols = voxel_downsample(pts, cols, args.voxel)
        if args.max_points and len(pts) > args.max_points:
            idx = rng.choice(len(pts), args.max_points, replace=False)
            pts, cols = pts[idx], cols[idx]
        out = os.path.join(args.out, f"{name}_{t_h:g}h.npz")
        np.savez_compressed(out, points=pts.astype(np.float64), colors=cols.astype(np.uint8),
                            markers=np.array(anchor, dtype=object))
        print(f"  [{k + 1}/{len(epochs)}] {os.path.basename(out)}  {len(pts):,} pts  t={t_h:g} h")

    print(f"\nwrote {len(epochs)} epochs + layout.json to {os.path.abspath(args.out)}")
    print("run the analysis chain with:")
    print(f"  python -m slopevision.cli run --root {args.out} "
          f"--layout {os.path.join(args.out, 'layout.json')} --backend npz "
          f"--out {os.path.join(args.out, 'report')}")

    if args.run:
        from slopevision import pipeline, service
        lay = json.load(open(os.path.join(args.out, "layout.json"), encoding="utf-8"))
        full_cfg = {"markers": lay["markers"], **lay.get("config", {})}
        eps = service.epochs_from_npz(args.out)
        out_dir = os.path.join(args.out, "report")
        res = pipeline.run(eps, full_cfg, out_dir, print)
        last = res["intervals"][-1]
        print(f"\nreport: {os.path.join(out_dir, 'report.html')}")
        print(f"erosion {last['erosion_vol_L']:.3f} L, max depth {last['max_depth_mm']:.1f} mm, "
              f"gullies {last['n_gullies']}, collapses {last['n_collapses']}, risk {last['risk']}")


if __name__ == "__main__":
    main()
