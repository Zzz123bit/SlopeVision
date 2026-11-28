"""Semantic layer + geometry-semantic fusion.

Segmentation here is geometry-driven (no trained model): classes come from the DoD and shape rules in change.py.
  0 background / stable   1 gully   2 local collapse   3 deposition   4 other erosion (sheet/rill wash)
Protection-zone labels come from `cfg["zones"]`. An external mask (e.g. from SAM or a trained network, PNG on the
DEM grid) can replace the geometric classes via `cfg["external_mask"]` (not required).
fuse() combines the DoD with the masks: per-class and per-zone volumes, and a zone x class table.
"""
import numpy as np

CLASSES = {0: "stable", 1: "gully", 2: "collapse", 3: "deposition", 4: "sheet erosion"}


def build_labels(cmp, cfg):
    lab = np.zeros(cmp["diff"].shape, np.uint8)
    lab[cmp["ero"]] = 4
    lab[cmp["dep"]] = 3
    lab[cmp["gully_mask"]] = 1
    lab[cmp["collapse_mask"]] = 2
    ext = cfg.get("external_mask")
    if ext is not None:
        import cv2
        m = cv2.imread(ext, cv2.IMREAD_GRAYSCALE)
        if m is not None:
            lab = cv2.resize(m, lab.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(np.uint8)
    return lab


def zone_map(shape, cfg):
    zm = np.full(shape, -1, np.int16)
    ny, nx = shape
    for k, z in enumerate(cfg.get("zones") or []):
        fx0, fx1, fy0, fy1 = z["box"]
        zm[int(fy0 * ny):int(fy1 * ny), int(fx0 * nx):int(fx1 * nx)] = k
    return zm


def fuse(cmp, lab, cfg):
    a = cfg["cell"] ** 2
    d = np.where(cmp["valid"], cmp["diff"], 0.0)
    out = {"by_class": {}, "by_zone_class": []}
    for k, name in CLASSES.items():
        if k == 0:
            continue
        m = lab == k
        out["by_class"][name] = {"area_m2": float(m.sum() * a), "volume_L": float(abs(d[m].sum()) * a * 1000),
                                 "mean_mm": float(abs(d[m].mean()) * 1000) if m.any() else 0.0}
    zm = zone_map(lab.shape, cfg)
    for zi, z in enumerate(cfg.get("zones") or []):
        row = {"zone": z["name"], "control": bool(z.get("control", False))}
        for k, name in CLASSES.items():
            if k in (0, 3):
                continue
            row[name + "_L"] = float(abs(d[(lab == k) & (zm == zi)].sum()) * a * 1000)
        out["by_zone_class"].append(row)
    return out
