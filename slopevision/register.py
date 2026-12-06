"""Stage 2 of the pipeline: stable-zone constrained fine registration + non-rigid drift correction.

Coarse registration (markers + trimmed ICP) happens in align.py on point clouds. Here we work on DEMs:
 1. Find the *stable zone*: cells whose elevation difference to the baseline is within noise
    (or an operator-supplied `stable_boxes`), so eroding areas can never drive the registration.
 2. Fit a smooth correction surface (low-order polynomial in x,y; degree 1 = rigid tilt/offset,
    degree >=2 = non-rigid bowl/twist drift) to the stable cells only, robustly (IRLS), and subtract it.
Limitation: a genuine slope-wide smooth settlement is indistinguishable from drift and would be removed.
"""
import numpy as np
from scipy import ndimage as ndi


def _design(x, y, deg):
    cols = [x ** i * y ** j for i in range(deg + 1) for j in range(deg + 1 - i)]
    return np.stack(cols, 1)


def stable_mask(diff, cfg, roi, iters=3):
    ny, nx = diff.shape
    valid = ~np.isnan(diff)
    boxes = cfg.get("stable_boxes")
    if boxes:
        m = np.zeros_like(valid)
        for fx0, fx1, fy0, fy1 in boxes:
            m[int(fy0 * ny):int(fy1 * ny), int(fx0 * nx):int(fx1 * nx)] = True
        return m & valid
    d = np.where(valid, diff, np.nan)
    keep = valid.copy()
    for _ in range(iters):
        v = d[keep]
        med = np.median(v)
        sig = max(1.4826 * np.median(np.abs(v - med)), 5e-4)
        keep = valid & (np.abs(d - med) < 2.5 * sig)
        keep = ndi.binary_opening(keep, iterations=2)
        keep = ~ndi.binary_dilation(~keep & valid, iterations=3) & valid   # keep a buffer away from changed cells
    return keep


def refine(dem0, dem1, cfg, roi):
    """Returns (dem1_corrected, info). Never raises: if the stable zone is too small the DEM is returned unchanged."""
    mode = cfg.get("register_mode", "stable")
    diff = dem1 - dem0
    info = {"mode": mode}
    ok0 = ~np.isnan(diff)
    info["rms_before_mm"] = float(np.sqrt(np.nanmean(diff[ok0] ** 2)) * 1000) if ok0.any() else None
    if mode == "off":
        return dem1, info
    st = stable_mask(diff, cfg, roi)
    frac = st.sum() / max(ok0.sum(), 1)
    info["stable_fraction"] = float(frac)
    if frac < 0.25:
        info["skipped"] = f"stable zone only {frac*100:.0f}% of valid area"
        info["stable_mask"] = st
        return dem1, info
    ny, nx = diff.shape
    gy, gx = np.mgrid[0:ny, 0:nx]
    x = (gx / nx - 0.5) * 2
    y = (gy / ny - 0.5) * 2
    deg = 1 if mode == "stable" else int(cfg.get("drift_degree", 3))
    if deg > 1:
        # Guard against high-order polynomial extrapolation when stable cells do not span all four quadrants
        q_counts = [
            int((st & (x < 0) & (y < 0)).sum()), int((st & (x >= 0) & (y < 0)).sum()),
            int((st & (x < 0) & (y >= 0)).sum()), int((st & (x >= 0) & (y >= 0)).sum()),
        ]
        min_q = max(20, int(0.02 * st.sum()))
        if frac < 0.45 or min(q_counts) < min_q:
            deg = 1
            info["degree_clamped"] = "fallback to plane (unbalanced stable zone)"
    idx = np.flatnonzero(st.ravel())
    if len(idx) > 20000:
        idx = np.random.default_rng(0).choice(idx, 20000, replace=False)
    A = _design(x.ravel()[idx], y.ravel()[idx], deg)
    b = diff.ravel()[idx]
    w = np.ones(len(b))
    for _ in range(6):                                  # IRLS (Huber-like) so residual real changes do not bias the fit
        coef, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        r = b - A @ coef
        s = max(1.4826 * np.median(np.abs(r)), 1e-4)
        w = 1.0 / np.maximum(1.0, np.abs(r) / (1.5 * s)) ** 0.5
    surf = (_design(x.ravel(), y.ravel(), deg) @ coef).reshape(ny, nx)
    out = dem1 - surf
    d2 = out - dem0
    ok = ~np.isnan(d2)
    info.update({"stable_mask": st, "degree": deg,
                 "correction_range_mm": float((np.nanmax(surf) - np.nanmin(surf)) * 1000),
                 "stable_rms_after_mm": float(np.sqrt(np.mean(d2[st & ok] ** 2)) * 1000),
                 "rms_after_mm": float(np.sqrt(np.nanmean(d2[ok] ** 2)) * 1000)})
    return out, info
