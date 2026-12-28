"""Slope-plane frame, ROI and DEM rasterisation. Slope frame: x across slope, y down-slope, z = surface normal."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def fit_plane_ransac(P, gate, iters=300, seed=0):
    rng = np.random.default_rng(seed)
    sub = P[rng.choice(len(P), min(len(P), 30000), replace=False)]
    best, best_cnt = None, -1
    for _ in range(iters):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        cnt = int((np.abs((sub - a) @ n) < gate).sum())
        if cnt > best_cnt:
            best, best_cnt = (a, n), cnt
    a, n = best
    inl = sub[np.abs((sub - a) @ n) < gate]
    c = inl.mean(0)
    n = np.linalg.svd(inl - c, full_matrices=False)[2][2]
    return c, n


def build_frame(c, n, up=(0.0, 0.0, 1.0)):
    up = np.asarray(up, float)
    if n @ up < 0:
        n = -n
    d = -(up - (up @ n) * n)                      # down-slope direction inside the plane
    if np.linalg.norm(d) < 0.02:                  # (near) horizontal plane (< ~1 deg): fit noise must not pick the direction
        yb = np.array([0.0, 1.0, 0.0])
        d = yb - (yb @ n) * n
    y = d / np.linalg.norm(d)
    x = np.cross(y, n)
    return {"origin": c, "R": np.stack([x, y, n], axis=1)}


def to_slope(P, frame):
    return (P - frame["origin"]) @ frame["R"]


def auto_roi(Ps, cfg):
    m = np.abs(Ps[:, 2]) < cfg["plane_gate"]
    x, y = Ps[m, 0], Ps[m, 1]
    g = cfg["roi_margin"]
    return [float(np.percentile(x, 0.5) + g), float(np.percentile(x, 99.5) - g),
            float(np.percentile(y, 0.5) + g), float(np.percentile(y, 99.5) - g)]


def setup_frame(P_board, cfg):
    """Fit slope frame + ROI on the baseline cloud (board frame). Re-origin so ROI starts at (0,0)."""
    if cfg.get("board_yaw_deg") is not None:
        ang = np.deg2rad(float(cfg["board_yaw_deg"]))
        y_ax = np.array([np.cos(ang), np.sin(ang), 0.0], dtype=float)
        z_ax = np.array([0.0, 0.0, 1.0], dtype=float)
        x_ax = np.cross(y_ax, z_ax)
        frame = {"origin": np.zeros(3, dtype=float), "R": np.stack([x_ax, y_ax, z_ax], axis=1)}
    else:
        c, n = fit_plane_ransac(P_board, cfg["plane_gate"])
        frame = build_frame(c, n)
    Ps = to_slope(P_board, frame)
    if cfg["roi"]:
        roi = cfg["roi"]
    elif cfg.get("roi_board"):
        bx0, bx1, by0, by1 = cfg["roi_board"]
        z0 = float(np.median(P_board[:, 2]))
        corners = np.array([[bx0, by0, z0], [bx1, by0, z0], [bx1, by1, z0], [bx0, by1, z0]], float)
        cs = to_slope(corners, frame)
        roi = [float(cs[:, 0].min()), float(cs[:, 0].max()), float(cs[:, 1].min()), float(cs[:, 1].max())]
    elif cfg.get("roi_from_markers", True) and len(cfg["markers"]) >= 3:
        # ROI = area enclosed by the markers (minus half a marker + margin). Independent of where the reconstruction
        # happened to produce points, so missing data shows up as low coverage instead of silently shrinking the ROI
        # (the auto ROI cut a gully in half when dense stereo only covered part of the slope).
        M = to_slope(np.array(list(cfg["markers"].values()), float), frame)
        g = cfg["marker_size"] / 2 + cfg["roi_margin"]
        roi = [float(M[:, 0].min() + g), float(M[:, 0].max() - g), float(M[:, 1].min() + g), float(M[:, 1].max() - g)]
    else:
        roi = auto_roi(Ps, cfg)
    frame["origin"] = frame["origin"] + frame["R"] @ np.array([roi[0], roi[2], 0.0])
    W, L = roi[1] - roi[0], roi[3] - roi[2]
    return frame, [0.0, float(W), 0.0, float(L)]


def board_mask(P, cfg):
    box = cfg["crop_xy"]
    if box is None:
        pts = np.array(list(cfg["markers"].values()), float)
        box = [pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()]
    return (P[:, 0] >= box[0]) & (P[:, 0] <= box[1]) & (P[:, 1] >= box[2]) & (P[:, 1] <= box[3])


def crop_board(P, cfg):
    return P[board_mask(P, cfg)]


def grid_samples(Ps, roi, cell, z_gate):
    """Return the shared DEM grid shape, point filter and flat cell indices."""
    x0, x1, y0, y1 = roi
    nx, ny = int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))
    x, y, z = Ps.T
    m = (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & (np.abs(z) < z_gate)
    ix = np.clip(((x[m] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((y[m] - y0) / cell).astype(int), 0, ny - 1)
    return (ny, nx), m, iy * nx + ix


def rasterize(Ps, roi, cell, min_pts, z_gate, stat="median"):
    """stat='median': per-cell median, robust to flying points, so no global confidence filter is needed (a global
    filter dropped the low-confidence collapse floor entirely). stat='mean' keeps the old behaviour."""
    (ny, nx), m, idx = grid_samples(Ps, roi, cell, z_gate)
    z = Ps[m, 2]
    cnt = np.bincount(idx, minlength=nx * ny)
    if stat == "mean":
        sz = np.bincount(idx, weights=z, minlength=nx * ny)
        val = sz / np.maximum(cnt, 1)
    else:
        order = np.lexsort((z, idx))
        zs = z[order]
        starts = np.cumsum(cnt) - cnt
        lo = np.clip(starts + (cnt - 1) // 2, 0, max(len(zs) - 1, 0))
        hi = np.clip(starts + cnt // 2, 0, max(len(zs) - 1, 0))
        val = (zs[lo] + zs[hi]) / 2 if len(zs) else np.zeros(nx * ny)
    dem = np.where(cnt >= min_pts, val, np.nan).reshape(ny, nx)
    return fill_smooth(dem)


def fill_smooth(dem, max_gap=6, sigma=1.2):
    valid = ~np.isnan(dem)
    if not valid.any():
        return dem
    dist, (iy, ix) = distance_transform_edt(~valid, return_indices=True)
    filled = dem[iy, ix]
    filled[dist > max_gap] = np.nan
    v = ~np.isnan(filled)
    w = gaussian_filter(v.astype(float), sigma)
    s = gaussian_filter(np.where(v, filled, 0.0), sigma)
    return np.where(v & (w > 1e-3), s / np.maximum(w, 1e-3), np.nan)
