"""Metric scale + multi-temporal registration.

Primary path: ArUco marker centres (rigid frame around the slope model) -> Umeyama similarity
transform into a common metric "board frame". Fallback: trimmed ICP to the baseline epoch.
"""
import numpy as np
from scipy.spatial import cKDTree


def umeyama(src, dst, with_scale=True):
    n = len(src)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    X, Y = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(Y.T @ X / n)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (X ** 2).sum() / n
    s = float(np.trace(np.diag(D) @ S) / var) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_sim(P, s, R, t):
    return s * P @ R.T + t


def transform_cameras(cameras, s, R, t):
    """Apply similarity transform x' = s * R @ x + t to camera pose dicts."""
    if not cameras:
        return []
    out = []
    for c in cameras:
        pos = s * (R @ np.asarray(c["pos"], dtype=np.float64)) + t
        out.append({
            "name": c.get("name", ""),
            "thumb": c.get("thumb", ""),
            "pos": pos.tolist(),
            "right": (R @ np.asarray(c["right"], dtype=np.float64)).tolist(),
            "down": (R @ np.asarray(c["down"], dtype=np.float64)).tolist(),
            "forward": (R @ np.asarray(c["forward"], dtype=np.float64)).tolist(),
        })
    return out


def align_to_board(points, markers, layout, return_xform=False):
    """markers: {id: (3,) centre in the cloud's own frame}. layout: {id: (3,) board coords}.
    Returns (aligned_points, info) or (aligned_points, info, (s, R, t)). Raises ValueError if <3 shared markers."""
    ids = [k for k in markers if str(k) in layout]
    if len(ids) < 3:
        raise ValueError(f"need >=3 known markers visible, got {len(ids)}")
    src = np.array([markers[k] for k in ids], float)
    dst = np.array([layout[str(k)] for k in ids], float)
    s, R, t = umeyama(src, dst)
    res = np.linalg.norm(apply_sim(src, s, R, t) - dst, axis=1)
    info = {"n_markers": len(ids), "scale": s, "rmse_mm": float(np.sqrt((res ** 2).mean()) * 1000),
            "max_mm": float(res.max() * 1000), "method": "markers"}
    aligned = apply_sim(points, s, R, t)
    if return_xform:
        return aligned, info, (s, R, t)
    return aligned, info


def icp_trimmed(src, dst, iters=40, keep=0.6, sample=30000, seed=0, return_xform=False):
    """Rigid ICP robust to local change: only the closest `keep` fraction of pairs drive the fit.
    Needs a rough initial alignment (use after marker alignment). Returns (aligned src, info)."""
    rng = np.random.default_rng(seed)
    a = src[rng.choice(len(src), min(sample, len(src)), replace=False)]
    b = dst[rng.choice(len(dst), min(sample * 2, len(dst)), replace=False)]
    tree = cKDTree(b)
    R_tot, t_tot = np.eye(3), np.zeros(3)
    for _ in range(iters):
        d, j = tree.query(a)
        k = d <= np.quantile(d, keep)
        _, R, t = umeyama(a[k], b[j[k]], with_scale=False)
        a = a @ R.T + t
        R_tot, t_tot = R @ R_tot, R @ t_tot + t
    d, _ = tree.query(a)
    shift = float(np.linalg.norm(t_tot) * 1000)
    info = {"icp_rmse_mm": float(np.sqrt((d[d <= np.quantile(d, keep)] ** 2).mean()) * 1000), "icp_shift_mm": shift}
    aligned = src @ R_tot.T + t_tot
    if return_xform:
        return aligned, info, (R_tot, t_tot)
    return aligned, info
