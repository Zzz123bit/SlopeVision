"""Synthetic multi-epoch slope model with known ground truth, to test the pipeline without VGGT/GPU.

Each epoch is returned in its own arbitrary frame (random rotation/scale/shift), like a VGGT output,
plus marker centres in that frame. Ground-truth eroded volume is returned for validation.
"""
import numpy as np

W, L, THETA = 1.0, 1.2, np.deg2rad(30)     # slope width, length along the board y axis, angle


def marker_layout():
    ids = list(range(8))
    pos = [(-0.06, -0.06), (0.5, -0.06), (1.06, -0.06), (-0.06, 0.6), (1.06, 0.6), (-0.06, 1.26), (0.5, 1.26), (1.06, 1.26)]
    return {str(i): [x, y, surface_z(y) + 0.02] for i, (x, y) in zip(ids, pos)}


def surface_z(y):
    return 0.6 - np.tan(THETA) * y


def depth_field(X, Y, stage, rng_seed=3):
    """Lowering (m, positive = erosion) of the surface at stage in [0,1]. Returns (lowering, raise_)."""
    rng = np.random.default_rng(rng_seed)
    low = np.zeros_like(X)
    for xc, amp, ph in [(0.18, 0.030, 0.0), (0.42, 0.022, 1.3), (0.80, 0.008, 2.1)]:   # last one sits in the "protected" zone
        cx = xc + 0.03 * np.sin(Y * 7 + ph)
        w = 0.025 + 0.015 * Y
        ramp = np.clip((Y - 0.15) / 0.5, 0, 1)
        low += amp * stage * ramp * np.exp(-((X - cx) / w) ** 2)
    low += 0.03 * stage * np.exp(-(((X - 0.62) / 0.06) ** 2 + ((Y - 0.55) / 0.06) ** 2))   # compact collapse
    dep = 0.012 * stage * np.exp(-(((X - 0.3) / 0.35) ** 2 + ((Y - 1.12) / 0.07) ** 2))
    return low, dep


def make_epoch(stage, seed, res=0.003, noise=0.0015, rotate=True):
    rng = np.random.default_rng(seed)
    g = np.arange(0, 1, res)
    X, Y = np.meshgrid(g, np.arange(0, L, res))
    X = X + rng.uniform(-res / 2, res / 2, X.shape)
    Y = Y + rng.uniform(-res / 2, res / 2, Y.shape)
    low, dep = depth_field(X, Y, stage)
    # surface displaced along its normal (approx. vertical/cos) - keep it simple: vertical offset
    Z = surface_z(Y) - low + dep + rng.normal(0, noise, X.shape)
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    keep = rng.random(len(P)) > 0.15
    P = P[keep]
    layout = marker_layout()
    M = {int(k): np.array(v) + rng.normal(0, 0.0007, 3) for k, v in layout.items()}
    # a few marker detections drop out
    for k in rng.choice(list(M), 2, replace=False):
        M.pop(int(k))
    if rotate:
        a = rng.uniform(0, 2 * np.pi, 3)
        Rx = np.array([[1, 0, 0], [0, np.cos(a[0]), -np.sin(a[0])], [0, np.sin(a[0]), np.cos(a[0])]])
        Rz = np.array([[np.cos(a[2]), -np.sin(a[2]), 0], [np.sin(a[2]), np.cos(a[2]), 0], [0, 0, 1]])
        R = Rz @ Rx
        s, t = rng.uniform(0.3, 3.0), rng.uniform(-2, 2, 3)
        P = s * P @ R.T + t
        M = {k: s * v @ R.T + t for k, v in M.items()}
    colors = np.full((len(P), 3), 150, np.uint8)
    return {"points": P, "colors": colors, "markers": M}


def add_drift(ep, amp=0.008, seed=0):
    """Smooth non-rigid warp (bowl + twist, `amp` metres) applied in the board frame BEFORE the random pose.
    Call with rotate=False epochs. Mimics VGGT's low-frequency reconstruction error that markers cannot fix."""
    P = ep["points"]
    x, y = (P[:, 0] - 0.5) / 0.5, (P[:, 1] - 0.6) / 0.6
    P = P.copy()
    P[:, 2] += amp * (x ** 2 + 0.5 * x * y - 0.4 * y ** 2) * 1.0
    ep["points"] = P
    return ep


def pose_randomize(ep, seed):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, 3)
    Rx = np.array([[1, 0, 0], [0, np.cos(a[0]), -np.sin(a[0])], [0, np.sin(a[0]), np.cos(a[0])]])
    Rz = np.array([[np.cos(a[2]), -np.sin(a[2]), 0], [np.sin(a[2]), np.cos(a[2]), 0], [0, 0, 1]])
    R = Rz @ Rx
    s, t = rng.uniform(0.3, 3.0), rng.uniform(-2, 2, 3)
    ep["points"] = s * ep["points"] @ R.T + t
    ep["markers"] = {k: s * v @ R.T + t for k, v in ep["markers"].items()}
    return ep


def true_erosion_litres(stage, res=0.002):
    g = np.arange(0.01, 0.99, res)
    X, Y = np.meshgrid(g, np.arange(0.01, L - 0.01, res))
    low, dep = depth_field(X, Y, stage)
    return float(low[low > 0.003].sum() * res * res * 1000)
