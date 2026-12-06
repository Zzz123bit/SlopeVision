# -*- coding: utf-8 -*-
"""Field-scale stereo & 2.5D terrain-coupled projection for natural slopes.

Bridges the gap between SlopeVision's laboratory planar homography (`flow.py`) and
full multi-view SfM (`recon_colmap.py`) when monitoring real, non-planar outdoor hillsides
with one or two fixed cameras:

1. `MonocularTerrainProjector` (1 fixed camera + baseline 2.5D terrain surface):
   Replaces the flat-board assumption `Z = 0` by intersecting each monocular camera ray
   with a curved baseline terrain surface `Z_0(X, Y)` in the slope frame (`dem.py`).
2. `calibrate_stereo_epipolar` + `triangulate_stereo` (2 fixed cameras, zero ML):
   Jointly calibrates two fixed cameras from a single epoch of sparse 3D control points
   (e.g., 10-15 RTK or total-station targets) regularised by unlabelled background SIFT
   epipolar constraints and physical rectilinear camera priors (zero skew, square pixels,
   shared focal length, centred principal point). Prevents near-planar single-epoch
   overfitting without requiring multi-epoch ML training data.
"""
import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares

from . import dem


def fit_dlt(X3d, uv, robust=True, f_scale=4.0):
    """Hartley-normalised 3x4 Direct Linear Transform with optional Huber refinement."""
    X3d = np.asarray(X3d, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    if len(X3d) < 6:
        raise ValueError(f"fit_dlt requires >= 6 non-degenerate 3D-2D correspondences, got {len(X3d)}")

    cX = X3d.mean(axis=0)
    sX = np.sqrt(3.0) / max(float(np.mean(np.linalg.norm(X3d - cX, axis=1))), 1e-9)
    TX = np.eye(4, dtype=np.float64)
    TX[:3, :3] *= sX
    TX[:3, 3] = -sX * cX

    cu = uv.mean(axis=0)
    su = np.sqrt(2.0) / max(float(np.mean(np.linalg.norm(uv - cu, axis=1))), 1e-9)
    Tu = np.eye(3, dtype=np.float64)
    Tu[:2, :2] *= su
    Tu[:2, 2] = -su * cu

    Xn = (X3d - cX) * sX
    un = (uv - cu) * su
    rows = []
    for (X, Y, Z), (u, v) in zip(Xn, un):
        rows.append([X, Y, Z, 1.0, 0.0, 0.0, 0.0, 0.0, -u * X, -u * Y, -u * Z, -u])
        rows.append([0.0, 0.0, 0.0, 0.0, X, Y, Z, 1.0, -v * X, -v * Y, -v * Z, -v])
    _, _, Vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    Pn = Vt[-1].reshape(3, 4)
    P = np.linalg.inv(Tu) @ Pn @ TX
    if abs(P[2, 3]) > 1e-12:
        P = P / P[2, 3]
    else:
        P = P / np.linalg.norm(P)

    if robust:
        Xh = np.hstack([X3d, np.ones((len(X3d), 1), dtype=np.float64)])
        scale_anchor = P[2, 3] if abs(P[2, 3]) > 1e-9 else 1.0
        P0 = P / scale_anchor

        def _res(p):
            Pm = np.append(p, 1.0).reshape(3, 4)
            pr = (Pm @ Xh.T).T
            return (pr[:, :2] / pr[:, 2:3] - uv).ravel()

        sol = least_squares(_res, P0.ravel()[:11], loss="soft_l1", f_scale=float(f_scale), max_nfev=400)
        P = np.append(sol.x, 1.0).reshape(3, 4)
    return P


def project_points(P, X3d):
    """Project (N, 3) world coordinates through a 3x4 projection matrix P -> (N, 2) pixels."""
    X3d = np.asarray(X3d, dtype=np.float64)
    Xh = np.hstack([X3d, np.ones((len(X3d), 1), dtype=np.float64)])
    pr = (P @ Xh.T).T
    return pr[:, :2] / pr[:, 2:3]


def camera_center(P):
    """Return inhomogeneous 3D camera centre C from a 3x4 matrix P."""
    _, _, Vt = np.linalg.svd(P)
    c = Vt[-1]
    return (c[:3] / c[3]).astype(np.float64)


def fundamental_from_projections(PL, PR):
    """Algebraic fundamental matrix F (x_R^T F x_L = 0) from two 3x4 projection matrices."""
    _, _, Vt = np.linalg.svd(PL)
    cL = Vt[-1]
    eR = PR @ cL
    ex = np.array([
        [0.0, -eR[2], eR[1]],
        [eR[2], 0.0, -eR[0]],
        [-eR[1], eR[0], 0.0],
    ], dtype=np.float64)
    F = ex @ PR @ np.linalg.pinv(PL)
    nrm = np.linalg.norm(F)
    return F / nrm if nrm > 1e-15 else F


def symmetric_epipolar_distance(F, uv_left, uv_right, signed=False):
    """Symmetric point-to-epipolar-line distance (px) for matched (N, 2) pixel arrays."""
    uv_left = np.asarray(uv_left, dtype=np.float64)
    uv_right = np.asarray(uv_right, dtype=np.float64)
    xL = np.hstack([uv_left, np.ones((len(uv_left), 1), dtype=np.float64)])
    xR = np.hstack([uv_right, np.ones((len(uv_right), 1), dtype=np.float64)])
    lR = (F @ xL.T).T
    lL = (F.T @ xR.T).T
    num = np.sum(xR * lR, axis=1)
    d = 0.5 * num * (
        1.0 / np.maximum(np.linalg.norm(lR[:, :2], axis=1), 1e-12)
        + 1.0 / np.maximum(np.linalg.norm(lL[:, :2], axis=1), 1e-12)
    )
    return d if signed else np.abs(d)


def extract_sift_inliers(gray_left, gray_right, scale=0.5, ratio=0.72, ransac_px=1.5, nfeatures=6000):
    """Extract RANSAC-verified background SIFT correspondences between stereo reference frames."""
    if gray_left.ndim == 3:
        gray_left = cv2.cvtColor(gray_left, cv2.COLOR_BGR2GRAY)
    if gray_right.ndim == 3:
        gray_right = cv2.cvtColor(gray_right, cv2.COLOR_BGR2GRAY)
    h, w = gray_left.shape
    if scale != 1.0:
        ws, hs = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        imL = cv2.resize(gray_left, (ws, hs), interpolation=cv2.INTER_AREA)
        imR = cv2.resize(gray_right, (ws, hs), interpolation=cv2.INTER_AREA)
    else:
        imL, imR = gray_left, gray_right
    sift = cv2.SIFT_create(nfeatures=int(nfeatures))
    kpL, desL = sift.detectAndCompute(imL, None)
    kpR, desR = sift.detectAndCompute(imR, None)
    if desL is None or desR is None or len(kpL) < 8 or len(kpR) < 8:
        return np.empty((0, 2)), np.empty((0, 2))
    raw = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desL, desR, k=2)
    good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < ratio * n.distance]
    if len(good) < 8:
        return np.empty((0, 2)), np.empty((0, 2))
    ptsL = np.array([kpL[m.queryIdx].pt for m in good], dtype=np.float64) / scale
    ptsR = np.array([kpR[m.trainIdx].pt for m in good], dtype=np.float64) / scale
    _, mask = cv2.findFundamentalMat(ptsL, ptsR, cv2.FM_RANSAC, float(ransac_px), 0.999)
    if mask is None:
        return np.empty((0, 2)), np.empty((0, 2))
    inl = mask.ravel().astype(bool)
    return ptsL[inl], ptsR[inl]


def calibrate_stereo_epipolar(
    X3d,
    uv_left,
    uv_right,
    sift_left=None,
    sift_right=None,
    image_size=(3840, 2160),
    epi_weight=1.5,
    f_scale=3.5,
):
    """Joint stereo bundle adjustment combining sparse 3D control points, SIFT epipolar constraints
    and rectilinear camera intrinsics regularisation.

    Returns dict with `PL`, `PR`, `CL`, `CR`, `baseline_m`, `F` and reprojection RMSEs.
    """
    X3d = np.asarray(X3d, dtype=np.float64)
    uv_left = np.asarray(uv_left, dtype=np.float64)
    uv_right = np.asarray(uv_right, dtype=np.float64)
    W_img, H_img = float(image_size[0]), float(image_size[1])

    PL0 = fit_dlt(X3d, uv_left, robust=False)
    PR0 = fit_dlt(X3d, uv_right, robust=False)
    PL0 = PL0 / (PL0[2, 3] if abs(PL0[2, 3]) > 1e-9 else 1.0)
    PR0 = PR0 / (PR0[2, 3] if abs(PR0[2, 3]) > 1e-9 else 1.0)

    has_sift = (
        sift_left is not None
        and sift_right is not None
        and len(sift_left) >= 8
        and len(sift_left) == len(sift_right)
    )
    if has_sift:
        sL = np.asarray(sift_left, dtype=np.float64)
        sR = np.asarray(sift_right, dtype=np.float64)
    else:
        sL = sR = None

    Xh = np.hstack([X3d, np.ones((len(X3d), 1), dtype=np.float64)])

    def _intrinsics(P):
        K, _, _, *_ = cv2.decomposeProjectionMatrix(P)
        return K / K[2, 2]

    def _residuals(p):
        PL = np.append(p[:11], 1.0).reshape(3, 4)
        PR = np.append(p[11:22], 1.0).reshape(3, 4)
        prL = (PL @ Xh.T).T
        prR = (PR @ Xh.T).T
        r_gcp = np.concatenate([
            (prL[:, :2] / prL[:, 2:3] - uv_left).ravel(),
            (prR[:, :2] / prR[:, 2:3] - uv_right).ravel(),
        ])
        KL = _intrinsics(PL)
        KR = _intrinsics(PR)
        r_phys = np.array([
            KL[0, 1] * 0.2,
            KR[0, 1] * 0.2,
            (KL[0, 0] - KL[1, 1]) * 0.05,
            (KR[0, 0] - KR[1, 1]) * 0.05,
            (KL[0, 0] - KR[0, 0]) * 0.05,
            (KL[0, 2] - 0.5 * W_img) * 0.02,
            (KL[1, 2] - 0.5 * H_img) * 0.02,
            (KR[0, 2] - 0.5 * W_img) * 0.02,
            (KR[1, 2] - 0.5 * H_img) * 0.02,
        ], dtype=np.float64)
        if has_sift:
            F = fundamental_from_projections(PL, PR)
            r_epi = float(epi_weight) * symmetric_epipolar_distance(F, sL, sR, signed=True)
            return np.concatenate([r_gcp, r_epi, r_phys])
        return np.concatenate([r_gcp, r_phys])

    p0 = np.concatenate([PL0.ravel()[:11], PR0.ravel()[:11]])
    sol = least_squares(_residuals, p0, loss="soft_l1", f_scale=float(f_scale), max_nfev=600)
    PL = np.append(sol.x[:11], 1.0).reshape(3, 4)
    PR = np.append(sol.x[11:22], 1.0).reshape(3, 4)
    CL = camera_center(PL)
    CR = camera_center(PR)
    F = fundamental_from_projections(PL, PR)
    repL = np.linalg.norm(project_points(PL, X3d) - uv_left, axis=1)
    repR = np.linalg.norm(project_points(PR, X3d) - uv_right, axis=1)
    return {
        "PL": PL,
        "PR": PR,
        "CL": CL,
        "CR": CR,
        "baseline_m": float(np.linalg.norm(CL - CR)),
        "F": F,
        "reproj_rmse_left_px": float(np.sqrt(np.mean(repL ** 2))),
        "reproj_rmse_right_px": float(np.sqrt(np.mean(repR ** 2))),
        "n_sift": int(len(sL)) if has_sift else 0,
    }


def triangulate_stereo(PL, PR, uv_left, uv_right):
    """Linear two-view triangulation returning (X3d (N,3), epipolar_err_px (N,))."""
    uv_left = np.asarray(uv_left, dtype=np.float64)
    uv_right = np.asarray(uv_right, dtype=np.float64)
    X4 = cv2.triangulatePoints(PL, PR, uv_left.T, uv_right.T)
    X3d = (X4[:3] / X4[3:4]).T
    F = fundamental_from_projections(PL, PR)
    epi = symmetric_epipolar_distance(F, uv_left, uv_right, signed=False)
    return X3d, epi


class MonocularTerrainProjector:
    """2.5D terrain-coupled monocular ray projector.

    Couples a baseline curved slope surface `Z_0(X, Y)` (from SfM DEM or sparse RTK/control
    points) with a single fixed camera `P`, eliminating static relief-curvature bias when
    projecting image pixels onto natural undulating slopes.
    """

    def __init__(self, X3d_ref, uv_ref, frame=None, smoothing=0.02, robust=True):
        X3d_ref = np.asarray(X3d_ref, dtype=np.float64)
        uv_ref = np.asarray(uv_ref, dtype=np.float64)
        if frame is None:
            c = X3d_ref.mean(axis=0)
            n = np.linalg.svd(X3d_ref - c, full_matrices=False)[2][2]
            frame = dem.build_frame(c, n)
        self.frame = frame
        self.P = fit_dlt(X3d_ref, uv_ref, robust=robust)
        self.Cw = camera_center(self.P)
        self.Cs = (self.Cw - frame["origin"]) @ frame["R"]
        loc_ref = dem.to_slope(X3d_ref, frame)
        self.rbf = RBFInterpolator(loc_ref[:, :2], loc_ref[:, 2], kernel="thin_plate_spline", smoothing=float(smoothing))

    def project_to_slope(self, uv, n_iter=8):
        """Intersect pixel rays `uv` (N, 2) with curved slope surface `Z_0(X, Y)` -> (N, 3) in slope frame."""
        uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
        M = self.P[:, :3]
        out = np.zeros((len(uv), 3), dtype=np.float64)
        for i, (u, v) in enumerate(uv):
            dw = np.linalg.solve(M, np.array([u, v, 1.0], dtype=np.float64))
            dw /= np.linalg.norm(dw)
            if (self.frame["origin"] - self.Cw) @ dw < 0:
                dw = -dw
            ds = dw @ self.frame["R"]
            denom = ds[2] if abs(ds[2]) > 1e-9 else np.copysign(1e-9, ds[2])
            t = -self.Cs[2] / denom
            for _ in range(n_iter):
                pt = self.Cs + t * ds
                z_surf = float(self.rbf(pt[:2].reshape(1, 2))[0])
                t = (z_surf - self.Cs[2]) / denom
            out[i] = self.Cs + t * ds
        return out

    def project_to_world(self, uv, n_iter=8):
        """Intersect pixel rays `uv` (N, 2) with curved slope surface -> (N, 3) in world frame."""
        loc = self.project_to_slope(uv, n_iter=n_iter)
        return loc @ self.frame["R"].T + self.frame["origin"]
