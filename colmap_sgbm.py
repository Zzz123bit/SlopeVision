"""COLMAP poses (pycolmap SfM, CPU) + OpenCV SGBM dense stereo on rectified pairs -> point cloud per epoch.
Feasibility test: pycolmap's pip build has no CUDA, so its own dense stereo is unavailable.
Needs: workspace/colmap_<epoch>/sparse/0 from workspace/colmap_try.py (EPOCH=...).  Output: RUN_OUT/epochs_cache.npz
(same format as test_twoepoch.py's cache; evaluate with REUSE=1 python test_twoepoch.py)."""
import os, time, functools, glob
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
print = functools.partial(print, flush=True)
import numpy as np, cv2, pycolmap
from slopevision import recon

ROOT = os.environ.get("SCENE_OUT", "workspace/twoep_close")
OUTDIR = os.environ.get("RUN_OUT", "workspace/twoep_close_sgbm")
PREFIX = os.environ.get("WORK_PREFIX", "workspace/colmap_")  # COLMAP work dirs are f"{PREFIX}{epoch}"
ANG_MIN = float(os.environ.get("ANG_MIN", "5"))              # use image pairs whose viewing directions differ by
ANG_MAX = float(os.environ.get("ANG_MAX", "20"))             # ANG_MIN..ANG_MAX degrees (too small: poor depth, too big: SGBM fails)
ALPHA = float(os.environ.get("RECT_ALPHA", "0"))             # cv2.stereoRectify alpha: 0 = crop to valid, 1 = keep all pixels
BLOCK = int(os.environ.get("SGBM_BLOCK", "5"))
os.makedirs(OUTDIR, exist_ok=True)


def triangulate_markers(rec, img_dir):
    obs = {}
    for im in rec.images.values():
        found, _ = recon.detect_markers_fullres(os.path.join(img_dir, im.name))
        for mid, xy in found.items():
            obs.setdefault(mid, []).append((im, xy))
    mk = {}
    for mid, lst in obs.items():
        if len(lst) < 2:
            continue
        A, b = [], []
        for im, xy in lst:
            cam = rec.cameras[im.camera_id]
            ray = np.append(np.asarray(cam.cam_from_img(xy)), 1.0)
            T = im.cam_from_world()
            R, t = T.rotation.matrix(), np.asarray(T.translation)
            C = -R.T @ t
            d = R.T @ ray
            d /= np.linalg.norm(d)
            P = np.eye(3) - np.outer(d, d)
            A.append(P); b.append(P @ C)
        mk[mid] = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0]
    return mk


def pair_cloud(imA, imB, recU, img_dir, sparse_xyz):
    camA, camB = recU.cameras[imA.camera_id], recU.cameras[imB.camera_id]
    assert len(camA.params) == 4, "expected PINHOLE after undistortion"
    K = lambda c: np.array([[c.params[0], 0, c.params[2]], [0, c.params[1], c.params[3]], [0, 0, 1.0]])
    K1, K2 = K(camA), K(camB)
    TA, TB = imA.cam_from_world(), imB.cam_from_world()
    RA, tA = TA.rotation.matrix(), np.asarray(TA.translation)
    RB, tB = TB.rotation.matrix(), np.asarray(TB.translation)
    R = RB @ RA.T                      # X_B = R X_A + t
    t = tB - R @ tA
    size = (camA.width, camA.height)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, None, K2, None, size, R, t, flags=cv2.CALIB_ZERO_DISPARITY, alpha=ALPHA)
    if abs(P2[1, 3]) > abs(P2[0, 3]):  # OpenCV picked vertical rectification; SGBM only searches horizontally
        return np.zeros((0, 3)), dict(disp_range=(0, 0), valid_frac=0.0, npts=0, note="vertical baseline, skipped")
    a = cv2.imread(os.path.join(img_dir, imA.name)); b = cv2.imread(os.path.join(img_dir, imB.name))
    m1 = cv2.initUndistortRectifyMap(K1, None, R1, P1, size, cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(K2, None, R2, P2, size, cv2.CV_32FC1)
    ra, rb = cv2.remap(a, *m1, cv2.INTER_LINEAR), cv2.remap(b, *m2, cv2.INTER_LINEAR)
    # disparity search range from the sparse points seen by this pair
    Xa = sparse_xyz @ RA.T + tA
    Xr = Xa @ R1.T
    h = lambda P, X: (np.c_[X, np.ones(len(X))] @ P.T)
    u1, u2 = h(P1, Xr), h(P2, Xr)
    w, h_ = size
    x1, y1, x2, y2 = u1[:, 0] / u1[:, 2], u1[:, 1] / u1[:, 2], u2[:, 0] / u2[:, 2], u2[:, 1] / u2[:, 2]
    ok = (Xr[:, 2] > 0) & (x1 >= 0) & (x1 < w) & (y1 >= 0) & (y1 < h_) & (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h_)
    if ok.sum() < 20:
        return np.zeros((0, 3)), dict(disp_range=(0, 0), valid_frac=0.0, npts=0, note=f"only {int(ok.sum())} sparse pts visible in both")
    d = x1[ok] - x2[ok]
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    pad = 0.35 * (hi - lo) + 8
    mind = int(np.floor(lo - pad))
    nd = int(np.ceil((hi - lo + 2 * pad) / 16) * 16)
    sg = cv2.StereoSGBM_create(minDisparity=mind, numDisparities=nd, blockSize=BLOCK, P1=8 * 3 * BLOCK ** 2,
                               P2=32 * 3 * BLOCK ** 2, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
                               speckleRange=2, preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_HH)
    disp = sg.compute(ra, rb).astype(np.float32) / 16.0
    valid = disp > mind + 0.5
    xyz = cv2.reprojectImageTo3D(disp, Q)
    X = xyz[valid]
    X = X[np.isfinite(X).all(1)]
    X1 = X @ R1                        # rect cam1 -> cam1   (X_rect = R1 X_cam1)
    Xw = (X1 - tA) @ RA                # cam1 -> world: X = RA^T (Xc - tA)
    return Xw, dict(disp_range=(mind, mind + nd), valid_frac=float(valid.mean()), npts=int(valid.sum()))


for name, th in [("T0_0h", 0.0), ("T1_0.5h", 0.5)]:
    t0 = time.time()
    work = f"{PREFIX}{name}"
    img_dir = f"{ROOT}/{name}"
    if not os.path.isdir(f"{work}/dense/sparse"):
        pycolmap.undistort_images(f"{work}/dense", f"{work}/sparse/0", img_dir)
    recU = pycolmap.Reconstruction(f"{work}/dense/sparse")
    uimg = f"{work}/dense/images"
    sparse_xyz = np.array([p.xyz for p in recU.points3D.values()])
    ims = sorted(recU.images.values(), key=lambda i: i.name)
    clouds = []
    axis = {im.name: im.cam_from_world().rotation.matrix().T @ np.array([0, 0, 1.0]) for im in ims}
    n_used = 0
    for i in range(len(ims)):
        for j in range(i + 1, len(ims)):
            ang = np.degrees(np.arccos(np.clip(axis[ims[i].name] @ axis[ims[j].name], -1, 1)))
            if not (ANG_MIN <= ang <= ANG_MAX):       # pick pairs by viewing-angle difference, not by file order
                continue
            Xw, info = pair_cloud(ims[i], ims[j], recU, uimg, sparse_xyz)
            clouds.append(Xw)
            n_used += info["npts"] > 0
            print(f"  {name} pair {i}-{j} ({ang:.0f} deg): {info['npts']} pts, valid {info['valid_frac']*100:.0f}%, "
                  f"disp range {info['disp_range']} {info.get('note', '')}")
    print(f"  {name}: {n_used} pairs produced points")
    P = np.concatenate(clouds).astype(np.float32)
    mk = triangulate_markers(recU, uimg)
    print(f"{name}: {len(ims)} images, {len(P)} dense pts, markers {sorted(mk)}, {time.time()-t0:.1f}s")
    globals().setdefault("eps", []).append({"name": name, "time_h": th, "points": P, "colors": np.full((len(P), 3), 128, np.uint8),
                                            "markers": mk})
np.savez(f"{OUTDIR}/epochs_cache.npz", eps=np.array(eps, dtype=object))
print("saved", f"{OUTDIR}/epochs_cache.npz")
