"""Reconstruction backend 'colmap': COLMAP poses (pycolmap SfM, CPU) + OpenCV SGBM dense stereo on rectified pairs.

Why not COLMAP's own dense stereo: the pip build of pycolmap has no CUDA, and its PatchMatch stereo requires CUDA.
Why not VGGT alone: on rendered scenes VGGT-1B flattened local depressions (20 mm collapse measured as 8-10 mm),
while COLMAP+SGBM measured 18.9 mm (correlation with truth 0.96 vs 0.66). Its weakness is coverage: SGBM only
produces points where an image pair has a suitable baseline, so the photo set must be dense (see README).

Returns the same dict as recon.reconstruct_vggt: points (N,3), colors (N,3) uint8, markers {id: xyz}, plus stats.
"""
import hashlib, os, shutil, time
import numpy as np
import cv2

_WORK = os.environ.get("SLOPEVISION_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace"))


def _sfm(img_dir, work, max_image_size=2000, max_features=12000):
    import pycolmap
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    db = os.path.join(work, "db.db")
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "SIMPLE_RADIAL"
    eo = pycolmap.FeatureExtractionOptions()
    eo.sift.max_num_features = max_features
    eo.max_image_size = max_image_size
    pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro,
                              extraction_options=eo, device=pycolmap.Device.cpu)
    pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
    recs = pycolmap.incremental_mapping(db, img_dir, os.path.join(work, "sparse"))
    if not recs:
        raise RuntimeError(f"{img_dir}: COLMAP could not register the photos (too little overlap or texture)")
    k = max(recs, key=lambda i: recs[i].num_reg_images())
    sparse = os.path.join(work, "sparse", str(k))
    dense = os.path.join(work, "dense")
    pycolmap.undistort_images(dense, sparse, img_dir)
    rec = pycolmap.Reconstruction(os.path.join(dense, "sparse"))
    return rec, os.path.join(dense, "images"), recs[k].compute_mean_reprojection_error()


def _triangulate_markers(rec, img_dir, dict_name):
    from .recon import detect_markers_fullres
    obs = {}
    for im in rec.images.values():
        found, _ = detect_markers_fullres(os.path.join(img_dir, im.name), dict_name)
        for mid, xy in found.items():
            obs.setdefault(mid, []).append((im, xy))
    mk, views = {}, {}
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
        views[mid] = len(lst)
    return mk, views


def _pair_cloud(imA, imB, rec, img_dir, sparse_xyz, alpha, block):
    camA, camB = rec.cameras[imA.camera_id], rec.cameras[imB.camera_id]
    K = lambda c: np.array([[c.params[0], 0, c.params[2]], [0, c.params[1], c.params[3]], [0, 0, 1.0]])
    K1, K2 = K(camA), K(camB)
    TA, TB = imA.cam_from_world(), imB.cam_from_world()
    RA, tA = TA.rotation.matrix(), np.asarray(TA.translation)
    RB, tB = TB.rotation.matrix(), np.asarray(TB.translation)
    R = RB @ RA.T                                   # X_B = R X_A + t
    t = tB - R @ tA
    size = (camA.width, camA.height)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, None, K2, None, size, R, t, flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
    empty = (np.zeros((0, 3)), np.zeros((0, 3), np.uint8))
    if abs(P2[1, 3]) > abs(P2[0, 3]):               # vertical rectification: SGBM only searches horizontally
        return (*empty, "vertical baseline")
    Xr = (sparse_xyz @ RA.T + tA) @ R1.T
    h = lambda P, X: np.c_[X, np.ones(len(X))] @ P.T
    u1, u2 = h(P1, Xr), h(P2, Xr)
    w, hh = size
    x1, y1, x2, y2 = u1[:, 0] / u1[:, 2], u1[:, 1] / u1[:, 2], u2[:, 0] / u2[:, 2], u2[:, 1] / u2[:, 2]
    ok = (Xr[:, 2] > 0) & (x1 >= 0) & (x1 < w) & (y1 >= 0) & (y1 < hh) & (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < hh)
    if ok.sum() < 20:
        return (*empty, f"only {int(ok.sum())} sparse points visible in both")
    d = x1[ok] - x2[ok]
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    pad = 0.35 * (hi - lo) + 8
    mind = int(np.floor(lo - pad))
    nd = int(np.ceil((hi - lo + 2 * pad) / 16) * 16)
    a = cv2.imread(os.path.join(img_dir, imA.name))
    b = cv2.imread(os.path.join(img_dir, imB.name))
    m1 = cv2.initUndistortRectifyMap(K1, None, R1, P1, size, cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(K2, None, R2, P2, size, cv2.CV_32FC1)
    ra, rb = cv2.remap(a, *m1, cv2.INTER_LINEAR), cv2.remap(b, *m2, cv2.INTER_LINEAR)
    sg = cv2.StereoSGBM_create(minDisparity=mind, numDisparities=nd, blockSize=block, P1=8 * 3 * block ** 2,
                               P2=32 * 3 * block ** 2, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
                               speckleRange=2, preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_HH)
    disp = sg.compute(ra, rb).astype(np.float32) / 16.0
    valid = disp > mind + 0.5
    xyz = cv2.reprojectImageTo3D(disp, Q)
    X, col = xyz[valid], ra[valid][:, ::-1]          # BGR -> RGB
    keep = np.isfinite(X).all(1)
    Xw = ((X[keep] @ R1) - tA) @ RA                 # rect cam1 -> cam1 -> world
    return Xw, col[keep], f"valid {valid.mean()*100:.0f}%"


def reconstruct_colmap(folder, dict_name="DICT_4X4_50", work_dir=None, ang_min=5.0, ang_max=20.0, alpha=0.0,
                       block=5, max_image_size=2000, log=None):
    """folder: one epoch of photos. ang_min/ang_max: use image pairs whose viewing directions differ by this many degrees."""
    say = log or (lambda *_: None)
    t0 = time.time()
    if work_dir is None:
        key = hashlib.md5(os.path.abspath(folder).encode("utf-8")).hexdigest()[:10]
        work_dir = os.path.join(_WORK, "colmap_cache", key)
    rec, uimg, reproj = _sfm(folder, work_dir, max_image_size)
    ims = sorted(rec.images.values(), key=lambda i: i.name)
    n_files = len([f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    say(f"COLMAP registered {len(ims)}/{n_files} photos, {rec.num_points3D()} sparse points, reprojection {reproj:.2f} px")
    sparse_xyz = np.array([p.xyz for p in rec.points3D.values()])
    axis = {im.name: im.cam_from_world().rotation.matrix().T @ np.array([0, 0, 1.0]) for im in ims}
    pts, cols, pairs = [], [], []
    for i in range(len(ims)):
        for j in range(i + 1, len(ims)):
            ang = float(np.degrees(np.arccos(np.clip(axis[ims[i].name] @ axis[ims[j].name], -1, 1))))
            if not (ang_min <= ang <= ang_max):
                continue
            X, c, note = _pair_cloud(ims[i], ims[j], rec, uimg, sparse_xyz, alpha, block)
            pairs.append({"pair": [ims[i].name, ims[j].name], "angle_deg": ang, "points": int(len(X)), "note": note})
            if len(X):
                pts.append(X); cols.append(c)
    used = sum(p["points"] > 0 for p in pairs)
    if not pts:
        raise RuntimeError(f"{folder}: no image pair between {ang_min} and {ang_max} deg produced dense points; "
                           f"take more photos with small sideways steps (~10 deg) at constant height")
    mk, views = _triangulate_markers(rec, uimg, dict_name)
    P = np.concatenate(pts).astype(np.float32)
    say(f"SGBM: {used}/{len(pairs)} pairs gave points, {len(P)} dense points, markers {sorted(mk)}, {time.time()-t0:.1f}s")
    return {"points": P, "colors": np.concatenate(cols).astype(np.uint8), "markers": mk, "marker_views": views,
            "n_images": len(ims), "stats": {"reproj_px": float(reproj), "pairs": pairs, "pairs_used": used}}
