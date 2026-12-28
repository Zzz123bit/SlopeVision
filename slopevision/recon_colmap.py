"""Reconstruction backend 'colmap': COLMAP poses (pycolmap SfM, CPU) + OpenCV SGBM dense stereo on rectified pairs.

Why not COLMAP's own dense stereo: the pip build of pycolmap has no CUDA, and its PatchMatch stereo requires CUDA.
Why not VGGT alone: on rendered scenes VGGT-1B flattened local depressions (20 mm collapse measured as 8-10 mm),
while COLMAP+SGBM preserves depth fidelity on CPU. To avoid the severe cropping loss of alpha=0 rectification on
handheld/convergent arcs, pairs are selected by sparse-point triangulation angle & overlap, rectified on an
expanded alpha=1 canvas (with 90 deg rotation support for vertical baselines), and filtered by valid source masks
plus sparse depth bounds.

Returns the same dict as recon.reconstruct_vggt: points (N,3), colors (N,3) uint8, markers {id: xyz}, plus stats.
"""
import hashlib, os, shutil, time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

from .photos import list_images, read_bgr, read_rgb

_WORK = os.environ.get("SLOPEVISION_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace"))


def _cam_K(cam):
    """Return 3x3 intrinsic matrix for an undistorted COLMAP camera (PINHOLE or SIMPLE_PINHOLE)."""
    p = cam.params
    if len(p) >= 4:
        return np.array([[p[0], 0.0, p[2]], [0.0, p[1], p[3]], [0.0, 0.0, 1.0]], dtype=np.float64)
    return np.array([[p[0], 0.0, p[1]], [0.0, p[0], p[2]], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rectify_pair(K1, K2, size, R, t, alpha=1.0, canvas_scale=1.25):
    """Stereo rectification that preserves full image coverage and handles vertical baselines via 90 deg rotation.

    Returns (R1, R2, P1, P2, Q, rect_size, was_vertical).
    """
    w0, h0 = size
    rect_size = (max(w0, int(round(w0 * canvas_scale))), max(h0, int(round(h0 * canvas_scale))))
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, None, K2, None, (w0, h0), R, t,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha, newImageSize=rect_size,
    )
    vert = abs(P2[1, 3]) > abs(P2[0, 3])
    if vert:
        # Rotate rectified camera frames by -90 deg about +Z (x' = y, y' = -x, det = +1)
        # so a vertical baseline along Y becomes horizontal along X for SGBM.
        R90 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R1 = R90 @ R1
        R2 = R90 @ R2
        f = float(P1[0, 0])
        cx1, cy1 = float(P1[1, 2]), float((rect_size[0] - 1) - P1[0, 2])
        cx2, cy2 = float(P2[1, 2]), float((rect_size[0] - 1) - P2[0, 2])
        ty = float(P2[1, 3])
        P1 = np.array([[f, 0.0, cx1, 0.0], [0.0, f, cy1, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
        P2 = np.array([[f, 0.0, cx2, ty], [0.0, f, cy2, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
        tx = ty / f
        Q = np.array([[1.0, 0.0, 0.0, -cx1],
                      [0.0, 1.0, 0.0, -cy1],
                      [0.0, 0.0, 0.0, f],
                      [0.0, 0.0, -1.0 / tx, (cx1 - cx2) / tx]], dtype=np.float64)
        rect_size = (rect_size[1], rect_size[0])
    return R1, R2, P1, P2, Q, rect_size, vert


def _select_pairs(ims, rec, sparse_xyz, tri_min=4.0, tri_max=32.0, min_overlap=0.30,
                  max_pairs_per_view=4, max_pairs=28):
    """Select stereo pairs by co-visible sparse-point triangulation angle, baseline-to-depth ratio and overlap.

    Works for both convergent ring captures and parallel sideways passes (unlike optical-axis angle alone).
    """
    n = len(ims)
    centers, vis_masks, depths = [], [], []
    for im in ims:
        cam = rec.cameras[im.camera_id]
        K = _cam_K(cam)
        T = im.cam_from_world()
        R, t = T.rotation.matrix(), np.asarray(T.translation, dtype=np.float64)
        centers.append(-R.T @ t)
        Xc = sparse_xyz @ R.T + t
        z = Xc[:, 2]
        u = (Xc[:, 0] * K[0, 0] / np.where(z > 1e-6, z, 1.0)) + K[0, 2]
        v = (Xc[:, 1] * K[1, 1] / np.where(z > 1e-6, z, 1.0)) + K[1, 2]
        vis = (z > 1e-4) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        vis_masks.append(vis)
        depths.append(z)

    cands = []
    for i in range(n):
        camA = rec.cameras[ims[i].camera_id]
        for j in range(i + 1, n):
            camB = rec.cameras[ims[j].camera_id]
            if (camA.width, camA.height) != (camB.width, camB.height):
                continue
            both = vis_masks[i] & vis_masks[j]
            n_both = int(both.sum())
            if n_both < 25:
                continue
            denom = max(1, min(int(vis_masks[i].sum()), int(vis_masks[j].sum())))
            overlap = n_both / denom
            if overlap < min_overlap:
                continue
            pts = sparse_xyz[both]
            vA = pts - centers[i]
            vB = pts - centers[j]
            cos_t = (vA * vB).sum(1) / (np.linalg.norm(vA, axis=1) * np.linalg.norm(vB, axis=1) + 1e-12)
            tri_deg = float(np.median(np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0)))))
            if not (tri_min <= tri_deg <= tri_max):
                continue
            med_d = float(np.median(0.5 * (depths[i][both] + depths[j][both])))
            bh = float(np.linalg.norm(centers[j] - centers[i]) / max(med_d, 1e-6))
            if not (0.06 <= bh <= 0.75):
                continue
            # Prefer high overlap and ~15 deg triangulation angle (good depth precision without heavy foreshortening)
            score = overlap * float(np.exp(-0.5 * ((tri_deg - 15.0) / 10.0) ** 2))
            cands.append((score, i, j, tri_deg, bh, overlap))

    cands.sort(key=lambda x: -x[0])
    counts = [0] * n
    picked = []
    for score, i, j, tri_deg, bh, overlap in cands:
        if len(picked) >= max_pairs:
            break
        if counts[i] >= max_pairs_per_view or counts[j] >= max_pairs_per_view:
            continue
        counts[i] += 1
        counts[j] += 1
        picked.append((i, j, tri_deg, bh, overlap))
    # Sort by reference index i so per-view segmentation masks stay cached across pairs
    picked.sort(key=lambda x: (x[0], x[1]))
    return picked


def _colmap_inputs(img_dir, work):
    """Give COLMAP upright pixels and a separate calibration for each image size.

    In the usual single-size, upright case, pass original files through unchanged.
    A mixed shoot needs folders by size for PER_FOLDER camera sharing, and photos
    with EXIF rotations need the transform baked in before SIFT sees the image.
    """
    photos = []
    for path in list_images(img_dir):
        with Image.open(path) as photo:
            orientation = photo.getexif().get(274, 1)
            size = photo.size[::-1] if orientation in (5, 6, 7, 8) else photo.size
            photos.append((Path(path), size, orientation in range(2, 9)))
    if len(photos) < 2:
        raise ValueError(f"{img_dir}: COLMAP needs >=2 JPEG/PNG images. Convert HEIC/HEIF to JPEG first.")
    mixed = len({size for _, size, _ in photos}) > 1
    if not mixed and not any(rotated for _, _, rotated in photos):
        return img_dir, [p.name for p, _, _ in photos], False

    root = Path(work) / "upright"
    names = []
    for path, (w, h), rotated in photos:
        dest = (root / f"{w}x{h}" if mixed else root) / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if rotated:
            image = read_rgb(path)
            # Keep camera/focal metadata. exif_transpose has removed the orientation tag.
            image.save(dest, exif=image.getexif(), quality=98, subsampling=0)
        else:
            shutil.copyfile(path, dest)
        names.append(dest.relative_to(root).as_posix())
    return str(root), names, mixed


def _sfm(img_dir, work, max_image_size=2000, max_features=12000):
    import pycolmap
    source, cache = Path(img_dir).resolve(), Path(work).resolve()
    if source == cache or source.is_relative_to(cache):
        raise ValueError("COLMAP cache must not contain the source photos")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    img_dir, image_names, mixed = _colmap_inputs(img_dir, work)
    db = os.path.join(work, "db.db")
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "SIMPLE_RADIAL"
    eo = pycolmap.FeatureExtractionOptions()
    eo.sift.max_num_features = max_features
    eo.max_image_size = max_image_size
    mode = pycolmap.CameraMode.PER_FOLDER if mixed else pycolmap.CameraMode.SINGLE
    pycolmap.extract_features(db, img_dir, image_names=image_names, camera_mode=mode, reader_options=ro,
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


def _triangulate_epipolar_blobs(rec, img_dir):
    """Triangulate circular coded target centers via multi-view ray intersection (immune to single-view glare bit-flips)."""
    from .recon import detect_circular_blobs
    sparse = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    if len(sparse) < 10:
        return []
    scene_span = float(np.linalg.norm(np.percentile(sparse, 95, axis=0) - np.percentile(sparse, 5, axis=0)))
    tol3d = max(scene_span * 0.012, 1e-4)

    rays = []
    for im in rec.images.values():
        cam = rec.cameras[im.camera_id]
        T = im.cam_from_world()
        R, t = T.rotation.matrix(), np.asarray(T.translation, dtype=np.float64)
        C = -R.T @ t
        for xy in detect_circular_blobs(os.path.join(img_dir, im.name)):
            ray = np.append(np.asarray(cam.cam_from_img(np.array(xy, float))), 1.0)
            d = R.T @ ray
            d /= np.linalg.norm(d)
            rays.append((im.image_id, C, d, im, np.array(xy, float)))

    hyps = []
    for i in range(len(rays)):
        id1, C1, d1, _, _ = rays[i]
        for j in range(i + 1, len(rays)):
            id2, C2, d2, _, _ = rays[j]
            if id1 == id2:
                continue
            cos_a = float(np.clip(np.dot(d1, d2), -1.0, 1.0))
            if np.degrees(np.arccos(abs(cos_a))) < 4.0:
                continue
            w0 = C1 - C2
            b = float(np.dot(d1, d2))
            denom = 1.0 - b * b
            if denom < 1e-6:
                continue
            s1 = (b * float(np.dot(d2, w0)) - float(np.dot(d1, w0))) / denom
            s2 = (float(np.dot(d2, w0)) - b * float(np.dot(d1, w0))) / denom
            if s1 <= 0 or s2 <= 0:
                continue
            p1, p2 = C1 + s1 * d1, C2 + s2 * d2
            if np.linalg.norm(p1 - p2) <= tol3d:
                hyps.append(0.5 * (p1 + p2))

    clusters = []
    for h in hyps:
        placed = False
        for cl in clusters:
            if np.linalg.norm(h - cl[0]) < tol3d * 4.0:
                cl[1].append(h)
                cl[0] = np.mean(cl[1], axis=0)
                placed = True
                break
        if not placed:
            clusters.append([h.copy(), [h]])

    targets = []
    for ctr, _ in sorted(clusters, key=lambda x: -len(x[1])):
        sup, seen_imgs = [], set()
        for img_id, C, d, im, xy in rays:
            if img_id in seen_imgs:
                continue
            v = ctr - C
            t_along = float(np.dot(v, d))
            if t_along <= 0:
                continue
            if np.linalg.norm(v - t_along * d) < tol3d * 2.5:
                sup.append((C, d, im, xy))
                seen_imgs.add(img_id)
        if len(sup) < 2:
            continue
        A, b = [], []
        for C, d, _, _ in sup:
            P = np.eye(3) - np.outer(d, d)
            A.append(P)
            b.append(P @ C)
        pt = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0]
        errs = []
        for _, _, im, xy in sup:
            cam = rec.cameras[im.camera_id]
            T = im.cam_from_world()
            pc = T.rotation.matrix() @ pt + np.asarray(T.translation, dtype=np.float64)
            if pc[2] <= 0:
                continue
            uv = cam.img_from_cam(pc)
            if uv is not None:
                errs.append(float(np.linalg.norm(np.asarray(uv) - xy)))
        if len(errs) >= 2 and float(np.median(errs)) < 4.0:
            if all(np.linalg.norm(pt - t0[0]) > tol3d * 4.0 for t0 in targets):
                targets.append((pt, len(errs), float(np.median(errs))))
    return targets


def _triangulate_markers(rec, img_dir, dict_name, layout_markers=None):
    if dict_name == "METASHAPE_CIRCULAR":
        if not layout_markers:
            return {}, {}
        from .recon import match_unlabeled_targets
        tgs = _triangulate_epipolar_blobs(rec, img_dir)
        good = [t for t in tgs if t[1] >= 3 or (t[1] >= 2 and t[2] < 1.2)]
        if len(good) < 3:
            good = tgs
        if len(good) < 3:
            return {}, {}
        pts = np.array([t[0] for t in good], dtype=np.float64)
        weights = [int(t[1]) for t in good]
        cam_centers = np.array([
            -im.cam_from_world().rotation.matrix().T @ np.asarray(im.cam_from_world().translation, dtype=np.float64)
            for im in rec.images.values()
        ], dtype=np.float64)
        return match_unlabeled_targets(pts, layout_markers, weights=weights, cam_centers=cam_centers)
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


def _pair_cloud(imA, imB, rec, img_dir, sparse_xyz, alpha=1.0, block=5, canvas_scale=1.25, labels_for_view=None):
    camA, camB = rec.cameras[imA.camera_id], rec.cameras[imB.camera_id]
    K1, K2 = _cam_K(camA), _cam_K(camB)
    TA, TB = imA.cam_from_world(), imB.cam_from_world()
    RA, tA = TA.rotation.matrix(), np.asarray(TA.translation, dtype=np.float64)
    RB, tB = TB.rotation.matrix(), np.asarray(TB.translation, dtype=np.float64)
    R = RB @ RA.T                                   # X_B = R X_A + t
    t = tB - R @ tA
    w0, h0 = camA.width, camA.height
    empty = (np.zeros((0, 3)), np.zeros((0, 3), np.uint8))
    no_labels = () if labels_for_view is None else (np.empty(0, np.uint8),)
    R1, R2, P1, P2, Q, rect_size, vert = _rectify_pair(K1, K2, (w0, h0), R, t, alpha=alpha, canvas_scale=canvas_scale)
    rw, rh = rect_size
    Xr = (sparse_xyz @ RA.T + tA) @ R1.T
    h = lambda P, X: np.c_[X, np.ones(len(X))] @ P.T
    u1, u2 = h(P1, Xr), h(P2, Xr)
    x1, y1, x2, y2 = u1[:, 0] / u1[:, 2], u1[:, 1] / u1[:, 2], u2[:, 0] / u2[:, 2], u2[:, 1] / u2[:, 2]
    ok = (Xr[:, 2] > 0) & (x1 >= 0) & (x1 < rw) & (y1 >= 0) & (y1 < rh) & (x2 >= 0) & (x2 < rw) & (y2 >= 0) & (y2 < rh)
    if ok.sum() < 20:
        return (*empty, f"only {int(ok.sum())} sparse points visible in both", *no_labels)
    d = x1[ok] - x2[ok]
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    pad = 0.25 * (hi - lo) + 12
    mind = int(np.floor(lo - pad))
    nd = max(16, int(np.ceil((hi - lo + 2 * pad) / 16) * 16))
    if nd > 960:
        return (*empty, f"disparity range too wide (nd={nd})", *no_labels)
    a = read_bgr(os.path.join(img_dir, imA.name))
    b = read_bgr(os.path.join(img_dir, imB.name))
    if a is None or b is None:
        return (*empty, "failed to read undistorted image", *no_labels)
    m1 = cv2.initUndistortRectifyMap(K1, None, R1, P1, rect_size, cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(K2, None, R2, P2, rect_size, cv2.CV_32FC1)
    ra = cv2.remap(a, *m1, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rb = cv2.remap(b, *m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # Valid-source masks eroded by the SGBM window radius so black padding borders never corrupt matches
    va = (m1[0] >= 1) & (m1[0] < w0 - 2) & (m1[1] >= 1) & (m1[1] < h0 - 2)
    vb = (m2[0] >= 1) & (m2[0] < w0 - 2) & (m2[1] >= 1) & (m2[1] < h0 - 2)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (block * 2 + 1, block * 2 + 1))
    va = cv2.erode(va.astype(np.uint8), ker).astype(bool)
    vb = cv2.erode(vb.astype(np.uint8), ker).astype(bool)

    sg = cv2.StereoSGBM_create(minDisparity=mind, numDisparities=nd, blockSize=block, P1=8 * 3 * block ** 2,
                               P2=32 * 3 * block ** 2, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
                               speckleRange=2, preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_HH)
    disp = sg.compute(ra, rb).astype(np.float32) / 16.0
    valid = (disp > mind + 0.5) & (disp < mind + nd - 1.5) & va
    # Require matched pixels in the right image to fall inside valid image B pixels
    xx = np.broadcast_to(np.arange(rw, dtype=np.float32)[None, :], (rh, rw))
    xb = np.rint(xx - disp).astype(np.int32)
    in_b = (xb >= 0) & (xb < rw)
    yy = np.broadcast_to(np.arange(rh, dtype=np.int32)[:, None], (rh, rw))
    valid &= in_b & vb[yy, np.clip(xb, 0, rw - 1)]

    xyz = cv2.reprojectImageTo3D(disp, Q)
    X, col = xyz[valid], ra[valid][:, ::-1]          # BGR -> RGB
    z_lo, z_hi = float(np.percentile(Xr[ok, 2], 1)) * 0.5, float(np.percentile(Xr[ok, 2], 99)) * 1.5
    keep = np.isfinite(X).all(1) & (X[:, 2] >= z_lo) & (X[:, 2] <= z_hi)
    Xw = ((X[keep] @ R1) - tA) @ RA                 # rect cam1 -> cam1 -> world
    tag = "rot90 " if vert else ""
    result = (Xw, col[keep], f"{tag}valid {valid.mean()*100:.0f}% (nd={nd})")
    if labels_for_view is None or not len(Xw):
        return (*result, *no_labels)
    mask = labels_for_view(imA.name, a)
    rectified = cv2.remap(mask, *m1, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return (*result, rectified[valid][keep])


def reconstruct_colmap(folder, dict_name="DICT_4X4_50", work_dir=None, ang_min=None, ang_max=None, alpha=1.0,
                       block=5, max_image_size=2000, log=None, segmenter=None, tri_min=4.0, tri_max=32.0,
                       min_overlap=0.30, max_pairs_per_view=4, max_pairs=28, canvas_scale=1.25,
                       layout_markers=None):
    """Reconstruct one epoch, optionally adding per-point labels from a callable RGB segmenter."""
    say = log or (lambda *_: None)
    t0 = time.time()
    if ang_min is not None:
        tri_min = float(ang_min)
    if ang_max is not None:
        tri_max = float(ang_max)
    if work_dir is None:
        key = hashlib.md5(os.path.abspath(folder).encode("utf-8")).hexdigest()[:10]
        work_dir = os.path.join(_WORK, "colmap_cache", key)
    rec, uimg, reproj = _sfm(folder, work_dir, max_image_size)
    ims = sorted(rec.images.values(), key=lambda i: os.path.basename(i.name))
    n_files = len(list_images(folder))
    say(f"COLMAP registered {len(ims)}/{n_files} photos, {rec.num_points3D()} sparse points, reprojection {reproj:.2f} px")
    sparse_xyz = np.array([p.xyz for p in rec.points3D.values()])
    selected = _select_pairs(ims, rec, sparse_xyz, tri_min=tri_min, tri_max=tri_max,
                             min_overlap=min_overlap, max_pairs_per_view=max_pairs_per_view, max_pairs=max_pairs)
    cached_view, cached_mask = None, None

    def labels_for_view(name, bgr):
        nonlocal cached_view, cached_mask
        if name != cached_view:
            mask = np.asarray(segmenter(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            if mask.shape != bgr.shape[:2] or mask.dtype != np.uint8 or np.any(mask > 4):
                raise ValueError(f"segmenter must return one uint8 class ID (0–4) per pixel of {name}")
            cached_view, cached_mask = name, mask
        return cached_mask

    pair_options = {"labels_for_view": labels_for_view} if segmenter is not None else {}
    pts, cols, confs, pairs = [], [], [], []
    visual_labels, visual_views = [], []
    for i, j, tri_deg, bh, overlap in selected:      # sorted by i so per-view segmentation mask stays cached
        X, c, note, *labels = _pair_cloud(ims[i], ims[j], rec, uimg, sparse_xyz, alpha=alpha, block=block,
                                          canvas_scale=canvas_scale, **pair_options)
        pairs.append({"pair": [os.path.basename(ims[k].name) for k in (i, j)], "angle_deg": tri_deg, "bh_ratio": bh,
                      "overlap": overlap, "points": int(len(X)), "note": note})
        if len(X):
            pts.append(X); cols.append(c)
            # Pair quality score modulated by radial distance from pair centroid (higher interior fidelity)
            pair_q = float(overlap * np.exp(-0.5 * ((tri_deg - 15.0) / 10.0) ** 2))
            ctr = np.median(X, axis=0)
            rad = np.linalg.norm(X - ctr, axis=1)
            rad_q = 1.0 / (1.0 + (rad / max(float(np.percentile(rad, 75)), 1e-4)) ** 2)
            confs.append((pair_q * (0.4 + 0.6 * rad_q)).astype(np.float32))
            if labels:
                visual_labels.append(labels[0])
                visual_views.append(np.full(len(X), i, dtype=np.int32))
    used = sum(p["points"] > 0 for p in pairs)
    if not pts:
        raise RuntimeError(f"{folder}: no image pair with triangulation angle {tri_min}–{tri_max} deg produced dense points; "
                           f"take more photos with overlapping viewpoints (~10–15 deg step)")
    mk, views = _triangulate_markers(rec, uimg, dict_name, layout_markers=layout_markers)
    P = np.concatenate(pts).astype(np.float32)
    C = np.concatenate(confs).astype(np.float32)
    from .recon import make_thumb_b64, cameras_from_extri
    extri = []
    thumbs = []
    names = []
    for im in ims:
        T = im.cam_from_world()
        E = np.hstack([T.rotation.matrix(), np.asarray(T.translation, dtype=np.float64).reshape(3, 1)])
        extri.append(E)
        names.append(os.path.basename(im.name))
        thumbs.append(make_thumb_b64(os.path.join(uimg, im.name)))
    cameras = cameras_from_extri(np.asarray(extri), names, thumbs) if extri else []
    elapsed = time.time() - t0
    say(f"SGBM: {used}/{len(pairs)} pairs gave points, {len(P)} dense points, markers {sorted(mk)}, {elapsed:.1f}s")
    out = {"points": P, "colors": np.concatenate(cols).astype(np.uint8), "conf": C, "markers": mk, "marker_views": views,
           "n_images": len(ims), "cameras": cameras, "backend": "colmap", "infer_sec": round(float(elapsed), 2),
           "peak_gb": 0.0, "stats": {"reproj_px": float(reproj), "pairs": pairs, "pairs_used": used}}
    if segmenter is not None:
        out["visual_labels"] = np.concatenate(visual_labels)
        out["visual_views"] = np.concatenate(visual_views)
    return out
