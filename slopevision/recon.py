"""Photos -> 3D point cloud (+ ArUco markers in the cloud's frame).

Backends:
  vggt  : feed-forward reconstruction (needs the `vggt` package + weights; ~8-16 images fit in 8 GB VRAM)
  colmap: pycolmap SfM+MVS fallback (higher accuracy, slower; only if installed)
  Any backend returns (points Nx3, colors Nx3 uint8, cameras dict). Marker 3D positions are obtained by
  detecting ArUco corners in each image and triangulating with the VGGT-predicted world points map.
"""
import base64, itertools, os, time
import numpy as np
import cv2
from PIL import Image

from .photos import list_images, read_bgr, read_rgb


def make_thumb_b64(src, max_wh=(144, 100), quality=74):
    """Return a tiny JPEG data URI for camera-strip previews in the WebGL2 3D viewer."""
    if isinstance(src, (str, os.PathLike)):
        bgr = read_bgr(src)
        if bgr is None:
            return ""
    else:
        arr = np.asarray(src, dtype=np.uint8)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    h, w = bgr.shape[:2]
    scale = min(max_wh[0] / max(w, 1), max_wh[1] / max(h, 1), 1.0)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return ("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")) if ok else ""


def cameras_from_extri(extri, names, thumbs):
    """Convert OpenCV world->cam extrinsics (S,3,4) into camera center & basis dicts in world frame."""
    cams = []
    for s in range(len(extri)):
        R_cw = np.asarray(extri[s, :3, :3], dtype=np.float64)
        t_cw = np.asarray(extri[s, :3, 3], dtype=np.float64)
        R_wc = R_cw.T
        pos = -R_wc @ t_cw
        cams.append({
            "name": names[s] if s < len(names) else f"view_{s:02d}",
            "thumb": thumbs[s] if s < len(thumbs) else "",
            "pos": pos.tolist(),
            "right": R_wc[:, 0].tolist(),
            "down": R_wc[:, 1].tolist(),
            "forward": R_wc[:, 2].tolist(),
        })
    return cams


def detect_markers_2d(img_bgr, dict_name="DICT_4X4_50"):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def marker_centres_from_pointmaps(images, world_pts, conf, dict_name, conf_thr=0.0):
    """images: list of BGR arrays at the same resolution as world_pts (S,H,W,3). Returns {id: xyz centre}."""
    acc = {}
    for k, img in enumerate(images):
        for mid, c in detect_markers_2d(img, dict_name).items():
            ctr = c.mean(0)
            x, y = int(round(ctr[0])), int(round(ctr[1]))
            r = 2
            patch = world_pts[k, max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1].reshape(-1, 3)
            cp = conf[k, max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1].reshape(-1)
            ok = cp >= conf_thr
            if ok.any():
                acc.setdefault(mid, []).append(np.median(patch[ok], axis=0))
    return {m: np.median(np.stack(v), axis=0) for m, v in acc.items()}


def detect_markers_fullres(path, dict_name="DICT_4X4_50"):
    """Markers on the ORIGINAL photo with sub-pixel corners. Centre = intersection of the two diagonals (the exact
    projection of the marker centre under perspective, unlike the mean of the corners).
    Coordinates use the same upright pixel grid as the thumbnails and reconstruction."""
    img = read_bgr(path)
    if img is None:
        return {}, (0, 0)
    H0, W0 = img.shape[:2]
    prm = cv2.aruco.DetectorParameters()
    prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name)), prm)
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    out = {}
    if ids is None:
        return out, (W0, H0)
    for i, c in zip(ids.ravel(), corners):
        c = c.reshape(4, 2).astype(np.float64)
        A = np.stack([c[2] - c[0], c[1] - c[3]], 1)           # c0 + t(c2-c0) = c1 + u(c3-c1)
        if abs(np.linalg.det(A)) < 1e-9:
            continue
        t = np.linalg.solve(A, c[1] - c[0])[0]
        out[int(i)] = c[0] + t * (c[2] - c[0])
    return out, (W0, H0)


def _vggt_size(width, height, target=518):
    # Keep the whole photo, even if EXIF rotates it into portrait orientation.
    scale = target / max(width, height)
    return tuple(max(1, round(d * scale / 14)) * 14 for d in (width, height))


def _vggt_batch(files):
    """Resize once like VGGT for landscape views, padding only to the common batch size."""
    views = []
    for path in files:
        image = read_rgb(path)
        views.append(np.asarray(image.resize(_vggt_size(*image.size), Image.Resampling.BICUBIC)))
    H = max(view.shape[0] for view in views)
    W = max(view.shape[1] for view in views)
    batch = np.full((len(views), H, W, 3), 255, dtype=np.uint8)
    valid = np.zeros(batch.shape[:-1], dtype=bool)
    for i, view in enumerate(views):
        h, w = view.shape[:2]
        top, left = (H - h) // 2, (W - w) // 2
        batch[i, top:top+h, left:left+w] = view
        valid[i, top:top+h, left:left+w] = True
    return batch, valid, [make_thumb_b64(view) for view in views]


def _vggt_output_hw(in_hw, max_width, n_images, cuda):
    """Bound tokens for the local 8 GB card, including padding on mixed-aspect shoots."""
    longest = max(in_hw)
    max_patches = max(1, int(max_width) // 14) if max_width else longest // 14
    for patches in range(min(longest // 14, max_patches), 0, -1):
        h, w = (max(1, round(d * patches / longest)) for d in in_hw)
        if not cuda or n_images * h * w <= 12 * (518 // 14) * (392 // 14):
            return h * 14, w * 14
    raise ValueError("Too many images for one VGGT batch")


def _vggt_transform(W0, H0, in_hw, out_hw, target):
    """Common pixel-centre transform for full-resolution control points and texture mapping."""
    w, h = _vggt_size(W0, H0, target)
    left, top = (in_hw[1] - w) // 2, (in_hw[0] - h) // 2
    sx, sy = out_hw[1] / in_hw[1], out_hw[0] / in_hw[0]
    return w / W0 * sx, h / H0 * sy, left * sx, top * sy


def vggt_input_xy(x, y, W0, H0, in_hw, out_hw, target=518):
    """EXIF-upright photo pixel -> network pixel, including padding and optional resize."""
    sx, sy, dx, dy = _vggt_transform(W0, H0, in_hw, out_hw, target)
    return (x + 0.5) * sx + dx - 0.5, (y + 0.5) * sy + dy - 0.5


def vggt_original_xy(u, v, W0, H0, in_hw, out_hw, target=518):
    """Network pixel -> EXIF-upright photo pixel. Supports NumPy coordinate arrays."""
    sx, sy, dx, dy = _vggt_transform(W0, H0, in_hw, out_hw, target)
    return (u + 0.5 - dx) / sx - 0.5, (v + 0.5 - dy) / sy - 0.5


def detect_circular_blobs(path):
    """Detect centers of Agisoft Metashape-style circular coded targets (black dot + bright gap + dark segmented ring)."""
    img = path if isinstance(path, np.ndarray) else read_bgr(path)
    if img is None:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    scale = min(1.0, 1200.0 / max(H, W))
    g = cv2.resize(gray, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    gh, gw = g.shape

    min_r = max(14.0, min(gh, gw) * 0.022)
    max_r = min(gh, gw) * 0.16
    ang = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    cos_a, sin_a = np.cos(ang), np.sin(ang)

    masks = [(g < tv).astype(np.uint8) * 255 for tv in (50, 75, 100, 125, 150)]
    blk = max(61, int(round(min(gh, gw) * 0.35)) | 1)
    masks.append(cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blk, 16))

    cands = []
    for bw in masks:
        contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            if len(cnt) < 20:
                continue
            area = cv2.contourArea(cnt)
            if area < np.pi * min_r * min_r or area > np.pi * max_r * max_r:
                continue
            (cx, cy), (ma, MA), deg = cv2.fitEllipse(cnt)
            a, b = 0.5 * ma, 0.5 * MA
            if a < min_r or b < min_r or b > max_r or (b / max(a, 1e-6)) > 2.4:
                continue
            if not (0.85 <= area / max(np.pi * a * b, 1e-6) <= 1.15):
                continue
            if cx < 2.0 * a or cx > gw - 1 - 2.0 * a or cy < 2.0 * b or cy > gh - 1 - 2.0 * b:
                continue
            rad = np.deg2rad(deg)
            ca, sa = np.cos(rad), np.sin(rad)

            def sring(rms):
                out_v = []
                for rm in rms:
                    lx, ly = rm * a * cos_a, rm * b * sin_a
                    px = cx + lx * ca - ly * sa
                    py = cy + lx * sa + ly * ca
                    ok = (px >= 0) & (px < gw - 1) & (py >= 0) & (py < gh - 1)
                    if ok.mean() < 0.7:
                        return None
                    v = cv2.remap(g, np.clip(px, 0, gw - 1).astype(np.float32).reshape(1, -1),
                                  np.clip(py, 0, gh - 1).astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
                    out_v.append(v[ok])
                return np.concatenate(out_v)

            dot_v = sring([0.45, 0.70])
            gap_v = sring([1.35, 1.55, 1.72])
            ring_v = sring([2.28, 2.50, 2.70])
            if dot_v is None or gap_v is None or ring_v is None:
                continue
            dark = float(np.median(dot_v))
            bright = float(np.median(gap_v))
            c = bright - dark
            if c < 38.0 or dark > 115.0 or bright < 100.0:
                continue
            if np.percentile(dot_v, 90) > dark + 0.35 * c:
                continue
            if np.percentile(gap_v, 10) < dark + 0.58 * c:
                continue
            if np.percentile(ring_v, 15) > dark + 0.42 * c or np.percentile(ring_v, 85) < dark + 0.62 * c:
                continue
            cands.append((c, cx / scale, cy / scale, a / scale))

    cands.sort(key=lambda x: -x[0])
    out = []
    for _, ux, uy, ra in cands:
        if any(np.hypot(ux - px, uy - py) < max(20.0, ra * 1.2) for px, py in out):
            continue
        out.append((ux, uy))
    return out


def match_unlabeled_targets(pts, layout_markers, weights=None, cam_centers=None, tol_m=0.015, ratio_tol=0.05):
    """Match unlabeled 3D target candidates to known physical 3D marker coordinates via scale-invariant triplet Umeyama."""
    from . import align
    pts = np.asarray(pts, dtype=np.float64)
    csv_ids = sorted(str(k) for k in layout_markers)
    dst_all = np.array([layout_markers[k] for k in csv_ids], dtype=np.float64)
    n_src, n_dst = len(pts), len(dst_all)
    if n_src < 3 or n_dst < 3:
        return {}, {}
    wts = list(weights) if weights is not None else [1] * n_src
    D_src = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    D_dst = np.linalg.norm(dst_all[:, None, :] - dst_all[None, :, :], axis=2)
    z_med_dst = float(np.median(dst_all[:, 2]))
    xy_span = float(max(np.ptp(dst_all[:, 0]), np.ptp(dst_all[:, 1]), 1e-4))
    check_cam_up = cam_centers is not None and len(cam_centers) > 0 and (float(np.ptp(dst_all[:, 2])) < 0.35 * xy_span)
    cams = np.asarray(cam_centers, dtype=np.float64) if check_cam_up else None

    best = None
    for i, j, k in itertools.combinations(range(n_src), 3):
        ds_ij, ds_ik, ds_jk = D_src[i, j], D_src[i, k], D_src[j, k]
        if min(ds_ij, ds_ik, ds_jk) < 1e-5:
            continue
        r1, r2 = ds_ik / ds_ij, ds_jk / ds_ij
        src3 = pts[[i, j, k]]
        for a, b, c in itertools.permutations(range(n_dst), 3):
            dd_ab, dd_ac, dd_bc = D_dst[a, b], D_dst[a, c], D_dst[b, c]
            if min(dd_ab, dd_ac, dd_bc) < 1e-5:
                continue
            if abs(dd_ac / dd_ab - r1) > ratio_tol or abs(dd_bc / dd_ab - r2) > ratio_tol:
                continue
            s, R, t_vec = align.umeyama(src3, dst_all[[a, b, c]])
            if check_cam_up and float(np.median(align.apply_sim(cams, s, R, t_vec)[:, 2])) <= z_med_dst + 0.05:
                continue
            pred = align.apply_sim(pts, s, R, t_vec)
            dist_m = np.linalg.norm(pred[:, None, :] - dst_all[None, :, :], axis=2)
            pairs, used_s, used_d = [], set(), set()
            for flat in np.argsort(dist_m, axis=None):
                si, di = divmod(int(flat), n_dst)
                if dist_m[si, di] > tol_m:
                    break
                if si in used_s or di in used_d:
                    continue
                used_s.add(si)
                used_d.add(di)
                pairs.append((si, di))
            if len(pairs) < 3:
                continue
            s_idx = [p[0] for p in pairs]
            d_idx = [p[1] for p in pairs]
            s2, R2, t2 = align.umeyama(pts[s_idx], dst_all[d_idx])
            if check_cam_up and float(np.median(align.apply_sim(cams, s2, R2, t2)[:, 2])) <= z_med_dst + 0.05:
                continue
            res = np.linalg.norm(align.apply_sim(pts[s_idx], s2, R2, t2) - dst_all[d_idx], axis=1)
            rmse_mm = float(np.sqrt((res ** 2).mean()) * 1000.0)
            score = (len(pairs), sum(wts[si] for si in s_idx), -rmse_mm)
            if best is None or score > best[0]:
                best = (score, pairs)
    if best is None:
        return {}, {}
    mk, vw = {}, {}
    for si, di in best[1]:
        mid = csv_ids[di]
        mk[mid] = pts[si]
        vw[mid] = int(wts[si])
    return mk, vw


def marker_centres_fullres(files, world_pts, conf, in_hw, dict_name="DICT_4X4_50", layout_markers=None, cameras=None):
    """3D marker centres: full-res sub-pixel detection, bilinear sample of the point map, median over views."""
    from scipy.ndimage import map_coordinates
    S, H, W, _ = world_pts.shape
    if dict_name == "METASHAPE_CIRCULAR":
        if not layout_markers:
            return {}, {}
        obs_pts = []
        for k, f in enumerate(files):
            img = read_bgr(f)
            if img is None:
                continue
            H0, W0 = img.shape[:2]
            for (x, y) in detect_circular_blobs(img):
                u, v = vggt_input_xy(x, y, W0, H0, in_hw, (H, W))
                if not (0 <= u <= W - 1 and 0 <= v <= H - 1):
                    continue
                p = np.array([map_coordinates(world_pts[k, :, :, c], [[v], [u]], order=1)[0] for c in range(3)])
                if np.isfinite(p).all():
                    obs_pts.append((k, p))
        if len(obs_pts) < 3:
            return {}, {}
        valid_wp = world_pts[np.isfinite(world_pts).all(-1)]
        span = float(np.linalg.norm(np.percentile(valid_wp, 95, axis=0) - np.percentile(valid_wp, 5, axis=0)))
        rad = max(span * 0.035, 1e-4)
        clusters = []
        for k, p in obs_pts:
            placed = False
            for cl in clusters:
                if k not in cl[2] and np.linalg.norm(p - cl[0]) < rad:
                    cl[1].append(p)
                    cl[2].add(k)
                    cl[0] = np.median(cl[1], axis=0)
                    placed = True
                    break
            if not placed:
                clusters.append([p.copy(), [p], {k}])
        cam_c = [c["pos"] for c in (cameras or [])]
        return _match_pointmap_targets(clusters, layout_markers, cam_c)

    acc, nobs = {}, {}
    for k, f in enumerate(files):
        found, (W0, H0) = detect_markers_fullres(f, dict_name)
        for mid, (x, y) in found.items():
            u, v = vggt_input_xy(x, y, W0, H0, in_hw, (H, W))
            if not (0 <= u <= W - 1 and 0 <= v <= H - 1):
                continue
            p = np.array([map_coordinates(world_pts[k, :, :, c], [[v], [u]], order=1)[0] for c in range(3)])
            if np.isfinite(p).all():
                acc.setdefault(mid, []).append(p)
    return {m: np.median(np.stack(v), axis=0) for m, v in acc.items()}, {m: len(v) for m, v in acc.items()}


def _match_pointmap_targets(clusters, layout, cameras):
    """Prefer repeat detections and a tight fit over a popular false triplet."""
    span = np.ptp(np.asarray(list(layout.values())), axis=0).max()
    tolerance = min(.028, .025 * span)

    def fit(candidates):
        return match_unlabeled_targets(
            [cl[0] for cl in candidates], layout, weights=[len(cl[2]) for cl in candidates],
            cam_centers=cameras, tol_m=tolerance, ratio_tol=.08,
        )

    repeated = [cl for cl in clusters if len(cl[2]) >= 2]
    markers, counts = fit(repeated)
    # A three-point match on a reflective rail can have the wrong scale.
    # A wider search may use single-view targets only if the layout supplies
    # a fourth constraint and at least two targets have multi-view support.
    if len(markers) < 4 and len(repeated) < len(clusters):
        extra, votes = fit(clusters)
        if len(extra) >= 4 and sum(n >= 2 for n in votes.values()) >= 2:
            return extra, votes
    return markers, counts


def _pointmap_labels(segmenter, rgb, keep):
    labels = []
    for view, mask in zip(rgb, keep):
        prediction = np.asarray(segmenter(view))
        if prediction.shape != mask.shape or prediction.dtype != np.uint8 or np.any(prediction > 4):
            raise ValueError("segmenter must return one uint8 class ID (0–4) per pixel")
        labels.append(prediction[mask])
    return {"visual_labels": np.concatenate(labels),
            "visual_views": np.repeat(np.arange(len(rgb), dtype=np.int32), keep.sum(axis=(1, 2)))}


def reconstruct_vggt(folder, max_images=12, conf_pct=0, dict_name="DICT_4X4_50", device=None, max_width=518,
                     segmenter=None, layout_markers=None, return_views=False):
    """Optionally retain organized per-view points and their source files for texturing."""
    import torch
    try:
        from vggt.models.vggt import VGGT
    except ImportError as e:
        raise RuntimeError("VGGT not installed. See README: pip install -e ./vggt (git clone facebookresearch/vggt)") from e
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    files = list_images(folder)
    if len(files) < 3 or max_images < 3:
        raise ValueError(f"{folder}: VGGT needs >=3 JPEG/PNG images. Convert HEIC/HEIF to JPEG first.")
    if len(files) > max_images:
        files = [files[i] for i in np.linspace(0, len(files) - 1, max_images).astype(int)]
    batch, valid, thumbs = _vggt_batch(files)
    in_hw = batch.shape[1:3]
    out_hw = _vggt_output_hw(in_hw, max_width, len(files), device == "cuda")
    imgs = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    if out_hw != in_hw:
        import torch.nn.functional as F
        imgs = F.interpolate(imgs, size=out_hw, mode="bilinear", align_corners=False)
        # Reject pixels that contain even part of the white padding after resampling.
        valid = F.interpolate(torch.from_numpy(valid[:, None]).float(), size=out_hw,
                              mode="bilinear", align_corners=False)[:, 0].numpy() > 0.999
    model = _get_model(VGGT, device)
    imgs = imgs.to(device)
    t0 = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    with torch.no_grad():
        ctx = torch.autocast("cuda", dtype=dtype) if device == "cuda" else torch.autocast("cpu", enabled=False)
        with ctx:
            pred = model(imgs)
    wp = pred["world_points"].float().squeeze(0).cpu().numpy()    # (S,H,W,3)
    conf = pred["world_points_conf"].float().squeeze(0).cpu().numpy()
    S, H, W, _ = wp.shape
    rgb = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    cameras = []
    try:
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        extri, _ = pose_encoding_to_extri_intri(pred["pose_enc"].float(), (H, W))
        extri_np = extri.squeeze(0).cpu().numpy()
        cameras = cameras_from_extri(extri_np, [os.path.basename(f) for f in files], thumbs)
    except Exception:
        cameras = []
    infer_sec = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    valid &= np.isfinite(wp).all(-1) & np.isfinite(conf)
    if not valid.any():
        raise RuntimeError("VGGT produced no valid points on the photos")
    wp[~valid] = np.nan
    markers, marker_views = marker_centres_fullres(files, wp, conf, in_hw, dict_name,
                                                   layout_markers=layout_markers, cameras=cameras)
    thr = np.percentile(conf[valid], conf_pct)
    m = valid & (conf >= thr)
    del model, pred
    if device == "cuda":
        torch.cuda.empty_cache()
    out = {"points": wp[m], "colors": rgb[m], "conf": conf[m], "markers": markers,
           "marker_views": marker_views, "n_images": S, "cameras": cameras,
           "backend": "vggt", "infer_sec": round(float(infer_sec), 2), "peak_gb": round(float(peak_gb), 2)}
    if return_views:
        out["views"] = {"xyz": wp, "conf": conf, "valid": m, "files": files, "in_hw": in_hw}
    if segmenter is not None:
        # Use the exact RGB grid that was padded/resized for the point map.
        out.update(_pointmap_labels(segmenter, rgb, m))
    return out


def unproject(depth, E, K):
    """depth (S,H,W), E (S,3,4) or (S,4,4) world->camera (OpenCV), K (S,3,3) -> world points (S,H,W,3)."""
    S, H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    pix = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3).astype(np.float64)
    out = np.empty((S, H, W, 3), np.float32)
    for s in range(S):
        cam = (np.linalg.inv(K[s]) @ pix.T).T * depth[s].reshape(-1, 1)
        R, t = E[s][:3, :3], E[s][:3, 3]
        out[s] = ((cam - t) @ R).reshape(H, W, 3)          # X_w = R^T (X_c - t)
    return out


def omega_checkpoint(name="vggt_omega_1b_512.pt"):
    """Local path via env VGGT_OMEGA_CKPT, else the gated Hugging Face repo (needs `huggingface-cli login`)."""
    p = os.environ.get("VGGT_OMEGA_CKPT")
    if p and os.path.isfile(p):
        return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download("facebook/VGGT-Omega", name)


def reconstruct_omega(folder, max_images=12, conf_pct=0, dict_name="DICT_4X4_50", device="cuda", resolution=512,
                      segmenter=None):
    """VGGT-Omega (facebookresearch/vggt-omega). Checked by reading the source (vggt_omega/utils/pose_enc.py,
    models/vggt_omega.py, models/heads/dense_head.py), NOT yet run on the real weights:
      - extrinsics are camera-from-world, OpenCV convention, 3x4 [R|t]  -> matches unproject()
      - depth (1,S,H,W,1) and depth_conf (1,S,H,W) are fp32; depth = exp(logits), conf = 1 + exp(logits)
      - patch size 16, so image_resolution must be divisible by 16 (default 512 -> ~624x416 for 3:2 photos)
    Whether `depth` is z-depth (not ray length) is not stated in the source; a wrong choice would show up as a large
    marker-alignment RMSE in the pipeline output."""
    import torch
    try:
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera
    except ImportError as e:
        raise RuntimeError("vggt_omega not installed: clone facebookresearch/vggt-omega and `pip install --no-deps -e .`") from e
    files = list_images(folder)
    if len(files) < 3:
        raise ValueError(f"{folder}: need >=3 images")
    if len(files) > max_images:
        files = [files[i] for i in np.linspace(0, len(files) - 1, max_images).astype(int)]
    if "omega" not in _MODEL:
        m = VGGTOmega()
        m.load_state_dict(torch.load(omega_checkpoint(), map_location="cpu"))
        _MODEL["omega"] = m.eval().to(device)
    model = _MODEL["omega"]
    imgs = load_and_preprocess_images(files, image_resolution=resolution).to(device)
    with torch.inference_mode():
        pred = model(imgs)
        E, K = encoding_to_camera(pred["pose_enc"], pred["images"].shape[-2:])
    depth = pred["depth"].float().squeeze(0).squeeze(-1).cpu().numpy()          # (S,H,W)
    conf = pred["depth_conf"].float().squeeze(0).cpu().numpy()
    E = E.float().squeeze(0).cpu().numpy(); K = K.float().squeeze(0).cpu().numpy()
    rgb = (pred["images"].float().squeeze(0).permute(0, 2, 3, 1).cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
    wp = unproject(depth, E, K)
    bgr = [cv2.cvtColor(x, cv2.COLOR_RGB2BGR) for x in rgb]
    markers = marker_centres_from_pointmaps(bgr, wp, conf, dict_name)
    m = (conf >= np.percentile(conf, conf_pct)) & np.isfinite(wp).all(-1)
    out = {"points": wp[m], "colors": rgb[m], "markers": markers, "n_images": len(files)}
    del pred
    torch.cuda.empty_cache()
    if segmenter is not None:
        out.update(_pointmap_labels(segmenter, rgb, m))
    return out


_MODEL = {}


def _get_model(cls, device):
    import torch
    if "m" not in _MODEL:
        try:
            m = cls.from_pretrained("facebook/VGGT-1B", local_files_only=True).eval()
        except Exception:
            m = cls.from_pretrained("facebook/VGGT-1B").eval()
        if device == "cuda":
            # Measured on RTX 4060 8 GB: fp32 weights + autocast hung even on 2 images; bf16 aggregator (most of the
            # parameters, heads stay fp32 because they force fp32 inputs) ran 2 images in 1.4 s and peaked at 3.9 GB.
            m.aggregator.to(torch.bfloat16)
        _MODEL["m"] = m.to(device)
    return _MODEL["m"]


def reconstruct(folder, backend="vggt", **kw):
    if backend == "omega":
        return reconstruct_omega(folder, **kw)
    if backend == "vggt":
        return reconstruct_vggt(folder, **kw)
    if backend == "colmap":
        from .recon_colmap import reconstruct_colmap
        return reconstruct_colmap(folder, **kw)
    raise ValueError(f"unknown backend {backend}")
