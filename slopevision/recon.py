"""Photos -> 3D point cloud (+ ArUco markers in the cloud's frame).

Backends:
  vggt  : feed-forward reconstruction (needs the `vggt` package + weights; ~8-16 images fit in 8 GB VRAM)
  colmap: pycolmap SfM+MVS fallback (higher accuracy, slower; only if installed)
  Any backend returns (points Nx3, colors Nx3 uint8, cameras dict). Marker 3D positions are obtained by
  detecting ArUco corners in each image and triangulating with the VGGT-predicted world points map.
"""
import base64, glob, os, time
import numpy as np
import cv2


def make_thumb_b64(src, max_wh=(144, 100), quality=74):
    """Return a tiny JPEG data URI for camera-strip previews in the WebGL2 3D viewer."""
    if isinstance(src, str):
        bgr = cv2.imread(src, cv2.IMREAD_COLOR)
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


def list_images(folder):
    fs = []
    for e in ("jpg", "jpeg", "png", "JPG", "JPEG", "PNG"):
        fs += glob.glob(os.path.join(folder, f"*.{e}"))
    return sorted(set(fs))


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
    EXIF rotation is ignored on purpose: PIL (used by VGGT's loader) ignores it too, so pixel grids match."""
    img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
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


def vggt_input_xy(x, y, W0, H0, in_hw, out_hw, target=518):
    """Original-photo pixel -> pixel in the tensor fed to the model (pixel-centre convention).
    VGGT 'crop' loader: resize to width 518 / height round(.../14)*14, centre-crop height if > 518;
    then (optionally) our own bilinear resize from in_hw to out_hw."""
    new_h = round(H0 * (target / W0) / 14) * 14
    x1 = (x + 0.5) * target / W0 - 0.5
    y1 = (y + 0.5) * new_h / H0 - 0.5
    if new_h > target:
        y1 -= (new_h - target) // 2
    x2 = (x1 + 0.5) * out_hw[1] / in_hw[1] - 0.5
    y2 = (y1 + 0.5) * out_hw[0] / in_hw[0] - 0.5
    return x2, y2


def marker_centres_fullres(files, world_pts, conf, in_hw, dict_name="DICT_4X4_50"):
    """3D marker centres: full-res sub-pixel detection, bilinear sample of the point map, median over views."""
    from scipy.ndimage import map_coordinates
    S, H, W, _ = world_pts.shape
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
                     segmenter=None):
    import torch
    try:
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
    except ImportError as e:
        raise RuntimeError("VGGT not installed. See README: pip install -e ./vggt (git clone facebookresearch/vggt)") from e
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    files = list_images(folder)
    if len(files) < 3:
        raise ValueError(f"{folder}: need >=3 images")
    if len(files) > max_images:
        files = [files[i] for i in np.linspace(0, len(files) - 1, max_images).astype(int)]
    model = _get_model(VGGT, device)
    imgs = load_and_preprocess_images(files).to(device)           # (S,3,H,W) in [0,1], H,W multiples of 14
    in_hw = tuple(imgs.shape[-2:])                                # size the loader produced (before our resize)
    if max_width and imgs.shape[-1] > max_width:
        # Measured on RTX 4060 8 GB: 8 images at 518 px wide filled all VRAM (13.5 s, and hangs beyond that);
        # 392 px wide: 8 images 1.8 s, 12 images 2.6 s, peak 4.6 GB.
        import torch.nn.functional as F
        w = int(max_width) // 14 * 14
        h = max(14, int(round(imgs.shape[-2] * w / imgs.shape[-1] / 14)) * 14)
        imgs = F.interpolate(imgs, size=(h, w), mode="bilinear", align_corners=False)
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
        thumbs = [make_thumb_b64(rgb[s]) for s in range(S)]
        cameras = cameras_from_extri(extri_np, [os.path.basename(f) for f in files], thumbs)
    except Exception:
        cameras = []
    infer_sec = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    markers, marker_views = marker_centres_fullres(files, wp, conf, in_hw, dict_name)
    thr = np.percentile(conf, conf_pct)
    m = (conf >= thr) & np.isfinite(wp).all(-1)
    del model, pred
    if device == "cuda":
        torch.cuda.empty_cache()
    out = {"points": wp[m], "colors": rgb[m], "conf": conf[m], "markers": markers,
           "marker_views": marker_views, "n_images": S, "cameras": cameras,
           "backend": "vggt", "infer_sec": round(float(infer_sec), 2), "peak_gb": round(float(peak_gb), 2)}
    if segmenter is not None:
        # Use the exact RGB grid that was cropped/resized for the point map.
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
