"""DEM differencing, noise-aware thresholding, erosion/deposition regions, gullies, collapses, zone stats."""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize, remove_small_objects, binary_opening, disk


def robust_noise(diff):
    v = diff[~np.isnan(diff)]
    if len(v) == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def compare(dem0, dem1, cfg, *, remove_global_offset=True, stable_mask=None):
    cell = cfg["cell"]
    diff = dem1 - dem0                       # negative = surface lowered (erosion)
    valid = np.isfinite(diff)
    offset_m, offset_src = 0.0, "none"
    st = None
    if stable_mask is not None:
        st = np.asarray(stable_mask, dtype=bool) & valid
    if remove_global_offset and valid.any():
        if st is not None and st.sum() >= 50:
            # Prefer stable-zone median so widespread sheet erosion is never subtracted away as global offset
            offset_m = float(np.median(diff[st]))
            offset_src = "stable_zone"
        else:
            offset_m = float(np.nanmedian(diff))
            offset_src = "global_median"
        diff = diff - offset_m
    sigma = robust_noise(diff[st]) if (st is not None and st.sum() >= 50) else robust_noise(diff)
    thr = max(cfg["k_sigma"] * sigma, cfg["min_thr"])
    d = np.where(valid, diff, 0.0)
    min_px = max(int(cfg["min_region_area"] / cell ** 2), 3)
    ero = remove_small_objects(binary_opening(d < -thr, disk(1)) & valid, min_px)
    dep = remove_small_objects(binary_opening(d > thr, disk(1)) & valid, min_px)
    a = cell ** 2
    # Spatially correlated DoD volume uncertainty (1-sigma, Litres): DEM smoothing correlates ~2.5-cell radius patches
    corr_cells = np.pi * 2.5 ** 2
    n_ero, n_dep = int(ero.sum()), int(dep.sum())
    ero_unc_L = float(sigma * a * 1000.0 * np.sqrt(n_ero * corr_cells)) if n_ero else 0.0
    dep_unc_L = float(sigma * a * 1000.0 * np.sqrt(n_dep * corr_cells)) if n_dep else 0.0
    net_unc_L = float(np.hypot(ero_unc_L, dep_unc_L))
    out = {
        "diff": diff, "valid": valid, "ero": ero, "dep": dep,
        "common_coverage_pct": float(100 * valid.mean()) if valid.size else 0.0,
        "noise_mm": sigma * 1000, "thr_mm": thr * 1000,
        "offset_mm": offset_m * 1000, "offset_source": offset_src,
        "erosion_vol_L": float(-d[ero].sum() * a * 1000),
        "erosion_vol_unc_L": ero_unc_L,
        "deposition_vol_L": float(d[dep].sum() * a * 1000),
        "deposition_vol_unc_L": dep_unc_L,
        "erosion_area_m2": float(n_ero * a),
        "deposition_area_m2": float(n_dep * a),
        "max_depth_mm": float(-d[ero].min() * 1000) if ero.any() else 0.0,
        "mean_depth_mm": float(-d[ero].mean() * 1000) if ero.any() else 0.0,
        "valid_area_m2": float(valid.sum() * a),
    }
    out["net_loss_L"] = out["erosion_vol_L"] - out["deposition_vol_L"]
    out["net_loss_unc_L"] = net_unc_L
    # deformation rate field (smoothed), per interval, caller divides by dt
    out["defo_mm"] = ndi.gaussian_filter(np.where(valid, diff, 0.0), 2) * 1000
    out["gullies"], out["collapses"], out["gully_mask"], out["collapse_mask"] = detect_features(d, ero, cfg, thr, valid)
    return out


def detect_features(d, ero, cfg, thr, valid=None):
    """Returns (gullies, collapses, gully_mask, collapse_mask). thr = detection threshold (m) of this comparison.

    `valid` is the DEM coverage mask. When cfg["collapse_edge_margin"] > 0 a region is only called a collapse
    if every one of its cells is at least that far from an invalid cell - a plot frame or a gap in coverage
    produces deep, compact, entirely fictitious "collapses" along the border, and this is the cheap fix.
    """
    cell = cfg["cell"]
    gullies, collapses = [], []
    gmask, cmask = np.zeros_like(ero), np.zeros_like(ero)
    edge_margin = float(cfg.get("collapse_edge_margin", 0.0) or 0.0)
    contrast_floor = float(cfg.get("collapse_min_contrast", 0.0) or 0.0)
    ring_k = float(cfg.get("collapse_ring_k", 0.0) or 0.0)
    ring_m = float(cfg.get("collapse_ring_width", 0.03) or 0.03)
    border_dist = None
    if edge_margin > 0 and valid is not None:
        border_dist = ndi.distance_transform_edt(valid)          # cells -> distance to nearest invalid cell
        rim = np.zeros_like(valid)
        rim[0, :] = rim[-1, :] = rim[:, 0] = rim[:, -1] = True   # the ROI border is usually fully valid, so
        border_dist = np.minimum(border_dist, ndi.distance_transform_edt(~rim))   # count it as an edge too
    lab = label(ero, connectivity=2)
    for r in regionprops(lab):
        m = lab == r.label
        area = r.area * cell ** 2
        sk = skeletonize(m)
        length = float(sk.sum() * cell * 1.1)
        if length <= 0:
            continue
        dist = ndi.distance_transform_edt(m)
        width = float(2 * dist[sk].mean() * cell)
        depth = -d[m]
        cy, cx = r.centroid
        rec = {"id": int(r.label), "area_m2": float(area), "length_m": length, "width_m": width,
               "mean_depth_mm": float(depth.mean() * 1000), "max_depth_mm": float(depth.max() * 1000),
               "volume_L": float(depth.sum() * cell ** 2 * 1000),
               "centroid_m": [float(cx * cell), float(cy * cell)]}
        aspect = length / max(width, cell)
        if length >= cfg["gully_min_len"] and aspect >= cfg["gully_min_aspect"]:
            gullies.append(rec); gmask |= m
        elif depth.max() >= max(cfg["collapse_min_depth"], cfg["collapse_k"] * thr) and aspect < cfg["gully_min_aspect"]:
            if border_dist is not None and float(border_dist[m].min()) * cell < edge_margin:
                continue                                   # hugs the plot frame / a coverage gap
            if contrast_floor > 0 or ring_k > 0:
                # a real collapse is a local depression: distinctly deeper than a quiet ring around it.
                # rough ground next to a frame is deep and compact too, but its ring is just as rough.
                pad = max(2, int(round(ring_m / cell)))
                ring = ndi.binary_dilation(m, iterations=pad) & ~m
                if valid is not None:
                    ring &= valid
                if ring.sum() < 20:
                    continue
                bg = float(np.median(d[ring]))
                bg_noise = 1.4826 * float(np.median(np.abs(d[ring] - bg)))
                contrast = bg - float(d[m].mean())
                if contrast < max(contrast_floor, ring_k * bg_noise):
                    continue
            collapses.append(rec); cmask |= m
    gullies.sort(key=lambda g: -g["volume_L"])
    collapses.sort(key=lambda g: -g["volume_L"])
    return gullies, collapses, gmask, cmask


def zone_stats(cmp, cfg, roi):
    """Protection-measure evaluation: per-zone erosion, reduction vs control zone(s)."""
    zones = cfg.get("zones") or []
    if not zones:
        return []
    ny, nx = cmp["diff"].shape
    res = []
    for z in zones:
        fx0, fx1, fy0, fy1 = z["box"]
        sl = (slice(int(fy0 * ny), int(fy1 * ny)), slice(int(fx0 * nx), int(fx1 * nx)))
        m = np.zeros_like(cmp["ero"])
        m[sl] = True
        e = cmp["ero"] & m
        area = max(float(m.sum() * cfg["cell"] ** 2), 1e-9)
        vol = float(-cmp["diff"][e].sum() * cfg["cell"] ** 2 * 1000)
        res.append({"name": z["name"], "control": bool(z.get("control", False)), "area_m2": area,
                    "erosion_vol_L": vol, "erosion_L_per_m2": vol / area,
                    "eroded_fraction": float(e.sum() / max(m.sum(), 1))})
    ctrl = [r for r in res if r["control"]]
    if ctrl:
        base = np.mean([r["erosion_L_per_m2"] for r in ctrl])
        for r in res:
            r["reduction_vs_control_pct"] = None if r["control"] or base <= 0 else \
                float(100 * (1 - r["erosion_L_per_m2"] / base))
    return res


def assess_confidence(cmp, align0, align1, reg1, cfg):
    """Can this interval's 'no change' be believed? Uses evidence independent of the DoD itself.
    The stable-zone noise is NOT used as proof of precision: a reconstruction that over-smooths the surface also has
    tiny stable-zone noise (measured: 0.25 mm noise while a 12 mm collapse was missed entirely).
    Marker-alignment RMSE is a fitted residual used to set a conservative reporting floor."""
    warn = []
    rm = max(a.get("rmse_mm", 0.0) for a in (align0, align1))
    floor = max(cmp["thr_mm"], rm)
    if rm > cmp["thr_mm"] * cfg.get("trust_rmse_ratio", 1.0):
        warn.append(f"marker alignment error {rm:.1f} mm exceeds the detection threshold {cmp['thr_mm']:.1f} mm: "
                    f"changes below ~{floor:.0f} mm cannot be trusted and 'no change' is not a valid conclusion")
    n = min(align0.get("n_markers", 0), align1.get("n_markers", 0))
    if n < 4:
        warn.append(f"only {n} markers used for scale/alignment (need >= 4 for a redundant fit)")
    if any(a.get("repeated_markers", 3) < 3 for a in (align0, align1)):
        warn.append("Fewer than three circular targets were seen in multiple views. "
                    "Use the model for preview and verify the measurement independently.")
    cov = cmp["common_coverage_pct"]
    if cov < 70:
        warn.append(f"DEM overlap only {cov:.0f}% of the analysis grid (holes, occlusion or too few photos)")
    if reg1 and reg1.get("skipped"):
        warn.append("stable-zone registration skipped: " + reg1["skipped"])
    return {"level": "LOW" if warn else "OK", "warnings": warn, "trusted_floor_mm": float(floor)}


def risk_level(cmp, dt_h):
    """Transparent rule-based triage (not a failure predictor)."""
    score, why = 0, []
    frac = cmp["erosion_area_m2"] / max(cmp["valid_area_m2"], 1e-9)
    if cmp["max_depth_mm"] > 20: score += 2; why.append(f"max incision {cmp['max_depth_mm']:.0f} mm")
    elif cmp["max_depth_mm"] > 10: score += 1; why.append(f"max incision {cmp['max_depth_mm']:.0f} mm")
    if frac > 0.25: score += 2; why.append(f"{frac*100:.0f}% of slope eroded")
    elif frac > 0.10: score += 1; why.append(f"{frac*100:.0f}% of slope eroded")
    if cmp["collapses"]: score += 2; why.append(f"{len(cmp['collapses'])} local collapse(s)")
    if len(cmp["gullies"]) >= 3: score += 1; why.append(f"{len(cmp['gullies'])} gullies")
    level = "HIGH" if score >= 4 else "MEDIUM" if score >= 2 else "LOW"
    return level, why
