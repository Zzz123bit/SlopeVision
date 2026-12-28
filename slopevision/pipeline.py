"""End-to-end: epochs (point clouds + markers) -> aligned DEMs -> change maps -> metrics -> report."""
import json, os
import numpy as np
from . import align, dem, change, viz, register, semantic, visual_semantic
from .config import make_config


def prepare_epoch(ep, cfg, baseline_board=None):
    """ep: {name, time_h, points, markers, colors?, conf?, cameras?}. Returns epoch dict with 'board' points."""
    P, info, (s, R, t) = align.align_to_board(ep["points"], ep["markers"], cfg["markers"], return_xform=True)
    if ep.get("backend") == "vggt" and cfg.get("marker_dict") == "METASHAPE_CIRCULAR":
        votes = ep.get("marker_views", {})
        info["repeated_markers"] = sum(votes.get(k, 0) >= 2 for k in ep["markers"] if str(k) in cfg["markers"])
    cams = align.transform_cameras(ep.get("cameras"), s, R, t)
    col = ep.get("colors")
    conf = ep.get("conf")
    keep = dem.board_mask(P, cfg)                          # keep colours & conf aligned with the cropped cloud
    Pc = P[keep]
    colc = np.asarray(col)[keep] if col is not None and len(col) == len(P) else None
    confc = np.asarray(conf)[keep] if conf is not None and len(conf) == len(P) else None
    if baseline_board is not None and cfg["icp_refine"]:
        Pc2, icp, (R_icp, t_icp) = align.icp_trimmed(Pc, baseline_board, return_xform=True)
        if icp["icp_shift_mm"] < 20:           # refuse suspicious large ICP jumps
            Pc, info = Pc2, {**info, **icp}
            cams = align.transform_cameras(cams, 1.0, R_icp, t_icp)
        else:
            info["icp_skipped"] = f"shift {icp['icp_shift_mm']:.0f} mm"
    prepared = {"name": ep["name"], "time_h": ep.get("time_h"), "board": Pc, "align": info, "colors": colc,
                "conf": confc, "cameras": cams, "backend": ep.get("backend"),
                "infer_sec": ep.get("infer_sec"), "peak_gb": ep.get("peak_gb")}
    if ep.get("views"):
        prepared.update(views=ep["views"], view_keep=keep)
    if "visual_labels" in ep or "visual_views" in ep:
        labels, views = np.asarray(ep.get("visual_labels")), np.asarray(ep.get("visual_views"))
        if (labels.shape != (len(P),) or views.shape != (len(P),) or labels.dtype != np.uint8
                or not np.issubdtype(views.dtype, np.integer) or np.any(views < 0)
                or not np.isin(labels, list(visual_semantic.CLASSES)).all()):
            raise ValueError(f"{ep['name']}: each point must have a valid visual class ID and camera view ID")
        prepared.update(visual_labels=labels[keep], visual_views=views[keep])
    return prepared


def run(epochs, user_cfg=None, out_dir="workspace/run", progress=None):
    """Returns a JSON-serialisable results dict; writes figures/report/point clouds into out_dir."""
    cfg = make_config(user_cfg)
    os.makedirs(out_dir, exist_ok=True)
    say = progress or (lambda *_: None)
    if len(epochs) < 2:
        raise ValueError("need at least 2 epochs (baseline + 1 later)")
    epochs = sorted(epochs, key=lambda e: (e.get("time_h") is None, e.get("time_h") or 0))
    say("aligning epoch 0 (baseline)")
    prep = [prepare_epoch(epochs[0], cfg)]
    for i, ep in enumerate(epochs[1:], 1):
        say(f"aligning epoch {i}")
        prep.append(prepare_epoch(ep, cfg, baseline_board=prep[0]["board"]))
    frame, roi = dem.setup_frame(prep[0]["board"], cfg)
    cfg["roi_final"] = roi
    dems, visual_grids = [], []
    for p in prep:
        say(f"building DEM {p['name']}")
        points = dem.to_slope(p["board"], frame)
        elevation = dem.rasterize(points, roi, cfg["cell"], cfg["min_pts"], cfg["z_gate"], cfg.get("dem_stat", "median"))
        dems.append(elevation)
        visual = None
        if "visual_labels" in p:
            say(f"projecting SlopeWatch labels {p['name']}")
            visual = visual_semantic.rasterize(points, p["visual_labels"], p["visual_views"], elevation, roi, cfg)
        visual_grids.append(visual)
    # stage 2 registration: stable-zone constrained, non-rigid drift correction against the baseline DEM
    regs = [None]
    for i in range(1, len(dems)):
        say(f"stable-zone registration epoch {i}")
        dems[i], rinfo = register.refine(dems[0], dems[i], cfg, roi)
        regs.append(rinfo)
    arrays = {"dems": np.stack(dems), "origin": frame["origin"], "R": frame["R"], "roi": np.array(roi), "cell": cfg["cell"]}
    if any(grid is not None for grid in visual_grids):
        missing = np.full(dems[0].shape, visual_semantic.UNKNOWN, dtype=np.uint8)
        arrays["visual_labels"] = np.stack([missing if grid is None else grid for grid in visual_grids])
    np.savez_compressed(os.path.join(out_dir, "dems.npz"), **arrays)
    results = {"config": {k: v for k, v in cfg.items() if k != "markers"}, "roi_m": roi, "epochs": [], "intervals": []}
    cmps = []
    for i, p in enumerate(prep):
        reg = {k: v for k, v in (regs[i] or {}).items() if k != "stable_mask"}
        results["epochs"].append({"name": p["name"], "time_h": p["time_h"], "align": p["align"], "registration": reg,
                                  "dem_coverage_pct": float(100 * (~np.isnan(dems[i])).mean())})
    for i in range(1, len(prep)):
        say(f"change detection {prep[0]['name']} -> {prep[i]['name']}")
        reg_i = regs[i] or {}
        st_mask = reg_i.get("stable_mask") if not reg_i.get("skipped") else None
        c = change.compare(dems[0], dems[i], cfg,
                           remove_global_offset=bool(cfg.get("remove_global_offset", True)),
                           stable_mask=st_mask)
        c["zones"] = change.zone_stats(c, cfg, roi)
        c["labels"] = semantic.build_labels(c, cfg)
        c["fusion"] = semantic.fuse(c, c["labels"], cfg)
        if visual_grids[i] is not None:
            c["visual_labels"] = np.where(c["valid"], visual_grids[i], np.uint8(visual_semantic.UNKNOWN))
            c["visual_segmentation"] = visual_semantic.summarize(c, c["visual_labels"], cfg["cell"])
        c["stable_mask"] = reg_i.get("stable_mask")
        dt = (prep[i]["time_h"] - prep[0]["time_h"]) if prep[i]["time_h"] is not None and prep[0]["time_h"] is not None else None
        c["risk"], c["risk_reasons"] = change.risk_level(c, dt)
        c["confidence"] = change.assess_confidence(c, prep[0]["align"], prep[i]["align"], regs[i], cfg)
        if c["confidence"]["level"] == "LOW" and c["risk"] == "LOW":
            c["risk"] = "UNRELIABLE"          # never report an all-clear we cannot stand behind
            c["risk_reasons"] = ["measurement not trustworthy, see warnings"] + c["risk_reasons"]
        cmps.append(c)
        results["intervals"].append(summarise(c, prep[0]["name"], prep[i]["name"], dt))
    # consecutive-interval deformation rates
    rates = []
    for i in range(1, len(prep)):
        reg_i = regs[i] or {}
        st_mask = reg_i.get("stable_mask") if not reg_i.get("skipped") else None
        c = change.compare(dems[i - 1], dems[i], cfg,
                           remove_global_offset=bool(cfg.get("remove_global_offset", True)),
                           stable_mask=st_mask if i == 1 else None)
        dt = None
        if prep[i]["time_h"] is not None and prep[i - 1]["time_h"] is not None:
            dt = prep[i]["time_h"] - prep[i - 1]["time_h"]
        rates.append((c, dt))
        results["intervals"][i - 1]["step"] = {
            "from": prep[i - 1]["name"], "to": prep[i]["name"], "dt_h": dt,
            "erosion_vol_L": c["erosion_vol_L"], "max_depth_mm": c["max_depth_mm"],
            "rate_L_per_h": (c["erosion_vol_L"] / dt) if dt else None,
            "max_defo_rate_mm_per_h": (float(np.nanmax(np.abs(c["defo_mm"])) / dt) if dt else None)}
    results["figures"] = viz.make_figures(dems, cmps, rates, prep, cfg, roi, out_dir, frame)
    save_clouds(prep, frame, out_dir)
    results["clouds"] = [f"cloud_{i}.ply" for i in range(len(prep))]
    results["report_html"] = viz.write_report(results, out_dir)
    from . import board, viewer3d
    results["board_html"] = board.write_board(dems, cmps, prep, cfg, results["figures"], out_dir, results=results)
    results["viewer3d_html"] = viewer3d.write_viewer3d(prep, dems, cmps, frame, roi, cfg, results, out_dir)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=_np)
    return results


def summarise(c, n0, n1, dt):
    keys = ["erosion_vol_L", "erosion_vol_unc_L", "deposition_vol_L", "deposition_vol_unc_L",
            "net_loss_L", "net_loss_unc_L", "erosion_area_m2", "deposition_area_m2",
            "max_depth_mm", "mean_depth_mm", "noise_mm", "thr_mm", "offset_mm", "offset_source",
            "valid_area_m2", "common_coverage_pct"]
    s = {"from": n0, "to": n1, "dt_h": dt, **{k: c[k] for k in keys}}
    s["gullies"], s["collapses"] = c["gullies"], c["collapses"]
    s["zones"], s["risk"], s["risk_reasons"] = c["zones"], c["risk"], c["risk_reasons"]
    s["fusion"], s["confidence"] = c["fusion"], c["confidence"]
    s["n_gullies"], s["n_collapses"] = len(c["gullies"]), len(c["collapses"])
    if "visual_segmentation" in c:
        s["visual_segmentation"] = c["visual_segmentation"]
    return s


def save_clouds(prep, frame, out_dir):
    import trimesh
    for i, p in enumerate(prep):
        Ps = dem.to_slope(p["board"], frame)
        step = max(1, len(Ps) // 150000)
        sub = Ps[::step]
        col = p.get("colors")
        if col is not None and len(col) == len(Ps):
            sub_col = np.asarray(col)[::step].astype(np.uint8)
            pc = trimesh.PointCloud(sub, colors=sub_col)   # photo-coloured: the cloud looks like the scene
        else:
            pc = trimesh.PointCloud(sub)                   # no colours available, viewer falls back to height
        pc.export(os.path.join(out_dir, f"cloud_{i}.ply"))


def _np(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
