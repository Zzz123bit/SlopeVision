"""End-to-end: epochs (point clouds + markers) -> aligned DEMs -> change maps -> metrics -> report."""
import json, os
import numpy as np
from . import align, dem, change, viz, register, semantic
from .config import make_config


def prepare_epoch(ep, cfg, baseline_board=None):
    """ep: {name, time_h, points, markers, colors?}. Returns epoch dict with 'board' points and align info."""
    P, info = align.align_to_board(ep["points"], ep["markers"], cfg["markers"])
    col = ep.get("colors")
    keep = dem.board_mask(P, cfg)                          # keep colours aligned with the cropped cloud
    Pc = P[keep]
    colc = np.asarray(col)[keep] if col is not None and len(col) == len(P) else None
    if baseline_board is not None and cfg["icp_refine"]:
        Pc2, icp = align.icp_trimmed(Pc, baseline_board)
        if icp["icp_shift_mm"] < 20:           # refuse suspicious large ICP jumps
            Pc, info = Pc2, {**info, **icp}
        else:
            info["icp_skipped"] = f"shift {icp['icp_shift_mm']:.0f} mm"
    return {"name": ep["name"], "time_h": ep.get("time_h"), "board": Pc, "align": info, "colors": colc}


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
    dems = []
    for p in prep:
        say(f"building DEM {p['name']}")
        dems.append(dem.rasterize(dem.to_slope(p["board"], frame), roi, cfg["cell"], cfg["min_pts"], cfg["z_gate"],
                                  cfg.get("dem_stat", "median")))
    # stage 2 registration: stable-zone constrained, non-rigid drift correction against the baseline DEM
    regs = [None]
    for i in range(1, len(dems)):
        say(f"stable-zone registration epoch {i}")
        dems[i], rinfo = register.refine(dems[0], dems[i], cfg, roi)
        regs.append(rinfo)
    np.savez_compressed(os.path.join(out_dir, "dems.npz"), dems=np.stack(dems), origin=frame["origin"], R=frame["R"],
                        roi=np.array(roi), cell=cfg["cell"])
    results = {"config": {k: v for k, v in cfg.items() if k != "markers"}, "roi_m": roi, "epochs": [], "intervals": []}
    cmps = []
    for i, p in enumerate(prep):
        reg = {k: v for k, v in (regs[i] or {}).items() if k != "stable_mask"}
        results["epochs"].append({"name": p["name"], "time_h": p["time_h"], "align": p["align"], "registration": reg,
                                  "dem_coverage_pct": float(100 * (~np.isnan(dems[i])).mean())})
    for i in range(1, len(prep)):
        say(f"change detection {prep[0]['name']} -> {prep[i]['name']}")
        c = change.compare(dems[0], dems[i], cfg)
        c["zones"] = change.zone_stats(c, cfg, roi)
        c["labels"] = semantic.build_labels(c, cfg)
        c["fusion"] = semantic.fuse(c, c["labels"], cfg)
        c["stable_mask"] = regs[i].get("stable_mask") if regs[i] else None
        dt = (prep[i]["time_h"] - prep[0]["time_h"]) if prep[i]["time_h"] is not None and prep[0]["time_h"] is not None else None
        c["risk"], c["risk_reasons"] = change.risk_level(c, dt)
        cov = [float(100 * (~np.isnan(d)).mean()) for d in (dems[0], dems[i])]
        c["confidence"] = change.assess_confidence(c, prep[0]["align"], prep[i]["align"], regs[i], cov[0], cov[1], cfg)
        if c["confidence"]["level"] == "LOW" and c["risk"] == "LOW":
            c["risk"] = "UNRELIABLE"          # never report an all-clear we cannot stand behind
            c["risk_reasons"] = ["measurement not trustworthy, see warnings"] + c["risk_reasons"]
        cmps.append(c)
        results["intervals"].append(summarise(c, prep[0]["name"], prep[i]["name"], dt))
    # consecutive-interval deformation rates
    rates = []
    for i in range(1, len(prep)):
        c = change.compare(dems[i - 1], dems[i], cfg)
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
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=_np)
    return results


def summarise(c, n0, n1, dt):
    keys = ["erosion_vol_L", "deposition_vol_L", "net_loss_L", "erosion_area_m2", "deposition_area_m2",
            "max_depth_mm", "mean_depth_mm", "noise_mm", "thr_mm", "valid_area_m2"]
    s = {"from": n0, "to": n1, "dt_h": dt, **{k: c[k] for k in keys}}
    s["gullies"], s["collapses"] = c["gullies"], c["collapses"]
    s["zones"], s["risk"], s["risk_reasons"] = c["zones"], c["risk"], c["risk_reasons"]
    s["fusion"], s["confidence"] = c["fusion"], c["confidence"]
    s["n_gullies"], s["n_collapses"] = len(c["gullies"]), len(c["collapses"])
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
