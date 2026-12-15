"""Job runner shared by the CLI and the REST API."""
import json, os, re, threading, time, traceback, uuid
import numpy as np
from . import pipeline, recon, synth

WORK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")
JOBS = {}
_LOCK = threading.Lock()          # one GPU job at a time


def load_layout(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def epochs_from_folder(root, backend="vggt", **kw):
    """root/<epoch>/*.jpg ; epoch folder name 'T0_0h', 'T1_0.5h' ... time parsed from `_<num>h`, else order."""
    subs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    eps = []
    for k, d in enumerate(subs):
        m = re.search(r"_(\d+(?:\.\d+)?)h$", d)
        if kw.get("log"):
            kw["log"](f"epoch {d}")
        r = recon.reconstruct(os.path.join(root, d), backend=backend, **kw)
        eps.append({"name": d, "time_h": float(m.group(1)) if m else float(k), **r})
    return eps


def epochs_from_npz(root):
    eps = []
    for f in sorted(os.listdir(root)):
        if f.endswith(".npz"):
            z = np.load(os.path.join(root, f), allow_pickle=True)
            m = re.search(r"_(\d+(?:\.\d+)?)h", f)
            eps.append({"name": f[:-4], "time_h": float(m.group(1)) if m else float(len(eps)),
                        "points": z["points"], "colors": z["colors"], "markers": z["markers"].item()})
    return eps


def epochs_from_source(root, backend, segmentation_model=None, **kw):
    if backend == "npz":
        if segmentation_model:
            raise ValueError("SlopeWatch segmentation needs source photos (vggt, colmap or omega)")
        return epochs_from_npz(root)
    if segmentation_model:
        from .visual_model import load_segmenter

        kw["segmenter"] = load_segmenter(segmentation_model)
    return epochs_from_folder(root, backend, **kw)


def new_job(kind):
    jid = time.strftime("%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    JOBS[jid] = {"id": jid, "kind": kind, "status": "queued", "log": [], "result": None, "error": None,
                 "out_dir": os.path.join(WORK, jid)}
    return JOBS[jid]


def start_job(job, fn):
    def run():
        with _LOCK:
            job["status"] = "running"
            try:
                job["result"] = fn(lambda m: job["log"].append(m))
                job["status"] = "done"
            except Exception as e:                       # surface to UI instead of dying silently
                job["status"] = "error"
                job["error"] = f"{type(e).__name__}: {e}"
                job["log"].append(traceback.format_exc())
    threading.Thread(target=run, daemon=True).start()


ZONES = [{"name": "bare (control)", "box": [0, 0.5, 0, 1], "control": True},
         {"name": "mulch/mesh", "box": [0.5, 1, 0, 1], "control": False}]


def synthetic_job(n_epochs=4, cell=0.005, max_stage=1.0, drift_mm=None, marker_noise_mm=0.0, register_mode=None,
                  kind="synthetic"):
    """Simulated slope with known ground truth. drift_mm: per-epoch smooth reconstruction warp (list, mm);
    marker_noise_mm: random error added to each marker's 3D position (simulates poor scale calibration)."""
    job = new_job(kind)

    def fn(say):
        stages = np.linspace(0, max_stage, n_epochs)
        rng = np.random.default_rng(7)
        eps = []
        for k, s in enumerate(stages):
            say(f"simulating epoch {k} (erosion stage {s:.2f})")
            e = synth.make_epoch(float(s), seed=10 + k, rotate=False)
            if drift_mm:
                e = synth.add_drift(e, amp=drift_mm[k] / 1000)
            if marker_noise_mm:
                e["markers"] = {i: v + rng.normal(0, marker_noise_mm / 1000, 3) for i, v in e["markers"].items()}
            e = synth.pose_randomize(e, seed=100 + k)           # arbitrary frame/scale, like a real reconstruction
            e.update(name=f"T{k}_{k*0.5:g}h", time_h=k * 0.5)
            eps.append(e)
        cfg = {"markers": synth.marker_layout(), "cell": cell, "zones": ZONES}
        if register_mode:
            cfg["register_mode"] = register_mode
        res = pipeline.run(eps, cfg, job["out_dir"], say)
        res["truth"] = [{"to": eps[k]["name"], "erosion_L": synth.true_erosion_litres(float(s))}
                        for k, s in enumerate(stages) if k > 0]
        return res
    start_job(job, fn)
    return job


# ---------------------------------------------------------------- demo examples shown on the web page
ROOT_DIR = os.path.dirname(WORK)
EX_PHOTOS = os.path.join(ROOT_DIR, "examples", "rendered_close")

EXAMPLES = [
    {"id": "standard", "kind": "synthetic", "title": "标准降雨冲刷过程",
     "desc": "4 个时相（0 / 0.5 / 1 / 1.5 h），冲刷逐步加剧，出现 3 条冲沟和 1 处局部坍塌。左半坡为裸土对照区，右半坡为覆盖防护区。",
     "shows": "4D 演化曲线、冲沟长宽、坍塌识别、防护减蚀效果", "eta": "约 15 秒，无需照片和 GPU",
     "params": {"n_epochs": 4}},
    {"id": "light", "kind": "synthetic", "title": "小雨轻微冲刷",
     "desc": "3 个时相，冲刷强度只有标准样例的 30%，变化浅、范围小。",
     "shows": "低风险判定、噪声阈值以下的变化不报告", "eta": "约 10 秒，无需照片和 GPU",
     "params": {"n_epochs": 3, "max_stage": 0.3}},
    {"id": "drift", "kind": "synthetic", "title": "重建漂移与稳定区配准",
     "desc": "每期重建叠加了不同的平滑变形（±8 mm），模拟低成本重建的系统误差，再用稳定区约束的非刚性配准修正。",
     "shows": "多时相配准：查看报告里的配准前后误差", "eta": "约 10 秒，无需照片和 GPU",
     "params": {"n_epochs": 3, "drift_mm": [0, 8, -6], "register_mode": "nonrigid"}},
    {"id": "unreliable", "kind": "synthetic", "title": "标定失败：测量不可信",
     "desc": "标志点位置被加入约 10 mm 的随机误差（如标志移动、量错坐标），冲刷本身很轻。",
     "shows": "可信度检查：系统不会给出“低风险”结论，而是提示测量不可信", "eta": "约 10 秒，无需照片和 GPU",
     "params": {"n_epochs": 2, "max_stage": 0.3, "marker_noise_mm": 10}},
    {"id": "photos_vggt", "kind": "photos", "title": "照片输入：VGGT 重建",
     "desc": "渲染的土箱照片（每期 6 张，相机 0.8 m），第二期出现 1 条冲沟、1 处 20 mm 深的坍塌和 1 处堆积。全流程从照片开始。",
     "shows": "从照片到报告的完整流程；VGGT 会把凹陷测浅（已知局限）", "eta": "约 1 分钟，需要 GPU",
     "root": EX_PHOTOS, "backend": "vggt", "kw": {"conf_pct": 0},
     "truth_note": "真值：整块土面冲刷 0.148 L，坍塌最深 20 mm"},
    {"id": "photos_colmap", "kind": "photos", "title": "照片输入：COLMAP + SGBM 重建",
     "desc": "同一组渲染照片，改用传统摄影测量：COLMAP 求相机位姿，改进型宽画幅立体校正 + SGBM 做稠密匹配。",
     "shows": "纯 CPU 全坡面覆盖，毫米级深度精度与完整冲沟/坍塌识别", "eta": "约 15 秒，仅用 CPU",
     "root": EX_PHOTOS, "backend": "colmap", "kw": {},
     "truth_note": "真值：整块土面冲刷 0.148 L，坍塌最深 20 mm"},
]


def _photo_list(root):
    out = {}
    if os.path.isdir(root):
        for d in sorted(os.listdir(root)):
            p = os.path.join(root, d)
            if os.path.isdir(p):
                out[d] = sorted(f for f in os.listdir(p) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    return out


def list_examples():
    res = []
    for ex in EXAMPLES:
        item = {k: ex[k] for k in ("id", "kind", "title", "desc", "shows", "eta")}
        item["truth_note"] = ex.get("truth_note")
        item["available"], item["why"] = True, None
        if ex["kind"] == "photos":
            photos = _photo_list(ex["root"])
            item["photos"] = {ep: fs[:3] for ep, fs in photos.items()}
            if len(photos) < 2 or not os.path.isfile(os.path.join(ex["root"], "layout.json")):
                item["available"], item["why"] = False, f"示例照片缺失：{ex['root']}"
            elif ex["backend"] == "vggt":
                try:
                    import torch
                    from vggt.models.vggt import VGGT  # noqa
                    if not torch.cuda.is_available():
                        item["available"], item["why"] = False, "没有可用的 GPU"
                except Exception:
                    item["available"], item["why"] = False, "VGGT 未安装"
            elif ex["backend"] == "colmap":
                try:
                    import pycolmap  # noqa
                except Exception:
                    item["available"], item["why"] = False, "pycolmap 未安装"
        res.append(item)
    return res


def example_photo_path(eid, epoch, name):
    ex = next((e for e in EXAMPLES if e["id"] == eid and e["kind"] == "photos"), None)
    if ex is None:
        return None
    p = os.path.abspath(os.path.join(ex["root"], epoch, name))
    return p if p.startswith(os.path.abspath(ex["root"]) + os.sep) and os.path.isfile(p) else None


def run_example(eid):
    ex = next((e for e in EXAMPLES if e["id"] == eid), None)
    if ex is None:
        raise KeyError(eid)
    if ex["kind"] == "synthetic":
        job = synthetic_job(kind=f"example:{eid}", **ex["params"])
    else:
        job = folder_job(ex["root"], os.path.join(ex["root"], "layout.json"), ex["backend"], kind=f"example:{eid}",
                         **ex["kw"])
    job["example"] = {"id": eid, "title": ex["title"], "truth_note": ex.get("truth_note")}
    return job


def folder_job(root, layout_path, backend="colmap", user_cfg=None, kind="folder", **kw):
    job = new_job(kind)

    def fn(say):
        layout = load_layout(layout_path)
        cfg = {"markers": layout["markers"], **layout.get("config", {}), **(user_cfg or {})}
        say(f"reconstructing epochs under {root} with {backend}")
        if backend == "colmap":
            kw["log"] = say
        eps = epochs_from_source(root, backend, cfg.get("segmentation_model"), **kw)
        return pipeline.run(eps, cfg, job["out_dir"], say)
    start_job(job, fn)
    return job


def flow_job(video_path, layout_path, fps=10.0, mm_per_px=1.0, photometric="znorm", fb_max_px=1.5, kind="flow"):
    """Run fixed-camera 2D displacement inversion as a tracked job and emit flow.json + flow.png."""
    from . import flow

    job = new_job(kind)

    def fn(say):
        os.makedirs(job["out_dir"], exist_ok=True)
        say(f"inverting fixed-camera sequence: {video_path} (photometric={photometric}, fb_max_px={fb_max_px})")
        res = flow.invert(video_path, layout_path, fps=fps, mm_per_px=mm_per_px,
                          photometric=photometric, fb_max_px=fb_max_px, progress=False)
        out_json = os.path.join(job["out_dir"], "flow.json")
        out_png = os.path.join(job["out_dir"], "flow.png")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"meta": res["meta"], "warning": res["warning"],
                       "frames": [{k: v for k, v in fr.items() if k != "U"} for fr in res["frames"]]},
                      f, ensure_ascii=False)
        if res["frames"]:
            flow.save_report(res, out_png)
        u95s = [fr["u95"] for fr in res["frames"]]
        rates = [fr["rate"] for fr in res["frames"]]
        valids = [fr.get("valid_ratio", 1.0) for fr in res["frames"]]
        say(f"done: {len(res['frames'])} frames, U95 peak {max(u95s, default=0.0):.2f} mm, valid min {min(valids, default=1.0)*100:.1f}%")
        return {"kind": "flow", "meta": res["meta"], "warning": res["warning"],
                "u95_peak_mm": max(u95s, default=0.0), "rate_peak_mm_s": max(rates, default=0.0),
                "valid_ratio_min": min(valids, default=1.0), "valid_ratio_mean": float(np.mean(valids)) if valids else 1.0,
                "flow_json": "flow.json", "report_png": "flow.png" if res["frames"] else None}
    start_job(job, fn)
    return job


def flow_demo_job(frames=60, fps=10.0, stress=True, photometric="znorm", fb_max_px=1.5):
    """One-click synthetic ground-truth optical-flow benchmark for the web console."""
    from bench import flow_demo as fd
    from . import flow

    job = new_job("flow_demo")

    def fn(say):
        os.makedirs(job["out_dir"], exist_ok=True)
        tag = "降雨压力 (润湿变暗+反光+斜拍+遮挡)" if stress else "常规手持抖动"
        say(f"rendering {frames} frames ({tag})")
        tex = fd.make_texture()
        gts = fd.gt_field(frames, fps)
        Hs = fd.jitter(frames, fps)
        seq = fd.render(tex, gts, Hs, fps, stress=stress)
        say(f"inverting optical flow (photometric={photometric}, fb_max_px={fb_max_px})")
        res = flow.invert(seq, {str(i): fd.MARKER_XY[i] for i in fd.MARKER_IDS},
                          fps=fps, mm_per_px=1.0, photometric=photometric, fb_max_px=fb_max_px, progress=False)
        x0, x1, y0, y1 = flow.board_bounds({int(i): v for i, v in fd.MARKER_XY.items()})
        true_u95 = []
        for gt in gts[:len(res["frames"])]:
            mag = np.hypot(gt[..., 0], gt[..., 1])[int(y0):int(y1), int(x0):int(x1)]
            m = int(0.04 * min(mag.shape))
            true_u95.append(float(np.percentile(mag[m:-m, m:-m], 95)))
        true_u95 = np.asarray(true_u95)
        rec_u95 = np.array([fr["u95"] for fr in res["frames"]])
        rmse = float(np.sqrt(np.mean((rec_u95 - true_u95) ** 2))) if len(rec_u95) else 0.0
        out_png = os.path.join(job["out_dir"], "flow.png")
        if res["frames"]:
            flow.save_report(res, out_png, title=f"固定机位反演 ({tag} · {photometric})")
        rates = [fr["rate"] for fr in res["frames"]]
        valids = [fr.get("valid_ratio", 1.0) for fr in res["frames"]]
        say(f"done: U95 RMSE={rmse:.2f} mm (peak {rec_u95.max():.2f} vs truth {true_u95.max():.2f} mm)")
        return {
            "kind": "flow",
            "mode_label": tag,
            "meta": res["meta"],
            "warning": res["warning"],
            "u95_rmse_mm": round(rmse, 3),
            "u95_peak_mm": round(float(rec_u95.max()), 2) if len(rec_u95) else 0.0,
            "true_u95_peak_mm": round(float(true_u95.max()), 2) if len(true_u95) else 0.0,
            "rate_peak_mm_s": round(float(max(rates, default=0.0)), 2),
            "valid_ratio_min": round(float(min(valids, default=1.0)), 4),
            "report_png": "flow.png" if res["frames"] else None,
        }
    start_job(job, fn)
    return job


def dccrp_job(dccrp_root=None):
    """Re-run real outdoor DCCRP RTK & day-to-night evaluation live from local extracted dataset."""
    from pathlib import Path
    from bench import dccrp_rtk

    root_p = Path(dccrp_root or os.path.join(ROOT_DIR, "data", "dccrp", "extracted"))
    job = new_job("dccrp")

    def fn(say):
        os.makedirs(job["out_dir"], exist_ok=True)
        say(f"evaluating 04_Motion_Experiment (Epoch 1 -> 65 unseen RTK points) under {root_p}")
        motion_res, raw_arr = dccrp_rtk.evaluate_motion(root_p / "04_Motion_Experiment")
        light_dir = root_p / "01_Lighting_Conditions"
        light_res = {}
        if light_dir.is_dir():
            say("evaluating 01_Lighting_Conditions (Noon -> Dusk -> Midnight optical flow)")
            light_res = dccrp_rtk.evaluate_lighting(light_dir)
            out_png = Path(job["out_dir"]) / "dccrp.png"
            dccrp_rtk.plot_validation_figure(motion_res, raw_arr, light_res, out_png)
        else:
            out_png = None
        out_json = os.path.join(job["out_dir"], "dccrp.json")
        payload = {
            "kind": "dccrp",
            "dataset": "DCCRP (10.5281/zenodo.21441791, CC BY 4.0)",
            "motion_experiment": motion_res,
            "lighting_conditions": light_res,
            "report_png": "dccrp.png" if out_png else None,
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        ba = motion_res["epoch1_to_65_heldout"]["stereo_ba"]
        say(f"done: Stereo SIFT+Phys BA 3D MAE={ba['pos3d']['mae_cm']:.2f} cm, Mag MAE={ba['mag_mae_cm']:.2f} cm (r={ba['mag_r']:.3f})")
        return payload
    start_job(job, fn)
    return job


def quick_recon_job(folder, backend="vggt", max_images=12, conf_pct=30, layout_path=None, max_width=392):
    """Single-folder fast 3D reconstruction emitting cloud.ply, scene.json and standalone viewer3d.html."""
    from . import align, dem, viewer3d

    job = new_job("quick_recon")

    def fn(say):
        os.makedirs(job["out_dir"], exist_ok=True)
        say(f"reconstructing {folder} with {backend} (max_images={max_images})")
        kw = {}
        if backend == "vggt":
            kw = {"max_images": max_images, "conf_pct": 0, "max_width": max_width}
        elif backend == "colmap":
            kw = {"log": say}
        rec = recon.reconstruct(folder, backend=backend, **kw)
        pts = np.asarray(rec["points"], dtype=np.float32)
        rgb = np.asarray(rec["colors"], dtype=np.uint8)
        conf = np.asarray(rec.get("conf"), dtype=np.float32) if rec.get("conf") is not None else None
        cams = rec.get("cameras") or []

        markers_out = []
        roi_box = None
        metric_units = False
        metrics = [
            {"k": "照片张数", "v": f"{rec.get('n_images', len(cams))} 张"},
            {"k": "重建后端", "v": backend.upper()},
        ]
        if rec.get("infer_sec") is not None:
            metrics.append({"k": "重建耗时", "v": f"{rec['infer_sec']:.2f} s"})
        if rec.get("peak_gb"):
            metrics.append({"k": "峰值显存", "v": f"{rec['peak_gb']:.2f} GB"})

        if layout_path and os.path.isfile(layout_path) and rec.get("markers"):
            say(f"aligning to ArUco metric layout: {layout_path}")
            lay = load_layout(layout_path)
            P_b, ainfo, (s, R, t) = align.align_to_board(pts, rec["markers"], lay["markers"], return_xform=True)
            cams_b = align.transform_cameras(cams, s, R, t)
            cfg = {"markers": lay["markers"], **lay.get("config", {})}
            from .config import make_config
            cfg = make_config(cfg)
            keep = dem.board_mask(P_b, cfg)
            P_b = P_b[keep]
            rgb = rgb[keep]
            conf = conf[keep] if conf is not None else None
            frame, roi = dem.setup_frame(P_b, cfg)
            cx, cy = 0.5 * (roi[0] + roi[1]), 0.5 * (roi[2] + roi[3])
            shift = np.array([cx, cy, 0.0], dtype=np.float64)
            pts_disp = (dem.to_slope(P_b, frame) - shift).astype(np.float32)
            cams_disp = []
            for c in cams_b:
                ps = dem.to_slope(np.asarray(c["pos"], dtype=np.float64).reshape(1, 3), frame)[0] - shift
                cams_disp.append({
                    "name": c.get("name", ""), "thumb": c.get("thumb", ""),
                    "pos": ps.tolist(),
                    "right": (np.asarray(c["right"], dtype=np.float64) @ frame["R"]).tolist(),
                    "down": (np.asarray(c["down"], dtype=np.float64) @ frame["R"]).tolist(),
                    "forward": (np.asarray(c["forward"], dtype=np.float64) @ frame["R"]).tolist(),
                })
            for mid, xyz in lay["markers"].items():
                ms = dem.to_slope(np.asarray(xyz, dtype=np.float64).reshape(1, 3), frame)[0] - shift
                markers_out.append({"id": str(mid), "pos": ms.tolist()})
            roi_box = [roi[0] - cx, roi[1] - cx, roi[2] - cy, roi[3] - cy]
            metric_units = True
            metrics.append({"k": "标定残差", "v": f"{ainfo['rmse_mm']:.2f} mm"})
        else:
            say("auto-uprighting scene from camera up vectors (markerless mode)")
            pts_disp, cams_disp = viewer3d.align_free_scene_upright(pts, cams)

        # Save filtered PLY + WebGL2 scene JSON + standalone offline viewer3d.html
        ply_path = os.path.join(job["out_dir"], "cloud.ply")
        if conf is not None and conf_pct > 0:
            m_ply = conf >= np.percentile(conf, conf_pct)
            viewer3d.write_ply_rgb(ply_path, pts_disp[m_ply], rgb[m_ply])
        else:
            viewer3d.write_ply_rgb(ply_path, pts_disp, rgb)

        label = f"{os.path.basename(os.path.abspath(folder))} ({backend.upper()})"
        subtitle = f"{len(cams_disp)} 张照片 · {backend.upper()}" + (f" · {rec['infer_sec']:.2f}s" if rec.get("infer_sec") else "")
        scene = viewer3d.pack_scene(
            scene_id=f"quick_{job['id']}",
            label=label,
            pts=pts_disp,
            rgb=rgb,
            conf=conf,
            cameras=cams_disp,
            markers=markers_out,
            roi_box=roi_box,
            metrics=metrics,
            subtitle=subtitle,
            init_conf_pct=int(conf_pct) if backend == "vggt" else 0,
            max_points=320000,
            metric_units=metric_units,
        )
        with open(os.path.join(job["out_dir"], "scene.json"), "w", encoding="utf-8") as f:
            json.dump(scene, f, ensure_ascii=False)
        html = viewer3d.render_viewer_html([scene], title=f"SlopeVision 3D 重建 · {label}", server_mode=False)
        with open(os.path.join(job["out_dir"], "viewer3d.html"), "w", encoding="utf-8") as f:
            f.write(html)
        say(f"done: {scene['count']:,} points, {len(cams_disp)} cameras -> viewer3d.html & cloud.ply")
        return {"kind": "quick_recon", "label": label, "n_points": scene["count"], "n_cameras": len(cams_disp),
                "scene_json": "scene.json", "viewer3d_html": "viewer3d.html", "ply": "cloud.ply"}
    start_job(job, fn)
    return job
