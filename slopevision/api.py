"""REST API + demo web UI.   Run:  python -m uvicorn slopevision.api:app --port 8000"""
import os
import tempfile
from typing import Optional
from fastapi import FastAPI, HTTPException, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from . import service

app = FastAPI(title="SlopeVision API", description="坡镜智安 low-cost 3D slope erosion inspection")
WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")


class FolderReq(BaseModel):
    root: str                       # folder containing one sub-folder of photos per epoch (e.g. T0_0h, T1_0.5h)
    layout: str                     # marker layout json (see make_markers.py)
    backend: str = "colmap"         # colmap (COLMAP poses + SGBM, CPU) | vggt | omega (needs gated weights) | npz
    max_images: int = 12
    conf_pct: float = 0.0
    cell: Optional[float] = None
    segmentation_model: Optional[str] = None   # optional local SlopeWatch ONNX path


class FlowReq(BaseModel):
    video: str                      # video file path or directory of sequential frames
    layout: str                     # marker layout json ({units, markers:{id:[x,y]}})
    fps: float = 10.0
    mm_per_px: float = 1.0
    photometric: str = "znorm"      # znorm (illumination/wetting invariant) | raw
    fb_max_px: Optional[float] = 1.5


class FlowDemoReq(BaseModel):
    frames: int = 60
    fps: float = 10.0
    stress: bool = True
    photometric: str = "znorm"
    fb_max_px: Optional[float] = 1.5


class QuickReconReq(BaseModel):
    folder: str
    backend: str = "vggt"           # vggt (GPU ~3s) | colmap (CPU ~15s)
    max_images: int = 12
    conf_pct: int = 30
    layout: Optional[str] = None
    max_width: int = 518


@app.get("/", response_class=HTMLResponse)
def index():
    return open(os.path.join(WEB, "index.html"), encoding="utf-8").read()


@app.get("/live", response_class=HTMLResponse)
def live_page(src: Optional[str] = None):
    """Keep synthetic flow diagnostics separate from the measured RTK replay."""
    page = "flow_replay.html" if src == "flow" else "live.html"
    with open(os.path.join(WEB, page), encoding="utf-8") as f:
        return f.read()


@app.get("/recon", response_class=HTMLResponse)
def recon_page(job: Optional[str] = None):
    """60fps WebGL2 3D Reconstruction Studio (with live local folder reconstruction & camera fly-to)."""
    if job:
        j = service.JOBS.get(job)
        if j:
            p = os.path.join(j["out_dir"], "viewer3d.html")
            if os.path.isfile(p):
                return open(p, encoding="utf-8").read()
    recon_html = os.path.join(WEB, "recon.html")
    if os.path.isfile(recon_html):
        return open(recon_html, encoding="utf-8").read()
    raise HTTPException(404, "web/recon.html not built yet")


_LIVE_CACHE = {}


@app.get("/api/live/series")
def live_series():
    """Timeline for the monitoring board.

    Building it costs about ten seconds (15 camera frames are ray-marched), so the JSON is cached on disk
    and rebuilt automatically whenever slopevision/live.py changes.
    """
    import json
    from fastapi.responses import JSONResponse, Response
    from . import live

    cache_dir = os.path.join(os.path.dirname(WEB), "workspace")
    cache = os.path.join(cache_dir, "live_series.json")
    try:
        fresh = os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(live.__file__)
    except OSError:
        fresh = False
    if fresh:
        with open(cache, encoding="utf-8") as f:
            return Response(f.read(), media_type="application/json")
    data = live.build_series()
    try:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except OSError:
        pass
    return JSONResponse(data)


@app.get("/assets/{name}")
def asset(name: str):
    """Serve files that sit next to index.html (plotly.min.js), so a demo venue without internet still works."""
    root = os.path.abspath(WEB)
    p = os.path.abspath(os.path.join(root, name))
    if not p.startswith(root + os.sep) or not os.path.isfile(p):
        raise HTTPException(404, "not found")
    return FileResponse(p)


@app.get("/api/health")
def health():
    try:
        import torch
        gpu = bool(torch.cuda.is_available())
    except Exception:
        gpu = False
    try:
        # the cloned ./vggt repo folder is importable as an empty namespace package, so test a real submodule
        from vggt.models.vggt import VGGT  # noqa
        v = True
    except Exception:
        v = False
    try:
        import pycolmap  # noqa
        c = True
    except Exception:
        c = False
    return {"ok": True, "gpu": gpu, "vggt_installed": v, "colmap_installed": c}


@app.post("/api/demo/synthetic")
def demo(n_epochs: int = 4, cell: float = 0.005):
    """Run the full pipeline on a simulated slope with known ground truth (no photos / GPU needed)."""
    return _brief(service.synthetic_job(n_epochs, cell))


def _count_images(folder, cap=2000):
    """Cheap photo count for the folder browser - no decoding, no EXIF."""
    n = 0
    try:
        for f in os.listdir(folder):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                n += 1
                if n >= cap:
                    break
    except OSError:
        return 0
    return n


@app.get("/api/fs/list")
def fs_list(path: str = ""):
    """Server-side folder browser for the demo page.

    The browser cannot read a real filesystem path from a file picker, so the page walks the server's own
    tree instead. Only directory names and photo counts are exposed - never file contents.
    """
    p = path.strip()
    if not p:
        if os.name == "nt":
            import string
            entries = [{"name": f"{d}:\\", "path": f"{d}:\\", "images": 0}
                       for d in string.ascii_uppercase if os.path.isdir(f"{d}:\\")]
        else:
            entries = [{"name": "/", "path": "/", "images": 0}]
        return {"path": "", "parent": None, "entries": entries}
    p = os.path.abspath(p)
    if not os.path.isdir(p):
        raise HTTPException(400, f"not a directory: {p}")
    parent = os.path.dirname(p.rstrip("\\/")) or None
    if parent == p:
        parent = None
    entries = []
    try:
        for name in sorted(os.listdir(p), key=str.lower):
            q = os.path.join(p, name)
            if not name.startswith(".") and os.path.isdir(q):
                entries.append({"name": name, "path": q, "images": _count_images(q)})
    except OSError as exc:
        raise HTTPException(400, str(exc))
    return {"path": p, "parent": parent, "entries": entries[:500]}


class InspectReq(BaseModel):
    root: str
    layout: str = "layout.json"


@app.post("/api/photos/inspect")
def photos_inspect(req: InspectReq):
    """Pre-flight check for a photo session: which epochs exist, how many photos, is the layout usable."""
    import re
    root = os.path.abspath(req.root.strip())
    if not os.path.isdir(root):
        raise HTTPException(400, f"folder not found: {root}")
    epochs = []
    for name in sorted(os.listdir(root), key=str.lower):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        n = _count_images(d)
        if n == 0:
            continue
        m = re.search(r"_(\d+(?:\.\d+)?)h", name)
        epochs.append({"name": name, "photos": n, "time_h": float(m.group(1)) if m else None})
    lay = (req.layout or "layout.json").strip()
    if not os.path.isabs(lay):
        cand = os.path.join(root, lay)
        lay = cand if os.path.isfile(cand) else os.path.abspath(lay)
    warn = []
    if not epochs:
        here = _count_images(root)
        if here:
            warn.append(f"这个目录本身有 {here} 张照片，但它不是时相根目录——请选它的上一级"
                        f"（照片应按 T0_0h、T1_0.5h 分子文件夹）")
        else:
            warn.append("这个目录下没有含照片的时相子文件夹（应形如 T0_0h、T1_0.5h）")
    elif len(epochs) < 2:
        warn.append(f"只找到 {len(epochs)} 个时相，至少需要基线 + 1 期")
    thin = [e["name"] for e in epochs if e["photos"] < 3]
    if thin:
        warn.append("照片少于 3 张的时相：" + "、".join(thin))
    if not os.path.isfile(lay):
        warn.append(f"没找到布局文件 {lay}")
    unnamed = [e["name"] for e in epochs if e["time_h"] is None]
    if unnamed:
        warn.append("目录名里没有时刻（如 T1_0.5h）：" + "、".join(unnamed))
    return {"root": root, "epochs": epochs, "layout": lay,
            "layout_ok": os.path.isfile(lay), "warnings": warn}


@app.post("/api/jobs/folder")
def run_folder(req: FolderReq):
    if not os.path.isdir(req.root):
        raise HTTPException(400, f"folder not found: {req.root}")
    if req.backend not in ("vggt", "colmap", "omega", "npz"):
        raise HTTPException(400, f"unknown backend: {req.backend}")
    cfg = {"cell": req.cell} if req.cell else {}
    if req.segmentation_model is not None:
        cfg["segmentation_model"] = req.segmentation_model
    kw = {"max_images": req.max_images, "conf_pct": req.conf_pct} if req.backend in ("vggt", "omega") else {}
    return _brief(service.folder_job(req.root, req.layout, req.backend, cfg, **kw))


@app.get("/docs-img/{name}")
def docs_img(name: str):
    """Serve documentation validation charts for offline inspection in the local web UI."""
    root = os.path.abspath(os.path.join(os.path.dirname(WEB), "docs", "images"))
    p = os.path.abspath(os.path.join(root, name))
    if not p.startswith(root + os.sep) or not os.path.isfile(p):
        raise HTTPException(404, "not found")
    return FileResponse(p)


@app.post("/api/jobs/flow")
def run_flow(req: FlowReq):
    if not (os.path.isfile(req.video) or os.path.isdir(req.video)):
        raise HTTPException(400, f"video or image folder not found: {req.video}")
    if not os.path.isfile(req.layout):
        raise HTTPException(400, f"layout not found: {req.layout}")
    if req.photometric not in ("znorm", "raw"):
        raise HTTPException(400, f"unknown photometric mode: {req.photometric}")
    return _brief(service.flow_job(req.video, req.layout, fps=req.fps, mm_per_px=req.mm_per_px,
                                   photometric=req.photometric, fb_max_px=req.fb_max_px))


@app.post("/api/demo/flow")
def run_flow_demo(req: FlowDemoReq):
    if req.photometric not in ("znorm", "raw"):
        raise HTTPException(400, f"unknown photometric mode: {req.photometric}")
    n = max(15, min(int(req.frames), 180))
    return _brief(service.flow_demo_job(frames=n, fps=req.fps, stress=req.stress,
                                        photometric=req.photometric, fb_max_px=req.fb_max_px))


@app.get("/api/benchmarks/dccrp")
def get_dccrp_benchmark():
    """Return pre-verified DCCRP real outdoor RTK & lighting validation summary + local raw-data status."""
    import json
    live_json = os.path.join(WEB, "live_dccrp.json")
    raw_dir = os.path.join(os.path.dirname(WEB), "data", "dccrp", "extracted", "04_Motion_Experiment")
    if not os.path.isfile(live_json):
        return {"available": False, "raw_data_present": os.path.isdir(raw_dir)}
    with open(live_json, encoding="utf-8") as f:
        data = json.load(f)
    return {
        "available": True,
        "raw_data_present": os.path.isdir(raw_dir),
        "dataset": data.get("dataset"),
        "motion_experiment": data.get("motion_experiment"),
        "lighting_conditions": data.get("lighting_conditions"),
        "scatter_65": data.get("scatter_65"),
    }


@app.post("/api/jobs/dccrp")
def run_dccrp_job(root: Optional[str] = None):
    raw_dir = os.path.abspath(root.strip()) if root and root.strip() else os.path.join(
        os.path.dirname(WEB), "data", "dccrp", "extracted"
    )
    if not os.path.isdir(os.path.join(raw_dir, "04_Motion_Experiment")):
        raise HTTPException(400, f"DCCRP raw folder not found: {raw_dir} (download Zenodo 21441791 into data/dccrp/extracted)")
    return _brief(service.dccrp_job(raw_dir))


@app.post("/api/recon/photos")
def upload_photos(files: list[UploadFile] = File(...), backend: str = Form("vggt")):
    """Reconstruct one local selection. Never use a client filename as a path."""
    from PIL import Image
    from .photos import PHOTO_EXTENSIONS

    if backend not in ("vggt", "colmap"):
        raise HTTPException(400, "请选择 VGGT 或 COLMAP")
    if not 3 <= len(files) <= 24:
        raise HTTPException(400, "请选择 3–24 张有重叠的照片")
    os.makedirs(service.WORK, exist_ok=True)
    staging = tempfile.TemporaryDirectory(prefix="upload-", dir=service.WORK)
    try:
        folder = os.path.join(staging.name, "photos")
        os.mkdir(folder)
        total = 0
        for i, upload in enumerate(files, 1):
            ext = os.path.splitext(upload.filename or "")[1].lower()
            if ext not in PHOTO_EXTENSIONS:
                raise HTTPException(400, f"第 {i} 张请转为 JPEG 或 PNG")
            # Enforce limits on actual bytes even when file sizes are unavailable.
            path = os.path.join(folder, f"view_{i:02d}{ext}")
            size = 0
            with open(path, "xb") as out:
                while chunk := upload.file.read(1024 * 1024):
                    size += len(chunk)
                    total += len(chunk)
                    if size > 20 * 1024**2 or total > 120 * 1024**2:
                        raise HTTPException(413, "每张照片限 20 MiB，合计限 120 MiB")
                    out.write(chunk)
            try:
                with Image.open(path, formats=["JPEG", "PNG"]) as photo:
                    if photo.width * photo.height > 64_000_000 or getattr(photo, "is_animated", False):
                        raise HTTPException(400, f"第 {i} 张请使用不超过 6400 万像素的静态照片")
                    photo.load()
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                raise HTTPException(400, f"第 {i} 张无法解码，请检查原图或转成 JPEG") from exc
        job = service.quick_recon_job(folder, backend=backend, staging=staging)
    except Exception:
        staging.cleanup()
        raise
    return _brief(job)


@app.post("/api/recon/quick")
def run_quick_recon(req: QuickReconReq):
    folder = os.path.abspath(req.folder.strip())
    if not os.path.isdir(folder):
        raise HTTPException(400, f"folder not found: {folder}")
    if req.backend not in ("vggt", "colmap"):
        raise HTTPException(400, f"unknown backend: {req.backend}")
    lay = req.layout.strip() if req.layout else None
    if lay and not os.path.isabs(lay):
        cand = os.path.join(folder, lay)
        lay = cand if os.path.isfile(cand) else os.path.abspath(lay)
    return _brief(service.quick_recon_job(
        folder, backend=req.backend, max_images=max(3, min(int(req.max_images), 24)),
        conf_pct=max(0, min(int(req.conf_pct), 90)), layout_path=lay, max_width=max(196, min(req.max_width, 518)),
    ))


@app.get("/api/examples")
def examples():
    """Demo examples for the web page: simulated slopes (no photos/GPU) and rendered-photo runs."""
    return service.list_examples()


@app.post("/api/examples/{eid}")
def run_example(eid: str):
    ex = next((e for e in service.list_examples() if e["id"] == eid), None)
    if ex is None:
        raise HTTPException(404, f"no such example: {eid}")
    if not ex["available"]:
        raise HTTPException(400, f"example not available: {ex['why']}")
    return _brief(service.run_example(eid))


@app.get("/api/examples/{eid}/photo/{epoch}/{name}")
def example_photo(eid: str, epoch: str, name: str):
    p = service.example_photo_path(eid, epoch, name)
    if not p:
        raise HTTPException(404, "photo not found")
    return FileResponse(p)


@app.get("/api/jobs/{jid}")
def job(jid: str):
    j = service.JOBS.get(jid)
    if not j:
        raise HTTPException(404, "no such job")
    return {**_brief(j), "log": j["log"][-30:], "result": j["result"], "example": j.get("example")}


@app.get("/api/jobs/{jid}/file/{name}")
def job_file(jid: str, name: str):
    j = service.JOBS.get(jid)
    p = os.path.abspath(os.path.join(j["out_dir"], name)) if j else None
    if not p or not p.startswith(os.path.abspath(j["out_dir"])) or not os.path.isfile(p):
        raise HTTPException(404, "file not found")
    return FileResponse(p)


def _brief(j):
    return {"id": j["id"], "kind": j["kind"], "status": j["status"], "error": j["error"]}
