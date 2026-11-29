"""REST API + demo web UI.   Run:  python -m uvicorn slopevision.api:app --port 8000"""
import os
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from . import service

app = FastAPI(title="SlopeVision API", description="坡镜智安 low-cost 3D slope erosion inspection")
WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")


class FolderReq(BaseModel):
    root: str                       # folder containing one sub-folder of photos per epoch (e.g. T0_0h, T1_0.5h)
    layout: str                     # marker layout json (see make_markers.py)
    backend: str = "vggt"           # vggt | colmap (COLMAP poses + SGBM, CPU) | omega (needs gated weights) | npz
    max_images: int = 6
    cell: Optional[float] = None
    segmentation_model: Optional[str] = None   # optional local SlopeWatch ONNX path


@app.get("/", response_class=HTMLResponse)
def index():
    return open(os.path.join(WEB, "index.html"), encoding="utf-8").read()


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
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        gpu = None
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


@app.post("/api/jobs/folder")
def run_folder(req: FolderReq):
    if not os.path.isdir(req.root):
        raise HTTPException(400, f"folder not found: {req.root}")
    if req.backend not in ("vggt", "colmap", "omega", "npz"):
        raise HTTPException(400, f"unknown backend: {req.backend}")
    cfg = {"cell": req.cell} if req.cell else {}
    if req.segmentation_model is not None:
        cfg["segmentation_model"] = req.segmentation_model
    return _brief(service.folder_job(req.root, req.layout, req.backend, cfg, **({"max_images": req.max_images} if req.backend == "vggt" else {})))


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
