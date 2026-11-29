"""python -m slopevision.cli run --root data/session1 --layout layout.json [--backend vggt|npz]"""
import argparse, json, os
from . import pipeline, service


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--layout", required=True)
    r.add_argument("--backend", default="vggt", choices=["vggt", "colmap", "omega", "npz"])
    r.add_argument("--out", default=None)
    r.add_argument("--max-images", type=int, default=6, help="VGGT only: photos per epoch (8 GB GPU: 6 at 518 px)")
    r.add_argument("--segmentation-model", help="optional local SlopeWatch segmentation.onnx file for photos")
    sub.add_parser("demo")
    a = ap.parse_args()
    if a.cmd == "demo":
        from test_synth import main as _  # noqa
        return
    lay = service.load_layout(a.layout)
    cfg = {"markers": lay["markers"], **lay.get("config", {})}
    if a.segmentation_model is not None:
        cfg["segmentation_model"] = a.segmentation_model
    kw = {"max_images": a.max_images} if a.backend == "vggt" else {"log": print} if a.backend == "colmap" else {}
    eps = service.epochs_from_source(a.root, a.backend, cfg.get("segmentation_model"), **kw)
    out = a.out or os.path.join(service.WORK, "cli_run")
    res = pipeline.run(eps, cfg, out, print)
    print(json.dumps(res["intervals"][-1], indent=1, default=str)[:1500])
    print("report:", os.path.join(out, "report.html"))


if __name__ == "__main__":
    main()
