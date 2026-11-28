"""How accurate is the metric alignment of VGGT-1B on the rendered board photos, for different image counts/sizes?
Prints per-marker residuals after the similarity transform, and the residual after an extra in-plane affine fit
(if the affine residual is far smaller, the error is a systematic distortion, not marker-detection noise).
Run: python test_marker_accuracy.py   (needs workspace/e2e_photos from test_vggt_e2e.py)"""
import os, json, time, functools
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
print = functools.partial(print, flush=True)
import numpy as np, torch
from slopevision import recon, align

OUT = "workspace/e2e_photos"
layout = json.load(open(OUT + "/layout.json"))["markers"]
CONFIGS = [tuple(int(v) for v in c.split("x")) for c in os.environ.get("CONFIGS", "12x392,8x392,6x518").split(",")]
for n_img, width in CONFIGS:
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    r = recon.reconstruct_vggt(f"{OUT}/T0_0h", max_images=n_img, max_width=width)
    dt = time.time() - t
    ids = [k for k in r["markers"] if str(k) in layout]
    src = np.array([r["markers"][k] for k in ids]); dst = np.array([layout[str(k)] for k in ids])
    s, R, tt = align.umeyama(src, dst)
    res = align.apply_sim(src, s, R, tt) - dst
    rmse = np.sqrt((res ** 2).sum(1).mean()) * 1000
    # in-plane affine on top of the similarity
    A = np.c_[dst[:, :2], np.ones(len(dst))]
    coef, *_ = np.linalg.lstsq(A, align.apply_sim(src, s, R, tt)[:, :2], rcond=None)
    res_aff = (A @ coef - (dst[:, :2] + res[:, :2]))
    rmse_aff = np.sqrt((res_aff ** 2).sum(1).mean()) * 1000
    print(f"\n== {n_img} images @ width {width}: {dt:.1f}s, peak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB, points {len(r['points'])}")
    print(f"markers found {sorted(r['markers'])}  views per marker {r['marker_views']}")
    print(f"similarity RMSE {rmse:.1f} mm | after extra in-plane affine {rmse_aff:.1f} mm | scale {s:.3f}")
    for k, e in zip(ids, res * 1000):
        print(f"   id {k}: dx={e[0]:6.1f} dy={e[1]:6.1f} dz={e[2]:6.1f} mm")
