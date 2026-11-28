"""Full pipeline on the rendered two-epoch 3D scene (VGGT-1B, 6 images @518 per epoch) vs KNOWN ground truth.
Prepare with: python twoep_scene.py     Run: python test_twoepoch.py
Prints: stable-zone noise, depth/volume error, whether gully + collapse were found. Synthetic texture, no real soil."""
import os, json, time, functools
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
print = functools.partial(print, flush=True)
import numpy as np, cv2
from slopevision import recon, pipeline

ROOT = os.environ.get("SCENE_OUT", "workspace/twoep")
OUT = os.environ.get("RUN_OUT", "workspace/twoep_run")
CONF = float(os.environ.get("CONF_PCT", "40"))
lay = json.load(open(f"{ROOT}/layout.json"))
truth = np.load(f"{ROOT}/truth.npz")
dt = (truth["h1"] - truth["h0"]).astype(np.float64)           # (1000,1000) [row=y, col=x] metres, 1 mm grid

if os.path.exists(f"{OUT}/epochs_cache.npz") and os.environ.get("REUSE"):
    z = np.load(f"{OUT}/epochs_cache.npz", allow_pickle=True)
    eps = list(z["eps"])
else:
    eps = []
    for name, th in [("T0_0h", 0.0), ("T1_0.5h", 0.5)]:
        t = time.time()
        if os.environ.get("BACKEND", "vggt") == "colmap":
            r = recon.reconstruct(f"{ROOT}/{name}", backend="colmap", log=lambda m: print("  ", m))
        else:
            r = recon.reconstruct_vggt(f"{ROOT}/{name}", conf_pct=CONF)
        print(f"{name}: VGGT {time.time()-t:.1f}s, {len(r['points'])} pts, markers {sorted(r['markers'])}")
        eps.append({"name": name, "time_h": th, **r})
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/epochs_cache.npz", eps=np.array(eps, dtype=object))

res = pipeline.run(eps, {"markers": lay["markers"], "cell": 0.005, "dem_stat": os.environ.get("DEM_STAT", "median")}, OUT, progress=lambda m: print("  ", m))
for e in res["epochs"]:
    print(e["name"], "marker align:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in e["align"].items()})
    if e["registration"]:
        print("   registration:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in e["registration"].items()})

z = np.load(f"{OUT}/dems.npz")
d0, d1, origin, R, cell = z["dems"][0], z["dems"][1], z["origin"], z["R"], float(z["cell"])
ny, nx = d0.shape
iy, ix = np.mgrid[0:ny, 0:nx]
pts = origin[None, None] + np.stack([(ix + .5) * cell, (iy + .5) * cell, np.zeros_like(ix, float)], -1) @ R.T
col = np.clip((pts[..., 0] * 1000).astype(int), 0, 999)
row = np.clip((pts[..., 1] * 1000).astype(int), 0, 999)
tr = cv2.blur(dt, (5, 5))[row, col]                           # truth averaged over one 5 mm cell
m = d1 - d0
m = m - np.nanmedian(m)
ok = ~np.isnan(m)
print(f"\nframe axes (board coords): x_axis={np.round(R[:, 0], 3)} y_axis={np.round(R[:, 1], 3)}  (expect ~[1,0,0], [0,1,0])")
stable = ok & (np.abs(tr) < 0.0005)
print(f"STABLE zone ({stable.sum()*cell*cell:.2f} m2): noise RMS {np.sqrt(np.mean(m[stable]**2))*1000:.2f} mm, "
      f"95th pct |err| {np.percentile(np.abs(m[stable]), 95)*1000:.2f} mm")
ch = ok & (tr < -0.003)
print(f"CHANGED cells (truth lowered > 3 mm): n={ch.sum()}  truth mean {tr[ch].mean()*1000:.1f} mm  measured mean {m[ch].mean()*1000:.1f} mm  "
      f"corr {np.corrcoef(tr[ch], m[ch])[0,1]:.2f}")
print(f"max lowering in ROI: truth {-tr[ok].min()*1000:.1f} mm, measured {-m[ok].min()*1000:.1f} mm")
iv = res["intervals"][-1]
a = cell * cell * 1000
t_er = -tr[ok & (tr < -iv['thr_mm'] / 1000)].sum() * a
t_dep = tr[ok & (tr > iv['thr_mm'] / 1000)].sum() * a
print(f"VOLUMES (threshold {iv['thr_mm']:.1f} mm): erosion measured {iv['erosion_vol_L']:.3f} L vs truth-in-ROI {t_er:.3f} L "
      f"(whole-board truth 0.148 L); deposition measured {iv['deposition_vol_L']:.3f} L vs truth {t_dep:.3f} L")
print(f"FEATURES: gullies {iv['n_gullies']} (truth 1, length ~0.37 m, width ~3 cm), collapses {iv['n_collapses']} (truth 1 at x=0.62,y=0.50)")
for g in iv["gullies"]:
    print(f"   gully L={g['length_m']*100:.0f} cm W={g['width_m']*100:.1f} cm max {g['max_depth_mm']:.1f} mm at {np.round(g['centroid_m'], 2)}")
for g in iv["collapses"]:
    print(f"   collapse max {g['max_depth_mm']:.1f} mm vol {g['volume_L']:.3f} L at {np.round(g['centroid_m'], 2)}")
print("risk:", iv["risk"], iv["risk_reasons"])
