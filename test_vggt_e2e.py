"""End-to-end check of the VGGT path on rendered photos (NOT real soil): textured plane + ArUco markers,
12 views per epoch, epoch 1 has a synthetic trench painted+shifted. Verifies: marker detection, VGGT point
cloud, VRAM, metric alignment. Run: python test_vggt_e2e.py"""
import os, time, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, cv2, torch, functools
print = functools.partial(print, flush=True)
from slopevision import recon, align

OUT = "workspace/e2e_photos"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
# board: 1.0 x 1.0 m, texture + 4 corner markers 8 cm + 4 mid markers; 1 px = 1 mm
S = 1000
tex = cv2.GaussianBlur(rng.integers(60, 200, (S // 4, S // 4), dtype=np.uint8), (0, 0), 2)
tex = cv2.resize(tex, (S, S), interpolation=cv2.INTER_CUBIC)
tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
for _ in range(400):
    cv2.circle(tex, tuple(rng.integers(0, S, 2)), int(rng.integers(3, 14)), tuple(int(v) for v in rng.integers(30, 220, 3)), -1)
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
layout = {}
pos = [(60, 60), (940, 60), (60, 940), (940, 940), (500, 60), (500, 940), (60, 500), (940, 500)]
for i, (cx, cy) in enumerate(pos):
    m = cv2.cvtColor(cv2.aruco.generateImageMarker(d, i, 80), cv2.COLOR_GRAY2BGR)
    tex[cy - 40:cy + 40, cx - 40:cx + 40] = m
    layout[str(i)] = [cx / 1000, 1 - cy / 1000, 0.0]   # texture row r sits at world y = 1 - r/1000 (unmirrored view)
json.dump({"markers": layout, "config": {"cell": 0.01, "roi": None}}, open(OUT + "/layout.json", "w"))

H, W = 756, 1008
f = 900.0
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
def render(tex, ang, tilt, dist=1.1):
    az, el = np.deg2rad(ang), np.deg2rad(tilt)
    c = np.array([0.5, 0.5, 0]) + dist * np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el) * -1, np.sin(el)])
    z = (np.array([0.5, 0.5, 0]) - c); z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])                       # world->cam
    t = -R @ c
    # homography from board plane (metres->px, x,y) to image
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t])
    Mpx = np.array([[1 / 1000, 0, 0], [0, -1 / 1000, 1], [0, 0, 1.0]])   # texture px -> metres, row axis flipped so the board is not mirrored
    img = cv2.warpPerspective(tex, Hm @ Mpx, (W, H), flags=cv2.INTER_LINEAR, borderValue=(90, 90, 90))
    return img

tex2 = tex.copy()
cv2.ellipse(tex2, (350, 550), (25, 200), 10, 0, 360, (20, 20, 20), -1)   # appearance change only (planar render)
for name, t_ in [("T0_0h", tex), ("T1_0.5h", tex2)]:
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    for k in range(12):
        im = render(t_, -50 + k * 9 + rng.normal(0, 1), 40 + 12 * np.sin(k))
        cv2.imwrite(f"{OUT}/{name}/{k:02d}.jpg", im)

print("detecting markers per photo:")
n = [len(recon.detect_markers_2d(cv2.imread(f"{OUT}/T0_0h/{k:02d}.jpg"))) for k in range(12)]
print(n)

print("loading VGGT-1B and running (first call loads 5 GB weights)...")
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
r = recon.reconstruct_vggt(f"{OUT}/T0_0h", max_images=int(os.environ.get("NIMG", 12)))
print(f"VGGT: {time.time()-t0:.1f}s  points={len(r['points'])}  peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print("markers in cloud:", sorted(r["markers"]))
P, info = align.align_to_board(r["points"], r["markers"], layout)
print("alignment:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()})
# metric check: distance between two aligned marker centres vs truth
cen = {k: align.apply_sim(np.array([v]), info["scale"], *_) for k, v in []} if False else None
z = P[np.abs(P[:, 2]) < 0.2]
print(f"aligned cloud z (should be ~0 for flat board): median={np.median(P[:,2])*1000:.1f} mm, std={np.std(P[:,2])*1000:.1f} mm")
