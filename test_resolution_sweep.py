"""Does a higher VGGT input resolution recover the collapse (truth: centre 12.7 mm lower than its surroundings in T1)?
Own loader (VGGT's fixes width at 518). Per config: marker alignment RMSE, relief std in the soil square, collapse dip.
Run: python test_resolution_sweep.py        CONFIGS="6x518,4x728" to choose;  needs python twoep_scene.py first."""
import os, json, time, functools, glob
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
print = functools.partial(print, flush=True)
import numpy as np, torch
from PIL import Image
import torchvision.transforms.functional as TF
from scipy.ndimage import map_coordinates
from vggt.models.vggt import VGGT
from slopevision import recon, align

ROOT = os.environ.get("SCENE_OUT", "workspace/twoep")
lay = json.load(open(f"{ROOT}/layout.json"))["markers"]
m = VGGT.from_pretrained("facebook/VGGT-1B").eval()
m.aggregator.to(torch.bfloat16)
m = m.to("cuda")


def run(folder, n, width):
    files = sorted(glob.glob(f"{folder}/*.jpg"))
    files = [files[i] for i in np.linspace(0, len(files) - 1, n).astype(int)]
    ims, dims = [], []
    for f in files:
        im = Image.open(f).convert("RGB")
        W0, H0 = im.size
        h = round(H0 * width / W0 / 14) * 14
        ims.append(TF.to_tensor(im.resize((width, h), Image.Resampling.BICUBIC)))
        dims.append((W0, H0, width, h))
    x = torch.stack(ims).to("cuda")
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        p = m(x)
    torch.cuda.synchronize()
    dt = time.time() - t
    wp = p["world_points"].float().squeeze(0).cpu().numpy()
    cf = p["world_points_conf"].float().squeeze(0).cpu().numpy()
    peak = torch.cuda.max_memory_allocated() / 1e9
    del p, x
    torch.cuda.empty_cache()
    acc = {}
    for k, f in enumerate(files):
        found, _ = recon.detect_markers_fullres(f)
        W0, H0, w, h = dims[k]
        for mid, (px, py) in found.items():
            u, v = (px + .5) * w / W0 - .5, (py + .5) * h / H0 - .5
            if 0 <= u <= w - 1 and 0 <= v <= h - 1:
                q = np.array([map_coordinates(wp[k, :, :, c], [[v], [u]], order=1)[0] for c in range(3)])
                if np.isfinite(q).all():
                    acc.setdefault(mid, []).append(q)
    mk = {i: np.median(np.stack(v), axis=0) for i, v in acc.items()}
    keep = (cf >= np.percentile(cf, 40)) & np.isfinite(wp).all(-1)
    return wp[keep], mk, dt, peak


def metrics(P, mk):
    P, info = align.align_to_board(P, mk, lay)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    soil = (x > .22) & (x < .78) & (y > .22) & (y < .78)
    r = np.hypot(x - .62, y - .50)
    core, ring = soil & (r < .025), soil & (r > .07) & (r < .10)
    dz = (np.median(z[core]) - np.median(z[ring])) * 1000 if core.sum() > 50 and ring.sum() > 50 else float("nan")
    return info["rmse_mm"], z[soil].std() * 1000, dz, int(soil.sum())


CONFIGS = [tuple(int(v) for v in c.split("x")) for c in os.environ.get("CONFIGS", "6x518,4x728,4x910").split(",")]
for n, width in CONFIGS:
    f, tot = torch.cuda.mem_get_info()
    print(f"\n== {n} images @ width {width} (free VRAM {f/1e9:.2f}/{tot/1e9:.2f} GB)")
    out = {}
    for name in ["T0_0h", "T1_0.5h"]:
        P, mk, dt, peak = run(f"{ROOT}/{name}", n, width)
        rm, sd, dz, ns = metrics(P, mk)
        out[name] = dz
        print(f"  {name}: {dt:5.1f}s peak {peak:.2f} GB | markers {len(mk)} align RMSE {rm:5.1f} mm | soil relief std {sd:5.2f} mm | "
              f"collapse core-ring {dz:+6.2f} mm | soil pts {ns}")
    print(f"  => collapse recovered as T1-T0 = {out['T1_0.5h'] - out['T0_0h']:+.2f} mm   (truth -12.65 mm)")
