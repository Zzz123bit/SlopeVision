"""Render two epochs of a textured 3D soil board with KNOWN ground-truth change (gully, collapse, deposit).
Software ray-marcher on a 1 mm heightfield (torch, GPU). Epoch 1 is shot from different camera poses, like a real re-visit.
Output: workspace/twoep/{T0_0h,T1_0.5h}/*.jpg, layout.json, truth.npz.   Run: python twoep_scene.py
NOT real soil: synthetic texture, perfect lighting, no occlusion by water/shadows. It tests geometry and the pipeline only."""
import os, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, cv2, torch
import torch.nn.functional as F

OUT = os.environ.get("SCENE_OUT", "workspace/twoep")
CAM_DIST = float(os.environ.get("CAM_DIST", "1.15"))      # metres, epoch 0 (epoch 1 is 5 cm further)
RING = int(os.environ.get("MARKER_RING", "60"))            # marker centre distance from the board edge, in mm
N_IMG = int(os.environ.get("N_IMG", "6"))                  # photos per epoch, spread over 120 deg of azimuth
EL_VAR = float(os.environ.get("EL_VAR", "8"))              # deg of elevation wobble between photos (camera height change)
JITTER = float(os.environ.get("JITTER", "3"))              # deg of random pose noise
N = 1000                                   # 1 mm grid over a 1 m x 1 m board (row -> y, col -> x)
H, W, FOC, STEP = 756, 1008, 900.0, 0.001
MARKER_PX = [(RING, RING), (1000 - RING, RING), (RING, 1000 - RING), (1000 - RING, 1000 - RING), (500, RING), (500, 1000 - RING), (RING, 500), (1000 - RING, 500)]


def _noise(cell, seed):
    r = np.random.default_rng(seed).normal(size=(N // cell + 2, N // cell + 2)).astype(np.float32)
    r = cv2.resize(r, (N, N), interpolation=cv2.INTER_CUBIC)
    return r / np.abs(r).max()


def layout():
    return {str(i): [cx / 1000, cy / 1000, 0.0] for i, (cx, cy) in enumerate(MARKER_PX)}


def heightfields():
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) / N + 0.5 / N
    soil = ((xx > .2) & (xx < .8) & (yy > .2) & (yy < .8)).astype(np.float32)
    h0 = soil * (0.0008 * _noise(20, 1) + 0.0004 * _noise(6, 2))
    t = np.linspace(0, 1, 400)
    line = np.stack([(0.35 + 0.05 * np.sin(2 * np.pi * 1.2 * t)) * N, (0.30 + 0.36 * t) * N], 1).astype(np.int32)
    mask = np.full((N, N), 255, np.uint8)
    cv2.polylines(mask, [line], False, 0, 1)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5) / N
    gully = 0.012 * np.exp(-(dist / 0.015) ** 2) * np.clip((yy - .30) / .05, 0, 1) * np.clip((.66 - yy) / .05, 0, 1)
    collapse = 0.020 * np.clip(1 - (np.hypot(xx - .62, yy - .50) / .035) ** 2, 0, None)
    mound = 0.006 * np.clip(1 - (np.hypot(xx - .38, yy - .72) / .06) ** 2, 0, None)
    return h0.astype(np.float32), (h0 - gully - collapse + mound).astype(np.float32)


def texture():
    rng = np.random.default_rng(5)
    mod = 1 + 0.22 * _noise(40, 3) + 0.18 * _noise(10, 4) + 0.12 * _noise(3, 6)
    tex = np.array([105, 80, 58], np.float32)[None, None] * mod[..., None]
    border = np.ones((N, N), bool)
    border[200:800, 200:800] = False
    tex[border] = np.array([175, 170, 160], np.float32) * mod[border][:, None]
    tex = np.clip(tex, 0, 255).astype(np.uint8)
    for _ in range(1800):
        c = tuple(int(v) for v in rng.integers(0, N, 2))
        g = int(rng.integers(40, 230))
        cv2.circle(tex, c, int(rng.integers(2, 8)), (g + int(rng.integers(-15, 15)), g, g - int(rng.integers(0, 25))), -1)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for i, (cx, cy) in enumerate(MARKER_PX):      # array row grows with +y, so flip to keep the marker un-mirrored
        tex[cy - 40:cy + 40, cx - 40:cx + 40] = np.flipud(cv2.aruco.generateImageMarker(d, i, 80))[..., None]
    return tex


def shaded(tex, h, h0):
    gy, gx = np.gradient(h, 0.001)
    n = np.stack([-gx, -gy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    light = np.array([.45, .30, .84]); light /= np.linalg.norm(light)
    s = (0.65 + 0.35 * np.clip(n @ light, 0, 1)) / (0.65 + 0.35 * light[2])
    s = s * (1 - 6 * np.clip(h0 - h, 0, 0.02))      # eroded ground looks a bit darker
    return np.clip(tex * s[..., None], 0, 255).astype(np.float32)


def samp(img, x, y, pad="zeros"):
    g = torch.stack([x * 2 - 1, y * 2 - 1], -1).view(1, -1, 1, 2)
    return F.grid_sample(img, g, mode="bilinear", padding_mode=pad, align_corners=False)[0, :, :, 0]


def render(color, hfield, cam_pos, dev="cuda"):
    """color (3,N,N), hfield (1,1,N,N) metres. Ray-march from the camera until the ray drops below the surface."""
    c = torch.tensor(cam_pos, dtype=torch.float32, device=dev)
    z = torch.tensor([0.5, 0.5, 0.0], device=dev) - c; z = z / z.norm()
    x = torch.linalg.cross(z, torch.tensor([0., 0., 1.], device=dev)); x = x / x.norm()
    y = torch.linalg.cross(z, x)
    v, u = torch.meshgrid(torch.arange(H, device=dev) + .5, torch.arange(W, device=dev) + .5, indexing="ij")
    d = ((u - W / 2) / FOC)[..., None] * x + ((v - H / 2) / FOC)[..., None] * y + z       # (H,W,3)
    d = d / d.norm(dim=-1, keepdim=True)
    t = torch.zeros(H, W, device=dev)
    hit = torch.zeros(H, W, dtype=torch.bool, device=dev)
    for _ in range(4000):                           # 1 mm steps, up to 4 m
        t = torch.where(hit, t, t + STEP)
        p = c + d * t[..., None]
        hh = samp(hfield, p[..., 0].flatten(), p[..., 1].flatten()).view(H, W)
        inside = ((p[..., 0] >= 0) & (p[..., 0] <= 1) & (p[..., 1] >= 0) & (p[..., 1] <= 1))
        hit = hit | (inside & (p[..., 2] <= hh)) | (p[..., 2] < -0.02)
        if bool(hit.all()):
            break
    p = c + d * t[..., None]
    img = samp(color[None], p[..., 0].flatten(), p[..., 1].flatten()).view(3, H, W)
    inside = ((p[..., 0] >= 0) & (p[..., 0] <= 1) & (p[..., 1] >= 0) & (p[..., 1] <= 1)).float()
    return (img * inside + 90 * (1 - inside)).permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()


def cam_ring(n, dist, tilt0, seed, jitter):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        az = np.deg2rad(-60 + 120 * k / max(n - 1, 1) + rng.normal(0, jitter))
        el = np.deg2rad(tilt0 + EL_VAR * np.sin(1.7 * k) + rng.normal(0, jitter))
        out.append(np.array([.5, .5, 0]) + dist * np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)]))
    return out


if __name__ == "__main__":
    h0, h1 = heightfields()
    tex = texture()
    os.makedirs(OUT, exist_ok=True)
    json.dump({"markers": layout(), "config": {"cell": 0.005}}, open(f"{OUT}/layout.json", "w"))
    np.savez_compressed(f"{OUT}/truth.npz", h0=h0, h1=h1)
    dev = "cuda"
    for name, h, seed, dist, tilt in [("T0_0h", h0, 1, CAM_DIST, 42), ("T1_0.5h", h1, 2, CAM_DIST + 0.05, 45)]:
        col = torch.tensor(shaded(tex, h, h0), device=dev).permute(2, 0, 1)
        hf = torch.tensor(h, device=dev)[None, None]
        os.makedirs(f"{OUT}/{name}", exist_ok=True)
        for k, pos in enumerate(cam_ring(N_IMG, dist, tilt, seed, JITTER)):
            im = render(col, hf, pos)
            cv2.imwrite(f"{OUT}/{name}/{k:02d}.jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print("rendered", name, flush=True)
    d = h1 - h0
    a = 1e-6
    print(f"TRUTH  erosion {-d[d < -0.003].sum()*a*1000:.3f} L  deposition {d[d > 0.003].sum()*a*1000:.3f} L  max depth {-d.min()*1000:.1f} mm")
