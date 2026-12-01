# -*- coding: utf-8 -*-
"""Time-series demo: rainfall erosion on a small test slope, shown as a live monitoring board.

It reproduces the *effect* of a physical-model monitoring demo - an evolving 3D slope, a camera view, a
change map and a rate-based warning - from components the project already has: a heightfield, a DEM
difference and a camera model. Nothing here measures anything real, and the page says so on its banner.

Design note: erosion *volume* is defined first as a smooth curve with a late surge, then distributed over
fixed unit shapes (two gullies, a pit, a toe fan). That keeps the monitored rate curve readable instead of
letting the spatial parametrisation dictate it.

`build_series()` returns the whole timeline as JSON-ready objects, deterministically.
"""
import base64
import io
import time

import cv2
import numpy as np

GRID = 480
EXTENT = 0.9
CELL = EXTENT / GRID
AREA = CELL * CELL
VIEW_N = 44
DOD_N = 52
VIEW_W, VIEW_H = 360, 200
FRAMES = 90
DURATION = 90.0
V_MAX = 3.20                                   # litres of material removed at the end of the run
V_DEP = 0.18                                   # deposition as a fraction of erosion
WARNING = {"rate_mm_s": 0.85, "hold_s": 2.0}


def smoothstep(a, b, t):
    x = min(max((t - a) / (b - a), 0.0), 1.0)
    return x * x * (3 - 2 * x)


def volume_curve(t):
    """Monotone erosion volume in litres: slow wetting-out, a surge while the pit opens, then a settle."""
    knots = [(0, 0.0), (9, 0.0), (40, 0.10), (55, 0.28), (70, 0.88), (90, 1.0)]
    if t <= knots[0][0]:
        return 0.0
    for (t0, v0), (t1, v1) in zip(knots, knots[1:]):
        if t <= t1:
            return V_MAX * (v0 + (v1 - v0) * smoothstep(t0, t1, t))
    return V_MAX * knots[-1][1]


def pit_progress(t):
    return smoothstep(52.0, 74.0, t)


def smooth_field(rng, cell, shape):
    n = rng.normal(size=shape).astype(np.float32)
    k = max(3, int(cell) | 1)
    n = cv2.GaussianBlur(n, (k, k), 0)
    return n / (np.abs(n).max() + 1e-9)


def base_surface():
    g = np.linspace(-EXTENT / 2, EXTENT / 2, GRID)
    x, y = np.meshgrid(g, g)
    z = 0.10 - 0.17 * (y + EXTENT / 2) / EXTENT
    rng = np.random.default_rng(7)
    z = z + 0.0011 * smooth_field(rng, 21, (GRID, GRID)) + 0.0004 * smooth_field(rng, 5, (GRID, GRID))
    rim = (np.abs(x) > EXTENT / 2 - 0.045) | (np.abs(y) > EXTENT / 2 - 0.045)
    z = np.where(rim, z + 0.030, z)
    return x, y, z


def unit_shapes(x, y):
    """Erosion/deposition patterns normalised so their surface integral is exactly 1 m^2."""
    gully = np.zeros_like(x)
    for cx, weight, width in ((-0.16, 1.0, 0.062), (0.11, 0.66, 0.050)):
        meander = 0.035 * np.sin(2 * np.pi * (y / EXTENT + 0.35))
        band = np.exp(-((x - cx - meander) / width) ** 2)
        head = np.clip((y + EXTENT / 2) / (EXTENT * 0.78), 0, 1)
        gully += weight * band * head
    pit = np.clip(1 - (np.hypot(x - 0.26, y - 0.03) / 0.095) ** 2, 0, None)
    fan = np.clip(1 - (np.hypot(x - 0.01, y - 0.34) / 0.24) ** 2, 0, None)
    soil = (np.abs(x) < EXTENT / 2 - 0.05) & (np.abs(y) < EXTENT / 2 - 0.05)
    out = {}
    for name, f in (("gully", gully), ("pit", pit), ("fan", fan)):
        f = np.where(soil, f, 0.0)
        out[name] = f / max(float(f.sum() * AREA), 1e-12)
    return out, soil


def textured_color(x, y):
    rng = np.random.default_rng(11)
    m = (1 + 0.30 * smooth_field(rng, 41, (GRID, GRID)) + 0.22 * smooth_field(rng, 9, (GRID, GRID))
         + 0.10 * smooth_field(rng, 3, (GRID, GRID)))
    base = np.array([118, 90, 64], np.float32)
    col = base[None, None, :] * m[..., None]
    rim = (np.abs(x) > EXTENT / 2 - 0.045) | (np.abs(y) > EXTENT / 2 - 0.045)
    col[rim] = np.array([176, 172, 165], np.float32) * (0.88 + 0.12 * m[rim])[:, None]
    return np.clip(col, 0, 255).astype(np.float32)


class Renderer:
    def __init__(self, eye, target, focal, width, height):
        self.eye = np.asarray(eye, np.float64)
        z = np.asarray(target, np.float64) - self.eye
        z /= np.linalg.norm(z)
        x = np.cross(z, np.array([0.0, 0.0, 1.0]))
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        self.axes = (x, y, z)
        self.focal, self.w, self.h = focal, width, height

    def rays(self):
        x, y, z = self.axes
        u = (np.arange(self.w) + 0.5 - self.w / 2) / self.focal
        v = (np.arange(self.h) + 0.5 - self.h / 2) / self.focal
        uu, vv = np.meshgrid(u, v)
        d = uu[..., None] * x + vv[..., None] * y + z
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def render(self, height, color, base_z=-0.26, rock=True, sky=(86, 94, 104)):
        """Render the scene as a **solid block**: soil top surface plus rock sides and base.

        Treating the object as a volume rather than a single surface matters for two reasons: the board's 3D
        panel should read as a geological block, and the reconstruction backend needs images of a solid body
        (a sheet reconstructs into a sheet, with the background dragged along).
        """
        import torch
        import torch.nn.functional as F
        device = "cuda" if torch.cuda.is_available() else "cpu"
        hf = torch.tensor(height, dtype=torch.float32, device=device)[None, None]
        col = torch.tensor(color, dtype=torch.float32, device=device).permute(2, 0, 1)
        d = torch.tensor(self.rays(), dtype=torch.float32, device=device).view(-1, 3)
        c = torch.tensor(self.eye, dtype=torch.float32, device=device)

        def sample(px, py):
            gx = (px / EXTENT + 0.5) * 2 - 1
            gy = (py / EXTENT + 0.5) * 2 - 1
            grid = torch.stack([gx, gy], -1).view(1, -1, 1, 2)
            return F.grid_sample(hf, grid, mode="bilinear", padding_mode="border",
                                 align_corners=False)[0, 0, 0]

        t = torch.zeros(self.h * self.w, device=device)
        t_hit = torch.full((self.h * self.w,), 1e9, device=device)
        seen = torch.zeros(self.h * self.w, dtype=torch.bool, device=device)
        for _ in range(900):
            p = c + d * t[:, None]
            hh = sample(p[:, 0], p[:, 1])
            inside = (p[:, 0].abs() <= EXTENT / 2) & (p[:, 1].abs() <= EXTENT / 2)
            in_body = inside & (p[:, 2] <= hh) & (p[:, 2] >= base_z)
            m = (~seen) & in_body
            seen = seen | m
            t_hit = torch.where(m, t, t_hit)
            t = torch.where(seen, t, t + 0.004)
            if bool(seen.all()):
                break

        t = t_hit
        p = c + d * t[:, None]
        miss = ~torch.isfinite(t) | (t > 1e8)
        p = torch.where(miss[:, None], torch.zeros_like(p), p)
        eps = 2.5 * CELL
        h0 = sample(p[:, 0], p[:, 1])
        dhx = (sample(p[:, 0] + eps, p[:, 1]) - h0) / eps
        dhy = (sample(p[:, 0], p[:, 1] + eps) - h0) / eps
        n = torch.stack([-dhx, -dhy, torch.ones_like(dhx)], -1)
        n = n / torch.linalg.norm(n, dim=-1, keepdim=True)
        light = torch.tensor([-0.42, -0.48, 0.77], dtype=torch.float32, device=device)
        light = light / light.norm()
        top_shade = 0.42 + 0.58 * torch.clamp(n @ light, 0, 1)

        gx = ((p[:, 0] / EXTENT + 0.5) * 2 - 1).clamp(-1, 1).view(1, -1, 1)
        gy = ((p[:, 1] / EXTENT + 0.5) * 2 - 1).clamp(-1, 1).view(1, -1, 1)
        top_tex = F.grid_sample(col[None], torch.stack([gx, gy], -1).view(1, -1, 1, 2),
                                mode="bilinear", padding_mode="border", align_corners=False)[0, :, :, 0]

        # rock side: horizontal strata banding, darker with depth
        depth = (h0 - p[:, 2])                                   # how far below the top surface
        band = torch.sin(depth * 220.0) * 0.5 + 0.5
        rock_col = torch.stack([
            torch.full_like(band, 150), torch.full_like(band, 146), torch.full_like(band, 138)])
        rock_col = rock_col * (0.72 + 0.22 * band) * torch.clamp(1.0 + depth * 1.6, 0.55, 1.0)
        side_shade = torch.clamp(0.62 + 0.38 * (d.view(-1, 3)[:, 2] * -1), 0.5, 1.0)
        rock_col = rock_col * side_shade[None, :]

        is_top = (depth < 0.004) & ~miss
        img = torch.where(is_top[None, :], top_tex * top_shade[None, :], rock_col)
        if not rock:
            img = torch.where(is_top[None, :], top_tex * top_shade[None, :],
                              torch.zeros_like(top_tex))
        sky_t = torch.tensor(sky, dtype=torch.float32, device=device)[:, None]
        img = torch.where(miss[None, :], sky_t, img)
        return img.clamp(0, 255).byte().cpu().numpy().reshape(3, self.h, self.w).transpose(1, 2, 0)


def _png_b64(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_series(frames=FRAMES, with_views=True, view_every=6):
    x, y, z0 = base_surface()
    tex = textured_color(x, y)
    shapes, soil = unit_shapes(x, y)
    xs = np.linspace(-EXTENT / 2, EXTENT / 2, VIEW_N)
    step = (GRID - 1) // (VIEW_N - 1)
    di = (GRID - 1) // (DOD_N - 1)
    renderer = Renderer(eye=(1.18, -1.05, 1.52), target=(0.0, -0.05, 0.0), focal=290,
                        width=VIEW_W, height=VIEW_H) if with_views else None

    out = {"frames": [], "meta": {}, "warning": None}
    volumes = []
    for k in range(frames):
        t = DURATION * k / (frames - 1)
        vol = volume_curve(t)                                   # litres, erosion
        dep = V_DEP * vol
        p = pit_progress(t)
        shape = 0.72 * shapes["gully"] + 0.28 * p * shapes["pit"]
        if shape.sum() == 0:
            shape = shapes["gully"]
        d_m = (vol / 1000.0) * shape + (dep / 1000.0) * shapes["fan"]
        h = z0 - d_m
        dod = (h - z0) * 1000.0

        erosion = np.clip(-dod, 0, None)
        deposit = np.clip(dod, 0, None)
        frame = {
            "t": round(t, 2),
            "z": np.round(h[::step, ::step][:VIEW_N, :VIEW_N], 5).tolist(),
            "dod": np.round(dod[::di, ::di][:DOD_N, :DOD_N], 2).tolist(),
            "m": {
                "ero": round(float(erosion[soil].sum() * AREA), 3),
                "dep": round(float(deposit[soil].sum() * AREA), 3),
                "max": round(float(-dod[soil].min()), 2),
                "u95": round(float(-np.percentile(dod[soil], 2)), 2),
                "cover": round(float((np.abs(dod[soil]) > 3.0).mean() * 100), 2),
                "pit": round(float(p), 3),
                "vol": round(vol, 3),
            },
        }
        if renderer is not None and k % view_every == 0:
            frame["view"] = _png_b64(renderer.render(h, tex))
        out["frames"].append(frame)
        volumes.append(vol)

    dt = DURATION / (frames - 1)
    rate = np.gradient(np.array(volumes), dt)
    rate = np.convolve(np.pad(rate, 1, mode="edge"), np.array([0.2, 0.6, 0.2]), "valid")
    depth = np.array([f["m"]["max"] for f in out["frames"]])          # mm, cumulative scour depth
    rate_mm = np.gradient(depth, dt)
    rate_mm = np.convolve(np.pad(rate_mm, 1, mode="edge"), np.array([0.2, 0.6, 0.2]), "valid")
    for i, f in enumerate(out["frames"]):
        f["m"]["rate"] = round(float(rate[i]), 4)
        f["m"]["rate_mm"] = round(float(rate_mm[i]), 3)

    trig, hold = None, 0.0
    for f in out["frames"]:
        if f["m"]["rate_mm"] >= WARNING["rate_mm_s"]:
            hold += dt
            if hold >= WARNING["hold_s"] - 1e-9:
                trig = f["t"]
                break
        else:
            hold = 0.0
    out["warning"] = {"rule": WARNING, "time": trig}
    out["t"] = [f["t"] for f in out["frames"]]
    out["ero"] = [f["m"]["vol"] for f in out["frames"]]
    out["rate"] = [round(float(r), 4) for r in rate]
    out["cum_mm"] = [f["m"]["max"] for f in out["frames"]]
    out["rate_mm"] = [f["m"]["rate_mm"] for f in out["frames"]]
    out["meta"] = {"duration": DURATION, "frames": frames, "extent": EXTENT,
                   "view_n": VIEW_N, "dod_n": DOD_N, "cell_mm": round(CELL * 1000, 2),
                   "vmax": V_MAX, "start": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "scenario": "样本方案 B · 中等雨强",
                   "phases": [{"from": 0, "to": 9, "name": "降雨入渗 · 坡面润湿",
                               "sub": "坡面初始形貌，标志清晰可见"},
                              {"from": 9, "to": 52, "name": "分散产流 · 细沟发育",
                               "sub": "坡面汇流，细沟逐渐连通"},
                              {"from": 52, "to": 72, "name": "局部坍塌 · 坡脚堆积",
                               "sub": "冲沟下切，坍塌坑张开"},
                              {"from": 72, "to": DURATION, "name": "趋于稳定 · 坡形重塑",
                               "sub": "雨强回落，坡面形态调整"}]}
    return out


if __name__ == "__main__":
    import json
    import os
    t0 = time.time()
    s = build_series()
    print("built", len(s["frames"]), "frames in", round(time.time() - t0, 1), "s")
    print("ero", max(s["ero"]), "L; peak rate", max(s["rate"]), "L/s; peak mm/s", max(s["rate_mm"]), "; warning at", s["warning"]["time"])
    p = r"D:\cup claude use\workspace\video_probe\series.json"
    json.dump(s, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("json", round(os.path.getsize(p) / 1e6, 2), "MB")
    from PIL import Image
    for idx in (0, 24, 48, 60, 72, 84):
        f = s["frames"][idx]
        if "view" in f:
            Image.open(io.BytesIO(base64.b64decode(f["view"].split(",", 1)[1]))).save(
                rf"D:\cup claude use\workspace\video_probe\v_{idx:02d}.png")
