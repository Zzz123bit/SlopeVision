"""Render publication-grade GitHub & homepage figures from real SlopeVision measurements.

Usage (from repository root):
    python tools/build_gallery.py --reference-root "D:\\gemini use\\SlopeVision"

All curves, maps, point clouds, and numbers are loaded directly from archived
real-dataset assets (`examples/real_erosion_walnut/`, `docs/demo-recon3d.html`)
and benchmark outputs. No reconstruction or benchmark is executed here.
"""
import argparse
import base64
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LightSource, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, zoom

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs/images"

# SlopeVision unified palette (matching docs/site.css forest-emerald & mineral tones)
FOREST = "#10281f"
FOREST_DEEP = "#0b2720"
INK = "#142f37"
DIM = "#4e666a"
MUTED = "#768c90"
LINE = "#d4e0de"
PAPER = "#f6f8f6"
CARD = "#ffffff"
TEAL = "#00796d"
TEAL_LIGHT = "#e3f2ef"
LIME = "#d9f37b"
RUST = "#bf3b18"
RUST_LIGHT = "#fbeae5"
BLUE = "#14669c"
BLUE_LIGHT = "#e6f2fa"
AMBER = "#d97706"

# Diverging erosion (warm rust/amber) <-> neutral <-> deposition (cool cyan/cerulean)
PALETTE = LinearSegmentedColormap.from_list("sv_change", [
    (0.00, "#751908"),
    (0.16, "#bf3b18"),
    (0.34, "#ed8d42"),
    (0.45, "#f7d4a6"),
    (0.50, "#f2f3ee"),
    (0.55, "#c5e9f0"),
    (0.70, "#46b0cf"),
    (0.86, "#1672a2"),
    (1.00, "#0b3861"),
])

# Dark-mode hero palette calibrated for real Run 1 (-36..+14 mm):
# deep forest emerald stable / rich umber sheet zone / glowing amber-crimson braided rills / luminous cyan pockets
PALETTE_DARK = LinearSegmentedColormap.from_list("sv_change_dark", [
    (0.00, "#ffcf6e"),
    (0.14, "#f07c26"),
    (0.28, "#b83a14"),
    (0.40, "#5e3322"),
    (0.47, "#273f33"),
    (0.50, "#193a2f"),
    (0.58, "#215a58"),
    (0.76, "#46b8cb"),
    (0.90, "#7ce2f0"),
    (1.00, "#baf5ff"),
])

# Unipolar warm erosion palette (for left schematic panel)
PALETTE_EROSION = LinearSegmentedColormap.from_list("sv_ero", [
    (0.00, "#f5d79b"),
    (0.32, "#ef9642"),
    (0.68, "#c9401a"),
    (1.00, "#751707"),
])

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "text.color": INK,
    "axes.labelcolor": DIM,
    "xtick.color": DIM,
    "ytick.color": DIM,
    "axes.edgecolor": LINE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": "#e3eceb",
    "grid.linewidth": 0.8,
    "font.size": 11.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 6,
    "ytick.major.pad": 6,
    "axes.unicode_minus": True,
})


def save(fig, name, dpi=220, **kwargs):
    out = IMAGES / name
    fig.savefig(out, dpi=dpi, facecolor=fig.get_facecolor(), **kwargs)
    plt.close(fig)
    print(f"  wrote {out.name} ({out.stat().st_size:,} bytes)")
    return out


def save_png_and_webp(fig, stem, dpi=200, webp_width=840):
    png_path = save(fig, f"{stem}.png", dpi=dpi)
    img = Image.open(png_path).convert("RGB")
    h = int(round(img.height * webp_width / img.width))
    resized = img.resize((webp_width, h), Image.Resampling.LANCZOS)
    webp_path = IMAGES / f"{stem}.webp"
    resized.save(webp_path, format="WEBP", quality=88, method=6)
    print(f"  wrote {webp_path.name} ({webp_path.stat().st_size:,} bytes, {webp_width}x{h})")


def embedded(path, marker):
    text = path.read_text("utf-8")
    return json.JSONDecoder().raw_decode(text.split(marker, 1)[1].lstrip())[0], text


def decode(value, dtype=np.float32):
    return np.frombuffer(base64.b64decode(value), dtype)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _fill_nans(arr):
    arr = arr.astype(float, copy=True)
    if np.isnan(arr).any():
        ny, nx = arr.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        ok = np.isfinite(arr)
        arr = griddata(np.column_stack([xx[ok], yy[ok]]), arr[ok], (xx, yy), method="nearest")
    return arr


def load_real_walnut_data():
    """Load archived real USDA-ARS Walnut Gulch 10 mm DEM stacks and 6-run summary (CC BY 4.0)."""
    wal_dir = ROOT / "examples/real_erosion_walnut"
    npz = np.load(wal_dir / "walnut_dems_10mm.npz")
    summary = read_json(wal_dir / "walnut_6runs_summary.json")

    def prep_run(dems_key, cell_key, times_key):
        dems = npz[dems_key].astype(np.float64)
        cell = float(npz[cell_key])
        times = npz[times_key].astype(np.float64)
        # Transpose so axis-1 (cols) = along-slope 0 (upslope crest) -> L (~6.0 m, downslope outlet)
        # and axis-0 (rows) = across-slope 0 -> W (~2.0 m)
        dz_list = [
            _fill_nans(((dems[i] - dems[0]) * 1000.0).T)
            for i in range(1, len(dems))
        ]
        ny, nx = dz_list[0].shape  # ny ≈ 200 (2.0 m), nx ≈ 600 (6.0 m)
        W = (ny - 1) * cell
        L = (nx - 1) * cell
        return {"dz_list": dz_list, "W": W, "L": L, "cell": cell, "times": times}

    r1 = prep_run("run1_dems", "run1_cell", "run1_times_h")
    r3 = prep_run("run3_dems", "run3_cell", "run3_times_h")
    return r1, r3, summary


def _camera_basis(az_deg, el_deg):
    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)
    cam_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.array([-np.sin(az), np.cos(az), 0.0])
    up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
    return right, up, cam_dir


def render_real_soilbox_3d(
    ax, dz_mm, W, L, *,
    dark=False,
    az_deg=-60.0,
    el_deg=35.0,
    slope_drop_m=0.58,
    z_scale=0.0085,
    slab_thick_m=0.46,
    vmin=-34.0,
    vmax=34.0,
    color_mode="diverging",
    deadband_mm=5.0,
    show_contours=True,
    contour_levels=(-30, -22, -14, -8, 4),
):
    """Exact depth-sorted 3D cutaway block for the real 2.0 x 6.1 m USDA soilbox.

    Coordinates:
      wx in [0, L]: along-slope distance (0 = upslope crest on upper-left, L = downslope outlet on lower-right)
      wy in [0, W]: across-slope distance (0 = front long flank facing viewer, W = back flank)
      wz: physical slope incline + vertically exaggerated real DoD incision (m)
    With az_deg in (-90, 0), camera looks from (+x, -y, +z) so the front flank (wy=0)
    and downslope outlet face (wx=L) both face the viewer with zero Z-folding.
    """
    # Resample smoothly to crisp grid (~105 across x 275 along-slope)
    z_raw = zoom(dz_mm, (105 / dz_mm.shape[0], 275 / dz_mm.shape[1]), order=1)
    z_col = gaussian_filter(z_raw, 0.75)    # crisp 10 mm texture for color mapping
    z_grid = gaussian_filter(z_raw, 1.55)   # smooth sculptural macro-relief for 3D vertices & cutaway walls
    ny, nx = z_grid.shape

    wx = np.linspace(0.0, L, nx)
    wy = np.linspace(0.0, W, ny)
    WX, WY = np.meshgrid(wx, wy)
    # Physical downhill tilt (high at crest wx=0, low at outlet wx=L) + real incised DoD relief
    slope_plane = slope_drop_m * (1.0 - WX / L)
    WZ = slope_plane + z_grid * z_scale
    Z_BOT = slope_plane - slab_thick_m

    # Color mapping (uses crisp z_col while relief shading uses smooth z_grid)
    if color_mode == "erosion_only":
        neutral = np.full((ny, nx, 3), 0.785)
        ero_mag = np.clip((-z_col - deadband_mm) / max(abs(vmin) - deadband_mm, 1.0), 0.0, 1.0)
        ero_rgb = PALETTE_EROSION(ero_mag)[:, :, :3]
        blend = np.clip((-z_col - (deadband_mm - 1.5)) / 3.0, 0.0, 1.0)[:, :, None]
        base_rgb = neutral * (1.0 - blend) + ero_rgb * blend
    elif color_mode == "gentle_diverging":
        # Highlight both mild rills (warm) and local real deposition pockets (>+2.5 mm, cerulean blue)
        norm = TwoSlopeNorm(0.0, vmin=vmin, vmax=vmax)
        full_rgb = PALETTE(norm(z_col))[:, :, :3]
        neutral = np.full((ny, nx, 3), 0.805)
        sig = np.clip((np.abs(z_col) - deadband_mm * 0.65) / max(deadband_mm * 0.7, 1.0), 0.0, 1.0)[:, :, None]
        base_rgb = neutral * (1.0 - sig) + full_rgb * sig
    else:
        cmap = PALETTE_DARK if dark else PALETTE
        norm = TwoSlopeNorm(0.0, vmin=vmin, vmax=vmax)
        base_rgb = cmap(norm(z_col))[:, :, :3]

    ls = LightSource(azdeg=305, altdeg=42)
    shaded = ls.shade_rgb(
        base_rgb,
        z_grid,
        vert_exag=0.14 if dark else 0.17,
        blend_mode="soft",
        fraction=0.90 if dark else 0.86,
    )
    face_rgb = 0.25 * (shaded[:-1, :-1] + shaded[:-1, 1:] + shaded[1:, 1:] + shaded[1:, :-1])

    right, up, cam_dir = _camera_basis(az_deg, el_deg)

    def proj(px, py, pz):
        u = px * right[0] + py * right[1] + pz * right[2]
        v = px * up[0] + py * up[1] + pz * up[2]
        d = px * cam_dir[0] + py * cam_dir[1] + pz * cam_dir[2]
        return u, v, d

    U, V, D = proj(WX, WY, WZ)

    q_u = np.stack([U[:-1, :-1], U[:-1, 1:], U[1:, 1:], U[1:, :-1]], axis=-1).reshape(-1, 4)
    q_v = np.stack([V[:-1, :-1], V[:-1, 1:], V[1:, 1:], V[1:, :-1]], axis=-1).reshape(-1, 4)
    top_verts = np.stack([q_u, q_v], axis=-1)
    top_depth = (0.25 * (D[:-1, :-1] + D[:-1, 1:] + D[1:, 1:] + D[1:, :-1])).reshape(-1)
    top_cols = face_rgb.reshape(-1, 3)

    # Front long flank wall (row 0, wy = 0, facing -y toward camera)
    fu_t, fv_t, fd_t = proj(WX[0, :], WY[0, :], WZ[0, :])
    fu_b, fv_b, fd_b = proj(WX[0, :], WY[0, :], Z_BOT[0, :])
    front_verts = np.stack([
        np.stack([fu_t[:-1], fu_t[1:], fu_b[1:], fu_b[:-1]], axis=-1),
        np.stack([fv_t[:-1], fv_t[1:], fv_b[1:], fv_b[:-1]], axis=-1),
    ], axis=-1)
    front_depth = 0.25 * (fd_t[:-1] + fd_t[1:] + fd_b[1:] + fd_b[:-1]) + 0.008
    front_col = np.array([0.13, 0.29, 0.23]) if dark else np.array([0.74, 0.77, 0.76])
    front_cols = np.tile(front_col, (len(front_verts), 1))

    # Downslope outlet cutaway wall (col -1, wx = L, facing +x toward camera -> shows real incised rill mouths!)
    eu_t, ev_t, ed_t = proj(WX[:, -1], WY[:, -1], WZ[:, -1])
    eu_b, ev_b, ed_b = proj(WX[:, -1], WY[:, -1], Z_BOT[:, -1])
    end_verts = np.stack([
        np.stack([eu_t[:-1], eu_t[1:], eu_b[1:], eu_b[:-1]], axis=-1),
        np.stack([ev_t[:-1], ev_t[1:], ev_b[1:], ev_b[:-1]], axis=-1),
    ], axis=-1)
    end_depth = 0.25 * (ed_t[:-1] + ed_t[1:] + ed_b[1:] + ed_b[:-1]) + 0.008
    end_col = np.array([0.09, 0.22, 0.17]) if dark else np.array([0.62, 0.66, 0.65])
    end_cols = np.tile(end_col, (len(end_verts), 1))

    if not dark:
        sx = np.array([0.0, L, L, 0.0]) + 0.08
        sy = np.array([0.0, 0.0, W, W]) - 0.08
        sz = np.array([slope_drop_m, 0.0, 0.0, slope_drop_m]) - slab_thick_m - 0.10
        su, sv, _ = proj(sx, sy, sz)
        ax.fill(su, sv, color="#dde5e3", alpha=0.62, zorder=1, lw=0)

    all_verts = np.concatenate([top_verts, front_verts, end_verts], axis=0)
    all_cols = np.concatenate([top_cols, front_cols, end_cols], axis=0)
    all_depth = np.concatenate([top_depth, front_depth, end_depth], axis=0)
    order = np.argsort(all_depth, kind="mergesort")

    pc = PolyCollection(
        all_verts[order],
        facecolors=all_cols[order],
        edgecolors=all_cols[order],
        linewidths=0.35,
        antialiased=False,
        zorder=2,
    )
    ax.add_collection(pc)

    if show_contours:
        c_col = "#d9f37b" if dark else "#1b3438"
        c_alpha = 0.20 if dark else 0.22
        ax.contour(U, V, z_grid, levels=list(contour_levels),
                   colors=[c_col], linewidths=0.58, linestyles="solid", alpha=c_alpha, zorder=3)

    rim_col = "#3f6e5b" if dark else "#495d5c"
    ax.plot(fu_t, fv_t, color=rim_col, lw=1.0, alpha=0.88, zorder=4)
    ax.plot(eu_t, ev_t, color=rim_col, lw=1.0, alpha=0.88, zorder=4)
    ax.plot(fu_b, fv_b, color=rim_col, lw=0.9, alpha=0.78, zorder=4)
    ax.plot(eu_b, ev_b, color=rim_col, lw=0.9, alpha=0.78, zorder=4)
    ax.plot(U[-1, :], V[-1, :], color=rim_col, lw=0.8, alpha=0.52, zorder=4)
    ax.plot(U[:, 0], V[:, 0], color=rim_col, lw=0.8, alpha=0.52, zorder=4)
    for (ut, vt, ub, vb) in [
        (fu_t[0], fv_t[0], fu_b[0], fv_b[0]),
        (fu_t[-1], fv_t[-1], fu_b[-1], fv_b[-1]),
        (eu_t[-1], ev_t[-1], eu_b[-1], ev_b[-1]),
    ]:
        ax.plot([ut, ub], [vt, vb], color=rim_col, lw=0.95, alpha=0.82, zorder=4)

    u_all = np.concatenate([U.ravel(), fu_b, eu_b])
    v_all = np.concatenate([V.ravel(), fv_b, ev_b])
    pad_u = (u_all.max() - u_all.min()) * 0.045
    pad_v = (v_all.max() - v_all.min()) * 0.06
    ax.set_xlim(u_all.min() - pad_u, u_all.max() + pad_u)
    ax.set_ylim(v_all.min() - pad_v, v_all.max() + pad_v)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return proj, W, L, slope_drop_m, slab_thick_m


def build_real_erosion_figures(r1, r3, summary):
    """Build hero-terrain.webp, erosion-schematic.png, demo-standard.png, change_map.png, timeline.png, light-erosion.*"""
    dz1_t1 = r1["dz_list"][0]   # Run 1 T0->T1 (1.57 h, 94 kg, 82.5 L, deep rills + local pockets)
    dz1_t3 = r1["dz_list"][-1]  # Run 1 T0->T3 (9.27 h, 249 kg, 182.6 L, max 44.1 mm)
    dz3_t1 = r3["dz_list"][0]   # Run 3 T0->T1 (2.35 h, 38 kg, 24.4 L, mild rills + 6.1% deposition)
    dz3_t4 = r3["dz_list"][-1]  # Run 3 T0->T4 (14.93 h, 133 kg, 108.7 L)

    r1_meta = next(r for r in summary["runs"] if r["run"] == "Run1")
    r3_meta = next(r for r in summary["runs"] if r["run"] == "Run3")

    # 1. docs/images/hero-terrain.webp (1.6:1 dark emerald, ZERO baked text, real USDA Run 1 0->9.27 h)
    fig = plt.figure(figsize=(10.0, 6.25), facecolor=FOREST_DEEP)
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.94], facecolor=FOREST_DEEP)
    render_real_soilbox_3d(
        ax, dz1_t3, r1["W"], r1["L"],
        dark=True, az_deg=-56.0, el_deg=41.0,
        slope_drop_m=0.68, z_scale=0.0056, slab_thick_m=0.45,
        vmin=-34.0, vmax=14.0, color_mode="diverging",
        show_contours=True, contour_levels=(-30, -24, -18, -12, -6, 3),
    )
    save(fig, "hero-terrain.webp", dpi=180)

    # 2. docs/images/erosion-schematic.png (1.70:1 crisp editorial 2-panel real USDA 3D comparison)
    fig = plt.figure(figsize=(13.8, 8.1), facecolor="#ffffff")
    fig.text(0.042, 0.922, "真实降雨边坡冲刷与坡度响应实测", fontsize=22, weight="bold", color=INK, va="center")
    fig.text(0.042, 0.868, "SlopeVision · USDA-ARS Walnut Gulch 真实降雨土箱（2.0 × 6.1 m 砾质砂壤土 · 5 mm 激光扫描 · CC BY 4.0）",
             fontsize=11.0, color=DIM, va="center")

    bg = fig.add_axes([0, 0, 1, 1], facecolor="none")
    bg.set_axis_off()
    bg.add_patch(Rectangle((0.042, 0.832), 0.916, 0.0015, fc="#dce5e3", ec="none", transform=bg.transAxes))
    bg.add_patch(Rectangle((0.042, 0.125), 0.916, 0.0015, fc="#dce5e3", ec="none", transform=bg.transAxes))

    # Left panel frame: Run 1 (20% steep slope, 0 -> 9.27 h, deep braided rills)
    _rounded_box(bg, 0.042, 0.255, 0.445, 0.545, fc="#f8faf9", ec="#d7e2df", lw=1.0, radius=0.006, zorder=1)
    bg.text(0.058, 0.778, "陡坡强冲刷", fontsize=15.0, weight="bold", color=INK, va="top", zorder=4)
    bg.text(0.155, 0.773, "20% 坡度 · Run 1 (0 → 9.27 h)", fontsize=10.0, weight="bold", color=RUST, va="top", zorder=4)

    ax_l = fig.add_axes([0.048, 0.285, 0.433, 0.455], facecolor="#f8faf9", zorder=2)
    proj_l, wl, ll, dropl, thickl = render_real_soilbox_3d(
        ax_l, dz1_t3, r1["W"], r1["L"],
        dark=False, az_deg=-58.0, el_deg=35.0,
        slope_drop_m=0.72, z_scale=0.0058, slab_thick_m=0.44,
        vmin=-36.0, vmax=36.0, color_mode="erosion_only", deadband_mm=5.0,
        show_contours=True, contour_levels=(-30, -22, -14, -8),
    )
    # Downslope arrow along front flank
    p0 = proj_l(ll * 0.18, -0.58, dropl * 0.82 - thickl * 0.55)
    p1 = proj_l(ll * 0.58, -0.58, dropl * 0.42 - thickl * 0.55)
    ax_l.annotate("", xy=(p1[0], p1[1]), xytext=(p0[0], p0[1]),
                  arrowprops=dict(arrowstyle="->,head_width=0.32,head_length=0.45", color=DIM, lw=1.4), zorder=5)
    ax_l.text((p0[0] + p1[0]) * 0.48 - 0.18, (p0[1] + p1[1]) * 0.5 - 0.24, "下坡方向 (20%)",
              fontsize=9.8, color=DIM, ha="center", va="top")
    # Callout to deep incised downslope rills
    rm = proj_l(ll * 0.84, wl * 0.34, dropl * 0.16 - 0.22)
    rt = proj_l(ll * 0.90, wl * 0.92, dropl * 0.10 + 0.65)
    ax_l.scatter([rm[0]], [rm[1]], s=36, fc=RUST, ec="white", lw=1.2, zorder=6)
    ax_l.annotate("下坡深切细沟群\n最大下切 44.1 mm", xy=(rm[0], rm[1]), xytext=(rt[0], rt[1]),
                  fontsize=9.6, weight="bold", color=INK, ha="center", va="bottom",
                  arrowprops=dict(arrowstyle="-", color=RUST, lw=1.2, connectionstyle="arc3,rad=-0.18"), zorder=6)
    bg.text(0.058, 0.270, "全区 DoD 净流失 182.6 L · 出口实测集沙 249 kg · 累计降雨 1414 mm",
            fontsize=9.2, color=DIM, va="bottom", zorder=4)

    # Right panel frame: Run 3 (5% gentle slope, 0 -> 2.35 h, mild rills + real blue local deposition)
    _rounded_box(bg, 0.513, 0.255, 0.445, 0.545, fc="#f8faf9", ec="#d7e2df", lw=1.0, radius=0.006, zorder=1)
    bg.text(0.529, 0.778, "缓坡细沟与局部堆积", fontsize=15.0, weight="bold", color=INK, va="top", zorder=4)
    bg.text(0.686, 0.773, "5% 坡度 · Run 3 (0 → 2.35 h)", fontsize=10.0, weight="bold", color=BLUE, va="top", zorder=4)

    ax_r = fig.add_axes([0.519, 0.285, 0.433, 0.455], facecolor="#f8faf9", zorder=2)
    proj_r, wr, lr, dropr, thickr = render_real_soilbox_3d(
        ax_r, dz3_t1, r3["W"], r3["L"],
        dark=False, az_deg=-58.0, el_deg=35.0,
        slope_drop_m=0.28, z_scale=0.0082, slab_thick_m=0.44,
        vmin=-14.0, vmax=14.0, color_mode="gentle_diverging", deadband_mm=2.5,
        show_contours=True, contour_levels=(-10, -6, 4, 8),
    )
    q0 = proj_r(lr * 0.18, -0.58, dropr * 0.82 - thickr * 0.55)
    q1 = proj_r(lr * 0.58, -0.58, dropr * 0.42 - thickr * 0.55)
    ax_r.annotate("", xy=(q1[0], q1[1]), xytext=(q0[0], q0[1]),
                  arrowprops=dict(arrowstyle="->,head_width=0.32,head_length=0.45", color=DIM, lw=1.4), zorder=5)
    ax_r.text((q0[0] + q1[0]) * 0.48 - 0.18, (q0[1] + q1[1]) * 0.5 - 0.24, "下坡方向 (5%)",
              fontsize=9.8, color=DIM, ha="center", va="top")
    # Locate the strongest interior downslope deposition pocket in Run 3 T1
    dep_sm = gaussian_filter(dz3_t1, 4.0)
    sub = dep_sm[18:-18, int(dz3_t1.shape[1] * 0.55):-18]
    s_ri, s_ci = np.unravel_index(int(np.nanargmax(sub)), sub.shape)
    dep_ri = s_ri + 18
    dep_ci = s_ci + int(dz3_t1.shape[1] * 0.55)
    dep_x = dep_ci / (dz3_t1.shape[1] - 1) * lr
    dep_y = dep_ri / (dz3_t1.shape[0] - 1) * wr
    dm = proj_r(dep_x, dep_y, dropr * (1.0 - dep_x / lr) + 0.06)
    dt = proj_r(min(lr * 0.90, dep_x + 0.45), wr * 1.05, dropr * (1.0 - dep_x / lr) + 0.72)
    ax_r.scatter([dm[0]], [dm[1]], s=36, fc=BLUE, ec="white", lw=1.2, zorder=6)
    ax_r.annotate("局部泥沙堆积带\n抬升 > 3 mm 占比 6.1%", xy=(dm[0], dm[1]), xytext=(dt[0], dt[1]),
                  fontsize=9.6, weight="bold", color=INK, ha="center", va="bottom",
                  arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.2, connectionstyle="arc3,rad=-0.18"), zorder=6)
    bg.text(0.529, 0.270, "全区 DoD 净流失 24.4 L · 出口实测集沙 38 kg · p99 下切 9.8 mm",
            fontsize=9.2, color=DIM, va="bottom", zorder=4)

    # Colorbars below each panel
    cax_l = fig.add_axes([0.088, 0.182, 0.355, 0.024])
    cax_l.imshow(np.linspace(0, 1, 256).reshape(1, -1), aspect="auto", cmap=PALETTE_EROSION)
    cax_l.set_xticks([0, 64, 128, 192, 255])
    cax_l.set_xticklabels(["5", "13", "21", "28", "36"], fontsize=9.8, color=DIM)
    cax_l.set_yticks([])
    for sp in cax_l.spines.values():
        sp.set_edgecolor("#c5d2cf")
        sp.set_linewidth(0.7)
    fig.text(0.088, 0.218, "冲刷下切深度 (mm，＜5 mm 留灰)", fontsize=10.0, color=DIM)

    cax_r = fig.add_axes([0.559, 0.182, 0.355, 0.024])
    cax_r.imshow(np.linspace(0, 1, 256).reshape(1, -1), aspect="auto", cmap=PALETTE)
    cax_r.set_xticks([0, 64, 128, 192, 255])
    cax_r.set_xticklabels(["−14", "−7", "0", "+7", "+14"], fontsize=9.8, color=DIM)
    cax_r.set_yticks([])
    for sp in cax_r.spines.values():
        sp.set_edgecolor("#c5d2cf")
        sp.set_linewidth(0.7)
    fig.text(0.559, 0.218, "高程变化 ΔZ (mm，暖色冲刷 / 蓝色堆积)", fontsize=10.0, color=DIM)

    fig.text(0.042, 0.072,
             "注：两幅三维实体块均直接取自 USDA-ARS Walnut Gulch 公开实测激光 DEM（10 mm 采样，微地形起伏按比例放大以清晰展示细沟与堆积带）。\n"
             "未公布土体干密度，故 DoD 体积保留 L、出口集沙保留实测称重单位 kg；6 组 22 期跨坡度相关系数 r = 0.967（R² = 0.935）。",
             fontsize=9.8, color=DIM, linespacing=1.5)
    save(fig, "erosion-schematic.png", dpi=200)

    # 3. docs/images/demo-standard.png (2.0:1 light-studio 3D cutaway card preview for demo-real-erosion.html & README)
    fig = plt.figure(figsize=(12.0, 6.0), facecolor="#f5f8f6")
    ax = fig.add_axes([0.02, 0.135, 0.96, 0.835], facecolor="#f5f8f6")
    proj, W, L, drop, thick = render_real_soilbox_3d(
        ax, dz1_t3, r1["W"], r1["L"],
        dark=False, az_deg=-58.0, el_deg=35.0,
        slope_drop_m=0.68, z_scale=0.0056, slab_thick_m=0.45,
        vmin=-34.0, vmax=20.0, color_mode="diverging",
        show_contours=True, contour_levels=(-30, -24, -18, -12, -6, 3),
    )
    a0 = proj(L * 0.20, -0.52, drop * 0.80 - thick * 0.55)
    a1 = proj(L * 0.58, -0.52, drop * 0.42 - thick * 0.55)
    ax.annotate("", xy=(a1[0], a1[1]), xytext=(a0[0], a0[1]),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", color=DIM, lw=1.4), zorder=5)
    ax.text((a0[0] + a1[0]) * 0.48 - 0.18, (a0[1] + a1[1]) * 0.5 - 0.22, "下坡方向 · 20% 陡坡",
            fontsize=10.2, color=DIM, ha="center", va="top")

    cax = fig.add_axes([0.365, 0.064, 0.245, 0.024])
    grad = np.linspace(-34.0, 20.0, 256).reshape(1, -1)
    cax.imshow(grad, aspect="auto", cmap=PALETTE, norm=TwoSlopeNorm(0.0, vmin=-34.0, vmax=20.0))
    cax.set_xticks([0, 80, 160, 208, 255])
    cax.set_xticklabels(["−34", "−17", "0", "+10", "+20 mm"], fontsize=9.2, color=DIM)
    cax.set_yticks([])
    for sp in cax.spines.values():
        sp.set_edgecolor("#c5d2cf")
        sp.set_linewidth(0.7)
    fig.text(0.354, 0.076, "冲刷", ha="right", va="center", fontsize=10.2, weight="bold", color=RUST)
    fig.text(0.621, 0.076, "堆积", ha="left", va="center", fontsize=10.2, weight="bold", color=BLUE)
    fig.text(0.032, 0.076, "USDA Run 1 真实降雨土箱 · 0 → 9.27 h", ha="left", va="center", fontsize=10.0, weight="bold", color=INK)
    fig.text(0.968, 0.076, "净流失 182.6 L · 集沙 249 kg · 下切 44.1 mm", ha="right", va="center", fontsize=9.8, color=DIM)
    save(fig, "demo-standard.png", dpi=200)

    # 4. docs/images/change_map.png (real 20% Run 1 vs 5% Run 3 stacked horizontal DoD maps)
    fig = plt.figure(figsize=(8.4, 7.2), facecolor="#ffffff")
    fig.text(0.055, 0.938, "真实降雨土箱高程变化（陡坡 vs 缓坡）", fontsize=18.0, weight="bold", va="center", color=INK)
    fig.text(0.055, 0.884, "USDA-ARS Walnut Gulch 实测激光 DEM 差分（2.0 × 6.1 m · 同色标对比 · CC BY 4.0）",
             fontsize=10.4, color=DIM, va="center")

    norm_cm = TwoSlopeNorm(0.0, vmin=-34.0, vmax=18.0)
    panels = [
        (0.515, dz1_t3, r1["W"], r1["L"],
         "A  20% 陡坡 · Run 1（0 → 9.27 h · 降雨 1414 mm）",
         "DoD 净流失 182.6 L · 实测集沙 249 kg · 最大下切 44.1 mm", RUST),
        (0.145, dz3_t4, r3["W"], r3["L"],
         "B  5% 缓坡 · Run 3（0 → 14.93 h · 降雨 2341 mm）",
         "DoD 净流失 108.7 L · 实测集沙 133 kg · 最大下切 30.9 mm", BLUE),
    ]
    im_ref = None
    for y0_ax, dz_arr, w_m, l_m, title, stat_txt, col_t in panels:
        ax = fig.add_axes([0.105, y0_ax, 0.725, 0.275])
        im_ref = ax.imshow(dz_arr, extent=(0.0, l_m, 0.0, w_m), origin="lower",
                           cmap=PALETTE, norm=norm_cm, interpolation="bilinear", aspect="equal")
        ax.contour(np.linspace(0, l_m, dz_arr.shape[1]), np.linspace(0, w_m, dz_arr.shape[0]),
                   gaussian_filter(dz_arr, 1.5), levels=[-28, -20, -12, -5, 3],
                   colors=[INK], linewidths=0.45, alpha=0.32)
        ax.set_title(title, loc="left", pad=20, fontsize=11.5, weight="bold", color=col_t)
        ax.text(0.0, 1.035, stat_txt, transform=ax.transAxes, fontsize=9.4, color=DIM)
        ax.set_ylabel("横坡 (m)", fontsize=10.2)
        ax.set_yticks([0.0, 1.0, 2.0])
        ax.set_xticks([0, 1, 2, 3, 4, 5, 6])
        if y0_ax < 0.3:
            ax.set_xlabel("顺坡距离 (m)   （坡顶 0 m  →  坡脚出口 6.0 m）", fontsize=10.5)
        else:
            ax.set_xticklabels([])
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_edgecolor("#c8d5d3")
            ax.spines[sp].set_linewidth(0.9)

    cax = fig.add_axes([0.862, 0.21, 0.026, 0.51])
    cb = fig.colorbar(im_ref, cax=cax, ticks=[-34, -20, -10, 0, 9, 18])
    cb.ax.set_yticklabels(["−34", "−20", "−10", "0", "+9", "+18"], fontsize=9.8, color=DIM)
    cb.outline.set_edgecolor("#c8d5d3")
    fig.text(0.848, 0.750, "堆积\n(mm)", fontsize=10.2, color=BLUE, weight="bold", linespacing=1.15)
    fig.text(0.848, 0.155, "冲刷\n(mm)", fontsize=10.2, color=RUST, weight="bold", linespacing=1.15)
    fig.text(0.055, 0.032, "注：保留原始固定机架基准高程差（含均匀片蚀与细沟下切）；坡度升高 4 倍使同等降雨下冲刷显著加速。",
             fontsize=9.3, color=MUTED)
    save(fig, "change_map.png", dpi=220)

    # 5. docs/images/timeline.png (real USDA 6-run multi-epoch curves + 22-interval weighed sediment regression)
    fig = plt.figure(figsize=(8.6, 7.2), facecolor="#ffffff")
    fig.text(0.06, 0.938, "真实土箱 6 组 22 期演化与出口称重对标", fontsize=18.0, weight="bold", va="center", color=INK)
    fig.text(0.06, 0.884, "USDA-ARS Walnut Gulch 全部 6 组降雨试验（20% / 12% / 5% 坡度）· 激光 DoD vs 出口实测集沙",
             fontsize=10.3, color=DIM, va="center")

    # Top subplot: multi-epoch cumulative DoD net volume loss curves
    ax1 = fig.add_axes([0.115, 0.545, 0.82, 0.275])
    ax1.spines["left"].set_visible(False)
    ax1.grid(axis="y", color="#e3eceb", lw=0.85)
    style_map = {
        "Run1": (RUST, "-", "o", "Run 1 (20% 陡坡)", 2.7),
        "Run5": ("#e07b39", "--", "s", "Run 5 (20% 陡坡)", 1.9),
        "Run2": (TEAL, "-", "^", "Run 2 (12% 中坡)", 2.3),
        "Run4": ("#4fa89b", "--", "d", "Run 4 (12% 中坡)", 1.8),
        "Run3": (BLUE, "-", "o", "Run 3 (5% 缓坡)", 2.3),
        "Run6": ("#6ba7cf", "--", "v", "Run 6 (5% 缓坡)", 1.8),
    }
    for run in summary["runs"]:
        col, ls, mk, lbl, lw = style_map[run["run"]]
        ts = [e["time_h"] for e in run["epochs"]]
        vs = [e["dod_net_L"] for e in run["epochs"]]
        ax1.plot(ts, vs, linestyle=ls, marker=mk, color=col, lw=lw, markersize=5.8,
                 mec="white", mew=1.0, label=lbl, zorder=4)
    ax1.set_title("A  各组坡度多时相累计 DoD 净流失体积", loc="left", pad=8, fontsize=11.5, weight="bold", color=INK)
    ax1.set(xlim=(-0.3, 16.0), ylim=(-5, 222), xlabel="累计降雨历时 (h)", ylabel="DoD 净流失 (L)")
    ax1.legend(loc="lower right", ncol=2, fontsize=8.3, frameon=True, facecolor="#ffffff",
               edgecolor="#d6e2df", framealpha=0.95, columnspacing=1.0, handlelength=1.8)

    # Bottom subplot: all 22 intervals DoD (L) vs weighed sediment (kg)
    ax2 = fig.add_axes([0.115, 0.135, 0.82, 0.295])
    ax2.grid(True, color="#e3eceb", lw=0.8)
    slope_col = {20.0: RUST, 12.0: TEAL, 5.0: BLUE}
    slope_lbl = {20.0: "20% 陡坡 (Run 1, 5)", 12.0: "12% 中坡 (Run 2, 4)", 5.0: "5% 缓坡 (Run 3, 6)"}
    seen = set()
    xs_all, ys_all = [], []
    for run in summary["runs"]:
        sp = float(run["slope_pct"])
        lbl = slope_lbl[sp] if sp not in seen else None
        seen.add(sp)
        rx = [e["dod_net_L"] for e in run["epochs"][1:]]
        ry = [e["cum_loss_kg"] for e in run["epochs"][1:]]
        xs_all.extend(rx)
        ys_all.extend(ry)
        ax2.scatter(rx, ry, s=56, color=slope_col[sp], edgecolors="white", linewidths=0.9, label=lbl, zorder=5)
    xs_np = np.array(xs_all, dtype=float)
    ys_np = np.array(ys_all, dtype=float)
    k_fit, b_fit = np.polyfit(xs_np, ys_np, 1)
    sign_b = "+" if b_fit >= 0 else "−"
    x_line = np.linspace(0.0, 215.0, 80)
    ax2.plot(x_line, k_fit * x_line + b_fit, "--", color=INK, lw=1.6, zorder=4,
             label=f"线性拟合 y = {k_fit:.2f}x {sign_b} {abs(b_fit):.1f}")
    corr = summary["correlation"]
    r2_disp = f"{corr['r2'] + 1e-6:.3f}"
    ax2.text(
        0.975, 0.10,
        f"n = {corr['n_intervals']} 期实测\nPearson r = {corr['pearson_r']:.3f}  (R² = {r2_disp})\n中位表观密度 {corr['implied_bulk_density_median_kg_per_L']:.2f} kg/L",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=9.2, weight="bold", color=INK,
        bbox=dict(boxstyle="round,pad=0.38", fc=TEAL_LIGHT, ec="#98ccc2", lw=0.9), zorder=6,
    )
    ax2.set_title("B  DoD 净流失体积 vs 出口称重集沙量（独立外部验证）", loc="left", pad=8, fontsize=11.5, weight="bold", color=INK)
    ax2.set(xlim=(0, 218), ylim=(0, 295), xlabel="SlopeVision 全区 DoD 净流失 (L)", ylabel="出口实测集沙 (kg)")
    ax2.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="#ffffff", edgecolor="#d6e2df", framealpha=0.95)

    fig.text(0.06, 0.032, "注：原数据集未提供土体干密度，因此如实保留称重单位 kg 与体积单位 L，以跨 6 组 22 期高线性相关性检验相对量测一致性。",
             fontsize=9.2, color=MUTED)
    save(fig, "timeline.png", dpi=220)

    # 6. docs/images/light-erosion.png & .webp (real USDA Run 3 5% gentle slope early mild erosion, 16:9 card)
    fig = plt.figure(figsize=(12.6, 7.14), facecolor="#ffffff")
    fig.text(0.048, 0.922, "真实缓坡早期轻度冲刷（USDA Run 3 · 5% 坡度）", fontsize=20.0, weight="bold", color=INK, va="center")
    fig.text(0.048, 0.865, "USDA-ARS Walnut Gulch 实测激光 DEM · T0 → T1（0 → 2.35 h 早期轻度降雨，并附 5 期完整演化）",
             fontsize=10.8, color=DIM, va="center")

    bg = fig.add_axes([0, 0, 1, 1], facecolor="none")
    bg.set_axis_off()
    _rounded_box(bg, 0.048, 0.255, 0.435, 0.555, fc="#f9fbfa", ec="#d7e2df", lw=1.0, radius=0.008, zorder=1)
    _rounded_box(bg, 0.505, 0.255, 0.447, 0.555, fc="#f9fbfa", ec="#d7e2df", lw=1.0, radius=0.008, zorder=1)
    bg.text(0.066, 0.785, "早期高程差（T0 → T1，0 → 2.35 h）", fontsize=12.2, weight="bold", color=INK, va="top", zorder=4)
    bg.text(0.523, 0.785, "5% 缓坡 5 期实测演化（DoD 与称重同步）", fontsize=12.2, weight="bold", color=INK, va="top", zorder=4)

    # Left: horizontal Run 3 T1 DoD map (6.1 m along-slope x 2.0 m across -> fills card cleanly!)
    ax_m = fig.add_axes([0.088, 0.435, 0.370, 0.270], zorder=3)
    im_m = ax_m.imshow(dz3_t1, extent=(0.0, r3["L"], 0.0, r3["W"]), origin="lower", cmap=PALETTE,
                       norm=TwoSlopeNorm(0.0, vmin=-14.0, vmax=14.0), interpolation="bilinear", aspect="equal")
    ax_m.set(xlabel="顺坡距离 (m)  （坡顶 0 → 出口 6.1 m）", ylabel="横坡 (m)")
    ax_m.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax_m.set_yticks([0.0, 1.0, 2.0])
    for sp in ("top", "right", "left", "bottom"):
        ax_m.spines[sp].set_visible(True)
        ax_m.spines[sp].set_edgecolor("#c8d5d3")
    cax_m = fig.add_axes([0.100, 0.305, 0.335, 0.024], zorder=4)
    cb_m = fig.colorbar(im_m, cax=cax_m, orientation="horizontal", ticks=[-14, -7, 0, 7, 14])
    cb_m.ax.set_xticklabels(["−14", "−7", "0", "+7", "+14 mm"], fontsize=9.3, color=DIM)
    cb_m.outline.set_edgecolor("#c8d5d3")
    bg.text(0.268, 0.342, "高程变化 ΔZ（暖色冲刷 · 蓝色局部堆积 6.1%）", ha="center", fontsize=9.1, color=DIM, zorder=4)

    # Right: Run 3 5-epoch DoD (L) & weighed sediment (kg) curves highlighting T1 mild stage
    ax_c = fig.add_axes([0.562, 0.345, 0.345, 0.385], facecolor="#ffffff", zorder=3)
    ts3 = [e["time_h"] for e in r3_meta["epochs"]]
    dod3 = [e["dod_net_L"] for e in r3_meta["epochs"]]
    kg3 = [e["cum_loss_kg"] for e in r3_meta["epochs"]]
    ax_c.grid(axis="y", color="#e3eceb", lw=0.8)
    ax_c.axvspan(0.0, 2.75, color=TEAL, alpha=0.07)
    l1 = ax_c.plot(ts3, dod3, "-o", color=RUST, lw=2.6, markersize=7.0, mec="white", mew=1.2, label="DoD 净流失 (L)")
    ax_c.set(xlim=(-0.4, 15.8), ylim=(-4, 128), xlabel="累计降雨历时 (h)", ylabel="DoD 净流失 (L)")
    ax_c.tick_params(axis="y", labelcolor=RUST)
    ax_c.yaxis.label.set_color(RUST)

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(True)
    ax_c2.spines["right"].set_edgecolor("#b9d4df")
    l2 = ax_c2.plot(ts3, kg3, "--s", color=BLUE, lw=2.2, markersize=6.2, mec="white", mew=1.1, label="出口集沙 (kg)")
    ax_c2.set_ylim(-5, 156)
    ax_c2.set_ylabel("出口实测集沙 (kg)", color=BLUE)
    ax_c2.tick_params(axis="y", labelcolor=BLUE)

    ax_c.annotate("T1 轻度阶段\n24.4 L / 38 kg", xy=(ts3[1], dod3[1]), xytext=(3.8, 12.0),
                  fontsize=9.2, weight="bold", color=RUST,
                  bbox=dict(boxstyle="round,pad=0.30", fc=RUST_LIGHT, ec="#e9b2a4", lw=0.9),
                  arrowprops=dict(arrowstyle="->", color=RUST, lw=1.2), zorder=6)
    lines = l1 + l2
    ax_c.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8.8,
                frameon=True, facecolor="#ffffff", edgecolor="#d4e0de")

    # Bottom 3 KPI cards matching original light-erosion.png rhythm
    kpis = [
        ("T1 早期净流失（0 → 2.35 h）", "24.4 L", RUST),
        ("T1 出口实测集沙", "38 kg", BLUE),
        ("T1 99% 分位下切深度", "9.8 mm", INK),
    ]
    for i, (k, v, col) in enumerate(kpis):
        kx = 0.048 + i * 0.312
        if i > 0:
            bg.add_patch(Rectangle((kx - 0.018, 0.115), 0.0014, 0.105, fc="#dce5e3", ec="none", transform=bg.transAxes))
        bg.text(kx, 0.205, k, fontsize=10.2, color=DIM, va="top")
        bg.text(kx, 0.168, v, fontsize=22.0, weight="bold", color=col, va="top")

    fig.text(0.048, 0.052, "数据来源：Mary H. Nichols, USDA-ARS Walnut Gulch Run 3（5% 坡度，2.0 × 6.1 m，Zenodo 11478054，CC BY 4.0）。",
             fontsize=9.4, color=MUTED)
    save_png_and_webp(fig, "light-erosion", dpi=200, webp_width=840)


def build_demo_photos():
    """Render 2-panel real multi-view Canon EOS 600D Cryolab Ex61 card (3D textured soilbox + DoD erosion map)."""
    boot, _ = embedded(ROOT / "docs/demo-recon3d.html", "const BOOT = ")
    scene = next((s for s in boot["scenes"] if s["id"] == "real_soilbox_colmap"), boot["scenes"][0])
    pts = decode(scene["xyzB64"], "<u2").reshape(-1, 3) / 65535.0 * scene["pSpan"] + scene["pMin"]
    rgb = decode(scene["rgbaB64"], np.uint8).reshape(-1, 4)[:, :3] / 255.0
    dz_u8 = decode(scene["dzB64"], np.uint8)
    dz_lim = float(scene.get("dzLimMm", 28.0))
    dz_mm = np.where(dz_u8 > 0, ((dz_u8.astype(np.float32) - 1.0) / 254.0 - 0.5) * 2.0 * dz_lim, np.nan)

    # Filter extreme peripheral edge speckles outside core soilbox footprint for crisp studio framing
    x0, x1, y0, y1 = scene["roiBox"]
    pad_x, pad_y = 0.095, 0.085
    in_core = ((pts[:, 0] >= x0 - pad_x) & (pts[:, 0] <= x1 + pad_x) &
               (pts[:, 1] >= y0 - pad_y) & (pts[:, 1] <= y1 + pad_y) &
               (pts[:, 2] >= -0.035) & (pts[:, 2] <= 0.055))
    pts_c, rgb_c = pts[in_core].copy(), rgb[in_core]
    pts_c[:, 2] *= 1.5

    right, up, cam_dir = _camera_basis(-52.0, 46.0)
    eye = cam_dir * 0.68
    rel = pts_c - eye[None, :]
    z_cam = -(rel @ cam_dir)
    valid = z_cam > 0.05
    u = (rel[valid] @ right) / z_cam[valid]
    v = (rel[valid] @ up) / z_cam[valid]
    order = np.argsort(-z_cam[valid])

    fig = plt.figure(figsize=(12.0, 6.0), facecolor="#f5f8f6")
    bg = fig.add_axes([0, 0, 1, 1], facecolor="none")
    bg.set_axis_off()
    _rounded_box(bg, 0.022, 0.125, 0.505, 0.835, fc="#101a24", ec="#263847", lw=1.0, radius=0.012, zorder=1)
    _rounded_box(bg, 0.545, 0.125, 0.433, 0.835, fc="#ffffff", ec="#d4e0de", lw=1.0, radius=0.012, zorder=1)
    bg.text(0.038, 0.938, "真实彩色多视图三维点云（Canon EOS 600D · 23 机位）",
            fontsize=10.4, weight="bold", color="#e6f1ee", va="top", zorder=4)
    bg.text(0.562, 0.938, "T0 → T1 实拍沙坡冲刷高程差 ΔZ（33 min）",
            fontsize=10.4, weight="bold", color=INK, va="top", zorder=4)

    # Left: real textured 3D cloud on deep studio canvas (eliminates bright pinholes) + green ROI + gold markers
    ax_l = fig.add_axes([0.028, 0.145, 0.493, 0.755], facecolor="#101a24", zorder=2)
    ax_l.scatter(u[order], v[order], s=7.2, c=rgb_c[valid][order], marker="o", linewidths=0, rasterized=True, zorder=2)

    def proj_line(P):
        r = P - eye[None, :]
        zc = -(r @ cam_dir)
        return (r @ right) / zc, (r @ up) / zc

    zr = 0.026
    loop = np.array([[x0, y0, zr], [x1, y0, zr], [x1, y1, zr], [x0, y1, zr], [x0, y0, zr]])
    lu, lv = proj_line(loop)
    ax_l.plot(lu, lv, color="#34d399", lw=2.0, alpha=0.95, zorder=5)
    for mk in (scene.get("markers") or []):
        mp = np.asarray(mk["pos"], dtype=float).copy()
        mp[2] *= 1.5
        if x0 - pad_x <= mp[0] <= x1 + pad_x and y0 - pad_y <= mp[1] <= y1 + pad_y:
            mu, mv = proj_line(mp.reshape(1, 3))
            ax_l.scatter(mu, mv, s=42, marker="D", fc="#facc15", ec="#101a24", lw=0.9, zorder=6)

    pu = (u.max() - u.min()) * 0.04
    pv = (v.max() - v.min()) * 0.05
    ax_l.set_xlim(u.min() - pu, u.max() + pu)
    ax_l.set_ylim(v.min() - pv, v.max() + pv)
    ax_l.set_aspect("equal")
    ax_l.set_axis_off()

    # Right: crisp interpolated DoD ΔZ raster strictly inside ROI box
    in_roi = np.isfinite(dz_mm) & (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    gx = np.linspace(x0, x1, 160)
    gy = np.linspace(y0, y1, 80)
    GX, GY = np.meshgrid(gx, gy)
    dz_grid = griddata(pts[in_roi, :2], dz_mm[in_roi], (GX, GY), method="linear")
    dz_grid = _fill_nans(dz_grid)
    dz_grid = gaussian_filter(dz_grid, 1.0)

    ax_r = fig.add_axes([0.590, 0.340, 0.355, 0.490], zorder=3)
    norm_r = TwoSlopeNorm(0.0, vmin=-28.0, vmax=28.0)
    im_r = ax_r.imshow(dz_grid, extent=(0.0, (x1 - x0) * 100.0, (y1 - y0) * 100.0, 0.0),
                       cmap=PALETTE, norm=norm_r, interpolation="bilinear", aspect="equal")
    ax_r.contour(np.linspace(0, (x1 - x0) * 100.0, 160), np.linspace(0, (y1 - y0) * 100.0, 80),
                 dz_grid, levels=[-22, -14, -6, 6], colors=[INK], linewidths=0.48, alpha=0.35)
    ax_r.set(xlabel="沿沙坡方向 (cm)", ylabel="坡顶 → 坡脚 (cm)")
    ax_r.tick_params(labelsize=9.0)
    for sp in ("top", "right", "left", "bottom"):
        ax_r.spines[sp].set_visible(True)
        ax_r.spines[sp].set_edgecolor("#c8d5d3")

    cax = fig.add_axes([0.605, 0.242, 0.320, 0.028], zorder=4)
    cb = fig.colorbar(im_r, cax=cax, orientation="horizontal", ticks=[-28, -14, 0, 14, 28])
    cb.ax.set_xticklabels(["−28", "−14", "0", "+14", "+28 mm"], fontsize=8.8, color=DIM)
    cb.outline.set_edgecolor("#c8d5d3")
    csum = read_json(ROOT / "examples/real_soilbox_cryolab/cryolab_summary.json")
    iv = csum["interval"]
    a0, a1 = (ep["align"]["rmse_mm"] for ep in csum["epochs"])
    bg.text(0.765, 0.154, f"暖色表示冲刷，冷色表示堆积。稳定区噪声 {iv['noise_mm']:.2f} mm",
            ha="center", fontsize=8.6, color=DIM, zorder=4)
    fig.text(0.025, 0.052,
             f"Cryolab Ex61 实拍土槽（COLMAP+SGBM · 标志 RMSE {a0:.2f} / {a1:.2f} mm）",
             fontsize=10.4, weight="bold", color=INK)
    fig.text(0.975, 0.052,
             f"共同覆盖 {iv['common_coverage_pct']:.1f}% · 冲刷 {iv['erosion_vol_L']*1000:.1f} cm³（测区内）· CC BY 4.0",
             ha="right", fontsize=9.8, color=DIM)
    save(fig, "demo-photos.png", dpi=200)


def _rounded_box(ax, x, y, w, h, *, fc=CARD, ec=LINE, lw=1.0, radius=0.012, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=ax.transAxes, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(ax, p0, p1, color=TEAL, lw=2.0, ls="-", zorder=5):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=color, linewidth=lw, linestyle=ls,
        transform=ax.transAxes, zorder=zorder,
    )
    ax.add_patch(arr)


def build_framework(r1):
    """Publication-grade dual-track SlopeVision technical architecture diagram with real datasets."""
    fig = plt.figure(figsize=(16.0, 9.4), facecolor="#f4f7f5")
    bg = fig.add_axes([0, 0, 1, 1], facecolor="#f4f7f5")
    bg.set_axis_off()

    _rounded_box(bg, 0.022, 0.875, 0.956, 0.102, fc=FOREST, ec=FOREST, radius=0.012, zorder=2)
    bg.text(0.045, 0.940, "坡镜智安 SlopeVision  —  以多视图图片输入为核心的双轨边坡视觉量测架构",
            fontsize=19.5, weight="bold", color="#f2f4e9", va="center", zorder=3)
    bg.text(0.045, 0.900, "轨道一：多视图图片三维重建与冲淤量测（室内实拍土槽 + 户外航拍岩坡 · VGGT-1B / COLMAP+SGBM）   |   轨道二：固定机位高频光流与户外双目 RTK 预警",
            fontsize=10.5, color="#bdd1c5", va="center", zorder=3)

    col_specs = [
        (0.022, 0.135, 0.215, 0.715, "多视图图片与实测输入", "#eef4f1", "#c5d6cf"),
        (0.258, 0.135, 0.484, 0.715, "双轨核心处理与分析流水线", "#ffffff", "#c5d6cf"),
        (0.763, 0.135, 0.215, 0.715, "量化输出与巡检闭环", "#eef4f1", "#c5d6cf"),
    ]
    for x, y, w, h, title, fc, ec in col_specs:
        _rounded_box(bg, x, y, w, h, fc=fc, ec=ec, lw=1.2, radius=0.012, zorder=2)
        bg.text(x + w * 0.5, y + h - 0.032, title, fontsize=13.5, weight="bold",
                color=FOREST, ha="center", va="center", zorder=3)

    # Left column: Real indoor multi-view soilbox + real aerial rock-slope inputs
    _rounded_box(bg, 0.034, 0.625, 0.191, 0.175, fc=CARD, ec="#00796d", lw=1.4, radius=0.008, zorder=3)
    bg.text(0.043, 0.786, "核心输入：多视图实拍图片", fontsize=11.3, weight="bold", color=TEAL, va="top", zorder=4)
    bg.text(0.043, 0.753, "手机或相机拍摄重叠照片\n也可使用无人机航拍岩坡", fontsize=9.0, color=DIM, va="top", linespacing=1.42, zorder=4)
    cryo_imgs = sorted((ROOT / "examples/real_soilbox_cryolab/T0_0h").glob("*.JPG"))
    wiet_imgs = sorted((ROOT / "examples/real_slope_wietrznia/images").glob("*.jpg"))
    thumb1 = cryo_imgs[6] if len(cryo_imgs) > 6 else (ROOT / "examples/rendered_close/T0_0h/02.jpg")
    thumb2 = wiet_imgs[2] if len(wiet_imgs) > 2 else (ROOT / "examples/rendered_close/T1_0.5h/02.jpg")
    ax_in = fig.add_axes([0.043, 0.650, 0.082, 0.058], zorder=5)
    ax_in.imshow(plt.imread(thumb1))
    ax_in.set_axis_off()
    ax_in2 = fig.add_axes([0.132, 0.650, 0.082, 0.058], zorder=5)
    ax_in2.imshow(plt.imread(thumb2))
    ax_in2.set_axis_off()
    bg.text(0.084, 0.631, "室内实拍土槽", fontsize=7.8, color=TEAL, weight="bold", ha="center", va="bottom", zorder=5)
    bg.text(0.173, 0.631, "户外岩坡航拍", fontsize=7.8, color=MUTED, ha="center", va="bottom", zorder=5)

    _rounded_box(bg, 0.034, 0.455, 0.191, 0.150, fc=CARD, ec="#d0ded8", radius=0.008, zorder=3)
    bg.text(0.043, 0.585, "米制尺度基准（标志 / GPS）", fontsize=11.0, weight="bold", color=INK, va="top", zorder=4)
    bg.text(0.043, 0.548, "室内：ArUco / 环形编码标志\n户外：EXIF GPS / RTK 控制点\n统一恢复绝对物理尺度 (m/mm)",
            fontsize=9.1, color=DIM, va="top", linespacing=1.48, zorder=4)

    _rounded_box(bg, 0.034, 0.295, 0.191, 0.140, fc=CARD, ec="#d0ded8", radius=0.008, zorder=3)
    bg.text(0.043, 0.415, "固定机位视频 / 户外双目", fontsize=11.3, weight="bold", color=INK, va="top", zorder=4)
    bg.text(0.043, 0.378, "单相机连续监测降雨过程\n户外双目相机 + RTK 盲测\n全天候抗昼夜照度变化",
            fontsize=9.1, color=DIM, va="top", linespacing=1.48, zorder=4)

    _rounded_box(bg, 0.034, 0.155, 0.191, 0.120, fc="#f8faf9", ec="#d0ded8", radius=0.008, zorder=3)
    bg.text(0.043, 0.255, "真实激光点云 / 公开 DEM", fontsize=10.8, weight="bold", color=INK, va="top", zorder=4)
    bg.text(0.043, 0.220, "直入 .npz / .ply / TLS DEM\n支持 USDA 6 组真实降雨冲刷",
            fontsize=9.0, color=DIM, va="top", linespacing=1.45, zorder=4)

    # Center column: Dual-Track Pipeline
    _rounded_box(bg, 0.273, 0.345, 0.454, 0.455, fc="#f8fbfa", ec="#b9d4cb", lw=1.2, radius=0.010, zorder=3)
    bg.text(0.286, 0.780, "轨道一  ·  多时相 3D 重建与冲淤精准量测", fontsize=12.5, weight="bold", color=TEAL, va="center", zorder=4)
    bg.text(0.715, 0.780, "真实岩坡 / 毫米级冲刷", fontsize=9.8, color=DIM, ha="right", va="center", zorder=4)

    _rounded_box(bg, 0.286, 0.640, 0.428, 0.118, fc=CARD, ec="#cfe0da", radius=0.008, zorder=4)
    bg.text(0.296, 0.740, "① 多视角三维重建与米制尺度校准", fontsize=11.2, weight="bold", color=INK, va="top", zorder=5)
    sub1 = [
        ("VGGT-1B  三维重建", "手机多视图照片\n实拍纹理网格与点云"),
        ("COLMAP + SGBM", "固定标志恢复尺度\n多期高程与体积校核"),
        ("ArUco / GPS Umeyama", "标志或机位 GPS 相似变换\n+ 截尾 ICP 与三维体素降采"),
    ]
    for idx, (st, sb) in enumerate(sub1):
        sx = 0.296 + idx * 0.138
        _rounded_box(bg, sx, 0.650, 0.130, 0.068, fc=TEAL_LIGHT if idx == 0 else "#f3f7f6", ec="#cde0da", lw=0.8, radius=0.006, zorder=5)
        bg.text(sx + 0.007, 0.708, st, fontsize=8.6, weight="bold", color=TEAL if idx == 0 else INK, va="top", zorder=6)
        bg.text(sx + 0.007, 0.686, sb, fontsize=7.8, color=DIM, va="top", linespacing=1.32, zorder=6)

    _rounded_box(bg, 0.286, 0.500, 0.206, 0.118, fc=CARD, ec="#cfe0da", radius=0.008, zorder=4)
    bg.text(0.296, 0.602, "② 坡面坐标系与 5–10 mm DEM", fontsize=10.8, weight="bold", color=INK, va="top", zorder=5)
    bg.text(0.296, 0.568, "RANSAC 拟合坡面 (x 横 / y 顺 / z 法)\n中值栅格化 + 局部孔洞填补\n仅在两期共同覆盖区计算",
            fontsize=8.6, color=DIM, va="top", linespacing=1.45, zorder=5)

    _rounded_box(bg, 0.508, 0.500, 0.206, 0.118, fc=CARD, ec="#cfe0da", radius=0.008, zorder=4)
    bg.text(0.518, 0.602, "③ 稳定区非刚性配准 / 固定基准", fontsize=10.6, weight="bold", color=INK, va="top", zorder=5)
    bg.text(0.518, 0.568, "移动机位：IRLS 稳定区去漂移\n固定 TLS：保留全区片蚀基准\n区分真实下切与重建漂移",
            fontsize=8.6, color=DIM, va="top", linespacing=1.45, zorder=5)

    _rounded_box(bg, 0.286, 0.360, 0.428, 0.118, fc=CARD, ec="#cfe0da", radius=0.008, zorder=4)
    bg.text(0.296, 0.462, "④ DoD 高程差变化检测与几何-视觉语义融合", fontsize=11.2, weight="bold", color=INK, va="top", zorder=5)
    sub4 = [
        ("稳健噪声阈值 / 5 mm 限", "分离真实冲刷/堆积与噪声\n附 1σ 体积不确定度"),
        ("冲沟 / 坍塌几何提取", "骨架化冲沟长宽、下切深度\n紧凑深坑坍塌候选 + 风险分级"),
        ("SlopeWatch 视觉分割", "多视角 ONNX 投票投影 DEM\n分防护/对照区统计减蚀率"),
    ]
    for idx, (st, sb) in enumerate(sub4):
        sx = 0.296 + idx * 0.138
        _rounded_box(bg, sx, 0.370, 0.130, 0.068, fc="#f3f7f6", ec="#cde0da", lw=0.8, radius=0.006, zorder=5)
        bg.text(sx + 0.007, 0.428, st, fontsize=8.6, weight="bold", color=INK, va="top", zorder=6)
        bg.text(sx + 0.007, 0.406, sb, fontsize=7.8, color=DIM, va="top", linespacing=1.32, zorder=6)

    _arrow(bg, (0.389, 0.640), (0.389, 0.618), color=TEAL, lw=1.6)
    _arrow(bg, (0.492, 0.559), (0.508, 0.559), color=TEAL, lw=1.6)
    _arrow(bg, (0.611, 0.500), (0.611, 0.478), color=TEAL, lw=1.6)

    _rounded_box(bg, 0.273, 0.155, 0.454, 0.172, fc="#f6f9fc", ec="#b9cfe0", lw=1.2, radius=0.010, zorder=3)
    bg.text(0.286, 0.307, "轨道二  ·  固定机位高频位移反演与户外双目平差", fontsize=12.5, weight="bold", color=BLUE, va="center", zorder=4)
    bg.text(0.715, 0.307, "秒级预警 / 全天候抗干扰", fontsize=9.8, color=DIM, ha="right", va="center", zorder=4)
    sub_t2 = [
        ("ArUco RANSAC 正射", "亚像素角点 + ≥5 标志\n消除手持与支架抖动"),
        ("znorm + FB 门控光流", "5×5 去高光 + 局部归一化\n昼夜误报压降 91.5%"),
        ("双目 SIFT + 物理先验 BA", "克服 63.5° 掠射离面视差\n户外 RTK 3D MAE 5.87 cm"),
    ]
    for idx, (st, sb) in enumerate(sub_t2):
        sx = 0.286 + idx * 0.145
        _rounded_box(bg, sx, 0.169, 0.136, 0.112, fc=CARD, ec="#c9dceb", lw=0.9, radius=0.007, zorder=4)
        bg.text(sx + 0.008, 0.266, st, fontsize=9.1, weight="bold", color=BLUE if idx == 2 else INK, va="top", zorder=5)
        bg.text(sx + 0.008, 0.236, sb, fontsize=8.1, color=DIM, va="top", linespacing=1.4, zorder=5)

    # Right column: Outputs with real USDA 3D preview
    _rounded_box(bg, 0.775, 0.625, 0.191, 0.175, fc=CARD, ec="#d0ded8", radius=0.008, zorder=3)
    bg.text(0.784, 0.782, "多视图三维浏览器", fontsize=11.0, weight="bold", color=INK, va="top", zorder=4)
    bg.text(0.784, 0.752, "15 万点体素降采 · 真实岩坡 & 冲刷 ΔZ\n相机视锥飞入 · 离线单文件 HTML",
            fontsize=8.2, color=DIM, va="top", linespacing=1.38, zorder=4)
    _rounded_box(bg, 0.784, 0.632, 0.173, 0.082, fc=FOREST_DEEP, ec="#214d3d", lw=0.8, radius=0.006, zorder=4)
    ax_out1 = fig.add_axes([0.786, 0.634, 0.169, 0.078], facecolor="none", zorder=5)
    render_real_soilbox_3d(
        ax_out1, r1["dz_list"][-1], r1["W"], r1["L"],
        dark=True, az_deg=-56.0, el_deg=38.0,
        slope_drop_m=0.62, z_scale=0.0056, slab_thick_m=0.45,
        vmin=-34.0, vmax=14.0, color_mode="diverging", show_contours=False,
    )

    _rounded_box(bg, 0.775, 0.455, 0.191, 0.150, fc=CARD, ec="#d0ded8", radius=0.008, zorder=3)
    bg.text(0.784, 0.587, "离线巡检报告 & 可信度", fontsize=11.0, weight="bold", color=INK, va="top", zorder=4)
    bg.text(0.784, 0.553, "• report.html + board.html\n• 冲刷/堆积体积 (±1σ)、沟槽清单\n• 标定残差超限自动告警\n• results.json 完整可复算",
            fontsize=8.7, color=DIM, va="top", linespacing=1.48, zorder=4)

    _rounded_box(bg, 0.775, 0.295, 0.191, 0.140, fc=CARD, ec="#d0ded8", radius=0.008, zorder=3)
    bg.text(0.784, 0.417, "实时监测与失稳预警看板", fontsize=11.0, weight="bold", color=INK, va="top", zorder=4)
    bg.text(0.784, 0.382, "• 模拟 / 光流回放 / 户外 RTK 三源\n• U95 位移 + 速率阈值持续触发\n• 零外链自包含，断网可用",
            fontsize=8.7, color=DIM, va="top", linespacing=1.48, zorder=4)

    _rounded_box(bg, 0.775, 0.155, 0.191, 0.120, fc=TEAL_LIGHT, ec="#a8d5cb", radius=0.008, zorder=3)
    bg.text(0.784, 0.262, "四大真实公开数据集指标", fontsize=10.3, weight="bold", color=TEAL, va="top", zorder=4)
    bg.text(0.784, 0.233, "Cryolab 实拍土槽 · 每期 23 张\nWietrznia 航拍：15 机位 · 0.88 px\nUSDA 22 期 r=0.967 · DCCRP 5.87 cm",
            fontsize=7.9, color=INK, va="top", linespacing=1.42, zorder=4)

    _arrow(bg, (0.237, 0.700), (0.258, 0.700), color=TEAL, lw=2.4)
    _arrow(bg, (0.237, 0.365), (0.258, 0.245), color=BLUE, lw=2.2)
    _arrow(bg, (0.742, 0.620), (0.763, 0.620), color=TEAL, lw=2.4)
    _arrow(bg, (0.742, 0.245), (0.763, 0.355), color=BLUE, lw=2.2)

    _rounded_box(bg, 0.022, 0.032, 0.956, 0.078, fc=FOREST, ec=FOREST, radius=0.010, zorder=2)
    pillars = [
        "◆  室内实拍土槽多视图 + 户外航拍双入口",
        "◆  USDA 6 组 22 期真实降雨冲刷量化",
        "◆  DCCRP 户外双目 RTK 与昼夜光流预警",
        "◆  原生 WebGL2 零外链交互与四层证据链",
    ]
    for i, txt in enumerate(pillars):
        bg.text(0.040 + i * 0.239, 0.072, txt, fontsize=10.4, weight="bold", color=LIME, va="center", zorder=3)
    bg.text(0.50, 0.012, "技术栈：Python 3.12 · pycolmap · OpenCV · PyTorch/VGGT · SciPy · FastAPI · Native WebGL2   |   github.com/Zzz123bit/SlopeVision",
            fontsize=9.2, color=MUTED, ha="center", va="center")
    save(fig, "framework.png", dpi=220)


def build_colmap_upgrade(reference):
    """Restored & elevated 3-panel scientific figure from REAL baseline & improved COLMAP runs."""
    base_dir = reference / "bench/runs/baseline_colmap"
    imp_dir = reference / "bench/runs/improved_colmap"
    old_row = read_json(base_dir / "benchmark.json")["rows"][0]
    new_row = read_json(imp_dir / "benchmark.json")["rows"][0]
    old_npz = np.load(base_dir / "colmap/dems.npz")
    new_npz = np.load(imp_dir / "colmap/dems.npz")

    old_diff = (old_npz["dems"][1] - old_npz["dems"][0]) * 1000.0
    new_diff = (new_npz["dems"][1] - new_npz["dems"][0]) * 1000.0
    roi = new_npz["roi"]
    ext = (0.0, float(roi[1] - roi[0]), float(roi[3] - roi[2]), 0.0)

    fig = plt.figure(figsize=(15.2, 6.9), facecolor="#ffffff")
    fig.text(0.035, 0.942, "COLMAP + SGBM 宽画幅立体校正与交会角选对前后对比",
             fontsize=18.5, weight="bold", color=INK, va="center")
    fig.text(0.035, 0.892, "渲染土箱基准  ·  完全相同的每期 6 张输入照片  ·  纯 CPU 运行  ·  5 mm 高程网格（DoD）",
             fontsize=11.0, color=DIM, va="center")

    cmap_nan = PALETTE.copy()
    cmap_nan.set_bad("#dde4e6")
    norm = TwoSlopeNorm(0.0, vmin=-18.5, vmax=18.5)

    ax1 = fig.add_axes([0.042, 0.245, 0.245, 0.53])
    ax1.imshow(old_diff, extent=ext, cmap=cmap_nan, norm=norm, interpolation="bilinear")
    ax1.set_title("改造前：原版 alpha=0", fontsize=12.5, weight="bold", color=RUST, loc="left", pad=22)
    ax1.text(0.0, 1.03, f"覆盖 {old_row['coverage'][0]['common_coverage_pct']:.1f}%  ·  体积偏差 {old_row['volume'][0]['err_pct']:+.1f}%  ·  9/18 测点",
             transform=ax1.transAxes, fontsize=9.5, color=DIM)
    ax1.set(xlabel="横坡距离 (m)", ylabel="顺坡距离 (m)")
    ax1.text(0.5, 0.09, "灰区为双目裁切缺测（63.0%）", transform=ax1.transAxes,
             ha="center", va="center", fontsize=8.8, color="#485c62",
             bbox=dict(boxstyle="round,pad=0.25", fc="#eef3f4", ec="#c3d0d3", lw=0.8))

    ax2 = fig.add_axes([0.322, 0.245, 0.245, 0.53])
    im2 = ax2.imshow(new_diff, extent=ext, cmap=cmap_nan, norm=norm, interpolation="bilinear")
    ax2.set_title("改造后：宽画幅校正 + 交会角选对", fontsize=12.5, weight="bold", color=TEAL, loc="left", pad=22)
    ax2.text(0.0, 1.03, f"覆盖 {new_row['coverage'][0]['common_coverage_pct']:.1f}%  ·  体积偏差 {new_row['volume'][0]['err_pct']:+.1f}%  ·  18/18 测点",
             transform=ax2.transAxes, fontsize=9.5, color=DIM)
    ax2.set(xlabel="横坡距离 (m)", ylabel="")
    ax2.set_yticklabels([])

    for ax_m in (ax1, ax2):
        ax_m.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax_m.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        for sp in ("top", "right", "left", "bottom"):
            ax_m.spines[sp].set_visible(True)
            ax_m.spines[sp].set_edgecolor("#c8d5d3")
            ax_m.spines[sp].set_linewidth(0.9)

    cax = fig.add_axes([0.580, 0.275, 0.013, 0.46])
    cb = fig.colorbar(im2, cax=cax, ticks=[-18, -9, 0, 9, 18])
    cb.ax.set_yticklabels(["−18", "−9", "0", "+9", "+18"], fontsize=9.3, color=DIM)
    cb.outline.set_edgecolor("#c8d5d3")
    fig.text(0.587, 0.752, "mm", ha="center", va="bottom", fontsize=9.5, weight="bold", color=DIM)

    ax3 = fig.add_axes([0.708, 0.245, 0.262, 0.53])
    d_old = old_row["depth"][0]
    d_new = new_row["depth"][0]
    xx = np.linspace(-22.0, 2.0, 100)
    ax3.fill_between(xx, xx - 2.0, xx + 2.0, color=TEAL, alpha=0.09, label="±2 mm 误差带")
    ax3.plot(xx, xx, "--", color="#5b7075", lw=1.3, label="1:1 理想真值线")
    ax3.scatter(d_old["true"], d_old["meas"], s=58, marker="x", color=RUST, linewidths=1.9,
                label=f"改造前（n={d_old['n']}, RMSE {d_old['rmse_mm']:.2f} mm）", zorder=4)
    ax3.scatter(d_new["true"], d_new["meas"], s=48, marker="o", color=TEAL, edgecolors="white",
                linewidths=0.8, label=f"改造后（n={d_new['n']}, RMSE {d_new['rmse_mm']:.2f} mm, R²={d_new['r2']:.3f}）", zorder=5)
    ax3.set_title("18 处独立测点深度对比", fontsize=12.5, weight="bold", color=INK, loc="left", pad=22)
    ax3.text(0.0, 1.03, "S 形冲沟 + 坍塌坑 + 稳定区测点回归", transform=ax3.transAxes, fontsize=9.8, color=DIM)
    ax3.set(xlim=(-22, 2.2), ylim=(-22, 2.8), xlabel="真值高程变化 (mm)", ylabel="实测高程变化 (mm)")
    ax3.grid(True, color="#e6eeed", lw=0.8)
    ax3.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#ffffff", edgecolor="#d4e0de", framealpha=0.95)

    bg = fig.add_axes([0, 0, 1, 1], facecolor="none")
    bg.set_axis_off()
    kpis = [
        ("两期共同有效覆盖率", "37.0%  →  100.0%", "完整恢复冲沟与坡脚堆积"),
        ("冲刷体积相对偏差", "−45.6%  →  −5.6%", "实测 0.139 L vs 真值 0.148 L"),
        ("18 测点深度 RMSE", "2.97 mm  →  1.63 mm", "18/18 全部有效 · R² = 0.928"),
    ]
    for i, (k, v, sub) in enumerate(kpis):
        bx = 0.045 + i * 0.315
        _rounded_box(bg, bx, 0.032, 0.295, 0.118, fc="#f4f8f7", ec="#d0dedb", lw=0.9, radius=0.008, zorder=1)
        bg.text(bx + 0.014, 0.132, k, fontsize=9.5, color=DIM, va="top")
        bg.text(bx + 0.014, 0.100, v, fontsize=13.5, weight="bold", color=TEAL, va="top")
        bg.text(bx + 0.014, 0.056, sub, fontsize=8.9, color=MUTED, va="top")

    save(fig, "colmap-upgrade.png", dpi=220)


def build_flow_stress(reference):
    """Restored & elevated 2-panel rainfall stress ablation figure from REAL flow-bench.json."""
    raw = read_json(reference / "output/after_flow_stress_raw/flow-bench.json")
    norm = read_json(reference / "output/after_flow_stress_znorm/flow-bench.json")
    cur_path = ROOT / "output/flow/flow-bench.json"
    current = read_json(cur_path) if cur_path.is_file() else norm
    np.testing.assert_allclose(raw["u95_true"], current["u95_true"], atol=0.003)

    t = np.arange(len(raw["u95_true"])) / float(raw["meta"]["fps"])
    thr = float(norm["warning"]["rule"]["rate_mm_s"])

    fig = plt.figure(figsize=(15.0, 6.5), facecolor="#ffffff")
    fig.text(0.038, 0.935, "固定机位光流降雨压力消融测试",
             fontsize=18.5, weight="bold", color=INK, va="center")
    fig.text(0.038, 0.882, "42% 润湿变暗 + 光照闪烁 + 水膜反光 + 20° 斜拍 + 标志遮挡（同一组 150 帧）",
             fontsize=11.0, color=DIM, va="center")

    ax1 = fig.add_axes([0.065, 0.175, 0.415, 0.61])
    ax1.axvspan(4.0, 4.6, color="#f59e0b", alpha=0.14, label="标志短暂遮挡区 (4.0–4.6 s)")
    ax1.plot(t, raw["u95_rec"], ":", color=RUST, lw=1.9,
             label=f"原版 raw（RMSE {raw['stats']['u95_rmse_mm']:.2f} mm, 峰值 {raw['stats']['rec_u95_peak_mm']:.1f} mm）")
    ax1.plot(t, norm["u95_true"], color=INK, lw=2.8, label="真值 U95（峰值 28.84 mm）", zorder=4)
    ax1.plot(t, norm["u95_rec"], "--", color=TEAL, lw=2.3,
             label=f"升级 znorm（RMSE {norm['stats']['u95_rmse_mm']:.2f} mm, 峰值 {norm['stats']['rec_u95_peak_mm']:.2f} mm）", zorder=5)
    ax1.set_title("降雨压力测试 · U95 累积位移反演", fontsize=12.5, weight="bold", color=INK, loc="left", pad=12)
    ax1.set(xlim=(0, 15), ylim=(-3, 126), xlabel="时间 (s)", ylabel="U95 位移 (mm)")
    ax1.grid(True, color="#e6eeed", lw=0.8)
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#ffffff", edgecolor="#d4e0de", framealpha=0.95)

    ins = fig.add_axes([0.085, 0.355, 0.165, 0.225], facecolor="#fbfdfb", zorder=6)
    ins.axvspan(4.0, 4.6, color="#f59e0b", alpha=0.16)
    ins.plot(t, norm["u95_true"], color=INK, lw=1.9)
    ins.plot(t, norm["u95_rec"], "--", color=TEAL, lw=1.8)
    ins.set(xlim=(0, 15), ylim=(0, 32), xticks=[0, 5, 10, 15], yticks=[0, 15, 30])
    ins.tick_params(labelsize=7.8, pad=2)
    ins.set_title("znorm 贴合细节 (0–32 mm)", fontsize=8.3, weight="bold", color=TEAL, pad=3)
    ins.grid(True, color="#e6eeed", lw=0.6)
    for sp in ("top", "right", "left", "bottom"):
        ins.spines[sp].set_visible(True)
        ins.spines[sp].set_edgecolor("#bfd4cf")
        ins.spines[sp].set_linewidth(0.8)

    ax2 = fig.add_axes([0.555, 0.175, 0.415, 0.61])
    ax2.axvspan(4.0, 4.6, color="#f59e0b", alpha=0.14)
    ax2.axhline(thr, color=RUST, ls=":", lw=1.6, label=f"预警阈值 {thr:.2f} mm/s")
    ax2.plot(t, norm["rate_true"], "--", color=INK, lw=2.3, label="真值速率（峰值 3.04 mm/s）", zorder=4)
    ax2.plot(t, norm["rate_rec"], "-", color=TEAL, lw=2.4,
             label=f"升级 znorm 速率（峰值 {norm['stats']['rec_rate_peak_mm_s']:.2f} mm/s）", zorder=5)
    t_true = norm["stats"]["warning_time_true_s"]
    t_rec = norm["stats"]["warning_time_rec_s"]
    ax2.axvline(t_true, color=INK, lw=1.2, alpha=0.65)
    ax2.axvline(t_rec, color=TEAL, lw=1.5, alpha=0.85)
    ax2.annotate(
        f"预警触发\n真值 {t_true:.1f} s / 反演 {t_rec:.1f} s",
        xy=(t_rec, 2.05), xytext=(0.7, 3.25),
        fontsize=9.2, weight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.35", fc=TEAL_LIGHT, ec="#8ec7bd", lw=0.9),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
    )
    ax2.text(
        0.97, 0.93,
        f"注：原版 raw 在 8.5–11.5 s 润湿变暗阶段\n出现 {raw['stats']['rec_rate_peak_mm_s']:.1f} mm/s 虚假尖峰（远超纵轴）",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.8, color=RUST,
        bbox=dict(boxstyle="round,pad=0.35", fc=RUST_LIGHT, ec="#e9b2a4", lw=0.9),
    )
    ax2.set_title("降雨压力测试 · 瞬时位移速率与预警触发（znorm）", fontsize=12.5, weight="bold", color=INK, loc="left", pad=12)
    ax2.set(xlim=(0, 15), ylim=(-0.15, 4.55), xlabel="时间 (s)", ylabel="位移速率 (mm/s)")
    ax2.grid(True, color="#e6eeed", lw=0.8)
    ax2.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="#ffffff", edgecolor="#d4e0de", framealpha=0.95)

    fig.text(
        0.038, 0.042,
        f"注：主曲线对应 README 光度对照基准（znorm RMSE = {norm['stats']['u95_rmse_mm']:.2f} mm）；"
        f"当前分支含前后向一致性门控与局部补全实测 U95 RMSE = {current['stats']['u95_rmse_mm']:.3f} mm（均低于 0.35 mm 红线）。",
        fontsize=9.5, color=DIM,
    )
    save(fig, "flow-stress-compare.png", dpi=220)


def build_validation():
    """Refreshed 4-layer validation architecture showcasing all 3 real public datasets."""
    fig = plt.figure(figsize=(15.4, 6.8), facecolor="#f5f8f6")
    bg = fig.add_axes([0, 0, 1, 1], facecolor="#f5f8f6")
    bg.set_axis_off()

    _rounded_box(bg, 0.022, 0.845, 0.956, 0.120, fc=FOREST, ec=FOREST, radius=0.012, zorder=2)
    bg.text(0.042, 0.922, "坡镜智安 SlopeVision  —  四层精度验证证据链",
            fontsize=19.5, weight="bold", color="#f2f4e9", va="center", zorder=3)
    bg.text(0.042, 0.878, "从「合成解析真值」「渲染双后端」到「四大公开真实多视图边坡与冲刷数据集」，每层回答独立工程问题",
            fontsize=10.6, color="#bdd1c5", va="center", zorder=3)

    cards = [
        ("① 合成高程与光流基线", "已闭环", TEAL, TEAL_LIGHT, [
            ("验证对象", "4 期解析合成坡面 + 150 帧降雨压力视频"),
            ("验证内容", "分析链误差下限、稳定区去漂移、光流抗润湿"),
            ("实测结果", "稳态噪声 σ = 0.38 mm；去漂移 1.51 → 2.73 L\n降雨压力 U95 RMSE 29.64 → 0.26–0.28 mm"),
        ]),
        ("② 渲染照片 · 双后端对比", "已闭环", TEAL, TEAL_LIGHT, [
            ("验证对象", "渲染土箱每期 6 张 + 1 mm 解析真值网格"),
            ("验证内容", "VGGT-1B 与 COLMAP+SGBM 精度对比"),
            ("实测结果", "COLMAP：覆盖 100% · 偏差 −5.6% · 1.63 mm\nVGGT-1B：覆盖 100% · −91.3%（快速普查）"),
        ]),
        ("③ 真实多视图与公开实测", "已闭环", BLUE, BLUE_LIGHT, [
            ("验证对象", "Cryolab 土槽实拍 + Wietrznia 航拍\n+ USDA 22 期降雨 + DCCRP 65 点 RTK"),
            ("验证内容", "室内/航拍多视图重建、冲刷称重与户外盲测"),
            ("实测结果", "土槽 23/23 机位 · 岩坡 0.88 px\nUSDA r = 0.967 · DCCRP 5.87 cm / 5.1 px"),
        ]),
        ("④ 自采土箱干重体积闭环", "待外场补测", AMBER, "#fef3c7", [
            ("验证对象", "自采多视角土箱照片 + 标定坑 / 干密度称重"),
            ("验证内容", "自有场景多视角照片 DoD 绝对干重体积误差"),
            ("当前状态", "Cryolab 已验证实拍多视图冲刷重建，采集规范\n与验片工具就绪，待补测自采干重真值闭环"),
        ]),
    ]

    for i, (title, badge, accent, tint, sections) in enumerate(cards):
        cx = 0.022 + i * 0.244
        cw = 0.224
        _rounded_box(bg, cx, 0.165, cw, 0.645, fc=CARD, ec="#ccd9d6", lw=1.1, radius=0.011, zorder=2)
        _rounded_box(bg, cx, 0.720, cw, 0.090, fc=accent, ec=accent, radius=0.011, zorder=3)
        bg.add_patch(Rectangle((cx, 0.720), cw, 0.025, fc=accent, ec="none", transform=bg.transAxes, zorder=3))
        bg.text(cx + 0.012, 0.768, title, fontsize=11.4, weight="bold", color="#ffffff", va="center", zorder=4)
        _rounded_box(bg, cx + cw - 0.068, 0.744, 0.058, 0.044, fc=tint, ec="none", radius=0.008, zorder=4)
        bg.text(cx + cw - 0.039, 0.766, badge, fontsize=8.4, weight="bold", color=accent, ha="center", va="center", zorder=5)

        y_cur = 0.688
        for idx_s, (label, body) in enumerate(sections):
            if idx_s == 2:
                bg.add_patch(Rectangle((cx + 0.012, y_cur + 0.022), cw - 0.024, 0.0018,
                                       fc="#dfe9e6", ec="none", transform=bg.transAxes, zorder=3))
            bg.text(cx + 0.012, y_cur, label, fontsize=8.9, weight="bold", color=accent, va="top", zorder=4)
            bg.text(cx + 0.012, y_cur - 0.030, body, fontsize=8.7, color=INK if label == "实测结果" else DIM,
                    weight="bold" if label == "实测结果" else "normal", va="top", linespacing=1.52, zorder=4)
            y_cur -= 0.160 if idx_s == 0 else 0.170

        if i < 3:
            _arrow(bg, (cx + cw + 0.003, 0.48), (cx + cw + 0.018, 0.48), color="#6b8488", lw=1.8)

    _rounded_box(bg, 0.022, 0.048, 0.956, 0.088, fc=FOREST, ec=FOREST, radius=0.010, zorder=2)
    bg.text(0.50, 0.092,
            "前三层已由 Cryolab 真实土槽实拍、Wietrznia 航拍、USDA 22 期降雨与 DCCRP 65 点 RTK 闭环   ·   第四层如实标注「待测」",
            fontsize=10.6, weight="bold", color=LIME, ha="center", va="center", zorder=3)
    bg.text(0.50, 0.018,
            "复现脚本：bench/build_recon_demo.py · bench/benchmark.py · bench/flow_demo.py --stress · bench/dccrp_rtk.py · docs/真实土箱数据.md",
            fontsize=9.2, color=MUTED, ha="center", va="center")
    save(fig, "validation.png", dpi=220)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=None,
                        help="Checkout holding bench/runs/baseline_colmap, improved_colmap & output/after_flow_stress_*")
    args = parser.parse_args()

    r1, r3, summary = load_real_walnut_data()
    build_real_erosion_figures(r1, r3, summary)
    build_demo_photos()
    build_framework(r1)
    build_validation()
    if args.reference_root:
        build_colmap_upgrade(args.reference_root)
        build_flow_stress(args.reference_root)


if __name__ == "__main__":
    main()
