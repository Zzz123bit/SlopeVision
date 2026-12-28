# -*- coding: utf-8 -*-
"""Zero-dependency 60fps native WebGL2 multi-epoch 3D reconstruction studio for SlopeVision.

Generates self-contained interactive WebGL2 HTML viewers (with 16-bit quantised point clouds,
real-time GPU shader colouring for RGB / DoD erosion-deposition ΔZ / elevation Z / confidence,
live Z-exaggeration, real-time confidence filtering, 3D camera frustums, metric ArUco frames,
smooth fly-to-camera animations from a bottom photo strip, and WASD/orbit controls).

Used in three places:
  1. Automatically emitted as `viewer3d.html` inside every `pipeline.run()` output folder.
  2. Served interactively at `/recon` (with one-click local folder 3D reconstruction & PLY export).
  3. Built as `docs/demo-recon3d.html` for zero-dependency 60fps GitHub Pages demonstration.
"""
import base64
import json
import os

import numpy as np
from scipy.ndimage import map_coordinates

from . import dem


_SURFACE_JS = r"""
  const meshProg = makeProgram(`#version 300 es
    precision highp float;
    layout(location=0) in vec3 aPos;
    layout(location=1) in vec2 aUV;
    uniform mat4 uMVP;
    uniform float uZScale;
    out vec2 uv;
    out vec3 world;
    void main() {
      world = vec3(aPos.xy, aPos.z * uZScale);
      uv = aUV;
      gl_Position = uMVP * vec4(world, 1.);
    }`, `#version 300 es
    precision highp float;
    in vec2 uv;
    in vec3 world;
    uniform sampler2D photo;
    out vec4 color;
    void main() {
      vec3 normal = normalize(cross(dFdx(world), dFdy(world)));
      float light = .78 + .28 * max(0., dot(normal, normalize(vec3(-.45, -.5, 1.))));
      color = vec4(texture(photo, uv).rgb * light, 1.);
    }`);

  function compileSurface(m) {
    const codes = new Uint16Array(b64ToBytes(m.heightB64).buffer);
    const {width:w, height:h, origin, basis, step} = m;
    const vertices = new Float32Array(w*h*5), triangles = [];
    const tri = (a,b,c) => {
      if (!codes[a] || !codes[b] || !codes[c]) return;
      // Reject depth jumps instead of drawing a curtain across an occlusion.
      const range = Math.max(codes[a],codes[b],codes[c]) - Math.min(codes[a],codes[b],codes[c]);
      if (range * step < 5) triangles.push(a,b,c);
    };
    for (let i=0; i<codes.length; i++) {
      const x = i%w, y = Math.floor(i/w), z = (codes[i]-1)*step;
      for (let k=0; k<3; k++)
        vertices[5*i+k] = origin[k] + x*basis[0][k] + y*basis[1][k] + z*basis[2][k];
      vertices[5*i+3] = (x+.5)/w;
      vertices[5*i+4] = (y+.5)/h;
      if (x && y) {
        tri(i-w-1, i-w, i);
        tri(i-w-1, i, i-1);
      }
    }
    if (!triangles.length) return null;
    const mesh = {vao:gl.createVertexArray(), texture:gl.createTexture(), count:triangles.length, ready:false};
    gl.bindVertexArray(mesh.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0,3,gl.FLOAT,false,20,0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1,2,gl.FLOAT,false,20,12);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(triangles),gl.STATIC_DRAW);
    const image = new Image();
    image.onload = () => {
      const t = gl.TEXTURE_2D;
      gl.bindTexture(t, mesh.texture);
      gl.texImage2D(t,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,image);
      gl.texParameteri(t,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
      gl.texParameteri(t,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      gl.texParameteri(t,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
      gl.generateMipmap(t);
      mesh.ready = true;
    };
    image.src = m.texture;
    return mesh;
  }

"""


def align_free_scene_upright(pts, cameras):
    """Auto-upright a markerless reconstruction using average camera -Y (up) and +Z (forward) axes.

    Used when reconstructing arbitrary phone-photo folders without an ArUco calibration layout.
    """
    pts = np.asarray(pts, dtype=np.float32)
    if not cameras:
        center = np.median(pts, axis=0).astype(np.float32)
        pc = pts - center
        rad = float(np.percentile(np.linalg.norm(pc, axis=1), 90))
        scale = 1.4 / max(rad, 1e-4)
        return pc * scale, []

    ups = [-np.asarray(c["down"], dtype=np.float64) for c in cameras]
    fwds = [np.asarray(c["forward"], dtype=np.float64) for c in cameras]
    up_dir = np.mean(ups, axis=0)
    un = np.linalg.norm(up_dir)
    z_axis = up_dir / un if un > 1e-6 else np.array([0.0, 0.0, 1.0])

    fwd_dir = np.mean(fwds, axis=0)
    fwd_proj = fwd_dir - np.dot(fwd_dir, z_axis) * z_axis
    if np.linalg.norm(fwd_proj) < 1e-6:
        fwd_proj = np.array([1.0, 0.0, 0.0]) - z_axis[0] * z_axis
    y_axis = fwd_proj / np.linalg.norm(fwd_proj)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    R_align = np.stack([x_axis, y_axis, z_axis], axis=0).astype(np.float64)
    pts_rot = (pts @ R_align.T).astype(np.float32)
    center = np.median(pts_rot, axis=0).astype(np.float32)
    pts_c = pts_rot - center
    rad = float(np.percentile(np.linalg.norm(pts_c, axis=1), 90))
    scale = 1.45 / max(rad, 1e-4)
    pts_norm = (pts_c * scale).astype(np.float32)

    cams_out = []
    for c in cameras:
        pos = (R_align @ np.asarray(c["pos"], dtype=np.float64) - center) * scale
        cams_out.append({
            "name": c.get("name", ""),
            "thumb": c.get("thumb", ""),
            "pos": [round(float(v), 4) for v in pos],
            "right": [round(float(v), 4) for v in (R_align @ np.asarray(c["right"], dtype=np.float64))],
            "down": [round(float(v), 4) for v in (R_align @ np.asarray(c["down"], dtype=np.float64))],
            "forward": [round(float(v), 4) for v in (R_align @ np.asarray(c["forward"], dtype=np.float64))],
        })
    return pts_norm, cams_out


def write_ply_rgb(path, pts, rgb):
    """Write standard binary little-endian coloured PLY point cloud."""
    pts = np.asarray(pts, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.uint8)
    n = len(pts)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.empty(n, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr["r"], arr["g"], arr["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(header)
        f.write(arr.tobytes())


def _surface_sample(pts, budget, seed):
    """Stratify a calibrated height field, preserving measured XYZ and all attributes."""
    xy = pts[:, :2]
    span = np.ptp(xy, axis=0)
    rng = np.random.default_rng(seed)
    if min(span) < 1e-6:
        return rng.choice(len(pts), budget, replace=False)
    # One representative near the median height of each occupied cell. Never
    # project a free 3-D object onto this grid: it may have overhangs.
    pitch = np.sqrt(float(span[0]) * float(span[1]) / budget)
    ij = np.floor((xy - xy.min(axis=0)) / pitch).astype(np.int64)
    ids = ij[:, 1] * (ij[:, 0].max() + 1) + ij[:, 0]
    order = np.lexsort((pts[:, 2], ids))
    starts = np.r_[0, np.flatnonzero(np.diff(ids[order])) + 1]
    counts = np.diff(np.r_[starts, len(pts)])
    mid = starts + counts // 2
    if len(mid) >= budget:
        return order[rng.choice(mid, budget, replace=False)]
    # Fill vacancies in balanced layers, taking neighbours of each median
    # before either tail. A seed breaks ties without favouring scan order.
    offset = np.arange(len(pts)) - np.repeat(mid, counts)
    rank = 2 * np.abs(offset) - (offset < 0)
    cutoff = np.partition(rank, budget - 1)[budget - 1]
    first = np.flatnonzero(rank < cutoff)
    last = rng.choice(np.flatnonzero(rank == cutoff), budget - len(first), replace=False)
    return order[np.r_[first, last]]


def _voxel_sample(pts, budget, seed):
    """3D voxel-stratified sampling for steep cliffs and outdoor terrain with vertical relief.

    Preserves measured XYZ and all attributes while giving vertical rock faces equal visual
    density to flat ground (avoiding horizontal scan-stepping from 2D XY-only stratification).
    """
    n = len(pts)
    rng = np.random.default_rng(seed)
    if n <= budget:
        return np.arange(n)
    span = np.ptp(pts, axis=0)
    if float(span[0]) < 1e-6 or float(span[1]) < 1e-6:
        return rng.choice(n, budget, replace=False)
    # Estimate 3D voxel size from bounding surface area, then refine once toward target occupancy
    area = float(span[0] * span[1] + 0.65 * (span[0] + span[1]) * max(float(span[2]), 1e-4))
    pitch = float(np.sqrt(area / max(budget, 1))) * 0.92
    pmin = pts.min(axis=0)
    for _ in range(2):
        ijk = np.floor((pts - pmin) / max(pitch, 1e-6)).astype(np.int64)
        nx = int(ijk[:, 0].max()) + 1
        ny = int(ijk[:, 1].max()) + 1
        ids = (ijk[:, 2] * ny + ijk[:, 1]) * nx + ijk[:, 0]
        uniq_cnt = int(len(np.unique(ids)))
        if uniq_cnt <= 0:
            return rng.choice(n, budget, replace=False)
        if 0.85 * budget <= uniq_cnt <= 1.25 * budget:
            break
        pitch *= float(np.sqrt(uniq_cnt / float(budget)))
    # One random real measured point per occupied 3D voxel (blue-noise stratification avoids
    # Cartesian-lattice Moire striping on oblique terrain), then balanced fill if under budget.
    tie = rng.random(n)
    order = np.lexsort((tie, ids))
    starts = np.r_[0, np.flatnonzero(np.diff(ids[order])) + 1]
    counts = np.diff(np.r_[starts, n])
    if len(starts) >= budget:
        return order[rng.choice(starts, budget, replace=False)]
    rank = np.arange(n) - np.repeat(starts, counts)
    cutoff = np.partition(rank, budget - 1)[budget - 1]
    first = np.flatnonzero(rank < cutoff)
    last = rng.choice(np.flatnonzero(rank == cutoff), budget - len(first), replace=False)
    return order[np.r_[first, last]]


def pack_scene(
    scene_id,
    label,
    pts,
    rgb=None,
    conf=None,
    dz_mm=None,
    cameras=None,
    markers=None,
    roi_box=None,
    metrics=None,
    subtitle="",
    init_conf_pct=0,
    init_color_mode=0,
    max_points=220000,
    dz_lim_mm=22.0,
    metric_units=True,
    seed=42,
    z_gate=None,
    init_camera=None,
    voxel_sample=False,
):
    """Quantise a 3D point cloud & camera set into a compact WebGL2 scene dictionary."""
    pts = np.asarray(pts, dtype=np.float32)
    if max_points < 1:
        raise ValueError("max_points must be positive")
    valid = np.isfinite(pts).all(axis=1)
    if z_gate is not None:
        valid &= np.abs(pts[:, 2]) < z_gate
    if conf is not None:
        conf = np.asarray(conf, dtype=np.float32)
        valid &= np.isfinite(conf)
    if rgb is not None:
        rgb = np.asarray(rgb, dtype=np.uint8)
    if dz_mm is not None:
        dz_mm = np.asarray(dz_mm, dtype=np.float32)

    pts = pts[valid]
    rgb = rgb[valid] if rgb is not None else None
    conf = conf[valid] if conf is not None else None
    dz_mm = dz_mm[valid] if dz_mm is not None else None

    if len(pts) == 0:
        raise ValueError("No valid points for 3D display")
    if len(pts) > max_points:
        if voxel_sample:
            keep = _voxel_sample(pts, max_points, seed)
        elif metric_units and roi_box is not None:
            keep = _surface_sample(pts, max_points, seed)
        else:
            keep = np.random.default_rng(seed).choice(len(pts), max_points, replace=False)
        pts = pts[keep]
        if rgb is not None:
            rgb = rgb[keep]
        if conf is not None:
            conf = conf[keep]
        if dz_mm is not None:
            dz_mm = dz_mm[keep]

    n = len(pts)
    if rgb is None:
        # Fallback earthy height tint when synthetic cloud has no photo RGB
        z = pts[:, 2]
        zt = np.clip((z - np.percentile(z, 2)) / max(float(np.percentile(z, 98) - np.percentile(z, 2)), 1e-4), 0.0, 1.0)
        rgb = np.stack([
            (110 + 95 * zt),
            (86 + 78 * zt),
            (60 + 55 * zt),
        ], axis=1).clip(0, 255).astype(np.uint8)

    has_conf = conf is not None and float(np.ptp(conf)) > 1e-9
    if has_conf:
        # Equal input scores share the same percentile, regardless of file order.
        _, inverse, counts = np.unique(conf, return_inverse=True, return_counts=True)
        ranks = np.cumsum(counts) - 1
        conf_u8 = np.rint(ranks[inverse.reshape(-1)] * (255.0 / (n - 1))).astype(np.uint8)
    else:
        conf_u8 = np.full(n, 255, dtype=np.uint8)

    has_dz = dz_mm is not None and bool(np.isfinite(dz_mm).any())
    if has_dz:
        dz_clean = np.where(np.isfinite(dz_mm), dz_mm, 0.0)
        dz_norm = np.clip((dz_clean / float(dz_lim_mm)) * 0.5 + 0.5, 0.0, 1.0)
        # Reserve byte 0 for no data. Byte 128 is exactly zero change.
        dz_u8 = np.rint(1 + dz_norm * 254.0).astype(np.uint8)
        dz_u8[~np.isfinite(dz_mm)] = 0
    else:
        dz_u8 = np.full(n, 128, dtype=np.uint8)

    p_min = pts.min(axis=0).astype(np.float32)
    p_max = pts.max(axis=0).astype(np.float32)
    p_span = np.maximum(p_max - p_min, 1e-5).astype(np.float32)
    q_xyz = np.rint(np.clip((pts - p_min) / p_span * 65535.0, 0, 65535)).astype("<u2")
    rgba = np.concatenate([rgb[:, :3], conf_u8[:, None]], axis=1).astype(np.uint8)

    # Robust z colour bounds (2%..98%) for crisp elevation shading
    z_lo = float(np.percentile(pts[:, 2], 2))
    z_hi = float(np.percentile(pts[:, 2], 98))

    cam_out = []
    for c in (cameras or []):
        cam_out.append({
            "name": str(c.get("name", "")),
            "thumb": str(c.get("thumb", "")),
            "pos": [round(float(v), 4) for v in c["pos"]],
            "right": [round(float(v), 4) for v in c["right"]],
            "down": [round(float(v), 4) for v in c["down"]],
            "forward": [round(float(v), 4) for v in c["forward"]],
        })

    mk_out = []
    for m in (markers or []):
        mk_out.append({
            "id": str(m["id"]),
            "pos": [round(float(v), 4) for v in m["pos"]],
        })

    return {
        "id": str(scene_id),
        "label": str(label),
        "subtitle": str(subtitle),
        "count": int(n),
        "pMin": [float(v) for v in p_min],
        "pSpan": [float(v) for v in p_span],
        "zLo": z_lo,
        "zSpan": max(z_hi - z_lo, 1e-4),
        "dzLimMm": float(dz_lim_mm),
        "hasDz": bool(has_dz),
        "dzNoData": 0,
        "hasConf": has_conf,
        "metricUnits": bool(metric_units),
        "initConfPct": int(init_conf_pct) if has_conf else 0,
        "initColorMode": int(init_color_mode),
        "initCamera": init_camera,
        "metrics": metrics or [],
        "cameras": cam_out,
        "markers": mk_out,
        "roiBox": [round(float(v), 4) for v in roi_box] if roi_box is not None else None,
        "xyzB64": base64.b64encode(q_xyz.tobytes()).decode("ascii"),
        "rgbaB64": base64.b64encode(rgba.tobytes()).decode("ascii"),
        "dzB64": base64.b64encode(dz_u8.tobytes()).decode("ascii"),
    }


def sample_point_dz_mm(Ps_slope, dem_diff_m, roi, cell):
    """Bilinearly sample DEM elevation change (mm) at each point in slope coordinates."""
    if dem_diff_m is None or len(Ps_slope) == 0:
        return None
    x0, x1, y0, y1 = roi
    fx = (Ps_slope[:, 0] - x0) / float(cell) - 0.5
    fy = (Ps_slope[:, 1] - y0) / float(cell) - 0.5
    inside = ((Ps_slope[:, 0] >= x0) & (Ps_slope[:, 0] < x1) &
              (Ps_slope[:, 1] >= y0) & (Ps_slope[:, 1] < y1))
    vals = np.full(len(Ps_slope), np.nan, dtype=np.float32)
    if inside.any():
        # Keep gaps unknown; no attenuation by artificial zeros at the mask.
        finite = np.isfinite(dem_diff_m)
        coords = [fy[inside], fx[inside]]
        weights = map_coordinates(finite.astype(np.float32), coords, order=1, mode="nearest")
        grid = np.where(finite, dem_diff_m * 1000, 0).astype(np.float32)
        sampled = map_coordinates(grid, coords, order=1, mode="nearest")
        vals[inside] = np.where(weights >= 1 - 1e-6, sampled, np.nan)
    return vals


def build_pipeline_scenes(prep, dems, cmps, frame, roi, cfg, results, max_points=180000):
    """Build multi-epoch centred metric WebGL2 scene dicts from pipeline outputs."""
    cx = 0.5 * (roi[0] + roi[1])
    cy = 0.5 * (roi[2] + roi[3])
    shift = np.array([cx, cy, 0.0], dtype=np.float64)
    roi_box = [roi[0] - cx, roi[1] - cx, roi[2] - cy, roi[3] - cy]

    mk_list = []
    for mid, xyz in (cfg.get("markers") or {}).items():
        p_s = dem.to_slope(np.asarray(xyz, dtype=np.float64).reshape(1, 3), frame)[0] - shift
        mk_list.append({"id": str(mid), "pos": p_s.tolist()})

    scenes = []
    for i, p in enumerate(prep):
        Ps = dem.to_slope(p["board"], frame)
        Ps_c = (Ps - shift).astype(np.float32)

        cams_s = []
        for c in (p.get("cameras") or []):
            pos_s = dem.to_slope(np.asarray(c["pos"], dtype=np.float64).reshape(1, 3), frame)[0] - shift
            cams_s.append({
                "name": c.get("name", ""),
                "thumb": c.get("thumb", ""),
                "pos": pos_s.tolist(),
                "right": (np.asarray(c["right"], dtype=np.float64) @ frame["R"]).tolist(),
                "down": (np.asarray(c["down"], dtype=np.float64) @ frame["R"]).tolist(),
                "forward": (np.asarray(c["forward"], dtype=np.float64) @ frame["R"]).tolist(),
            })

        dz_mm = None
        metrics = []
        ep_info = results["epochs"][i] if results and i < len(results.get("epochs", [])) else {}
        cov = ep_info.get("dem_coverage_pct")
        if cov is not None:
            metrics.append({"k": "DEM 覆盖", "v": f"{cov:.1f}%"})
        rmse_mk = (ep_info.get("align") or {}).get("rmse_mm")
        if rmse_mk is not None:
            metrics.append({"k": "标定残差", "v": f"{rmse_mk:.2f} mm"})

        if i > 0 and i - 1 < len(cmps):
            cmp_i = cmps[i - 1]
            dz_mm = sample_point_dz_mm(Ps, cmp_i.get("diff"), roi, cfg["cell"])
            iv = results["intervals"][i - 1] if results and i - 1 < len(results.get("intervals", [])) else {}
            ero = iv.get("erosion_vol_L")
            unc = iv.get("erosion_vol_unc_L")
            if ero is not None:
                if unc is not None and unc >= 0.001:
                    metrics.append({"k": "冲刷体积", "v": f"{ero:.3f} ± {unc:.3f} L"})
                elif unc is not None:
                    metrics.append({"k": "冲刷体积", "v": f"{ero:.3f} L (±{unc * 1000:.1f} mL)"})
                else:
                    metrics.append({"k": "冲刷体积", "v": f"{ero:.3f} L"})
            if iv.get("max_depth_mm") is not None:
                metrics.append({"k": "最大下切", "v": f"{iv['max_depth_mm']:.1f} mm"})
            metrics.append({"k": "冲沟 / 坍塌", "v": f"{iv.get('n_gullies', 0)} / {iv.get('n_collapses', 0)}"})
            conf_lv = (iv.get("confidence") or {}).get("level")
            if conf_lv:
                metrics.append({"k": "可信度评级", "v": str(conf_lv)})

        backend_tag = p.get("backend") or "metric"
        infer_s = p.get("infer_sec")
        sub_parts = [f"{len(cams_s)} 机位" if cams_s else "米制点云"]
        if backend_tag != "metric":
            sub_parts.append(backend_tag.upper())
        if infer_s:
            sub_parts.append(f"{infer_s:.1f}s")
        t_h = p.get("time_h")
        if t_h is not None:
            sub_parts.append(f"t = {t_h:g} h")

        scenes.append(pack_scene(
            scene_id=f"epoch_{i}",
            label=p["name"],
            pts=Ps_c,
            rgb=p.get("colors"),
            conf=p.get("conf"),
            dz_mm=dz_mm,
            cameras=cams_s,
            markers=mk_list,
            roi_box=roi_box,
            z_gate=cfg["z_gate"],
            metrics=metrics,
            subtitle=" · ".join(sub_parts),
            init_conf_pct=0,
            init_color_mode=0,
            max_points=max_points,
            dz_lim_mm=22.0,
            metric_units=True,
        ))
        if p.get("views"):
            from .surface import build_surface
            pad = .05 * (roi_box[1] - roi_box[0])
            bounds = [roi_box[0]-pad, roi_box[1]+pad, roi_box[2]-pad, roi_box[3]+pad]
            surface = build_surface(p["views"], Ps_c, p["view_keep"], bounds=bounds)
            if surface:
                scenes[-1]["surface"] = surface
    return scenes


def render_viewer_html(
    scenes,
    title="坡镜智安 SlopeVision · 三维重建浏览器",
    back_href=None,
    back_label="← 返回演示首页",
    server_mode=False,
    default_scene_idx=None,
):
    """Render a standalone (or server-connected) native WebGL2 3D point-cloud reconstruction HTML."""
    if default_scene_idx is None:
        default_scene_idx = len(scenes) - 1 if len(scenes) > 1 else 0
    from html import escape
    title = escape(title)
    payload_json = json.dumps({
        "scenes": scenes,
        "defaultIdx": int(default_scene_idx),
        "serverMode": bool(server_mode),
    }, ensure_ascii=False).replace("<", r"\u003c").replace("<", r"\u003c")

    back_html = ""
    if back_href:
        back_html = f'<a class="nav-pill" href="{back_href}">{back_label}</a>'
    if server_mode:
        back_html = (
            '<div class="nav-row">'
            '<a class="nav-pill" href="/">← 巡检控制台</a>'
            '<a class="nav-pill" href="/live?src=dccrp">户外 RTK 看板</a>'
            '<button class="nav-pill accent" id="btn-open-quick">⚡ 一键实拍 3D 重建</button>'
            '</div>'
        )

    quick_modal = ""
    if server_mode:
        quick_modal = """
<div id="quick-modal" class="modal-bg" style="display:none">
  <div class="modal-box">
    <div class="modal-head">
      <span>⚡ 照片目录一键 3D 重建（WebGL2 实时加载）</span>
      <button id="btn-close-quick" style="padding:3px 10px">✕</button>
    </div>
    <p class="sub" style="margin:6px 0 10px">
      选择任意包含 3–12 张手机/相机照片的本地目录（支持免标志板自动扶正，或选填 ArUco <code>layout.json</code> 恢复米制尺度）。
    </p>
    <div class="qrow">
      <input id="q-folder" placeholder="粘贴照片目录路径，或点击右侧浏览…" />
      <button id="btn-q-browse">浏览…</button>
    </div>
    <div class="qgrid">
      <label>重建后端
        <select id="q-backend">
          <option value="vggt">VGGT-1B · 快速重建</option>
          <option value="colmap">COLMAP + SGBM · 多视图匹配</option>
        </select>
      </label>
      <label>最多照片数
        <input id="q-max-img" type="number" min="3" max="24" value="12" />
      </label>
      <label>初始去飞点 (%)
        <input id="q-conf" type="number" min="0" max="80" value="30" />
      </label>
      <label>ArUco 布局（可选）
        <input id="q-layout" placeholder="留空自动扶正" />
      </label>
    </div>
    <div class="qactions">
      <button id="btn-q-run" class="active">▶ 开始 3D 重建</button>
      <a id="btn-q-ply" class="nav-pill" style="display:none" download>⬇ 下载 PLY 点云</a>
      <a id="btn-q-html" class="nav-pill" style="display:none" download>⬇ 下载离线 HTML</a>
    </div>
    <pre id="q-log" class="qlog">等待选择照片目录…（也可直接点击上方标签浏览内置 COLMAP / VGGT 对比场景）</pre>
    <div id="q-fs" class="qfs" style="display:none">
      <div class="qfs-bar"><span id="q-fspath">/</span><button id="btn-q-pick" class="active">选用此目录</button></div>
      <div id="q-fslist" class="qfs-list"></div>
    </div>
  </div>
</div>
"""

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%; overflow: hidden;
    background: #090e1a; color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", Roboto, sans-serif;
  }}
  #gl {{ width: 100%; height: 100%; display: block; cursor: grab; touch-action:none; }}
  #gl:active {{ cursor: grabbing; }}

  .panel {{
    position: fixed; top: 14px; left: 14px; width: 326px; max-height: calc(100vh - 28px);
    overflow-y: auto; background: rgba(15, 23, 42, 0.87); backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(148, 163, 184, 0.22); border-radius: 14px; padding: 14px;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.5); font-size: 12px; z-index: 10;
  }}
  .panel::-webkit-scrollbar {{ width: 5px; }}
  .panel::-webkit-scrollbar-thumb {{ background: rgba(148, 163, 184, 0.28); border-radius: 99px; }}
  .panel h1 {{
    font-size: 15px; font-weight: 700; color: #f8fafc; margin-bottom: 4px;
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
  }}
  .badge {{
    font-size: 11px; padding: 2px 8px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.16); color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.35); font-weight: 600;
    font-variant-numeric: tabular-nums; white-space: nowrap;
  }}
  .sub {{ color: #94a3b8; line-height: 1.5; margin-bottom: 8px; font-size: 11.5px; }}
  .sec {{ border-top: 1px solid rgba(148, 163, 184, 0.16); padding-top: 10px; margin-top: 10px; }}
  .sec-title {{ font-size: 11.5px; color: #cbd5e1; font-weight: 600; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
  .row {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: #38bdf8; font-variant-numeric: tabular-nums; }}
  input[type="range"] {{ width: 100%; accent-color: #38bdf8; cursor: pointer; margin-bottom: 7px; }}
  .btn-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; margin-top: 4px; }}
  .scene-tabs {{ display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 5px; }}
  button {{
    background: rgba(30, 41, 59, 0.9); color: #e2e8f0; border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 8px; padding: 5px 8px; font-size: 11.5px; cursor: pointer; transition: all 0.15s;
  }}
  button:hover {{ background: rgba(51, 65, 85, 0.95); border-color: #38bdf8; }}
  button:disabled {{ opacity: 0.38; cursor: not-allowed; pointer-events: none; }}
  button.active {{ background: #0284c7; border-color: #38bdf8; color: #ffffff; font-weight: 600; }}
  button.emerald.active {{ background: #0f766e; border-color: #2dd4bf; }}
  .scene-tabs button {{ flex: 1 1 46%; padding: 4px 6px; font-size: 11px; }}

  .kpi-grid {{
    display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; margin-top: 6px;
  }}
  .kpi-cell {{
    background: rgba(30, 41, 59, 0.65); border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 8px; padding: 5px 8px;
  }}
  .kpi-cell span {{ display: block; font-size: 10px; color: #94a3b8; }}
  .kpi-cell b {{ font-size: 12.2px; color: #f1f5f9; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}

  .colorbar {{
    display: none; margin-top: 7px; padding: 6px 8px; border-radius: 8px;
    background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(148, 163, 184, 0.16);
  }}
  .colorbar.show {{ display: block; }}
  .cb-bar {{
    height: 8px; border-radius: 99px; margin: 4px 0 3px;
    background: linear-gradient(90deg, #dc2626 0%, #f97316 25%, #94a3b8 50%, #38bdf8 75%, #1d4ed8 100%);
  }}
  .cb-labels {{ display: flex; justify-content: space-between; font-size: 10px; color: #cbd5e1; font-family: ui-monospace, monospace; }}

  .top-right {{
    position: fixed; top: 14px; right: 14px; display: flex; flex-direction: column;
    align-items: flex-end; gap: 8px; z-index: 10;
  }}
  .nav-row {{ display: flex; gap: 6px; flex-wrap: wrap; justify-content: flex-end; }}
  .nav-pill {{
    display: inline-flex; align-items: center; gap: 4px; text-decoration: none;
    background: rgba(15, 23, 42, 0.84); backdrop-filter: blur(10px);
    color: #e2e8f0; border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 9px; padding: 6px 11px; font-size: 12px; cursor: pointer; transition: all 0.15s;
  }}
  .nav-pill:hover {{ border-color: #38bdf8; color: #fff; background: rgba(30, 41, 59, 0.94); }}
  .nav-pill.accent {{ background: rgba(2, 132, 199, 0.9); border-color: #38bdf8; color: #fff; font-weight: 600; }}
  .hint {{
    background: rgba(15, 23, 42, 0.82); backdrop-filter: blur(10px);
    border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 10px; padding: 8px 12px;
    font-size: 11.5px; color: #94a3b8; line-height: 1.55; pointer-events: none; text-align: right;
  }}
  .hint b {{ color: #e2e8f0; }}

  .cam-strip {{
    position: fixed; bottom: 14px; left: calc(50% + 172px); transform: translateX(-50%);
    display: flex; gap: 7px; padding: 7px 10px; max-width: calc(100vw - 384px);
    overflow-x: auto; background: rgba(15, 23, 42, 0.86); backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.22); border-radius: 12px; z-index: 10;
    scrollbar-width: thin; scrollbar-color: rgba(148, 163, 184, 0.35) transparent;
  }}
  .cam-strip::-webkit-scrollbar {{ height: 4px; }}
  .cam-strip::-webkit-scrollbar-track {{ background: transparent; }}
  .cam-strip::-webkit-scrollbar-thumb {{ background: rgba(148, 163, 184, 0.35); border-radius: 99px; }}
  @media (max-width: 860px) {{
    .cam-strip {{ left: 50%; max-width: calc(100vw - 24px); }}
    .top-right {{ top: 8px; right: 8px; left: 8px; }}
    .nav-row {{ gap: 4px; }}
    .nav-pill {{ padding: 5px 7px; font-size: 11px; }}
    .hint {{ display:none; }}
    .panel {{ top:50px; left:10px; width:calc(100vw - 20px); max-height:65vh; padding:10px; }}
    .panel.compact > :not(h1):not(.sub) {{ display:none; }}
    .panel.compact .sub {{ margin:0; }}
    #toggle-panel {{ display:block !important; }}
    #view-badge {{ display:none; }}
  }}
  .cam-strip.empty {{ display: none; }}
  .cam-item {{
    flex: 0 0 auto; width: 78px; text-align: center; cursor: pointer;
    border: 2px solid transparent; border-radius: 8px; overflow: hidden;
    background: #1e293b; transition: transform 0.15s, border-color 0.15s;
  }}
  .cam-item:hover {{ transform: translateY(-2px); border-color: #38bdf8; }}
  .cam-item.active {{ border-color: #38bdf8; box-shadow: 0 0 12px rgba(56, 189, 248, 0.35); }}
  .cam-item img {{ width: 100%; height: 48px; object-fit: cover; display: block; background: #0f172a; }}
  .cam-item span {{ display: block; font-size: 10px; padding: 2px 3px; color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

  /* Quick reconstruction modal (server mode) */
  .modal-bg {{
    position: fixed; inset: 0; background: rgba(2, 6, 23, 0.72); backdrop-filter: blur(6px);
    z-index: 40; display: flex; align-items: center; justify-content: center;
  }}
  .modal-box {{
    width: min(640px, 94vw); background: #0f172a; border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 14px; padding: 16px; box-shadow: 0 20px 60px rgba(0, 0, 0, 0.65); font-size: 12.5px;
  }}
  .modal-head {{ display: flex; justify-content: space-between; align-items: center; font-size: 14.5px; font-weight: 700; color: #f8fafc; }}
  .qrow {{ display: flex; gap: 6px; margin-bottom: 10px; }}
  .qrow input, .qgrid input, .qgrid select {{
    width: 100%; background: #1e293b; color: #f1f5f9; border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 7px; padding: 6px 9px; font-size: 12px;
  }}
  .qgrid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-bottom: 10px; }}
  .qgrid label {{ display: flex; flex-direction: column; gap: 4px; color: #cbd5e1; font-size: 11.5px; }}
  .qactions {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; }}
  .qlog {{
    background: #020617; color: #86efac; border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 8px; padding: 8px 10px; max-height: 120px; overflow: auto; font-size: 11.5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap;
  }}
  .qfs {{ margin-top: 10px; border: 1px solid rgba(148, 163, 184, 0.22); border-radius: 8px; overflow: hidden; }}
  .qfs-bar {{ display: flex; justify-content: space-between; align-items: center; padding: 6px 10px; background: #1e293b; font-size: 11.5px; }}
  .qfs-list {{ max-height: 180px; overflow: auto; background: #090e1a; }}
  .qfs-row {{ display: flex; justify-content: space-between; padding: 6px 10px; border-bottom: 1px solid rgba(148, 163, 184, 0.1); cursor: pointer; font-size: 12px; }}
  .qfs-row:hover {{ background: rgba(56, 189, 248, 0.14); }}
</style>
</head>
<body>
<canvas id="gl"></canvas>

<div class="panel">
  <h1>
    <span>坡镜智安 · 多视图重建</span>
    <button id="toggle-panel" style="display:none">展开工具</button>
    <span class="badge" id="view-badge"></span>
  </h1>
  <div class="sub" id="meta-line">加载中…</div>

  <div class="sec" id="sec-scenes">
    <div class="sec-title">
      <span>场景与重建方式</span>
      <button id="btn-cycle" style="padding:2px 7px;font-size:10.5px">▶ 场景轮播</button>
    </div>
    <div class="scene-tabs" id="scene-tabs"></div>
    <div class="kpi-grid" id="kpi-grid"></div>
  </div>

  <div class="sec">
    <div id="cloud-controls">
    <div class="row"><span>滤除低置信度飞点</span><span class="mono" id="conf-val">0%</span></div>
    <input id="conf-slider" type="range" min="0" max="90" step="1" value="0" />

    <div class="row"><span>点云像素大小</span><span class="mono" id="size-val">2.8 px</span></div>
    <input id="size-slider" type="range" min="1.0" max="8.0" step="0.2" value="2.8" />
    </div>

    <div class="row"><span>地形起伏 Z 放大</span><span class="mono" id="zscale-val">1.0×</span></div>
    <input id="zscale-slider" type="range" min="1.0" max="4.0" step="0.25" value="1.0" />

    <div class="row"><span id="count-label">当前可见点数</span><span class="mono" id="vis-pts">-</span></div>
  </div>

  <div class="sec">
    <div class="sec-title"><span>表面与点云</span></div>
    <div class="btn-grid">
      <button class="cmode" data-cmode="4" id="btn-mesh" style="grid-column:1/-1">实拍纹理网格</button>
      <button class="cmode active" data-cmode="0">原色点云</button>
      <button class="cmode" data-cmode="1" id="btn-cmode-dz">冲淤变化 ΔZ</button>
      <button class="cmode" data-cmode="2">坡面高程 Z</button>
      <button class="cmode" data-cmode="3">置信度热力图</button>
    </div>
    <div class="colorbar" id="dz-legend">
      <div class="row" style="margin:0"><span id="cb-title" style="font-size:10.5px;color:#e2e8f0">冲刷下切 ← 0 mm → 堆积抬升</span></div>
      <div class="cb-bar"></div>
      <div class="cb-labels"><span id="cb-lo">-22 mm</span><span id="cb-mid">0</span><span id="cb-hi">+22 mm</span></div>
    </div>
  </div>

  <div class="sec">
    <div class="sec-title"><span>视角与辅助几何</span></div>
    <div class="btn-grid">
      <button id="btn-frustums" class="active">相机视锥：开</button>
      <button id="btn-grid" class="active">米制网格：开</button>
      <button id="btn-markers" class="active emerald">标定框：开</button>
      <button id="btn-spin">自动缓慢旋转</button>
      <button id="btn-topview">正射俯视</button>
      <button id="btn-reset">重置默认视角</button>
    </div>
  </div>
</div>

<div class="top-right">
  {back_html}
  <div class="hint">
    <b>左键拖动</b> 旋转 · <b>右键 / Shift+拖</b> 平移 · <b>滚轮</b> 缩放<br/>
    点击底部照片可切换到拍摄视角
  </div>
</div>

<div class="cam-strip" id="cam-strip"></div>
{quick_modal}

<script>
(() => {{
  const BOOT = {payload_json};

  function b64ToBytes(b64) {{
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }}

  const canvas = document.getElementById("gl");
  const gl = canvas.getContext("webgl2", {{ antialias: true, alpha: false, preserveDrawingBuffer: true }});
  if (!gl) {{ alert("当前浏览器不支持 WebGL2"); return; }}

  function compile(type, src) {{
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {{
      console.error(gl.getShaderInfoLog(sh));
      throw new Error("Shader compile failed");
    }}
    return sh;
  }}
  function makeProgram(vs, fs) {{
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    return p;
  }}

  const ptProg = makeProgram(`#version 300 es
    precision highp float;
    layout(location=0) in vec3 aPos;
    layout(location=1) in vec4 aRGBA;
    layout(location=2) in float aDz;
    uniform mat4 uMVP;
    uniform vec3 uCamPos;
    uniform float uConfThr;
    uniform bool uMaskedDz;
    uniform float uPointSize;
    uniform float uZScale;
    uniform int uColorMode;
    uniform float uZLo;
    uniform float uZSpan;
    out vec3 vColor;
    out float vKeep;

    vec3 turbo(float x) {{
      x = clamp(x, 0.0, 1.0);
      vec3 a = vec3(0.18, 0.07, 0.45);
      vec3 b = vec3(0.11, 0.56, 0.87);
      vec3 c = vec3(0.19, 0.85, 0.48);
      vec3 d = vec3(0.98, 0.78, 0.14);
      vec3 e = vec3(0.88, 0.19, 0.16);
      if (x < 0.25) return mix(a, b, x * 4.0);
      if (x < 0.50) return mix(b, c, (x - 0.25) * 4.0);
      if (x < 0.75) return mix(c, d, (x - 0.50) * 4.0);
      return mix(d, e, (x - 0.75) * 4.0);
    }}

    vec3 diverge(float x) {{
      // x in [0, 1]: 0.0 = deep erosion (red), 0.5 = stable (neutral), 1.0 = deposition (blue)
      x = clamp(x, 0.0, 1.0);
      vec3 red = vec3(0.88, 0.14, 0.14);
      vec3 org = vec3(0.98, 0.52, 0.14);
      vec3 mid = vec3(0.56, 0.62, 0.68);
      vec3 sky = vec3(0.22, 0.74, 0.97);
      vec3 blu = vec3(0.11, 0.35, 0.88);
      if (x < 0.25) return mix(red, org, x * 4.0);
      if (x < 0.50) return mix(org, mid, (x - 0.25) * 4.0);
      if (x < 0.75) return mix(mid, sky, (x - 0.50) * 4.0);
      return mix(sky, blu, (x - 0.75) * 4.0);
    }}

    void main() {{
      if (aRGBA.a < uConfThr) {{
        vKeep = 0.0;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        return;
      }}
      vKeep = 1.0;
      vec3 pos = vec3(aPos.x, aPos.y, aPos.z * uZScale);
      gl_Position = uMVP * vec4(pos, 1.0);
      float dist = max(0.05, length(pos - uCamPos));
      gl_PointSize = clamp(uPointSize * (1.85 / dist), 1.3, 18.0);
      if (uColorMode == 0) vColor = aRGBA.rgb;
      else if (uColorMode == 1) {{
        float value = uMaskedDz ? (aDz * 255.0 - 1.0) / 254.0 : aDz;
        if (uMaskedDz && aDz == 0.0) vColor = vec3(0.17,0.23,0.25);
        else vColor = diverge(value);
      }}
      else if (uColorMode == 2) vColor = turbo((aPos.z - uZLo) / max(0.0001, uZSpan));
      else vColor = turbo(aRGBA.a);
    }}
  `, `#version 300 es
    precision highp float;
    in vec3 vColor;
    in float vKeep;
    out vec4 fragColor;
    void main() {{
      if (vKeep < 0.5) discard;
      vec2 c = gl_PointCoord - 0.5;
      float r2 = dot(c, c);
      float aa = max(fwidth(r2), 0.001);
      float coverage = 1.0 - smoothstep(0.25 - 0.5*aa, 0.25 + 0.5*aa, r2);
      if (coverage <= 0.0) discard;
      float shade = 1.0 - 0.04 * (r2 * 4.0);
      fragColor = vec4(vColor * shade, coverage);
    }}
  `);

  const lineProg = makeProgram(`#version 300 es
    precision highp float;
    layout(location=0) in vec3 aPos;
    layout(location=1) in vec3 aCol;
    uniform mat4 uMVP;
    uniform float uHeight;
    out vec3 vCol;
    void main() {{
      gl_Position = uMVP * vec4(aPos.xy, aPos.z * uHeight, 1.0);
      vCol = aCol;
    }}
  `, `#version 300 es
    precision highp float;
    in vec3 vCol;
    out vec4 fragColor;
    void main() {{ fragColor = vec4(vCol, 1.0); }}
  `);

  function buildLineVAO(verts, cols) {{
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vb1 = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb1);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const vb2 = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb2);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cols), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    return {{ vao, count: verts.length / 3 }};
  }}

  const add = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
  const mul = (a, s) => [a[0]*s, a[1]*s, a[2]*s];

{_SURFACE_JS}
  function compileSceneGPU(s) {{
    const xyzU16 = new Uint16Array(b64ToBytes(s.xyzB64).buffer);
    const rgbaU8 = b64ToBytes(s.rgbaB64);
    const dzU8 = b64ToBytes(s.dzB64);
    const N = s.count;
    const counts = new Uint32Array(256);
    for (let i = 0; i < N; i++) counts[rgbaU8[4*i+3]]++;
    for (let i = 254; i >= 0; i--) counts[i] += counts[i+1];
    const positions = new Float32Array(N * 3);
    const [mx, my, mz] = s.pMin;
    const [sx, sy, sz] = s.pSpan;
    const inv = 1.0 / 65535.0;
    for (let i = 0; i < N; i++) {{
      const i3 = i * 3;
      positions[i3]     = mx + xyzU16[i3]     * inv * sx;
      positions[i3 + 1] = my + xyzU16[i3 + 1] * inv * sy;
      positions[i3 + 2] = mz + xyzU16[i3 + 2] * inv * sz;
    }}

    const ptVAO = gl.createVertexArray();
    gl.bindVertexArray(ptVAO);
    const posVBO = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posVBO);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const colVBO = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, colVBO);
    gl.bufferData(gl.ARRAY_BUFFER, rgbaU8, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 0, 0);

    const dzVBO = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, dzVBO);
    gl.bufferData(gl.ARRAY_BUFFER, dzU8, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.UNSIGNED_BYTE, true, 0, 0);

    // Metric ground grid + RGB origin axes (auto-scales from 0.7 m soil box to 150 m real slope)
    const spanXY = Math.max(sx, sy, 0.01);
    const step = spanXY > 40 ? 10.0 : (spanXY > 8 ? 2.0 : (spanXY > 2.2 ? 0.5 : 0.1));
    const nHalf = Math.min(12, Math.max(5, Math.ceil((spanXY * 0.68) / step)));
    const ext = nHalf * step;
    const zFloor = s.metricUnits ? (spanXY > 5 ? mz - sz * 0.10 : Math.min(-0.025, mz - 0.005)) : (mz + sz * 0.08);
    const gVerts = [], gCols = [];
    for (let i = -nHalf; i <= nHalf; i++) {{
      const t = i * step;
      const c = i === 0 ? [0.13, 0.24, 0.26] : [0.09, 0.17, 0.19];
      gVerts.push(t, -ext, zFloor, t, ext, zFloor, -ext, t, zFloor, ext, t, zFloor);
      gCols.push(...c, ...c, ...c, ...c);
    }}
    const gridGeo = buildLineVAO(gVerts, gCols);

    // Camera frustums + golden shooting trajectory
    const fVerts = [], fCols = [];
    const fScale = spanXY > 15 ? spanXY * 0.036 : Math.max(0.055, spanXY * 0.085);
    s.cameras.forEach((cam, idx) => {{
      const o = cam.pos;
      const d = fScale, hw = fScale * 0.62, hh = fScale * 0.44;
      const c0 = add(add(add(o, mul(cam.forward, d)), mul(cam.right, -hw)), mul(cam.down, -hh));
      const c1 = add(add(add(o, mul(cam.forward, d)), mul(cam.right,  hw)), mul(cam.down, -hh));
      const c2 = add(add(add(o, mul(cam.forward, d)), mul(cam.right,  hw)), mul(cam.down,  hh));
      const c3 = add(add(add(o, mul(cam.forward, d)), mul(cam.right, -hw)), mul(cam.down,  hh));
      const col = idx === 0 ? [0.20, 0.94, 0.58] : [0.22, 0.74, 0.98];
      const segs = [[o,c0],[o,c1],[o,c2],[o,c3],[c0,c1],[c1,c2],[c2,c3],[c3,c0]];
      for (const [p, q] of segs) {{ fVerts.push(...p, ...q); fCols.push(...col, ...col); }}
      if (idx > 0) {{
        const prev = s.cameras[idx - 1].pos;
        fVerts.push(...prev, ...o);
        fCols.push(0.98, 0.74, 0.18, 0.98, 0.74, 0.18);
      }}
    }});
    const frustumGeo = buildLineVAO(fVerts, fCols);

    // ArUco markers + ROI metric bounding box
    const mVerts = [], mCols = [];
    const ms = 0.032;
    (s.markers || []).forEach(mk => {{
      const [x, y, z] = mk.pos;
      const zz = z + 0.004;
      const p0=[x-ms,y-ms,zz], p1=[x+ms,y-ms,zz], p2=[x+ms,y+ms,zz], p3=[x-ms,y+ms,zz];
      const col = [0.98, 0.78, 0.18];
      for (const [a, b] of [[p0,p1],[p1,p2],[p2,p3],[p3,p0],[p0,p2],[p1,p3]]) {{
        mVerts.push(...a, ...b); mCols.push(...col, ...col);
      }}
    }});
    if (s.roiBox) {{
      const [x0, x1, y0, y1] = s.roiBox;
      const zr = 0.005;
      const r0=[x0,y0,zr], r1=[x1,y0,zr], r2=[x1,y1,zr], r3=[x0,y1,zr];
      const col = [0.16, 0.88, 0.62];
      for (const [a, b] of [[r0,r1],[r1,r2],[r2,r3],[r3,r0]]) {{
        mVerts.push(...a, ...b); mCols.push(...col, ...col);
      }}
    }}
    const markerGeo = buildLineVAO(mVerts, mCols);

    return {{
      raw: s, counts, ptVAO, gridGeo, frustumGeo, markerGeo, spanXY,
      mesh: s.surface ? compileSurface(s.surface) : null,
      cx: mx + sx * 0.5, cy: my + sy * 0.5, cz: mz + sz * 0.5,
    }};
  }}

  let SCENES = BOOT.scenes.map(compileSceneGPU);
  let curIdx = Math.max(0, Math.min(SCENES.length - 1, BOOT.defaultIdx || 0));

  const camState = {{ target: [0, 0, 0], yaw: -1.55, pitch: 0.58, dist: 1.8, flyGoal: null }};
  let confPct = 0, pointSize = 2.8, zScale = 1.0, colorMode = 0;
  let showFrustums = true, showGrid = true, showMarkers = true, autoSpin = false, cycleTimer = null;
  const panel = document.querySelector(".panel");
  panel.classList.add("compact");
  document.getElementById("toggle-panel").onclick = e => {{
    e.target.textContent = panel.classList.toggle("compact") ? "展开工具" : "收起工具";
  }};

  function getCamEye() {{
    const cy = Math.cos(camState.yaw), sy = Math.sin(camState.yaw);
    const cp = Math.cos(camState.pitch), sp = Math.sin(camState.pitch);
    return [
      camState.target[0] + camState.dist * cp * cy,
      camState.target[1] + camState.dist * cp * sy,
      camState.target[2] + camState.dist * sp,
    ];
  }}

  function setDefaultCamera(keepCurrent = false) {{
    const sc = SCENES[curIdx];
    const s = sc.raw;
    if (keepCurrent) return;
    if (s.initCamera) {{
      camState.target = s.initCamera.target ? s.initCamera.target.slice() : [sc.cx, sc.cy, 0];
      camState.yaw = s.initCamera.yaw;
      camState.pitch = s.initCamera.pitch;
      camState.dist = s.initCamera.dist * fitWidth();
      camState.flyGoal = null;
      return;
    }}
    const tgt = [sc.cx, sc.cy, s.metricUnits ? 0 : sc.cz];
    if (sc.mesh) {{
      const m = s.surface, axis = m.basis[2];
      camState.target = m.origin.map((v,i) => v + .5*((m.width-1)*m.basis[0][i]+(m.height-1)*m.basis[1][i]));
      const n = Math.hypot(...axis);
      let direction = 0;
      for (const c of s.cameras) for (let i=0; i<3; i++) direction += axis[i]*(c.pos[i]-camState.target[i]);
      const sign = direction < 0 ? -1 : 1;
      camState.yaw = Math.hypot(axis[0], axis[1]) < .01*n ? 1.18 : Math.atan2(axis[1]*sign, axis[0]*sign);
      camState.pitch = Math.asin(Math.max(-.87, Math.min(.87, sign*axis[2]/n)));
      camState.dist = n * Math.max(m.width, m.height) * 1.45 * fitWidth();
      camState.flyGoal = null;
      return;
    }}
    if (s.cameras.length > 0) {{
      let cx = 0, cy = 0, cz = 0;
      for (const c of s.cameras) {{ cx += c.pos[0]; cy += c.pos[1]; cz += c.pos[2]; }}
      cx /= s.cameras.length; cy /= s.cameras.length; cz /= s.cameras.length;
      const dx = cx - tgt[0], dy = cy - tgt[1], dz = cz - tgt[2];
      const r = Math.max(sc.spanXY * 2.02, Math.hypot(dx, dy, dz) * 1.45);
      camState.target = tgt;
      camState.yaw = Math.atan2(dy, dx) + 0.42;
      camState.pitch = Math.max(0.38, Math.min(0.95, Math.asin(Math.max(-0.92, Math.min(0.92, dz / Math.max(0.01, Math.hypot(dx, dy, dz)))))));
      camState.dist = r;
    }} else {{
      camState.target = tgt; camState.yaw = -1.15; camState.pitch = 0.62; camState.dist = Math.max(1.2, sc.spanXY * 1.55);
    }}
    camState.flyGoal = null;
  }}

  function fitWidth() {{
    const avail = canvas.clientWidth - (canvas.clientWidth > 860 ? 350 : 0);
    return Math.max(1, .95*canvas.clientHeight / Math.max(1, avail));
  }}
  const confEl = document.getElementById("conf-slider");
  const sizeEl = document.getElementById("size-slider");
  const zScaleEl = document.getElementById("zscale-slider");

  function updateReadouts() {{
    const sc = SCENES[curIdx];
    document.getElementById("conf-val").textContent = confEl.disabled ? "无分级" : `${{confPct}}%`;
    document.getElementById("size-val").textContent = `${{pointSize.toFixed(1)}} px`;
    document.getElementById("zscale-val").textContent = `${{zScale}}×`;
    const s = sc.raw;
    const mesh = colorMode === 4 && sc.mesh;
    document.getElementById("view-badge").textContent = mesh ? "实拍纹理" : "三维点云";
    document.getElementById("cloud-controls").hidden = !!mesh;
    document.getElementById("count-label").textContent = mesh ? "纹理网格三角面" : "当前可见点数";
    document.getElementById("vis-pts").textContent = (mesh ? mesh.count/3 : sc.counts[Math.ceil(confPct * 255 / 100)]).toLocaleString();
    const legend = document.getElementById("dz-legend");
    legend.classList.toggle("show", !!colorMode && !mesh);
    if (!colorMode || mesh) return;
    const altitude = z => s.metricUnits ? (sc.spanXY > 15 ? z.toFixed(1) + " m" : (1000*z).toFixed(1) + " mm") : z.toFixed(3);
    const labels = [
      null,
      ["冲刷 ← 高程变化 → 堆积" + (s.dzNoData === 0 ? " · 暗灰为无数据" : ""), "−"+s.dzLimMm+" mm","0","+"+s.dzLimMm+" mm"],
      [s.metricUnits ? "坡面高程 · 2–98 分位" : "相对高程 · 无物理尺度", altitude(s.zLo),"",altitude(s.zLo+s.zSpan)],
      ["置信度分位 · 阈值 "+confPct+"%","低 0%","50%","高 100%"]
    ][colorMode];
    ["title","lo","mid","hi"].forEach((key,i) => document.getElementById("cb-"+key).textContent = labels[i]);
    legend.querySelector(".cb-bar").style.background = colorMode === 1 ?
      "linear-gradient(90deg,#e02424,#fa8524,#8f9ead,#38bdf7,#1c59e0)" :
      "linear-gradient(90deg,#2e1273,#1c8fde,#30d97a,#fac724,#e03029)";
  }}

  function renderTabs() {{
    const tabs = document.getElementById("scene-tabs");
    tabs.innerHTML = "";
    SCENES.forEach((sc, idx) => {{
      const b = document.createElement("button");
      b.textContent = sc.raw.label;
      if (idx === curIdx) b.classList.add("active");
      b.onclick = () => selectScene(idx, true);
      tabs.appendChild(b);
    }});
    document.getElementById("btn-cycle").style.display = SCENES.length > 1 ? "" : "none";
  }}

  function selectScene(idx, keepCam = false) {{
    const prevSpan = SCENES[curIdx] ? SCENES[curIdx].spanXY : 0;
    curIdx = idx;
    const sc = SCENES[curIdx];
    const s = sc.raw;
    // Reset camera automatically when switching between scenes of vastly different physical scales
    if (keepCam && prevSpan > 0 && (sc.spanXY / prevSpan > 3.0 || prevSpan / sc.spanXY > 3.0)) {{
      keepCam = false;
    }}
    renderTabs();
    camState.flyGoal = null;
    confEl.disabled = s.hasConf === false;
    document.querySelector('[data-cmode="3"]').disabled = confEl.disabled;
    document.getElementById("btn-frustums").disabled = !s.cameras.length;
    document.getElementById("btn-markers").disabled = !s.roiBox && !s.markers.length;
    if (confEl.disabled) confPct = 0;
    confEl.value = confPct;
    document.getElementById("meta-line").textContent =
      `${{s.subtitle}} · ${{s.count.toLocaleString()}} 点`;

    const kpi = document.getElementById("kpi-grid");
    kpi.replaceChildren();
    for (const m of s.metrics || []) {{
      const cell = document.createElement("div");
      cell.className = "kpi-cell";
      const label = document.createElement("span"), value = document.createElement("b");
      label.textContent = m.k;
      const [main, extra] = String(m.v).split(" (");
      value.textContent = main;
      if (extra) {{
        value.textContent += " (" + extra;
      }}
      cell.append(label,value);
      kpi.appendChild(cell);
    }}
    kpi.style.display = (s.metrics && s.metrics.length) ? "grid" : "none";

    const dzBtn = document.getElementById("btn-cmode-dz");
    document.getElementById("btn-mesh").hidden = !sc.mesh;
    document.getElementById("btn-cycle").hidden = SCENES.length < 2;
    showFrustums = s.showHelpers ?? !sc.mesh;
    showMarkers = showFrustums && !!s.markers.length;
    for (const [id, label, on] of [["btn-frustums","相机视锥",showFrustums],
                                    ["btn-markers","标定框",showMarkers],
                                    ["btn-grid",s.metricUnits ? "米制网格" : "参考网格",showGrid]]) {{
      const el = document.getElementById(id);
      el.classList.toggle("active",on);
      el.textContent = label + (on ? "：开" : "：关");
    }}
    dzBtn.disabled = !s.hasDz;
    dzBtn.style.opacity = s.hasDz ? "1" : "0.45";
    if ((!s.hasDz && colorMode === 1) || (confEl.disabled && colorMode === 3)) {{
      colorMode = 0;
      document.querySelectorAll(".cmode").forEach(b => b.classList.toggle("active", parseInt(b.dataset.cmode, 10) === 0));
    }}
    document.getElementById("cb-lo").textContent = `-${{Math.round(s.dzLimMm)}} mm`;
    document.getElementById("cb-hi").textContent = `+${{Math.round(s.dzLimMm)}} mm`;

    if (!keepCam || sc.mesh || colorMode === 4) {{
      confPct = s.initConfPct || 0;
      confEl.value = confPct;
      if (s.initColorMode !== undefined) {{
        colorMode = sc.mesh ? 4 : s.initColorMode;
        document.querySelectorAll(".cmode").forEach(b => b.classList.toggle("active", parseInt(b.dataset.cmode, 10) === colorMode));
      }}
      if (!keepCam) setDefaultCamera(false);
    }}
    updateReadouts();

    // Rebuild bottom photo thumbnail strip
    const strip = document.getElementById("cam-strip");
    strip.innerHTML = "";
    strip.classList.toggle("empty", !s.cameras || s.cameras.length === 0);
    (s.cameras || []).forEach((cam, ci) => {{
      const div = document.createElement("div");
      div.className = "cam-item";
      div.title = cam.name;
      if (cam.thumb) {{
        const image = document.createElement("img");
        image.src = cam.thumb;
        image.alt = cam.name;
        div.appendChild(image);
      }}
      const label = document.createElement("span");
      label.textContent = "#" + (ci+1) + " " + cam.name;
      div.appendChild(label);
      div.onclick = () => {{
        document.querySelectorAll(".cam-item").forEach(el => el.classList.remove("active"));
        div.classList.add("active");
        const lookDist = Math.max(0.65, sc.spanXY > 15 ? sc.spanXY * 0.55 : sc.spanXY * 0.9);
        const tgt = add(cam.pos, mul(cam.forward, lookDist));
        const dx = cam.pos[0] - tgt[0], dy = cam.pos[1] - tgt[1], dz = cam.pos[2] - tgt[2];
        const d = Math.max(0.1, Math.hypot(dx, dy, dz));
        camState.flyGoal = {{
          target: tgt,
          yaw: Math.atan2(dy, dx),
          pitch: Math.asin(Math.max(-0.98, Math.min(0.98, dz / d))),
          dist: d,
        }};
        autoSpin = false;
        document.getElementById("btn-spin").classList.remove("active");
      }};
      strip.appendChild(div);
    }});
  }}

  confEl.oninput = () => {{ confPct = parseInt(confEl.value, 10); updateReadouts(); }};
  sizeEl.oninput = () => {{ pointSize = parseFloat(sizeEl.value); updateReadouts(); }};
  zScaleEl.oninput = () => {{ zScale = parseFloat(zScaleEl.value); updateReadouts(); }};

  document.querySelectorAll(".cmode").forEach(btn => {{
    btn.onclick = () => {{
      if (btn.disabled) return;
      colorMode = parseInt(btn.dataset.cmode, 10);
      document.querySelectorAll(".cmode").forEach(b => b.classList.toggle("active", b === btn));
      updateReadouts();
    }};
  }});
  document.getElementById("btn-frustums").onclick = e => {{
    showFrustums = !showFrustums;
    const sc = SCENES[curIdx];
    if (sc.mesh || sc.raw.showHelpers === false) {{
      if (showFrustums) {{
        const z = Math.max(...sc.raw.cameras.map(c=>c.pos[2]));
        camState.flyGoal = {{target:[sc.cx,sc.cy,(sc.cz+z)/2], yaw:camState.yaw, pitch:.42,
          dist:Math.max(sc.spanXY*1.9, Math.abs(z-sc.cz)*2.1)*fitWidth()}};
      }} else setDefaultCamera(false);
    }}
    e.target.classList.toggle("active", showFrustums);
    e.target.textContent = `相机视锥：${{showFrustums ? "开" : "关"}}`;
  }};
  document.getElementById("btn-grid").onclick = e => {{
    showGrid = !showGrid;
    e.target.classList.toggle("active", showGrid);
    e.target.textContent = (SCENES[curIdx].raw.metricUnits ? "米制网格" : "参考网格") + (showGrid ? "：开" : "：关");
  }};
  document.getElementById("btn-markers").onclick = e => {{
    showMarkers = !showMarkers;
    e.target.classList.toggle("active", showMarkers);
    e.target.textContent = `标定框：${{showMarkers ? "开" : "关"}}`;
  }};
  document.getElementById("btn-spin").onclick = e => {{
    autoSpin = !autoSpin;
    e.target.classList.toggle("active", autoSpin);
  }};
  document.getElementById("btn-topview").onclick = () => {{
    const sc = SCENES[curIdx];
    camState.flyGoal = {{ target: [sc.cx, sc.cy, sc.cz], yaw: -Math.PI / 2, pitch: 1.50, dist: sc.spanXY * 1.45 * fitWidth() }};
    autoSpin = false; document.getElementById("btn-spin").classList.remove("active");
  }};
  document.getElementById("btn-reset").onclick = () => {{
    setDefaultCamera(false);
    document.querySelectorAll(".cam-item").forEach(el => el.classList.remove("active"));
  }};
  document.getElementById("btn-cycle").onclick = e => {{
    if (cycleTimer) {{
      clearInterval(cycleTimer); cycleTimer = null;
      e.target.classList.remove("active"); e.target.textContent = "▶ 场景轮播";
    }} else if (SCENES.length > 1) {{
      e.target.classList.add("active"); e.target.textContent = "⏸ 停止轮播";
      cycleTimer = setInterval(() => selectScene((curIdx + 1) % SCENES.length, true), 1800);
    }}
  }};

  // Matrix math
  function perspective(fovy, aspect, near, far) {{
    const f = 1.0 / Math.tan(fovy * 0.5), nf = 1.0 / (near - far);
    return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
  }}
  function lookAt(eye, tgt, up) {{
    let zx=eye[0]-tgt[0], zy=eye[1]-tgt[1], zz=eye[2]-tgt[2];
    let zl=Math.hypot(zx,zy,zz)||1; zx/=zl; zy/=zl; zz/=zl;
    let xx=up[1]*zz-up[2]*zy, xy=up[2]*zx-up[0]*zz, xz=up[0]*zy-up[1]*zx;
    let xl=Math.hypot(xx,xy,xz)||1; xx/=xl; xy/=xl; xz/=xl;
    let yx=zy*xz-zz*xy, yy=zz*xx-zx*xz, yz=zx*xy-zy*xx;
    return new Float32Array([
      xx,yx,zx,0, xy,yy,zy,0, xz,yz,zz,0,
      -(xx*eye[0]+xy*eye[1]+xz*eye[2]),
      -(yx*eye[0]+yy*eye[1]+yz*eye[2]),
      -(zx*eye[0]+zy*eye[1]+zz*eye[2]), 1
    ]);
  }}
  function mulMat4(a, b) {{
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++)
      for (let r = 0; r < 4; r++)
        out[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
    return out;
  }}

  // Pointer & Keyboard navigation
  let dragMode = 0, lx = 0, ly = 0;
  const fingers = new Map();
  const pinchSpan = () => {{
    const [a,b] = fingers.values();
    return Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1]));
  }};
  function zoom(factor) {{
    const span = SCENES[curIdx].spanXY;
    camState.dist = Math.max(Math.max(.08, span*.06), Math.min(Math.max(18, span*5), camState.dist*factor));
  }}
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("pointerdown", e => {{
    camState.flyGoal = null;
    if (e.pointerType === "touch") fingers.set(e.pointerId, [e.clientX,e.clientY]);
    dragMode = (e.button === 2 || e.shiftKey) ? 2 : 1;
    lx = e.clientX; ly = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  }});
  canvas.addEventListener("pointermove", e => {{
    if (!dragMode) return;
    if (fingers.has(e.pointerId)) {{
      const before = fingers.size === 2 ? pinchSpan() : 0;
      fingers.set(e.pointerId,[e.clientX,e.clientY]);
      if (before) {{ zoom(before / pinchSpan()); return; }}
    }}
    const dx = e.clientX - lx, dy = e.clientY - ly;
    lx = e.clientX; ly = e.clientY;
    if (dragMode === 1) {{
      camState.yaw -= dx * 0.0065;
      camState.pitch = Math.max(-1.52, Math.min(1.52, camState.pitch + dy * 0.0065));
    }} else {{
      const s = camState.dist * 0.0018;
      const rx = -Math.sin(camState.yaw), ry = Math.cos(camState.yaw);
      const ux = -Math.sin(camState.pitch)*Math.cos(camState.yaw), uy = -Math.sin(camState.pitch)*Math.sin(camState.yaw), uz = Math.cos(camState.pitch);
      camState.target[0] += (-dx * rx + dy * ux) * s;
      camState.target[1] += (-dx * ry + dy * uy) * s;
      camState.target[2] += (dy * uz) * s;
    }}
  }});
  function endDrag(e) {{
    fingers.delete(e.pointerId);
    if (fingers.size === 1) [lx,ly] = fingers.values().next().value;
    else dragMode = 0;
  }}
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("wheel", e => {{
    e.preventDefault();
    camState.flyGoal = null;
    zoom(1 + e.deltaY * 0.001);
  }}, {{ passive: false }});

  const keys = new Set();
  window.addEventListener("keydown", e => {{
    if (document.activeElement && ["INPUT","TEXTAREA","SELECT"].includes(document.activeElement.tagName)) return;
    keys.add(e.key.toLowerCase());
  }});
  window.addEventListener("keyup", e => keys.delete(e.key.toLowerCase()));

  selectScene(curIdx, false);

  // Server-mode instant local-folder reconstruction modal wiring
  if (BOOT.serverMode) {{
    const modal = document.getElementById("quick-modal");
    const qLog = document.getElementById("q-log");
    const qFs = document.getElementById("q-fs");
    let qPath = "";
    document.getElementById("btn-open-quick").onclick = () => {{ modal.style.display = "flex"; }};
    document.getElementById("btn-close-quick").onclick = () => {{ modal.style.display = "none"; }};
    modal.onclick = e => {{ if (e.target === modal) modal.style.display = "none"; }};

    async function loadDir(p) {{
      qFs.style.display = "block";
      const r = await fetch("/api/fs/list?path=" + encodeURIComponent(p || ""));
      const j = await r.json();
      if (!r.ok) {{ qLog.textContent = j.detail || "无法读取目录"; return; }}
      qPath = j.path || "";
      document.getElementById("q-fspath").textContent = qPath || "（选择磁盘）";
      let h = "";
      if (qPath && j.parent) h += `<div class="qfs-row" data-p="${{j.parent}}">⬆ 上一级<span></span></div>`;
      h += j.entries.map(e => `<div class="qfs-row" data-p="${{e.path}}">📁 ${{e.name}}<span>${{e.images ? e.images + " 张照片" : ""}}</span></div>`).join("");
      document.getElementById("q-fslist").innerHTML = h || '<div class="qfs-row">无子目录</div>';
    }}
    document.getElementById("q-fslist").onclick = e => {{
      const el = e.target.closest("[data-p]");
      if (el) loadDir(el.dataset.p);
    }};
    document.getElementById("btn-q-browse").onclick = () => loadDir(document.getElementById("q-folder").value.trim());
    document.getElementById("btn-q-pick").onclick = () => {{
      document.getElementById("q-folder").value = qPath;
      qFs.style.display = "none";
    }};

    document.getElementById("btn-q-run").onclick = async () => {{
      const folder = document.getElementById("q-folder").value.trim();
      if (!folder) {{ qLog.textContent = "请先选择或粘贴包含照片的目录！"; return; }}
      const btn = document.getElementById("btn-q-run");
      btn.disabled = true;
      qLog.textContent = "正在提交 3D 重建任务…";
      document.getElementById("btn-q-ply").style.display = "none";
      document.getElementById("btn-q-html").style.display = "none";
      const body = {{
        folder,
        backend: document.getElementById("q-backend").value,
        max_images: parseInt(document.getElementById("q-max-img").value || "12", 10),
        conf_pct: parseInt(document.getElementById("q-conf").value || "30", 10),
        layout: document.getElementById("q-layout").value.trim() || null,
      }};
      try {{
        const r = await fetch("/api/recon/quick", {{
          method: "POST", headers: {{"Content-Type": "application/json"}}, body: JSON.stringify(body)
        }});
        if (!r.ok) {{ qLog.textContent = await r.text(); btn.disabled = false; return; }}
        const jid = (await r.json()).id;
        const poll = async () => {{
          const jr = await (await fetch("/api/jobs/" + jid)).json();
          qLog.textContent = jr.status + "\\n" + (jr.log || []).join("\\n");
          qLog.scrollTop = 1e9;
          if (jr.status === "done") {{
            const scResp = await fetch(`/api/jobs/${{jid}}/file/scene.json`);
            if (scResp.ok) {{
              const scData = await scResp.json();
              SCENES.push(compileSceneGPU(scData));
              selectScene(SCENES.length - 1, false);
            }}
            const pBtn = document.getElementById("btn-q-ply");
            const hBtn = document.getElementById("btn-q-html");
            pBtn.href = `/api/jobs/${{jid}}/file/cloud.ply`; pBtn.style.display = "inline-flex";
            hBtn.href = `/api/jobs/${{jid}}/file/viewer3d.html`; hBtn.style.display = "inline-flex";
            btn.disabled = false;
          }} else if (jr.status === "error") {{
            qLog.textContent += "\\nERROR: " + jr.error;
            btn.disabled = false;
          }} else {{
            setTimeout(poll, 900);
          }}
        }};
        poll();
      }} catch (err) {{
        qLog.textContent = String(err); btn.disabled = false;
      }}
    }};
  }}

  function render() {{
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(canvas.clientWidth * dpr);
    const h = Math.floor(canvas.clientHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
    gl.viewport(0, 0, w, h);

    const spd = camState.dist * 0.015;
    const fx = -Math.cos(camState.yaw), fy = -Math.sin(camState.yaw);
    const rx = -Math.sin(camState.yaw), ry = Math.cos(camState.yaw);
    if (keys.has("w")) {{ camState.target[0] += fx * spd; camState.target[1] += fy * spd; }}
    if (keys.has("s")) {{ camState.target[0] -= fx * spd; camState.target[1] -= fy * spd; }}
    if (keys.has("d")) {{ camState.target[0] += rx * spd; camState.target[1] += ry * spd; }}
    if (keys.has("a")) {{ camState.target[0] -= rx * spd; camState.target[1] -= ry * spd; }}
    if (keys.has("e")) camState.target[2] += spd;
    if (keys.has("q")) camState.target[2] -= spd;

    if (autoSpin) camState.yaw += 0.0045;
    if (camState.flyGoal) {{
      const g = camState.flyGoal, a = 0.12;
      for (let i = 0; i < 3; i++) camState.target[i] += (g.target[i] - camState.target[i]) * a;
      let dy = g.yaw - camState.yaw;
      while (dy > Math.PI) dy -= Math.PI * 2;
      while (dy < -Math.PI) dy += Math.PI * 2;
      camState.yaw += dy * a;
      camState.pitch += (g.pitch - camState.pitch) * a;
      camState.dist += (g.dist - camState.dist) * a;
      if (Math.abs(dy) < 0.002 && Math.abs(g.dist - camState.dist) < 0.004) camState.flyGoal = null;
    }}

    const sc = SCENES[curIdx];
    const eye = getCamEye();
    const nearP = Math.max(0.02, sc.spanXY * 0.004);
    const farP = Math.max(80.0, sc.spanXY * 15.0);
    const proj = perspective(48 * Math.PI / 180, w / Math.max(1, h), nearP, farP);
    // Centre the reconstruction in the unobscured area, keeping the original controls.
    if (canvas.clientWidth > 860) {{
      proj[8] = -Math.min(0.34, 340 / canvas.clientWidth);
      proj[9] = -0.055;
    }}
    const view = lookAt(eye, camState.target, [0, 0, 1]);
    const mvp = mulMat4(proj, view);

    gl.clearColor(0.035, 0.055, 0.10, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    if (colorMode === 4 && sc.mesh?.ready) {{
      gl.useProgram(meshProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(meshProg, "uMVP"), false, mvp);
      gl.uniform1f(gl.getUniformLocation(meshProg, "uZScale"), zScale);
      gl.bindTexture(gl.TEXTURE_2D, sc.mesh.texture);
      gl.bindVertexArray(sc.mesh.vao);
      gl.drawElements(gl.TRIANGLES, sc.mesh.count, gl.UNSIGNED_INT, 0);
    }} else {{
    gl.useProgram(ptProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(ptProg, "uMVP"), false, mvp);
    gl.uniform3fv(gl.getUniformLocation(ptProg, "uCamPos"), eye);
    gl.uniform1f(gl.getUniformLocation(ptProg, "uConfThr"), confPct / 100.0);
    gl.uniform1i(gl.getUniformLocation(ptProg, "uMaskedDz"), sc.raw.dzNoData === 0);
    // Adapt disk size to projected sample spacing across both indoor soilbox (0.7m) and outdoor cliffs (150m).
    const spacing = sc.spanXY * h / Math.sqrt(Math.max(1, sc.raw.count));
    const ptFactor = sc.spanXY > 5 ? spacing * 0.38 : Math.min(2 * dpr, spacing / 2.12);
    gl.uniform1f(gl.getUniformLocation(ptProg, "uPointSize"), pointSize * ptFactor);
    gl.uniform1f(gl.getUniformLocation(ptProg, "uZScale"), zScale);
    gl.uniform1i(gl.getUniformLocation(ptProg, "uColorMode"), colorMode);
    gl.uniform1f(gl.getUniformLocation(ptProg, "uZLo"), sc.raw.zLo);
    gl.uniform1f(gl.getUniformLocation(ptProg, "uZSpan"), sc.raw.zSpan);
    gl.bindVertexArray(sc.ptVAO);
    gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    gl.drawArrays(gl.POINTS, 0, sc.raw.count);
    gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    }}

    gl.useProgram(lineProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "uMVP"), false, mvp);
    const heightLoc = gl.getUniformLocation(lineProg, "uHeight");
    gl.uniform1f(heightLoc, zScale);
    if (showGrid && sc.gridGeo.count > 0) {{
      gl.bindVertexArray(sc.gridGeo.vao);
      gl.drawArrays(gl.LINES, 0, sc.gridGeo.count);
    }}
    if (showFrustums && sc.frustumGeo.count > 0) {{
      gl.uniform1f(heightLoc, 1);
      gl.bindVertexArray(sc.frustumGeo.vao);
      gl.drawArrays(gl.LINES, 0, sc.frustumGeo.count);
    }}
    if (showMarkers && sc.markerGeo.count > 0) {{
      gl.uniform1f(heightLoc, zScale);
      gl.bindVertexArray(sc.markerGeo.vao);
      gl.drawArrays(gl.LINES, 0, sc.markerGeo.count);
    }}

    requestAnimationFrame(render);
  }}
  requestAnimationFrame(render);
}})();
</script>
</body>
</html>
"""


def write_viewer3d(prep, dems, cmps, frame, roi, cfg, results, out_dir, filename="viewer3d.html", back_href="report.html", back_label="← 返回巡检报告"):
    """Write standalone multi-epoch 3D viewer into `out_dir/filename`."""
    scenes = build_pipeline_scenes(prep, dems, cmps, frame, roi, cfg, results)
    html = render_viewer_html(
        scenes,
        title="坡镜智安 SlopeVision · 三维重建查看器",
        back_href=back_href,
        back_label=back_label,
        server_mode=False,
    )
    out_path = os.path.join(out_dir, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return filename
