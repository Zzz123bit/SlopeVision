"""Figures (PNG) and a self-contained HTML inspection report."""
import os, base64, html, json
import numpy as np
import matplotlib
from .dem import to_slope
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, to_rgb
from matplotlib.patches import Patch

from .visual_semantic import CLASSES as VISUAL_CLASSES


_VISUAL_STYLE = {
    0: ("Other", "#e4dfd2"),
    1: ("Gully candidate", "#2474a7"),
    2: ("Collapse candidate", "#b55124"),
    3: ("Protection", "#1f855f"),
    4: ("Unprotected reference", "#896ab1"),
    255: ("Unclassified", "#a5a8ab"),
}
_NO_COMMON_COVERAGE = "#35424a"


def _extent(roi):
    return [0, roi[1] - roi[0], roi[3] - roi[2], 0]


def make_figures(dems, cmps, rates, prep, cfg, roi, out_dir, frame=None):
    ext = _extent(roi)
    figs = {"dem": [], "change": [], "features": [], "rate": [], "profile": None, "timeline": None, "zones": None}
    zmin = np.nanpercentile(np.concatenate([d[~np.isnan(d)] for d in dems]), [1, 99])
    for i, d in enumerate(dems):
        f, ax = plt.subplots(figsize=(4.6, 5.4))
        im = ax.imshow(d * 1000, extent=ext, cmap="terrain", vmin=zmin[0] * 1000, vmax=zmin[1] * 1000)
        ax.set_title(f"DEM  {prep[i]['name']}"); ax.set_xlabel("across slope (m)"); ax.set_ylabel("down slope (m)")
        plt.colorbar(im, ax=ax, label="height above plane (mm)", shrink=0.8)
        figs["dem"].append(_save(f, out_dir, f"dem_{i}.png"))
    lim = max([np.nanpercentile(np.abs(c["diff"]), 99) for c in cmps] + [0.005]) * 1000
    for i, c in enumerate(cmps, 1):
        f, ax = plt.subplots(figsize=(4.8, 5.4))
        im = ax.imshow(c["diff"] * 1000, extent=ext, cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim))
        ax.set_title(f"Elevation change  {prep[0]['name']} -> {prep[i]['name']}")
        ax.set_xlabel("across slope (m)"); ax.set_ylabel("down slope (m)")
        plt.colorbar(im, ax=ax, label="mm  (red = erosion, blue = deposition)", shrink=0.8)
        figs["change"].append(_save(f, out_dir, f"change_{i}.png"))
        f, ax = plt.subplots(figsize=(4.8, 5.4))
        base = np.where(c["valid"], 0.5, 1.0)
        ax.imshow(base, extent=ext, cmap="gray", vmin=0, vmax=1)
        ov = np.zeros(c["ero"].shape + (4,))
        ov[c["ero"]] = [0.9, 0.1, 0.1, 0.75]; ov[c["dep"]] = [0.1, 0.4, 0.95, 0.75]
        ax.imshow(ov, extent=ext)
        cell = cfg["cell"]
        for g in c["gullies"]:
            ax.annotate(f"G{g['id']}  L={g['length_m']*100:.0f}cm W={g['width_m']*100:.1f}cm", g["centroid_m"],
                        color="k", fontsize=6, bbox=dict(fc="yellow", alpha=0.7, pad=1))
        for g in c["collapses"]:
            ax.plot(*g["centroid_m"], "k^", ms=9, mfc="orange"); ax.annotate("collapse", g["centroid_m"], fontsize=7)
        ax.set_title(f"Erosion (red) / deposition (blue)  risk={c['risk']}")
        ax.set_xlabel("across slope (m)"); ax.set_ylabel("down slope (m)")
        figs["features"].append(_save(f, out_dir, f"features_{i}.png"))
        if "visual_labels" in c:
            name = _visual_map(c, prep[0]["name"], prep[i]["name"], ext, out_dir, i)
            figs.setdefault("visual_segmentation", []).append(name)
    for i, (c, dt) in enumerate(rates, 1):
        f, ax = plt.subplots(figsize=(4.8, 5.4))
        v = c["defo_mm"] / dt if dt else c["defo_mm"]
        m = max(np.nanpercentile(np.abs(v), 99), 1e-6)
        im = ax.imshow(np.where(c["valid"], v, np.nan), extent=ext, cmap="PuOr", norm=TwoSlopeNorm(0, -m, m))
        ax.set_title(f"Surface deformation rate  {prep[i-1]['name']} -> {prep[i]['name']}")
        plt.colorbar(im, ax=ax, label="mm/h" if dt else "mm / interval", shrink=0.8)
        figs["rate"].append(_save(f, out_dir, f"rate_{i}.png"))
    # centre-line / cross profiles of the last change
    f, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    nx = dems[0].shape[1]
    for i, d in enumerate(dems):
        axs[0].plot(np.linspace(0, roi[3] - roi[2], d.shape[0]), np.nanmedian(d[:, nx // 3: 2 * nx // 3], axis=1) * 1000, label=prep[i]["name"])
        axs[1].plot(np.linspace(0, roi[1] - roi[0], nx), np.nanmedian(d[d.shape[0] // 3: 2 * d.shape[0] // 3, :], axis=0) * 1000, label=prep[i]["name"])
    axs[0].set_title("Longitudinal profile (middle third)"); axs[0].set_xlabel("down slope (m)")
    axs[1].set_title("Cross profile (middle third)"); axs[1].set_xlabel("across slope (m)")
    for a in axs: a.set_ylabel("height (mm)"); a.legend(fontsize=7); a.grid(alpha=.3)
    figs["profile"] = _save(f, out_dir, "profiles.png")
    # timeline
    if len(prep) > 2:
        f, ax = plt.subplots(figsize=(6, 3.4))
        x = [p["time_h"] if p["time_h"] is not None else k for k, p in enumerate(prep)][1:]
        ax.plot(x, [c["erosion_vol_L"] for c in cmps], "o-", c="firebrick", label="erosion")
        ax.plot(x, [c["deposition_vol_L"] for c in cmps], "s-", c="steelblue", label="deposition")
        ax.set_xlabel("time (h)" if prep[1]["time_h"] is not None else "epoch"); ax.set_ylabel("cumulative vs baseline (L)")
        ax.legend(); ax.grid(alpha=.3); ax.set_title("4D evolution (3D + time)")
        figs["timeline"] = _save(f, out_dir, "timeline.png")
    z = cmps[-1]["zones"]
    if z:
        f, ax = plt.subplots(figsize=(5, 3.4))
        ax.bar([r["name"] for r in z], [r["erosion_L_per_m2"] for r in z],
               color=["gray" if r["control"] else "seagreen" for r in z])
        ax.set_ylabel("erosion (L / m²)"); ax.set_title("Protection measures (gray = control)")
        figs["zones"] = _save(f, out_dir, "zones.png")
    if frame is not None:
        figs["view3d"] = _view3d(dems, cmps, prep, cfg, roi, out_dir, frame)
    return figs


def _visual_map(cmp, baseline_name, epoch_name, extent, out_dir, index):
    labels, valid = cmp["visual_labels"], cmp["valid"]
    colors = np.empty(labels.shape + (3,), dtype=np.float32)
    colors[:] = to_rgb(_NO_COMMON_COVERAGE)
    legend = []
    for class_id, (label, color) in _VISUAL_STYLE.items():
        colors[valid & (labels == class_id)] = to_rgb(color)
        legend.append(Patch(facecolor=color, label=label))
    legend.append(Patch(facecolor=_NO_COMMON_COVERAGE, label="No common DEM coverage"))

    aspect = (extent[2] - extent[3]) / (extent[1] - extent[0])
    map_height = float(np.clip(5 * aspect, 1.8, 4.9)) + 0.9
    fig, (ax, key) = plt.subplots(2, 1, figsize=(5.8, map_height + 1),
                                  gridspec_kw={"height_ratios": [map_height, 1]})
    ax.imshow(colors, extent=extent, interpolation="nearest")
    ax.set_title(f"SlopeWatch visual classes\n{baseline_name} → {epoch_name}")
    ax.set_xlabel("across slope (m)")
    ax.set_ylabel("down slope (m)")
    key.axis("off")
    key.legend(handles=legend, loc="center", ncol=2, fontsize=9, frameon=False)
    return _save(fig, out_dir, f"visual_segmentation_{index}.png")


def _save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=220)
    plt.close(fig)
    return name


def _b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()


def _view3d(dems, cmps, prep, cfg, roi, out_dir, frame, max_pts=36000, max_epochs=6):
    """Compact payload behind the report's two interactive 3D panels.

    Point clouds are subsampled hard: the reader wants to rotate the reconstruction and see where the change
    is, not to measure on screen. Everything is stored as base64 float32 / uint8 so the HTML stays a single
    self-contained file.
    """
    cell = cfg["cell"]
    ny, nx = dems[0].shape
    idx = list(range(len(prep)))
    if len(idx) > max_epochs:                       # keep the first and last, thin the middle
        keep = [0] + [int(round(v)) for v in np.linspace(1, len(prep) - 1, max_epochs - 1)]
        idx = sorted(set(keep))

    def pick(P):
        if len(P) <= max_pts:
            return np.arange(len(P))
        from .viewer3d import _surface_sample
        return _surface_sample(P, max_pts, seed=42)

    def valid_mask(P, dem, tol=0.05):
        """Keep what the analysis actually used: DEM-covered cells AND points sitting on that surface.

        Checking coverage alone leaves the reconstruction's background points floating above the box - they
        share an (x, y) with a valid cell, so the height has to be compared as well.
        """
        c = np.clip(((P[:, 0] - roi[0]) / cell).astype(int), 0, nx - 1)
        r = np.clip(((P[:, 1] - roi[2]) / cell).astype(int), 0, ny - 1)
        v = dem[r, c]
        return (~np.isnan(v)) & (np.abs(P[:, 2] - v) < tol)

    clouds = []
    for i in idx:
        Ps = to_slope(prep[i]["board"], frame)
        raw = prep[i].get("colors")
        raw = np.asarray(raw) if raw is not None and len(raw) == len(Ps) else None
        keep = valid_mask(Ps, dems[i])          # drop background/flying points the DEM never used
        if keep.sum() > 200:
            Ps = Ps[keep]
            raw = raw[keep] if raw is not None else None
        sel = pick(Ps)
        # "has colours" is not enough: the synthetic generator hands back a constant grey, which tells the
        # reader nothing. Only treat the cloud as photo-textured when the colours actually vary.
        has_rgb = False
        if raw is not None:
            has_rgb = float(np.asarray(raw[sel], np.float32).std(axis=0).max()) > 3.0
        rgb = raw[sel].astype(np.uint8) if has_rgb else np.full((len(sel), 3), 170, np.uint8)
        clouds.append({"name": prep[i]["name"], "time_h": prep[i].get("time_h"),
                       "has_rgb": bool(has_rgb),
                       "xyz": _b64(Ps[sel].astype(np.float32)), "rgb": _b64(rgb),
                       "n": int(len(sel))})

    # change view: the latest interval, coloured by signed elevation change (red = erosion)
    last = prep[-1]
    Ps = to_slope(last["board"], frame)
    keep = valid_mask(Ps, dems[-1])
    if keep.sum() > 200:
        Ps = Ps[keep]
    sel = pick(Ps)
    P = Ps[sel]
    col = np.clip(((P[:, 0] - roi[0]) / cell).astype(int), 0, nx - 1)
    row = np.clip(((P[:, 1] - roi[2]) / cell).astype(int), 0, ny - 1)
    dod = cmps[-1]["diff"][row, col] * 1000.0                       # mm, negative = erosion
    dod = np.nan_to_num(dod, nan=0.0).astype(np.float32)
    marks = {"gullies": [[float(g["centroid_m"][0]) + roi[0], float(g["centroid_m"][1]) + roi[2],
                          float(np.nan_to_num(dems[-1][min(ny - 1, int(g["centroid_m"][1] / cell)),
                                                        min(nx - 1, int(g["centroid_m"][0] / cell))]))]
                         for g in cmps[-1]["gullies"][:12]],
             "collapses": [[float(c["centroid_m"][0]) + roi[0], float(c["centroid_m"][1]) + roi[2],
                            float(np.nan_to_num(dems[-1][min(ny - 1, int(c["centroid_m"][1] / cell)),
                                                          min(nx - 1, int(c["centroid_m"][0] / cell))]))]
                           for c in cmps[-1]["collapses"][:12]]}
    has_rgb = any(c.get("has_rgb") for c in clouds)
    payload = {"roi": list(roi), "has_rgb": has_rgb, "clouds": clouds,
               "change": {"to": last["name"], "xyz": _b64(P.astype(np.float32)), "dod": _b64(dod),
                          "max_mm": float(np.nanmax(np.abs(dod))) if len(dod) else 0.0},
               "marks": marks}
    with open(os.path.join(out_dir, "view3d.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    return "view3d.json"


def _plotly_js():
    """Embed the Plotly bundle so the report stays a single shareable file."""
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "plotly.min.js")
    if os.path.isfile(p):
        with open(p, encoding="utf-8", errors="ignore") as f:
            return f.read()
    return ""


def _img(out_dir, name):
    if not name:
        return ""
    with open(os.path.join(out_dir, name), "rb") as f:
        return f'<img src="data:image/png;base64,{base64.b64encode(f.read()).decode()}">'


def _visual_table(interval):
    result = interval["visual_segmentation"]
    baseline, epoch = html.escape(interval["from"]), html.escape(interval["to"])
    rows = []
    for class_id, (name, _) in _VISUAL_STYLE.items():
        metrics = result["by_class"].get(VISUAL_CLASSES[class_id])
        if metrics is not None:
            rows.append(f"<tr><td>{name}</td><td>{metrics['area_m2']:.3f}</td>"
                        f"<td>{metrics['erosion_L']:.3f}</td><td>{metrics['deposition_L']:.3f}</td></tr>")
    return (f"<p>{baseline} → {epoch}. Classified {result['classified_coverage_pct']:.1f}% of the common DEM area."
            " Volumes come from thresholded elevation change within each class.</p>"
            "<table><tr><th>Visual class</th><th>Area m²</th><th>Erosion L</th><th>Deposition L</th></tr>"
            + "".join(rows) + "</table>")


def write_report(res, out_dir):
    iv = res["intervals"][-1]
    figs = res["figures"]
    rows = "".join(
        f"<tr><td>{html.escape(i['to'])}</td><td>{i['erosion_vol_L']:.2f}</td><td>{i['deposition_vol_L']:.2f}</td>"
        f"<td>{i['max_depth_mm']:.1f}</td><td>{i['common_coverage_pct']:.1f}%</td>"
        f"<td>{i['n_gullies']}</td><td>{i['n_collapses']}</td><td class='{i['risk']}'>{i['risk']}</td></tr>"
        for i in res["intervals"])
    gl = "".join(f"<tr><td>G{g['id']}</td><td>{g['length_m']*100:.1f}</td><td>{g['width_m']*100:.1f}</td><td>{g['mean_depth_mm']:.1f}</td>"
                 f"<td>{g['max_depth_mm']:.1f}</td><td>{g['volume_L']:.3f}</td><td>({g['centroid_m'][0]:.2f}, {g['centroid_m'][1]:.2f})</td></tr>"
                 for g in iv["gullies"])
    zt = "".join(f"<tr><td>{html.escape(z['name'])}</td><td>{'control' if z['control'] else 'treated'}</td><td>{z['erosion_L_per_m2']:.2f}</td>"
                 f"<td>{z['eroded_fraction']*100:.0f}%</td><td>{'' if z.get('reduction_vs_control_pct') is None else format(z['reduction_vs_control_pct'], '.0f') + '%'}</td></tr>"
                 for z in iv["zones"])
    al = "".join(f"<tr><td>{html.escape(str(e['name']))}</td><td>{e['align'].get('n_markers','-')}</td><td>{e['align'].get('rmse_mm',0):.2f}</td>"
                 f"<td>{e['dem_coverage_pct']:.0f}%</td></tr>" for e in res["epochs"])
    why = "; ".join(iv["risk_reasons"]) or "no significant change above noise"
    v3 = res["figures"].get("view3d")
    v3_body, v3_js = "", ""
    if v3 and os.path.isfile(os.path.join(out_dir, v3)):
        with open(os.path.join(out_dir, v3), encoding="utf-8") as f:
            payload = f.read()
        v3_body = """
<h2>3D reconstruction <span class=hint>drag to rotate · wheel to zoom</span></h2>
<label>Epoch <input type=range id=esl min=0 value=0 style="width:240px"> <span id=elab class=mono></span></label>
<label style="margin-left:16px">Colour
  <select id=cmode onchange=drawEpoch(+document.getElementById('esl').value)>
    <option value=rgb>original photo texture</option>
    <option value=z>elevation</option>
  </select></label>
<div id=view3d class=viewer></div>
<h2>Change detection in 3D <span class=hint>red = erosion · blue = deposition</span></h2>
<div id=viewchg class=viewer></div>"""
        pj = _plotly_js()
        jsv = pj if pj else ""
        v3_js = (("<script>" + jsv + "</script>") if jsv else
                 '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>')
        v3_js += ("<script>const VIEW3D=" + payload + ";" + """
const b64f=s=>{const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return new Float32Array(u.buffer)};
const b64u=s=>{const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u};
const LAY={margin:{l:0,r:0,t:0,b:0},scene:{aspectmode:'data',camera:{eye:{x:1.25,y:-1.35,z:1.55},up:{x:0,y:0,z:1}},
 xaxis:{title:'across (m)'},yaxis:{title:'down (m)'},zaxis:{title:'elevation (m)'}}};
function drawEpoch(i){
  const c=VIEW3D.clouds[i],xyz=b64f(c.xyz),rgb=b64u(c.rgb),x=[],y=[],z=[],col=[];
  for(let k=0;k<c.n;k++){x.push(xyz[3*k]);y.push(xyz[3*k+1]);z.push(xyz[3*k+2]);
    col.push('rgb('+rgb[3*k]+','+rgb[3*k+1]+','+rgb[3*k+2]+')');}
  document.getElementById('elab').textContent=c.name+'  (t='+c.time_h+' h, '+c.n+' pts)';
  const mode=document.getElementById('cmode').value,mk={size:2};
  if(mode==='rgb'){mk.color=col}else{mk.color=z;mk.colorscale='Viridis'}
  Plotly.react('view3d',[{type:'scatter3d',mode:'markers',x:x,y:y,z:z,marker:mk}],LAY);
}
function drawChange(){
  const c=VIEW3D.change,xyz=b64f(c.xyz),d=b64f(c.dod),x=[],y=[],z=[],v=[];
  for(let k=0;k<d.length;k++){x.push(xyz[3*k]);y.push(xyz[3*k+1]);z.push(xyz[3*k+2]);v.push(d[k]);}
  const M=Math.max(5,c.max_mm||5);
  const mk={size:2,color:v,cmin:-M,cmax:M,colorbar:{title:'mm',thickness:14},
    colorscale:[[0,'#a01c1c'],[0.5,'#f7f7f7'],[1,'#1f4e9c']],line:{width:0}};
  const tr=[{type:'scatter3d',mode:'markers',x:x,y:y,z:z,marker:mk,name:'change'}];
  if(VIEW3D.marks.gullies.length)tr.push({type:'scatter3d',mode:'markers',name:'gully',
    x:VIEW3D.marks.gullies.map(p=>p[0]),y:VIEW3D.marks.gullies.map(p=>p[1]),z:VIEW3D.marks.gullies.map(p=>p[2]),
    marker:{size:6,symbol:'diamond',color:'#e8a020',line:{color:'#000',width:1}}});
  if(VIEW3D.marks.collapses.length)tr.push({type:'scatter3d',mode:'markers',name:'collapse',
    x:VIEW3D.marks.collapses.map(p=>p[0]),y:VIEW3D.marks.collapses.map(p=>p[1]),z:VIEW3D.marks.collapses.map(p=>p[2]),
    marker:{size:7,symbol:'x',color:'#8b1a1a',line:{color:'#000',width:1}}});
  const lay=JSON.parse(JSON.stringify(LAY));lay.legend={x:0,y:1};
  lay.scene.zaxis.title='elevation (m) — '+c.to;
  Plotly.react('viewchg',tr,lay);
}
(function(){const s=document.getElementById('esl');
  if(!s)return;s.max=VIEW3D.clouds.length-1;s.value=s.max;s.oninput=()=>drawEpoch(+s.value);
  if(!VIEW3D.has_rgb){document.getElementById('cmode').value='z';}
  drawEpoch(+s.value);drawChange();})();
</script>""")
    sect = lambda t, *fs: f"<h2>{t}</h2><div class='row'>{''.join(_img(out_dir, f) for f in fs)}</div>"
    visual = ""
    visual_interval = next((i for i in reversed(res["intervals"]) if "visual_segmentation" in i), None)
    if visual_interval is not None:
        visual = sect("SlopeWatch visual segmentation", *figs.get("visual_segmentation", [])) + _visual_table(visual_interval)
        visual += ("<p class=note>The original SlopeWatch model was trained on synthetic images. "
                   "Verify candidates in field photos.</p>")
    home = (res.get("config") or {}).get("report_home_url")
    home_html = ""
    if home:
        home_html = ('<style>@media print{.sv-home{display:none}}</style>'
                     f'<a class="sv-home" href="{html.escape(str(home))}" title="返回演示集" '
                     'style="position:fixed;left:12px;bottom:12px;z-index:9999;background:#17395c;color:#fff;'
                     'text-decoration:none;font:13px/1 Microsoft YaHei,Segoe UI,Arial;padding:9px 13px;'
                     'border-radius:20px;box-shadow:0 2px 10px rgba(0,0,0,.25)">← 演示集</a>')
    body = f"""<!doctype html><meta charset=utf-8><title>SlopeVision report</title>{home_html}
<style>body{{font-family:Segoe UI,Arial;max-width:1100px;margin:20px auto;color:#222}}table{{border-collapse:collapse;margin:8px 0}}
td,th{{border:1px solid #bbb;padding:4px 10px;font-size:13px}}th{{background:#eef}}img{{max-width:100%;height:auto}}.row{{display:flex;flex-wrap:wrap;gap:8px}}
.UNRELIABLE{{background:#bbb;font-weight:700}}.warn{{background:#ffe0e0;padding:8px;border-left:4px solid #d33;font-size:13px}}.HIGH{{background:#f66;font-weight:700}}.MEDIUM{{background:#fc6}}.LOW{{background:#9d9}}.note{{background:#fffbe6;padding:8px;border-left:4px solid #fc0;font-size:13px}}
.viewer{{height:480px;border:1px solid #ddd;border-radius:6px;margin:6px 0 14px}}.hint{{font-size:12px;color:#666;font-weight:400}}.mono{{font-family:Consolas,monospace;font-size:12px}}</style>
<h1>坡镜智安 SlopeVision — Inspection report</h1>
<p>Latest interval: <b>{html.escape(iv['from'])} → {html.escape(iv['to'])}</b>. Overall triage: <span class='{iv['risk']}'>&nbsp;{iv['risk']}&nbsp;</span> ({html.escape(why)}).</p>
{('<div class=warn><b>Measurement reliability warnings</b><ul>' + ''.join('<li>' + html.escape(w) + '</li>' for w in iv['confidence']['warnings']) + '</ul></div>') if iv['confidence']['warnings'] else ''}
<h2>Key quantities (vs baseline)</h2><table>
<tr><th>Erosion volume</th><td>{iv['erosion_vol_L']:.2f} ± {iv.get('erosion_vol_unc_L', 0.0):.2f} L</td><th>Deposition volume</th><td>{iv['deposition_vol_L']:.2f} ± {iv.get('deposition_vol_unc_L', 0.0):.2f} L</td></tr>
<tr><th>Mean / max incision</th><td>{iv['mean_depth_mm']:.1f} / {iv['max_depth_mm']:.1f} mm</td><th>Net soil loss</th><td>{iv['net_loss_L']:.2f} ± {iv.get('net_loss_unc_L', 0.0):.2f} L</td></tr>
<tr><th>Eroded area</th><td>{iv['erosion_area_m2']:.3f} m²</td><th>Detection threshold</th><td>{iv['thr_mm']:.1f} mm (noise σ={iv['noise_mm']:.1f} mm)</td></tr>
<tr><th>Comparable area</th><td>{iv['valid_area_m2']:.3f} m²</td><th>DEM overlap</th><td>{iv['common_coverage_pct']:.1f}% of the analysis grid</td></tr></table>
<h2>All epochs</h2><table><tr><th>Epoch</th><th>Erosion L</th><th>Deposition L</th><th>Max depth mm</th><th>DEM overlap</th><th>Gullies</th><th>Collapses</th><th>Risk</th></tr>{rows}</table>
{v3_body}
{sect('Erosion / deposition regions, gullies and collapses', *figs['features'])}
{sect('Elevation change maps', *figs['change'])}
{visual}
{sect('Surface deformation rate', *figs['rate'])}
<h2>Gullies (latest epoch)</h2><table><tr><th>ID</th><th>Length cm</th><th>Width cm</th><th>Mean depth mm</th><th>Max depth mm</th><th>Volume L</th><th>Centroid (m)</th></tr>{gl or '<tr><td colspan=7>none detected</td></tr>'}</table>
{('<h2>Protection-measure evaluation</h2><table><tr><th>Zone</th><th>Type</th><th>Erosion L/m²</th><th>Eroded fraction</th><th>Reduction vs control</th></tr>' + zt + '</table>' + _img(out_dir, figs['zones'])) if zt else ''}
{sect('Profiles and 4D evolution', figs['profile'], figs['timeline'])}
{sect('DEMs per epoch', *figs['dem'])}
<h2>Registration quality</h2><table><tr><th>Epoch</th><th>Markers used</th><th>Marker RMSE mm</th><th>DEM coverage</th></tr>{al}</table>
<p class=note>Changes smaller than the detection threshold are not reported. The tool identifies surface hazards from 3D geometry; it does not
predict internal slip surfaces or failure time and is intended as an assisted-inspection aid.</p>"""
    p = os.path.join(out_dir, "report.html")
    with open(p, "w", encoding="utf-8") as f:
        f.write(body + v3_js)
    return "report.html"
