"""Figures (PNG) and a self-contained HTML inspection report."""
import os, base64, html
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def _extent(roi):
    return [0, roi[1] - roi[0], roi[3] - roi[2], 0]


def make_figures(dems, cmps, rates, prep, cfg, roi, out_dir):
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
    return figs


def _save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=130)
    plt.close(fig)
    return name


def _img(out_dir, name):
    if not name:
        return ""
    with open(os.path.join(out_dir, name), "rb") as f:
        return f'<img src="data:image/png;base64,{base64.b64encode(f.read()).decode()}">'


def write_report(res, out_dir):
    iv = res["intervals"][-1]
    figs = res["figures"]
    rows = "".join(
        f"<tr><td>{html.escape(i['to'])}</td><td>{i['erosion_vol_L']:.2f}</td><td>{i['deposition_vol_L']:.2f}</td>"
        f"<td>{i['max_depth_mm']:.1f}</td><td>{i['n_gullies']}</td><td>{i['n_collapses']}</td><td class='{i['risk']}'>{i['risk']}</td></tr>"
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
    sect = lambda t, *fs: f"<h2>{t}</h2><div class='row'>{''.join(_img(out_dir, f) for f in fs)}</div>"
    body = f"""<!doctype html><meta charset=utf-8><title>SlopeVision report</title>
<style>body{{font-family:Segoe UI,Arial;max-width:1100px;margin:20px auto;color:#222}}table{{border-collapse:collapse;margin:8px 0}}
td,th{{border:1px solid #bbb;padding:4px 10px;font-size:13px}}th{{background:#eef}}img{{max-width:100%;height:auto}}.row{{display:flex;flex-wrap:wrap;gap:8px}}
.UNRELIABLE{{background:#bbb;font-weight:700}}.warn{{background:#ffe0e0;padding:8px;border-left:4px solid #d33;font-size:13px}}.HIGH{{background:#f66;font-weight:700}}.MEDIUM{{background:#fc6}}.LOW{{background:#9d9}}.note{{background:#fffbe6;padding:8px;border-left:4px solid #fc0;font-size:13px}}</style>
<h1>坡镜智安 SlopeVision — Inspection report</h1>
<p>Latest interval: <b>{html.escape(iv['from'])} → {html.escape(iv['to'])}</b>. Overall triage: <span class='{iv['risk']}'>&nbsp;{iv['risk']}&nbsp;</span> ({html.escape(why)}).</p>
{('<div class=warn><b>Measurement reliability warnings</b><ul>' + ''.join('<li>' + html.escape(w) + '</li>' for w in iv['confidence']['warnings']) + '</ul></div>') if iv['confidence']['warnings'] else ''}
<h2>Key quantities (vs baseline)</h2><table>
<tr><th>Erosion volume</th><td>{iv['erosion_vol_L']:.2f} L</td><th>Deposition volume</th><td>{iv['deposition_vol_L']:.2f} L</td></tr>
<tr><th>Mean / max incision</th><td>{iv['mean_depth_mm']:.1f} / {iv['max_depth_mm']:.1f} mm</td><th>Net soil loss</th><td>{iv['net_loss_L']:.2f} L</td></tr>
<tr><th>Eroded area</th><td>{iv['erosion_area_m2']:.3f} m²</td><th>Detection threshold</th><td>{iv['thr_mm']:.1f} mm (noise σ={iv['noise_mm']:.1f} mm)</td></tr></table>
<h2>All epochs</h2><table><tr><th>Epoch</th><th>Erosion L</th><th>Deposition L</th><th>Max depth mm</th><th>Gullies</th><th>Collapses</th><th>Risk</th></tr>{rows}</table>
{sect('Erosion / deposition regions, gullies and collapses', *figs['features'])}
{sect('Elevation change maps', *figs['change'])}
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
        f.write(body)
    return "report.html"
