# -*- coding: utf-8 -*-
"""Per-run monitoring board.

The /live demo shows what a monitoring board looks like with synthetic data. This module produces the same
four panels for a real run: the 3D panel walks the run's DEMs, the second panel shows the change map figure
the report already drew, the third is the change grid with its statistics, and the fourth ties cumulative
erosion to the measured rate between epochs.

Nothing is synthesised: every number is taken from the pipeline's own comparisons.
"""
import base64
import json
import os

import numpy as np

from . import viz

VIEW_N = 46
DOD_N = 52


def _decimate(arr, n, fill):
    """Block-mean downsample so a noisy DEM does not turn into spikes on the 3D panel."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2 or a.size == 0:
        return np.full((n, n), fill)
    step = max(1, int(np.floor(min(a.shape) / n)))
    h, w = (a.shape[0] // step) * step, (a.shape[1] // step) * step
    if h == 0 or w == 0:
        return np.full((n, n), fill)
    blocks = a[:h, :w].reshape(h // step, step, w // step, step)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(blocks, axis=(1, 3))
    mean = np.where(np.isfinite(mean), mean, fill)
    mean = mean[:n, :n]
    if mean.shape != (n, n):                      # pad small grids
        pad = np.full((n, n), fill)
        pad[:mean.shape[0], :mean.shape[1]] = mean
        mean = pad
    return np.round(mean, 4)


def _png(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def build_bundle(dems, cmps, prep, cfg, figures=None, results=None, out_dir=None):
    """Turn a finished run into the board's data bundle."""
    names = [p.get("name", f"T{i}") for i, p in enumerate(prep)]
    times = [p.get("time_h") for p in prep]
    has_time = all(t is not None for t in times)

    # vertical exaggeration: relief has to stay visible next to a metre-scale footprint
    cell = float(cfg["cell"])
    span_y = cell * dems[0].shape[0] if dems else 1.0
    span_x = cell * dems[0].shape[1] if dems else 1.0
    stack = np.concatenate([d[np.isfinite(d)].ravel() for d in dems]) if dems else np.array([0.0])
    relief = float(stack.max() - stack.min()) if stack.size else 0.0
    exag = float(np.clip(0.16 * max(span_x, span_y) / max(relief, 1e-4), 1.0, 200.0))

    frames, cum_ero, rates = [], [], []
    change_figs = (figures or {}).get("change", [])
    dem_figs = (figures or {}).get("dem", [])
    running = 0.0
    for i, d in enumerate(dems):
        finite = d[np.isfinite(d)]
        fill = float(finite.min()) if finite.size else 0.0
        z = _decimate(d, VIEW_N, fill)
        if i == 0:
            dod = np.zeros((DOD_N, DOD_N))
            m = {"ero": 0.0, "dep": 0.0, "max": 0.0, "u95": 0.0, "cover": 100.0, "thr": None, "noise": None}
            run_ero = 0.0
        else:
            c = cmps[i - 1]
            dod = _decimate(np.asarray(c["diff"]) * 1000.0, DOD_N, 0.0)   # diff is in metres, show mm
            valid = np.asarray(c["valid"], bool)
            u95 = float(-np.nanpercentile(np.asarray(c["diff"])[valid], 2) * 1000.0) if valid.any() else 0.0
            m = {"ero": float(c["erosion_vol_L"]), "dep": float(c["deposition_vol_L"]),
                 "max": float(c["max_depth_mm"]), "u95": round(u95, 2),
                 "cover": float(c["common_coverage_pct"]), "thr": float(c["thr_mm"]),
                 "noise": float(c["noise_mm"])}
            run_ero = float(c["erosion_vol_L"])
            cum_ero.append(run_ero)
            dt = (times[i] - times[i - 1]) if has_time else None
            rates.append(round(run_ero / dt, 3) if dt else None)
        frame = {"t": float(times[i]) if has_time else float(i), "name": names[i], "z": z.tolist(),
                 "dod": dod.tolist(), "m": m}
        src = change_figs[i - 1] if (i > 0 and i - 1 < len(change_figs)) else (dem_figs[i] if i < len(dem_figs) else None)
        if src:
            base = out_dir or "."
            src = src if os.path.isabs(src) else os.path.join(base, src)
            if os.path.isfile(src):
                frame["view"] = _png(src)
        frames.append(frame)

    risk = None
    if results and results.get("intervals"):
        last = results["intervals"][-1]
        risk = {"level": last.get("risk"), "warnings": (last.get("confidence") or {}).get("warnings", [])}
    meta = {"names": names, "has_time": has_time,
            "unit": "h" if has_time else "期",
            "exag": round(exag, 1), "cell_mm": round(cell * 1000, 2),
            "span_x": round(span_x, 3), "span_y": round(span_y, 3),
            "view_n": VIEW_N, "dod_n": DOD_N,
            "title": "冲刷监测看板", "frames": len(frames)}
    return {"frames": frames, "t": [f["t"] for f in frames],
            "ero": [0.0] + cum_ero if frames else [], "rate": rates, "meta": meta, "risk": risk}


HTML = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<script>__PLOTLY__</script>
<style>
  :root{--navy:#142f40;--teal:#1f635d;--ink:#172d37;--mute:#5a7488;--line:#dbe4ec;--red:#c0392b;--bg:#eef2f5}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font-family:"Microsoft YaHei","Segoe UI",sans-serif}
  header{background:var(--navy);color:#fff;padding:12px 20px 11px;display:flex;align-items:flex-end;gap:16px}
  header h1{margin:0;font-size:21px;letter-spacing:.5px}
  header .sub{color:#9fb6c6;font-size:12px;margin-bottom:2px}
  header .chip{margin-left:auto;font-size:12px;font-weight:700;padding:5px 10px;border-radius:4px;
               background:#234a63;color:#dbeaf3}
  header .chip.HIGH{background:#7a1f1a;color:#ffd9d4}
  header .chip.MEDIUM{background:#7a5a12;color:#ffeac0}
  main{max-width:1500px;margin:14px auto;padding:0 16px 18px;display:grid;gap:12px;
       grid-template-columns:1.55fr 1fr;grid-template-rows:auto auto}
  .panel{background:#fff;border:1px solid var(--line);border-radius:6px;padding:10px 12px 12px;position:relative}
  .panel h2{margin:0 0 6px;font-size:14px;color:var(--navy);display:flex;align-items:baseline;gap:8px}
  .panel h2 b{color:var(--teal);font-size:13px}
  .panel h2 .hint{font-size:11.5px;color:var(--mute);font-weight:400}
  #p1{grid-row:1/3}
  #scene{width:100%;height:340px}
  .ovl{position:absolute;z-index:5;font-size:12px;background:rgba(255,255,255,.86);border:1px solid var(--line);
       border-radius:4px;padding:4px 9px}
  .ovl.tl{left:24px;top:44px}.ovl.tr{right:24px;top:44px;font-weight:700;color:var(--teal)}
  .ovl.tc{left:50%;transform:translateX(-50%);bottom:16px;color:var(--navy);font-weight:700}
  #cam{width:100%;max-height:236px;object-fit:contain;border:1px solid var(--line);border-radius:4px;background:#f6f9fb}
  .cammeta{display:flex;gap:14px;font-size:11.5px;color:var(--mute);margin-top:5px}
  .cammeta b{color:var(--ink)}
  #dod{width:100%;height:158px}
  #chart{width:100%;height:180px}
  .kpis{display:flex;gap:10px;margin:8px 0 0}
  .kpi{flex:1;background:#f6f9fb;border:1px solid var(--line);border-radius:5px;padding:6px 9px}
  .kpi span{display:block;font-size:11px;color:var(--mute)}
  .kpi b{font-size:17px;color:var(--navy)}
  .kpi b em{font-style:normal;font-size:11px;color:var(--mute);font-weight:400}
  #p4{grid-column:1/3}
  .ctrl{grid-column:1/3;display:flex;align-items:center;gap:12px;background:#fff;border:1px solid var(--line);
        border-radius:6px;padding:9px 12px}
  .ctrl button{background:var(--teal);color:#fff;border:0;border-radius:5px;padding:7px 15px;font-size:13px;
               cursor:pointer;font-weight:700}
  .ctrl button.ghost{background:#eef3f8;color:var(--navy);border:1px solid var(--line)}
  .ctrl input[type=range]{flex:1;accent-color:var(--teal)}
  .ctrl .clock{font-size:13px;color:var(--navy);min-width:120px;font-weight:700}
  .foot{grid-column:1/3;color:var(--mute);font-size:11.5px;text-align:center;padding-top:2px}
</style></head>
<body>
<header>
  <div><h1>__TITLE__</h1><div class="sub">逐期 DEM / 高程差分 / 冲淤量化 / 速率</div></div>
  <div class="chip __RISKCLS__">__RISKTEXT__</div>
</header>
<main>
  <section class="panel" id="p1">
    <h2><b>01</b> 三维坡面 <span class="hint">按时相演化（竖向放大 __EXAG__×）</span></h2>
    <div id="scene"></div>
    <div class="ovl tl">坡面坐标系 · 格距 __CELL__ mm</div>
    <div class="ovl tr" id="phase"></div>
    <div class="ovl tc" id="tbig"></div>
  </section>
  <section class="panel">
    <h2><b>02</b> 高程变化图 <span class="hint">相对基准期</span></h2>
    <img id="cam" alt="change figure">
    <div class="cammeta"><span>时相 <b id="fno"></b></span><span>历时 <b id="ft"></b></span></div>
  </section>
  <section class="panel">
    <h2><b>03</b> 高程变化云图 <span class="hint">相对基准期 · mm（红=冲刷，蓝=堆积）</span></h2>
    <div id="dod"></div>
    <div class="kpis">
      <div class="kpi"><span>冲刷量</span><b id="k_ero">0 <em>L</em></b></div>
      <div class="kpi"><span>U95 冲刷深度</span><b id="k_u95">0 <em>mm</em></b></div>
      <div class="kpi"><span>最大下切</span><b id="k_max">0 <em>mm</em></b></div>
      <div class="kpi"><span>共同覆盖</span><b id="k_cov">0 <em>%</em></b></div>
    </div>
  </section>
  <section class="panel" id="p4">
    <h2><b>04</b> 冲刷量与速率 <span class="hint">速率 = 相邻时相冲刷量 / 时间间隔</span></h2>
    <div id="chart"></div>
  </section>
  <div class="ctrl">
    <button id="play">▶ 播放</button>
    <button class="ghost" id="reset">⟲ 重置</button>
    <span class="clock" id="clock"></span>
    <input type="range" id="seek" min="0" value="0" step="1">
  </div>
  <div class="foot">由 slopevision 流水线生成；数据来自本 run 的 DEM 与差分结果。</div>
</main>
<script>
const S = __DATA__;
const $=id=>document.getElementById(id);
let F=0, playing=false, timer=null, sceneGd=null, dodGd=null, chartGd=null;
const isTime = S.meta.has_time;
const tLabel = i => isTime ? (S.t[i].toFixed(2)+' h') : ('第 '+(i+1)+' 期');
function buildScene(){
  const f=S.frames[0], n=f.z.length, xs=[], ys=[];
  for(let i=0;i<n;i++){ xs.push(-S.meta.span_x/2 + S.meta.span_x*i/(n-1));
                        ys.push(-S.meta.span_y/2 + S.meta.span_y*i/(n-1)); }
  const zz=f.z.map(r=>r.map(v=>v*S.meta.exag));
  const flat=zz.flat(), zmin=Math.min(...flat), zmax=Math.max(...flat);
  sceneGd=$('scene');
  Plotly.newPlot(sceneGd,[{type:'surface',z:zz,x:xs,y:ys,
    colorscale:[[0,'#5a3d22'],[0.25,'#7c5733'],[0.5,'#9c7348'],[0.75,'#c39a67'],[1,'#e8cfa4']],
    cmin:zmin,cmax:zmax,showscale:false,
    lighting:{ambient:.45,diffuse:.75,specular:.05,roughness:.98}}],
    {margin:{l:0,r:0,t:0,b:0},scene:{xaxis:{visible:false},yaxis:{visible:false},zaxis:{visible:false},
      aspectmode:'data', camera:{eye:{x:1.75,y:-1.85,z:1.35}}, bgcolor:'rgba(0,0,0,0)'},
     paper_bgcolor:'rgba(0,0,0,0)',displayModeBar:false},{displayModeBar:false,responsive:true});
}
function buildDod(){
  const dmax=Math.max(6, ...S.frames.map(f=>f.dod.flat().map(Math.abs)).flat().map(Math.abs));
  dodGd=$('dod');
  Plotly.newPlot(dodGd,[{type:'heatmap',z:S.frames[0].dod,
    colorscale:[[0,'#7f0000'],[0.15,'#d73027'],[0.4,'#fc8d59'],[0.5,'#f7f7f7'],
                [0.6,'#91bfdb'],[0.85,'#4575b4'],[1,'#08306b']],
    zmin:-dmax,zmax:dmax,showscale:true,
    colorbar:{thickness:9,len:.95,tickfont:{size:9},title:{text:'mm',side:'top',font:{size:10}}}}],
    {margin:{l:2,r:2,t:2,b:2},paper_bgcolor:'#fff',plot_bgcolor:'#fff',displayModeBar:false},
    {displayModeBar:false,responsive:true});
}
function buildChart(){
  const tt = S.t, xs = isTime ? tt : tt.map((_,i)=>i+1);
  const rateX = isTime ? tt.slice(1) : xs.slice(1);
  chartGd=$('chart');
  Plotly.newPlot(chartGd,[
    {x:xs,y:S.ero,name:'累计冲刷 (L)',mode:'lines+markers',line:{color:'#1f635d',width:2.2},
     fill:'tozeroy',fillcolor:'rgba(31,99,93,.10)'},
    {x:rateX,y:S.rate,name:(isTime?'冲刷速率 (L/h)':'冲刷量 (L/期)'),mode:'lines+markers',yaxis:'y2',
     line:{color:'#c47f17',width:2}}],
    {margin:{l:46,r:50,t:8,b:28},paper_bgcolor:'#fff',plot_bgcolor:'#fff',displayModeBar:false,
     legend:{orientation:'h',x:0,y:1.2,font:{size:11}},hovermode:'x unified',
     xaxis:{title:{text:isTime?'历时 (h)':'时相',font:{size:11}},gridcolor:'#eef2f5'},
     yaxis:{title:{text:'累计冲刷 (L)',font:{size:11}},gridcolor:'#eef2f5',rangemode:'tozero'},
     yaxis2:{title:{text:isTime?'速率 (L/h)':'增量 (L)',font:{size:11}},overlaying:'y',side:'right',
             rangemode:'tozero',showgrid:false}},
    {displayModeBar:false,responsive:true});
}
function render(i){
  F=Math.max(0,Math.min(S.frames.length-1,i));
  const f=S.frames[F];
  Plotly.restyle(sceneGd,{'z':[f.z.map(r=>r.map(v=>v*S.meta.exag))]},[0]);
  Plotly.restyle(dodGd,{'z':[f.dod]},[0]);
  if(f.view) $('cam').src=f.view;
  $('fno').textContent=f.name; $('ft').textContent=tLabel(F);
  $('tbig').textContent=tLabel(F);
  $('phase').textContent=f.name;
  $('clock').textContent=F+1+' / '+S.frames.length+' · '+f.name;
  $('k_ero').innerHTML=f.m.ero.toFixed(2)+' <em>L</em>';
  $('k_u95').innerHTML=f.m.u95.toFixed(1)+' <em>mm</em>';
  $('k_max').innerHTML=f.m.max.toFixed(1)+' <em>mm</em>';
  $('k_cov').innerHTML=f.m.cover.toFixed(0)+' <em>%</em>';
  $('seek').value=F;
}
function start(){if(playing)return;playing=true;$('play').textContent='⏸ 暂停';
  timer=setInterval(()=>render(F+1>=S.frames.length?0:F+1),900);}
function pause(){playing=false;clearInterval(timer);timer=null;$('play').textContent='▶ 播放';}
$('play').onclick=()=>playing?pause():start();
$('reset').onclick=()=>{pause();render(0);};
$('seek').max=S.frames.length-1;
$('seek').oninput=e=>render(parseInt(e.target.value,10));
buildScene();buildDod();buildChart();
const q=new URLSearchParams(location.search);
render(q.get("f")!==null ? Math.min(S.frames.length-1, parseInt(q.get("f"),10)||0) : S.frames.length-1);
</script>
</body></html>
"""


def write_board(dems, cmps, prep, cfg, figures, out_dir, results=None):
    """Write board.html next to report.html and return its filename."""
    bundle = build_bundle(dems, cmps, prep, cfg, figures, results, out_dir)
    plotly = viz._plotly_js()
    risk = (results or {}).get("intervals", [{}])[-1].get("risk") if results else None
    risk_text = {"HIGH": "风险: HIGH", "MEDIUM": "风险: MEDIUM", "LOW": "风险: LOW",
                 "UNRELIABLE": "测量不可信"}.get(risk, "监测中")
    title = os.path.basename(os.path.abspath(out_dir)) or "run"
    html = (HTML.replace("__PLOTLY__", plotly)
                .replace("__DATA__", json.dumps(bundle, ensure_ascii=False))
                .replace("__TITLE__", f"冲刷监测看板 · {title}")
                .replace("__RISKCLS__", risk or "")
                .replace("__RISKTEXT__", risk_text)
                .replace("__EXAG__", str(bundle["meta"]["exag"]))
                .replace("__CELL__", str(bundle["meta"]["cell_mm"])))
    path = os.path.join(out_dir, "board.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return "board.html"
