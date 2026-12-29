(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const q = new URLSearchParams(location.search);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const fmt = x => x.toFixed(2);
  const pad = n => String(n).padStart(2, "0");
  const time = e => e.captured.slice(11, 16);
  const marker = (e, id) => e.markers.find(m => m.id === id);
  const set = (id, value) => { $(id).textContent = value; };
  const pressed = (id, value) => $(id).setAttribute("aria-pressed", String(value));
  let data, epochs, pictures, limit, index = 0, pinned = null, peak = null;
  let running = false, timer, wakeLock, progress;
  const scene = $("scene");

  function validate(d) {
    const {meta, epoch1_to_65_heldout: results} = d.motion_experiment;
    if (d.epochs.length !== 6 || meta.n_train_rtk !== 14 || meta.n_test_rtk !== 65 ||
        ![results.stereo_ba.pos3d.mae_cm, results.stereo_ba.mag_mae_cm, results.stereo_ba.mag_r].every(Number.isFinite)) {
      throw Error("盲测汇总不完整");
    }
    d.epochs.forEach((e, i) => {
      if (e.epoch !== i + 1 || e.markers.length !== 13 || !e.captured ||
          ![e.t,e.pos_mae_cm,e.mean_rtk_cm,e.mean_ba_cm].every(Number.isFinite) ||
          (i ? e.t <= d.epochs[i-1].t : e.t !== 0) || !e.view.startsWith("data:image/jpeg;base64,")) {
        throw Error("观测期次不完整");
      }
      for (let id=1; id<=14; id++) {
        const uv = e.uv[id], m = marker(e,id);
        if (!uv || uv.length !== 2 || !uv.every(v => Number.isFinite(v) && v >= 0 && v <= 1) ||
            (id !== 14 && (!m || ![m.disp_rtk_cm,m.disp_ba_cm,...m.rtk,...m.ba].every(Number.isFinite)))) {
          throw Error("测杆数据不完整");
        }
      }
    });
  }

  async function boot() {
    const embedded = $("rtk-data");
    if (embedded) {
      data = JSON.parse(embedded.textContent);
    } else {
      const response = await fetch("/assets/live_dccrp.json");
      if (!response.ok) throw Error("无法读取实测数据");
      data = await response.json();
    }
    validate(data);
    epochs = data.epochs;
    // Load and decode once. Playback never waits for a network request.
    pictures = await Promise.all(epochs.map(async e => {
      const photo = new Image();
      photo.className = "frame";
      photo.src = e.view;
      photo.alt = e.captured + " 右相机实拍，" + e.label;
      await photo.decode();
      return photo;
    }));
    const exp = data.motion_experiment;
    const ba = exp.epoch1_to_65_heldout.stereo_ba;
    set("pos", fmt(ba.pos3d.mae_cm)+" cm");
    set("mag", fmt(ba.mag_mae_cm)+" cm");
    set("corr", ba.mag_r.toFixed(3));
    set("sample", "第 2 至 6 期 · "+exp.meta.n_test_rtk+" 个点次");
    const max = Math.max(...epochs.flatMap(e => e.markers.flatMap(m => [m.disp_rtk_cm,m.disp_ba_cm])));
    limit = Math.max(20,Math.ceil(max/20)*20);

    epochs.forEach((e,i) => {
      const step = document.createElement("button");
      step.innerHTML = "<b>"+pad(e.epoch)+"</b><span></span>";
      step.lastChild.textContent = time(e);
      step.title = e.label+" · "+e.captured.replace("T"," ");
      step.setAttribute("aria-label", step.title);
      step.onclick = () => seek(i);
      $("steps").append(step);
    });
    for (let id=1; id<=13; id++) {
      const button = document.createElement("button");
      button.className = "row";
      button.innerHTML = '<span>M'+pad(id)+'</span><span class="track"><i></i><i></i></span>'+
        '<span class="rtk"></span><span class="ba"></span>';
      button.onclick = () => selectMarker(id);
      $("markers").append(button);
    }
    const target = Number(q.get("t"));
    const hasTarget = !!q.get("t")?.trim() && Number.isFinite(target);
    if (hasTarget) {
      // The optional t parameter is elapsed minutes, including uneven capture intervals.
      index = epochs.reduce((best,e,i) => Math.abs(e.t-target)<Math.abs(epochs[best].t-target)?i:best,0);
    }
    $("board").hidden = false;
    $("loading").hidden = true;
    bind();
    render();
    const autoplay = q.get("play") ?? q.get("afk");
    setRunning(autoplay === "1" || (autoplay == null && !hasTarget && !reduced.matches));
  }

  function selectMarker(id) {
    pinned = pinned === id ? null : id;
    render();
  }

  function render() {
    const e = epochs[index];
    const largest = e.markers.reduce((a,m) => a.disp_rtk_cm >= m.disp_rtk_cm ? a : m);
    peak = pinned ?? (index ? largest.id : null);
    set("phase", "第 "+pad(e.epoch)+" 期　"+e.label);
    set("capture", "右相机 · "+e.captured.slice(0,10)+"　"+time(e)+"　+"+e.t.toFixed(1)+" min");
    set("focus", peak ? (pinned?"实测位移":"本期最大位移")+" · M"+pad(peak) : "首期参考位置");
    const value = document.createElement("b");
    value.textContent = peak ? fmt(marker(e,peak).disp_rtk_cm)+" cm" : "14 个标定点";
    $("focus").append(value);
    // At calibration every displacement is zero. Show the actual survey heights
    // relative to M14 instead. Keep the time plot in displacement units throughout.
    const calibration = index === 0;
    const baseH = data.base_marker_14[2];
    const values = m => calibration ? [m.rtk[2]-baseH, m.ba[2]-baseH] : [m.disp_rtk_cm, m.disp_ba_cm];
    const extent = calibration ? Math.ceil(Math.max(...e.markers.flatMap(values))/2)*2 : limit;
    const interval = calibration ? 2 : 20;
    const mean = axis => e.markers.reduce((sum,m)=>sum+values(m)[axis],0)/e.markers.length;
    set("comparisonTitle",calibration?"标定期相对高程":"逐杆位移对比");
    set("comparisonNote",calibration?"以 M14 为零点 · 单位 m":"相对首期 · 单位 cm");
    set("rtkLabel",calibration?"RTK 平均高程":"RTK 平均位移");
    set("baLabel",calibration?"双目平均高程":"双目平均位移");
    set("meanRtk", fmt(calibration ? mean(0) : e.mean_rtk_cm));
    set("meanBa", fmt(calibration ? mean(1) : e.mean_ba_cm));
    set("posMae", calibration ? data.motion_experiment.meta.n_train_rtk : fmt(e.pos_mae_cm));
    set("errLabel", calibration ? "标定点数" : "本期定位 MAE");
    $("markers").style.setProperty("--tick", (100*interval/extent)+"%");
    $("scale").replaceChildren();
    for (let n=0; n<=extent; n+=interval) {
      const tick = document.createElement("span");
      tick.textContent = n;
      $("scale").append(tick);
    }
    [...$("markers").children].forEach((row,i) => {
      const m = marker(e,i+1);
      row.classList.toggle("hot", m.id === peak);
      row.setAttribute("aria-pressed", String(m.id === pinned));
      const [measured,estimate] = values(m), unit = calibration ? "米" : "厘米";
      row.setAttribute("aria-label", "M"+m.id+"，RTK "+fmt(measured)+unit+"，双目 "+fmt(estimate)+unit);
      row.querySelector(".rtk").textContent = fmt(measured);
      row.querySelector(".ba").textContent = fmt(estimate);
      const bars = row.querySelectorAll("i");
      bars[0].style.width = measured/extent*100+"%";
      bars[1].style.width = estimate/extent*100+"%";
    });
    [...$("steps").children].forEach((button,i) => {
      if (i === index) button.setAttribute("aria-current","step");
      else button.removeAttribute("aria-current");
    });
    drawPhoto();
    drawTrend();
    if (!scene.hidden) drawModel();
  }

  function drawPhoto() {
    const picture = $("picture"), e = epochs[index];
    const active = document.activeElement?.dataset?.pin;
    picture.replaceChildren(pictures[index]);
    if ($("labels").getAttribute("aria-pressed") === "false") return;
    for (const [key,uv] of Object.entries(e.uv)) {
      const id = Number(key), base = id === 14;
      const pin = document.createElement(base ? "span" : "button");
      pin.className = "pin"+(base?" base":"")+(id===peak?" hot":"");
      pin.textContent = key;
      pin.dataset.pin = key;
      pin.style.left = uv[0]*100+"%";
      pin.style.top = uv[1]*100+"%";
      pin.title = base ? "M14 参考杆" : "M"+pad(id)+"　RTK 实测 "+fmt(marker(e,id).disp_rtk_cm)+" cm";
      pin.setAttribute("aria-label",pin.title);
      if (!base) {
        pin.setAttribute("aria-pressed", String(id === pinned));
        pin.onclick = () => selectMarker(id);
      }
      picture.append(pin);
      if (active === key) pin.focus({preventScroll:true});
    }
  }

  function fitPhoto() {
    const parent = $("field"), picture = $("picture");
    if (parent.hidden) return;
    const w=parent.clientWidth, h=parent.clientHeight, ratio=pictures[0].naturalWidth/pictures[0].naturalHeight;
    // Crop the empty margins around the array, never stretch a frame. The same
    // transform applies to the full image and to every projected marker.
    const height = Math.min(1.19*h,Math.max(h,w/ratio));
    const width = height*ratio;
    picture.style.setProperty("--dot", Math.max(15,height*.053)+"px");
    Object.assign(picture.style, {width:width+"px",height:height+"px",
      top:(h-height)*.39+"px",left:(w-width)/2+"px"});
  }

  function drawTrend() {
    const host=$("history"), w=host.clientWidth, h=host.clientHeight;
    if (!w || !h) return;
    $("unpin").hidden = !pinned;
    $("chartTitle").innerHTML = (pinned ? "M"+pad(pinned)+" 位移" : "13 杆平均位移")+" <small>cm</small>";
    const series = epochs.map(e => {
      const m = pinned && marker(e,pinned);
      return m ? [m.disp_rtk_cm,m.disp_ba_cm] : [e.mean_rtk_cm,e.mean_ba_cm];
    });
    const top = Math.max(10, Math.ceil(Math.max(...series.flat())/10)*10);
    const fs = parseFloat(getComputedStyle(host).fontSize);
    const x = i => fs*2.3 + (w-fs*4.1)*epochs[i].t/epochs.at(-1).t;
    const y = v => fs*1.1 + (h-3.1*fs)*(1-v/top);
    let graph='<svg role="img" aria-label="各观测时刻实测和估计位移，单位厘米">';
    const count = top%30===0 ? 3 : 2;
    for (let k=0;k<=count;k++) {
      const v=k*top/count;
      graph+='<path d="M'+x(0)+' '+y(v)+' H'+x(5)+'" stroke="#dae4e8"/>'+
        '<text x="0" y="'+y(v)+'" dy=".35em">'+v+'</text>';
    }
    graph+='<path d="M'+x(index)+' '+y(top)+' V'+y(0)+'" stroke="#45877b" stroke-dasharray="3 3"/>';
    series.forEach((_,i) => {
      graph+='<text x="'+x(i)+'" y="'+(h-4)+'" text-anchor="middle" class="'+(i===index?"current":"")+'">'+time(epochs[i])+'</text>';
    });
    ["#007a6d","#d56824"].forEach((color,c) => {
      const pts=series.map((s,i)=>x(i)+","+y(s[c])).join(" ");
      graph+='<polyline points="'+pts+'" stroke="'+color+'" stroke-width="2.5" fill="none"'+(c?' stroke-dasharray="6 4"':'')+'/>';
      series.forEach((s,i) => {
        const r = (i===index?6:4)-(c?1.4:0);
        graph+='<circle cx="'+x(i)+'" cy="'+y(s[c])+'" r="'+r+'" fill="'+(c?color:"#fff")+'" stroke="'+(c?"#fff":color)+'" stroke-width="'+(c?1:2.2)+'"/>';
      });
    });
    series.forEach((s,i) => {
      graph+='<rect data-index="'+i+'" x="'+(x(i)-fs*1.4)+'" width="'+fs*2.8+'" height="100%" fill="transparent">'+
        '<title>'+time(epochs[i])+'　RTK '+fmt(s[0])+' cm，双目 '+fmt(s[1])+' cm</title></rect>';
    });
    host.innerHTML = graph+"</svg>";
  }

  // The interpolated surface is fixed to the calibration frame. Each vector
  // joins two RTK positions, never an RTK point and a stereo estimate.
  function drawModel() {
    const e=epochs[index], sf=data.surface, ref=data.base_marker_14;
    const vectors = e.markers.flatMap(m => [marker(epochs[0],m.id).rtk,m.rtk,[null,null,null]]);
    const points = arr => ({x:arr.map(v=>v[0]), y:arr.map(v=>v[1]), z:arr.map(v=>v[2])});
    const axis = title => ({title:{text:title,font:{size:11}},gridcolor:"#ccdbdf",showbackground:false});
    const traces = [
      {type:"surface",x:sf.E,y:sf.N,z:sf.H,opacity:.68,showscale:false,hoverinfo:"skip",
       colorscale:[[0,"#b3cdc0"],[.5,"#76ad98"],[1,"#4e907e"]]},
      {type:"scatter3d",mode:"lines",name:"RTK 位移",...points(vectors),line:{color:"#17374b",width:4},hoverinfo:"skip"},
      {type:"scatter3d",mode:"markers+text",name:"RTK 实测",...points(e.markers.map(m=>m.rtk)),
       text:e.markers.map(m=>m.id===peak?"M"+m.id:""),hovertext:e.markers.map(m=>"M"+m.id),
       textposition:"top center",textfont:{size:13},
       marker:{color:"#007a6d",size:e.markers.map(m=>m.id===peak?9:5),line:{color:"white",width:1}}},
      {type:"scatter3d",mode:"markers",name:"双目估计",...points(e.markers.map(m=>m.ba)),
       text:e.markers.map(m=>"M"+m.id),marker:{color:"#ec7929",size:5,symbol:"diamond"}},
      {type:"scatter3d",mode:"markers+text",name:"参考杆",...points([ref]),
       text:["M14"],textposition:"top center",marker:{color:"#102e37",symbol:"square",size:5}},
    ];
    Plotly.react(scene,traces,{
      uirevision:"rtk",paper_bgcolor:"#f7fafb",margin:{l:4,r:4,b:14,t:4},
      scene:{xaxis:axis("E (m)"),yaxis:axis("N (m)"),zaxis:axis("H (m)"),aspectmode:"data",
        camera:{eye:{x:1.3,y:-1.8,z:1.24}},dragmode:"orbit"},
      legend:{x:1,xanchor:"right",y:1,bgcolor:"#ffffffcb",font:{size:11}},
      annotations:[{x:.02,y:.72,xref:"paper",yref:"paper",xanchor:"left",
        text:"首期测点插值坡面",showarrow:false,font:{size:12,color:"#405e64"}}],
    },{displayModeBar:false,responsive:true}).catch(modelFailed);
  }

  function modelFailed() {
    switchView(false);
    $("modelView").disabled = true;
    set("modelView", "三维视图不可用");
  }
  async function switchView(model) {
    if (model && !window.Plotly) {
      $("modelView").disabled = true;
      try {
        await new Promise((resolve,reject) => {
          const script = document.createElement("script");
          script.onload = resolve;
          script.onerror = reject;
          script.src = "/assets/plotly.min.js";
          document.head.append(script);
        });
        $("modelView").disabled = false;
      } catch { modelFailed(); return; }
    }
    $("field").hidden = $("labels").hidden = model;
    scene.hidden = !model;
    pressed("modelView",model);
    pressed("photoView",!model);
    if (model) drawModel();
    else fitPhoto();
  }

  function schedule() {
    clearTimeout(timer);
    progress?.remove();
    if (!running || document.hidden || $("details").open) return;
    const delay = Number($("speed").value)*1000;
    if (!reduced.matches) {
      progress = document.createElement("i");
      $("steps").children[index].append(progress);
      progress.animate([{transform:"scaleX(0)"},{transform:"scaleX(1)"}],delay);
    }
    timer = setTimeout(() => {
      index = (index+1)%epochs.length;
      render();
      schedule();
    },delay);
  }
  async function keepAwake() {
    const wanted = () => running && !document.hidden && document.body.classList.contains("presenting");
    if (!wanted()) {
      await wakeLock?.release().catch(()=>{});
      wakeLock = null;
    } else if (navigator.wakeLock && (!wakeLock || wakeLock.released)) {
      try {
        const lock = await navigator.wakeLock.request("screen");
        if (wanted()) wakeLock = lock;
        else await lock.release();
      } catch { /* The browser or power policy can deny an optional screen lock. */ }
    }
  }
  function setRunning(on) {
    running = on;
    $("play").querySelector("span").textContent = on ? "暂停" : "轮播";
    $("playIcon").setAttribute("d", on ? "M4 3h4v14H4zM12 3h4v14h-4z" : "M4 2l13 8L4 18z");
    pressed("play",on);
    schedule();
    keepAwake();
  }
  function seek(i) {
    setRunning(false);
    index = (i+epochs.length)%epochs.length;
    render();
  }
  function presentationMode(on) {
    document.body.classList.toggle("presenting",on);
    pressed("fullscreen",on);
    const fallback = on && !document.fullscreenElement;
    $("fullscreen").querySelector("span").textContent = on ? (fallback?"退出展示":"退出全屏") : "全屏";
    $("fullscreen").title = fallback ? "当前为窗口展示，浏览器支持时可用 F11 全屏" : "全屏展示 (F)";
    keepAwake();
  }
  async function fullscreen() {
    if (document.fullscreenElement) return document.exitFullscreen().catch(()=>{});
    if (document.body.classList.contains("presenting")) return presentationMode(false);
    presentationMode(true);
    if (document.fullscreenEnabled) {
      try { await document.documentElement.requestFullscreen(); }
      catch { /* Embedded browsers can restrict fullscreen. Keep the in-window presentation. */ }
    }
  }
  function bind() {
    $("play").onclick = () => setRunning(!running);
    $("speed").onchange = schedule;
    $("unpin").onclick = () => selectMarker(null);
    $("history").onclick = ev => {
      if (ev.target.dataset.index != null) seek(Number(ev.target.dataset.index));
    };
    $("labels").onclick = () => {
      const show = $("labels").getAttribute("aria-pressed") !== "true";
      pressed("labels",show);
      set("labels", show?"隐藏标号":"显示标号");
      drawPhoto();
    };
    $("photoView").onclick = () => switchView(false);
    $("modelView").onclick = () => switchView(true);
    $("info").onclick = () => { $("details").showModal(); schedule(); };
    $("details").onclose = schedule;
    $("fullscreen").onclick = fullscreen;
    let wasFullscreen = false;
    document.addEventListener("fullscreenchange", () => {
      const full = !!document.fullscreenElement;
      if (full || wasFullscreen) presentationMode(full);
      wasFullscreen = full;
    });
    document.addEventListener("visibilitychange", () => { schedule(); keepAwake(); });
    document.addEventListener("keydown", event => {
      if (event.altKey || event.ctrlKey || event.metaKey || event.target.matches("select") || $("details").open) return;
      if (event.key === "ArrowLeft") seek(index-1);
      else if (event.key === "ArrowRight") seek(index+1);
      else if (event.key.toLowerCase() === "f") fullscreen();
      else if (event.key === "Escape" && !document.fullscreenElement) presentationMode(false);
      else if (event.key === " " && !event.target.closest("button,a")) setRunning(!running);
      else return;
      event.preventDefault();
    });
    new ResizeObserver(fitPhoto).observe($("field"));
    new ResizeObserver(drawTrend).observe($("history"));
  }
  boot().catch(() => {
    $("board").hidden = true;
    $("loading").hidden = false;
    $("loading").querySelector("span").textContent = "实测记录或相机照片未能完整加载，请检查数据。";
    $("retry").hidden = false;
    $("retry").onclick = () => location.reload();
  });
})();
