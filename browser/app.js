(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";
  const LABEL_COLOR = {text:"#3b82f6", heading:"#8b5cf6", title:"#8b5cf6", table:"#10b981", equation:"#f97316", list:"#06b6d4",
    caption:"#ec4899", page_furniture:"#94a3b8", figure:"#a16207", footnote:"#84cc16", form:"#6366f1", code:"#0ea5e9"};
  const STAGE = {load:["load","#a8a296"], layer:["text layer","#78736a"], orient:["orientation","#d99a1e"], ocr:["text lines","#3b82f6"],
    layout:["layout","#8b5cf6"], tables:["tables","#10b981"], math:["math","#f97316"], inline:["inline math","#fb923c"], side_gate:["sideways-text check","#a8a296"], side:["sideways text","#78736a"], marks:["strike and underline","#a8a296"]};
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const st = {reveal:false, src:null, sample:null, file:null, page:0, pages:1, res:null, out:"rendered", ov:"blocks", hidden:new Set(), busy:false, info:null, pin:null};

  const esc = (s) => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const fmt = (ms) => ms >= 1000 ? (ms/1000).toFixed(2)+" s" : Math.round(ms)+" ms";
  const el = (tag, attrs, kids) => { const e = document.createElement(tag); for(const k in (attrs||{})){ if(k === "text") e.textContent = attrs[k]; else if(k === "class") e.className = attrs[k]; else e.setAttribute(k, attrs[k]); } (kids||[]).forEach(c => e.appendChild(typeof c === "string" ? document.createTextNode(c) : c)); return e; };
  const sv = (tag, attrs) => { const e = document.createElementNS(NS, tag); for(const k in (attrs||{})){ if(k === "text") e.textContent = attrs[k]; else e.setAttribute(k, attrs[k]); } return e; };
  function toast(msg, err){ const t = $("toast"); t.textContent = msg; t.className = "toast" + (err ? " err" : ""); t.style.display = "block"; clearTimeout(t._h); t._h = setTimeout(() => t.style.display = "none", err ? 6000 : 2200); }
  let busyT = null;
  function setBusy(on, live){
    st.busy = on; $("busy1").classList.toggle("on", on); $("busy2").classList.toggle("on", on);
    clearInterval(busyT); const lab = $("busyTxt");
    if(on && live){ const t0 = performance.now(); lab.textContent = "Reading the page, 0.0 s";
      busyT = setInterval(() => lab.textContent = `Reading the page, ${((performance.now()-t0)/1000).toFixed(1)} s`, 100); }
    else lab.textContent = "Loading";
  }
  const tip = $("tip");
  function showTip(x, y, nodes){ tip.replaceChildren(...nodes); tip.style.display = "block";
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - w - 10)) + "px";
    tip.style.top = Math.max(8, Math.min(y + 14, innerHeight - h - 10)) + "px"; }
  const tipAt = (target, nodes) => { const r = target.getBoundingClientRect(); showTip(r.left + 40, r.top + r.height/2, nodes); };
  const hideTip = () => tip.style.display = "none";
  function hover(node, nodes){
    node.addEventListener("pointermove", e => showTip(e.clientX, e.clientY, nodes())); node.addEventListener("pointerleave", hideTip);
    node.addEventListener("focus", () => tipAt(node, nodes())); node.addEventListener("blur", hideTip);
  }


  const MAXP = 20, MAX_MB = 50;
  const doc = {name:"", pages:[], total:0, reading:false, stopped:false};
  // ---------------------------------------------------------------- theme (paper by default; dark when chosen)
  const isDark = () => document.documentElement.getAttribute("data-theme") === "dark";
  function syncThemeIcon(){ $("icSun").style.display = isDark() ? "block" : "none"; $("icMoon").style.display = isDark() ? "none" : "block";
    document.querySelector('meta[name="theme-color"]').setAttribute("content", isDark() ? "#151513" : "#fbfaf6"); }
  $("themeBtn").addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("myna-theme", next); } catch(e) {}
    syncThemeIcon();
  });


  // ---------------------------------------------------------------- can this browser run it?
  const canRun = typeof WebAssembly === "object" && !!WebAssembly.Suspending && typeof Worker === "function" && !!(window.crypto && crypto.subtle);
  if(!canRun) $("nosup").hidden = false;

  // ---------------------------------------------------------------- the worker that holds Myna
  let worker = null, ready = false, pending = null, restarts = 0;
  const status = (cls, text) => { $("sdot").className = "dot " + cls; $("stext").textContent = text; };
  function bar(label, part, note){
    const b = el("span"); b.style.width = Math.round(part * 100) + "%"; b.style.background = "var(--myna)";
    $("runbar").replaceChildren(el("div", {class:"big"}, [el("b", {text:label})]), el("div", {class:"stages"}, [el("div", {class:"stagebar", role:"progressbar", "aria-valuemin":"0", "aria-valuemax":"100", "aria-valuenow":String(Math.round(part*100))}, [b])]), el("div", {class:"meta", text:note || ""}));
  }
  function start(){
    if(worker) return;
    worker = new Worker("worker.js", {type:"module"});
    worker.onmessage = (e) => onWorker(e.data);
    worker.onerror = (e) => { e.preventDefault(); fail("Myna could not start: " + (e.message || "a file could not be loaded")); };
    status("warm", "Loading");
    const cores = navigator.hardwareConcurrency || 2;
    worker.postMessage({type:"init", threads: self.crossOriginIsolated ? Math.max(1, Math.min(4, cores >> 1)) : 1});
  }
  function fail(text){
    if(worker) worker.terminate(); worker = null;
    if(!ready && pending && restarts < 2){ restarts++; setTimeout(start, 1000); return; }   // a fresh worker; files that arrived are kept
    restarts = 0; ready = false; doc.reading = false; setBusy(false); status("", "Not loaded");
    const kids = [el("span", {class:"hint", text:text})];
    if(pending){ const b = el("button", {class:"btn", type:"button", text:"Try again"}); b.addEventListener("click", () => { setBusy(true); start(); }); kids.push(b); }   // the chosen file is kept
    $("runbar").replaceChildren(...kids); toast(text, true);
  }
  function onWorker(m){
    if(m.type === "progress"){ $("busyTxt").textContent = `Getting Myna, ${Math.floor(m.part * 100)}%`; bar(Math.floor(m.part * 100) + "%", m.part, "Getting Myna. The browser keeps the files, so this is quick next time."); }
    else if(m.type === "stage"){ bar("Starting", 1, "This takes a few seconds."); $("busyTxt").textContent = "Starting Myna"; }
    else if(m.type === "ready"){ ready = true; restarts = 0; status("ok", "Ready"); if(pending) send(); }
    else if(m.type === "page"){
      const k = doc.pages.length, p = m.page;
      doc.total = m.total;
      doc.pages.push({width:p.width, height:p.height, page_index:k, source:p.source, rotation:p.rotation, html:p.html || "", md:p.markdown || "",
        page_image_src:URL.createObjectURL(new Blob([m.jpeg], {type:"image/jpeg"})), ocr_ms:m.ms, remote:true, page_json:(delete p.markdown, p),
        blocks:p.blocks.map(b => ({reading_order:b.order, label:b.label, box:b.box.px, text:b.text}))});
      if(k === 0){ setBusy(false); show(0); } else { runbar(); pager(); }
    }
    else if(m.type === "done"){ doc.reading = false; setBusy(false); runbar(); pager(); if(!doc.pages.length) fail("No pages could be read from that file."); else if(pending) send(); }
    else if(m.type === "error"){
      if(!m.booted) return fail(m.text);
      doc.reading = false; setBusy(false);
      const t = /password/i.test(m.text) ? "This PDF is protected with a password." : /not a PDF or a readable image|Failed to load document/i.test(m.text) ? "Myna could not read this file. It may be damaged, or not really a PDF or image." : /memory/i.test(m.text) ? "This page needs more memory than the browser allows." : "Myna could not read this file. " + m.text;
      if(doc.pages.length) runbar(); else $("runbar").replaceChildren(el("span", {class:"hint", text:t}));
      toast(t, true); if(pending) send();
    }
  }
  function send(){
    const p = pending; pending = null;
    doc.pages.forEach(x => URL.revokeObjectURL(x.page_image_src));
    Object.assign(doc, {name:p.name, pages:[], total:0, reading:true, stopped:false}); st.res = null;
    $("pager").hidden = true; $("runbar").replaceChildren(el("span", {class:"hint", text:`Reading ${p.name}`})); setBusy(true, true);
    worker.postMessage({type:"read", bytes:p.bytes, ext:p.ext, max:MAXP}, [p.bytes]);
  }
  async function useBytes(name, bytes){
    if(!canRun){ $("nosup").scrollIntoView({block:"center"}); return; }
    pending = {name, bytes, ext:(/\.(pdf|png|jpe?g|webp|tiff?)$/i.exec(name) || [".pdf"])[0].toLowerCase()};
    $("runbar").scrollIntoView({behavior: reduceMotion ? "auto" : "smooth", block:"start"});
    if(ready){ if(doc.reading) stop(); else send(); } else { setBusy(true); start(); }
  }
  function stop(){ doc.stopped = true; if(worker) worker.postMessage({type:"stop"}); }

  // ---------------------------------------------------------------- showing a page
  function pager(){
    $("pager").hidden = false; $("pgtxt").textContent = `${st.page+1} / ${doc.pages.length}` + (doc.total > doc.pages.length ? ` of ${doc.total}` : "");
    $("prev").disabled = st.page <= 0; $("next").disabled = st.page >= doc.pages.length - 1;
  }
  function runbar(){
    const r = st.res; if(!r) return;
    const n = Math.min(doc.total, MAXP), src = r.source === "text" ? "Read from the PDF's text layer" : r.source === "hybrid" ? "Text layer plus OCR" : "Read by OCR";
    let meta = `${src}. ${r.blocks.length} blocks.`; if(r.rotation) meta += ` Turned ${r.rotation}° before reading.`;
    const kids = [el("div", {class:"big"}, [el("b", {text:fmt(r.ocr_ms)}), el("span", {text:"on your computer"})]), el("div", {class:"stages meta", text:meta})];
    if(doc.reading && n > 1){ const s = el("button", {class:"textbtn", type:"button", text:"Stop"}); s.addEventListener("click", () => { s.textContent = "Stopping"; stop(); }); kids.push(el("div", {class:"meta", text:`Reading page ${Math.min(n, doc.pages.length + 1)} of ${n}`}), s); }
    else if(doc.total > doc.pages.length) kids.push(el("div", {class:"meta", text: doc.stopped ? `Stopped after ${doc.pages.length} of ${doc.total} pages.` : `The first ${doc.pages.length} of ${doc.total} pages.`}));
    $("runbar").replaceChildren(...kids);
  }
  function show(k){
    const r = doc.pages[k]; if(!r) return;
    st.res = r; st.page = k; st.hidden = new Set(); st.pin = null;
    runbar(); pager();
    $("pageEmpty").hidden = true; $("stage").hidden = false; $("pimg").src = r.page_image_src;
    sizeStage(); st.reveal = true; drawOverlay(); st.reveal = false; drawLegend();
    $("outEmpty").hidden = true; renderOutputs(); $("out").scrollTop = 0;
  }
  $("prev").addEventListener("click", () => show(st.page - 1)); $("next").addEventListener("click", () => show(st.page + 1));
  document.addEventListener("keydown", (e) => { if(e.target.closest("input,textarea")) return; if(e.key === "ArrowLeft") show(st.page - 1); if(e.key === "ArrowRight") show(st.page + 1); });
  function sizeStage(){
    const r = st.res; if(!r) return;
    const v = $("viewer"), availW = v.clientWidth - 36, availH = v.clientHeight - 36;
    let w = availW;
    if(getComputedStyle(v).height !== "auto" && availH > 300) w = Math.min(availW, Math.max(availH * r.width / r.height, Math.min(availW, 560)));
    $("stage").style.width = Math.max(240, w) + "px";
  }
  addEventListener("resize", () => { sizeStage(); });

  document.querySelectorAll("[data-ov]").forEach(b => b.addEventListener("click", () => {
    st.ov = b.dataset.ov; document.querySelectorAll("[data-ov]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); drawOverlay();
  }));
  function blockTip(b){
    const txt = b.text.length > 280 ? b.text.slice(0, 280) + "…" : b.text;
    const body = el("div", {class:"tt", text:txt || "(no text)"});
    const m = /^\$\$([\s\S]+)\$\$$/.exec(b.text.trim());
    if(b.label === "equation" && m && window.katex){ try{ body.textContent = ""; katex.render(m[1], body, {throwOnError:false, displayMode:true, strict:"ignore"}); body.style.color = "#fff"; }catch(e){ body.textContent = txt; } }
    return [el("div", {class:"tl", text:`${b.reading_order+1}. ${b.label.replace("_", " ")}`}), body];
  }
  function drawOverlay(){
    const r = st.res; if(!r) return;
    const svg = $("ov"); svg.setAttribute("viewBox", `0 0 ${r.width} ${r.height}`); svg.replaceChildren();
    if(st.ov === "none") return;
    const sc = r.width / 1000;
    r.blocks.forEach((b) => {
      if(st.hidden.has(b.label)) return;
      const c = LABEL_COLOR[b.label] || "#94a3b8", pad = 4*sc;   // drawn just outside the ink so strokes never cross glyphs (JSON boxes unchanged)
      const x0 = Math.max(0, b.box[0]-pad), y0 = Math.max(0, b.box[1]-pad), x1 = Math.min(r.width, b.box[2]+pad), y1 = Math.min(r.height, b.box[3]+pad);
      const rc = sv("rect", {x:x0, y:y0, width:Math.max(1,x1-x0), height:Math.max(1,y1-y0), class:"blk", fill:c, stroke:c, "data-i":b.reading_order});
      if(st.ov === "order") rc.style.fillOpacity = .03;
      if(st.reveal && !reduceMotion){ rc.style.opacity = 0; rc.style.transition = `opacity .35s ease ${Math.min(1.2, b.reading_order * 0.035)}s`; requestAnimationFrame(() => requestAnimationFrame(() => rc.style.opacity = 1)); }
      rc.addEventListener("pointermove", (e) => { showTip(e.clientX, e.clientY, blockTip(b)); linkHL(b.reading_order, true, false); });
      rc.addEventListener("pointerleave", () => { hideTip(); if(st.pin !== b.reading_order) linkHL(b.reading_order, false); });
      rc.addEventListener("click", () => { if(st.pin != null) linkHL(st.pin, false); st.pin = b.reading_order; selectOut("structure"); linkHL(b.reading_order, true, true); });
      svg.appendChild(rc);
    });
    if(st.ov === "order"){
      const vis = r.blocks.filter(b => !st.hidden.has(b.label));
      const pts = vis.map(b => [(b.box[0]+b.box[2])/2, (b.box[1]+b.box[3])/2]);
      svg.appendChild(sv("polyline", {points:pts.map(p => p.join(",")).join(" "), class:"path"}));
      vis.forEach((b,i) => { const p = pts[i];
        svg.appendChild(sv("circle", {cx:p[0], cy:p[1], r:13*sc, class:"ordc"}));
        const t = sv("text", {x:p[0], y:p[1], class:"ordt", text:String(b.reading_order+1)}); t.style.fontSize = (12*sc)+"px"; svg.appendChild(t);
      });
    }
  }
  function drawLegend(){
    const r = st.res, lg = $("legend"); lg.replaceChildren(); if(!r) return;
    const counts = {}; r.blocks.forEach(b => counts[b.label] = (counts[b.label]||0) + 1);
    Object.keys(counts).forEach(l => {
      const i = el("i"); i.style.background = LABEL_COLOR[l] || "#94a3b8";
      const b = el("button", {type:"button", "aria-pressed":"true", title:"Show or hide " + l.replace("_"," ")}, [i, `${l.replace("_"," ")} ${counts[l]}`]);
      b.addEventListener("click", () => { st.hidden.has(l) ? st.hidden.delete(l) : st.hidden.add(l); b.setAttribute("aria-pressed", String(!st.hidden.has(l))); drawOverlay(); });
      lg.appendChild(b);
    });
    lg.appendChild(el("span", {class:"lc", text:"Hover a box to read it; click it to find it in Structure."}));
  }
  function linkHL(i, on, scroll){
    document.querySelectorAll(`#ov .blk[data-i="${i}"]`).forEach(x => x.classList.toggle("hl", on));
    const c = document.querySelector(`.bcard[data-i="${i}"]`);
    if(c){ c.classList.toggle("hl", on);
      if(on && scroll){ const o = $("out"); o.scrollTo({top: Math.max(0, c.offsetTop - (o.clientHeight - c.offsetHeight) / 2), behavior: reduceMotion ? "auto" : "smooth"}); } }   // scroll the panel only, never the window
  }

  // ---------------------------------------------------------------- outputs
  function selectOut(o){
    st.out = o;
    document.querySelectorAll("#outtabs button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.o === o)));
    if(st.res) ["rendered","structure","md","raw","json"].forEach(k => $("o-"+k).hidden = (k !== o));
  }
  document.querySelectorAll("#outtabs button").forEach(b => b.addEventListener("click", () => selectOut(b.dataset.o)));
  function jsonHTML(obj){
    return esc(JSON.stringify(obj, null, 2)).replace(/(&quot;(?:[^&]|&(?!quot;))*?&quot;)(\s*:)?|(-?\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)|\b(true|false|null)\b/g,
      (m, str, colon, num, lit) => str ? (colon ? `<span class="jk">${str}</span>${colon}` : `<span class="js">${str}</span>`) : `<span class="jn">${num || lit}</span>`);
  }
  function renderOutputs(){
    const r = st.res; if(!r) return;
    const rd = $("o-rendered");
    rd.innerHTML = window.DOMPurify ? DOMPurify.sanitize(r.html, {USE_PROFILES:{html:true}}) : esc(r.html);
    if(window.renderMathInElement){ try{ renderMathInElement(rd, {delimiters:[{left:"$$",right:"$$",display:true},{left:"$",right:"$",display:false}], throwOnError:false, strict:"ignore"}); }catch(e){} }
    const S = $("o-structure"); S.replaceChildren();
    r.blocks.forEach(b => {
      const i = el("i"); i.style.background = LABEL_COLOR[b.label] || "#94a3b8";
      const card = el("div", {class:"bcard", "data-i":b.reading_order}, [
        el("span", {class:"n", text:String(b.reading_order+1)}),
        el("div", {}, [el("span", {class:"lab"}, [i, b.label.replace("_"," ")]), el("div", {class:"tx" + (b.text ? "" : " empty"), text:b.text || "(no text)"})])
      ]);
      card.addEventListener("pointerenter", () => linkHL(b.reading_order, true, false));
      card.addEventListener("pointerleave", () => { if(st.pin !== b.reading_order) linkHL(b.reading_order, false); });
      S.appendChild(card);
    });
    $("o-raw").textContent = r.html;
    $("o-md").textContent = r.md; const j = r.page_json;
    $("o-json").innerHTML = jsonHTML(j);
    selectOut(st.out);
  }

  // ---------------------------------------------------------------- copy and download
  const FMT = {rendered:["html","text/html"], structure:["json","application/json"], md:["md","text/markdown"], raw:["html","text/html"], json:["json","application/json"]};
  $("copy").addEventListener("click", async () => {
    const r = st.res; if(!r) return;
    const txt = st.out === "json" ? JSON.stringify(r.page_json, null, 2) : st.out === "raw" ? r.html : st.out === "md" ? r.md : st.out === "structure" ? r.blocks.map(b => `${b.reading_order+1}. [${b.label}] ${b.text}`).join("\n") : $("o-rendered").innerText;
    try{ await navigator.clipboard.writeText(txt); toast("Copied this page"); }catch(e){ toast("Copy failed: " + e.message, true); }
  });
  $("dl").addEventListener("click", () => {
    if(!st.res) return;
    const [ext, mime] = FMT[st.out], P = doc.pages, stem = doc.name.replace(/\.[^.]+$/, "") || "myna";
    const body = ext === "json" ? JSON.stringify({file:doc.name, pages:P.map(p => p.page_json)}, null, 2) : ext === "md" ? P.map(p => p.md.trim()).join("\n\n") + "\n"
      : `<!doctype html>\n<meta charset="utf-8">\n<title>${esc(doc.name)}</title>\n` + P.map(p => p.html).join("\n<hr>\n") + "\n";
    const a = el("a", {href:URL.createObjectURL(new Blob([body], {type:mime + ";charset=utf-8"})), download:`${stem}.${ext}`});
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  });

  // ---------------------------------------------------------------- choosing a file
  function useFile(f){
    if(f.size > MAX_MB * 1048576){ toast(`That file is ${(f.size/1048576).toFixed(0)} MB; the limit is ${MAX_MB} MB.`, true); return; }
    if(!/\.(pdf|png|jpe?g|webp|tiff?)$/i.test(f.name)){ toast("Please choose a PDF or an image (PNG, JPEG, WebP, TIFF).", true); return; }
    mark(null); f.arrayBuffer().then(b => useBytes(f.name, b), () => toast("The browser could not open that file.", true));
  }
  function mark(id){ document.querySelectorAll(".sample").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.id === id))); }
  (async () => {
    try{
      const list = await (await fetch("../samples/samples.json")).json();
      list.forEach((s) => {
        const b = el("button", {class:"sample", type:"button", "aria-pressed":"false", "data-id":s.id}, [
          el("div", {class:"frame"}, [el("img", {src:`../samples/thumbs/${encodeURIComponent(s.id)}.jpg`, alt:"", width:"420", height:"315"})]),
          el("div", {class:"fc"}, [el("b", {text:s.title}), el("small", {text:`${s.description}. ${s.file.split(".").pop().toUpperCase()}`})])]);
        b.addEventListener("click", async () => { mark(s.id); try{ useBytes(s.file, await (await fetch("../samples/" + encodeURIComponent(s.file))).arrayBuffer()); }catch(e){ toast("Could not load the sample.", true); } });
        $("picker").appendChild(b);
      });
    }catch(e){}
  })();
  const fin = $("file");
  $("drop").addEventListener("click", (e) => { if(e.target !== fin) fin.click(); });
  $("drop").addEventListener("keydown", (e) => { if(e.key === "Enter" || e.key === " "){ e.preventDefault(); fin.click(); } });
  $("uploadBtn").addEventListener("click", () => fin.click());
  fin.addEventListener("change", () => { if(fin.files[0]) useFile(fin.files[0]); fin.value = ""; });
  let dragDepth = 0;
  const hasFiles = (e) => [...(e.dataTransfer && e.dataTransfer.types || [])].includes("Files");
  addEventListener("dragenter", (e) => { if(hasFiles(e)){ dragDepth++; $("dropmask").classList.add("on"); } });
  addEventListener("dragleave", (e) => { if(hasFiles(e)){ dragDepth = Math.max(0, dragDepth - 1); if(!dragDepth) $("dropmask").classList.remove("on"); } });
  addEventListener("dragover", (e) => e.preventDefault());
  addEventListener("drop", (e) => { e.preventDefault(); dragDepth = 0; $("dropmask").classList.remove("on"); const f = e.dataTransfer && e.dataTransfer.files[0]; if(f) useFile(f); });


  status("", canRun ? "Not loaded yet" : "Not supported here");
})();
