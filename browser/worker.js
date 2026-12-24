// Myna in a web worker: Python (Pyodide) runs the published myna-ocr package, onnxruntime-web runs its networks.
import {loadPyodide} from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
const PY = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/", ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
let py = null, booting = null, threads = 1;
const say = (type, o) => postMessage({type, ...o});

self.ortCreate = (b) => ort.InferenceSession.create(b, {executionProviders:["wasm"], enableMemPattern:false});
self.ortRun = async (s, names, types, data, shapes, want) => {
  const feed = {}; names.forEach((k, i) => feed[k] = new ort.Tensor(types[i], data[i], shapes[i]));
  const r = await s.run(feed, want);
  return want.map(k => ({data:r[k].data, dims:r[k].dims, type:r[k].type}));
};
self.nap = () => new Promise(r => setTimeout(r, 0));
self.pageDone = (json, jpeg, ms, total) => { const b = jpeg.slice(); postMessage({type:"page", page:JSON.parse(json), jpeg:b, ms, total}, [b.buffer]); };

async function sha256(b){ return [...new Uint8Array(await crypto.subtle.digest("SHA-256", b))].map(x => x.toString(16).padStart(2, "0")).join(""); }

async function download(man){
  const total = man.files.reduce((a, f) => a + f.size, 0); let got = 0, last = 0;
  const tick = (n) => { got += n; const t = performance.now(); if(t - last > 80 || got >= total){ last = t; say("progress", {part:Math.min(1, got / total)}); } };
  let store = null; try{ store = await caches.open(man.cache); for(const k of await caches.keys()) if(k.startsWith("myna-") && k !== man.cache) await caches.delete(k); }catch(e){}
  const out = {};
  const one = async (f) => {
    const url = new URL(f.url, self.location.href).href;
    if(f.keep && store){ const hit = await store.match(url); if(hit){ out[f.name] = new Uint8Array(await hit.arrayBuffer()); tick(f.size); return; } }
    for(let attempt = 0; ; attempt++){
      let n = 0;
      try{
        const r = await fetch(url); if(!r.ok) throw new Error("HTTP " + r.status);
        const buf = new Uint8Array(f.size), rd = r.body.getReader();
        for(;;){ const {done, value} = await rd.read(); if(done) break; if(n + value.length > f.size) throw new Error("unexpected size"); buf.set(value, n); n += value.length; tick(value.length); }
        if(n !== f.size || await sha256(buf) !== f.sha256) throw new Error("the file arrived damaged");
        if(f.keep){ out[f.name] = buf; if(store) try{ await store.put(url, new Response(buf.slice())); }catch(e){} }   // a full disk only means a new download next time
        return;
      }catch(e){ got -= n; if(attempt >= 2) throw new Error(`Could not download ${f.name} (${e.message}). Please check your connection and try again.`); await new Promise(r => setTimeout(r, 800 * (attempt + 1))); }
    }
  };
  const todo = [...man.files].sort((a, b) => b.size - a.size);
  await Promise.all(Array.from({length:6}, async () => { while(todo.length) await one(todo.shift()); }));
  return out;
}

async function boot(){
  const man = await (await fetch("manifest.json")).json();
  const files = await download(man);
  say("stage", {text:"Starting Myna"});
  ort.env.wasm.numThreads = threads; ort.env.wasm.wasmPaths = ORT;
  const p = await loadPyodide({indexURL:PY, stdout:() => {}, stderr:(m) => console.debug(m)});
  await p.loadPackage(["numpy", "opencv-python", "pillow"], {messageCallback:() => {}});
  p.FS.mkdir("/m");
  for(const f of man.files) if(f.keep){ const b = files[f.name]; if(f.name.endsWith(".whl")) p.unpackArchive(b.buffer, "wheel"); else p.FS.writeFile(f.name.endsWith(".py") ? "/home/pyodide/" + f.name : "/m/" + f.name, b); delete files[f.name]; }
  await p.runPythonAsync(await (await fetch("boot.py")).text());
  py = p;
}

self.onmessage = async (e) => {
  const m = e.data;
  if(m.type === "stop"){ if(py) py.globals.get("STOP").append(1); return; }
  try{
    if(m.type === "init") threads = m.threads;
    if(!booting) booting = boot();
    try{ await booting; }catch(err){ booting = null; throw err; }
    if(m.type === "init"){ say("ready", {threads}); return; }
    if(m.type === "read"){
      const path = "/tmp/in" + m.ext;
      py.FS.writeFile(path, new Uint8Array(m.bytes)); m.bytes = null;
      py.globals.set("PATH", path); py.globals.set("MAXP", m.max);
      await py.runPythonAsync("read(PATH, MAXP)");
      say("done", {});
    }
  }catch(err){
    const s = String(err && err.message || err), last = s.trim().split("\n").filter(x => /^\w[\w.]*(Error|Exception)?:/.test(x)).pop();
    console.error(s); say("error", {text:last || s.slice(0, 300), booted:!!py});
  }
};
