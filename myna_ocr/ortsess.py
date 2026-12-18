"""One place every ONNX Runtime session is made.

By default all sessions share one CPU arena registered with the ORT environment, which grows by exactly what is
requested instead of per-session arenas that each double; this keeps peak memory well down at equal speed.

MYNA_ORT_MEM picks the memory mode:
  shared   (default) one arena shared by every session
  default  ONNX Runtime's own per-session arenas
  noarena  no arena: the least memory, a few percent slower
"""
from __future__ import annotations

import os

import onnxruntime as ort

MODE = os.environ.get("MYNA_ORT_MEM", "shared")
SHRINK_MB = 8.0
# 2026-11-23 speed: a recognizer shipped as rec_fast*.onnx + rec_refine*.onnx (next to rec_topk*.onnx) runs its refinement
# pass only on lines whose fast reading has a frame below SPLIT_T (MYNA_REFINE_T; unset = the single-model rec_topk)
SPLIT_T = float(os.environ["MYNA_REFINE_T"]) if os.environ.get("MYNA_REFINE_T") else None
EXIT = os.environ.get("MYNA_EXIT", "1") == "1"   # early-exit L when the model dir has it   # a run whose inputs exceed this many MB gives its arena growth back afterwards

_registered = False


def options(threads: int) -> ort.SessionOptions:
    """SessionOptions for `threads` intra-op threads and one inter-op thread."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return so


def _deterministic(so: ort.SessionOptions) -> None:
    """Pin the run-to-run invariants explicitly (ONNX Runtime's CPU defaults today, stated so a future default cannot
    change them): nodes run one after another (no inter-op parallelism), and kernels that offer a deterministic
    variant use it.  Measured on 30 formula pages: byte-identical output to the unpinned sessions, same speed."""
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    if hasattr(so, "use_deterministic_compute"):
        so.use_deterministic_compute = True


def session(path: str, threads: int | ort.SessionOptions | None = None) -> ort.InferenceSession:
    """A CPU session for the model at `path`.  `threads`: an int (options built by options()), a ready
    SessionOptions, or None for ONNX Runtime's defaults."""
    global _registered
    if threads is None:
        so = ort.SessionOptions()
    elif isinstance(threads, ort.SessionOptions):
        so = threads
    else:
        so = options(int(threads))
    _deterministic(so)
    if MODE == "shared":
        if not _registered:
            mi = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
            try:
                ort.create_and_register_allocator(mi, ort.OrtArenaCfg(0, 1, -1, -1))   # grow by what is requested
            except Exception:   # noqa: BLE001  already registered in this process
                pass
            _registered = True
        try:   # options reused for a second session already carry the entry
            set_before = so.get_session_config_entry("session.use_env_allocators") == "1"
        except RuntimeError:
            set_before = False
        if not set_before:
            so.add_session_config_entry("session.use_env_allocators", "1")
    elif MODE == "noarena":
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
    base = os.path.basename(path)
    if base == "rec_topk.onnx" and os.environ.get("MYNA_SEL2", "0") == "1":   # 2026-11-25: L split a / b, selective second pass
        d = os.path.dirname(path)
        fa, fb, fe, fc, fm = (os.path.join(d, f) for f in ("rec_L_a.onnx", "rec_L_b.onnx", "pass_emb.npy", "sel2.json", "meta.json"))
        if all(os.path.exists(f) for f in (fa, fb, fe, fc, fm)):
            import json
            import numpy as np
            return _Sel2(_Shrinking(ort.InferenceSession(fa, so, providers=["CPUExecutionProvider"])),
                         _Shrinking(ort.InferenceSession(fb, so, providers=["CPUExecutionProvider"])),
                         np.load(fe).astype(np.float32), json.load(open(fc)), json.load(open(fm))["vocab"]["chars"])
    if EXIT and base == "rec_topk.onnx":   # 2026-11-25: early-exit L (rec_exit1 / rec_exit2 + exit_thresholds.json)
        d = os.path.dirname(path)
        p1, p2, th = (os.path.join(d, f) for f in ("rec_exit1.onnx", "rec_exit2.onnx", "exit_thresholds.json"))
        if os.path.exists(p1) and os.path.exists(p2) and os.path.exists(th):
            import json
            t = json.load(open(th))
            return _Exit(_Shrinking(ort.InferenceSession(p1, so, providers=["CPUExecutionProvider"])),
                         _Shrinking(ort.InferenceSession(p2, so, providers=["CPUExecutionProvider"])), t["sub"], t["ins"], t["del"])
    if SPLIT_T is not None and base.startswith("rec_topk"):
        fp = os.path.join(os.path.dirname(path), base.replace("rec_topk", "rec_fast", 1))
        rp = os.path.join(os.path.dirname(path), base.replace("rec_topk", "rec_refine", 1))
        if os.path.exists(fp) and os.path.exists(rp):
            return _Split(_Shrinking(ort.InferenceSession(fp, so, providers=["CPUExecutionProvider"])),
                          _Shrinking(ort.InferenceSession(rp, so, providers=["CPUExecutionProvider"])), SPLIT_T)
    from . import mtwg   # 2026-12-02: the three WordGraphs served by one multi-task model (wordgraph_mt.onnx)
    ts = mtwg.session(path, lambda p: _Shrinking(ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])),
                      key=(so.intra_op_num_threads, so.inter_op_num_threads))   # one shared session per thread setting
    if ts is not None:
        return ts
    src = path
    if not os.path.exists(path):   # 2026-12-01: stored as a frozen base model + low-rank adapter (onnxlora.py)
        from . import onnxlora
        if os.path.exists(onnxlora.lora_path(path)):
            src = onnxlora.build(onnxlora.lora_path(path))
    sess = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
    return _Shrinking(sess)


class _Shrinking:
    """A session whose unusually large runs (a big page's detector or WordGraph input) give their arena growth back
    afterwards (run option memory.enable_memory_arena_shrinkage), so one outlier page does not keep the process's
    memory up for the rest of the run; ordinary runs keep the arena as it is."""

    def __init__(self, sess):
        self._s = sess
        self._ro = ort.RunOptions()
        self._ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")

    def __getattr__(self, k):
        return getattr(self._s, k)

    def run(self, out, feed, run_options=None):
        if run_options is None and sum(getattr(v, "nbytes", 0) for v in feed.values()) > SHRINK_MB * 1e6:
            return self._s.run(out, feed, self._ro)
        return self._s.run(out, feed, run_options)


class _Split:
    """rec_topk's outputs from the fast model, with the refinement pass run only on uncertain lines (see SPLIT_T)."""
    REF = ("ids", "conf", "blank", "topv", "topi")

    def __init__(self, fast, refine, t):
        self.f, self.r, self.t = fast, refine, t

    def get_outputs(self):
        return [o for o in self.f.get_outputs() if o.name not in ("feats", "keep")]

    def run(self, out, feed, run_options=None):
        import numpy as np
        names = list(out) if out else [o.name for o in self.get_outputs()]
        need = list(dict.fromkeys(names + ["conf", "lengths", "feats", "keep"]))
        o = dict(zip(need, self.f.run(need, feed)))
        conf, L = o["conf"], o["lengths"]
        T = conf.shape[1]
        on = np.arange(T)[None] < np.minimum(L, T)[:, None]
        sel = np.flatnonzero(np.where(on, conf, 1.0).min(1) < self.t)
        if len(sel):
            want = [n for n in self.REF if n in names]
            r = dict(zip(want, self.r.run(want, {"feats": o["feats"][sel], "keep": o["keep"][sel]})))
            for n, v in r.items():
                o[n] = o[n].copy(); o[n][sel] = v
        return [o[n] for n in names]



class _Exit:
    """Early-exit L (2026-11-25): part 1 (local blocks + exit adapter + head) reads every line; a line whose reading passes
    the certificate (every decoded run's peak beats the next non-blank class by > sub and blank by > ins; every blank frame
    away from a run beats every class by > del) keeps it; the rest go through part 2 (the full L's global passes + head),
    trimmed to their own longest frame count.  Part 2's reading is the full model's."""
    REF = ("ids", "conf", "blank", "topv", "topi")

    def __init__(self, p1, p2, sub, ins, dele):
        self.p1, self.p2, self.t = p1, p2, (sub, ins, dele)
        self.stats = {"lines": 0, "exit": 0}

    def get_outputs(self):
        return [o for o in self.p1.get_outputs() if o.name not in ("feats", "keep")]

    def get_inputs(self):
        return self.p1.get_inputs()

    def run(self, out, feed, run_options=None):
        import numpy as np
        from .exitcert import certificate
        names = list(out) if out else [o.name for o in self.get_outputs()]
        need = list(dict.fromkeys(names + ["ids", "blank", "topv", "topi", "lengths", "feats", "keep"]))
        o = dict(zip(need, self.p1.run(need, feed)))
        L = o["lengths"]; B = len(L)
        sub, ins, dele = self.t
        go = []
        for b in range(B):
            n = int(min(L[b], o["ids"].shape[1]))
            c = certificate(o["ids"][b], o["blank"][b], o["topv"][b], o["topi"][b], n)
            if not (c[0] > sub and c[1] > ins and c[2] > dele):
                go.append(b)
        self.stats["lines"] += B; self.stats["exit"] += B - len(go)
        if go:
            sel = np.array(go)
            Tm = int(o["keep"][sel].sum(1).max())
            want = [n for n in self.REF if n in names or n in ("ids",)]
            r = dict(zip(want, self.p2.run(want, {"feats": np.ascontiguousarray(o["feats"][sel, :Tm]),
                                                  "keep": np.ascontiguousarray(o["keep"][sel, :Tm])})))
            for n, v in r.items():
                o[n] = o[n].copy()
                o[n][sel] = 0 if n == "ids" or n == "topi" else o[n][sel]
                o[n][sel, :v.shape[1]] = v
        return [o[n] for n in names]



class _Sel2:
    """L as rec_L_a (stem + local blocks) and rec_L_b (global blocks + head, also returning the frames after them).
    Pass 1 = b(a(x)) for every line.  Pass 2 = b(g1 + pass_emb) — the shipped L's tied refinement pass, so a line that takes
    it reads exactly as before — only for lines that need it: a Latin letter with a diacritic read or within reach
    (top-k log-prob >= log diac_p on some frame), or a failed certificate (exitcert); never for Greek / Cyrillic lines
    (pass 2 hurt them in the 11-25 gate)."""
    REF = ("ids", "conf", "blank", "topv", "topi")

    def __init__(self, a, b, pe, cfg, chars):
        import unicodedata, numpy as np
        self.a, self.b, self.pe, self.cfg = a, b, pe, cfg
        V = len(chars) + 1
        nm = lambda c: unicodedata.name(c, "") if len(c) == 1 else ""
        self.diac = np.zeros(V, bool); self.gc = np.zeros(V, bool); self.letter = np.zeros(V, bool)
        for k, c in enumerate(chars, 1):
            n = nm(c)
            self.letter[k] = len(c) == 1 and c.isalpha()
            self.diac[k] = self.letter[k] and "LATIN" in n and ord(c) > 127
            self.gc[k] = "GREEK" in n or "CYRILLIC" in n
        self.lp_diac = float(np.log(cfg.get("diac_p", 0.03)))
        self.stats = {"lines": 0, "pass2": 0}

    def get_outputs(self):
        class _O:
            def __init__(s, n): s.name = n
        return [_O(n) for n in ("ids", "conf", "lengths", "blank", "topv", "topi")]

    def get_inputs(self):
        return self.a.get_inputs()

    def run(self, out, feed, run_options=None):
        import numpy as np
        from .exitcert import certificate
        names = list(out) if out else [o.name for o in self.get_outputs()]
        feats, keep, lengths = self.a.run(["feats", "keep", "lengths"], feed)
        ids, conf, blank, topv, topi, g = self.b.run(["ids", "conf", "blank", "topv", "topi", "g"], {"feats": feats, "keep": keep})
        o = {"ids": ids, "conf": conf, "blank": blank, "topv": topv, "topi": topi, "lengths": lengths}
        c = self.cfg; go = []
        for k in range(len(lengths)):
            n = int(min(lengths[k], ids.shape[1]))
            em = ids[k, :n]; em = em[em > 0]
            lets = em[self.letter[em]] if len(em) else em
            if getattr(self, "force", False):                # 2026-11-26: forced full second pass (table cells)
                go.append(k); continue
            if len(lets) and self.gc[lets].mean() >= c.get("gc_share", 0.6):
                continue                                     # Greek / Cyrillic line: pass 1 only
            need = bool(len(em) and self.diac[em].any())
            if not need:
                tk, tv = topi[k, :n], topv[k, :n]
                need = bool((self.diac[tk] & (tv >= self.lp_diac)).any())
            if not need:
                s1, s2, s3 = certificate(ids[k], blank[k], topv[k], topi[k], n)
                need = not (s1 > c["sub"] and s2 > c["ins"] and s3 > c["del"])
            if need:
                go.append(k)
        self.stats["lines"] += len(lengths); self.stats["pass2"] += len(go)
        if go:
            sel = np.array(go)
            Tm = int(keep[sel].sum(1).max())
            r = dict(zip(self.REF, self.b.run(list(self.REF), {"feats": np.ascontiguousarray(g[sel, :Tm] + self.pe),
                                                              "keep": np.ascontiguousarray(keep[sel, :Tm])})))
            for nme, v in r.items():
                o[nme] = o[nme].copy()
                if nme in ("ids", "topi"):
                    o[nme][sel] = 0
                o[nme][sel, :v.shape[1]] = v
        return [o[nme] for nme in names]
