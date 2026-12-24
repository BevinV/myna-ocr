"""onnxruntime's Python calls as Myna uses them, served by onnxruntime-web (Pyodide, needs JSPI for run_sync)."""
import time
import js, numpy as np
from pyodide.ffi import run_sync, to_js
_T = {"float32": "float32", "int64": "int64", "int32": "int32", "bool": "bool", "uint8": "uint8", "float16": "float16", "float64": "float64"}
STAT = {}
class ExecutionMode: ORT_SEQUENTIAL = 0; ORT_PARALLEL = 1
class OrtAllocatorType: ORT_ARENA_ALLOCATOR = 0
class OrtMemType: DEFAULT = 0
def OrtMemoryInfo(*a): return None
def OrtArenaCfg(*a): return None
def create_and_register_allocator(*a): return None
class SessionOptions:
    def __init__(self): self.intra_op_num_threads = 1; self.inter_op_num_threads = 1; self._c = {}
    def add_session_config_entry(self, k, v): self._c[k] = v
    def get_session_config_entry(self, k):
        if k not in self._c: raise RuntimeError(k)
        return self._c[k]
class RunOptions:
    def add_run_config_entry(self, k, v): pass
class _IO:
    def __init__(self, m): self.name = m.name; self.type = getattr(m, "type", None); s = getattr(m, "shape", None); self.shape = list(s) if s is not None else []
class InferenceSession:
    def __init__(self, src, so=None, providers=None):
        self.name = src.split("/")[-1] if isinstance(src, str) else "bytes"
        t = time.perf_counter(); b = open(src, "rb").read() if isinstance(src, str) else bytes(src)
        self.s = run_sync(js.ortCreate(to_js(b)))
        self._in = [_IO(m) for m in self.s.inputMetadata]; self._out = [_IO(m) for m in self.s.outputMetadata]
        STAT.setdefault("load", [0, 0.0]); STAT["load"][0] += 1; STAT["load"][1] += time.perf_counter() - t
    def get_inputs(self): return self._in
    def get_outputs(self): return self._out
    def run(self, out, feed, ro=None):
        t = time.perf_counter()
        n, ty, d, sh = [], [], [], []
        for k, v in feed.items():
            v = np.ascontiguousarray(v); n.append(k); ty.append(_T[v.dtype.name]); sh.append(list(v.shape))
            v = v.reshape(-1); d.append(to_js(v.astype(np.uint8) if v.dtype == bool else v))
        want = list(out) if out else [o.name for o in self._out]
        r = run_sync(js.ortRun(self.s, to_js(n), to_js(ty), to_js(d), to_js(sh), to_js(want)))
        res = []
        for x in r:
            a = np.asarray(x.data.to_py()); a = a.astype(bool) if x.type == "bool" else a
            res.append(a.reshape(tuple(x.dims)))
        s = STAT.setdefault(self.name, [0, 0.0]); s[0] += 1; s[1] += time.perf_counter() - t
        return res
