"""The read-only part of marisa_trie that Myna uses, built from the sorted front-coded lists beside the tries."""
import bisect, numpy as np
_W = {}
def _words(base):
    if base not in _W:
        z = np.load(base + ".words.fc16.npz"); d = z["fc"].tobytes(); n = int(z["nw"]); B = int(z["B"]); p = 0; prev = b""; o = []
        def vi(p):
            v = s = 0
            while True:
                b = d[p]; p += 1; v |= (b & 127) << s; s += 7
                if b < 128: return v, p
        for i in range(n):
            l, p = vi(p); m, p = vi(p); prev = prev[:l] + d[p:p + m]; p += m; o.append(prev.decode())
        _W[base] = o
    return _W[base]
class Trie:
    def __init__(self, words=()): self._w = sorted(words); self._s = set(self._w); self._f = None
    def mmap(self, path): self._w = self._s = None; self._f = path[:-7]; return self
    def _load(self):
        b = self._f
        if ".common" in b:
            base = b.rsplit(".common", 1)[0]; fl = np.load(b + ".flags.npy"); self._w = [w for w, f in zip(_words(base), fl.tolist()) if f]
        else: self._w = _words(b)
        self._s = frozenset(self._w)
    def __contains__(self, w):
        if self._s is None: self._load()
        return w in self._s
    def has_keys_with_prefix(self, p):
        if self._s is None: self._load()
        i = bisect.bisect_left(self._w, p); return i < len(self._w) and self._w[i].startswith(p)
    def __iter__(self):
        if self._s is None: self._load()
        return iter(self._w)
    def __len__(self):
        if self._s is None: self._load()
        return len(self._w)
