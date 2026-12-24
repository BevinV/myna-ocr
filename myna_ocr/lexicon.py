"""Lexicon rescoring: many misread words are 1-2 letter misreads ('govemments', 'stabitity', 'weelly') of a common word.

A line whose greedy reading has an out-of-vocabulary word (Latin letters, >= 3 long, not an acronym or a mixed-case id)
is read again by rec_topk.onnx (same net: blank + the K best classes per frame).  For each such word, over the frames
between its neighbours' emissions:
  orig  = CTC log-likelihood of the greedy word (forward algorithm; a class outside a frame's top K gets a floor),
  cand  = CTC prefix beam search restricted to letters in each frame's top K and to prefixes of lexicon words (case
          comes from the image: either case of a letter may extend a prefix, the lowercase word must be in the list).
The best complete lexicon word replaces the reading when it differs, is within edit distance MAX_ED, and
cand >= orig - MARGIN (the model itself finds it nearly as likely).  The W recognizer gets the same rescoring over
Brahmic / Armenian / Georgian / Ethiopic / Hebrew words (script "w").

Word lists, beside the models: lexicon_L.txt (one word per line, most frequent first; tools/build_lexicon.py), an
optional lexicon_LX.txt of Cyrillic / Greek words, and lexicon_W.txt.  A slim model folder ships the prebuilt files
write_prebuilt() makes instead of the text lists: marisa tries, a front-coded byte-sorted list and the common-word flags.

native/liblexbeam.so (native/build.sh) runs the forward pass and the search in C with identical results; without it,
or with MYNA_NO_NATIVE=1 (or MYNA_LEX_NATIVE=0), the Python code below does.  MYNA_LEX=0 / MYNA_LEXW=0
(route.py) turn the rescoring off."""
from __future__ import annotations

import ctypes
import math
import os
import unicodedata

import marisa_trie
import numpy as np

from .labels import to_visual

MARGIN = 4.0       # a lexicon word must score at least the reading's log-likelihood minus this
BEAM = 12          # beams kept per frame in the prefix search
MAX_ED = 2         # a lexicon word replaces a reading within this edit distance only
RANK = 150000      # Latin candidates come from the RANK most frequent words (and every Cyrillic / Greek word)
CONF = 0.9         # a word all of whose letters were read at least this sure is kept
PRUNE = -9.0       # letters below this log-probability at a frame never extend a prefix
CODE = set("._/\\@#(<[{=0123456789")   # a word joined to these is code / an id: never touched
NEG = -1e9
FC_BLOCK = 16      # words per block of the front-coded list

_lib = None
_lib_tried = False


def _native_off() -> bool:
    return os.environ.get("MYNA_NO_NATIVE", "0") not in ("", "0") or os.environ.get("MYNA_LEX_NATIVE", "1") == "0"


def _native_lib():
    """native/liblexbeam.so, or None when it is absent, cannot be loaded, or native code is turned off."""
    global _lib, _lib_tried
    if not _lib_tried:
        _lib_tried = True
        f = os.path.join(os.path.dirname(__file__), "native", "liblexbeam.so")
        if not _native_off() and os.path.exists(f):
            try:
                lib = ctypes.CDLL(f)
                P = np.ctypeslib.ndpointer
                lib.lex_forward.restype = ctypes.c_double
                lib.lex_forward.argtypes = [P(np.float64), P(np.float64), P(np.int32), ctypes.c_int, ctypes.c_int,
                                            P(np.int32), ctypes.c_int]
                lib.lex_search.restype = ctypes.c_int
                lib.lex_search.argtypes = [P(np.float64), P(np.float64), P(np.int32), ctypes.c_int, ctypes.c_int,
                                           P(np.uint8), ctypes.c_double, ctypes.c_int, P(np.uint8), P(np.int32),
                                           P(np.uint8), P(np.int32), ctypes.c_long, ctypes.c_void_p, P(np.int32),
                                           ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.c_void_p,
                                           ctypes.c_long, ctypes.c_int, ctypes.c_int]
            except (OSError, AttributeError):   # unloadable (wrong platform, missing libm) or an older build
                lib = None
            _lib = lib
    return _lib


def _lse(a, b):
    if a < b:
        a, b = b, a
    return a if b - a < -30 else a + math.log1p(math.exp(b - a))


def _ed(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        q = [i]
        for j, cb in enumerate(b, 1):
            q.append(min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = q
    return p[-1]


# Set once a Latin lexicon with Cyrillic / Greek words is loaded: from then on Cyrillic and Greek letters are word
# letters too (for every Latin lexicon and for _words' default, which route.py's garbage recheck uses).
_cyrillic_greek = False


def _latin_letter(c):
    """Letters the L recognizer reads: Latin, and Cyrillic / Greek once a lexicon with such words is loaded."""
    return c == "'" or (c.isalpha() and (ord(c) < 0x250 or (_cyrillic_greek and 0x370 <= ord(c) <= 0x52F)))


_WBLOCKS = ((0x0900, 0x0DFF), (0x0530, 0x058F), (0x10A0, 0x10FF), (0x1200, 0x137F), (0x0590, 0x05FF))   # Brahmic, Armn, Geor, Ethi, Hebr


def _w_letter(c):
    o = ord(c)
    return c in "‌‍" or (any(lo <= o <= hi for lo, hi in _WBLOCKS) and unicodedata.category(c)[0] in "LM")


def _read_list(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [w for w in f.read().split("\n") if w]


def _lists(path: str, latin: bool) -> tuple[str, str, bool]:
    """-> (base of the prebuilt files, the Cyrillic / Greek list's path, whether it is used)."""
    lx = path.replace("lexicon_L.txt", "lexicon_LX.txt")
    if os.path.exists(path):
        use_lx = latin and lx != path and os.path.exists(lx)
    else:   # slim model folder: only the prebuilt files ship
        use_lx = latin and os.path.exists(path[:-4] + ".lx.marisa")
    return path[:-4] + (".lx" if use_lx else ""), lx, use_lx


def _sorted_blob(words: list[str], extra: list[str], latin: bool):
    """Byte-sorted UTF-8 list of words + extra -> (blob uint8, int32 offsets [n + 1], per word 'a candidate' flags:
    among the RANK common words or in extra; None for script "w", where every word is)."""
    allw = sorted(words + extra)
    enc = [w.encode("utf-8") for w in allw]
    off = np.zeros(len(enc) + 1, np.int32)
    off[1:] = np.cumsum([len(e) for e in enc])
    blob = np.frombuffer(b"".join(enc) or b"\0", np.uint8)
    flags = None
    if latin:
        common = set(words[:RANK]) | set(extra)
        flags = np.fromiter((w in common for w in allw), np.uint8, len(allw))
    return blob, off, flags


def _front_code(wb, wo, B: int):
    """Front-coded copy of a byte-sorted word list (blob wb, int32 offsets wo): blocks of B words, entry = varint lcp with
    the previous word (0 at a block head), varint suffix length, suffix.  -> (fc uint8, block offsets int32)."""
    def vb(v):
        o = bytearray()
        while True:
            b = v & 127
            v >>= 7
            o.append(b | (128 if v else 0))
            if not v:
                return bytes(o)
    raw = bytes(np.asarray(wb))
    off = np.asarray(wo).tolist()
    out, boff, prev = bytearray(), [], b""
    for i in range(len(off) - 1):
        w = raw[off[i]:off[i + 1]]
        l = 0
        if i % B == 0:
            boff.append(len(out))
        else:
            m = min(len(prev), len(w))
            while l < m and prev[l] == w[l]:
                l += 1
        out += vb(l) + vb(len(w) - l) + w[l:]
        prev = w
    boff.append(len(out))
    return np.frombuffer(bytes(out) or b"\0", np.uint8), np.array(boff, np.int32)


def write_prebuilt(path: str, script: str = "latin") -> None:
    """Write, beside the text list `path` (lexicon_L.txt with lexicon_LX.txt merged in when it is there, or
    lexicon_W.txt with script "w"), the files a slim model folder ships in place of the text lists: the marisa
    tries, the front-coded byte-sorted list for native/liblexbeam.so and, for Latin, the common-word flags."""
    latin = script == "latin"
    base, lx, use_lx = _lists(path, latin)
    words = _read_list(path)
    extra = _read_list(lx) if use_lx else []
    marisa_trie.Trie(words + extra).save(base + ".marisa")
    if latin:
        marisa_trie.Trie(words[:RANK] + extra).save(base + f".common{RANK}.marisa")
    blob, off, flags = _sorted_blob(words, extra, latin)
    if flags is not None:
        np.save(base + f".common{RANK}.flags.npy", flags)
    fc, boff = _front_code(blob, off, FC_BLOCK)
    np.savez(base + ".words.fc16.npz", fc=fc, boff=boff, B=np.int32(FC_BLOCK), nw=np.int64(len(off) - 1))


class Lexicon:
    def __init__(self, path: str, chars: list[str], script: str = "latin"):
        """path: the word list (or where it would be, beside its prebuilt files).  script "latin": Latin words,
        lowercased, case rules; "w": Brahmic / Armenian / Georgian / Ethiopic / Hebrew words in the W recognizer's
        visual order (lexicon_W.txt holds visual-order words; every word is a candidate)."""
        global _cyrillic_greek
        self.latin = script == "latin"
        self.isletter = _latin_letter if self.latin else _w_letter
        base, lx, use_lx = _lists(path, self.latin)
        newest = max([os.path.getmtime(f) for f in [path] + ([lx] if use_lx else []) if os.path.exists(f)] or [0.0])
        tries = [base + ".marisa"] + ([base + f".common{RANK}.marisa"] if self.latin else [])
        prebuilt = all(os.path.exists(f) and os.path.getmtime(f) >= newest for f in tries)
        if use_lx:
            _cyrillic_greek = True
        # membership / prefix tests: marisa tries, memory-mapped when prebuilt, else built from the text lists
        if prebuilt:
            words = extra = None
            self.set = marisa_trie.Trie().mmap(tries[0])
            self.common = marisa_trie.Trie().mmap(tries[1]) if self.latin else self.set
        else:
            words = _read_list(path)
            extra = _read_list(lx) if use_lx else []   # Cyrillic / Greek: all candidates
            self.set = marisa_trie.Trie(words + extra)
            self.common = marisa_trie.Trie(words[:RANK] + extra) if self.latin else self.set
        self.chars = chars                      # class c (1-based) -> chars[c - 1]
        self.cls = {c: i + 1 for i, c in enumerate(chars) if len(c) == 1}
        self.letter = np.zeros(len(chars) + 1, bool)
        for i, c in enumerate(chars):
            self.letter[i + 1] = len(c) == 1 and self.isletter(c)
        self.stats = {"lines": 0, "words": 0, "fixed": 0}
        self._low = {i + 1: (c.lower().replace("’", "'") if self.latin else c) for i, c in enumerate(chars)}
        self._native = _native_lib()
        if self._native is not None and not self._native_lists(path, base, lx, use_lx, prebuilt, words, extra):
            self._native = None

    def _native_lists(self, path, base, lx, use_lx, prebuilt, words, extra) -> bool:
        """The word list for native/liblexbeam.so: the prebuilt front-coded list (memory-mapped flags), else a
        byte-sorted blob built from the text lists.  False when neither is there (the Python search serves)."""
        fcf = base + ".words.fc16.npz"
        ff = base + f".common{RANK}.flags.npy" if self.latin else None
        if prebuilt and os.path.exists(fcf) and (ff is None or os.path.exists(ff)):
            z = np.load(fcf)
            self._fc, self._fcb, self._fcB, self._nw = z["fc"], z["boff"], int(z["B"]), int(z["nw"])
            self._wb, self._wo = np.zeros(1, np.uint8), np.zeros(2, np.int32)
            self._cf = np.load(ff, mmap_mode="r") if ff else None
        else:
            if words is None:   # tries prebuilt, text lists not read yet
                if not os.path.exists(path):
                    return False
                words = _read_list(path)
                extra = _read_list(lx) if use_lx else []
            self._wb, self._wo, self._cf = _sorted_blob(words, extra, self.latin)
            self._fc, self._fcb, self._fcB, self._nw = None, None, FC_BLOCK, len(self._wo) - 1
        lows = [b""] + [self._low[i + 1].encode("utf-8") for i in range(len(self.chars))]
        self._lowo = np.zeros(len(lows) + 1, np.int32)
        self._lowo[1:] = np.cumsum([len(x) for x in lows])
        self._lowb = np.frombuffer(b"".join(lows) or b"\0", np.uint8)
        self._letter8 = self.letter.astype(np.uint8)
        return True

    def _native_scores(self, blank, topv, topi, a, b, labels):
        """(forward log-likelihood of labels, best lexicon word or None and its logp) over frames a..b-1, in C."""
        lib = self._native
        lb = np.ascontiguousarray(blank[a:b], np.float64)
        tv = np.ascontiguousarray(topv[a:b], np.float64)
        ti = np.ascontiguousarray(topi[a:b], np.int32)
        T, K = tv.shape
        lab = np.asarray(labels, np.int32)
        orig = lib.lex_forward(lb, tv, ti, T, K, lab, len(lab))
        out = np.zeros(64, np.int32)
        lp = ctypes.c_double()
        cf = None if self._cf is None else self._cf.ctypes.data
        if self._fc is not None:
            fc, fcb, fnb = self._fc.ctypes.data, self._fcb.ctypes.data, len(self._fcb) - 1
        else:
            fc, fcb, fnb = None, None, 0
        n = lib.lex_search(lb, tv, ti, T, K, self._letter8, float(PRUNE), BEAM, self._lowb, self._lowo,
                           self._wb, self._wo, self._nw, cf, out, ctypes.byref(lp), fc, fcb, fnb, self._fcB,
                           len(self._letter8))
        best = [("".join(self.chars[c - 1] for c in out[:n].tolist()), lp.value)] if n else []
        return orig, best

    def is_prefix(self, p: str) -> bool:
        return self.set.has_keys_with_prefix(p)

    def suspicious(self, w: str) -> bool:
        """w: a word as the recognizer emits it (visual order for "w")."""
        if len(w) < (3 if self.latin else 2) or not all(self.isletter(c) for c in w):
            return False
        if not self.latin:
            return w not in self.set
        if w.isupper() and len(w) <= 5:         # acronyms
            return False
        if any(c.isupper() for c in w[1:]) and not w.isupper():   # ids, camelCase
            return False
        return w.lower().replace("’", "'") not in self.set

    def line_needs(self, text: str, cs=None) -> bool:
        """An out-of-vocabulary word with a letter read below CONF (cs: per character confidences, when they align)."""
        aligned = cs is not None and len(cs) == len(text)
        i = 0
        for w in _words(text, self.isletter):
            i = text.index(w, i)
            if not self.latin:   # the list holds words as the recognizer emits them: Brahmic in visual order, Hebrew reversed
                key = w[::-1] if any(0x0590 <= ord(c) <= 0x05FF for c in w) else to_visual(w)
            else:
                key = w
            if self.suspicious(key) and (not aligned or min(cs[i:i + len(w)]) < CONF):
                return True
            i += len(w)
        return False

    # ------------------------------------------------------------------ scoring (the Python version of lexbeam.c)
    def tables(self, blank, topv, topi, a, b):
        """Per frame of a..b-1: (log P(blank), {class: log P}, floor for classes outside the top K, letter candidates)."""
        LB = blank[a:b].tolist(); V = topv[a:b].tolist(); I = topi[a:b].tolist()
        out = []
        for lb, vs, ids in zip(LB, V, I):
            d = dict(zip(ids, vs))
            out.append((lb, d, vs[-1] - 1.0, [(c, v) for c, v in zip(ids, vs) if c > 0 and v >= PRUNE and self.letter[c]]))
        return out

    @staticmethod
    def forward(tab, labels):
        """CTC log P(labels | the table's frames)."""
        ext = [0]
        for c in labels:
            ext += [c, 0]
        S = len(ext)
        lb, d, fl, _ = tab[0]
        al = [NEG] * S
        al[0] = lb
        if S > 1:
            al[1] = d.get(ext[1], fl)
        skip = [s >= 2 and ext[s] != 0 and ext[s] != ext[s - 2] for s in range(S)]
        for lb, d, fl, _ in tab[1:]:
            nl = [NEG] * S
            for s in range(S):
                v = al[s]
                if s >= 1:
                    v = _lse(v, al[s - 1])
                if skip[s]:
                    v = _lse(v, al[s - 2])
                if v > NEG:
                    nl[s] = v + (lb if ext[s] == 0 else d.get(ext[s], fl))
            al = nl
        return _lse(al[-1], al[-2]) if S > 1 else al[-1]

    def search(self, tab):
        """Lexicon-constrained CTC prefix beam search over the table's frames -> [(word, logp)] complete words."""
        beams = {(): (0.0, NEG)}   # label tuple -> (p_blank, p_nonblank)
        lower = {(): ""}
        low = self._low
        for lb, d, fl, cands in tab:
            nb: dict = {}
            for k, (pb, pn) in beams.items():
                tot = _lse(pb, pn)
                ob, on = nb.get(k, (NEG, NEG))
                ob = _lse(ob, tot + lb)                     # blank
                if k:                                       # repeat of the last label, collapsed
                    on = _lse(on, pn + d.get(k[-1], fl))
                nb[k] = (ob, on)
                lk = lower[k]
                for c, v in cands:
                    s2 = lk + low[c]
                    if not self.is_prefix(s2):
                        continue
                    k2 = k + (c,)
                    lower[k2] = s2
                    ob2, on2 = nb.get(k2, (NEG, NEG))
                    nb[k2] = (ob2, _lse(on2, (pb if k and k[-1] == c else tot) + v))
            beams = dict(sorted(nb.items(), key=lambda kv: -_lse(*kv[1]))[:BEAM]) if len(nb) > BEAM else nb
        out = []
        for k, (pb, pn) in beams.items():
            if lower.get(k, "") in self.common:
                out.append(("".join(self.chars[c - 1] for c in k), _lse(pb, pn)))
        return sorted(out, key=lambda x: -x[1])

    def fix(self, blank, topv, topi, n):
        """One line's top-k outputs (n valid frames) -> (labels [(class, frame)], changed) after rescoring."""
        ids = topi[:n, 0]
        em, prev = [], 0
        for t in range(n):                          # greedy emissions (class, frame)
            k = int(ids[t])
            if k != prev and k != 0:
                em.append([k, t])
            prev = k
        chars = [self.chars[k - 1] if 0 < k <= len(self.chars) else "" for k, _ in em]
        out, i, changed = [], 0, False
        self.stats["lines"] += 1
        while i < len(em):
            if not self.isletter(chars[i]):
                out.append(em[i]); i += 1; continue
            j = i
            while j < len(em) and self.isletter(chars[j]):
                j += 1
            w = "".join(chars[i:j])
            joined = (i > 0 and chars[i - 1] in CODE) or (j < len(em) and chars[j] in CODE)
            sure = min(math.exp(topv[t, 0]) for _, t in em[i:j]) >= CONF
            if self.suspicious(w) and not joined and not sure:
                self.stats["words"] += 1
                a = em[i - 1][1] + 1 if i > 0 else 0
                b = em[j][1] if j < len(em) else n
                if self._native is not None:
                    orig, best = self._native_scores(blank, topv, topi, a, b, [k for k, _ in em[i:j]])
                else:
                    tab = self.tables(blank, topv, topi, a, b)
                    orig = self.forward(tab, [k for k, _ in em[i:j]])
                    best = self.search(tab)
                only = getattr(self, "only_script", None)   # 12-22: convert(script=...) keeps replacements in that script
                if best and only is not None:   # a replacement may not change the word's script (a Latin word stays Latin)
                    keep = only if (only == "latin" or not _script_ok(w, "latin") or _all_look(w, only)) else "latin"
                    best = [b_ for b_ in best if _script_ok(b_[0], keep)]
                if best:
                    cw, cs = best[0]
                    lw, lc = (w.lower(), cw.lower()) if self.latin else (w, cw)
                    tm = getattr(self, "twin_margin", 0.0)
                    ok_m = cs >= orig - MARGIN or (tm and cs >= orig - tm and _cursive_twin(w, cw))
                    if lc != lw and ok_m and _ed(lc, lw) <= MAX_ED:
                        fr = np.linspace(em[i][1], em[j - 1][1], len(cw)) if len(cw) > 1 else [em[i][1]]
                        out.extend([self.cls[c], int(round(f))] for c, f in zip(cw, fr))
                        self.stats["fixed"] += 1; changed = True
                        i = j; continue
            out.extend(em[i:j]); i = j
        return out, changed


CURSIVE_TWINS = {frozenset(p) for p in ("ec", "nu", "nr", "uv", "ao", "ad", "li", "lt", "hb")}


_LOOK = {"cyrillic": set("ABCEHKMOPTXYaceopxy"), "greek": set("ABEHIKMNOPTXYZov")}


def _all_look(word: str, script: str) -> bool:
    """12-22: every letter a Latin look-alike of `script` (a Cyrillic word read as Latin: 'COK', 'pek')."""
    let = [c for c in word if c.isalpha()]
    return bool(let) and all(c in _LOOK.get(script, ()) for c in let)


def _script_ok(word: str, script: str) -> bool:
    """12-22: every letter of word in script ("latin" < U+0250, "cyrillic" U+0400-052F, "greek" U+0370-03FF / U+1F00-1FFF)."""
    rng = {"latin": ((0x41, 0x24F),), "cyrillic": ((0x400, 0x52F),), "greek": ((0x370, 0x3FF), (0x1F00, 0x1FFF))}[script]
    return all(any(a <= ord(c) <= b for a, b in rng) for c in word if c.isalpha())


def _cursive_twin(w, cw):
    """2026-11-26: a handwriting-reader word whose dictionary candidate differs only by cursive look-alike letters (e/c, n/u,
    n/r, u/v, a/o, a/d, l/i, l/t, h/b), same length >= 5, lower case (sentence-initial capital allowed): the H lexicon may
    accept it with a wider margin (twin_margin) -- 'inereased' -> 'increased' was 4.6 nats short of the reading."""
    if len(w) != len(cw) or len(w) < 5 or not w[1:].islower():
        return False
    diff = [(a.lower(), b.lower()) for a, b in zip(w, cw) if a.lower() != b.lower()]
    return bool(diff) and all(frozenset(d) in CURSIVE_TWINS for d in diff)


def _words(text, isletter=_latin_letter):
    """The runs of letters in text."""
    w, out = "", []
    for c in text:
        if isletter(c):
            w += c
        else:
            if w:
                out.append(w)
            w = ""
    if w:
        out.append(w)
    return out
