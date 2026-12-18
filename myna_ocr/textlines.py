"""Lines from a PDF text layer: characters -> words -> text lines -> segments.

words     consecutive characters in the content stream, split at spaces, line breaks, direction
          changes, vertical jumps, backward jumps and forward gaps wider than WORD_GAP x font size
          (forward is leftward when either character is right-to-left: Hebrew, Arabic)
lines     words of one direction clustered by vertical overlap (at least LINE_OVERLAP of the smaller
          height), so content order does not matter (a table written column by column still gives
          rows); a word over TALL x the median height (a drop cap) stays a line of its own
segments  a line cut where the gap between neighbouring words exceeds SEG_GAP x the line's height:
          table cells and columns side by side become separate segments

Geometry runs in each direction's own frame (text running left to right), and boxes come back in
page pixels.  A line whose letters are mostly right-to-left (Hebrew, Arabic) orders its words right to
left; each word keeps the content stream's (logical) order.
"""
from __future__ import annotations

import bisect
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs

if TYPE_CHECKING:
    from .pdfpage import Chars

WORD_GAP = 0.3       # x font size: a forward gap this wide ends a word even without a space
LINE_OVERLAP = 0.5   # share of the smaller height two words overlap vertically to share a line
SEG_GAP = 0.75       # x line height: a wider gap between words starts a new segment
TALL = 2.0           # x the median word height: a taller word (a drop cap) is a line of its own
# ... unless the line it would join is about as tall (heights within TALL_JOIN x): a large title's words
# are all tall and make one line, a drop cap beside body text stays alone
TALL_JOIN = 1.5
# Indic (Brahmic) scripts: a space between two of their letters whose ink gap is under INDIC_SPACE x
# the font size is a PDF artefact (shaped clusters' boxes), not a word space; their vowel signs and
# marks drawn left of the glyph before them (pre-base) don't start a new word.
INDIC_SPACE = 0.12
_BRAHMIC = ("DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "SINHALA")
# Math-font glyphs that pdfium codes as control characters (CMEX big delimiters \x10-\x13, \x00 / \x01, braces
# and bars) stay in their word for the math reader (GlyphTree was trained with them as nodes); they add no text.
# This pattern is narrower than pdfpage._MATH_FONT (no fraktur / script fonts, CMMI the only math italic); kept
# as it is because it decides which words are built.
_MATHFONT_RE = re.compile(r"(?i)(cmex|cmsy|cmmi|msam|msbm|txex|pxex|txsy|pxsy|math|ex\d*$|sy\d*$)")


def _math_glyph(ch, i) -> bool:
    return bool(ch.font) and _MATHFONT_RE.search(ch.font[i] or "") is not None


@dataclass
class Word:
    text: str
    box: np.ndarray       # tight (ink) box, page pixels [4]
    loose: np.ndarray     # font box, page pixels [4]
    size: float           # font size, pixels
    bold: float           # share of characters with weight >= 600
    quarter: int
    chars: list[int]      # indices into Chars


@dataclass
class Segment:
    text: str
    box: np.ndarray       # union of the words' tight boxes, page pixels
    loose: np.ndarray     # union of loose boxes
    size: float           # median font size of its words
    bold: float
    quarter: int
    words: list[Word]
    line: int = -1        # index of its text line (segments of one line share it)


# turn a page-pixel box into the frame where text of quarter q runs left to right (y down), and back
def _to_frame(b: np.ndarray, q: int) -> np.ndarray:
    x0, y0, x1, y1 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    if q == 0:
        return b.copy()
    if q == 1:   # text runs down the page: along +y; "up" in the text frame is +x
        return np.stack([y0, -x1, y1, -x0], -1)
    if q == 2:
        return np.stack([-x1, -y1, -x0, -y0], -1)
    if q == 3:   # text runs up the page
        return np.stack([-y1, x0, -y0, x1], -1)
    raise ValueError(q)


def _from_frame(b: np.ndarray, q: int) -> np.ndarray:
    u0, v0, u1, v1 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    if q == 0:
        return b.copy()
    if q == 1:
        return np.stack([-v1, u0, -v0, u1], -1)
    if q == 2:
        return np.stack([-u1, -v1, -u0, -v0], -1)
    if q == 3:
        return np.stack([v0, -u1, v1, -u0], -1)
    raise ValueError(q)


def _is_rtl(c: str) -> bool:
    return unicodedata.bidirectional(c) in ("R", "AL")


def _is_brahmic(c: str) -> bool:
    return unicodedata.name(c, "").startswith(_BRAHMIC)


def _false_space(ch: Chars, i: int, keep) -> bool:
    """Character i is a space between two Indic letters drawn almost touching (see INDIC_SPACE)."""
    n = len(ch)
    if not ch.text[i].isspace():
        return False
    a = [k for k in range(i - 1, max(-1, i - 5), -1) if keep[k] and not ch.text[k].isspace()][:4]
    b = [k for k in range(i + 1, min(n, i + 5)) if keep[k] and not ch.text[k].isspace()][:4]
    if not a or not b or not (_is_brahmic(ch.text[a[0]]) and _is_brahmic(ch.text[b[0]])):
        return False
    if any(ch.text[k] in "\r\n" for k in range(a[0] + 1, b[0])) or ch.quarter[a[0]] != 0 or ch.quarter[b[0]] != 0:
        return False
    if i in getattr(ch, "ink_sp", ()):   # 12-02: the rendered page shows no gap here (pipeline._ink_artefact_spaces)
        return True
    if unicodedata.category(ch.text[b[0]]).startswith("M"):
        return True   # no Indic word starts with a vowel sign or mark: the space is never real
    x1 = max(float(ch.tight[k][2]) for k in a)
    x0 = min(float(ch.tight[k][0]) for k in b)
    size = max(float(ch.size[a[0]]), 1e-3)
    return x0 - x1 < INDIC_SPACE * size


def rtl_share(text: str) -> float:
    """Share of the letters in text that are right to left (Hebrew, Arabic)."""
    if text.isascii():   # 11-30 night: ASCII letters are bidi L -> 0.0 (as the general path gives: 0 / count, or no letters)
        return 0.0
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(unicodedata.bidirectional(c) in ("R", "AL") for c in letters) / len(letters)


def _med32(v: list) -> float:
    """float(np.median(float32 values)) for v sorted: the middle value, or the float32 mean of the two middle values."""
    n = len(v)
    if n % 2:
        return v[n // 2]
    return float((np.float32(v[n // 2 - 1]) + np.float32(v[n // 2])) / np.float32(2))


MARKJOIN = os.environ.get("MYNA_TL_MARKJOIN", "0") == "1"


def _words_from(ch: Chars, pend: list) -> list[Word]:
    """Word objects for [(text, quarter, char ids)], all at once: per word the min / max of its characters' tight and loose
    boxes, the median of their sizes (NumPy's: the middle value, or the float32 mean of the two middle values) and the
    share of bold characters."""
    if not pend:
        return []
    if MARKJOIN and len(pend) > 1:   # 12-17 review: a word never starts with a combining mark (Thai / Bengali / Oriya layers)
        out = [pend[0]]
        for t, q, c in pend[1:]:
            pt, pq, pc = out[-1]
            if t and unicodedata.category(t[0]).startswith("M") and q == pq and pc and c:
                a, b = ch.tight[pc[-1]], ch.tight[c[0]]
                if min(a[3], b[3]) - max(a[1], b[1]) > 0.3 * max(min(a[3] - a[1], b[3] - b[1]), 1e-3):
                    out[-1] = (pt + t, pq, list(pc) + list(c))
                    continue
            out.append((t, q, c))
        pend = out
    lens = np.array([len(c) for _, _, c in pend], np.int64)
    flat = np.fromiter((i for _, _, c in pend for i in c), np.int64, int(lens.sum()))
    st = np.zeros(len(pend), np.int64); st[1:] = np.cumsum(lens)[:-1]
    tb, lb = ch.tight[flat], ch.loose[flat]
    box = np.stack([np.minimum.reduceat(tb[:, 0], st), np.minimum.reduceat(tb[:, 1], st),
                    np.maximum.reduceat(tb[:, 2], st), np.maximum.reduceat(tb[:, 3], st)], 1).astype(np.float32)
    loose = np.stack([np.minimum.reduceat(lb[:, 0], st), np.minimum.reduceat(lb[:, 1], st),
                      np.maximum.reduceat(lb[:, 2], st), np.maximum.reduceat(lb[:, 3], st)], 1).astype(np.float32)
    wid = np.repeat(np.arange(len(pend)), lens)
    sz = ch.size[flat].astype(np.float32)
    o = np.lexsort((sz, wid)); s_sorted = sz[o]
    mid = st + lens // 2
    odd = lens % 2 == 1
    med = np.where(odd, s_sorted[mid], (s_sorted[np.maximum(mid - 1, st)] + s_sorted[mid]) / np.float32(2)).astype(np.float32)
    bold = np.add.reduceat((ch.weight[flat] >= 600).astype(np.float64), st) / lens
    return [Word(text=t, box=box[k], loose=loose[k], size=float(med[k]), bold=float(bold[k]), quarter=q, chars=c)
            for k, (t, q, c) in enumerate(pend)]


DUP_WORDS = os.environ.get("MYNA_DUP_WORDS", "1") == "1"
DUP_OVERLAP = 0.5


def _dedup(ws: list[Word]) -> list[Word]:
    """2026-11-29: a text layer that draws a word twice (fake bold: the same glyphs again at the same or a slightly shifted
    place; double-printed layers) gave words interleaved with their copies ('Page Page 11 11 of of 18 18', 14 OPB pages vs
    Indra 1).  A word whose text and quarter equal an earlier kept word's and whose tight box covers at least DUP_OVERLAP of
    the smaller of the two boxes is that word's copy and is dropped (the first drawn copy is kept)."""
    if not DUP_WORDS or len(ws) < 2:
        return ws
    seen: dict = {}
    out = []
    for w in ws:
        t = w.text.strip()
        if not t:
            out.append(w); continue
        b = w.box; dup = False
        for c in seen.get((t, w.quarter), ()):
            iw = min(b[2], c[2]) - max(b[0], c[0]); ih = min(b[3], c[3]) - max(b[1], c[1])
            if iw > 0 and ih > 0:
                a = min((b[2] - b[0]) * (b[3] - b[1]), (c[2] - c[0]) * (c[3] - c[1]))
                if a > 0 and iw * ih >= DUP_OVERLAP * a:
                    dup = True; break
        if dup:
            continue
        seen.setdefault((t, w.quarter), []).append(b)
        out.append(w)
    return out


_WLIB = []
_UCP: dict = {}


def _tlw_native():
    if not _WLIB:
        lib = None
        f = os.path.join(os.path.dirname(__file__), "native", "libtlwords.so")
        if os.environ.get("MYNA_NO_NATIVE", "0") in ("", "0") and os.path.exists(f):
            try:
                import ctypes
                lib = ctypes.CDLL(f); P = np.ctypeslib.ndpointer
                u8 = P(np.uint8, flags="C")
                lib.tl_words.restype = ctypes.c_int
                lib.tl_words.argtypes = [ctypes.c_int, u8, u8, u8, P(np.int32, flags="C"), u8, u8, u8, P(np.float32, flags="C"),
                                         P(np.float64, flags="C"), ctypes.c_double, ctypes.c_double, P(np.int32, flags="C")]
            except (OSError, AttributeError):
                lib = None
        _WLIB.append(lib)
    return _WLIB[0]


def _uprops(c: str):
    """(isspace, control / format char, RTL, Brahmic, mark) of one character, cached."""
    r = _UCP.get(c)
    if r is None:
        cat = unicodedata.category(c)
        r = _UCP[c] = (c.isspace(), cat in ("Cc", "Cf"), _is_rtl(c), _is_brahmic(c), cat.startswith("M"))
    return r


def words(ch: Chars, keep: np.ndarray | None = None) -> list[Word]:
    """Words in content order.  keep: characters to use (default: visible ones).  2026-11-30: the word-boundary loop runs in C
    (native/tlwords.c) when it loads; the per-word assembly below is shared, so both paths give the same words."""
    lib = _tlw_native()
    if lib is not None and len(ch) and getattr(ch.loose, "dtype", None) == np.float32 and all(len(t) == 1 for t in ch.text):
        return _words_native(ch, keep, lib)
    return _words_py(ch, keep)


def _words_native(ch: Chars, keep, lib) -> list[Word]:
    n = len(ch)
    if keep is None:
        keep = ~ch.invisible
    keep = np.asarray(keep, bool)
    props = [_uprops(c) for c in ch.text]
    sp = np.array([p[0] for p in props], np.uint8)
    ccf = np.array([p[1] for p in props], bool)
    rtl = np.array([p[2] for p in props], np.uint8); brah = np.array([p[3] for p in props], np.uint8)
    mark = np.array([p[4] for p in props], np.uint8)
    # artefact spaces: only possible with a Brahmic character within 4 positions (the real test runs there)
    fsp = np.zeros(n, np.uint8)
    if brah.any():
        near = np.convolve(brah.astype(np.int32), np.ones(9, np.int32), "same") > 0
        for i in np.flatnonzero(sp.astype(bool) & near):
            fsp[i] = _false_space(ch, int(i), keep)
    brk = ~keep | sp.astype(bool) | np.array([c in "\r\n" for c in ch.text], bool)
    for i in np.flatnonzero(ccf & ~brk):
        c = ch.text[i]
        if c != "\u00ad" and c != "\x00" and not _math_glyph(ch, int(i)):
            brk[i] = True
    q = np.asarray(ch.quarter, np.int32)
    F = np.zeros((n, 4), np.float32)
    for qq in set(q.tolist()):
        if qq >= 0:
            m = q == qq
            F[m] = _to_frame(ch.loose, qq)[m]
    size = np.array([float(v) for v in ch.size], np.float64)
    wid = np.zeros(n, np.int32)
    nw = lib.tl_words(n, np.ascontiguousarray(sp), np.ascontiguousarray(fsp), np.ascontiguousarray(brk.astype(np.uint8)),
                      np.ascontiguousarray(q), rtl, brah, mark, np.ascontiguousarray(F), size, LINE_OVERLAP, WORD_GAP, wid)
    frames = {}

    def fb(i, qq):
        if qq not in frames:
            frames[qq] = _to_frame(ch.loose, qq)
        return frames[qq][i]

    pend: list = []
    order = np.argsort(wid, kind="stable")
    starts = np.searchsorted(wid[order], np.arange(nw + 1))
    for k in range(nw):
        cur = [int(i) for i in order[starts[k]:starts[k + 1]]]
        _flush_word(ch, cur, fb, pend)
    return _dedup(_words_from(ch, pend))


def _flush_word(ch, cur, fb, pend):
    """One word's characters (ascending index) -> (text, quarter, char ids) in pend: the body of words()' flush."""
    q = int(ch.quarter[cur[0]])
    if any(_is_rtl(ch.text[i]) for i in cur):
        key, base = {}, None
        for n, i in enumerate(cur):
            if base is None or not unicodedata.category(ch.text[i]).startswith("M"):
                base = -float(fb(i, q)[0] + fb(i, q)[2])
            key[i] = (base, n)
        cur.sort(key=lambda i: key[i])
    text = "".join(ch.text[i] for i in cur)
    if any(ord(ch.text[i][0]) < 32 for i in cur if ch.text[i]):
        text = "".join(ch.text[i] for i in cur
                       if not (ch.text[i] and ord(ch.text[i][0]) < 32 and ch.text[i] != "\x00"))
    pend.append((text, q, list(cur)))


def _words_py(ch: Chars, keep: np.ndarray | None = None) -> list[Word]:
    """Words in content order (pure Python)."""
    n = len(ch)
    if keep is None:
        keep = ~ch.invisible
    cur: list[int] = []
    pend: list = []   # (text, quarter, char ids) per word: boxes and sizes are computed together at the end
    frames = {}
    glue = False   # the next glyph continues the word whatever its position (after an artefact space)

    def fb(i, q):  # frame box of char i (loose), cached per quarter
        if q not in frames:
            frames[q] = _to_frame(ch.loose, q)
        return frames[q][i]

    def flush():
        if not cur:
            return
        q = int(ch.quarter[cur[0]])
        if any(_is_rtl(ch.text[i]) for i in cur):
            # right to left by position: right whether the PDF stores the word in logical or visual
            # order
            key, base = {}, None
            for n, i in enumerate(cur):  # a combining mark goes with the letter before it
                if base is None or not unicodedata.category(ch.text[i]).startswith("M"):
                    base = -float(fb(i, q)[0] + fb(i, q)[2])
                key[i] = (base, n)
            cur.sort(key=lambda i: key[i])
        text = "".join(ch.text[i] for i in cur)
        if any(ord(ch.text[i][0]) < 32 for i in cur if ch.text[i]):   # math-font glyph codes: no text
            # (an unmapped glyph '\x00' stays as the placeholder pipeline._splice fills from the recognizer)
            text = "".join(ch.text[i] for i in cur
                           if not (ch.text[i] and ord(ch.text[i][0]) < 32 and ch.text[i] != "\x00"))
        pend.append((text, q, list(cur)))
        cur.clear()

    for i in range(n):
        c = ch.text[i]
        if i in getattr(ch, "absorbed", ()):
            continue   # 12-04: an accent glyph composed into its letter (pipeline._layer_glyph_fixes): the word goes on
        if c.isspace() and _false_space(ch, i, keep):  # (generated spaces are often marked invisible)
            glue = bool(cur)
            continue  # an artefact space inside an Indic word: the word goes on
        # control characters end the word, except a soft hyphen, an unmapped glyph ('\x00': a placeholder for
        # pipeline._splice) and a math font's glyph codes
        if not keep[i] or c in "\r\n" or c.isspace() or (unicodedata.category(c) in ("Cc", "Cf") and c != "\u00ad"
                                                          and c != "\x00" and not _math_glyph(ch, i)):
            flush()
            continue
        q = int(ch.quarter[i])
        if q < 0:
            flush()  # text at an angle that is not a quarter turn: not read here
            continue
        if cur:
            j = cur[-1]
            if int(ch.quarter[j]) != q:
                flush()
            else:
                a, b = fb(j, q), fb(i, q)
                h = max(min(a[3] - a[1], b[3] - b[1]), 1e-3)
                ov = min(a[3], b[3]) - max(a[1], b[1])
                size = max(float(ch.size[i]), float(ch.size[j]), 1e-3)
                if _is_rtl(ch.text[j]) or _is_rtl(c):  # right to left: the next glyph sits to the left
                    gap, back = a[0] - b[2], b[0] > a[2]
                else:
                    gap, back = b[0] - a[2], b[2] < a[0]
                if back and _is_brahmic(c) and _is_brahmic(ch.text[j]) \
                        and (unicodedata.category(c).startswith("M") or unicodedata.category(ch.text[j]).startswith("M")):
                    back = False  # a pre-base vowel sign / mark: same cluster
                if glue and ov >= LINE_OVERLAP * h:
                    pass
                elif ov < LINE_OVERLAP * h or gap > WORD_GAP * size or back:
                    flush()
        glue = False
        cur.append(i)
    flush()
    return _dedup(_words_from(ch, pend))


TL_SPLIT = os.environ.get("MYNA_TL_SPLIT", "1") == "1"
TL_SPLIT_DY = float(os.environ.get("MYNA_TL_SPLIT_DY", "0.4"))


def _split_interleaved(li, fl, group):
    """2026-11-26: two text lines that overlap vertically over the same x range (a caption drawn half a line under body
    text) were clustered into one line and their words interleaved.  A line whose words fall into two baseline clusters
    (largest gap between sorted word y-centres > TL_SPLIT_DY x median height, >= 2 words each, the clusters' x ranges
    overlapping) is split into the two."""
    if len(li) < 4:
        return [li]
    ids = sorted(li, key=lambda i: (fl[i, 1] + fl[i, 3]) / 2)
    yc = [(fl[i, 1] + fl[i, 3]) / 2 for i in ids]
    h = float(_fmedian([fl[i, 3] - fl[i, 1] for i in ids]))
    gaps = [yc[k + 1] - yc[k] for k in range(len(yc) - 1)]
    k = int(np.argmax(gaps))
    if gaps[k] <= TL_SPLIT_DY * h or k + 1 < 2 or len(ids) - k - 1 < 2:
        return [li]
    a, b = ids[:k + 1], ids[k + 1:]
    if not all(group[i].text for i in a + b):
        return [li]
    txt = "".join(group[i].text for i in li)
    letters = [c for c in txt if c.isalpha()]
    # 2026-11-26 guards (full OPB lost 2 layout tests): math lines (stacked fractions, sub / superscripts) and scripts whose
    # marks sit above / below the letters (Gurmukhi, Devanagari...) shift word centres without being two lines
    if any(c in "=+−±×÷∑∫√∞≤≥≈^_{}" or "\u0370" <= c <= "\u03ff" for c in txt):
        return [li]
    if letters and sum(c.isascii() or "\u3400" <= c <= "\u9fff" or "\u00c0" <= c <= "\u024f" for c in letters) < 0.8 * len(letters):
        return [li]
    ha = float(_fmedian([fl[i, 3] - fl[i, 1] for i in a])); hb = float(_fmedian([fl[i, 3] - fl[i, 1] for i in b]))
    if not 0.6 <= ha / max(hb, 1e-3) <= 1.6:
        return [li]
    ax0, ax1 = min(fl[i, 0] for i in a), max(fl[i, 2] for i in a)
    bx0, bx1 = min(fl[i, 0] for i in b), max(fl[i, 2] for i in b)
    ov = min(ax1, bx1) - max(ax0, bx0)
    if ov <= 0.5 * min(ax1 - ax0, bx1 - bx0):   # side by side (columns), not interleaved
        return [li]
    return _split_interleaved(a, fl, group) + _split_interleaved(b, fl, group)


_TLLIB = []


def _tl_native():
    """native/libtlclust.so (None when MYNA_NO_NATIVE is set or it does not load)."""
    if not _TLLIB:
        lib = None
        f = os.path.join(os.path.dirname(__file__), "native", "libtlclust.so")
        if os.environ.get("MYNA_NO_NATIVE", "0") in ("", "0") and os.path.exists(f):
            try:
                import ctypes
                lib = ctypes.CDLL(f); P = np.ctypeslib.ndpointer
                lib.tl_cluster.restype = ctypes.c_int
                lib.tl_cluster.argtypes = [ctypes.c_int, P(np.int64, flags="C"), P(np.float64, flags="C"), P(np.float64, flags="C"),
                                           P(np.float64, flags="C"), P(np.uint8, flags="C"), ctypes.c_double, ctypes.c_double,
                                           ctypes.c_int, P(np.int32, flags="C")]
            except (OSError, AttributeError):
                lib = None
        _TLLIB.append(lib)
    return _TLLIB[0]


def segments(ws: list[Word]) -> list[Segment]:
    """Words -> text lines (per direction) -> segments, in no particular order."""
    out: list[Segment] = []
    line_id = 0
    for q in sorted({w.quarter for w in ws}):
        group = [w for w in ws if w.quarter == q]
        if any(not w.text for w in group):   # a big delimiter's font band hangs from its top: its ink box
            fl = _to_frame(np.array([w.loose if w.text else w.box for w in group], np.float32).reshape(-1, 4), q)
        else:
            fl = _to_frame(np.array([w.loose for w in group], np.float32).reshape(-1, 4), q)
        # cluster into lines: sort by centre y, a word joins the line it overlaps most among the open
        # ones (lines whose band reaches it)
        order = np.argsort((fl[:, 1] + fl[:, 3]) / 2, kind="stable")
        hs = fl[:, 3] - fl[:, 1]
        # drop caps and the like: a line of their own, or one would bridge every text line it spans; a big
        # delimiter (a word of math-font glyph codes only, no text) joins the line it spans
        tall = (hs > TALL * float(_fmedian(hs))) & np.array([bool(w.text) for w in group], bool)
        lines: list[list[int]] = []
        # per line, its words' y0 / y1 / height kept sorted: the medians without re-sorting
        fy0 = [float(v) for v in fl[:, 1]]; fy1 = [float(v) for v in fl[:, 3]]; fh = [float(v) for v in (fl[:, 3] - fl[:, 1])]
        srt: list = []
        # 2026-11-23 speed: the open lines' bands (median y0, y1, height) and first-word tallness as arrays, so the
        # last 40 lines are tested at once (same tests, same tie rule: the latest line wins among equal overlaps)
        nW = len(order)
        B0 = np.zeros(nW, np.float64); B1 = np.zeros(nW, np.float64); BH = np.zeros(nW, np.float64); LT = np.zeros(nW, bool)
        talll = [bool(v) for v in tall]
        nl = 0
        lib = _tl_native()
        if lib is not None:   # 2026-11-30: the same loop in C (native/tlclust.c), identical lines
            o64 = np.ascontiguousarray(order, np.int64); ol = np.zeros(nW, np.int32)
            r = lib.tl_cluster(nW, o64, np.array(fy0, np.float64), np.array(fy1, np.float64), np.array(fh, np.float64),
                               np.ascontiguousarray(talll, np.uint8), LINE_OVERLAP, TALL_JOIN, 40, ol)
            if r >= 0:
                lines = [[] for _ in range(r)]
                for k, i in enumerate(order):
                    lines[ol[k]].append(i)
                order = order[:0]   # the Python loop below has nothing left to do
        for i in order:
            y0, y1 = fy0[i], fy1[i]
            h = max(y1 - y0, 1e-3)
            lo = max(0, nl - 39)
            best = -1
            if nl:
                b0, b1, bh, lt = B0[lo:nl], B1[lo:nl], BH[lo:nl], LT[lo:nl]
                mn = np.minimum(h, bh)
                ok = (np.minimum(y1, b1) - np.maximum(y0, b0))
                ti = talll[i]
                skip = (ti | lt) & ~(ti & lt & (np.maximum(h, bh) <= TALL_JOIN * mn))
                good = ~skip & (ok >= LINE_OVERLAP * mn) & (ok > 0.0)
                if good.any():
                    r = np.where(good, ok, -np.inf)[::-1]
                    best = nl - 1 - int(np.argmax(r))
            if best < 0:
                lines.append([i])
                B0[nl], B1[nl], BH[nl], LT[nl] = y0, y1, h, talll[i]
                srt.append(([fy0[i]], [fy1[i]], [fh[i]]))
                nl += 1
            else:
                lines[best].append(i)
                # the band follows its words' median top and bottom, not their union: one word of
                # another size (a heading in the next column) must not stretch it over the next line
                a0, a1, ah = srt[best]
                bisect.insort(a0, fy0[i]); bisect.insort(a1, fy1[i]); bisect.insort(ah, fh[i])
                B0[best], B1[best], BH[best] = _med32(a0), _med32(a1), _med32(ah)
        if TL_SPLIT:
            lines = [part for li in lines for part in _split_interleaved(li, fl, group)]
        for li in lines:
            li.sort(key=lambda i: fl[i, 0])
            lh = float(_fmedian([fl[i, 3] - fl[i, 1] for i in li]))
            rtl = rtl_share(" ".join(group[i].text for i in li)) > 0.5
            # cut at wide gaps (measured left to right in the frame)
            parts, cur = [], [li[0]]
            right = fl[li[0], 2]
            for i in li[1:]:
                if fl[i, 0] - right > SEG_GAP * lh:
                    parts.append(cur)
                    cur = []
                cur.append(i)
                right = max(right, fl[i, 2])
            parts.append(cur)
            for part in parts:
                wl = [group[i] for i in part]
                if rtl:
                    wl = wl[::-1]
                tb = np.array([w.box for w in wl])
                lb = np.array([w.loose for w in wl])
                out.append(Segment(
                    text=" ".join(w.text for w in wl if w.text),
                    box=np.array([tb[:, 0].min(), tb[:, 1].min(), tb[:, 2].max(), tb[:, 3].max()], np.float32),
                    loose=np.array([lb[:, 0].min(), lb[:, 1].min(), lb[:, 2].max(), lb[:, 3].max()], np.float32),
                    size=float(_fmedian([w.size for w in wl])),
                    bold=float(np.mean([w.bold for w in wl])),
                    quarter=q,
                    words=wl,
                    line=line_id,
                ))
            line_id += 1
    return out
