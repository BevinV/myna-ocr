"""The converter: a PDF or an image file -> one Page per page (segments, blocks in reading order, HTML).

Per page:
  PDF with a usable text layer   segments from the layer (textlines); where the page has image areas,
                                 lines the detector finds that hold no visible layer character are
                                 read by OCR too (source "hybrid")
  otherwise                      the rendered page (or the image file) is read by OCR: detector,
                                 crops, recognizer (source "ocr"); with the math models, formulas on
                                 the page are read by the glyph detector and GlyphTree (mathscan)
Pages are read upright and their boxes mapped back to the page as displayed: a text page whose
characters mostly run one other way is turned by that (exact, from the layer); a scanned page by
Converter.orient (which way our own recognizer reads a sample of its lines most confidently).
A text layer is usable when it has at least MIN_LAYER_CHARS visible characters and at most
MAX_BAD_SHARE of them are unmapped or replacement characters.
Then: blocks (WordGraph when wordgraph.onnx is among the models, else layout.blocks_simple), label
fixes from type cues, table structure (WordGraph's table pass blended with TabNet, else TabNet),
formulas from the text layer (MathReader), reading order, HTML.

Options (environment variables, read at import):
  MYNA_FORCE_OCR=1        read every PDF page as a scan, ignoring its text layer
  MYNA_ORIENT=0           do not turn scanned pages upright
  MYNA_ORIENT_NET=0       orientation without the orientation net (recognizer probe only; evaluation)
  MYNA_SCANMATH=0         no formula reading on scans
  MYNA_LIMIT_THREADS=0    leave the OpenCV / BLAS thread pools as they are (see limit_threads)
  MYNA_ORT_MEM            ONNX Runtime memory mode: shared (default), default or noarena (ortsess.py)
"""
from __future__ import annotations

import html as _html
import os
import functools
import math
import re
import time
import unicodedata
from dataclasses import replace
from pathlib import Path

import cv2

from .onnxlora import exists as _lora_exists
from . import pyramid as _pyr
import numpy as np
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs
import pypdfium2 as pdfium
from pypdfium2 import _library_scope as _pdfium_lib

from . import crop as C
from . import layout as L
from .detect import Detector, split_aligned, split_channels, split_gutters
from .document import Block, Page, Seg, union
from .mathread import MathReader, looks_math
from .mathscan import Glyphs, MathScan
from .mathv1 import MathV1, math_content as _v1_math
from .ortsess import session as _ortsess
from .pdfpage import _MATH_FONT, close_kept, load_page, turn, turn_boxes
from .recognize import Recognizer
from .refine import Refiner
from .render import page_html
from .route import RoutedRecognizer, has_routing
from . import route as _route_mod
from .rules import find_rules
from .structure import Structure
from .tables import TableReader
from .textlines import segments as text_segments
from .textlines import words as text_words

# ---------------------------------------------------------------- options
FORCE_OCR = os.environ.get("MYNA_FORCE_OCR", "0") == "1"
SCANMATH = os.environ.get("MYNA_SCANMATH", "1") == "1"
# 12-04 scanned-math v1 (SPEC_v1): region detector + crop reader replace mathdet / glyphtree_scan on OCR and hybrid pages.
# Thresholds picked on OUR val only: display 0.20 (F2 on DocLayNet val), reader floor 0.70 + math_content guard
# (runs_rec/route/mathread/calib_fallback_v1.txt).  Inline boxes off for the first end-to-end measurement.
MATHV1 = os.environ.get("MYNA_MATHV1", "1") == "1"
MATHV1_THR = float(os.environ.get("MYNA_MATHV1_THR", "0.20"))
MATHV1_INLINE = float(os.environ.get("MYNA_MATHV1_INLINE", "2.0"))
MATHV1_CONF = float(os.environ.get("MYNA_MATHV1_CONF", "0.70"))
# 12-15 Build B (24b): gated inline math on scans, re-test of 23m/23n with a precision gate, spliced AFTER layout and only into
# text / list / footnote blocks (never tables).  Guards: page gate (a display formula or >= INL_CUES math cues), no overlap with
# display math or the text layer, skip when L read the covered words as confident lexicon words, read must be structural math
# at conf >= INL_CONF, not a bare word / number / list marker.
MATH_INLINE = os.environ.get("MYNA_MATH_INLINE", "1") == "1"
# 12-15 overnight (24c): dual-source display proposer: OCR lines formdet missed that look like display math are read too
MATHV1_PROPOSE = os.environ.get("MYNA_MATHV1_PROPOSE", "1") == "1"
PROP_CUES = int(os.environ.get("MYNA_PROP_CUES", "6"))
PROP_MAX = int(os.environ.get("MYNA_PROP_MAX", "30"))
INL_THR = float(os.environ.get("MYNA_INL_THR", "0.40"))
INL_CONF = float(os.environ.get("MYNA_INL_CONF", "0.80"))
INL_CUES = int(os.environ.get("MYNA_INL_CUES", "0"))   # 12-23 im10: was 3, set for the older, noisier detector
INL_LCONF = float(os.environ.get("MYNA_INL_LCONF", "0.90"))
INL_LOG = os.environ.get("MYNA_INL_LOG", "")       # 12-16 25g: JSON line per inline candidate that reaches the reader (features + read)
INL_GATE = os.environ.get("MYNA_INL_GATE", "")     # 12-16 25g: learned acceptance gate (npz: w, b, mu, sd, thr) replacing l_lexicon / low_conf / plain
INL_ALL = os.environ.get("MYNA_INL_ALL", "0") == "1"   # 12-16 25g: data collection: skip the page gate
INL_BLOCKS = set(os.environ.get("MYNA_INL_BLOCKS", "text,list,footnote").split(","))
_MATH_CUES = set("=\u2264\u2265\u00b1\u00d7\u00f7\u2211\u222b\u221a\u221e\u2202\u2248\u2260\u2212"
                 "\u03b1\u03b2\u03b3\u03b4\u03b5\u03b8\u03bb\u03bc\u03c0\u03c3\u03c6\u03c9\u0394\u03a3\u03a9")
_INL_STRUCT = re.compile(r"[\^_]|\\(frac|dfrac|sqrt|sum|int|prod|lim|partial|infty|nabla|cdot|times|leq?|geq?|neq|approx|pm|mp|in|notin|subset|subseteq|cup|cap|"
                         r"rightarrow|to|mapsto|equiv|sim|propto|mathbb|mathcal|hat|bar|vec|tilde|dot|overline|"
                         r"alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|"
                         r"upsilon|phi|varphi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega)(?![A-Za-z])")


_INL_G = {}


INL_CHARS = os.environ.get("MYNA_INL_CHARS", "1") == "1"   # 12-23 im9: inline formulas whose box holds no word centre are placed by characters


def _char_splice(words, x0: float, x1: float):
    """Where an inline formula box [x0, x1] goes in an OCR line when no word is centred in it: the reader glued the symbol to a
    neighbour, or skipped it.  -> (first word replaced, end, characters replaced, (left rest, right rest), words touched);
    None when a formula already placed covers it.  A word's characters are taken as evenly spaced over its box."""
    cx = (x0 + x1) / 2
    touch = []
    for j, (b, w) in enumerate(words):
        o = min(x1, float(b[2])) - max(x0, float(b[0]))
        if o <= 0 or not w:
            continue
        if "$" in w:
            if o > 0.5 * (x1 - x0):
                return None
            continue
        p = (float(b[2]) - float(b[0])) / len(w)
        ins = [i for i in range(len(w)) if x0 <= float(b[0]) + (i + 0.5) * p <= x1]
        if ins:
            touch.append((j, ins[0], ins[-1] + 1, p))
    if not touch or touch[-1][0] - touch[0][0] + 1 != len(touch):
        k = sum((float(b[0]) + float(b[2])) / 2 < cx for b, _ in words)
        return k, k, "", (None, None), [min(k, len(words) - 1)]
    (j0, a, _, p0), (j1, _, e, p1) = touch[0], touch[-1]
    (b0, w0), (b1, w1) = words[j0], words[j1]
    cov = w0[a:e] if j0 == j1 else w0[a:] + "".join(words[j][1] for j in range(j0 + 1, j1)) + w1[:e]
    left = (np.array([b0[0], b0[1], float(b0[0]) + a * p0, b0[3]], np.float32), w0[:a]) if a else None
    right = (np.array([float(b1[0]) + e * p1, b1[1], b1[2], b1[3]], np.float32), w1[e:]) if e < len(w1) else None
    return j0, j1 + 1, cov, (left, right), list(range(j0, j1 + 1))


def _inl_feats(sc, conf, latex, covered, core, lexall, sg, idx, n_box, n_disp, cues, x0, y0, x1, y1) -> list:
    """12-16 25g: features of one inline candidate for the learned acceptance gate."""
    t = latex or ""
    w = " ".join(covered); n = max(len(w), 1)
    h = max(float(y1 - y0), 1.0)
    return [float(sc), float(conf), float(len(t) > 0), min(len(t), 60) / 60.0,
            float(bool(re.search(r"[\^_]", t))), float(bool(re.search(r"\\(frac|sqrt|sum|int|prod|lim|partial|infty)", t))),
            float(bool(re.search(r"\\(alpha|beta|gamma|delta|epsilon|varepsilon|theta|vartheta|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|varphi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega)", t))),
            float(bool(re.search(r"[=<>+\-]|\\(leq?|geq?|neq|times|cdot|pm)", t))),
            float(_v1_math(t)) if t else 0.0, float(_inline_plain(t)) if t else 1.0, float(bool(_INL_STRUCT.search(t))) if t else 0.0,
            float(lexall), float(sg.conf), len(idx) / max(len(sg.words), 1), float(len(idx) == len(sg.words)),
            sum(c.isalpha() for c in w) / n, sum(c.isdigit() for c in w) / n, min(len(core), 6) / 6.0,
            float(all(len(c) <= 1 for c in core)) if core else 1.0,
            min(n_box, 60) / 60.0, min(n_disp, 20) / 20.0, min(cues, 60) / 60.0, min((x1 - x0) / h, 20.0) / 20.0, h / max(float(sg.size or h), 1.0)]


def _inl_gate(fv) -> float:
    if not _INL_G:
        z = np.load(INL_GATE); _INL_G.update(w=z["w"], b=float(z["b"]), mu=z["mu"], sd=z["sd"], thr=float(z["thr"]))
    x = (np.asarray(fv, np.float64) - _INL_G["mu"]) / _INL_G["sd"]
    return float(1.0 / (1.0 + np.exp(-(x @ _INL_G["w"] + _INL_G["b"]))))


def _upright_abbr(latex: str) -> bool:
    """Upright letters joined by slashes and nothing else (\\mathrm{Q}/\\mathrm{A}, \\mathrm{N/A})."""
    if not re.fullmatch(r"(?:\\mathrm\s*\{[A-Za-z/\s]+\}|[/\s])+", latex):
        return False
    return bool(re.fullmatch(r"[A-Za-z]+(?:/[A-Za-z]+)+", re.sub(r"\\mathrm|[{}\s]", "", latex)))


def _inline_plain(latex: str) -> bool:
    """A decoded inline crop that is not worth $...$: a bare word, a bare number / year, or a list marker (23n)."""
    s = re.sub(r"\\(text|mathrm|mathit|mathbf|operatorname)\s*\{([^{}]*)\}", r"\2", latex)
    s = re.sub(r"[{}\s~]", "", s)
    return bool(re.fullmatch(r"[A-Za-z]{2,}", s) or re.fullmatch(r"\d{1,4}([.,]\d+)?", s)
                or re.fullmatch(r"\(?[A-Za-z0-9]{1,3}[.)]", s))
MATHV1_MARGIN = 0.15   # crop margin x box height (= the reader's eval crops)
_EQ_LABEL = re.compile(r"^(\(\s*(\d+[a-z]?(\.\d+)*\.?|[A-Za-z]|[IVXivx]+|[A-Z]?\d+(\.\d+)*)\s*\)|\[\s*\d+(\.\d+)*\s*\]|\d+(\.\d+)*\.)$")   # (1) (2.3) (3.) (a) (iv) [1] 1. 2.3. -- never a bare digit / letter
MATHV1_LTIGHT = os.environ.get("MYNA_MATHV1_LTIGHT", "0") == "1"   # 12-14 Q5: crop stops before an equation label '(1)'
MATHV1_MROW = os.environ.get("MYNA_MATHV1_MROW", "array")                # 12-14 Q5: multi-row boxes read row by row: '' off, 'array', 'split'
MATHV1_MROW_RULE = os.environ.get("MYNA_MATHV1_MROW_RULE", "mean")   # rows win when: 'mean' mean row conf >= whole conf, 'all' every row >= CONF
MATHV1_EXPAND = os.environ.get("MYNA_MATHV1_EXPAND", "0") == "1"   # 12-14 Q5: box grows to the OCR lines it clips (>= 1/4 inside, within its width)
MATHV1_EXPAND_CAP = float(os.environ.get("MYNA_MATHV1_EXPAND_CAP", "0.5"))   # max growth per side x box height
MATHV1_HIRES = float(os.environ.get("MYNA_MATHV1_HIRES", "0"))     # 12-14 Q5: formula crops re-rendered from the PDF at up to this dpi (0 off)
MATHV1_DUMP = os.environ.get("MYNA_MATHV1_DUMP", "")                # A/B: one JSON line per display box (whole read, row reads)
MATHV1_STATS = os.environ.get("MYNA_MATHV1_STATS", "")   # A/B instrumentation: one JSON line of box outcomes per page
ORIENT = os.environ.get("MYNA_ORIENT", "1") != "0"
ORIENT_NET = os.environ.get("MYNA_ORIENT_NET", "1") != "0"
# ---------------------------------------------------------------- text layer
DPI = 200.0               # PDF pages are rendered (and their boxes given) at this resolution
MIN_LAYER_CHARS = 30      # a usable text layer has at least this many visible characters ...
MAX_BAD_SHARE = 0.05      # ... and at most this share of them unmapped or replacement characters
INDIC_BAD = 0.005         # a layer with at least this share of bad characters ...
INDIC_SHARE = 0.3         # ... that is at least this share Indic is read by OCR: its shaping is broken beyond
                          # the bad glyphs (clusters split by spaces, conjuncts dropped)
IMAGE_AREA_OCR = 0.02     # text pages with at least this share of image area also OCR uncovered lines
HYB_CROP = 0.8            # ... and the detector reads only the image regions when they cover less than this share
TURN_SHARE = 0.8          # a text page is turned upright when this share of its characters runs one other way
SIDE_SHARE = 0.15         # else a part this share of it running another way (and at least
SIDE_MIN_CHARS = 150      # this many characters) is read in its own upright frame
# CMEX big delimiters at codes pdfium returns as whitespace: the delimiter each code draws
_CMEX_WS = {"\t": "}", "\n": "⟨", "\x0b": "⟩", "\x0c": "|", "\r": "‖", "\x1c": "⟨", "\x1d": "⟩",
            "\x1e": "/", "\x1f": "\\", " ": "("}

# ---------------------------------------------------------------- OCR
MIN_CONF = float(os.environ.get("MYNA_MIN_CONF", "0.3"))            # OCR lines read with lower mean confidence are dropped
ORIENT_LINES = 16         # scanned pages: lines sampled to find which way up the page reads
ORIENT_CROP = 384         # ... each cut to its first this many crop pixels (about a dozen characters)
ORIENT_SURE = 0.9         # a page read at least this confidently as it is stays as it is
ORIENT_MIN = 0.6          # a turn must read at least this confidently ...
ORIENT_MARGIN = 0.2       # ... and this much more confidently than the page as it is
SIDE_SCAN = os.environ.get("MYNA_SIDE_SCAN", "1") != "0"   # 12-23: scans too: a sideways part beside upright text is read in its own frame
SIDE_SCAN_MARKS = 100     # ... looked for when the upright read leaves this many character-sized marks that line up vertically
SIDE_SCAN_CONF = 0.8      # ... and kept when it reads at least this confidently
ORIENT_QSURE = float(os.environ.get("MYNA_ORIENT_QSURE", "0.4"))   # 2026-11-25: > 0 lets a far better quarter turn skip the line-length guard
ORIENT_QSKIP = 6.0        # upright lines at least this long (median length / height) rule out a quarter turn
# orientation net (orient.onnx): a page whose sampled lines it finds upright with mean probability >= ONET_SURE
# stays as it is without the recognizer probe; any other page goes to the probe.  A half turn the probe finds
# short of ORIENT_MARGIN (but at least ONET_MARGIN) is still taken when the net finds the page upside down
# (mean >= ONET_DOWN) and not upright (<= ONET_UP).
ONET_SURE = 0.5
ONET_DOWN, ONET_UP, ONET_MARGIN = 0.8, 0.2, 0.15

# ---------------------------------------------------------------- math on scans
SCANMATH_H = 0.906        # detector line height / font size
SCANMATH_GAP = 0.35       # a band of glyphs ends at a vertical gap of this x the font size
SCANMATH_SHARE = 0.4      # a band is math when its formulas hold this share of its glyphs
SCANMATH_PAD = 1.5        # glyphs are detected in strips of a math line +- this many line heights
SCANMATH_GATE = int(os.environ.get("MYNA_SCANMATH_GATE", "1"))         # only pages with >= this many OCR lines holding a math symbol ...
SCANMATH_GATE_F = float(os.environ.get("MYNA_SCANMATH_GATE_F", "0"))    # ... and >= this share of the page's lines are searched for formulas
_MATH_SYM = set("=±∫√∑∏≤≥∞∂∇πθαβγδλμσφωΔΣΠ^→⇒≈≠×÷")
# a scan formula is kept only when it has structure plain text cannot write (fraction, root, script, big operator)
_STRUCT = ("\\frac", "\\sqrt", "^", "_", "\\int", "\\sum", "\\prod", "\\lim", "\\binom", "\\begin")

# ---------------------------------------------------------------- blocks
HEAD_SZ = 1.4             # text layer: a one-line short text block in type >= this x the body size is a heading
FURN_HEAD = 1.5           # text layer: page furniture in type >= this x the body size is a heading (a title)
HEAD_OCR = 1.4            # scans: a one-line short text block of line height >= this x the median is a heading
HEAD_SHORT = 5            # scans: a lone text line of at most this many words (a section label) is a heading
FURN_OCR = 1.5            # scans: page furniture of line height >= this x the median is a heading
MATH_WIN = 300            # blocks longer than this many characters: only their math-looking lines go to the math reader

# pdfium documents this process has open (the library is reset only when none is)
_OPEN_DOCS = [0]


_TR = re.compile(r"<tr>(.*?)</tr>", re.S)
_CELL = re.compile(r"<t[dh]([^>]*)>")
_COLSPAN = re.compile(r'colspan="(\d+)"')


LIST_TABLES = os.environ.get("MYNA_LIST_TABLES", "1") == "1"   # a "table" that is a bullet / numbered list stays a list
MARKS = os.environ.get("MYNA_MARKS", "1") == "1"
MARKS_IMG_DIRECT = os.environ.get("MYNA_MARKS_IMG_DIRECT", "0") == "1"
MARKS_SCAN = os.environ.get("MYNA_MARKS_SCAN", "0") == "1"   # 12-14: user chose text-layer marks only (scan path off)   # 12-14: strikeout / underline marks (vendored shrike) when shrike.json is in the model folder
_MARK = re.compile(r"^\s*([•·▪●○■□◆◇►▶➢➤✓✔\-–—*»«&e]|\(?\d{1,2}[.)、．]|\(\d{1,2}\)|[①-⑳]|[A-Ha-h][.)、．]|\([A-Ha-h]\)|[一二三四五六七八九十]+[、.．])\s*$")


def _list_table(html: str) -> bool:
    """A table read from a bullet / numbered list, an outline or an exercise list: at most 3 columns, list markers
    (bullets, 1. (1) ① A. 一、 - not bare row numbers) in the first column of >= 70% of its rows, prose (>= 20 characters
    on average) in the last."""
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S)
    cells = [[_html.unescape(re.sub(r"<[^>]+>", " ", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)] for r in rows]
    cells = [c for c in cells if any(c)]
    if not cells or max(len(c) for c in cells) > 3:
        return False
    first = [c[0] for c in cells if len(c) >= 2 and c[0]]   # empty first cells: a list item's continuation lines
    if not first:
        return False
    mark = sum(1 for x in first if _MARK.match(x))
    last = [c[-1] for c in cells if len(c) >= 2]
    prose = sum(len(x) for x in last) / max(1, len(last))
    return mark >= 0.7 * len(first) and prose >= 20


SPARSE_TABLE = os.environ.get("MYNA_SPARSE_TABLE", "0") == "1"
ZAWGYI = os.environ.get("MYNA_ZAWGYI", "1") == "1"   # 12-17 review: Zawgyi-encoded Myanmar fonts are read by OCR
DESKEW_FAST = os.environ.get("MYNA_DESKEW_FAST", "1") == "1"   # 12-17 review: deskew scores 100k ink points, not 400k
TAB_STACK = os.environ.get("MYNA_TAB_STACK", "0") == "1"   # 12-17 review: table blocks stacked directly on each other are one table
FORMDET_CUE = os.environ.get("MYNA_FORMDET_CUE", "1") == "1"   # 12-17 review: formula detector only on pages with >= 1 math cue
# 12-17 25e fix: a table block in which every row is ONE detected text line (columns only from splitting lines at spaces) is a
# run of lines (name lists / word grids), not a table -> text, like a single-column table.  Rows: segments grouped by y overlap.
TAB_ROWSEG = os.environ.get("MYNA_TAB_ROWSEG", "1") == "1"
TAB_ROWSEG_MIN = int(os.environ.get("MYNA_TAB_ROWSEG_MIN", "2"))   # rows needed before the rule applies
# 12-05: a table block lying in a ruled grid takes every segment inside the grid (WordGraph often marks only pieces of a
# big ruled table, which then read as one column and become text: ODB full_line tables, 22 of the 35 vs Indra 1.2.0)
GRID_GROW = os.environ.get("MYNA_GRID_GROW", "1") == "1"


def _grid_regions(hr, vr, unit, min_h=3, min_v=3, min_x=6) -> list:
    """Connected sets of crossing horizontal / vertical rules with >= min_h / min_v rules and >= min_x crossings:
    [(x0, y0, x1, y1)] page px."""
    nh, nv = len(hr), len(vr)
    if nh < min_h or nv < min_v:
        return []
    tol = max(0.6 * unit, 3.0)
    H = np.asarray(hr, np.float32); V = np.asarray(vr, np.float32)
    vx = (V[:, 0] + V[:, 2]) / 2; hy = (H[:, 1] + H[:, 3]) / 2
    cross = (vx[None, :] >= H[:, None, 0] - tol) & (vx[None, :] <= H[:, None, 2] + tol) & \
            (hy[:, None] >= V[None, :, 1] - tol) & (hy[:, None] <= V[None, :, 3] + tol)
    par = list(range(nh + nv))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for i, j in zip(*np.nonzero(cross)):
        par[f(int(i))] = f(nh + int(j))
    comp = {}
    for k in range(nh + nv):
        comp.setdefault(f(k), []).append(k)
    out = []
    for ks in comp.values():
        hi = [k for k in ks if k < nh]; vi = [k - nh for k in ks if k >= nh]
        if len(hi) < min_h or len(vi) < min_v or int(cross[np.ix_(hi, vi)].sum()) < min_x:
            continue
        R = np.concatenate([H[hi], V[vi]])
        out.append((float(R[:, 0].min()), float(R[:, 1].min()), float(R[:, 2].max()), float(R[:, 3].max())))
    return out


def _sparse_table(html: str) -> bool:
    """A "table" with fewer than two columns holding text in >= 25% of its rows (a slide's bullets beside a figure, a
    paragraph run with a stray label): one column of content, not a table."""
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S)
    grid = []
    for r in rows:
        row = []
        for attrs, c in re.findall(r"<t[dh]([^>]*)>(.*?)</t[dh]>", r, re.S):
            m = _COLSPAN.search(attrs)
            txt = _html.unescape(re.sub(r"<[^>]+>", " ", c)).strip()
            row += [txt] + [""] * ((int(m.group(1)) if m else 1) - 1)
        if any(row):
            grid.append(row)
    if len(grid) < 2:
        return False
    ncol = max(len(r) for r in grid)
    dense = sum(1 for j in range(ncol) if sum(1 for r in grid if j < len(r) and r[j]) >= 0.25 * len(grid))
    return dense < 2


def _stack_tables(blocks, segs):
    """Table blocks that sit directly on top of each other (x extents overlapping >= 60 % of the narrower, vertical gap
    <= 2.5 median line heights, no other block in the gap) are one table split by the layout: merge them."""
    tabs = sorted([b for b in blocks if b.label == "table"], key=lambda b: float(b.box[1]))
    if len(tabs) < 2:
        return blocks
    others = [b for b in blocks if b.label != "table"]
    hs = [float(segs[i].box[3] - segs[i].box[1]) for b in tabs for i in b.segs]
    lh = float(np.median(hs)) if hs else 10.0
    merged = [tabs[0]]
    for b in tabs[1:]:
        a = merged[-1]
        ax0, ay0, ax1, ay1 = (float(v) for v in a.box[:4]); bx0, by0, bx1, by1 = (float(v) for v in b.box[:4])
        ov = min(ax1, bx1) - max(ax0, bx0)
        gap = by0 - ay1
        between = any(float(o.box[1]) < by0 and float(o.box[3]) > ay1 and min(float(o.box[2]), max(ax1, bx1)) > max(float(o.box[0]), min(ax0, bx0))
                      for o in others)
        if ov >= 0.6 * min(ax1 - ax0, bx1 - bx0) and gap <= 2.5 * lh and not between:
            merged[-1] = Block("table", list(a.segs) + list(b.segs),
                               np.array([min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)], np.float32))
        else:
            merged.append(b)
    if len(merged) == len(tabs):
        return blocks
    return others + merged


def _one_line_rows(segs, ids) -> bool:
    """True when the block's segments form >= TAB_ROWSEG_MIN rows and no row holds two segments side by side."""
    bs = sorted((segs[i].box for i in ids), key=lambda b: (b[1] + b[3]) / 2)
    rows = []
    for b in bs:
        h = max(float(b[3] - b[1]), 1.0)
        for r in rows:
            ov = min(float(b[3]), r[1]) - max(float(b[1]), r[0])
            if ov > 0.5 * min(h, r[1] - r[0]):
                r[2] += 1; r[0] = min(r[0], float(b[1])); r[1] = max(r[1], float(b[3])); break
        else:
            rows.append([float(b[1]), float(b[3]), 1])
    return len(rows) >= TAB_ROWSEG_MIN and all(r[2] == 1 for r in rows)


def _table_columns(html: str) -> int:
    """The widest row of a table's HTML, in grid columns (colspans counted)."""
    best = 0
    for tr in _TR.findall(html):
        n = 0
        for attrs in _CELL.findall(tr):
            m = _COLSPAN.search(attrs)
            n += int(m.group(1)) if m else 1
        best = max(best, n)
    return best


def limit_threads(threads: int) -> None:
    """Hold OpenCV and the numpy maths libraries (OpenBLAS / OpenMP) to `threads` as well: by default
    each starts one thread per core, so several converters side by side oversubscribe the CPU.
    MYNA_LIMIT_THREADS=0 skips."""
    if os.environ.get("MYNA_LIMIT_THREADS", "1") == "0":
        return
    cv2.setNumThreads(threads)
    try:
        from threadpoolctl import threadpool_limits   # optional dependency
        threadpool_limits(threads)
    except ImportError:
        pass


def is_pdf(path: str) -> bool:
    """The file starts with the PDF signature (whatever its name)."""
    with open(path, "rb") as f:
        return f.read(5) == b"%PDF-"


def image_dpi(path: str) -> float:
    """The resolution an image file declares (pixels per inch), or 0 when it declares none or Pillow is missing."""
    try:
        from PIL import Image   # optional dependency

        with Image.open(path) as im:
            d = im.info.get("dpi")
        return float(d[0]) if d and float(d[0]) > 1 else 0.0
    except Exception:  # noqa: BLE001  no Pillow, or a format it cannot open: unknown
        return 0.0


def _png_has_alpha(path: str) -> bool:
    """A PNG whose colour type carries an alpha channel (gray + alpha or RGBA), from its IHDR header."""
    with open(path, "rb") as f:
        head = f.read(26)
    return len(head) == 26 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[25] in (4, 6)


def _over_white(path: str) -> np.ndarray | None:
    """A PNG with transparency composited over white paper, as gray uint8; None when it is fully opaque (the
    plain grayscale read then gives the same pixels)."""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[2] != 4:
        return None
    top = 65535.0 if im.dtype == np.uint16 else 255.0
    a = im[..., 3:4].astype(np.float32) / top
    if float(a.min()) >= 1.0:
        return None
    bgr = im[..., :3].astype(np.float32) * a + top * (1.0 - a)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) * (255.0 / top)
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def _tiff_frames(path: str) -> list[np.ndarray] | None:
    """The pages of a multi-page TIFF as gray uint8 images (Pillow); None for anything else."""
    with open(path, "rb") as f:
        if f.read(4) not in (b"II*\x00", b"MM\x00*"):
            return None
    try:
        from PIL import Image, ImageSequence   # optional dependency

        with Image.open(path) as im:
            if getattr(im, "n_frames", 1) < 2:
                return None
            return [np.array(fr.convert("L")) for fr in ImageSequence.Iterator(im)]
    except ImportError:
        return None


MALLOPT = os.environ.get("MYNA_MALLOPT", "1") == "1"


def _mallopt() -> None:
    """11-29 speed: glibc keeps freed large blocks for reuse (mmap threshold 256 MB, trim threshold 512 MB) instead of returning
    every page's big temporaries to the kernel and faulting them in again (page faults 3816 -> 2611 per page, system time 13 -> 7 ms
    per page).  Nothing else changes; other C libraries are left alone."""
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(-3, 256 << 20)   # M_MMAP_THRESHOLD
        libc.mallopt(-1, 512 << 20)   # M_TRIM_THRESHOLD
    except (OSError, AttributeError):
        pass


def read_image(path: str) -> np.ndarray:
    """An image file as gray uint8 [H, W]: OpenCV, or Pillow for formats OpenCV does not read (GIF, ...).
    A transparent PNG is composited over white.  Raises ValueError when neither reads it."""
    gray = _over_white(path) if _png_has_alpha(path) else None
    if gray is None:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        try:
            from PIL import Image   # optional dependency, only for the formats OpenCV lacks

            with Image.open(path) as im:
                gray = np.array(im.convert("L"))
        except Exception:  # noqa: BLE001  whatever Pillow fails with, the file is not a readable image
            gray = None
    if gray is None:
        raise ValueError(f"{path}: not a PDF or a readable image")
    return gray


def _bad_char(c: str) -> bool:
    if c == "�":
        return True
    cat = unicodedata.category(c)
    return cat in ("Co", "Cn") or (cat == "Cc" and c not in "\t\r\n")


def _unmapped(c: str) -> bool:
    return c == "\x00" or _bad_char(c)


def _math_line(text: str) -> bool:
    """An OCR line that may hold a formula: not a paragraph, with a math symbol."""
    return len(text) < 200 and any(c in _MATH_SYM for c in text)


ZH_TWOPASS = os.environ.get("MYNA_ZH_TWOPASS", "0") != "0"   # with wordgraph_zh: also the space-split table pass
ZH_TABLES = os.environ.get("MYNA_ZH_TABLES", "union")   # with wordgraph_zhtab: "union" (its tables added) | "tab" (only its tables)
PASS2_GATE = os.environ.get("MYNA_PASS2_GATE", "0") == "1"   # 12-01: OFF (gate dropped 11 ODB tables, TEDS -0.15); 11-30: skip the extra layout passes on pages whose first pass found no table

HSCALE_MUL = float(os.environ.get("MYNA_HSCALE_MUL", "1"))
DUALPOL = os.environ.get("MYNA_DUALPOL", "1") == "1"   # 12-04 experiment (wip/mynan21sP): dual-polarity re-read of textured mid-ground lines
DUALPOL_LIGHT = float(os.environ.get("MYNA_DUALPOL_LIGHT", "0.03"))
DUALPOL_GAIN = float(os.environ.get("MYNA_DUALPOL_GAIN", "0.05"))
HEAD_SHORT_ON = os.environ.get("MYNA_HEAD_SHORT", "0") != "0"   # scans: a lone short line of words is a heading
TALL_MUL = float(os.environ.get("MYNA_TALL_MUL", "1.3"))   # crop height x this for the experts in route.TALL_KEYS
GUTTERS = os.environ.get("MYNA_GUTTERS", "1") != "0"   # cut detected lines at column gutters (detect.split_gutters)


SCANMATH_BANDS = os.environ.get("MYNA_SCANMATH_BANDS", "lines")   # "lines": one band per math OCR line (merged when they overlap); "gap": vertical-gap bands
SCANMATH_CJKLINE = os.environ.get("MYNA_SCANMATH_CJKLINE", "1") == "1"   # CJK pages: skip CJK lines, not the page
SCANMATH_BAND_PAD = (1.0, 0.45)   # a line's band: its box padded by these many line heights (x, y)


RTL_MIRROR = float(os.environ.get("MYNA_RTL_MIRROR", "0.55"))   # 2026-11-24: RTL pages take block labels from a mirrored layout pass (0: off)


def _rtl_letters(segs) -> float:
    n = r = 0
    for sg in segs:
        if sg.text.isascii():   # 11-30 night: no ASCII letter is in the RTL ranges -- only the count (the same n and r)
            n += sum(map(str.isalpha, sg.text))
            continue
        for c in sg.text:
            if c.isalpha():
                n += 1
                o = ord(c)
                r += 0x0590 <= o <= 0x08FF or 0xFB1D <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF
    return r / max(1, n)


def _mirror_box(b, W):
    b = np.array(b, np.float32, copy=True)
    x0, x1 = float(b[0]), float(b[2])
    b[0], b[2] = W - x1, W - x0
    return b


def _mirror_seg(sg, W):
    from dataclasses import replace as _rp
    mb = lambda b: _mirror_box(b, W)  # noqa: E731
    return _rp(sg, box=mb(sg.box), words=[(mb(wb), wt) for wb, wt in sg.words],
               wloose=[mb(l) for l in sg.wloose],
               wspaced=None if sg.wspaced is None else [(mb(wb), wt) for wb, wt in sg.wspaced])


def _cjk_share(text: str) -> float:
    n = sum(not c.isspace() for c in text)
    return sum(1 for c in text if 0x3040 <= ord(c) <= 0x9FFF or 0xAC00 <= ord(c) <= 0xD7AF) / max(1, n)


def _line_bands(segs, T, rules, unit):
    """Glyph bands from the OCR lines that hold a math symbol: each line's box, padded (SCANMATH_BAND_PAD), limited to
    the line's own x range so a column's neighbour does not join; boxes that overlap (a fraction's numerator, bar and
    denominator lines) are merged.  A glyph / rule goes to the band holding its centre.  -> [[glyph ids, -1 - rule ids]]"""
    px, py = SCANMATH_BAND_PAD
    boxes = []
    for sg in segs:
        if _math_line(sg.text):
            h = float(sg.box[3] - sg.box[1]) or unit
            boxes.append([float(sg.box[0]) - px * h, float(sg.box[1]) - py * h, float(sg.box[2]) + px * h, float(sg.box[3]) + py * h])
    boxes.sort(key=lambda b: b[1])
    merged = []
    for b in boxes:
        for m in merged:
            if b[0] < m[2] and m[0] < b[2] and b[1] < m[3] and m[1] < b[3]:
                m[0], m[1], m[2], m[3] = min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])
                break
        else:
            merged.append(list(b))
    out = []
    cx, cy = (T[:, 0] + T[:, 2]) / 2, (T[:, 1] + T[:, 3]) / 2
    taken = np.zeros(len(T), bool)
    for x0, y0, x1, y1 in merged:
        ids = [int(i) for i in np.nonzero((cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1) & ~taken)[0]]
        taken[ids] = True
        rid = [-1 - k for k, r in enumerate(rules) if x0 <= (r[0] + r[2]) / 2 <= x1 and y0 <= (r[1] + r[3]) / 2 <= y1]
        if ids:
            out.append(ids + rid)
    return out

STAMP_TURN = os.environ.get("MYNA_STAMP_TURN", "1") == "1"
STAMP_IMAGE, STAMP_CHARS = 0.5, 400   # image share of the page, visible layer characters (see Converter._pdf_page)
STRAY_HAN = os.environ.get("MYNA_STRAY_HAN", "1") == "1"
STRAY_HAN_SHARE, STRAY_HAN_MIN = 0.03, 200   # Han / kana under this share of a page's OCR letters (with >= MIN letters) are stray


def _han(c: str) -> bool:
    o = ord(c)
    return 0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FA1F


# 11-30 night: the same character set as _han, for whole strings at C speed (count / search / removal)
_HAN_RE = re.compile("[\u3040-\u30FF\u3400-\u9FFF\uF900-\uFAFF\U00020000-\U0002FA1F]")


def _stray_han_page(segs) -> bool:
    """A page with almost no Han / kana, counted over all its lines (text layer and OCR: a hybrid page's text is
    mostly in its layer), but with some in its OCR lines."""
    han = sum(len(_HAN_RE.findall(sg.text)) for sg in segs)
    if not han:   # (pure function: the letter count is only needed on a page with Han / kana)
        return False
    ocr_han = any(_HAN_RE.search(sg.text) for sg in segs if sg.source == "ocr")
    letters = sum(sum(map(str.isalpha, sg.text)) for sg in segs)
    return bool(han) and ocr_han and letters >= STRAY_HAN_MIN and han < STRAY_HAN_SHARE * letters


def _drop_stray_han(segs) -> list:
    """OCR lines of a page with almost no Han / kana (a Latin, Cyrillic, Korean ... page): those characters are misreads
    of garbled cells, charts or logos (a script the page does not use); they are dropped from the OCR lines."""
    if not _stray_han_page(segs):
        return segs
    out = []
    for sg in segs:
        if sg.source != "ocr" or not _HAN_RE.search(sg.text):
            out.append(sg); continue
        t = re.sub(r"\s{2,}", " ", _HAN_RE.sub("", sg.text)).strip()
        if not t:
            continue
        ws = [(b, _HAN_RE.sub("", w)) for b, w in sg.words]
        out.append(replace(sg, text=t, words=[(b, w) for b, w in ws if w]))
    return out

class _HiRes:
    """12-14 Q5: the page re-rendered at its scan's own resolution (capped at MATHV1_HIRES dpi), made on first use only
    (pages with a display-math box to read).  get() -> (gray, factor vs the page image) or None when the scan is not
    at least 1.25 x sharper than the page image."""
    def __init__(self, pdf, index, shape):
        self.pdf, self.index, self.shape, self.val, self.done, self.angle = pdf, index, shape, None, False, 0.0

    def get(self):
        if self.done:
            return self.val
        self.done = True
        try:
            page = self.pdf[self.index]
        except Exception:
            return None
        try:
            w_pt, h_pt = page.get_size()
            ndpi = 0.0
            for o in page.get_objects(max_depth=1):
                if o.type != pdfium.raw.FPDF_PAGEOBJ_IMAGE:
                    continue
                l_, b_, r_, t_ = o.get_pos()
                if (r_ - l_) * (t_ - b_) < 0.3 * w_pt * h_pt:
                    continue
                md = o.get_metadata()
                ndpi = max(ndpi, min(float(md.horizontal_dpi), float(md.vertical_dpi)))
            s2 = min(MATHV1_HIRES, ndpi) / 72.0
            s2 = min(s2, math.sqrt(40e6 / max(w_pt * h_pt, 1.0)))
            f = s2 * w_pt / max(1, self.shape[1])
            if f < 1.25:
                return None
            bmp = page.render(scale=s2, grayscale=True, draw_annots=True)
            try:
                g = np.array(bmp.to_numpy(), copy=True)
            finally:
                bmp.close()
            if g.ndim == 3:
                g = g[..., 0]
            if self.angle:   # the page image was deskewed: the same turn about the centre
                Hh, Wh = g.shape
                M = cv2.getRotationMatrix2D((Wh / 2, Hh / 2), self.angle, 1.0)
                g = cv2.warpAffine(g, M, (Wh, Hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            self.val = (g, g.shape[1] / float(self.shape[1]))
        except Exception:
            self.val = None
        finally:
            page.close()
        return self.val

def _longest_run(row: np.ndarray) -> int:
    if not row.any():
        return 0
    d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    st_, en_ = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return int((en_ - st_).max())


def _math_pieces(ink: np.ndarray, lines: list) -> list:
    """12-14 Q5: a display box holding several equations -> pieces [(x0, y0, x1, y1)] in box pixels (>= 2), else [].
    ink: the box's ink (0..1); lines: the box's OCR line boxes in box pixels (row evidence: the line finder already separates
    rows that touch at scan resolution).  Columns: full-height empty column runs >= 1.5 x the line height.  Rows inside a column:
    OCR lines clustered by vertical overlap; between two clusters the cut is the profile minimum, taken only when it is
    <= 0.35 x the median row peak and no long horizontal run (fraction bar, rule, radical vinculum) lies between the row centres.
    Pieces are tight ink boxes, column-major."""
    b = ink > 0.5
    h, w = b.shape
    if h < 12 or w < 12 or len(lines) < 2:
        return []
    mh = float(np.median([l_[3] - l_[1] for l_ in lines]))
    if mh < 4:
        return []
    colink = b.any(0)
    cuts, x = [], 0
    while x < w:
        if not colink[x]:
            s0 = x
            while x < w and not colink[x]:
                x += 1
            if s0 > 0 and x < w and x - s0 >= max(1.5 * mh, 0.04 * w):
                cuts.append((s0, x))
        else:
            x += 1
    cols, prev = [], 0
    for s0, e0 in cuts:
        cols.append((prev, s0)); prev = e0
    cols.append((prev, w))
    pieces = []
    for c0, c1 in cols:
        sub = b[:, c0:c1]
        ls = sorted((l_ for l_ in lines if c0 <= (l_[0] + l_[2]) / 2 < c1), key=lambda l_: (l_[1] + l_[3]) / 2)
        clusters = []
        for l_ in ls:
            if clusters:
                t0, t1 = clusters[-1]
                ov = min(t1, l_[3]) - max(t0, l_[1])
                if ov > 0.5 * min(t1 - t0, l_[3] - l_[1]):
                    clusters[-1] = (min(t0, l_[1]), max(t1, l_[3]))
                    continue
            clusters.append((l_[1], l_[3]))
        prof = np.convolve(sub.sum(1).astype(np.float32), np.ones(3, np.float32) / 3, mode="same")
        bounds = [0]
        tall = []
        if len(clusters) >= 2:   # glyphs taller than a row (integral signs, braces, big delimiters, rows touching)
            n_, _, cst, _ = cv2.connectedComponentsWithStats(sub.astype(np.uint8), connectivity=8)
            tall = [(int(cst[i, 1]), int(cst[i, 1] + cst[i, 3])) for i in range(1, n_) if cst[i, 3] >= 1.2 * mh]
        if len(clusters) >= 2:
            peak = float(np.median([prof[max(0, int(t0)):max(int(t0) + 1, int(t1))].max() for t0, t1 in clusters]))
            for (a0, a1), (b0, b1) in zip(clusters, clusters[1:]):
                ca, cb = int(max(0, (a0 + a1) / 2)), int(min(h, (b0 + b1) / 2))
                if cb - ca < 3:
                    continue
                cut = ca + int(np.argmin(prof[ca:cb]))
                if prof[cut] > 0.35 * peak:
                    continue
                if max(_longest_run(sub[y_]) for y_ in range(ca, cb)) >= 1.2 * mh:
                    continue   # a fraction bar / rule / vinculum between the rows
                if any(t0 <= ca and t1 >= cb for t0, t1 in tall):
                    continue   # one glyph spans both rows
                bounds.append(cut)
        bounds.append(h)
        for r0, r1 in zip(bounds, bounds[1:]):
            cell = sub[r0:r1]
            ys, xs = np.nonzero(cell.any(1))[0], np.nonzero(cell.any(0))[0]
            if ys.size == 0 or ys[-1] - ys[0] < 3:
                continue
            pieces.append((c0 + int(xs[0]), r0 + int(ys[0]), c0 + int(xs[-1]) + 1, r0 + int(ys[-1]) + 1))
    return pieces if len(pieces) >= 2 else []

class Converter:
    """Converts PDFs and images with the models in one folder.

        conv = Converter("myna_models", threads=4)
        for index, page in conv.convert("paper.pdf"):
            print(page.html)

    Required models: det.onnx and a recognizer (rec.onnx + meta.json, or the routed per-script set).
    Optional, each enabling its stage when present: refine.onnx (line geometry), orient.onnx
    (orientation net), wordgraph.onnx / wordgraph_tab.onnx (layout and tables), tab.onnx (TabNet tables),
    glyphtree.onnx (math from the text layer), mathdet.onnx (math on scans).
    `threads`: intra-op threads of every model, and of OpenCV / BLAS (limit_threads).

    Concurrency: use one Converter per process and processes, not threads, for parallel work (pdfium is not
    thread-safe).  convert() re-initialises pdfium for each PDF so that a page reads the same whatever was read
    before it in the process; pypdfium2 documents opened outside the Converter must not be kept open across a
    convert() call."""

    def __init__(self, models: str, threads: int = 1):
        global INL_GATE
        if not INL_GATE and os.path.exists(os.path.join(models, "inl_gate.npz")):
            INL_GATE = os.path.join(models, "inl_gate.npz")   # release: the learned inline-math gate ships with the models
        if MALLOPT:
            _mallopt()
        limit_threads(threads)
        m = Path(models)
        self.det = Detector(str(m / "det.onnx"), threads)
        if has_routing(str(m)):   # one recognizer per script group
            self.rec = RoutedRecognizer(str(m), threads)
        else:
            self.rec = Recognizer(str(m / "rec.onnx"), str(m / "meta.json"), threads)
        # 12-04: the L lexicon's word set for hyphen decisions at line / block / cell breaks (render.hyphen_join)
        from . import render as _render
        _lex = getattr(getattr(self.rec, "main", self.rec), "lex", None)
        if _lex is not None and getattr(_lex, "set", None):
            _render.VOCAB = _lex.set
        # crop height of a routed recognizer whose group models read taller crops (0: the standard crop only)
        self.rec_hi = getattr(self.rec, "hi", 0)
        # line-refine net: font-box geometry per line (font-box recognizers only)
        self.refine = Refiner(str(m / "refine.onnx"), threads) if (m / "refine.onnx").exists() else None
        self.onet = None
        if ORIENT_NET and (m / "orient.onnx").exists():
            self.onet = _ortsess(str(m / "orient.onnx"), threads)
        self.tables = TableReader(str(m / "tab.onnx"), threads) if (m / "tab.onnx").exists() else None
        self.order = None   # learned reading order (MYNA_ORDER=learned)
        if L.ORDER == "learned" and (m / "order.onnx").exists():
            from .ordernet import OrderNet
            self.order = OrderNet(str(m / "order.onnx"), threads)
        self.structure = None
        if _lora_exists(str(m / "wordgraph.onnx")):   # 12-02: file, base + adapter, or the multi-task WordGraph
            self.structure = Structure(str(m / "wordgraph.onnx"), threads, tab_ens=self.tables)
        # pages read by OCR in Han / kana script: a layout model trained with such pages (character words), when present
        self.structure_zh = None
        if self.structure is not None and _lora_exists(str(m / "wordgraph_zh.onnx")):
            self.structure_zh = Structure(str(m / "wordgraph_zh.onnx"), threads, tab_ens=self.tables)
        self.structure_zhtab = None
        if (m / "wordgraph_zhtab.onnx").exists():   # Chinese pages: tables from this model, the rest from wordgraph_zh
            self.structure_zhtab = Structure(str(m / "wordgraph_zhtab.onnx"), threads, tab_ens=self.tables)
        self.math = None
        if _lora_exists(str(m / "glyphtree.onnx")):   # 12-02: file, base + adapter, or the source-flagged GlyphTree
            self.math = MathReader(str(m / "glyphtree.onnx"), str(m / "glyphtree.json"), threads)
        self.mathscan = None
        if SCANMATH and self.math is not None and (m / "mathdet.onnx").exists():
            self.mathscan = MathScan(str(m), threads, reader=self.math)
        self.mathv1 = None
        if MATHV1 and all((m / f).exists() for f in ("formdet.onnx", "mathenc.onnx", "mathdec.onnx", "mathv1.json")):
            self.mathv1 = MathV1(str(m), threads)
        self.marks = None   # 12-14: shrike's tree model (strikeout / underline), see _marks
        if MARKS and (m / "shrike.json").exists():
            from .shrike import load_model as _shrike_model
            self.marks = _shrike_model(str(m / "shrike.json"))

    # ----------------------------------------------------------------- OCR
    def ocr_segments(self, gray: np.ndarray, skip=None, lines=None) -> list[Seg]:
        """Detector + recognizer.  skip(box) -> True leaves a line out (already read from the layer);
        `lines`: the detector's lines for this image when already found."""
        lines = self.det(gray) if lines is None else lines
        if GUTTERS:
            lines = split_gutters(gray, lines)
            if GUTTER_ALIGN:
                lines = split_aligned(gray, lines)
            if CHANNELS:
                lines = split_channels(gray, lines)
        if skip is not None:
            lines = [ln for ln in lines if not skip(ln.box)]
        if not lines:
            return []
        if self.refine is not None:
            cH = self.refine(gray, [(ln.centre, ln.H) for ln in lines])
            if HSCALE_MUL != 1.0:   # taller strips around the refined centre line (stacked marks: Lao, Khmer, Telugu)
                cH = [(c, H * HSCALE_MUL) for c, H in cH]
        else:
            cH = [self.rec.line_geometry(ln.centre, ln.H) for ln in lines]
        C.CAND_LOG.clear()   # 12-05: strip_ink logs each line's dual-polarity candidate flag (native first pass)
        if self.rec_hi:   # a group model reads taller crops: cut both from the same strip
            gh = [C.crop_line_geo_hi(gray, c, H, self.rec_hi) for c, H in cH]
            cands = list(C.CAND_LOG) if len(C.CAND_LOG) == len(cH) else None
            geo = [g for g, _ in gh]
            rp = None
            if getattr(self.rec, "rv2", None) is not None:   # 12-22 route_v2: all lines of the page at once
                rp = self.rec.rv2([g[0] for g in geo], np.array([ln.box for ln in lines], np.float32).reshape(-1, 4), gray.shape[::-1])
                if _route_mod.RV2_JUNK > 0:   # non-text lines (logos, rules, art) are dropped before any reader runs
                    kp = np.flatnonzero(rp["nontext"] < _route_mod.RV2_JUNK).tolist()
                    if len(kp) < len(lines):
                        if not kp:
                            return []
                        lines, cH, gh, geo = ([v[k] for k in kp] for v in (lines, cH, gh, geo))
                        cands = [cands[k] for k in kp] if cands is not None else None
                        rp = {n: v[kp] for n, v in rp.items()}
                self.rec.rv2_in = rp
            if TALL_MUL != 1.0 and hasattr(self.rec, "tall"):   # stacked-mark experts read taller strips of their lines
                self.rec.tall = [C.TallHi(gray, c, H * TALL_MUL, self.rec_hi) for c, H in cH]
            if _route_mod.WPAD > 0 and hasattr(self.rec, "wpad"):   # 12-21 night: W experts read wider-padded strips
                self.rec.wpad = ([C.PadHi(gray, c, H, self.rec_hi, _route_mod.WPAD) for c, H in cH],
                                 [C.PadHi(gray, c, H, self.rec_hi, _route_mod.WPAD, TALL_MUL) for c, H in cH])
            reads = self.rec([g[0] for g in geo], hi=[h for _, h in gh])
            if hasattr(self.rec, "tall"):
                self.rec.tall = None
            if hasattr(self.rec, "wpad"):
                self.rec.wpad = None
        else:
            geo = [C.crop_line_geo(gray, c, H) for c, H in cH]
            cands = list(C.CAND_LOG) if len(C.CAND_LOG) == len(cH) else None
            reads = self.rec([g[0] for g in geo])
        srcs = getattr(self.rec, "last_src", None) or [None] * len(reads)
        if len(srcs) != len(reads):
            srcs = [None] * len(reads)
        alts = getattr(self.rec, "last_alt", None) or {}
        clay = getattr(self.rec, "last_clay", None) or {}
        self._hwp = getattr(self.rec, "last_hwp", None)   # 2026-11-26: the handwriting gate's page score (None: no gate)
        if DUALPOL and reads:
            reads, srcs, alts, geo = self._dual_polarity(gray, cH, reads, list(srcs), dict(alts), geo, cands)
        self._ocr_geo = {10_000 + k: (g[0], g[1], g[2], ln.box.copy(), srcs[k]) for k, (ln, g) in enumerate(zip(lines, geo))}
        out = []
        for k, (ln, (crop, x0, sx), (text, conf, xs)) in enumerate(zip(lines, geo, reads)):
            # Known issue: stripping the text without its character positions makes _ocr_words fall back to one box
            # for the whole line.  Aligning them is right for the word boxes but shifts the layout model's input
            # (block labels measurably worse); fix together with the next layout-model retraining.
            text = text.strip() if text else ""
            if not text or conf < MIN_CONF:
                continue
            spaced = _ocr_words(text, xs, x0, sx, ln.box, ideographs=False) if any(_ideograph(ch) for ch in text) else None
            out.append(Seg(text=text, box=ln.box.copy(), size=float(ln.H), source="ocr", conf=conf,
                           words=_ocr_words(text, xs, x0, sx, ln.box), wspaced=spaced, line=10_000 + k, hw=srcs[k] == "H"))
            if k in alts and alts[k] is not None and alts[k][0] and alts[k][0].strip():
                at, ac, axs = alts[k]
                out[-1].alt = (at.strip(), _ocr_words(at.strip(), axs, x0, sx, ln.box))
                out[-1].alt_conf = float(ac)
            if k in clay and clay[k] is not None and clay[k][0] and clay[k][0].strip():
                ct, _cc, cxs = clay[k]; ct = ct.strip()
                csp = _ocr_words(ct, cxs, x0, sx, ln.box, ideographs=False) if any(_ideograph(ch) for ch in ct) else None
                out[-1].clay = (ct, _ocr_words(ct, cxs, x0, sx, ln.box), csp, float(_cc))
        return out

    def _dual_polarity(self, gray, cH, reads, srcs, alts, geo, cands=None):
        """12-04: lines whose strip may be light type on a TEXTURED mid ground (median >= DARK_MEDIAN, a light tail, but
        dark pixels too, so crop._light_on_mid does not fire) are read again with the strip flipped; the flipped reading
        is kept when its confidence beats the first by DUALPOL_GAIN.  Strips the old rule already flips are not touched."""
        if cands is not None:   # 12-05: flags from the first pass (native/straighten.c), no second straighten
            cand = [k for k, f in enumerate(cands) if f]
        else:
            cand = []
        for k, (c, H) in enumerate(cH if cands is None else []):
            st = C.straighten(gray, c, H)
            if st.dtype != np.uint8 or st.size < 64:
                continue
            h = np.bincount(st.ravel(), minlength=256); n = st.size
            med = int(np.searchsorted(np.cumsum(h), n // 2))
            if med < C.DARK_MEDIAN:
                continue
            dark = float(h[:max(0, med - 40)].sum()) / n; light = float(h[min(256, med + 41):].sum()) / n
            if light >= DUALPOL_LIGHT and dark >= 0.005:
                cand.append(k)
        if not cand:
            return reads, srcs, alts, geo
        keep = (getattr(self.rec, "last_src", None), getattr(self.rec, "last_alt", None), getattr(self.rec, "last_hwp", None))
        C.FORCE_FLIP[0] = True
        try:
            sub = [cH[k] for k in cand]
            if self.rec_hi:
                gh = [C.crop_line_geo_hi(gray, c, H, self.rec_hi) for c, H in sub]
                geo2 = [g for g, _ in gh]
                if TALL_MUL != 1.0 and hasattr(self.rec, "tall"):
                    self.rec.tall = [C.TallHi(gray, c, H * TALL_MUL, self.rec_hi) for c, H in sub]
                r2 = self.rec([g[0] for g in geo2], hi=[h for _, h in gh])
                if hasattr(self.rec, "tall"):
                    self.rec.tall = None
            else:
                geo2 = [C.crop_line_geo(gray, c, H) for c, H in sub]
                r2 = self.rec([g[0] for g in geo2])
        finally:
            C.FORCE_FLIP[0] = False
        s2 = getattr(self.rec, "last_src", None) or [None] * len(r2)
        a2 = getattr(self.rec, "last_alt", None) or {}
        self.rec.last_src, self.rec.last_alt, self.rec.last_hwp = keep
        reads = list(reads); geo = list(geo); won = 0
        for j, k in enumerate(cand):
            t1, c1 = reads[k][0], reads[k][1]
            t2, c2 = r2[j][0], r2[j][1]
            if t2 and t2.strip() and c2 > (c1 if t1 and t1.strip() else -1.0) + DUALPOL_GAIN:
                reads[k] = r2[j]; geo[k] = geo2[j]; won += 1
                srcs[k] = s2[j] if j < len(s2) else None
                if j in a2:
                    alts[k] = a2[j]
                else:
                    alts.pop(k, None)
        self.dualpol_stats = (len(cand), won)
        return reads, srcs, alts, geo

    def _scan_glyphs(self, gray: np.ndarray, segs: list, unit: float):
        """The math glyph detector on full-width strips around the OCR lines with a math symbol (+- SCANMATH_PAD
        line heights, so a fraction's numerator / denominator lines come along) rather than the whole page.
        Glyphs and rules are kept where their centre lies in the strip (a glyph cut at a strip edge belongs to
        the next strip).  -> (Glyphs, rules [N, 4])."""
        H, W = gray.shape
        iv = []
        for sg in segs:
            if _math_line(sg.text):
                h = float(sg.size) or unit
                iv.append([max(0.0, float(sg.box[1]) - SCANMATH_PAD * h), min(float(H), float(sg.box[3]) + SCANMATH_PAD * h)])
        iv.sort()
        strips = []
        for a0, a1 in iv:
            if strips and a0 <= strips[-1][1]:
                strips[-1][1] = max(strips[-1][1], a1)
            else:
                strips.append([a0, a1])
        parts, rules = [], []
        m = 0.5 * unit
        for a0, a1 in strips:
            y0, y1 = int(max(0, a0 - m)), int(min(H, a1 + m))
            g, r = self.mathscan.glyphs(gray[y0:y1], unit)
            keep = [i for i in range(len(g)) if a0 <= (float(g.tight[i, 1]) + float(g.tight[i, 3])) / 2 + y0 < a1]
            if keep:
                t = g.tight[keep].copy(); t[:, [1, 3]] += y0
                o = g.origin[keep].copy(); o[:, 1] += y0
                parts.append(([g.text[i] for i in keep], [g.font[i] for i in keep], g.flags[keep], g.size[keep], t, o, g.score[keep]))
            for q in r:
                if a0 <= (float(q[1]) + float(q[3])) / 2 + y0 < a1:
                    rules.append([q[0], q[1] + y0, q[2], q[3] + y0])
        if not parts:
            return (Glyphs(text=[], font=[], flags=np.zeros(0, np.int32), size=np.zeros(0, np.float32), tight=np.zeros((0, 4), np.float32),
                           origin=np.zeros((0, 2), np.float32), generated=np.zeros(0, bool), invisible=np.zeros(0, bool)),
                    np.array(rules, np.float32).reshape(-1, 4))
        txt = [c for p_ in parts for c in p_[0]]; fnt = [c for p_ in parts for c in p_[1]]
        T = np.concatenate([p_[4] for p_ in parts]); O = np.concatenate([p_[5] for p_ in parts])
        order = sorted(range(len(txt)), key=lambda i: (float(T[i, 0]), float(T[i, 1])))
        n = len(order)
        g = Glyphs(text=[txt[i] for i in order], font=[fnt[i] for i in order],
                   flags=np.concatenate([p_[2] for p_ in parts])[order], size=np.concatenate([p_[3] for p_ in parts])[order],
                   tight=T[order], origin=O[order], generated=np.zeros(n, bool), invisible=np.zeros(n, bool),
                   score=np.concatenate([p_[6] for p_ in parts])[order])
        return g, np.array(rules, np.float32).reshape(-1, 4)

    def _scan_math_v1(self, gray: np.ndarray, segs: list, layer_cover=None, hires=None) -> list:
        """12-15 24c: the formula-region detector pass (_scan_math_v1_core), then the display proposer."""
        out = self._scan_math_v1_core(gray, segs, layer_cover, hires)
        if MATHV1_PROPOSE and self.mathv1 is not None:
            out = self._propose_display(gray, out, layer_cover)
        return out

    def _propose_display(self, gray: np.ndarray, segs: list, layer_cover=None) -> list:
        """12-15 24c: on a math-heavy page (an accepted display formula, or >= PROP_CUES math cues in its OCR text), OCR lines
        the detector did not box that look like display math -- starting with '=' / '\u2234' with a cue, or >= 2 cues -- and are
        not prose (< half of their 3+-letter words in the L lexicon) and are centred or short, are read by the crop reader;
        a confident math read (same floor and math_content as the detector's boxes) replaces the line by a $$latex$$ segment."""
        import collections as _co
        H, W = gray.shape
        st = _co.Counter()
        ocr = [k for k, sg in enumerate(segs) if sg.source == "ocr" and sg.text]
        ndisp = sum(1 for k in ocr if "$$" in segs[k].text)
        cue_set = _MATH_CUES | set("+^\u221a\u222b\u2211")
        cues = sum(1 for k in ocr for ch in segs[k].text if ch in cue_set)
        if not ndisp and cues < PROP_CUES:
            return segs
        wide = [segs[k].box for k in ocr if "$" not in segs[k].text]
        if not wide:
            return segs
        ws_ = sorted(float(b[2] - b[0]) for b in wide); wmax = ws_[-1]
        longl = [b for b in wide if float(b[2] - b[0]) >= 0.5 * wmax]
        cx0 = float(_fmedian([float(b[0]) for b in longl])); cx1 = float(_fmedian([float(b[2]) for b in longl]))
        colw = max(1.0, cx1 - cx0); colc = (cx0 + cx1) / 2
        lex = getattr(getattr(getattr(self.rec, "main", None), "lex", None), "set", None)
        cand = []
        for k in ocr:
            sg = segs[k]; t = sg.text.strip()
            if "$" in t or len(t) < 2 or _EQ_LABEL.match(t):
                continue
            nc = sum(1 for ch in t if ch in cue_set)
            eq = t[:1] in ("=", "\u2234")
            if not ((eq and nc >= 1) or nc >= 2):
                continue
            words = [w.strip(".,;:!?'\"()[]") for w in t.split()]
            words = [w for w in words if len(w) >= 3 and w.isalpha()]
            if lex is not None and len(words) >= 3 and sum(w.lower() in lex for w in words) >= 0.5 * len(words):
                st["prose"] += 1; continue
            b = sg.box; wd = float(b[2] - b[0])
            centred = abs((float(b[0]) + float(b[2])) / 2 - colc) < 0.08 * colw and wd < 0.8 * colw
            if not (centred or wd < 0.6 * colw):
                continue
            if layer_cover is not None and layer_cover(tuple(float(v) for v in b[:4])):
                continue
            cand.append(k)
        new = {}
        for k in cand[:PROP_MAX]:
            sg = segs[k]; b = sg.box; h = float(b[3] - b[1])
            m_ = MATHV1_MARGIN * max(h, 4.0)
            crop = gray[max(0, int(b[1] - m_)):min(H, int(b[3] + m_)), max(0, int(b[0] - m_)):min(W, int(b[2] + m_))]
            if crop.size < 64:
                continue
            latex, conf, _ = self.mathv1.read(crop, C.ink_map)
            st["read"] += 1
            if not latex or conf < MATHV1_CONF or not _v1_math(latex) or _inline_plain(latex):
                continue
            bx = np.array([float(b[0]), float(b[1]), float(b[2]), float(b[3])], np.float32)
            t_ = "$$" + latex + "$$"
            new[k] = Seg(text=t_, box=bx, size=sg.size or h, source="ocr", conf=float(conf), words=[(bx.copy(), t_)], line=31_000 + len(new))
            st["accepted"] += 1
        if MATHV1_STATS:
            import json as _json
            with open(MATHV1_STATS, "a") as fh_:
                fh_.write(_json.dumps({"propose": dict(st), "cands": len(cand)}) + "\n")
        if not new:
            return segs
        return [new.get(k, sg) for k, sg in enumerate(segs)]

    def _scan_math_v1_core(self, gray: np.ndarray, segs: list, layer_cover=None, hires=None) -> list:
        """12-04 SPEC_v1: formula-region detector on the page; each display box is cropped (+0.15 x its height) and read by
        the crop reader; a confident read that passes math_content replaces the OCR segments the box covers (centre inside the
        box, or half the segment's area inside it) by one $$latex$$ segment.  Equation labels among them ('(1)') stay as text.
        Only source "ocr" segments are replaced; on hybrid pages (layer_cover) a box holding any text-layer character is
        skipped.  A box covering no OCR segment is left alone."""
        H, W = gray.shape

        def cut(xa, ya, xb, yb):   # page pixels -> the crop to read (from the sharper render when there is one)
            hv = hires.get() if hires is not None else None
            if hv is None:
                return gray[max(0, int(ya)):min(H, int(yb)), max(0, int(xa)):min(W, int(xb))]
            g_, f_ = hv
            return g_[max(0, int(ya * f_)):min(g_.shape[0], int(math.ceil(yb * f_))), max(0, int(xa * f_)):min(g_.shape[1], int(math.ceil(xb * f_)))]

        if FORMDET_CUE:   # 12-17 review (speed): no math cue anywhere in the page's OCR text -> no formula detector run
            cue_set = _MATH_CUES | set("+^\u221a\u222b\u2211")
            if not any(ch in cue_set for sg in segs if sg.source == "ocr" for ch in sg.text):
                return segs
        boxes = self.mathv1.detect(gray, thr=(MATHV1_THR, INL_THR if MATH_INLINE else MATHV1_INLINE))
        if MATH_INLINE:
            inl_ = [b for b in boxes if b[5] == 1]
            self._inl = {"boxes": inl_, "layer_cover": layer_cover, "disp": []} if inl_ else None
        boxes = [b for b in boxes if b[5] == 0]
        if not boxes:
            if MATHV1_STATS:
                with open(MATHV1_STATS, "a") as fh_:
                    fh_.write('{"boxes": 0}\n')
            return segs
        hs = [float(sg.size) for sg in segs if sg.size and sg.source == "ocr"]
        size = float(_fmedian(hs)) if hs else 0.0
        used, new = set(), []
        import collections
        st = collections.Counter(boxes=len(boxes))
        for x0, y0, x1, y1, sc, c in sorted(boxes, key=lambda z: -z[4]):
            x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            if layer_cover is not None and layer_cover((x0, y0, x1, y1)):
                continue
            cov = []
            for k_, sg in enumerate(segs):
                if k_ in used or sg.source != "ocr":
                    continue
                b = sg.box
                cx, cy = (float(b[0]) + float(b[2])) / 2, (float(b[1]) + float(b[3])) / 2
                ia = max(0.0, min(x1, float(b[2])) - max(x0, float(b[0]))) * max(0.0, min(y1, float(b[3])) - max(y0, float(b[1])))
                ar = max(1.0, float(b[2] - b[0]) * float(b[3] - b[1]))
                if (x0 <= cx <= x1 and y0 <= cy <= y1) or ia >= 0.5 * ar:
                    cov.append(k_)
            if not cov:
                st["not_cov"] += 1
                continue
            if MATHV1_EXPAND:
                cov0 = list(cov)
                bw_ = x1 - x0
                for k_, sg in enumerate(segs):
                    if k_ in used or k_ in cov or sg.source != "ocr":
                        continue
                    b = sg.box
                    if float(b[0]) < x0 - 0.1 * bw_ or float(b[2]) > x1 + 0.1 * bw_:
                        continue
                    ia = max(0.0, min(x1, float(b[2])) - max(x0, float(b[0]))) * max(0.0, min(y1, float(b[3])) - max(y0, float(b[1])))
                    if ia >= 0.25 * max(1.0, float(b[2] - b[0]) * float(b[3] - b[1])):
                        cov.append(k_)
                # 12-14 r4 guards: an equation label never widens the box (it would be read into the formula), and a line
                # reaching more than half the box height past any side is another formula / prose, not a clipped edge
                g_ = MATHV1_EXPAND_CAP * (y1 - y0)
                grow = [k_ for k_ in cov if not _EQ_LABEL.match(segs[k_].text.strip())
                        and float(segs[k_].box[0]) >= x0 - g_ and float(segs[k_].box[2]) <= x1 + g_
                        and float(segs[k_].box[1]) >= y0 - g_ and float(segs[k_].box[3]) <= y1 + g_]
                cov = cov0 + [k_ for k_ in cov if k_ not in cov0 and k_ in grow]
                nx0 = min([x0] + [float(segs[k_].box[0]) for k_ in grow]); ny0 = min([y0] + [float(segs[k_].box[1]) for k_ in grow])
                nx1 = max([x1] + [float(segs[k_].box[2]) for k_ in grow]); ny1 = max([y1] + [float(segs[k_].box[3]) for k_ in grow])
                if (nx0, ny0, nx1, ny1) != (x0, y0, x1, y1):
                    st["expanded"] += 1
                    x0, y0, x1, y1 = max(0.0, nx0), max(0.0, ny0), min(float(W), nx1), min(float(H), ny1)
            # a label sits at the formula's left / right edge (centre in the outer 25 %); a '1' inside it is a numerator
            labels = [k_ for k_ in cov if _EQ_LABEL.match(segs[k_].text.strip())
                      and not (x0 + 0.25 * (x1 - x0) <= (float(segs[k_].box[0]) + float(segs[k_].box[2])) / 2 <= x1 - 0.25 * (x1 - x0))]
            if len(labels) == len(cov):
                st["only_labels"] += 1
                continue
            body = [k_ for k_ in cov if k_ not in labels]
            jt = "".join(segs[k_].text for k_ in body)
            if _cjk_share(jt) > 0.2 and sum(1 for ch_ in jt if 0x3040 <= ord(ch_) <= 0x9FFF or 0xAC00 <= ord(ch_) <= 0xD7AF) >= 3:
                st["cjk"] += 1
                continue   # the reader knows Latin / Greek math only: CJK lines (Han text around math) stay OCR text
            rx0, rx1 = x0, x1   # the read region: the box, minus equation labels at its edges (MATHV1_LTIGHT)
            if MATHV1_LTIGHT and labels:
                for k_ in labels:
                    lb = segs[k_].box
                    if (float(lb[0]) + float(lb[2])) / 2 > (x0 + x1) / 2:
                        rx1 = min(rx1, float(lb[0]) - 1.0)
                    else:
                        rx0 = max(rx0, float(lb[2]) + 1.0)
                if rx1 - rx0 < 0.4 * (x1 - x0):
                    rx0, rx1 = x0, x1
                else:
                    st["label_tight"] += 1
            m_ = MATHV1_MARGIN * max(y1 - y0, 4.0)
            crop = cut(rx0 - m_, y0 - m_, rx1 + m_, y1 + m_)
            if crop.size < 64:
                st["tiny"] += 1
                continue
            latex, conf, _ = self.mathv1.read(crop, C.ink_map)
            rows, rreads = [], []
            if MATHV1_MROW:
                ib, ia = int(max(0, y0)), int(max(0, rx0))
                box_g = gray[ib:int(min(H, y1)), ia:int(min(W, rx1))]
                if box_g.size >= 256:
                    lines_ = [(float(segs[k_].box[0]) - ia, float(segs[k_].box[1]) - ib, float(segs[k_].box[2]) - ia,
                               float(segs[k_].box[3]) - ib) for k_ in body]
                    rows = _math_pieces(C.ink_map(np.ascontiguousarray(box_g)), lines_)
                    if rows and labels:   # 12-14 r6: a piece on an equation label is the label, not an equation row
                        lab_ = [(float(segs[k_].box[0]) - ia, float(segs[k_].box[1]) - ib, float(segs[k_].box[2]) - ia,
                                 float(segs[k_].box[3]) - ib) for k_ in labels]
                        rows = [r for r in rows if not any(
                            min(r[2], lb[2]) - max(r[0], lb[0]) > 0.5 * (r[2] - r[0]) and min(r[3], lb[3]) > max(r[1], lb[1]) for lb in lab_)]
                        if len(rows) < 2:
                            rows = []
                for (p0, q0, p1, q1) in rows:
                    mr = MATHV1_MARGIN * max(q1 - q0, 4)
                    rl, rc, _ = self.mathv1.read(cut(ia + p0 - mr, ib + q0 - mr, ia + p1 + mr, ib + q1 + mr), C.ink_map)
                    rreads.append((rl, float(rc), (float(ia + p0), float(ib + q0), float(ia + p1), float(ib + q1))))
            use_rows = False
            conn = []   # pieces that are a connector word between equations ('or', 'and'): kept as text
            if rreads:
                for j_, r in enumerate(rreads):
                    wd = re.sub(r"\\(mathrm|text|operatorname)\s*\{([^{}]*)\}", r"\2", r[0] or "").strip(" .,")
                    if re.fullmatch(r"[A-Za-z]{1,4}", wd) and not _v1_math(r[0] or ""):
                        conn.append((j_, wd))
                cj = {j_ for j_, _ in conn}
                eq = [r for j_, r in enumerate(rreads) if j_ not in cj]
                ok_rows = len(eq) >= 1 and all(r[0] and _v1_math(r[0]) for r in eq)
                mrc = float(np.mean([r[1] for r in eq])) if eq else 0.0
                if MATHV1_MROW_RULE == "all":
                    use_rows = ok_rows and min(r[1] for r in eq) >= MATHV1_CONF
                elif MATHV1_MROW_RULE == "replace":   # rows only replace an accepted whole read, never rescue a rejected box
                    use_rows = (ok_rows and bool(latex) and conf >= MATHV1_CONF and _v1_math(latex)
                                and mrc >= MATHV1_CONF and mrc >= conf)
                else:
                    use_rows = ok_rows and mrc >= MATHV1_CONF and (mrc >= conf or not latex or conf < MATHV1_CONF)
                st["mrow_boxes"] += 1
                st["mrow_used"] += int(use_rows)
            if MATHV1_DUMP:
                import json as _json
                with open(MATHV1_DUMP, "a") as fh_:
                    fh_.write(_json.dumps({"box": [round(v, 1) for v in (x0, y0, x1, y1)], "read_x": [round(rx0, 1), round(rx1, 1)],
                                           "labels": [segs[k_].text for k_ in labels], "ocr": [segs[k_].text for k_ in body],
                                           "whole": [latex, round(float(conf), 4)],
                                           "rows": [[r[0], round(r[1], 4)] for r in rreads], "use_rows": use_rows}, ensure_ascii=False) + "\n")
            if use_rows:
                st["accepted"] += 1
                used.update(body)
                cw = dict(conn)
                if MATHV1_MROW == "split":
                    for j_, (rl, rc, rb) in enumerate(rreads):
                        bx = np.array(rb, np.float32); t_ = cw[j_] if j_ in cw else "$$" + rl + "$$"
                        new.append(Seg(text=t_, box=bx, size=size or float(rb[3] - rb[1]), source="ocr", conf=rc, words=[(bx.copy(), t_)],
                                       line=30_000 + len(new)))
                else:
                    parts_ = [("\\text{" + cw[j_] + "}") if j_ in cw else r[0] for j_, r in enumerate(rreads)]
                    bx = np.array([x0, y0, x1, y1], np.float32)
                    t_ = "$$\\begin{array}{l}" + " \\\\ ".join(parts_) + "\\end{array}$$"
                    new.append(Seg(text=t_, box=bx, size=size or float(y1 - y0), source="ocr", conf=mrc, words=[(bx.copy(), t_)],
                                   line=30_000 + len(new)))
                continue
            if not latex or conf < MATHV1_CONF:
                st["low_conf"] += 1
                continue
            if not _v1_math(latex):
                st["not_math"] += 1
                continue
            st["accepted"] += 1
            used.update(body)
            bx = np.array([x0, y0, x1, y1], np.float32)
            t_ = "$$" + latex + "$$"
            new.append(Seg(text=t_, box=bx, size=size or float(y1 - y0), source="ocr", conf=float(conf), words=[(bx.copy(), t_)],
                           line=30_000 + len(new)))
        if MATHV1_STATS:
            import json as _json
            with open(MATHV1_STATS, "a") as fh_:
                fh_.write(_json.dumps(dict(st)) + "\n")
        if MATH_INLINE and getattr(self, "_inl", None):
            self._inl["disp"] = [sg.box for sg in new]
        if not new:
            return segs
        return [sg for k_, sg in enumerate(segs) if k_ not in used] + new

    def _inline_after_layout(self, gray, segs, blocks) -> None:
        """12-15 24b: the formula detector's inline boxes (kept by _scan_math_v1) read by the crop reader and spliced into OCR
        lines of text / list / footnote blocks as $latex$ (the covered words replaced).  Runs after layout and tables."""
        import collections as _co
        P_ = self._inl; self._inl = None
        st = _co.Counter(inline_boxes=len(P_["boxes"]))
        ok_seg = {i for bl in blocks if bl.label in INL_BLOCKS for i in bl.segs}
        disp = P_["disp"]; cover = P_["layer_cover"]
        cues = sum(1 for sg in segs if sg.source == "ocr" for c in sg.text if c in _MATH_CUES)
        if not disp and cues < INL_CUES and not INL_ALL:
            st["gated_out"] = 1; self._inl_stats(st); return
        n_box = len(P_["boxes"])
        lex = getattr(getattr(getattr(self.rec, "main", None), "lex", None), "set", None)
        H, W = gray.shape
        for x0, y0, x1, y1, sc, _c in sorted(P_["boxes"], key=lambda z: -z[4]):
            x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            if any(min(x1, float(d[2])) - max(x0, float(d[0])) > 0 and min(y1, float(d[3])) - max(y0, float(d[1])) > 0 for d in disp):
                st["on_display"] += 1; continue
            if cover is not None and cover((x0, y0, x1, y1)):
                st["layer"] += 1; continue
            cy = (y0 + y1) / 2
            host = None
            for k_, sg in enumerate(segs):
                if sg.source != "ocr" or not sg.words or "$$" in sg.text:
                    continue
                b = sg.box
                if float(b[1]) <= cy <= float(b[3]) and min(x1, float(b[2])) - max(x0, float(b[0])) > 0:
                    host = k_; break
            if host is None:
                st["no_host"] += 1; continue
            if host not in ok_seg:
                st["not_text_block"] += 1; continue
            sg = segs[host]
            idx = [j for j, (wb, wt) in enumerate(sg.words) if x0 - 2 <= (float(wb[0]) + float(wb[2])) / 2 <= x1 + 2]
            cut = None
            if not idx and INL_CHARS:   # 12-23 im9: no word is centred in the box: place it by characters
                cut = _char_splice(sg.words, x0, x1)
                if cut is None:
                    st["overlap"] += 1; continue
                idx = cut[4]
            if not cut and (not idx or idx != list(range(idx[0], idx[-1] + 1))):
                st["no_words"] += 1; continue
            covered = [sg.words[j][1] for j in idx] if not cut else [cut[2]] if cut[2] else []
            if any("$" in w for w in covered):
                st["overlap"] += 1; continue
            if any(_cjk_share(w) > 0 for w in covered):
                st["cjk"] += 1; continue
            core = [w.strip(".,;:!?'\"()[]\u2018\u2019\u201c\u201d") for w in covered]   # prose punctuation only: "=sin" stays non-lexicon
            lexall = bool(lex is not None and core and all(len(c) >= 2 and c.isalpha() and c.lower() in lex for c in core))
            if not (INL_LOG or INL_GATE) and lex is not None and sg.conf >= INL_LCONF and lexall:
                st["l_lexicon"] += 1; continue
            m_ = MATHV1_MARGIN * max(y1 - y0, 4.0)
            crop = gray[max(0, int(y0 - m_)):min(H, int(y1 + m_)), max(0, int(x0 - m_)):min(W, int(x1 + m_))]
            if crop.size < 64:
                continue
            latex, conf, _ = self.mathv1.read(crop, C.ink_map)
            if latex and _upright_abbr(latex):   # 12-23 im11: 'Q/A', 'I/O' in upright letters is text
                st["abbr"] += 1; continue
            if INL_LOG or INL_GATE:
                fv = _inl_feats(sc, conf, latex or "", covered, core, lexall, sg, idx, n_box, len(disp), cues, x0, y0, x1, y1)
                if INL_LOG:
                    import json as _json
                    with open(INL_LOG, "a") as fh_:
                        fh_.write(_json.dumps({"box": [round(float(v), 1) for v in (x0, y0, x1, y1)], "latex": latex, "f": fv,
                                               "rule": bool(latex and conf >= INL_CONF and _v1_math(latex) and not _inline_plain(latex) and _INL_STRUCT.search(latex)
                                                            and not (lex is not None and sg.conf >= INL_LCONF and lexall))}) + "\n")
                if INL_GATE:
                    if not latex or _inl_gate(fv) < _INL_G["thr"]:
                        st["gate_no"] += 1; continue
                elif not latex or conf < INL_CONF or not _v1_math(latex) or _inline_plain(latex) or not _INL_STRUCT.search(latex) \
                        or (lex is not None and sg.conf >= INL_LCONF and lexall):
                    st["rule_no"] += 1; continue
            else:
                if not latex or conf < INL_CONF:
                    st["low_conf"] += 1; continue
                if not _v1_math(latex) or _inline_plain(latex) or not _INL_STRUCT.search(latex):
                    st["plain"] += 1; continue
            if cut:
                lo, hi, _cov, (left, right), _ = cut
                new = []
                if left and left[1][-1:].isalnum():
                    new.append(left); left = None
                tail_ = right if right and right[1][:1].isalnum() else None
                new.append((np.array([x0, sg.box[1], x1, sg.box[3]], np.float32), (left[1] if left else "") + "$" + latex + "$" + (right[1] if right and not tail_ else "")))
                if tail_:
                    new.append(tail_)
                sg.words = list(sg.words[:lo]) + new + list(sg.words[hi:])
                sg.text = " ".join(w for _, w in sg.words if w)
                st["accepted_chars"] += 1; continue
            wb = [sg.words[j][0] for j in idx]
            ub = np.array([min(float(b[0]) for b in wb), min(float(b[1]) for b in wb),
                           max(float(b[2]) for b in wb), max(float(b[3]) for b in wb)], np.float32)
            tail = sg.words[idx[-1]][1]
            punct = tail[-1] if tail and tail[-1] in ",.;:" and not latex.rstrip().endswith(tail[-1]) else ""
            sg.words = sg.words[:idx[0]] + [(ub, "$" + latex + "$" + punct)] + sg.words[idx[-1] + 1:]
            sg.text = " ".join(w for _, w in sg.words if w)
            st["accepted"] += 1
        self._inl_stats(st)

    def _inl_stats(self, st) -> None:
        if MATHV1_STATS:
            import json as _json
            with open(MATHV1_STATS, "a") as fh_:
                fh_.write(_json.dumps({"inline": dict(st)}) + "\n")

    def _scan_math(self, gray: np.ndarray, segs: list) -> list:
        """Math on a scan.  The glyph detector reads the strips around math lines (_scan_glyphs); its glyphs
        are cut into bands (rows of glyphs; a fraction's parts and bar stay in one band); GlyphTree reads
        each band; a formula replaces the OCR lines it covers (one segment per formula, its text $latex$).
        Only pages whose OCR already shows math are searched (the detector is slow)."""
        hs = [float(sg.size) for sg in segs if sg.size]
        if not hs:
            return segs
        mlines = sum(1 for sg in segs if _math_line(sg.text))
        if mlines < SCANMATH_GATE or mlines < SCANMATH_GATE_F * len(segs):
            return segs
        if SCANMATH_CJKLINE:
            # the detector knows Latin / Greek math typography: lines mostly in Han / kana / Hangul are not formula
            # candidates (their bands are left out), but the page's other math lines are read
            segs_m = [sg for sg in segs if _cjk_share(sg.text) < 0.2]
            if sum(1 for sg in segs_m if _math_line(sg.text)) < SCANMATH_GATE:
                return segs
        else:
            # the detector knows Latin / Greek math typography: a CJK page's '=' lines are not formulas
            allt = "".join(sg.text for sg in segs)
            if sum(1 for c in allt if 0x3040 <= ord(c) <= 0x9FFF or 0xAC00 <= ord(c) <= 0xD7AF) > 0.05 * max(1, sum(not c.isspace() for c in allt)):
                return segs
            segs_m = segs
        unit = float(_fmedian(hs)) / SCANMATH_H
        g, rules = self._scan_glyphs(gray, segs_m, unit)
        n = len(g)
        if n < 3:
            return segs
        T = g.tight
        if SCANMATH_BANDS == "lines":
            bands = _line_bands(segs_m, T, rules, unit)
        else:
            items = [(float(T[i, 1]), float(T[i, 3]), i) for i in range(n)] + [(float(r[1]), float(r[3]), -1 - k) for k, r in enumerate(rules)]
            items.sort()
            bands, cur, y1 = [], [], -1e9
            for a0, a1, i in items:
                if cur and a0 > y1 + SCANMATH_GAP * unit:
                    bands.append(cur); cur = []
                cur.append(i); y1 = max(y1, a1) if cur[:-1] else a1
            if cur:
                bands.append(cur)
        new, drop = [], set()
        for band in bands:
            ids = [i for i in band if i >= 0]
            rb = np.array([rules[-1 - i] for i in band if i < 0], np.float32).reshape(-1, 4)
            if len(ids) < 3:
                continue
            x0 = float(T[ids, 0].min()); x1 = float(T[ids, 2].max())
            yb0 = min(float(T[ids, 1].min()), float(rb[:, 1].min()) if len(rb) else 1e9)
            yb1 = max(float(T[ids, 3].max()), float(rb[:, 3].max()) if len(rb) else -1e9)
            forms, _ = self.mathscan.reader.read(g, ids, rb, (x0, yb0, x1, yb1), force=True)
            forms = [(m_, l_) for m_, l_ in forms if any(k_ in l_ for k_ in _STRUCT)]
            mem = [m_ for m_, _ in forms]
            nm = sum(len(m_) for m_ in mem)
            if not forms or nm < SCANMATH_SHARE * len(ids):
                continue
            for m_, latex in forms:
                bx = np.array([T[m_, 0].min(), T[m_, 1].min(), T[m_, 2].max(), T[m_, 3].max()], np.float32)
                new.append(Seg(text="$" + latex + "$", box=bx, size=float(_fmedian(hs)), source="ocr", conf=1.0,
                               words=[(bx.copy(), "$" + latex + "$")], line=20_000 + len(new)))
            # the OCR lines the formulas cover
            fx = [(float(T[m_, 0].min()), float(T[m_, 2].max())) for m_ in mem]
            for k, sg in enumerate(segs):
                b = sg.box
                cy = (float(b[1]) + float(b[3])) / 2
                if not (yb0 - 0.2 * unit <= cy <= yb1 + 0.2 * unit):
                    continue
                ov = sum(max(0.0, min(float(b[2]), a1) - max(float(b[0]), a0)) for a0, a1 in fx)
                if ov >= 0.5 * max(float(b[2] - b[0]), 1.0):
                    drop.add(k)
        if not new:
            return segs
        kept = [sg for k, sg in enumerate(segs) if k not in drop]
        if SCANMATH_DISPLAY:
            # a formula with no text left on its own line is a display formula
            for i, f in enumerate(new):
                b = f.box
                h = max(1.0, float(b[3] - b[1]))
                side = any(min(float(b[3]), float(sg.box[3])) - max(float(b[1]), float(sg.box[1])) > 0.5 * min(h, float(sg.box[3] - sg.box[1]))
                           and (float(sg.box[0]) < float(b[2]) + 4 * unit and float(sg.box[2]) > float(b[0]) - 4 * unit) for sg in kept)
                if not side:
                    t = "$" + f.text + "$"
                    new[i] = replace(f, text=t, words=[(f.box.copy(), t)])
        return kept + new

    def _splice(self, gray: np.ndarray, ch, tsegs) -> None:
        """Unmapped glyphs (pdfium '\x00', private use, replacement character) of upright text segments replaced in place by the recognizer's reading.
        Glyphs in a math font are left to the math reader (OCR of a big delimiter is noise); a segment whose
        only unmapped glyphs are math-font placeholders just loses them."""
        fnt = ch.font

        def mfont(i):
            return bool(fnt) and _MATH_FONT.search(fnt[i] or "") is not None

        todo = []
        for s in tsegs:
            if s.quarter != 0:
                continue
            ids = [i for w in s.words for i in w.chars]
            if any(_unmapped(ch.text[i]) and not mfont(i) for i in ids):
                todo.append((s, ids))
            elif any(ch.text[i] == "\x00" for i in ids):
                for w in s.words:
                    if "\x00" in w.text:
                        w.text = w.text.replace("\x00", "")
                s.text = " ".join(w.text for w in s.words if w.text)
        if not todo:
            return
        geo = []
        for s, _ in todo:
            x0, y0, x1, y1 = (float(v) for v in s.loose[:4])
            cy, H = (y0 + y1) / 2, max(y1 - y0, 2.0)
            x0, x1 = max(0.0, x0 - H), min(float(gray.shape[1] - 1), x1 + H)   # ink of a glyph at an end may stick out
            geo.append(C.crop_line_geo_hi(gray, np.array([[x0, cy], [x1, cy]], np.float32), H, self.rec_hi or C.HEIGHT))
        reads = self.rec([g[0][0] for g in geo], hi=[g[1] for g in geo]) if self.rec_hi else self.rec([g[0][0] for g in geo])
        geo = [g[0] for g in geo]
        for (s, ids), (_, gx0, sx), (text, _, xs) in zip(todo, geo, reads):
            px = [gx0 + float(x) * sx for x in xs]
            good = [i for i in ids if not _unmapped(ch.text[i])]
            repl, used = {}, set()
            for i in ids:
                if not _unmapped(ch.text[i]):
                    continue
                if mfont(i):
                    repl[i] = "" if ch.text[i] == "\x00" else ch.text[i]
                    continue
                c = (float(ch.tight[i, 0]) + float(ch.tight[i, 2])) / 2
                H = float(s.loose[3] - s.loose[1])
                left = max([float(ch.tight[g, 2]) for g in good if float(ch.tight[g, 2]) <= c] or [float(ch.tight[i, 0]) - H])
                right = min([float(ch.tight[g, 0]) for g in good if float(ch.tight[g, 0]) >= c] or [float(ch.tight[i, 2]) + H])
                take = [k for k, x in enumerate(px) if left < x < right and k not in used and not text[k].isspace()]
                used.update(take)
                repl[i] = "".join(text[k] for k in take)
            if SPLICE_ALIGN:
                al = _align_fill([ch.text[i] for i in ids], [_unmapped(ch.text[i]) and not mfont(i) for i in ids], text)
                if al is not None:
                    for k, v in al.items():
                        repl[ids[k]] = v
            for w in s.words:
                if any(i in repl for i in w.chars):
                    w.text = "".join(repl.get(i, ch.text[i]) for i in w.chars)
            s.text = " ".join(w.text for w in s.words if w.text)

    # ----------------------------------------------------------------- pages
    def page_from_pdf(self, pdf, index: int) -> Page:
        """Page `index` of an open pdfium document: from its text layer when usable, else by OCR."""
        self._inl = None
        t = {}
        t0 = time.perf_counter()
        pg = load_page(pdf, index, DPI, keep=VECCHART)
        t["load_ms"] = 1000 * (time.perf_counter() - t0)
        gray = pg.gray
        ch = pg.chars
        broken = (BROKEN_LAYER > 0 and _broken_brahmic_layer(ch, gray)) or (ACCENT_LAYER and self._accents_lost(ch, gray)) \
            or (LAYER_CER > 0 and self._script_layer_wrong(ch, gray))
        if broken:
            t["broken_layer"] = 1
        if FORCE_OCR or broken:   # 12-22: a Brahmic layer whose word spaces fall inside drawn clusters is read by OCR
            close_kept(pg)
            return self.page_from_image(gray, t, hires=_HiRes(pdf, index, gray.shape) if MATHV1_HIRES else None)
        if ch.font:
            _cmex_delimiters(ch)
        for i in overlay_dups(ch):   # 12-02: mark glyphs whose ToUnicode repeats their cluster (Thai / Khmer / Gurmukhi fonts)
            ch.invisible[i] = True
        if LAYER_FIX:
            _layer_glyph_fixes(ch)   # 12-04: TeX ligature control codes and separately drawn accents
        from . import mathread as _MR
        _MR.PAGE_MATHY = bool(ch.font) and any(_MATH_FONT.search(f or "") for f in set(ch.font))   # 12-14: see mathread
        if PUA_MAP:
            _pua_symbols(ch)   # 12-14 A1: Symbol / dingbat private-use glyphs (bullets read as digits before)
        if LIG_FIX:
            _ligature_codes(ch)   # 12-14 A3a: ligatures exported as punctuation codes ('O!cer')
        if INK_SPACE > 0:
            ch.ink_sp = _ink_artefact_spaces(ch, gray)
        vis = [i for i in range(len(ch)) if not ch.invisible[i] and not ch.text[i].isspace()]
        cipher = self._cipher_fonts(gray, ch) if CIPHER and vis else set()
        if cipher:   # 12-14: cipher-font glyphs leave the layer; the hybrid OCR reads their regions (forced below)
            t["cipher_fonts"] = len(cipher)
            for i in range(len(ch)):
                if ch.font[i] in cipher:
                    ch.invisible[i] = True
            vis = [i for i in vis if ch.font[i] not in cipher]
        if not self._layer_usable(ch, vis):
            close_kept(pg)
            return self.page_from_image(gray, t, hires=_HiRes(pdf, index, gray.shape) if MATHV1_HIRES else None)
        k = _upright_turn(ch, vis)
        if k and STAMP_TURN and pg.image_area >= STAMP_IMAGE and len(vis) < STAMP_CHARS:
            # a scan with a few hundred layer characters (a sideways "Downloaded from ..." stamp): the stamp must not
            # turn the scanned page; read the page as an image (OCR finds its own orientation)
            close_kept(pg)
            return self.page_from_image(gray, t, hires=_HiRes(pdf, index, gray.shape) if MATHV1_HIRES else None)
        if k:
            H0, W0 = gray.shape
            pg = turn(pg, k)
            gray, ch = pg.gray, pg.chars
        t0 = time.perf_counter()
        tsegs = text_segments(text_words(ch))
        if LIG_FIX:
            _dropped_ligatures(tsegs, ch)   # 12-14 A3b: ligatures missing from the layer ('ofce')
        self._splice(gray, ch, tsegs)   # text-layer glyphs with no Unicode: re-read by the recognizer
        if SUP_FIX:
            _sup_digits(tsegs, ch)   # 12-19: raised small digits (footnote markers, exponents) -> superscript code points
        if FW_JOIN:
            _fw_digit_join(tsegs, ch)   # 12-19: full-width digits split by their em-box spacing ('１ １' -> '１１')
        cb_plan = {}
        if CB_TOKENS and not k and (pg.checkboxes or any(c in _BOX_EMPTY or c in _BOX_CHECKED or c == '\u00a3' for c in ch.text)):
            cb_plan = _checkbox_tokens(tsegs, ch, pg.checkboxes)   # 12-14 #9: check boxes -> [ ] / [x]
            if not CB_POST:   # before layout (default): measured better on PB2 forms (77.6 vs 76.2: options become blocks)
                _cb_pre_layout(tsegs, cb_plan, ch)
                cb_plan = {}
        segs = [_from_text(s) for s in tsegs]
        cb_map = {id(w): (sg, j) for s, sg in zip(tsegs, segs) for j, w in enumerate(s.words)} if cb_plan else {}
        t["layer_ms"] = 1000 * (time.perf_counter() - t0)
        source = "text"
        outline = bool(OUTLINE_OCR and not k and pg.image_area < IMAGE_AREA_OCR and _outline_text(gray, ch, vis, pg))
        outline = outline or bool(cipher and not k)   # 12-14: cipher fonts: OCR the page parts the trusted layer leaves
        if outline:
            t["outline_ocr"] = 1
        if pg.image_area >= IMAGE_AREA_OCR or outline:
            t0 = time.perf_counter()
            cx = np.array([(ch.tight[i, 0] + ch.tight[i, 2]) / 2 for i in vis], np.float32)
            cy = np.array([(ch.tight[i, 1] + ch.tight[i, 3]) / 2 for i in vis], np.float32)

            def covered(b):
                return bool(((cx >= b[0]) & (cx <= b[2]) & (cy >= b[1]) & (cy <= b[3])).any())

            lines = None
            ib = pg.image_box
            if not k and ib is not None and not outline:   # outline text: the whole page, not the image regions only
                Hp, Wp = gray.shape
                pad = 0.02 * max(Hp, Wp)
                box = (ib[0] - pad, ib[1] - pad, ib[2] + pad, ib[3] + pad)
                if (min(Wp, box[2]) - max(0, box[0])) * (min(Hp, box[3]) - max(0, box[1])) < HYB_CROP * Wp * Hp:
                    lines = self.det.region(gray, box)   # only the image regions, at the page's own detector scale
            extra = self.ocr_segments(gray, skip=covered, lines=lines)
            if extra:
                segs += extra
                source = "hybrid"
                if self.mathv1 is not None and not k:
                    t1 = time.perf_counter()
                    segs = self._scan_math_v1(gray, segs, layer_cover=covered,
                                              hires=_HiRes(pdf, index, gray.shape) if MATHV1_HIRES and not pg.rotation else None)
                    t["math_ms"] = 1000 * (time.perf_counter() - t1)
            t["ocr_ms"] = 1000 * (time.perf_counter() - t0)
        side = _side_turn(ch, vis)
        if side:
            page = self._two_frames(pg, segs, side, source, t)
        else:
            page = self._finish(gray, segs, source, t, layer=pg)
            if FIG_BOXES and not k and pg.image_boxes:
                _image_figures(page, pg.image_boxes)   # 12-14 #10: text-less figure blocks for embedded images
                from . import render as _RF
                if _RF.FIGALT and _RF._in_figure(page):   # 12-20: text inside the new figure boxes -> <img alt>
                    page.html = page_html(page)
        if cb_map:
            _apply_checkboxes(page, cb_plan, cb_map, ch)   # 12-14: tokens into the laid-out words, then re-render
        if VECCHART and not k and not pg.rotation and source in ("text", "hybrid"):   # 12-20 plan 6: vector charts -> tables
            _pp = pg.meta.get("pdfium_page") or pdf[index]
            try:
                _vector_charts(page, _pp, gray, self)
            finally:
                if pg.meta.get("pdfium_page") is not _pp:
                    _pp.close()
        close_kept(pg)
        if not k and not pg.rotation:
            page.shrike_raw = getattr(pg.chars, "shrike_raw", None)
        if k:
            _turn_back(page, k, W0, H0)
        elif ch.font:   # 12-14: math-font glyph boxes (same pixel frame as the page) for _marks
            mi = [i for i in range(len(ch)) if _is_math_font(ch.font[i]) and not ch.text[i].isspace()]
            if mi:
                page.math_boxes = np.asarray(ch.tight[mi], np.float32)
        return page

    def _accents_lost(self, ch, gray) -> bool:
        """12-22: _accent_stripped_layer's screen, then OCR of up to 10 of the suspect words: the layer is accent-stripped when
        OCR writes accents on at least half of them (a real 'Interpreter' or unaccented Spanish reads back as it is)."""
        cand = _accent_stripped_layer(ch)
        if not cand:
            return False
        ws = [w for w in text_words(ch) if w.quarter == 0 and w.chars and not ch.invisible[w.chars[0]]
              and w.text.strip(".,;:()!?\"'").lower() in cand]
        seen, pick = set(), []
        for w in ws:   # distinct words, longest first
            k = w.text.strip(".,;:()!?\"'").lower()
            if k not in seen:
                seen.add(k); pick.append(w)
        pick = sorted(pick, key=lambda w: -len(w.text))[:10]
        if len(pick) < 4:
            return False
        geo = []
        for w in pick:
            x0, y0, x1, y1 = (float(v) for v in w.loose[:4])
            cy, H = (y0 + y1) / 2, max(y1 - y0, 2.0)
            geo.append(C.crop_line_geo_hi(gray, np.array([[max(0.0, x0 - 0.3 * H), cy], [x1 + 0.3 * H, cy]], np.float32),
                                          H, self.rec_hi or C.HEIGHT))
        reads = self.rec([g[0][0] for g in geo], hi=[g[1] for g in geo]) if self.rec_hi else self.rec([g[0][0] for g in geo])
        acc = sum(1 for r in reads if any(ord(c) > 127 and c.isalpha() for c in r[0]))
        return acc >= 0.5 * len(pick)

    def _script_layer_wrong(self, ch, gray) -> bool:
        """12-22 night: the page's non-Latin text layer against its own OCR: up to 8 segments, spread over the page, that are
        mostly Arabic / Hebrew / Indic / Thai / Khmer / ... letters are read by OCR; when confident readings (median
        confidence >= LAYER_CONF) differ from the layer in more than LAYER_CER of the letters (median over the segments), the
        font's character map is wrong (Khmer / Gurmukhi subset fonts) and the page is read by OCR.  A sound layer agrees."""
        self._lv = None
        if gray is None or sum(1 for c in ch.text if c and _w_letter(c[0])) < 40:
            return False
        from difflib import SequenceMatcher
        words = [w for w in text_words(ch) if w.quarter == 0 and w.chars and not ch.invisible[w.chars[0]]]
        nw = lambda t: sum(_w_letter(c) for c in t)
        segs = [g for g in text_segments(words) if nw(g.text) >= 8 and nw(g.text) >= 0.6 * sum(not c.isspace() for c in g.text)]
        if len(segs) < 3 or (LAYER_SYL > 0 and _bad_syllables(" ".join(g.text for g in segs)) < LAYER_SYL):
            return False
        segs = sorted(sorted(segs, key=lambda g: -len(g.text))[:max(8, len(segs) // 2)], key=lambda g: float(g.loose[1]))
        segs = [segs[round(i * (len(segs) - 1) / 7)] for i in range(8)] if len(segs) > 8 else segs
        geo = []
        for g in segs:
            x0, y0, x1, y1 = (float(v) for v in g.loose[:4]); cy, H = (y0 + y1) / 2, max(y1 - y0, 2.0)
            geo.append(C.crop_line_geo_hi(gray, np.array([[max(0.0, x0 - 0.3 * H), cy], [x1 + 0.3 * H, cy]], np.float32), H, self.rec_hi or C.HEIGHT))
        reads = self.rec([g[0][0] for g in geo], hi=[g[1] for g in geo]) if self.rec_hi else self.rec([g[0][0] for g in geo])
        key = lambda t: "".join(c for c in unicodedata.normalize("NFKC", t) if unicodedata.category(c)[0] in "LM" and c != "\u0640")
        cer = sorted(1.0 - SequenceMatcher(None, key(r[0]), key(g.text), autojunk=False).ratio() for r, g in zip(reads, segs))
        conf = sorted(float(r[1]) for r in reads)
        self._lv = (round(cer[len(cer) // 2], 3), round(conf[len(conf) // 2], 3), len(segs))
        return cer[len(cer) // 2] > LAYER_CER and conf[len(conf) // 2] >= LAYER_CONF

    def _cipher_fonts(self, gray, ch) -> set:
        """Fonts whose layer text is a cipher: the Latin-coded check below, plus (1.0.1) Arabic / Hebrew / Indic fonts
        exporting ASCII codes inside their words (_intrusion_fonts)."""
        bad = self._cipher_fonts_latin(gray, ch)
        bad = bad | _intrusion_fonts(ch) if CIPHER_INTR else bad
        if CIPHER_LATV:   # 12-22: Latin intrusion fonts are dropped only when their lines disagree with their own OCR
            return bad | self._layer_disagrees(gray, ch, _latin_intrusion_fonts(ch) - bad)
        return bad | _latin_intrusion_fonts(ch) if CIPHER_LAT else bad

    def _layer_disagrees(self, gray, ch, fonts) -> set:
        """12-22: of `fonts` (Latin fonts with letter-punctuation-letter intrusions), those whose intrusions are not on the page:
        up to 8 of the font's segments that hold an intrusion are OCR'd; when OCR sees fewer than a third as many of the
        intrusion characters (LAT_INTR) as the layer has there, the layer exports letters as punctuation (a Czech font:
        C-caron -> "'"); a real 'del(2' or 'GT*SV' reads back with its '(' / '*' and the layer is kept."""
        if not fonts:
            return set()
        words = [w for w in text_words(ch) if w.quarter == 0 and w.chars and not ch.invisible[w.chars[0]]
                 and ch.font[w.chars[0]] in fonts]
        byf = {}
        for w in words:
            byf.setdefault(ch.font[w.chars[0]], []).append(w)
        intr = lambda t: sum(1 for i in range(1, len(t) - 1) if t[i] in LAT_INTR_V and t[i - 1].isalpha() and t[i + 1].isalpha())
        bad = set()
        for f, ws in byf.items():
            segs = [sg for sg in text_segments([w for w in ws if len(w.text) >= 2]) if intr(sg.text) and len(sg.text) >= 4][:8]
            if not segs:
                continue
            geo = []
            for sg in segs:
                x0, y0, x1, y1 = (float(v) for v in sg.loose[:4])
                cy, H = (y0 + y1) / 2, max(y1 - y0, 2.0)
                geo.append(C.crop_line_geo_hi(gray, np.array([[max(0.0, x0 - 0.3 * H), cy], [x1 + 0.3 * H, cy]], np.float32),
                                              H, self.rec_hi or C.HEIGHT))
            reads = self.rec([g[0][0] for g in geo], hi=[g[1] for g in geo]) if self.rec_hi else self.rec([g[0][0] for g in geo])
            lay = sum(intr(sg.text) for sg in segs); ocr = sum(sum(r[0].count(c) for c in LAT_INTR_V) for r in reads)
            if ocr < lay / 3:
                bad.add(f)
        return bad

    def _cipher_fonts_latin(self, gray, ch) -> set:
        """12-14 (#3, text P3): fonts whose layer text is a cipher (wrong ToUnicode: legacy Indic fonts exporting Latin
        codes, a Czech font mapping c-caron to '"', a Caesar-shifted header).  Screen: the font's words look Latin but
        few are lexicon words or many mix letters with odd symbols; decide: OCR up to 8 of its segments and compare with the
        layer (median disagreement > CIPHER_CER).  A sound layer agrees with its own OCR and is kept."""
        from . import render as _R
        from difflib import SequenceMatcher
        from . import mathread as _MR
        if not CIPHER or not ch.font or not _R.VOCAB or _MR.PAGE_MATHY:
            return set()   # 12-14: never on math pages (TeX fonts are full of { } [ ] ^ _ and OCR of math disagrees: OPB -44)
        # cheap screen first (no word building): a font whose visible glyphs hold >= 3 % unusual symbols (cipher text is
        # full of them: '¥ © { ` $ « Þ ½ Ã') -- the rest of the page's fonts are not looked at further
        cnt, odd = {}, {}
        skipf: dict = {}   # 12-21 speed: math / TeX verdict per font name, not per character
        for i in range(len(ch)):
            c = ch.text[i]
            if ch.invisible[i] or c.isspace() or not ch.font[i]:
                continue
            f = ch.font[i]
            sk = skipf.get(f)
            if sk is None:
                sk = skipf[f] = bool(_is_math_font(f) or _MR.is_tex_text_font(f))
            if sk:
                continue
            cnt[f] = cnt.get(f, 0) + 1
            if c in _CIPHER_ODD or 0x00A0 <= ord(c) <= 0x00BF or c in "\u00de\u00fe\u00d0\u00f0\u00ff" \
                    or (CIPHER_CC and c not in "\x00\t\r\n" and unicodedata.category(c) == "Cc"):
                odd[f] = odd.get(f, 0) + 1
        sus = {f for f, n in cnt.items() if n >= 20 and odd.get(f, 0) >= 0.03 * n}
        if CIPHER_OOV > 0:   # 12-22 night: also a Latin-looking font whose words are in no lexicon (legacy Sinhala / Indic fonts on plain letters)
            wf = {}
            for w in text_words(ch):
                if w.quarter == 0 and w.chars and not ch.invisible[w.chars[0]]:
                    f = ch.font[w.chars[0]]
                    if f and f not in sus and cnt.get(f, 0) >= 60:
                        a = w.text.strip(".,;:()[]\"'!?").lower()
                        if len(a) >= 3 and not any(c.isdigit() for c in a):
                            k = wf.setdefault(f, [0, 0]); k[0] += 1; k[1] += a in _R.VOCAB
            sus |= {f for f, (n, k) in wf.items() if n >= 12 and k <= CIPHER_OOV * n}
        # 12-17 review: Zawgyi-One is a Myanmar font whose code points are not Unicode Burmese: its layer is always a cipher
        zaw = {f for f in cnt if ZAWGYI and "zawgyi" in f.lower()}
        if not sus:
            return zaw
        words = [w for w in text_words(ch) if w.quarter == 0 and w.chars and not ch.invisible[w.chars[0]]
                 and ch.font[w.chars[0]] in sus]
        byf = {}
        for w in words:
            f = ch.font[w.chars[0]]
            if f and not _is_math_font(f):
                byf.setdefault(f, []).append(w)
        bad = set()
        for f, ws in byf.items():
            cand = [w for w in ws if len(w.text) >= 3]
            if len(cand) < 6:
                continue
            txt = "".join(w.text for w in cand)
            if sum(ord(c) < 0x250 for c in txt) < 0.7 * len(txt):
                continue   # not Latin-looking: a real non-Latin layer, not a Latin-coded cipher
            alpha = [w.text.strip(".,;:()[]\"'!?") for w in cand]
            alpha = [a for a in alpha if len(a) >= 3 and a.isalpha()]
            hit = sum(a.lower() in _R.VOCAB for a in alpha) / max(len(alpha), 1)
            weird = sum(any(c.isalpha() for c in w.text) and sum(not c.isalnum() for c in w.text.strip(".,;:()")) >= 1
                        for w in cand) / len(cand)
            if hit >= 0.3 and weird < 0.3:
                continue
            segs = [s for s in text_segments(cand) if len(s.text) >= 6][:8]
            if len(segs) < 3 and not (CIPHER_CC and segs and sum(len(s.text) for s in segs) >= 20):
                continue   # 1.0.1: one line of >= 20 characters is enough evidence (a ciphered running header)
            geo = []
            for s in segs:
                x0, y0, x1, y1 = (float(v) for v in s.loose[:4])
                cy, H = (y0 + y1) / 2, max(y1 - y0, 2.0)
                geo.append(C.crop_line_geo_hi(gray, np.array([[max(0.0, x0 - 0.3 * H), cy], [x1 + 0.3 * H, cy]], np.float32),
                                              H, self.rec_hi or C.HEIGHT))
            reads = self.rec([g[0][0] for g in geo], hi=[g[1] for g in geo]) if self.rec_hi else self.rec([g[0][0] for g in geo])
            cer = sorted(1.0 - SequenceMatcher(None, r[0].replace(" ", ""), s.text.replace(" ", "")).ratio()
                         for r, s in zip(reads, segs))
            if cer[len(cer) // 2] > CIPHER_CER:
                bad.add(f)
        return bad | zaw

    def _layer_usable(self, ch, vis: list[int]) -> bool:
        """The text layer is read as it is (see the module docstring and INDIC_BAD)."""
        bad = sum(_bad_char(ch.text[i]) for i in vis) + ch.unmapped
        if self.math is not None and ch.unmapped_math:
            # TeX math-font glyphs without a Unicode mapping (CMEX big operators and delimiters, CMSY norms) are
            # what the math reader reads from the layer, not a sign of a broken layer
            fnt = ch.font
            bad = sum(_bad_char(ch.text[i]) and not (fnt and _MATH_FONT.search(fnt[i] or "")) for i in vis) \
                + ch.unmapped - ch.unmapped_math
        usable = len(vis) >= MIN_LAYER_CHARS and bad <= MAX_BAD_SHARE * max(len(vis), 1)
        if usable and bad >= INDIC_BAD * max(len(vis), 1):
            ind = sum(0x0900 <= ord(ch.text[i][0]) <= 0x0DFF for i in vis if ch.text[i])
            usable = ind < INDIC_SHARE * len(vis)
        return usable

    def _two_frames(self, pg, segs, q: int, source, t) -> Page:
        """A text page with a sizeable part running quarter q (a sideways table beside upright text):
        each part is laid out in its own upright frame, the sideways part's blocks mapped back, and
        all blocks ordered together."""
        H, W = pg.gray.shape
        main = [s for s in segs if s.quarter != q]
        blocks = self._blocks(pg.gray, main, t, layer=pg)
        ps = turn(pg, q)
        Hs, Ws = ps.gray.shape
        side = [_from_text(s) for s in text_segments(text_words(ps.chars)) if s.quarter == 0]
        sblocks = self._blocks(ps.gray, side, t, layer=ps)
        back = (4 - q) % 4
        for s in side:
            s.box = turn_boxes(s.box, back, Ws, Hs)[0]
            s.words = [(turn_boxes(b, back, Ws, Hs)[0], w) for b, w in s.words]
            s.wloose = []   # loose boxes stay in the turned frame: not used after a turn
            s.quarter = q
        n = len(main)
        for b in sblocks:
            b.box = turn_boxes(b.box, back, Ws, Hs)[0]
            b.segs = [n + i for i in b.segs]
        return self._assemble(W, H, main + side, blocks + sblocks, source, t)

    def _probe_crops(self, gray: np.ndarray, lines) -> list[np.ndarray]:
        """Crops of the start (ORIENT_CROP pixels) of up to ORIENT_LINES wide lines: the widest tenth left
        out (scan streaks, rules), the rest spread evenly over the wider half."""
        lines = sorted(lines, key=lambda ln: -(ln.box[2] - ln.box[0]))
        if len(lines) > ORIENT_LINES:
            lines = lines[len(lines) // 10:]
            half = lines[: max(ORIENT_LINES, len(lines) // 2)]
            lines = [half[i] for i in np.linspace(0, len(half) - 1, ORIENT_LINES).round().astype(int)]
        return [C.crop_line_geo(gray, *self.rec.line_geometry(ln.centre, ln.H))[0][:, :ORIENT_CROP] for ln in lines]

    def _sample_conf(self, gray: np.ndarray, lines, sure: float = 2.0) -> tuple[float, float]:
        """Mean recognizer confidence (weighted by text length) over the probe's crops, as they are and
        turned half a turn (the latter skipped, -1, when the former reaches `sure`)."""
        if not lines:
            return 0.0, 0.0
        crops = self._probe_crops(gray, lines)
        r0 = self.rec(crops)
        w = np.array([max(len(s.strip()), 1) for s, _, _ in r0], np.float64)
        c0 = float(np.average([c for _, c, _ in r0], weights=w))
        if c0 >= sure:
            return c0, -1.0
        r2 = self.rec([np.ascontiguousarray(np.rot90(c, 2)) for c in crops])
        return c0, float(np.average([c for _, c, _ in r2], weights=w))

    def _sample_net(self, gray: np.ndarray, lines) -> tuple[float, float]:
        """(mean upright, mean upside-down probability) of the orientation net over the probe's crops."""
        if not lines:
            return 0.0, 0.0
        crops = self._probe_crops(gray, lines)
        W = max(8, int(np.ceil(max(c.shape[1] for c in crops) / 8) * 8))
        x = np.zeros((len(crops), 1, 32, W), np.float32)
        for i, c in enumerate(crops):
            x[i, 0, :, :c.shape[1]] = c
        lg = self.onet.run(None, {"x": x, "widths": np.array([c.shape[1] for c in crops], np.int64)})[0]
        p = np.exp(lg - lg.max(1, keepdims=True))
        p = p / p.sum(1, keepdims=True)
        w = np.array([c.shape[1] for c in crops], np.float64)
        return float(np.average(p[:, 0], weights=w)), float(np.average(p[:, 2], weights=w))

    def orient(self, gray: np.ndarray):
        """(quarter turns counter-clockwise that bring a scanned page upright, the detector's lines on
        the page so turned or None).  The orientation net, when present, passes pages it finds upright
        (ONET_SURE).  Otherwise our own recognizer reads a sample of lines; a page it reads at least
        ORIENT_SURE confidently stays as it is.  Otherwise the sample is also read turned half a turn,
        and the page turned a quarter (both ways) unless its lines are already long (ORIENT_QSKIP).
        The best reading wins when it reaches ORIENT_MIN and beats the page as it is by ORIENT_MARGIN
        (scripts the recognizer does not know read poorly every way and stay as they are)."""
        lines0 = self.det(gray)
        u0 = d0 = None
        if self.onet is not None:
            u0, d0 = self._sample_net(gray, lines0)
            if u0 >= ONET_SURE:
                return 0, lines0
        c0, c2 = self._sample_conf(gray, lines0, sure=ORIENT_SURE)
        if c0 >= ORIENT_SURE:
            return 0, lines0
        conf = {0: c0, 2: c2}
        if _run_length(lines0) >= ORIENT_QSKIP:
            # the upright lines are already long: a quarter turn, which must make them longer, is not tried
            lines1 = None
            conf[1] = conf[3] = 0.0
        else:
            g1 = np.ascontiguousarray(np.rot90(gray, 1))
            lines1 = self.det(g1)
            conf[1], conf[3] = self._sample_conf(g1, lines1)
        best = max(conf, key=conf.get)
        if best and (conf[best] < ORIENT_MIN or conf[best] - c0 < ORIENT_MARGIN):
            net_down = (best == 2 and d0 is not None and d0 >= ONET_DOWN and u0 <= ONET_UP
                        and conf[2] >= ORIENT_MIN and conf[2] - c0 >= ONET_MARGIN)
            if not net_down:
                best = 0
        if (best % 2 and _run_length(lines1) <= _run_length(lines0)
                and not (ORIENT_QSURE and conf[best] >= 0.85 and conf[best] - c0 >= ORIENT_QSURE)):
            best = 0  # a quarter turn must also make the lines longer (not just short sideways labels) -- unless it
            # reads far better (2026-11-25: sideways handwritten forms, short fields both ways, read 0.92 vs 0.3 as given)
        return best, (lines0 if best == 0 else lines1 if best == 1 else None)

    def page_from_image(self, gray: np.ndarray, t: dict | None = None, hires=None, upright: bool = False) -> Page:
        """upright=True (12-22, region crops): the image is read as it is, with no deskew or quarter-turn test."""
        t = t or {}
        a = 0.0
        if DESKEW and not upright:   # a scan turned a few degrees is read upright, its boxes then mapped back to the page as given
            gray, a = _deskew(gray)
            if a:
                t["deskew_deg"] = a
                if hires is not None:
                    hires.angle = a
        page = self._page_from_image(gray, t, hires=hires, upright=upright)
        if a and DESKEW_BACK:
            _skew_back(page, a)
        return page

    def _page_from_image(self, gray: np.ndarray, t: dict | None = None, hires=None, upright: bool = False) -> Page:
        """A page image (gray uint8) read by OCR, turned upright first (ORIENT)."""
        self._inl = None
        t = t or {}
        k, lines = 0, None
        if ORIENT and not upright:
            t0 = time.perf_counter()
            k, lines = self.orient(gray)
            t["orient_ms"] = 1000 * (time.perf_counter() - t0)
        H0, W0 = gray.shape
        if k:
            gray = np.ascontiguousarray(np.rot90(gray, k))
        t0 = time.perf_counter()
        segs = self.ocr_segments(gray, lines=lines)
        if TINY_DROP:
            segs = _drop_tiny(segs)
        if JUNK_CONF > 0:
            segs = [sg for sg in segs if not _junk_line(sg)]
        t["ocr_ms"] = 1000 * (time.perf_counter() - t0)
        if self.mathv1 is not None and segs:
            t0 = time.perf_counter()
            segs = self._scan_math_v1(gray, segs, hires=hires if not k else None)
            t["math_ms"] = 1000 * (time.perf_counter() - t0)
        elif self.mathscan is not None and segs:
            t0 = time.perf_counter()
            segs = self._scan_math(gray, segs)
            t["math_ms"] = 1000 * (time.perf_counter() - t0)
        side = self._side_part(gray, segs, t) if SIDE_SCAN and not upright and segs else None
        if side:
            segs, spage = side
        page = self._finish(gray, segs, "ocr", t)
        if side:
            n = len(page.segs)
            for b in spage.blocks:
                b.segs = [n + i for i in b.segs]
            page = self._assemble(page.width, page.height, page.segs + spage.segs, page.blocks + spage.blocks, "ocr", t)
        if k:
            _turn_back(page, k, W0, H0)
        return page

    def _side_part(self, gray: np.ndarray, segs: list, t: dict):
        """_two_frames for scans: a sizeable part running sideways beside upright text (a turned table under an upright
        running head).  -> (the upright segments, the sideways part as a page in this frame), or None.
        Only looked for when the upright read leaves many character-sized marks that line up vertically."""
        t0 = time.perf_counter()
        good = np.array([sg.box for sg in segs if sg.conf >= SIDE_SCAN_CONF and len(sg.text) >= 3], np.float32).reshape(-1, 4)
        found = _vertical_marks(gray, good)
        t["side_gate_ms"] = 1000 * (time.perf_counter() - t0)
        if not found:
            return None
        H, W = gray.shape

        def lines_at(q):   # the detector's lines on the page turned q quarters, without those the upright read already has
            g = np.ascontiguousarray(np.rot90(gray, q))
            return g, [ln for ln in self.det(g) if _overlap(turn_boxes(np.asarray(ln.box, np.float32).reshape(1, 4), 4 - q, g.shape[1], g.shape[0])[0], good) < 0.3]

        gs, lines = lines_at(1)
        if sum((ln.box[2] - ln.box[0]) / max(ln.H, 1.0) * 2 for ln in lines) < SIDE_MIN_CHARS:   # about two characters per line height
            return None
        up, down = self._sample_conf(gs, lines)
        q = 1 if up >= down else 3
        if max(up, down) < SIDE_SCAN_CONF:
            return None
        if q == 3:
            gs, lines = lines_at(3)
        geo, hwp = self._ocr_geo, self._hwp   # the upright read's per-line crops, used again by its own layout below
        ss = self.ocr_segments(gs, lines=lines)
        n = sum(len(sg.text) for sg in ss)
        page = None
        if n >= SIDE_MIN_CHARS and sum(sg.conf * len(sg.text) for sg in ss) >= SIDE_SCAN_CONF * n:
            inl, self._inl = self._inl, None
            if self.mathv1 is not None:
                ss = self._scan_math_v1(gs, ss)
            page = self._finish(gs, ss, "ocr", {})
            _turn_back(page, q, W, H)
            page.rotation = 0
            self._inl = inl
        self._ocr_geo, self._hwp = geo, hwp
        if page is None or not page.segs:
            return None
        for sg in page.segs:
            sg.line += 100_000   # line numbers apart from the upright read's
        sb = np.array([sg.box for sg in page.segs], np.float32).reshape(-1, 4)
        x0, y0, x1, y1 = sb[:, 0].min(), sb[:, 1].min(), sb[:, 2].max(), sb[:, 3].max()
        keep = []
        for sg in segs:   # what the upright read made of the sideways part goes
            cx, cy = (sg.box[0] + sg.box[2]) / 2, (sg.box[1] + sg.box[3]) / 2
            inside = x0 <= cx <= x1 and y0 <= cy <= y1 and (sg.conf < SIDE_SCAN_CONF or len(sg.text) < 3)
            if not inside and _overlap(sg.box, sb) < 0.3:
                keep.append(sg)
        t["side_ms"] = 1000 * (time.perf_counter() - t0)
        return keep, page

    def _finish(self, gray, segs, source, t, layer=None) -> Page:
        H, W = gray.shape
        stray = STRAY_HAN and _stray_han_page(segs)
        if stray:
            segs = _drop_stray_han(segs)
        blocks = self._blocks(gray, segs, t, layer)
        if MINSCRIPT or STRAY2:   # after layout (12-20 v2: dropping before it re-shaped blocks and tables), never in tables
            keep = {id(s) for s in segs}
            if MINSCRIPT:
                keep &= {id(s) for s in _drop_minor_script(segs)}
            if STRAY2:
                keep &= {id(s) for s in _drop_stray_short(segs)}
            for bl in blocks:
                if bl.label != "table":
                    bl.segs = [i for i in bl.segs if id(segs[i]) in keep]
            blocks = [bl for bl in blocks if bl.segs or bl.label in ("table", "figure") or bl.html]
        if UNREAD > 0 and (source == "ocr" or UNREAD_HYB):   # 12-22 night: what no reader could read is not text (photos, stamps, logos); after layout, never in tables
            _drop_unread(segs, blocks, UNREAD if source == "ocr" else UNREAD_HYB)
            blocks = [bl for bl in blocks if bl.segs or bl.label in ("table", "figure") or bl.html]
        if MARGINNUM:   # 12-20 plan 1D: a margin column of line numbers is page furniture, not part of the prose
            blocks = _margin_numbers(segs, blocks, W)
        if CODEBLK:   # 12-20 plan 1D: code listings as <pre> blocks with their indentation
            _code_blocks(segs, blocks, layer)
        if stray or (STRAY_HAN and not any(_HAN_RE.search(sg.text) for sg in segs)):
            # table cells are read again by the table reader: its HTML gets the same cleaning (a page with no Han
            # left in its lines has none in its tables either)
            for bl in blocks:
                if bl.html and _HAN_RE.search(bl.html):
                    bl.html = _HAN_RE.sub("", bl.html)
        obst = list(getattr(layer, "image_boxes", []) or []) if layer is not None and getattr(layer, "turned", 0) == 0 else []
        if COLSPLIT:
            blocks = _split_columns(segs, blocks)
        return self._assemble(W, H, segs, blocks, source, t, obst)

    def _assemble(self, W, H, segs, blocks, source, t, obstacles=None) -> Page:
        blocks = L.order_blocks(blocks, segs, W, H, self.order, obstacles)
        if FURN_MAXW > 0:   # 12-22: a running header / footer is short; a multi-line block of many words is body text
            for bl in blocks:
                if bl.label == "page_furniture" and len(bl.segs) >= 2 and \
                        sum(len(segs[i].text.split()) for i in bl.segs) >= FURN_MAXW:
                    bl.label = "text"
        page = Page(width=W, height=H, segs=segs, blocks=blocks, source=source, timings=t)
        page.html = page_html(page)
        return page

    # ----------------------------------------------------------------- blocks
    def _blocks(self, gray, segs, t, layer=None) -> list:
        """Blocks of one upright frame: layout, label fixes, table structure, math (text layer only).
        `layer`: the frame's PdfPage on text pages, None on scans."""
        t0 = time.perf_counter()
        hwv = {}
        n_ocr = sum(1 for sg in segs if sg.source == "ocr")
        n_alt = sum(1 for sg in segs if sg.alt is not None)
        # 2026-11-25: layout and tables see L's readings (H_rec's text moved WordGraph's tables); H's text returns after.
        # Only on pages where H replaced few lines (print pages); a handwriting page keeps H's text for its layout.
        hwp = getattr(self, "_hwp", None)
        print_page = HW_LAYOUT_GATE and hwp is not None and hwp < HW_LAYOUT_GATE
        if HW_LAYOUT_L and n_alt and (n_alt <= HW_LAYOUT_L_MAX * max(n_ocr, 1) or print_page):
            for i, sg in enumerate(segs):
                if sg.alt is not None:
                    hwv[i] = (sg.text, sg.words)
                    sg.text, sg.words = sg.alt
        elif HW_LAYOUT_LINE and n_alt:
            # 2026-11-26: H-heavy page: per line, the layout still sees L's reading where L was already confident (a print
            # line H only touched up); lines L read badly (handwriting) keep H's text
            for i, sg in enumerate(segs):
                if sg.alt is not None and sg.alt_conf >= HW_LAYOUT_LINE:
                    hwv[i] = (sg.text, sg.words)
                    sg.text, sg.words = sg.alt
        _cl = {}
        if os.environ.get("MYNA_CLAY", "1") != "0":   # 12-20 diagnostic: layout sees the layout-only C reading
            for i, sg in enumerate(segs):
                v = getattr(sg, "clay", None) if sg.source == "ocr" else None
                if v is not None:   # every C line: C v2 also moves character positions (word boxes), not only text
                    _cl[i] = (sg.text, sg.words, sg.wspaced, sg.conf)
                    _pp = os.environ.get("MYNA_CLAY_PARTS", "twsc")
                    if "t" in _pp: sg.text = v[0]
                    if "w" in _pp: sg.words = v[1]
                    if "s" in _pp: sg.wspaced = v[2]
                    if "c" in _pp: sg.conf = v[3]
        cjk = any(sg.wspaced is not None for sg in segs)
        blocks = self._layout(gray, segs, zh=cjk)
        has_tab = any(b.label == "table" for b in blocks)   # 11-30 PASS2_GATE: an extra table pass only where pass 1 found a table
        if HW_TABLES_L and n_alt > len(hwv) and n_alt and not cjk and (not hwv or HW_LAYOUT_LINE) and (has_tab or not PASS2_GATE):
            # 2026-11-26: a handwriting-heavy page keeps H's text for its layout, but its TABLES come from a layout pass on
            # L's readings (H's text made WordGraph lose tables on print pages); cells keep H's text
            from dataclasses import replace as _rep
            segL = [_rep(sg, text=sg.alt[0], words=sg.alt[1]) if sg.alt is not None else sg for sg in segs]
            blocks = _merge_tables(blocks, self._layout(gray, segL, zh=cjk), segs)
        if cjk and (self.structure_zh is None or ZH_TWOPASS) and (has_tab or not PASS2_GATE):
            # Han / kana lines: the page layout model groups paragraphs best from character words but finds tables from
            # the space-split words; its tables come from a second pass on those
            blocks = _merge_tables(blocks, self._layout(gray, [_spaced(sg) for sg in segs]), segs)
        elif cjk and self.structure_zhtab is not None and (has_tab or not PASS2_GATE or ZH_TABLES == "tab"):
            alt = self._layout(gray, segs, st=self.structure_zhtab)
            if ZH_TABLES == "tab":   # the table model alone decides what is a table
                for bl in blocks:
                    if bl.label == "table":
                        bl.label = "text"
            blocks = _merge_tables(blocks, alt, segs)
        for i, (tx, wd, wsp, cf) in _cl.items():
            segs[i].text, segs[i].words, segs[i].wspaced, segs[i].conf = tx, wd, wsp, cf
        t["layout_ms"] = 1000 * (time.perf_counter() - t0)
        _relabel(blocks, segs, layer, gray.shape[0])
        if SEL2_TABLE and getattr(self, "_ocr_geo", None):
            self._sel2_tables(blocks, segs)
        if HW_TABLE_L:   # 2026-11-25: table cells keep L's reading (H_rec re-reads of short printed cells cost ODB table ED)
            for bl in blocks:
                if bl.label == "table":
                    for i in bl.segs:
                        if segs[i].alt is not None:
                            segs[i].text, segs[i].words = segs[i].alt
                            segs[i].hw = False; segs[i].alt = None
        if TABLE_HEADS:
            blocks = _glue_table_heads(blocks, segs)
        t0 = time.perf_counter()
        if GRID_GROW and any(b.label == "table" for b in blocks):
            blocks = self._grid_grow(blocks, segs, gray)
        if TAB_STACK:
            blocks = _stack_tables(blocks, segs)
        self._tables(blocks, segs)
        if BULLET_TABLES:
            _demote_bullet_tables(blocks)
        t["tables_ms"] = 1000 * (time.perf_counter() - t0)
        if hwv:
            in_tab = {i for bl in blocks if bl.label == "table" for i in bl.segs}
            for i, (tx, ws) in hwv.items():
                if i not in in_tab:
                    segs[i].text, segs[i].words = tx, ws
        if MATH_INLINE and getattr(self, "_inl", None):
            t0 = time.perf_counter()
            self._inline_after_layout(gray, segs, blocks)
            t["inline_ms"] = 1000 * (time.perf_counter() - t0)
        if self.math is not None and layer is not None:
            t0 = time.perf_counter()
            self._math(blocks, segs, layer)
            t["math_ms"] = t.get("math_ms", 0.0) + 1000 * (time.perf_counter() - t0)
        return blocks

    def _layout(self, gray, segs, zh=False, st=None) -> list:
        """Layout blocks: WordGraph (with the page's ruling lines when the model takes them), else the
        simple stand-in.  zh: the page's OCR words are Han / kana characters (wordgraph_zh.onnx when present)."""
        H, W = gray.shape
        if RTL_MIRROR > 0 and segs and not getattr(self, "_mirrored", False) and _rtl_letters(segs) >= RTL_MIRROR:
            # v2: the blocks (grouping, order) stay those of the page as it is; each takes the majority label its
            # segments got in the mirrored pass (labels are invariant under the flip, WordGraph learned LTR geometry)
            self._mirrored = True
            try:
                blocks = self._layout(gray, segs, zh, st)
                mb = self._layout(np.ascontiguousarray(gray[:, ::-1]), [_mirror_seg(sg, W) for sg in segs], zh, st)
            finally:
                self._mirrored = False
            lab = {}
            for b in mb:
                for i in b.segs:
                    lab[i] = b.label
            from collections import Counter as _C
            for bl in blocks:
                votes = _C(lab[i] for i in bl.segs if i in lab)
                if votes:
                    bl.label = votes.most_common(1)[0][0]
            return blocks
        if st is None:
            st = self.structure_zh if zh and self.structure_zh is not None else self.structure
        if st is not None and segs:
            rules = None
            if st.uses_rules and gray.size > 1:
                sb = np.array([s.box[:4] for s in segs], np.float32).reshape(-1, 4)
                rules = find_rules(gray, float(_fmedian(sb[:, 3] - sb[:, 1])), sb)
            return st.blocks(segs, W, H, rules)
        return L.blocks_simple(segs, W, H)

    def _sel2_tables(self, blocks, segs) -> None:
        """2026-11-26: with the selective second pass in L, the L-read lines inside table blocks are read again with the full
        pass (sel2 changed table cells: ODB TEDS -0.6); their text and word boxes are replaced before the cells are built."""
        rec = getattr(self.rec, "recs", {}).get("L")
        sess = getattr(rec, "sess_topk", None) if rec is not None else None
        if sess is None or not hasattr(sess, "cfg"):
            return
        todo = [i for bl in blocks if bl.label == "table" for i in bl.segs
                if segs[i].source == "ocr" and segs[i].line in self._ocr_geo and self._ocr_geo[segs[i].line][4] == "L"]
        if not todo:
            return
        sess.force = True
        try:
            reads = rec([self._ocr_geo[segs[i].line][0] for i in todo])
        finally:
            sess.force = False
        for i, (text, conf, xs) in zip(todo, reads):
            text = text.strip() if text else ""
            if text and text != segs[i].text:
                crop, x0, sx, box, _ = self._ocr_geo[segs[i].line]
                segs[i].text, segs[i].words = text, _ocr_words(text, xs, x0, sx, box)

    def _grid_grow(self, blocks, segs, gray) -> list:
        """GRID_GROW: each ruled grid holding (most of) a table block becomes one table block of every segment whose
        centre lies inside it; kept only when that reads as a >= 2-column table that is not a list."""
        read = self.structure.table_html if self.structure is not None else self.tables
        if read is None or not segs:
            return blocks
        sb = np.array([s.box[:4] for s in segs], np.float32).reshape(-1, 4)
        unit = float(_fmedian(sb[:, 3] - sb[:, 1]))
        hr, vr = find_rules(gray, unit, sb)
        cx = (sb[:, 0] + sb[:, 2]) / 2; cy = (sb[:, 1] + sb[:, 3]) / 2
        for gx0, gy0, gx1, gy1 in _grid_regions(hr, vr, unit):
            def share(b):
                ix = max(0.0, min(gx1, float(b[2])) - max(gx0, float(b[0]))); iy = max(0.0, min(gy1, float(b[3])) - max(gy0, float(b[1])))
                return ix * iy / max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
            mem = [bl for bl in blocks if bl.label == "table" and share(bl.box) > 0.5]
            if not mem:
                continue
            # v2 guard 1: only rescue fragments; a table piece inside the grid that already reads as a table stays as is
            if any((lambda h_: h_ and _table_columns(h_) >= 2 and not _list_table(h_))(read([_spaced(segs[i]) for i in bl.segs])) for bl in mem):
                continue
            # v2 guard 2: a real column grid (>= 3 vertical rules over half the grid's height, >= 3 horizontal over half its width);
            # a page frame / text box around a table or a worksheet does not have one
            gw, gh = gx1 - gx0, gy1 - gy0
            nvl = sum(1 for r in vr if gx0 - 2 <= (r[0] + r[2]) / 2 <= gx1 + 2 and min(gy1, r[3]) - max(gy0, r[1]) >= 0.5 * gh)
            nhl = sum(1 for r in hr if gy0 - 2 <= (r[1] + r[3]) / 2 <= gy1 + 2 and min(gx1, r[2]) - max(gx0, r[0]) >= 0.5 * gw)
            if nvl < 3 or nhl < 3:
                continue
            tol = 0.3 * unit
            inside = [i for i in range(len(segs)) if gx0 - tol <= cx[i] <= gx1 + tol and gy0 - tol <= cy[i] <= gy1 + tol]
            ins = set(inside)
            if not inside or any(bl.label == "table" and ins <= set(bl.segs) for bl in blocks):
                continue   # one table block already holds the whole grid
            h = read([_spaced(segs[i]) for i in inside])
            if not (h and _table_columns(h) >= 2 and not _list_table(h)):
                continue
            nb = Block(label="table", segs=inside, box=np.array([gx0, gy0, gx1, gy1], np.float32))
            out, placed = [], False
            for bl in blocks:
                if not placed and ins & set(bl.segs):
                    out.append(nb); placed = True
                rest = [i for i in bl.segs if i not in ins]
                if rest == bl.segs:
                    out.append(bl)
                elif rest:
                    bx = sb[rest]
                    out.append(Block(label=bl.label, segs=rest, box=np.array([bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()], np.float32), html=bl.html))
            blocks = out
        return blocks

    def _tables(self, blocks, segs) -> None:
        """Each table block's HTML.  A table block whose structure cannot be read, or that comes out as a single
        column (a run of paragraphs or a list the layout model took for a table), becomes text."""
        read = self.structure.table_html if self.structure is not None else self.tables
        if read is None:
            return
        for bl in blocks:
            if bl.label == "table":
                h = read([_spaced(segs[i]) for i in bl.segs])
                if h and TAB_ROWSEG and _table_columns(h) >= 2 and _one_line_rows(segs, bl.segs):
                    self.stats_rowseg = getattr(self, "stats_rowseg", 0) + 1
                    h = None
                if h and _table_columns(h) >= 2 and not (LIST_TABLES and _list_table(h)) and not (SPARSE_TABLE and _sparse_table(h)):
                    bl.html = h
                else:
                    bl.label = "list" if h and LIST_TABLES and _list_table(h) else "text"

    def _math(self, blocks, segs, layer) -> None:
        """Formulas from the text layer, written into the blocks' segments as LaTeX."""
        fnt = layer.chars.font
        for bl in blocks:
            if bl.label in ("table", "figure"):
                continue
            ids = [c for si in bl.segs for wc in segs[si].chars for c in wc]
            if not ids:
                continue
            if len(ids) > MATH_WIN:
                # a long block: only its lines with a math-looking character, and the lines next to them (fraction
                # parts, limits, a formula broken over lines), go through the math net; the rest is prose
                sl = [[c for wc in segs[si].chars for c in wc] for si in bl.segs]
                hit = [any(looks_math(layer.chars.text[c], fnt[c] if fnt else "") for c in li) for li in sl]
                keep = [any(hit[max(0, j - 1): j + 2]) for j in range(len(sl))]
                ids = [c for li, k in zip(sl, keep) if k for c in li]
                if not ids:
                    continue
            forms, _ = self.math.read(layer.chars, ids, layer.rules, bl.box, display=bl.label == "equation")
            if forms and PROSE_MATH and bl.label != "equation":
                forms = [f for f in forms if not _prose_form(f, layer.chars, fnt)]
            if forms:
                _apply_math(segs, bl, forms, layer.chars, bl.label == "equation")

    # ----------------------------------------------------------------- files
    def _marks(self, src: str, index: int, page: Page) -> None:
        """12-14: struck-through and underlined words wrapped in <s> / <u> in the page HTML (vendored shrike 0.2.0).
        Text-layer words and strokes come from the PDF itself; scanned regions use this page's own OCR words
        (upright lines only), so no other OCR engine is ever run.  A failure leaves the page unmarked."""
        from .shrike import detect, mark_html
        t0 = time.perf_counter()
        try:
            k = 72.0 / (page.dpi if page.dpi >= 30 else 200.0)   # page pixels -> PDF points (shrike's as_pdf: 200 dpi default)
            items = [dict(text=w, x0=float(b[0]) * k, y0=float(b[1]) * k, x1=float(b[2]) * k, y1=float(b[3]) * k)
                     for sg in page.segs if sg.source != "text" and sg.quarter == 0 for b, w in sg.words if w.strip()]
            if MARKS_SCAN:   # the pixel path on scanned regions too (+374-629 ms per scanned page, ~+0.03 PB2)
                if is_pdf(src) or not MARKS_IMG_DIRECT:
                    spans = detect(src, pages=[index], model=self.marks, words={index: items})
                else:
                    spans = _image_marks(src, index, self.marks, items)
            elif is_pdf(src) and page.source != "ocr":   # 12-14 (user: option b): text-layer marks only
                spans = detect(src, pages=[index], model=self.marks, mode="text",
                               raw={index: page.shrike_raw} if page.shrike_raw is not None else None)
            else:
                spans = []
            fb = [np.asarray(sg.box, np.float32)[:4] for sg in page.segs if "$" in sg.text]   # segments read as LaTeX ...
            fb += [np.asarray(bl.box, np.float32)[:4] for bl in page.blocks if bl.label == "equation"]   # ... and equations
            mbs = [m for m in (page.math_boxes, np.array(fb, np.float32).reshape(-1, 4) if fb else None) if m is not None and len(m)]
            if spans and mbs:
                # 12-14: a "mark" over math (math-font glyphs, or words this page reads as LaTeX) is a fraction bar / overline /
                # rule, not a struck or underlined phrase
                mb = np.concatenate(mbs)
                s_ = 1.0 / k
                kept = []
                for sp in spans:
                    x0, y0, x1, y1 = (v * s_ for v in sp["bbox"])
                    ix = np.clip(np.minimum(mb[:, 2], x1) - np.maximum(mb[:, 0], x0), 0, None)
                    iy = np.clip(np.minimum(mb[:, 3], y1) - np.maximum(mb[:, 1], y0), 0, None)
                    if float((ix * iy).max()) < 0.3 * max((x1 - x0) * (y1 - y0), 1e-6):   # < 30 % of the span over math
                        kept.append(sp)
                spans = kept
            page.marks = spans
            if spans:   # 12-14: never inside $...$ / $$...$$ (a fraction bar read as an underline broke the LaTeX)
                maths = []

                def _hold(m):
                    maths.append(m.group(0))
                    return f"\x00M{len(maths) - 1}\x00"
                held = re.sub(r"\$\$.+?\$\$|\$[^$\n]+?\$", _hold, page.html, flags=re.S)
                page.html = re.sub(r"\x00M(\d+)\x00", lambda m: maths[int(m.group(1))], mark_html(held, spans))
        except Exception as e:  # noqa: BLE001
            page.timings["marks_err"] = f"{type(e).__name__}: {e}"[:200]
        page.timings["marks_ms"] = 1000 * (time.perf_counter() - t0)

    def convert(self, path: str, max_pages: int = 0, script: str | None = None, text_type: str = "auto", regions=None):
        """Yield (index, Page) for each page of a PDF or a multi-page TIFF (the first `max_pages` when > 0), or
        (0, Page) for another image file.  PDF or image is decided by the file's bytes, not its name; a file that is neither
        raises ValueError.

        Optional hints (12-22), for the lines Myna reads from the image (a PDF's own text layer is used as it is):
          script     None / "auto" (default: the router decides per line), "latin", "cyrillic", "greek", "cjk", "chinese",
                     "japanese", "korean", or an Indic / SE-Asian / other script name ("devanagari", "tamil", "arabic",
                     "hebrew", "khmer", "thai", ...; see route.SCRIPT_HINTS).  Every line is read by that script's reader
                     and no rescue moves it elsewhere; for a non-Latin script the Latin-only handwriting reader is off.
          text_type  "auto" (default), "printed" (the handwriting reader is never used) or "handwritten" (every Latin line
                     is read by the handwriting reader and its reading kept).
          regions    per-box instructions in the frame of Myna's JSON output: hints, "ignore" and "add" boxes (a path, a
                     JSON string, a dict or a list; see regions.py).
        The hints hold for this call only; with the defaults the output is exactly that of a call without them."""
        from . import regions as _R
        regs = _R.load(regions)
        from .route import SCRIPT_HINTS, TEXT_TYPES
        script = None if script in (None, "", "auto") else str(script).lower()
        text_type = (text_type or "auto").lower()
        if script is not None and script not in SCRIPT_HINTS:
            raise ValueError(f"script={script!r}: use one of auto, " + ", ".join(sorted(SCRIPT_HINTS)))
        if text_type not in TEXT_TYPES:
            raise ValueError(f"text_type={text_type!r}: use one of " + ", ".join(TEXT_TYPES))
        hint = None if script is None and text_type == "auto" else {"script": script, "text_type": text_type}
        for item in self._convert(path, max_pages, hint, regs):
            yield item

    def _set_hint(self, hint):
        if hasattr(self.rec, "hint"):
            self.rec.hint = hint

    def _convert(self, path: str, max_pages: int, hint, regs=None):
        try:
            yield from self._convert_pages(path, max_pages, hint, regs or {})
        finally:
            self._set_hint(None)

    def _hinted(self, fn, script, text_type):
        """fn() run with a hint (regions); the hint is cleared afterwards."""
        self._set_hint(None if script is None and text_type == "auto" else {"script": script, "text_type": text_type})
        try:
            return fn()
        finally:
            self._set_hint(None)

    def _read_box(self, gray, k: int = 0):
        """12-22: a region crop read as the page was (turned k quarters, as the page's own reading turned it; no deskew
        or turn test of its own), its boxes mapped back to the crop as displayed; when the detector finds no line in
        it, the box is one line."""
        H0, W0 = gray.shape
        g = np.ascontiguousarray(np.rot90(gray, k)) if k else gray
        p = self.page_from_image(g, upright=True)
        if not any(sg.text.strip() for sg in p.segs):
            from .detect import Line
            h, w = g.shape
            ln = Line(np.array([[0.0, h / 2.0], [w - 1.0, h / 2.0]], np.float32), 0.5 * h, 1.0,
                      np.array([0, 0, w, h], np.float32))
            p = self._finish(g, self.ocr_segments(g, lines=[ln]), "ocr", {})
        if k:
            _turn_back(p, k, W0, H0)
        return p

    def _regions(self, page, rs, reread, image, hint=None):
        from . import regions as _R
        h = hint or {}
        n = _R.apply(page, rs, lambda s, tt: self._hinted(reread, s, tt), image,
                     lambda g, s, tt: self._hinted(lambda: self._read_box(g, (int(page.rotation) // 90) % 4), s, tt),
                     default=(h.get("script"), h.get("text_type") or "auto"))
        page.timings["regions"] = n

    def _convert_pages(self, path: str, max_pages: int, hint, regs):
        if is_pdf(path):
            if _OPEN_DOCS[0] == 0:
                # pdfium keeps font state across documents (the first document using a font gets other glyph
                # boxes than later ones), so a page's reading would depend on what the process read before.
                # A fresh library per document makes every reading independent.
                _pdfium_lib.destroy_lib(); _pdfium_lib.init_lib()
            pdf = pdfium.PdfDocument(path)
            from .pdfpage import PAGE_SIZES
            PAGE_SIZES.clear()   # sizes are keyed by id(pdf): nothing from an earlier document may survive
            _OPEN_DOCS[0] += 1
            try:
                n = len(pdf)
                for i in range(n if not max_pages else min(n, max_pages)):
                    self._set_hint(hint)   # per page: another convert() on this Converter may have run in between
                    page = self.page_from_pdf(pdf, i)
                    self._set_hint(None)
                    from .pdfpage import PAGE_SIZES
                    sz = PAGE_SIZES.pop((id(pdf), i), None)   # recorded by load_page: no second page load
                    w_pt, h_pt = sz if sz is not None else pdf[i].get_size()   # as displayed; a page turned to read it keeps its scale
                    page.dpi = 72.0 * max(page.width, page.height) / max(w_pt, h_pt, 1e-6)
                    rs = regs.get(i, []) + regs.get(None, [])
                    if rs:   # 12-22: user regions (the page is read again for hinted boxes; add boxes from a render)
                        def _img(pg_=page, i_=i):
                            bmp = pdf[i_].render(scale=pg_.width / max(w_pt, 1e-6), grayscale=True, draw_annots=True)
                            g = np.array(bmp.to_numpy(), copy=True); bmp.close()
                            g = g[..., 0] if g.ndim == 3 else g
                            return g if g.shape == (int(pg_.height), int(pg_.width)) else cv2.resize(g, (int(pg_.width), int(pg_.height)))
                        self._regions(page, rs, lambda i_=i: self.page_from_pdf(pdf, i_), _img, hint)
                    if self.marks is not None:
                        self._marks(path, i, page)
                    yield i, page
            finally:
                pdf.close()
                _OPEN_DOCS[0] -= 1
            return
        dpi = image_dpi(path)
        frames = _tiff_frames(path) or [read_image(path)]   # a multi-page TIFF gives one page per frame
        for i, gray in enumerate(frames[:max_pages] if max_pages else frames):
            self._set_hint(hint)
            page = self.page_from_image(gray)
            self._set_hint(None)
            page.dpi = dpi
            rs = regs.get(i, []) + regs.get(None, [])
            if rs:   # 12-22: user regions
                self._regions(page, rs, lambda g_=gray: self.page_from_image(g_), lambda g_=gray: g_, hint)
            if self.marks is not None:
                self._marks(path, i, page)
            yield i, page


LAYER_FIX = os.environ.get("MYNA_LAYER_FIX", "1") == "1"   # 12-04: _layer_glyph_fixes
_LIGS = ("ff", "fi", "fl", "ffi", "ffl", "ft", "st")
LIG_T = os.environ.get("MYNA_LIG_T", "1") == "1"   # 12-22 night: also the t ligatures of Calibri / Carlito / Lato (ti tt tti)
_LIGS_T = ("ti", "tt", "tti")
_LIG_CHAR = {"ff": "\ufb00", "fi": "\ufb01", "fl": "\ufb02", "ffi": "\ufb03", "ffl": "\ufb04", "ft": "\ufb05", "st": "\ufb06"}
_LIG_T1 = {"\x1b": "ff", "\x1c": "fi", "\x1d": "fl", "\x1e": "ffi", "\x1f": "ffl"}
_SPACING_ACCENT = {"\u00b4": "\u0301", "\u00a8": "\u0308", "\u02c6": "\u0302", "\u02dc": "\u0303",   # spacing modifiers only:
                   "\u00b8": "\u0327", "\u02da": "\u030a", "\u02c7": "\u030c", "\u02d8": "\u0306", "\u00af": "\u0304",  # ASCII ^ ~ `
                   "\u02d9": "\u0307"}                                                                             # are real text


def _in_word(ch, j) -> bool:
    """12-04: the letter has a same-font, similar-size letter neighbour (it is inside a word, as text accents are)."""
    for k in (j - 1, j + 1):
        if 0 <= k < len(ch) and ch.text[k] and ch.text[k].isalpha() and (not ch.font or ch.font[k] == ch.font[j]) \
                and abs(float(ch.size[k]) - float(ch.size[j])) <= 0.15 * max(float(ch.size[j]), 1.0):
            return True
    return False


def _text_nbr(ch, i) -> bool:
    """12-04: a ligature control code inside text: a letter neighbour that is a non-math glyph in the code's own font."""
    from .textlines import _math_glyph
    for j in (i - 1, i + 1):
        if 0 <= j < len(ch) and ch.text[j] and ch.text[j].isalpha() and not _math_glyph(ch, j) \
                and (not ch.font or ch.font[j] == ch.font[i]):
            return True
    return False


def _layer_glyph_fixes(ch) -> None:
    """12-04: text-layer glyph repairs (olmOCR multi_column misses).
    (1) TeX fonts without ToUnicode give their ligatures as control codes 0x1B-0x1F, which ended the word ('non uorescent'):
        each becomes the ligature (ff fi fl ffi ffl) that makes the surrounding letters a lexicon word (render.VOCAB),
        else the T1 table's.
    (2) An accent drawn as its own spacing glyph over a letter ('o' + U+00B4): composed into the letter (NFC), the accent
        glyph made invisible.  Math-font glyphs are left alone."""
    from . import render as _R
    from .textlines import _math_glyph
    n = len(ch)
    if not n:
        return
    txt = ch.text
    for i in range(n):
        c = txt[i]
        if c in _LIG_T1 and not _math_glyph(ch, i) and _text_nbr(ch, i):
            a = i - 1
            while a >= 0 and txt[a] and txt[a].isalpha():
                a -= 1
            b = i + 1
            while b < n and txt[b] and (txt[b].isalpha() or txt[b] in _LIG_T1):
                b += 1
            left = "".join(txt[a + 1:i]); right = "".join(_LIG_T1.get(t, t) for t in txt[i + 1:b])
            pick = _LIG_T1[c]
            if _R.VOCAB and (left or right):
                ok = [g for g in _LIGS if (left + g + right).lower() in _R.VOCAB]
                if ok:
                    pick = pick if pick in ok else ok[0]
            txt[i] = _LIG_CHAR[pick]   # one code point (glyph text stays a single character); render expands it
        elif c in _SPACING_ACCENT and not _math_glyph(ch, i):
            # the letter under the accent: nearest in drawing order whose box spans the accent's centre and lies below it
            # (TeX may draw the accent after the whole word: 'Rhone-Alpes' then the circumflex)
            cx = (float(ch.tight[i, 0]) + float(ch.tight[i, 2])) / 2
            ay = (float(ch.tight[i, 1]) + float(ch.tight[i, 3])) / 2
            best = None
            for j in range(max(0, i - 40), min(n, i + 41)):
                if j == i or not txt[j] or len(txt[j]) != 1 or not txt[j].isalpha() or ch.invisible[j] or ch.quarter[j] != ch.quarter[i]:
                    continue
                if _math_glyph(ch, j) or (ch.font and ch.font[j] != ch.font[i]):
                    continue   # 12-04: math accents (\bar from cmr over a cmsy / cmmi letter) are GlyphTree's, never composed
                if not _in_word(ch, j):
                    continue   # 12-04: an accented single letter (\tilde u in an unrecognised math font) is math, not a word
                x0, y0, x1, y1 = (float(v) for v in ch.tight[j])
                h = max(y1 - y0, 1.0)
                if x0 - 1 <= cx <= x1 + 1 and y0 - 1.2 * h <= ay <= y1 + 0.6 * h:
                    if best is None or abs(j - i) < abs(best - i):
                        best = j
            if best is not None:
                comp = unicodedata.normalize("NFC", txt[best] + _SPACING_ACCENT[c])
                if len(comp) == 1:
                    txt[best] = comp
                    ch.invisible[i] = True   # the accent glyph: not read again ...
                    if not hasattr(ch, "absorbed"):
                        ch.absorbed = set()
                    ch.absorbed.add(i)   # ... and textlines skips it without ending the word


# 12-14 (text-layer hygiene A1): Symbol / dingbat fonts give their glyphs as private-use code points U+F020-F0FF (the
# font's own 8-bit code + 0xF000).  _splice used to OCR those lines and the reader turned bullets into "10", "0", "14".
# Adobe Symbol encoding: the code's real character.  Dingbat fonts: a known bullet / box / tick glyph, otherwise a plain
# bullet when the glyph starts its line or word (a list marker); anything else is left to _splice as before.
PUA_MAP = os.environ.get("MYNA_PUA_MAP", "1") == "1"
_SYMBOL_ENC = dict(zip(range(0x20, 0x7F),
    " !∀#∃%&∋()∗+,−./0123456789:;<=>?≅"
    "ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣ"
    "ΤΥςΩΞΨΖ[∴]⊥_‾"
    "αβχδεφγηιϕκλμνοπθρσ"
    "τυϖωξψζ{|}∼"))
_SYMBOL_ENC.update(zip(range(0xA1, 0xFF),
    "ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥"
    "×∝∂•÷≠≡≈…⏐⎯↵ℵℑℜ℘⊗⊕∅"
    "∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧"
    "∨⇔⇐⇑⇒⇓◊〈®©™∑⎛⎜⎝⎡⎢⎣⎧"
    "⎨⎩⎪€〉∫⌠⎮⌡⎞⎟⎠⎤⎥⎦⎫⎬⎭"))
_SYMBOL_ENC.pop(0xF0, None)   # the Apple logo slot: no Unicode character
_SYMBOL_ENC[0xA0] = "\u20ac"
_WINGDINGS = {0x6C: "●", 0x6E: "■", 0x6F: "□", 0x71: "❑", 0x75: "◆", 0x76: "❖",
              0xA7: "▪", 0xA8: "◻", 0xD8: "➢", 0xFB: "✗", 0xFC: "✓", 0xFD: "☒", 0xFE: "☑"}
_SYMBOL_FONT = re.compile(r"(?i)^symbol")
_DINGBAT_FONT = re.compile(r"(?i)wingding|webding|dingbat|fontawesome|marlett")


def _pua_symbols(ch) -> None:
    """A1: private-use glyphs of Symbol / dingbat fonts -> their characters (see PUA_MAP)."""
    fnt = ch.font
    if not fnt:
        return
    txt = ch.text
    n = len(txt)
    for i in range(n):
        c = txt[i]
        if len(c) != 1 or not 0xF020 <= ord(c) <= 0xF0FF:
            continue
        f = fnt[i] or ""
        code = ord(c) - 0xF000
        if _SYMBOL_FONT.search(f):
            new = _SYMBOL_ENC.get(code)
        elif _DINGBAT_FONT.search(f):
            new = _WINGDINGS.get(code) if re.search(r"(?i)wingdings(?![23])", f) else None
            if new is None:
                k = i - 1
                while k >= 0 and txt[k] == "" :
                    k -= 1
                start = k < 0 or txt[k].isspace() or txt[k] in "\n\r" or \
                    abs(float(ch.tight[k, 1]) - float(ch.tight[i, 1])) > 0.6 * max(float(ch.size[i]), 1.0)
                new = "•" if start else None
        else:
            continue
        if new:
            txt[i] = new


# 12-14 (text-layer hygiene A3): ligature glyphs without a ToUnicode entry.  pdfium gives either the font's raw code, often
# ASCII punctuation ('O!cer', 'a#er') or nothing at all ('ofce', 'specifc').  Repairs use the L lexicon (render.VOCAB).
LIG_FIX = os.environ.get("MYNA_LIG_FIX", "1") == "1"
LIG_GAP = float(os.environ.get("MYNA_LIG_GAP", "0.25"))   # (b): a dropped glyph leaves a gap >= this x the font size
_LIG_PUNCT = frozenset('!"#$%&')   # codes seen standing in for ligatures; _ / ( [ = etc. are real inside code identifiers


def _ligature_codes(ch) -> None:
    """A3 (a): a punctuation code inside a word, in the word's own font, that is the font's unmapped ligature.  Each
    (font, code) gets the ligature (ff fi fl ffi ffl ft st) that makes the most of its words lexicon words on this
    page; every in-word use of that code then becomes it (names too).  Codes no word supports are left alone."""
    from . import render as _R
    if not _R.VOCAB or not ch.font:
        return
    txt, fnt = ch.text, ch.font
    n = len(txt)

    def same(i, j):
        return 0 <= j < n and txt[j] and len(txt[j]) == 1 and fnt[j] == fnt[i] and ch.quarter[j] == ch.quarter[i] \
            and abs(float(ch.size[j]) - float(ch.size[i])) <= 0.15 * max(float(ch.size[i]), 1.0)

    def word(i):
        a = i - 1
        while a >= 0 and same(i, a) and (txt[a].isalpha() or txt[a] == txt[i]):
            a -= 1
        b = i + 1
        while b < n and same(i, b) and (txt[b].isalpha() or txt[b] == txt[i]):
            b += 1
        return a + 1, b

    votes, sites = {}, []
    for i in range(n):
        c = txt[i]
        if c not in _LIG_PUNCT or not fnt[i] or _MATH_FONT.search(fnt[i]):
            continue
        lt = same(i, i - 1) and txt[i - 1].isalpha()
        rt = same(i, i + 1) and txt[i + 1].isalpha()
        if not (lt or rt):
            continue
        if LIG_CASE and ((i > 0 and same(i, i - 1) and txt[i - 1].isdigit()) or (i + 1 < n and same(i, i + 1) and txt[i + 1].isdigit())):
            continue   # nor does it touch a digit: '50% of' is not '50stof'
        if LIG_CASE and rt and txt[i + 1].isupper():   # a ligature is lower-case: 'R&D' is not 'RfiD'
            continue
        a, b = word(i)
        sites.append((i, a, b, lt and rt))
        key = (fnt[i], c)
        for g in _LIGS:
            w = "".join(g if txt[k] == c else txt[k] for k in range(a, b))
            if w.lower() in _R.VOCAB:
                votes.setdefault(key, {}).setdefault(g, 0)
                votes[key][g] += 1
    pick, seen = {}, {}
    for i, *_ in sites:
        seen[(fnt[i], txt[i])] = seen.get((fnt[i], txt[i]), 0) + 1
    for key, v in votes.items():
        r = sorted(v.items(), key=lambda kv: -kv[1])
        if LIG_SHARE and r[0][1] < LIG_SHARE * seen[key]:   # quotes, '%', '&' that happen to complete a word once or twice
            continue
        if r[0][1] >= 1 and (len(r) == 1 or r[0][1] >= 2 * r[1][1]):
            pick[key] = r[0][0]
    for i, a, b, both in sites:
        g = pick.get((fnt[i], txt[i]))
        if g is None:
            continue
        w = "".join(g if txt[k] == txt[i] else txt[k] for k in range(a, b))
        if both or w.lower() in _R.VOCAB:   # a code at a word's end ('sta!') only when the word it makes is known
            txt[i] = _LIG_CHAR[g]
    if CODE_UNMAP:
        # 1.0.1: a code between two letters that no ligature explains, used so at least twice in one font ('va!í' for
        # 'vaší': a Czech font exporting s-caron as '!'), is an unmapped glyph: the splice reads it from the image
        left = {}
        for i, a, b, both in sites:
            if both and (fnt[i], txt[i]) not in pick and txt[i] in _LIG_PUNCT:
                left.setdefault((fnt[i], txt[i]), []).append(i)
        for key, ids in left.items():
            if len(ids) >= CODE_UNMAP_MIN:
                for i in ids:
                    txt[i] = "\x00"


# 1.0.1 (A3c): a ligature glyph whose ToUnicode gives only its first letter: one 'f' as wide as 'ff' / 'fi' / 'ffi'
# ('ofce' for office, the f 2.4 x the font's other f's).  Its width against the same font's median f (per font size)
# marks it; the one ligature that makes the word a lexicon word is put in.  Non-words only, so sound text is untouched.
LIG_SHARE = float(os.environ.get("MYNA_LIG_SHARE", "0.34"))   # a code is a ligature when lexicon words explain at least this share of its uses
LIG_CASE = os.environ.get("MYNA_LIG_CASE", "1") == "1"
LIG_WIDE = os.environ.get("MYNA_LIG_WIDE", "1") == "1"
LIG_WIDE_RATIO = 1.3   # an f at least this x its font's median f (width / size)
LIG_WIDE_MIN = 3       # the font needs this many f's on the page for a median
_EDGE_P = ".,;:!?()[]{}\"'\u2018\u2019\u201c\u201d"   # punctuation at a word's ends (kept, not checked)


def _shares_box(ch, i: int) -> bool:
    """pdfium split one ligature glyph into several characters ('fi' -> 'f', 'i'): they share its box.  Such an 'f' is
    already expanded and only looks wide."""
    j = i + 1
    if j >= len(ch.text):
        return False
    a0, a1 = float(ch.tight[i, 0]), float(ch.tight[i, 2])
    b0, b1 = float(ch.tight[j, 0]), float(ch.tight[j, 2])
    ov = min(a1, b1) - max(a0, b0)
    return ov > 0.5 * max(min(a1 - a0, b1 - b0), 1e-3)


def _f_widths(ch, letter: str = "f") -> dict:
    """font -> median width / size of its lone lowercase 'f' glyphs on this page (fonts with >= LIG_WIDE_MIN of them);
    an 'f' sharing its box with the next character (an expanded ligature) is left out."""
    by = {}
    for i, c in enumerate(ch.text):
        if c == letter and float(ch.size[i]) > 0 and ch.font and ch.font[i] and not _shares_box(ch, i):
            by.setdefault(ch.font[i], []).append(float(ch.tight[i, 2] - ch.tight[i, 0]) / float(ch.size[i]))
    return {f: float(np.median(v)) for f, v in by.items() if len(v) >= LIG_WIDE_MIN}


def _wide_f(t: str, ids, ch, fref: dict, letter: str = "f", ligs=_LIGS):
    """The word with its one over-wide 'f' expanded to the only ligature that makes it a lexicon word, else None."""
    from . import render as _R
    for k, i in enumerate(ids):
        # lowercase only (a capital F is wider than f by design: 'Fender' -> 'Fiender'); an 'f' sharing its box with
        # the next character is an already expanded ligature ('quanti-fies' -> 'quantiflies')
        if t[k] != letter or not ch.font or ch.font[i] not in fref or float(ch.size[i]) <= 0 or _shares_box(ch, i):
            continue
        if (float(ch.tight[i, 2] - ch.tight[i, 0]) / float(ch.size[i])) < LIG_WIDE_RATIO * fref[ch.font[i]]:
            continue
        ok = [g for g in ligs if g[0] == letter and (t[:k] + g + t[k + 1:]).lower() in _R.VOCAB]
        if len(ok) == 1:
            g = t[k] + ok[0][1:]
            return t[:k] + g + t[k + 1:]
    return None


def _wide_t(t: str, ids, ch, tref: dict):
    """12-22 night: every over-wide 't' of the word (>= LIG_WIDE_RATIO x its font's median t) is a t ligature exported as its
    first letter ('informaton', 'additonal'): the one expansion of all of them that makes a lexicon word, else None."""
    from . import render as _R
    import itertools
    at = [k for k, i in enumerate(ids) if t[k] == "t" and ch.font and ch.font[i] in tref and float(ch.size[i]) > 0 and not _shares_box(ch, i)
          and float(ch.tight[i, 2] - ch.tight[i, 0]) / float(ch.size[i]) >= LIG_WIDE_RATIO * tref[ch.font[i]]]
    if not at or len(at) > 3:
        return None
    ok = []
    for gs in itertools.product(_LIGS_T, repeat=len(at)):
        x = list(t)
        for k, g in zip(at, gs):
            x[k] = g
        x = "".join(x)
        if x.lower() in _R.VOCAB:
            ok.append(x)
    return ok[0] if len(ok) == 1 else None


SUP_FIX = os.environ.get("MYNA_SUP", "1") == "1"
_SUPD = dict(zip("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
_SUP_MATHF = ("cmmi", "cmsy", "cmex", "cmr", "math", "symbol", "msbm", "msam", "stix", "cambria", "lmmath", "lmmi", "lmsy", "lmex",
              "txmi", "txsy", "txex", "pxmi", "pxsy", "pxex", "jkpmi", "jkpsy", "jkpex", "xits", "asana", "euler", "eufm", "rsfs", "wasy")
SUP2 = os.environ.get("MYNA_SUP2", "1") == "1"   # 12-20 PB2 pap_2col: CM roman (cmr) is LaTeX's text font, not math: '1CNC' affiliation marks
_SUP_MATHF2 = tuple(m for m in _SUP_MATHF if m != "cmr")


def _pmedian(v):
    """np.median of a float list, without numpy's per-call overhead (same float64 arithmetic: middle, or the mean of two)."""
    s = sorted(v); n = len(s); m = n // 2
    return s[m] if n % 2 else (s[m - 1] + s[m]) / 2.0


def _sup_digits(tsegs, ch) -> None:
    """12-19: text-layer digits drawn raised and smaller than their segment (footnote markers, exponents: 2029^5, 10^9) become
    superscript code points, as a reader would see them (ParseBench-2 scores <sup> / superscript digits as separate tokens, so
    "2024-2029" + raised "5" written "2024-20295" is a wrong number).  Raised = font size <= 0.8 x the segment's median and bottom
    >= 0.2 x the median above its median baseline.  Segments with a math font are left alone (the math reader owns them); a word is
    changed only when its text is exactly its characters (no other fix rewrote it)."""
    txt = ch.text
    mf = _SUP_MATHF2 if SUP2 else _SUP_MATHF
    fmath: dict = {}   # 12-21 speed: math-font verdict per font name (was: every character x every name)
    lists = None
    for sg in tsegs:
        if sg.quarter != 0:
            continue
        idx = [i for w in sg.words for i in w.chars if not txt[i].isspace() and not ch.invisible[i]]
        if len(idx) < 4 or not any(txt[i].isdigit() for i in idx):   # 12-21 speed: only a digit can be raised
            continue
        if ch.font:
            hit = False
            for fn in {ch.font[i] for i in idx}:
                v = fmath.get(fn)
                if v is None:
                    v = fmath[fn] = any(m in (fn or "").lower() for m in mf)
                if v:
                    hit = True; break
            if hit:
                continue
        if lists is None:   # 12-21 speed: plain floats once per page (same values as float(np.float32)), not per character
            lists = (ch.size.tolist(), ch.loose[:, 3].tolist())
        size_l, bot_l = lists
        szl = [size_l[i] for i in idx]
        if min(size_l[i] for i in idx if txt[i].isdigit()) > 0.8 * max(szl):   # med <= max: no digit can be small
            continue
        med = _pmedian(szl)
        normal = [v > 0.8 * med for v in szl]
        if sum(normal) < 3 or med <= 0:
            continue
        base = _pmedian([bot_l[i] for k, i in enumerate(idx) if normal[k]])
        raised = {i for k, i in enumerate(idx) if not normal[k] and txt[i].isdigit() and base - bot_l[i] >= 0.2 * med}
        if not raised:
            continue
        changed = False
        for w in sg.words:
            if not any(i in raised for i in w.chars) or "".join(txt[i] for i in w.chars) != w.text:
                continue
            w.text = "".join(_SUPD[txt[i]] if i in raised else txt[i] for i in w.chars)
            changed = True
        if changed:
            sg.text = " ".join(w.text for w in sg.words if w.text)


FW_JOIN = os.environ.get("MYNA_FWJOIN", "1") == "1"
_FW_NUM = set("０１２３４５６７８９．，")


def _fw_digit_join(tsegs, ch) -> None:
    """12-19: full-width digits sit centred in an em-wide box, so the ink gap between two of them looks like a word space to the
    word splitter ('第１ １条' for 第11条).  Two neighbouring words are joined when the boundary is between full-width digits (or the
    full-width point / comma) and the second starts at most 1.15 x the font size after the first's last character starts (one em
    advance, no real space)."""
    txt = ch.text
    for sg in tsegs:
        ws = [w for w in sg.words if w.chars and w.text]
        changed = False
        for a, b in zip(ws, ws[1:]):
            if not a.text or not b.text or a.text[-1] not in _FW_NUM or b.text[0] not in _FW_NUM:
                continue
            i, j = a.chars[-1], b.chars[0]
            if txt[i] != a.text[-1] or txt[j] != b.text[0]:
                continue
            size = max(float(ch.size[i]), 1e-3)
            if 0 <= float(ch.loose[j][0]) - float(ch.loose[i][0]) <= 1.15 * size:
                b.text = a.text + b.text; b.chars = list(a.chars) + list(b.chars); a.text = ""; a.chars = []
                changed = True
        if changed:
            sg.words = [w for w in sg.words if w.text]
            sg.text = " ".join(w.text for w in sg.words)


LIG_GLYPH = os.environ.get("MYNA_LIG_GLYPH", "1") == "1"   # a ligature glyph proven by lexicon words is that ligature in every word
LIG_GLYPH_TOL = 0.015   # same font, width / size within this: the same glyph


def _ligature_glyphs(tsegs, ch, refs: dict) -> dict:
    """{(letter, font): [(width / size, ligature or the letter itself)]}: what the page's lexicon words say about each over-wide
    'f' / 't' glyph.  'benefts' proves its f is 'fi'; an over-wide f inside a correct word proves a plain f."""
    from . import render as _R
    ev = {}
    for sg in tsegs:
        for w in sg.words if sg.quarter == 0 else ():
            t = w.text
            if len(w.chars) != len(t) or any(len(ch.text[c]) != 1 for c in w.chars):
                continue
            a, b = len(t) - len(t.lstrip(_EDGE_P)), len(t.rstrip(_EDGE_P))
            core, ids = t[a:b], w.chars[a:b]
            if len(core) < 3 or not core.isalpha():
                continue
            for letter, ref, ligs in refs:
                at = [i for k, i in enumerate(ids) if core[k] == letter and _is_wide(ch, i, ref)]
                if len(at) != 1:
                    continue
                if core.lower() in _R.VOCAB:
                    g = letter
                else:
                    k = ids.index(at[0]) if isinstance(ids, list) else list(ids).index(at[0])
                    ok = [g for g in ligs if g[0] == letter and (core[:k] + g + core[k + 1:]).lower() in _R.VOCAB]
                    if len(ok) != 1:
                        continue
                    g = ok[0]
                ev.setdefault((letter, ch.font[at[0]]), []).append((float(ch.tight[at[0], 2] - ch.tight[at[0], 0]) / float(ch.size[at[0]]), g))
    return ev


def _is_wide(ch, i: int, ref: dict) -> bool:
    return bool(ch.font) and ch.font[i] in ref and float(ch.size[i]) > 0 and not _shares_box(ch, i) \
        and float(ch.tight[i, 2] - ch.tight[i, 0]) / float(ch.size[i]) >= LIG_WIDE_RATIO * ref[ch.font[i]]


def _by_glyph(t: str, ids, ch, refs, ev: dict):
    """The word with every over-wide f / t whose glyph is proven (>= 2 votes, all but a quarter for one ligature) expanded, else None."""
    out, hit = [], False
    for k, i in enumerate(ids):
        g = t[k]
        for letter, ref, _ in refs:
            if t[k] == letter and _is_wide(ch, i, ref):
                x = float(ch.tight[i, 2] - ch.tight[i, 0]) / float(ch.size[i])
                v = [l for q, l in ev.get((letter, ch.font[i]), ()) if abs(q - x) <= LIG_GLYPH_TOL]
                top = max(set(v), key=v.count) if v else letter
                if top != letter and v.count(top) >= 2 and v.count(top) >= 0.75 * len(v):
                    g, hit = top, True
        out.append(g)
    return "".join(out) if hit else None


def _dropped_ligatures(tsegs, ch) -> None:
    """A3 (b): a word not in the lexicon with a glyph-sized gap between two of its letters ('of ce' drawn, 'ofce' in the
    layer): the ligature that fills the gap and makes it a lexicon word is put back."""
    from . import render as _R
    if not _R.VOCAB:
        return
    txt = ch.text
    fref = _f_widths(ch) if LIG_WIDE else {}
    tref = _f_widths(ch, "t") if LIG_WIDE and LIG_T else {}
    ligs = _LIGS + _LIGS_T if LIG_T else _LIGS
    refs = [(l, r, g) for l, r, g in (("f", fref, _LIGS), ("t", tref, _LIGS_T)) if r]
    ev = _ligature_glyphs(tsegs, ch, refs) if LIG_GLYPH and refs else {}
    for sg in tsegs:
        if sg.quarter != 0:
            continue
        changed = False
        for w in sg.words:
            t = w.text
            if ev and len(w.chars) == len(t) and all(len(txt[c]) == 1 for c in w.chars) and t.strip(_EDGE_P).lower() not in _R.VOCAB:
                g = _by_glyph(t, w.chars, ch, refs, ev)
                if g is not None:
                    w.text = g
                    changed = True
                    continue
            if (fref or tref) and len(w.chars) == len(t) and all(len(txt[c]) == 1 for c in w.chars):
                a = len(t) - len(t.lstrip(_EDGE_P))
                b = len(t.rstrip(_EDGE_P))
                core = t[a:b]
                if len(core) >= 3 and core.isalpha() and core.lower() not in _R.VOCAB:
                    wide = _wide_f(core, w.chars[a:b], ch, fref) if fref else None
                    if wide is None and tref:
                        wide = _wide_t(core, w.chars[a:b], ch, tref)
                    if wide is not None:
                        w.text = t[:a] + wide + t[b:]
                        changed = True
                        continue
            if len(t) < 3 or not t.isalpha() or t.lower() in _R.VOCAB or len(w.chars) != len(t):
                continue
            if any(len(txt[c]) != 1 for c in w.chars):
                continue
            size = max(float(w.size), 1.0)
            for k in range(1, len(w.chars)):
                a, b = w.chars[k - 1], w.chars[k]
                if float(ch.tight[b, 0]) - float(ch.tight[a, 2]) < LIG_GAP * size:
                    continue
                ok = [g for g in ligs if (t[:k] + g + t[k:]).lower() in _R.VOCAB]
                if len(ok) == 1:   # one ligature fits: unambiguous
                    g = ok[0].upper() if t[k - 1].isupper() and (k == len(t) or t[k].isupper()) else ok[0]
                    w.text = t[:k] + g + t[k:]
                    changed = True
                    break
        if LIG_T:   # the missing glyph's gap was taken for a space ('solu on'): neither half is a word, the joined one is
            k = 0
            while k + 1 < len(sg.words):
                w, v = sg.words[k], sg.words[k + 1]
                x, y = w.text, v.text.rstrip(_EDGE_P)
                if len(x) >= 2 and x.isalpha() and y.isalpha() and y.islower() and w.chars and v.chars and x.lower() not in _R.VOCAB:
                    gap = float(ch.tight[v.chars[0], 0]) - float(ch.tight[w.chars[-1], 2])
                    size = max(float(w.size), 1.0)
                    ok = [g for g in ligs if (x + g + y).lower() in _R.VOCAB] if LIG_GAP * size <= gap <= 1.2 * size else []
                    if len(ok) == 1:
                        w.text = x + ok[0] + v.text
                        w.chars = list(w.chars) + list(v.chars)
                        for a_ in ("tight", "loose", "box"):
                            p_, q_ = getattr(w, a_, None), getattr(v, a_, None)
                            if p_ is not None and q_ is not None:
                                setattr(w, a_, np.array([min(p_[0], q_[0]), min(p_[1], q_[1]), max(p_[2], q_[2]), max(p_[3], q_[3])], dtype=np.asarray(p_).dtype))
                        del sg.words[k + 1]
                        changed = True
                k += 1
        if changed:
            sg.text = " ".join(x.text for x in sg.words if x.text)


# 12-14 (Phase 1 #10): a figure block for each embedded image object of a born-digital page.  WordGraph builds blocks from
# text, so an image without text had no block at all (0 figure blocks on PB2's 535 layout docs).  The page HTML is already
# rendered when these are added: they change the block list (layout output), not the text.
FIG_BOXES = os.environ.get("MYNA_FIG_BOXES", "1") == "1"
FIG_MIN = float(os.environ.get("MYNA_FIG_MIN", "0.002"))   # share of the page an image must cover ...
FIG_MAX = float(os.environ.get("MYNA_FIG_MAX", "0.85"))    # ... and may cover at most (larger: a page background / scan)
FIG_SIDE = 0.02                                            # each side >= this share of the page side (thin images are rules)


def _image_figures(page: Page, boxes: list) -> None:
    W, H = float(page.width), float(page.height)
    A = W * H
    bs = []
    for x0, y0, x1, y1 in boxes:
        w, h = x1 - x0, y1 - y0
        if w < FIG_SIDE * W or h < FIG_SIDE * H or w * h < FIG_MIN * A:
            continue
        bs.append([x0, y0, x1, y1])
    # image tiles / masks / stacked copies of one picture: merge boxes that overlap or touch
    merged = True
    while merged and len(bs) > 1:
        merged = False
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a, b = bs[i], bs[j]
                ix = min(a[2], b[2]) - max(a[0], b[0]); iy = min(a[3], b[3]) - max(a[1], b[1])
                small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
                overlap = ix > 0 and iy > 0 and ix * iy >= 0.5 * small          # a mask / a stacked copy
                tile_v = abs(ix) <= 2 and abs(a[1] - b[1]) <= 2 and abs(a[3] - b[3]) <= 2   # side by side, same rows
                tile_h = abs(iy) <= 2 and abs(a[0] - b[0]) <= 2 and abs(a[2] - b[2]) <= 2   # stacked, same columns
                if overlap or (tile_v and ix > -3) or (tile_h and iy > -3):
                    bs[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del bs[j]; merged = True
                    break
            if merged:
                break
    for b in bs:
        area = (b[2] - b[0]) * (b[3] - b[1])
        if area > FIG_MAX * A:
            continue
        ocr_txt = sum(max(0.0, min(b[2], float(sg.box[2])) - max(b[0], float(sg.box[0])))
                      * max(0.0, min(b[3], float(sg.box[3])) - max(b[1], float(sg.box[1])))
                      for sg in page.segs if sg.source == "ocr")
        if ocr_txt >= 0.15 * area:   # 12-14: an image read as text by the hybrid OCR (a scanned insert), not a picture
            continue
        covered = False
        for bl in page.blocks:   # already part of a table / figure block: leave it to that block
            if bl.label not in ("table", "figure"):
                continue
            ix = max(0.0, min(b[2], float(bl.box[2])) - max(b[0], float(bl.box[0])))
            iy = max(0.0, min(b[3], float(bl.box[3])) - max(b[1], float(bl.box[1])))
            if ix * iy >= 0.8 * area:
                covered = True
                break
        if covered:
            continue
        fig = Block(label="figure", segs=[], box=np.array(b, np.float32))
        k = next((n for n, bl in enumerate(page.blocks) if float(bl.box[1]) > b[1]), len(page.blocks))
        page.blocks.insert(k, fig)


def _image_marks(src: str, index: int, model, items: list) -> list:
    """shrike spans for frame `index` of an image file, read the way shrike's as_pdf + render would see it: RGB, at the
    frame's own dpi (200 when it declares none or < 30), brought to 200 dpi."""
    from PIL import Image, ImageSequence
    from .shrike.detect import detect_image
    fr, dpi = None, 200.0
    with Image.open(src) as im:
        for k, frame in enumerate(ImageSequence.Iterator(im)):
            if k == index:
                fr = frame.convert("RGB")
                dpi = float((frame.info.get("dpi") or (200.0,))[0] or 200.0)
                break
    if fr is None:
        return []
    if dpi < 30:
        dpi = 200.0
    W, H = fr.width * 72.0 / dpi, fr.height * 72.0 / dpi
    img = np.asarray(fr)
    if abs(dpi - 200.0) > 0.5:
        img = cv2.resize(img, (int(round(W * 200 / 72)), int(round(H * 200 / 72))),
                         interpolation=cv2.INTER_AREA if dpi > 200 else cv2.INTER_LINEAR)
    return detect_image(np.ascontiguousarray(img), (W, H), index, model, items)


# 12-14 (Phase 1 #3b): body text drawn as vector outlines (text_simple__finra: 4,897 path objects, only the header and footer
# in the layer).  Such a page has no image objects, so the hybrid OCR never ran.  Ink check: glyph-sized ink blobs left
# after the layer's glyphs, image objects and rules are masked out; many of them -> OCR the parts the layer does not cover.
OUTLINE_OCR = os.environ.get("MYNA_OUTLINE_OCR", "1") == "1"
CIPHER = os.environ.get("MYNA_CIPHER", "1") == "1"   # 12-14: see Converter._cipher_fonts
CIPHER_CER = float(os.environ.get("MYNA_CIPHER_CER", "0.4"))
_CIPHER_ODD = set("{}[]`^~_|\\$@#*<>")   # ASCII symbols that rarely sit inside words
CIPHER_CC = os.environ.get("MYNA_CIPHER_CC", "1") == "1"       # 1.0.1: C0 control codes count as cipher evidence
CIPHER_INTR = os.environ.get("MYNA_CIPHER_INTR", "1") == "1"   # 1.0.1: ASCII inside Arabic / Hebrew / Indic words
INTR_RATE, INTR_MIN = 0.02, 5   # intrusions per script letter (sound fonts <= 0.005; broken 0.09-0.12) and at least this many
CODE_UNMAP = os.environ.get("MYNA_CODE_UNMAP", "1") == "1"     # 1.0.1: unexplained in-word codes are unmapped glyphs
CODE_UNMAP_MIN = 2
SPLICE_ALIGN = os.environ.get("MYNA_SPLICE_ALIGN", "1") == "1"   # 1.0.1: fill unmapped glyphs by text alignment


def _align_fill(units: list, unm: list, ocr: str):
    """1.0.1: the OCR text for each unmapped glyph of a line, by aligning the line's known characters with its OCR
    reading (spaces dropped on both sides): a run of unmapped glyphs takes what the reading has between the matches of
    its two neighbours.  The reader's frame positions are a few pixels off, so the x-window fill can take a neighbour
    ('vaaí' for 'vaší'); this cannot.  None when any run is not anchored on both sides by a match or is ambiguous
    (several glyphs, a different count of characters); the caller then keeps the x-window fill."""
    if not any(unm) or any(len(u) != 1 for u, m in zip(units, unm) if not m):
        return None
    o = [c for c in ocr if not c.isspace()]
    known = "".join("\x01" if m else u for u, m in zip(units, unm))
    if known.replace("\x01", "").isspace() or not o:
        return None
    from difflib import SequenceMatcher
    match = {}
    for a, b, n in SequenceMatcher(None, known, "".join(o), autojunk=False).get_matching_blocks():
        for k in range(n):
            match[a + k] = b + k
    out, i, n = {}, 0, len(known)
    while i < n:
        if not unm[i]:
            i += 1
            continue
        j = i
        while j < n and unm[j]:
            j += 1
        if (i > 0 and i - 1 not in match) or (j < n and j not in match) or (i == 0 and j == n):
            return None
        lo = match[i - 1] + 1 if i > 0 else 0
        hi = match[j] if j < n else len(o)
        seg = "".join(o[lo:hi])
        if j - i == 1 and len(seg) <= 3:
            out[i] = seg
        elif len(seg) == j - i:
            for k in range(i, j):
                out[k] = seg[k - i]
        else:
            return None
        i = j
    return out


_INTR_RE = re.compile("[\u0590-\u06FF\u0750-\u077F\uFB1D-\uFDFF\uFE70-\uFEFF\u0900-\u0DFF]")   # = _intr_script


def _intr_script(c: str) -> bool:
    o = ord(c)
    return 0x0590 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB1D <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF \
        or 0x0900 <= o <= 0x0DFF


LAYER_CER = float(os.environ.get("MYNA_LAYER_CER", "0.05"))     # 12-22 night: > 0: _script_layer_wrong (non-Latin layer checked against its own OCR)
LAYER_CONF = float(os.environ.get("MYNA_LAYER_CONF", "0.8"))
LAYER_SYL = float(os.environ.get("MYNA_LAYER_SYL", "0.015"))   # only layers with >= this share of impossible Indic syllables are checked (0: all)
CIPHER_OOV = float(os.environ.get("MYNA_CIPHER_OOV", "0"))   # 12-22 night: > 0: fonts with <= this share of lexicon words go to the cipher check


@functools.lru_cache(maxsize=4096)
def _indic_sign(c: str) -> bool:
    return 0x900 <= ord(c) < 0xE00 and unicodedata.category(c) in ("Mn", "Mc") and "VOWEL SIGN" in unicodedata.name(c, "")


def _bad_syllables(t: str) -> float:
    """Share of the Indic letters of t that are a vowel sign with nothing to carry it (after another vowel sign, or at the
    start of a word).  Unicode text never has these; a font with a wrong or visual-order character map is full of them."""
    n = b = 0
    p = " "
    for c in t:
        if 0x900 <= ord(c) < 0xE00:
            n += 1
            b += _indic_sign(c) and (_indic_sign(p) or not 0x900 <= ord(p) < 0xE00)
        p = c
    return b / n if n >= 40 else 0.0


def _w_letter(c: str) -> bool:
    """A letter / mark of a script the W experts read (Hebrew ... Myanmar, Georgian, Ethiopic, Khmer, Arabic forms)."""
    o = ord(c)
    return 0x0590 <= o <= 0x139F and (o < 0x1100 or o >= 0x1200) or 0x1780 <= o <= 0x17FF or 0xFB1D <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFC


CIPHER_LATV = os.environ.get("MYNA_CIPHER_LATV", "1") == "1"   # 12-22: Latin intrusion fonts dropped only when OCR disagrees at the intrusions
CIPHER_LAT = os.environ.get("MYNA_CIPHER_LAT", "0") == "1"   # 12-20 PB2 3colP: Latin fonts mapping accented capitals to ASCII
_CODE_FONT = re.compile(r"mono|courier|consol|code|menlo|inconsolata|lucida ?console|typewriter|\btt\b|cmtt", re.I)   # str(x), f(a,b)
LAT_INTR = set(")(*+%,")   # not the apostrophe (don't, l'homme), not the hyphen
LAT_INTR_V = set(")(*+%,'")   # 12-22: with OCR verification (CIPHER_LATV) the apostrophe can be checked too
LAT_MIN, LAT_RATE = int(os.environ.get("MYNA_LAT_MIN", "8")), float(os.environ.get("MYNA_LAT_RATE", "0.004"))


def _latin_intrusion_fonts(ch) -> set:
    """12-20: Latin fonts whose ToUnicode exports some letters as ASCII punctuation (a Czech font: C-caron -> "'",
    Z-caron -> ')', U-ring -> '(', Y-acute -> '*', S-caron -> '+', R-caron -> ','): such a character between two letters
    of the same font with no space ('NEPOU)IVEJTE') is an intrusion; >= LAT_MIN of them and >= LAT_RATE per letter make
    the font a cipher (its text is OCR'd).  Math / TeX fonts are never counted."""
    t, fn = ch.text, ch.font
    if not fn:
        return set()
    from . import mathread as _MR
    if _MR.PAGE_MATHY:
        return set()
    tot, intr = {}, {}
    n = len(t)
    for i in range(n):
        c = t[i]
        if len(c) != 1 or ch.invisible[i]:
            continue
        if c.isalpha() and ord(c) < 0x250:
            tot[fn[i]] = tot.get(fn[i], 0) + 1
        elif c in LAT_INTR and 0 < i < n - 1 and len(t[i - 1]) == 1 and len(t[i + 1]) == 1 and t[i - 1].isalpha() \
                and t[i + 1].isalpha() and ord(t[i - 1]) < 0x250 and ord(t[i + 1]) < 0x250 and fn[i - 1] == fn[i] == fn[i + 1]:
            intr[fn[i]] = intr.get(fn[i], 0) + 1
    return {f for f, k in intr.items() if f and not _is_math_font(f) and not _MR.is_tex_text_font(f) and not _CODE_FONT.search(f)
            and k >= LAT_MIN and k >= LAT_RATE * tot.get(f, 0)}


def _intrusion_fonts(ch) -> set:
    """1.0.1: Arabic / Hebrew / Indic fonts whose ToUnicode maps some letters to ASCII ('آ(كا' style: letters exported as
    '(' '/' 'C' '@' inside words).  An ASCII character with letters of the script, in the same font, on both sides is an
    intrusion; a font with >= INTR_MIN of them and >= INTR_RATE per script letter is a cipher (its text is OCR'd)."""
    t, fn = ch.text, ch.font
    if not fn:
        return set()
    if not _INTR_RE.search("".join(c for c in t if len(c) == 1)):   # 12-21 speed: no Arabic / Hebrew / Indic letter -> nothing to count
        return set()
    tot, intr = {}, {}
    n = len(t)
    for i in range(n):
        c = t[i]
        if len(c) != 1 or ch.invisible[i]:
            continue
        if _intr_script(c):
            tot[fn[i]] = tot.get(fn[i], 0) + 1
        elif 0x21 <= ord(c) <= 0x7E and 0 < i < n - 1 and len(t[i - 1]) == 1 and len(t[i + 1]) == 1 \
                and _intr_script(t[i - 1]) and _intr_script(t[i + 1]) and fn[i - 1] == fn[i] == fn[i + 1]:
            intr[fn[i]] = intr.get(fn[i], 0) + 1
    return {f for f, k in intr.items() if f and not _is_math_font(f) and k >= INTR_MIN and k >= INTR_RATE * tot.get(f, 0)}
OUTLINE_MIN = int(os.environ.get("MYNA_OUTLINE_MIN", "600"))   # glyph-like blobs (half resolution) needed to trigger ...
OUTLINE_ROWS = int(os.environ.get("MYNA_OUTLINE_ROWS", "8"))   # ... in at least this many text rows (charts / maps have few)
# (12-14 calibration: finra 4,841 blobs / 35 rows; the 4 false triggers of the first rule <= 337 blobs / <= 4 rows)


def _outline_text(gray, ch, vis, pg) -> bool:
    g = gray[::2, ::2]
    ink = (g < 140).astype(np.uint8)
    Hh, Wh = ink.shape
    if len(ch):   # every layer glyph, visible or not, is accounted for by the layer (12-14 perf: one 2-D difference array)
        tb = np.floor_divide(np.asarray(ch.tight[:, :4], np.float64).astype(np.int64), 2)
        ys0 = np.clip(tb[:, 1] - 1, 0, Hh); ys1 = np.clip(tb[:, 3] + 2, 0, Hh)
        xs0 = np.clip(tb[:, 0] - 1, 0, Wh); xs1 = np.clip(tb[:, 2] + 2, 0, Wh)
        ok = (ys1 > ys0) & (xs1 > xs0)
        d = np.zeros((Hh + 1, Wh + 1), np.int32)
        np.add.at(d, (ys0[ok], xs0[ok]), 1); np.add.at(d, (ys0[ok], xs1[ok]), -1)
        np.add.at(d, (ys1[ok], xs0[ok]), -1); np.add.at(d, (ys1[ok], xs1[ok]), 1)
        cov = d.cumsum(0).cumsum(1)[:Hh, :Wh] > 0
        ink[cov] = 0
    for b in pg.image_boxes or []:
        ink[max(0, int(b[1]) // 2):int(b[3]) // 2 + 1, max(0, int(b[0]) // 2):int(b[2]) // 2 + 1] = 0
    if not ink.any():
        return False
    n, _, st, cen = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n < OUTLINE_MIN:
        return False
    hs = [float(ch.tight[i, 3] - ch.tight[i, 1]) / 2 for i in vis if ch.text[i].isalnum()]
    h = float(np.median(hs)) if hs else 10.0
    h = min(max(h, 4.0), 40.0)
    w_, h_, a_ = st[1:, 2], st[1:, 3], st[1:, 4]
    glyph = (h_ >= 0.4 * h) & (h_ <= 2.5 * h) & (w_ <= 3.0 * h) & (a_ >= 4)
    if int(glyph.sum()) < OUTLINE_MIN:
        return False
    # text rows: blobs binned by their centre's y (0.6 h bins); a row = >= 8 blobs chained at letter spacing (< 2 h)
    ys, xs = cen[1:, 1][glyph], cen[1:, 0][glyph]
    bins = np.floor(ys / (0.6 * h))
    rows = 0
    for b in np.unique(bins):
        xx = np.sort(xs[bins == b])
        if len(xx) < 8:
            continue
        best = run = 1
        for d in np.diff(xx):
            run = run + 1 if d < 2.0 * h else 1
            best = max(best, run)
        rows += best >= 8
        if rows >= OUTLINE_ROWS:
            return True
    return False


# 12-14 (Phase 1 #9): form check boxes as the Markdown tokens "[ ]" / "[x]" (what ParseBench's forms scoring reads), put on
# the nearest word of the box's line ("[ ] Yes" or "Yes [ ]").  Boxes: pdfpage.checkboxes (widgets, stroked squares) and box
# glyphs; state from the widget, a drawn X / tick, or an X / tick glyph inside the box (that glyph is then dropped).
CB_TOKENS = os.environ.get("MYNA_CB_TOKENS", "1") == "1"
_BOX_EMPTY = set("☐□◻❏❑❒▢")
_BOX_CHECKED = set("☑☒⊠⌧")
_MARKS = set("✓✔✗✘xX")
_WD2 = re.compile(r"(?i)wingdings\s*-?\s*2")
_WD2_EMPTY, _WD2_CHECKED, _WD2_MARKS = set("£"), set("RT"), set("PO")


def _checkbox_tokens(tsegs, ch, boxes: list) -> dict:
    fnt = ch.font or []
    txt = ch.text
    words = [w for sg in tsegs for w in sg.words]
    owner = {c: w for w in words for c in w.chars}
    bxs = [[float(v) for v in b[:4]] + [b[4], "path"] for b in boxes]
    drop = set()
    # box glyphs (after _pua_symbols, Wingdings boxes are already Unicode)
    for w in words:
        for c in w.chars:
            t = txt[c]
            wd2 = bool(fnt) and _is_wd2_font(fnt[c])
            if t in _BOX_EMPTY or t in _BOX_CHECKED or (wd2 and (t in _WD2_EMPTY or t in _WD2_CHECKED)):
                st = t in _BOX_CHECKED or (wd2 and t in _WD2_CHECKED)
                g = [float(v) for v in ch.tight[c]]
                hit = next((b for b in bxs if min(g[2], b[2]) - max(g[0], b[0]) > 0 and min(g[3], b[3]) - max(g[1], b[1]) > 0), None)
                if hit is not None:
                    hit[4] = True if st else hit[4]
                else:
                    bxs.append(g + [st, "glyph"])
                drop.add(c)
    if not bxs:
        return {}
    # comb fields: a run of squares touching side by side is a character-per-box field, not check boxes
    def comb(b):
        w = b[2] - b[0]; h = b[3] - b[1]
        return any(o is not b and abs((o[1] + o[3]) / 2 - (b[1] + b[3]) / 2) < 0.25 * h
                   and (0 <= o[0] - b[2] < 0.5 * w or 0 <= b[0] - o[2] < 0.5 * w) for o in bxs if o[5] == "path")
    keep = []
    n = len(txt)
    cxs = (ch.tight[:n, 0] + ch.tight[:n, 2]) / 2
    cys = (ch.tight[:n, 1] + ch.tight[:n, 3]) / 2
    ok = np.array([not txt[c].isspace() and not ch.invisible[c] and c not in drop for c in range(n)], bool)
    for b in bxs:
        if b[5] == "path" and b[4] is None and comb(b):
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        ex0, ey0, ex1, ey1 = b[0] - 0.2 * w, b[1] - 0.2 * h, b[2] + 0.2 * w, b[3] + 0.2 * h
        inside = np.nonzero(ok & (cxs >= ex0) & (cxs <= ex1) & (cys >= ey0) & (cys <= ey1))[0].tolist()
        marks = []
        cell = False
        for c in inside:
            t = txt[c]
            wd2 = bool(fnt) and _is_wd2_font(fnt[c])
            solo = c in owner and len(owner[c].chars) == 1
            if (t in _MARKS and (t not in "xX" or solo)) or (wd2 and t in _WD2_MARKS):
                marks.append(c)
            elif t.isalnum():
                cell = True   # a letter / digit in the box: a comb or entry cell
        if cell:
            continue
        if marks:
            b[4] = True
            drop.update(marks)
        keep.append(b)
    if not keep:
        return {}
    # attach each token to the nearest word on its line (not a dropped glyph)
    tok = {}
    for b in keep:
        h = b[3] - b[1]; cy = (b[1] + b[3]) / 2
        best = None
        for w in words:
            if all(c in drop for c in w.chars) or not w.text.strip():
                continue
            wy0, wy1 = float(w.box[1]), float(w.box[3])
            if min(wy1, b[3]) - max(wy0, b[1]) < 0.4 * min(wy1 - wy0, h) or not (wy0 - 0.5 * h <= cy <= wy1 + 0.5 * h):
                continue
            gr, gl = float(w.box[0]) - b[2], b[0] - float(w.box[2])
            for gap, side in ((gr, "pre"), (gl, "post")):
                if -0.3 * h <= gap <= 6.0 * h and (best is None or gap < best[0]):
                    best = (gap, side, w)
        if best is None:
            continue
        tok.setdefault((id(best[2]), best[1]), (best[2], best[1], []))[2].append((b[0], "[x]" if b[4] else "[ ]"))
    # 12-14: not applied here: the words keep their text through layout (tokens in the words changed the layout model's
    # input: OPB FAA forms lost table structure).  -> plan {id(word): (pre, post, dropped char ids)}, applied after layout.
    plan = {}
    for w, side, ts in tok.values():
        ts.sort()
        s_ = " ".join(t for _, t in ts)
        pre, post, _d = plan.get(id(w), ("", "", set()))
        plan[id(w)] = ((s_ + " " + pre).strip(), post, _d) if side == "pre" else (pre, (post + " " + s_).strip(), _d)
    for w in words:
        dd = {c for c in w.chars if c in drop}
        if dd:
            pre, post, _ = plan.get(id(w), ("", "", set()))
            plan[id(w)] = (pre, post, dd)
    return plan


CB_POST = os.environ.get("MYNA_CB_POST", "0") == "1"   # 12-14: 1 = apply checkbox tokens after layout (kept OPB FAA tables
                                                       # intact but lost PB2 forms -1.4: off)


def _cb_pre_layout(tsegs, plan: dict, ch) -> None:
    """The checkbox plan written into the text-layer words before layout (the 23e behaviour)."""
    for sg in tsegs:
        hit = False
        for w in sg.words:
            if id(w) not in plan:
                continue
            pre, post, dd = plan[id(w)]
            base = "".join(ch.text[c] for c in w.chars if c not in dd) if dd else w.text
            w.text = " ".join(x for x in (pre, base, post) if x)
            hit = True
        if hit:
            sg.text = " ".join(x.text for x in sg.words if x.text)


def _apply_checkboxes(page, plan: dict, cmap: dict, ch) -> None:
    """Checkbox tokens / dropped mark glyphs (planned by _checkbox_tokens) written into the page's segment words after
    layout and table structure are done; table cells (already HTML) are patched word by word, then the page re-rendered."""
    from .render import page_html as _ph
    changed, pairs = set(), {}
    for wid, (pre, post, dd) in plan.items():
        if wid not in cmap:
            continue
        sg, j = cmap[wid]
        if j >= len(sg.words):
            continue
        box, text = sg.words[j]
        base = "".join(ch.text[c] for c in sg.chars[j] if c not in dd) if dd and j < len(sg.chars) else text
        new = " ".join(x for x in (pre, base, post) if x)
        if new == text:
            continue
        sg.words[j] = (box, new)
        changed.add(id(sg))
        pairs.setdefault(id(sg), []).append((text, new))
    if not changed:
        return
    for sg in page.segs:
        if id(sg) in changed:
            sg.text = " ".join(w for _, w in sg.words if w)
    for bl in page.blocks:   # table cells were rendered from the old texts: patch each changed word once, in place
        if bl.label != "table" or not bl.html:
            continue
        for i in bl.segs:
            if i < len(page.segs) and id(page.segs[i]) in pairs:
                for old, new in pairs[id(page.segs[i])]:
                    eo = _html.escape(old)
                    if eo and eo in bl.html:
                        bl.html = bl.html.replace(eo, _html.escape(new), 1)
    page.html = _ph(page)


@functools.lru_cache(maxsize=8192)
def _is_math_font(f) -> bool:
    """12-14 perf: _MATH_FONT per font name, cached (it ran once per glyph: ~0.5M regex calls per 200 pages)."""
    return bool(f) and _MATH_FONT.search(f) is not None


@functools.lru_cache(maxsize=8192)
def _is_wd2_font(f) -> bool:
    return bool(f) and _WD2.search(f) is not None


INK_SPACE = float(os.environ.get("MYNA_INKSP", "0.15"))   # 12-02: see _ink_artefact_spaces
INK_B0, INK_B1 = (float(v) for v in os.environ.get("MYNA_INKB", "0.15,0.8").split(","))


FURN_MAXW = int(os.environ.get("MYNA_FURN_MAXW", "0"))   # 12-22: multi-line furniture blocks of >= this many words are text (0 = off; ON cost olmOCR headers_footers -9.2 SIG in gate105)
UNREAD = float(os.environ.get("MYNA_UNREAD", "0.7"))   # 12-22 night: 0 = off (see _drop_unread)
UNREAD_BLOCK = os.environ.get("MYNA_UNREAD_BLOCK", "0") == "1"   # judge whole blocks (letter-weighted mean confidence) instead of lines
UNREAD_HYB = float(os.environ.get("MYNA_UNREAD_HYB", "0.85"))   # > 0: the floor for the OCR lines (pictures) of text-layer pages
UNREAD_PAGE = float(os.environ.get("MYNA_UNREAD_PAGE", "0.3"))   # a page with more than this share of unread letters is kept whole


UNREAD_CJK = float(os.environ.get("MYNA_UNREAD_CJK", "0"))   # >= 0: the floor of lines written mostly in Han / Kana / Hangul
UNREAD_CJKP = float(os.environ.get("MYNA_UNREAD_CJKP", "0"))   # > 0: a page with this share of such letters has their floor for every line
UNREAD_LEX = os.environ.get("MYNA_UNREAD_LEX", "1") == "1"   # an unsure line whose words are mostly dictionary words is kept
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


COLSPLIT = os.environ.get("MYNA_COLSPLIT", "0") == "1"   # a text block with an empty gutter down its middle is two columns


def _split_columns(segs, blocks) -> list:
    """A paragraph has no gutter: a text block whose lines fall into two stacks of prose side by side (>= 3 lines of >= 3 words
    each, >= 10 line heights wide, no line crossing the gap, the stacks level with each other) is cut into its columns."""
    out, todo = [], list(blocks)[::-1]
    while todo:
        bl = todo.pop()
        ix = [i for i in bl.segs if segs[i].text.strip()]
        if bl.label not in ("text", "heading", "list_item", "list") or bl.html or len(ix) < 6 or any(segs[i].quarter for i in ix):
            out.append(bl); continue
        ix.sort(key=lambda i: segs[i].box[0])
        right, cut = segs[ix[0]].box[2], None
        for k in range(1, len(ix)):
            x0 = segs[ix[k]].box[0]
            if x0 > right and _prose_stacks(segs, ix[:k], ix[k:], x0 - right):
                cut = k; break
            right = max(right, segs[ix[k]].box[2])
        if cut is None:
            out.append(bl); continue
        a, b = set(ix[:cut]), set(ix[cut:])
        for part in (b, a):
            ks = [i for i in bl.segs if i in part]
            bb = np.stack([segs[i].box for i in ks])
            todo.append(replace(bl, segs=ks, box=np.concatenate([bb[:, :2].min(0), bb[:, 2:].max(0)])))
    return out


def _prose_stacks(segs, a, b, gap: float) -> bool:
    if len(a) < 3 or len(b) < 3:
        return False
    med = lambda v: sorted(v)[len(v) // 2]
    h = med([segs[i].box[3] - segs[i].box[1] for i in a + b])
    for s in (a, b):
        if med([segs[i].box[2] - segs[i].box[0] for i in s]) < 10 * h or med([len(segs[i].text.split()) for i in s]) < 3:
            return False
    lo = max(min(segs[i].box[1] for i in s) for s in (a, b)); hi = min(max(segs[i].box[3] for i in s) for s in (a, b))
    return gap >= 0.3 * h and hi - lo >= 2.5 * h


def _real_words(text: str) -> bool:
    """At least 3 words of 3+ letters, and at least half of them in the lexicon (no lexicon: False)."""
    from . import render as _R
    ws = [w.lower() for w in re.findall(r"[^\W\d_]{3,}", text)]
    return bool(_R.VOCAB) and len(ws) >= 3 and 2 * sum(w in _R.VOCAB for w in ws) >= len(ws)


def _drop_unread(segs, blocks, floor: float) -> None:
    """Lines (or whole blocks) outside tables whose best reading stays below `floor` mean confidence are taken out of the
    text: marks on photos, stamps, logos and seals read as letters.  On a page that is mostly unread (a script without a
    reader, a very bad scan) the readings are all there is, and nothing is dropped.  Lines with formulas are left alone.
    A CJK line has its own floor: with thousands of characters to choose from, a line at 60 % is still mostly right."""
    if UNREAD_CJKP > 0 and UNREAD_CJK >= 0:   # a page written in good part in Han / Kana / Hangul: the floor was set on Latin pages
        han = sum(len(_CJK_RE.findall(sg.text)) for sg in segs); let = sum(c.isalnum() for sg in segs for c in sg.text)
        if han >= UNREAD_CJKP * let > 0:
            floor = UNREAD_CJK
    fl = lambda sg: UNREAD_CJK if UNREAD_CJK >= 0 and 2 * len(_CJK_RE.findall(sg.text)) >= sum(c.isalnum() for c in sg.text) > 0 else floor
    n = lambda sg: max(1, sum(not c.isspace() for c in sg.text))
    cand = [sg for sg in segs if sg.source == "ocr" and sg.text.strip() and "\\" not in sg.text and "<math" not in sg.text]
    tot, low = sum(map(n, cand)) + sum(n(sg) for sg in segs if sg.source != "ocr"), sum(n(sg) for sg in cand if float(sg.conf) < floor)
    if not low or low > UNREAD_PAGE * tot:
        return
    ok = {id(sg) for sg in cand}
    for bl in blocks:
        if bl.label == "table":
            continue
        cs = [i for i in bl.segs if id(segs[i]) in ok]
        if UNREAD_BLOCK:
            if cs and len(cs) == len(bl.segs) and sum(n(segs[i]) * float(segs[i].conf) for i in cs) < floor * sum(n(segs[i]) for i in cs):
                bl.segs = []
        else:
            bad = {i for i in cs if float(segs[i].conf) < fl(segs[i]) and not (UNREAD_LEX and _real_words(segs[i].text))}
            if bad:
                bl.segs = [i for i in bl.segs if i not in bad]


JUNK_CONF = float(os.environ.get("MYNA_JUNK_CONF", "0"))   # 12-22 test switch: 0 = off (see _junk_line)
_JUNK_RE = re.compile(r"[\s0-9oODIl|.,:;\-_=~\[\](){}\'\"*+/\\]+")


def _junk_line(sg) -> bool:
    """12-22: an OCR line read from a pictogram, rule or dotted leader: confidence below JUNK_CONF and nothing but
    digit-like glyphs (0-9 o O D I l |) and punctuation, with at most 2 real letters ('00000', '22.22', '10 0 0 7]',
    'o 0 0 D', '--------..---')."""
    t = sg.text.strip()
    if sg.source != "ocr" or not t or float(sg.conf) >= JUNK_CONF or not _JUNK_RE.fullmatch(t):
        return False
    return sum(c.isalpha() and c not in "oODIl" for c in t) == 0


BROKEN_LAYER = float(os.environ.get("MYNA_BROKEN_LAYER", "0.2"))   # 12-22: 0 = off (see _broken_brahmic_layer)
BROKEN_MIN = 10


ACCENT_LAYER = os.environ.get("MYNA_ACCENT_LAYER", "1") == "1"   # 12-22: accent-stripped Latin layers, verified by OCR, are read by OCR
_STRIPPED = [None]


def _accent_stripped_layer(ch) -> set:
    """12-22: a Latin text layer with its accents stripped (an old OCR layer under a scan: 'reseau', 'equipements'): >= 6
    of its plain-ASCII words, and >= 2 % of them, are not lexicon words while their accented form is ('réseau')."""
    from . import render as _R
    if not _R.VOCAB:
        return False
    import re as _re
    words = [w.lower() for w in _re.findall(r"[A-Za-z]{4,}", "".join(t for t, inv in zip(ch.text, ch.invisible) if not inv))]
    if len(words) < 60:
        return False
    oov = {w for w in set(words) if w not in _R.VOCAB}
    if len(oov) < 4 or sum(w in oov for w in words) < max(6, 0.02 * len(words)):   # the exact test below cannot pass
        return set()
    if _STRIPPED[0] is None:   # once per process: the de-accented spellings of the lexicon's accented words
        _STRIPPED[0] = {unicodedata.normalize("NFD", w).encode("ascii", "ignore").decode() for w in _R.VOCAB
                        if not w.isascii() and w.isalpha()}
    sus = {w for w in words if w not in _R.VOCAB and w in _STRIPPED[0]}
    k = sum(1 for w in words if w in sus)
    return sus if (k >= 6 and k >= 0.02 * len(words) and len(sus) >= 4) else set()


def _broken_brahmic_layer(ch, gray) -> bool:
    """12-22: a text layer whose Brahmic word spaces are mostly pdfium's guesses inside drawn clusters: of the generated
    spaces between two Brahmic letters (>= BROKEN_MIN of them), >= BROKEN_LAYER have their gap columns mostly ink
    (>= 0.7 of the columns between the two letters' boxes, rows INK_B0-INK_B1 of their band).  Such fonts' glyph boxes
    are wrong, so the layer's words are split ('ಕ್ಯಾ ನ್ಸರ್'); OCR reads the page instead.  On OPB 1.10.11's 60 W-script
    layer pages, broken pages measure 0.20-0.47 and every clean or non-Brahmic page <= 0.10."""
    from .textlines import _is_brahmic
    if gray is None or gray.ndim != 2:
        return False
    t = ch.text; n = len(t); tot = br = 0
    for i in range(1, n - 1):
        if t[i] != " " or not ch.generated[i] or not (_is_brahmic(t[i - 1]) and _is_brahmic(t[i + 1])):
            continue
        A, B = ch.tight[i - 1], ch.tight[i + 1]
        y0, y1 = float(min(A[1], B[1])), float(max(A[3], B[3])); h = y1 - y0
        r0, r1 = int(y0 + INK_B0 * h), int(y0 + INK_B1 * h) + 1
        x0, x1 = int(A[2]) + 1, int(B[0])
        tot += 1
        if x1 - x0 >= 2 and r1 > r0 and float((gray[max(0, r0):r1, max(0, x0):x1] < 160).any(0).mean()) >= 0.7:
            br += 1
    return tot >= BROKEN_MIN and br >= BROKEN_LAYER * tot


INK_FILL = float(os.environ.get("MYNA_INK_FILL", "0"))   # 12-22 test switch: 0 = off (see _ink_artefact_spaces)


def _ink_artefact_spaces(ch, gray) -> set:
    """12-02: spaces pdfium generated between two Brahmic letters of one line where the rendered page shows no word gap:
    the blank-column run nearest the space (rows 15-80 % of the two letters' band, so underlines and marks do not hide it)
    is narrower than INK_SPACE x the font size.  Indic fonts whose glyph boxes are wrong (clusters drawn as pieces with
    advance gaps) get spaces inside words from the box gaps; the ink shows the word's letters touching."""
    from .textlines import _is_brahmic
    t = ch.text; n = len(t); out = set()
    if gray is None or gray.ndim != 2 or gray.shape[0] < 2:
        return out
    for i in range(1, n - 1):
        if t[i] != " " or not ch.generated[i]:
            continue
        a, b = i - 1, i + 1
        if not (_is_brahmic(t[a]) and _is_brahmic(t[b])) or ch.quarter[a] != 0 or ch.quarter[b] != 0:
            continue
        s = float(ch.size[a])
        A, B = ch.tight[a], ch.tight[b]
        if s <= 0 or not (-0.5 * s < float(B[0]) - float(A[2]) < 2.0 * s) or abs((A[1] + A[3]) - (B[1] + B[3])) > s:
            continue
        y0, y1 = float(min(A[1], B[1])), float(max(A[3], B[3])); h = y1 - y0
        r0, r1 = int(y0 + INK_B0 * h), int(y0 + INK_B1 * h) + 1
        x = float(ch.tight[i, 0]); lo, hi = max(0, int(x - s)), min(gray.shape[1], int(x + s) + 1)
        if r1 <= r0 or hi <= lo:
            continue
        col = (gray[max(0, r0):r1, lo:hi] < 160).any(0)
        best = None; k = 0
        while k < len(col):
            if not col[k]:
                m = k
                while m < len(col) and not col[m]:
                    m += 1
                d = 0 if lo + k <= x <= lo + m else min(abs(lo + k - x), abs(lo + m - x))
                if best is None or d < best[0]:
                    best = (d, m - k)
                k = m
            else:
                k += 1
        if best is not None and best[1] < INK_SPACE * s and best[0] < 0.3 * s:
            out.add(i)
        elif INK_FILL > 0:   # 12-22: the columns between the two letters' boxes are mostly ink (cluster boxes drawn wrong)
            x0, x1 = int(A[2]) + 1, int(B[0])
            if x1 - x0 >= 2 and float((gray[max(0, r0):r1, max(0, x0):x1] < 160).any(0).mean()) >= INK_FILL:
                out.add(i)
    return out


_CX = re.compile("[ऀ-෿฀-໿က-႟ក-៿]")
HR = 0.85   # the overlay is a mark glyph: at most this share of the repeated run's height
_VIR = re.compile('[\u094D\u09CD\u0A4D\u0ACD\u0B4D\u0BCD\u0C4D\u0CCD\u0D4D\u0DCA\u1039\u103A\u17D2\u0E3A]')
def overlay_dups(ch):
    t = ch.text; n = len(t)
    if not _CX.search("".join(t)): return []
    inv = np.array(ch.invisible, bool).copy(); T = ch.tight; out = []
    for i in range(1, n):
        if inv[i] or not _CX.match(t[i]) or t[i] not in t[max(0, i - 8):i]: continue   # (a repeat starts with a char seen just before)
        for L in (4, 3, 2, 1):
            if i + L > n: continue
            seq = t[i:i + L]
            js = [j for j in range(max(0, i - L - 4), i - L + 1) if t[j:j + L] == seq]
            if not js: continue
            if any(inv[i:i + L]) or not any(not unicodedata.category(c).startswith("M") and _CX.match(c) for c in seq) or any(c.isspace() for c in seq): continue
            hit = False
            for j in js:
                if any(inv[j:j + L]): continue
                a0, a1 = float(T[i:i + L, 0].min()), float(T[i:i + L, 2].max()); b0, b1 = float(T[j:j + L, 0].min()), float(T[j:j + L, 2].max())
                ha = float(T[i:i + L, 3].max() - T[i:i + L, 1].min()); hb = float(T[j:j + L, 3].max() - T[j:j + L, 1].min())
                if min(a1, b1) - max(a0, b0) >= 0.5 * max(1e-3, min(a1 - a0, b1 - b0)) and ha <= HR * hb \
                        and not _VIR.match(t[i - 1]):
                    hit = True; break
            if hit:
                out += list(range(i, i + L)); inv[i:i + L] = True; break
    return out


def _cmex_delimiters(ch) -> None:
    """CMEX big delimiters at codes pdfium returns as whitespace (see _CMEX_WS) get the character they
    draw, instead of being dropped as spaces.  A tall delimiter drawn as a stack of extension pieces
    becomes one glyph over their union (the other pieces made invisible)."""
    last = -1
    for i in range(len(ch)):
        c = ch.text[i]
        if c in _CMEX_WS and not ch.generated[i] and "CMEX" in (ch.font[i] or "").upper():
            ch.text[i] = _CMEX_WS[c]
            if last >= 0 and ch.text[last] == ch.text[i] and abs(float(ch.tight[i, 0]) - float(ch.tight[last, 0])) < 2.0 \
                    and float(ch.tight[i, 1]) <= float(ch.tight[last, 3]) + 3.0 and float(ch.tight[i, 3]) >= float(ch.tight[last, 1]) - 3.0:
                for B in (ch.tight, ch.loose):
                    B[last, 1] = min(B[last, 1], B[i, 1]); B[last, 3] = max(B[last, 3], B[i, 3])
                ch.invisible[i] = True
                continue
            last = i
        elif not ch.generated[i] and not ch.text[i].isspace():
            last = -1


# ------------------------------------------------------------------------- label fixes
def _relabel(blocks, segs, layer, H: int) -> None:
    """Fix block labels from type cues the layout net misses.  Text layer: font sizes; scans: OCR line heights;
    both: position (short blocks at the page's top / bottom edge are furniture)."""
    sz_ok = lambda bl: False  # noqa: E731
    if layer is not None:
        sz0 = layer.chars.size
        body0 = _size_median(sz0, segs, range(len(segs)))
        sz_ok = lambda bl: body0 > 0 and 0 < _size_median(sz0, segs, bl.segs) <= 1.15 * body0  # noqa: E731
    _edge_furniture(blocks, segs, H, sz_ok)
    if PAGENUM:
        _page_numbers(blocks, segs, H)
    if FURNWIDE:
        _wide_furniture(blocks, segs, H)
    if layer is not None:
        sz = layer.chars.size
        body = _size_median(sz, segs, range(len(segs)))
        _layer_headings(blocks, segs, sz, body)
        _list_headings(blocks, segs)
        _display_furniture(blocks, segs, sz, body)
    else:
        if SCANMATH_DISPLAY:
            _display_blocks(blocks, segs)
        _word_equations(blocks, segs)
        _list_headings(blocks, segs)
        _scan_headings(blocks, segs)
    if SALUTE:   # last: the size / short-line heading rules above must not make a salutation a heading again
        _salutations(blocks, segs)
    if HWTEXT:
        _hand_blocks(blocks, segs)


HWTEXT = os.environ.get("MYNA_HWTEXT", "0") == "1"
HW_TABLE_L = os.environ.get("MYNA_HW_TABLE_L", "0") == "1"
HW_LAYOUT_L = os.environ.get("MYNA_HW_LAYOUT_L", "1") == "1"
HW_TABLES_L = os.environ.get("MYNA_HW_TABLES_L", "1") == "1"
HW_LAYOUT_GATE = float(os.environ.get("MYNA_HW_LAYOUT_GATE", "0"))   # 2026-11-26: page gate score below this: layout on L's text
HW_LAYOUT_LINE = float(os.environ.get("MYNA_HW_LAYOUT_LINE", "0"))   # 2026-11-26: per-line layout-on-L above this L confidence (0: off)
SEL2_TABLE = os.environ.get("MYNA_SEL2_TABLE", "0") == "1"
HW_LAYOUT_L_MAX = float(os.environ.get("MYNA_HW_LAYOUT_L_MAX", "0.3"))   # share of a page's OCR lines H replaced, at most
HWTEXT_WORDS = int(os.environ.get("MYNA_HWTEXT_WORDS", "4"))


def _hand_blocks(blocks, segs) -> None:
    """2026-11-25: a heading / footnote / (model-made) page_furniture block whose lines the handwriting reader mostly read,
    with >= 2 lines or >= HWTEXT_WORDS words, is handwritten body text (tall handwritten lines look like headings)."""
    for bl in blocks:
        if bl.label not in ("heading", "footnote", "page_furniture") or not bl.segs or getattr(bl, "lock", False):
            continue
        ss = [segs[i] for i in bl.segs]
        if sum(getattr(x, "hw", False) for x in ss) * 2 < len(ss):
            continue
        if len({x.line for x in ss}) >= 2 or len(_block_text(segs, bl).split()) >= HWTEXT_WORDS:
            bl.label = "text"


EDGE_TOP, EDGE_BOTTOM = 0.08, 0.06   # page bands (share of the height) where short blocks are running heads / feet
EDGE_LINES, EDGE_WORDS = 3, 25


EDGE_HEADINGS = os.environ.get("MYNA_EDGE_HEADINGS", "1") == "1"
EDGE_LOCK = os.environ.get("MYNA_EDGE_LOCK", "furn")   # "0" | "furn": furniture by pattern is not re-made a heading by size |
                                                     # "band": also short blocks in the outer band (EDGE_OUTER) are furniture, locked
EDGE_OUTER_TOP, EDGE_OUTER_BOTTOM, EDGE_OUTER_WORDS = (float(x) for x in os.environ.get("MYNA_EDGE_OUTER", "0.05,0.04,6").split(","))
_FURN = re.compile(r"^\s*(page|p\.|pp\.|seite|página)?\s*[\divxlc]{1,4}(\s*(/|of|de|von)\s*\d{1,4})?\s*$|https?://|www\.|\bdoi\b|\bissn\b|"
                   r"\bvol\.?\s*\d|\bno\.\s*\d|©|\bcopyright\b|\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b|"
                   r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+(19|20)\d\d\b", re.I)


PAGENUM = os.environ.get("MYNA_PAGENUM", "1") == "1"
PAGENUM_TOP, PAGENUM_BOTTOM = 0.10, 0.15   # bands where a bare page number with nothing beyond it is furniture
_PAGENUM = re.compile(r"^\s*(page|p\.|seite|página|стр\.?|[-–—])?\s*([\d]{1,4}|[ivxlc]{1,6})\s*[-–—]?\s*$", re.I)


SALUTE = os.environ.get("MYNA_SALUTE", "1") == "1"
_SALUTE = re.compile(r"^\s*(dear\b|best regards|kind regards|warm regards|regards,|yours\b|sincerely|respectfully|for and on behalf|"
                     r"with (best|kind|warm) (regards|wishes)|thank you,|thanks,|cordially)", re.I)


def _salutations(blocks, segs) -> None:
    """A letter's salutation or closing ("Dear Sir/Madam:", "Best regards,", "For and on behalf of") is text, not a heading."""
    for bl in blocks:
        if bl.label == "heading" and bl.segs and _SALUTE.match(_block_text(segs, bl)):
            bl.label = "text"


def _page_numbers(blocks, segs, H: int) -> None:
    """A one-line text / heading block that is only a page number (digits or roman numerals, "Page 12", "- 3 -"), in the top
    PAGENUM_TOP or bottom PAGENUM_BOTTOM of the page with no other block between it and that edge, is page furniture
    (the edge rule's bands are narrower: page numbers set a little higher are missed)."""
    for bl in blocks:
        if bl.label not in ("text", "heading", "page_furniture") or not bl.segs or getattr(bl, "lock", False):
            continue
        if len({segs[si].line for si in bl.segs}) != 1 or not _PAGENUM.match(_block_text(segs, bl)):
            continue
        others = [b for b in blocks if b is not bl and b.segs and b.label != "page_furniture"]
        if bl.box[1] >= (1.0 - PAGENUM_BOTTOM) * H and not any(b.box[1] >= bl.box[3] - 2 for b in others):
            bl.label = "page_furniture"; bl.lock = True
        elif bl.box[3] <= PAGENUM_TOP * H and not any(b.box[3] <= bl.box[1] + 2 for b in others):
            bl.label = "page_furniture"; bl.lock = True


FURNWIDE = os.environ.get("MYNA_FURNWIDE", "1") == "1"
FURNWIDE_TOP, FURNWIDE_BOTTOM = 0.10, 0.12
_FURN2 = re.compile(r"\b(том|№|nº|n°|vol\.?|no\.?)\s*\d|please cite this article|contents lists available|is a service provided by|"
                    r"downloaded from|all rights reserved|\bpublished online\b|\bjournal of\b.*\d{4}", re.I)


def _wide_furniture(blocks, segs, H: int) -> None:
    """A short block (<= 2 lines, <= 25 words) that reads like page furniture (_FURN / _FURN2: page number, URL, journal line,
    repository / citation notice) in the top FURNWIDE_TOP or bottom FURNWIDE_BOTTOM, with only furniture between it and that
    edge, is furniture (the edge rule's narrower bands miss running heads set a little lower and footers a little higher)."""
    for bl in blocks:
        if bl.label not in ("text", "heading", "footnote", "caption") or not bl.segs or getattr(bl, "lock", False):
            continue
        txt = _block_text(segs, bl)
        if len({segs[si].line for si in bl.segs}) > 2 or len(txt.split()) > 25 or not (_FURN.search(txt) or _FURN2.search(txt)):
            continue
        others = [b for b in blocks if b is not bl and b.segs and b.label != "page_furniture"]
        if bl.box[1] >= (1.0 - FURNWIDE_BOTTOM) * H and not any(b.box[1] >= bl.box[3] - 2 for b in others):
            bl.label = "page_furniture"; bl.lock = True
        elif bl.box[3] <= FURNWIDE_TOP * H and not any(b.box[3] <= bl.box[1] + 2 for b in others):
            bl.label = "page_furniture"; bl.lock = True


def _edge_furniture(blocks, segs, H: int, sz_ok=lambda bl: False) -> None:
    """A short text block (at most EDGE_LINES lines and EDGE_WORDS words) lying wholly in the top EDGE_TOP or
    bottom EDGE_BOTTOM of the page is a running head, letterhead or footer, when the page has body text between."""
    top, bottom = EDGE_TOP * H, (1.0 - EDGE_BOTTOM) * H
    inside = (lambda bl: bl.box[3] > top and bl.box[1] < bottom) if EDGE_LOCK != "0" else (lambda bl: bl.box[1] >= top and bl.box[3] <= bottom)
    body = ("text", "list", "table") if EDGE_LOCK == "0" else ("text", "list", "table", "figure", "caption", "heading", "footnote", "equation")
    if not any(bl.label in body and inside(bl) for bl in blocks):   # body between (a page-long table / a figure page too)
        return
    otop, obot = EDGE_OUTER_TOP * H, (1.0 - EDGE_OUTER_BOTTOM) * H
    for bl in blocks:
        if not bl.segs or not (bl.box[3] <= top or bl.box[1] >= bottom):
            continue
        txt = _block_text(segs, bl)
        nl = len({segs[si].line for si in bl.segs})
        furn = EDGE_LOCK != "0" and bool(_FURN.search(txt))
        outer = EDGE_LOCK == "band" and (bl.box[3] <= otop or bl.box[1] >= obot) and nl <= 2 and len(txt.split()) <= EDGE_OUTER_WORDS
        if bl.label == "page_furniture":   # the layout model's own page header / footer: kept when it reads as one
            if furn or outer:
                bl.lock = True
            continue
        if bl.label in ("footnote", "caption") and furn and nl <= EDGE_LINES and len(txt.split()) <= EDGE_WORDS:
            bl.label = "page_furniture"; bl.lock = True   # journal / URL lines at the edge the layout took for notes
            continue
        if bl.label not in ("text", "heading"):
            continue
        if outer:
            bl.label = "page_furniture"; bl.lock = True
            continue
        if bl.label == "heading":
            # a heading in the band is furniture only when it reads like it (page number, date, URL, ISSN, volume,
            # copyright, journal line) or is one short line no larger than the body text (sz_ok, text layer only):
            # page-top titles stay headings
            if not EDGE_HEADINGS or not (_FURN.search(txt) or (nl == 1 and len(txt.split()) <= 8 and sz_ok(bl))):
                continue
        if nl <= EDGE_LINES and len(txt.split()) <= EDGE_WORDS:
            bl.label = "page_furniture"
            if furn:
                bl.lock = True


def _size_median(sz, segs, ids) -> float:
    """Median text-layer font size of the characters of segments `ids` (0 when they have none)."""
    v = [float(sz[c]) for si in ids for wc in segs[si].chars for c in wc if c < len(sz)]
    return float(_fmedian(v)) if v else 0.0


def _block_text(segs, bl) -> str:
    return " ".join(segs[si].text for si in bl.segs).strip()


def _layer_headings(blocks, segs, sz, body: float) -> None:
    """Text layer: a "heading" that starts lower case or ends in a comma / semicolon is a sentence fragment
    (text); a one-line short "text" block set >= HEAD_SZ x the body size is a heading."""
    for bl in blocks:
        if bl.label not in ("heading", "text") or not bl.segs:
            continue
        txt = _block_text(segs, bl)
        if not txt:
            continue
        if bl.label == "heading":
            first = next((c for c in txt if c.isalpha()), "")
            if (first and first.islower() and first.upper() != first) or txt[-1] in ",;":
                bl.label = "text"
        elif body > 0 and len({segs[si].line for si in bl.segs}) == 1 and len(txt.split()) <= 12 and txt[-1] not in ".,;":
            if _size_median(sz, segs, bl.segs) >= HEAD_SZ * body:
                bl.label = "heading"


def _display_furniture(blocks, segs, sz, body: float) -> None:
    """Text layer: running heads / feet are set at body size or smaller; "furniture" in display type is a title."""
    if body <= 0:
        return
    for bl in blocks:
        if bl.label == "page_furniture" and not getattr(bl, "lock", False) and _size_median(sz, segs, bl.segs) >= FURN_HEAD * body:
            bl.label = "heading"


def _list_headings(blocks, segs) -> None:
    """A "list" of one short line (no sentence end) is a numbered / lettered heading."""
    for bl in blocks:
        if bl.label == "list" and len(bl.segs) == 1:
            txt = segs[bl.segs[0]].text.strip()
            if txt and len(txt.split()) <= 10 and txt[-1] not in ".;,":
                bl.label = "heading"



SCANMATH_DISPLAY = os.environ.get("MYNA_SCANMATH_DISPLAY", "1") == "1"   # scan formulas alone on their line: $$..$$ blocks


def _display_blocks(blocks, segs) -> None:
    """Scans: a display formula ($$...$$ segment, _scan_math) inside a text / list block becomes its own equation
    block, the block's other lines split around it in reading order."""
    out = []
    for bl in blocks:
        disp = [i for i in bl.segs if segs[i].text.startswith("$$")]
        if not disp or bl.label in ("table", "figure", "equation") and len(disp) == len(bl.segs):
            if disp and len(disp) == len(bl.segs):
                bl.label = "equation"
            out.append(bl)
            continue
        lab = {}   # 12-04 math v1: an equation label on a display formula's line -> its own text block after the equation
        for i in disp:
            bi = segs[i].box
            for j in bl.segs:
                if j in disp or j in lab or not _EQ_LABEL.match(segs[j].text.strip()):
                    continue
                bj = segs[j].box
                ov = min(float(bi[3]), float(bj[3])) - max(float(bi[1]), float(bj[1]))
                cxj, wi = (float(bj[0]) + float(bj[2])) / 2, float(bi[2] - bi[0])
                if ov > 0.5 * max(1.0, float(bj[3] - bj[1])) and not (float(bi[0]) + 0.25 * wi <= cxj <= float(bi[2]) - 0.25 * wi):
                    lab[j] = i
        run = []
        def flush(label):
            if run:
                bx = np.array([segs[i].box[:4] for i in run], np.float32)
                out.append(Block(label=label, segs=list(run), box=np.array([bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()], np.float32)))
                run.clear()
        if bl.label in ("table", "figure"):
            out.append(bl)
            continue
        for i in bl.segs:
            if i in lab:
                continue
            if i in disp:
                flush(bl.label)
                run.append(i)
                flush("equation")
                run.extend(j for j, e in lab.items() if e == i)
                flush("text")
            else:
                run.append(i)
        flush(bl.label)
    blocks[:] = out

def _word_equations(blocks, segs) -> None:
    """Scans (no math read): an "equation" block of plain words is a heading (one short line) or text."""
    for bl in blocks:
        if bl.label == "equation" and bl.segs:
            txt = _block_text(segs, bl)
            al = sum(c.isalpha() for c in txt); nonsp = sum(not c.isspace() for c in txt)
            if txt and nonsp and al / nonsp >= 0.8 and not any(c in "=+<>^_\\/∑∫√≤≥±×" for c in txt) \
                    and max((len(w) for w in txt.split()), default=0) >= 4:
                bl.label = "heading" if len(bl.segs) == 1 and len(txt.split()) <= 6 else "text"


def _scan_headings(blocks, segs) -> None:
    """Scans, from the OCR lines' heights (Seg.size = line height): a one-line short text block in tall
    type is a heading (HEAD_OCR), so is a lone short line of words (HEAD_SHORT: a chapter / verse /
    section label) and furniture in display type (FURN_OCR).  Headings are not demoted: OCR misreads
    first letters too often for the lower-case cue."""
    hs = [float(s.size) for s in segs if s.size and s.source == "ocr"]
    med = float(_fmedian(hs)) if hs else 0.0
    for bl in blocks:
        if bl.label != "text" or not bl.segs:
            continue
        txt = _block_text(segs, bl)
        if txt and med > 0 and len(bl.segs) == 1 and len(txt.split()) <= 12 and txt[-1] not in ".,;":
            if float(segs[bl.segs[0]].size) >= HEAD_OCR * med:
                bl.label = "heading"
    for bl in blocks:
        if HEAD_SHORT_ON and bl.label == "text" and len(bl.segs) == 1:
            txt = segs[bl.segs[0]].text.strip()
            al = sum(c.isalpha() for c in txt)
            if txt and len(txt.split()) <= HEAD_SHORT and len(txt) <= 30 and txt[-1] not in ".,;:" \
                    and al >= 0.6 * sum(not c.isspace() for c in txt):
                bl.label = "heading"
    if med > 0:
        for bl in blocks:
            if bl.label == "page_furniture" and bl.segs and not getattr(bl, "lock", False) \
                    and float(_fmedian([float(segs[si].size) for si in bl.segs])) >= FURN_OCR * med:
                bl.label = "heading"


# ------------------------------------------------------------------------- geometry
UPSIDE_CHECK = os.environ.get("MYNA_UPSIDE_CHECK", "1") == "1"


def _reads_rightwards(ch, vis: list[int]) -> bool:
    """Consecutive visible glyphs on one displayed line step rightwards (> 70 % of same-line steps)."""
    idx = np.asarray([i for i in vis if ch.quarter[i] == 2], np.int64)
    if len(idx) < 20:
        return False
    t = ch.tight
    a, b = idx[:-1], idx[1:]
    h = np.maximum(t[a, 3] - t[a, 1], 1.0)
    same = np.abs((t[a, 1] + t[a, 3]) / 2 - (t[b, 1] + t[b, 3]) / 2) < 0.4 * h
    right = ((t[b, 0] > t[a, 0] + 0.1 * h) & same).sum()
    left = ((t[b, 0] < t[a, 0] - 0.1 * h) & same).sum()
    return right + left >= 10 and right > 0.7 * (right + left)


def _upright_turn(ch, vis: list[int]) -> int:
    """Quarter turns (counter-clockwise) that bring the page's text upright: the direction of at least
    TURN_SHARE of the visible characters with a quarter-turn direction, when that is not 0."""
    q = np.asarray(ch.quarter)[vis] if vis else np.zeros(0, np.int8)
    q = q[q >= 0]
    if len(q) < MIN_LAYER_CHARS:
        return 0
    n = np.bincount(q, minlength=4)
    best = int(n.argmax())
    if best and n[best] >= TURN_SHARE * len(q):
        if best == 2 and UPSIDE_CHECK and _reads_rightwards(ch, vis):
            # 12-14 (#11a): the text matrices say 180 deg but the page's own transform flips them back: the glyphs step
            # left to right on the displayed page, so the text is upright as rendered (PB2 CEJ Lincoln pages: read
            # turned, they came out reversed and letter-spaced, 0.00 vs OCRia ~0.9).  Do not turn; those glyphs are upright.
            qq = np.asarray(ch.quarter)
            qq[qq == 2] = 0
            return 0
        return best
    return 0


def _overlap(box, B: np.ndarray) -> float:
    """Share of `box` covered by the boxes B (N x 4; overlaps among them counted twice)."""
    w = np.minimum(B[:, 2], box[2]) - np.maximum(B[:, 0], box[0]); h = np.minimum(B[:, 3], box[3]) - np.maximum(B[:, 1], box[1])
    return float((np.clip(w, 0, None) * np.clip(h, 0, None)).sum() / max((box[2] - box[0]) * (box[3] - box[1]), 1.0))


def _vertical_marks(gray: np.ndarray, read: np.ndarray) -> bool:
    """Outside the boxes already read, are there SIDE_SCAN_MARKS character-sized marks that join into fewer pieces when
    smeared down the page than across it (lines of text running up or down)?"""
    s = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    m = (cv2.absdiff(s, np.full_like(s, int(np.median(s)))) > 60).astype(np.uint8)
    for a in (read / 2).astype(int):
        m[max(0, a[1] - 2):a[3] + 3, max(0, a[0] - 2):a[2] + 3] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = np.maximum(st[:, 2], st[:, 3])
    ok = (big >= 4) & (big <= 24) & (st[:, 4] >= 5)
    ok[0] = False
    if ok.sum() < SIDE_SCAN_MARKS:
        return False
    m = ok.astype(np.uint8)[lab]
    r = int(max(3, 2 * round(float(np.median(big[ok])) * 0.6) + 1))   # a little over one character
    down, across = (cv2.connectedComponents(cv2.dilate(m, np.ones(k, np.uint8)))[0] for k in ((r, 1), (1, r)))
    return down <= across


def _run_length(lines) -> float:
    """Median length of the detector's lines in units of their height."""
    return float(_fmedian([(ln.box[2] - ln.box[0]) / max(ln.H, 1.0) for ln in lines])) if lines else 0.0


def _side_turn(ch, vis: list[int]) -> int:
    """The quarter (1-3) of a sizeable part of the page running another way than upright: at least
    SIDE_SHARE of the visible quarter-turn characters and SIDE_MIN_CHARS of them; 0 when none."""
    q = np.asarray(ch.quarter)[vis] if vis else np.zeros(0, np.int8)
    q = q[q >= 0]
    if not len(q):
        return 0
    n = np.bincount(q, minlength=4)
    n[0] = 0
    best = int(n.argmax())
    return best if n[best] >= SIDE_MIN_CHARS and n[best] >= SIDE_SHARE * len(q) else 0


def _turn_back(page: Page, k: int, W0: int, H0: int) -> None:
    """Map a page read turned k quarters back to the frame as displayed (W0 x H0)."""
    back, W, H = (4 - k) % 4, page.width, page.height
    for s in page.segs:
        s.box = turn_boxes(s.box, back, W, H)[0]
        s.words = [(turn_boxes(b, back, W, H)[0], w) for b, w in s.words]
        s.wloose = []   # loose boxes stay in the turned frame: not used after a turn
        s.quarter = (s.quarter + k) % 4 if s.quarter >= 0 else s.quarter
    for b in page.blocks:
        b.box = turn_boxes(b.box, back, W, H)[0]
    page.width, page.height, page.rotation = W0, H0, 90 * k


def _from_text(s) -> Seg:
    return Seg(text=s.text, box=s.box.copy(), size=float(s.size), bold=float(s.bold), quarter=int(s.quarter),
               words=[(w.box.copy(), w.text) for w in s.words], source="text", line=int(s.line),
               chars=[list(w.chars) for w in s.words], wloose=[w.loose.copy() for w in s.words])


CHANNELS = os.environ.get("MYNA_CHANNELS", "1") == "1"
GUTTER_ALIGN = os.environ.get("MYNA_GUTTER_ALIGN", "1") == "1"
DESKEW = os.environ.get("MYNA_DESKEW", "1") == "1"
DESKEW_MIN = float(os.environ.get("MYNA_DESKEW_MIN", "0.8"))    # degrees: smaller tilts are left alone
DESKEW_GAIN = float(os.environ.get("MYNA_DESKEW_GAIN", "1.15"))  # profile sharpness gain over 0 deg required


DESKEW_BACK = os.environ.get("MYNA_DESKEW_BACK", "1") == "1"


def _skew_back(page: Page, a: float) -> None:
    """Boxes of a page read straightened by `a` degrees (_deskew) mapped back to the image as given: each box's corners
    turned back, their bounding box kept."""
    W, H = page.width, page.height
    M = cv2.getRotationMatrix2D((W / 2, H / 2), -a, 1.0)

    def back(b):
        b = np.asarray(b, np.float32)
        pts = np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]], np.float32)
        q = pts @ M[:, :2].T + M[:, 2]
        out = b.copy()
        out[:4] = [max(0.0, q[:, 0].min()), max(0.0, q[:, 1].min()), min(float(W), q[:, 0].max()), min(float(H), q[:, 1].max())]
        return out

    for sg in page.segs:
        sg.box = back(sg.box)
        sg.words = [(back(bx), w) for bx, w in sg.words]
    for bl in page.blocks:
        bl.box = back(bl.box)


def _skew_score(ys, xs, a, h):
    t = np.deg2rad(a)
    from .crop import _ink_lib
    lib = _ink_lib()
    if lib is not None and ys.dtype == np.float64 and xs.dtype == np.float64:   # native: the same score (2026-11-25)
        v = lib.skew_score(np.ascontiguousarray(ys), np.ascontiguousarray(xs), len(ys), float(np.cos(t)), float(np.sin(t)))
        if v >= 0:
            return v
    yr = (ys * np.cos(t) - xs * np.sin(t)).astype(np.int64)
    yr -= yr.min()
    hist = np.bincount(yr, minlength=h)
    return float((hist.astype(np.float64) ** 2).sum())


def _deskew(gray: np.ndarray):
    """A scanned page turned a few degrees: (upright image, angle) by the row-profile method (the angle whose ink rows are
    sharpest); (gray, 0.0) when the page is straight or the estimate is not clearly better than 0 degrees."""
    H, W = gray.shape
    f = min(1.0, 1200.0 / max(H, W))
    small = _pyr.area(gray, (max(1, int(W * f)), max(1, int(H * f)))) if f < 1 else gray
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(bw)
    if len(ys) < 2000 or len(ys) > 0.4 * bw.size:
        return gray, 0.0
    cap = 100_000 if DESKEW_FAST else 400_000   # 12-17 review: 4x fewer points, same argmax (checked on own dev pages)
    if len(ys) > cap:
        k = np.random.default_rng(0).choice(len(ys), cap, replace=False)
        ys, xs = ys[k], xs[k]
    ys = ys.astype(np.float64); xs = xs.astype(np.float64)
    h = bw.shape[0] * 2 + bw.shape[1]
    s0 = _skew_score(ys, xs, 0.0, h)
    grid = np.arange(-5.0, 5.01, 0.25)
    sc = [_skew_score(ys, xs, a, h) for a in grid]
    best = float(grid[int(np.argmax(sc))])
    fine = np.arange(best - 0.25, best + 0.251, 0.05)
    sf = [_skew_score(ys, xs, a, h) for a in fine]
    best = float(fine[int(np.argmax(sf))]); sb = max(sf)
    if abs(best) < DESKEW_MIN or sb < DESKEW_GAIN * s0:
        return gray, 0.0
    M = cv2.getRotationMatrix2D((W / 2, H / 2), best, 1.0)
    out = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, best


PROSE_MATH = os.environ.get("MYNA_PROSE_MATH", "PS")   # "": off; P: prose runs are not formulas; S: lone prose symbols stay text
_PROSE_SYM = set("~|‖¶†‡§°%#&*")
_MATHY = re.compile(r"[_^\\=<>≤≥]")
PROSE_RELAX = os.environ.get("MYNA_PROSE_RELAX", "1") == "1"   # 12-14 A2: see _prose_form


MINSCRIPT = os.environ.get("MYNA_MINSCRIPT", "1") == "1"   # 12-20 PB2: picture / logo junk read as mixed-script soup
STRAY2 = os.environ.get("MYNA_STRAY2", "0") == "1"         # 12-20 PB2: stray 1-2 character OCR lines
MINSCRIPT_PAGE, MINSCRIPT_LINE, MINSCRIPT_N = 0.03, 0.30, 3


@functools.lru_cache(maxsize=65536)
def _script_of(ch: str):
    """A letter's script family (Han / kana together), None for non-letters."""
    if not ch.isalpha():
        return None
    try:
        w = unicodedata.name(ch).split()[0]
    except ValueError:
        return None
    return "CJK" if w in ("CJK", "HIRAGANA", "KATAKANA", "IDEOGRAPHIC", "HALFWIDTH", "FULLWIDTH") else w


def _drop_minor_script(segs: list) -> list:
    """12-20: OCR lines whose letters are mostly (>= MINSCRIPT_LINE, >= MINSCRIPT_N letters) in scripts that are rare on
    the page (< MINSCRIPT_PAGE of its letters): photos, logos and textures read as letters of random scripts.  Greek is
    never treated as rare (math symbols on Latin pages)."""
    from collections import Counter
    page = Counter(); per = []
    for sg in segs:
        c = Counter(f for f in map(_script_of, sg.text) if f)
        per.append(c); page.update(c)
    n = sum(page.values())
    if not n:
        return segs
    rare = {f for f, k in page.items() if k < MINSCRIPT_PAGE * n and f not in ("GREEK", "CYRILLIC")}   # v2: Cyrillic too
    if not rare:
        return segs
    out = []
    for sg, c in zip(segs, per):
        if sg.source == "ocr":
            m = sum(k for f, k in c.items() if f in rare); tot = sum(c.values())
            if m >= MINSCRIPT_N and m >= MINSCRIPT_LINE * tot:
                continue
        out.append(sg)
    return out


_KEEP_SHORT = set("Xx✓✔✗✘☐☑☒■□●•")


def _drop_stray_short(segs: list) -> list:
    """12-20: OCR lines of 1-2 visible characters with no digit (not the page's top or bottom line, not a checkbox mark):
    stray marks read from pictures, rules and stamps."""
    ocr = [sg for sg in segs if sg.source == "ocr"]
    if len(ocr) < 3:
        return segs
    top = min(float(sg.box[1]) for sg in segs); bot = max(float(sg.box[3]) for sg in segs)
    out = []
    for sg in segs:
        t = sg.text.replace(" ", "")
        if (sg.source == "ocr" and 0 < len(t) <= 2 and not any(ch.isdigit() for ch in t) and not (set(t) & _KEEP_SHORT)
                and float(sg.box[1]) > top + 0.5 and float(sg.box[3]) < bot - 0.5):
            continue
        out.append(sg)
    return out


TINY_DROP = os.environ.get("MYNA_TINY_DROP", "0") == "1"
TINY_H, TINY_CONF = 0.35, 0.7


def _drop_tiny(segs: list) -> list:
    """OCR lines far smaller than the page's text (under TINY_H x the median line height) and read without confidence
    (under TINY_CONF): dotted rules, grid lines and texture in figures read as letters in random scripts."""
    hs = [float(s.size) for s in segs if s.size]
    if len(hs) < 3:
        return segs
    med = float(_fmedian(hs))
    return [s for s in segs if not (s.size and s.size < TINY_H * med and s.conf < TINY_CONF)]


def _prose_form(form, chars, fnt) -> bool:
    """A text-layer "formula" that is prose: (P) it swallows a run of >= 4 letters set in a non-math font (a body-text word
    such as 'lerjglementdes' read through the math net), or (S) it is one prose symbol (~ | ‖ ¶ † ‡ § ° %) the math reading
    would turn into another symbol or a stray $."""
    ids, latex = form
    vis = [c for c in ids if not chars.text[c].isspace()]
    if "S" in PROSE_MATH and len(vis) == 1 and chars.text[vis[0]] in _PROSE_SYM:
        return True
    relaxed = False
    from . import mathread as _MR
    if PROSE_RELAX and not _MR.PAGE_MATHY and _MATHY.search(latex):   # 12-14: never on math pages (OPB arXiv algorithm block)
        # 12-14 A2: a relation / command in the LaTeX no longer protects a "formula" none of whose glyphs is in a math or
        # TeX font (a URL's '?q=', code 'x = sorted(...)'): the prose-run test below decides
        from .mathread import _TEX_TEXT_FONT
        relaxed = not any(fnt and (_MATH_FONT.search(fnt[c] or "") or _TEX_TEXT_FONT.search(fnt[c] or "")) for c in ids)
    if "P" in PROSE_MATH and (relaxed or not _MATHY.search(latex)):   # sub/superscripts, commands or relations: a formula
        run = best = 0
        for c in ids:
            ch = chars.text[c]
            mathfont = bool(fnt and _MATH_FONT.search(fnt[c] or ""))
            if ch.isalpha() and not mathfont:
                run += 1; best = max(best, run)
            elif not ch.isspace():
                run = 0
        if best >= 4:
            return True
    return False


MATH_TEXT = os.environ.get("MYNA_MATH_TEXT", "1") == "1"   # words between the pieces of one displayed row stand in the formula
MATH_PAIR = os.environ.get("MYNA_MATH_PAIR", "1") == "1"
from .mathtree import _join as MT_join
MATH_JOIN = int(os.environ.get("MYNA_MATH_JOIN", "1"))   # 1: pieces of a displayed equation on one row are one formula; 2: and its rows one aligned block
_EQ_NO = re.compile(r"^\s*\(?\\?[A-Za-z]?[\d.\-]+[a-z]?\)?\s*$")
_REL_END = re.compile(r"(=|<|>|\\(le|ge|leq|geq|equiv|approx|sim|simeq|cong|propto|subset|subseteq|to|mapsto|in|times|cdot))\s*$")
_REL_START = re.compile(r"^(=|<|>|\\(le|ge|leq|geq|equiv|approx|sim|simeq|cong|propto|subset|subseteq|to|mapsto|coloneqq|ll|gg|lesssim|gtrsim)(?![A-Za-z]))")


def _between(chars, rest, a, b) -> list:
    """The text characters standing between two boxes of one row, left to right."""
    return sorted((c for c in rest if a[2] <= (chars.tight[c][0] + chars.tight[c][2]) / 2 <= b[0]
                   and min(a[1], b[1]) <= (chars.tight[c][1] + chars.tight[c][3]) / 2 <= max(a[3], b[3])), key=lambda c: chars.tight[c][0])


def _join_display(segs: list[Seg], bl, forms: list, chars) -> list:
    """A displayed equation with wide gaps ('f(x) = 0    for all x') comes from the reader in pieces: pieces level with each
    other and with no text between them are one formula, in x order."""
    if len(forms) < 2:
        return forms
    own = {c for m, _ in forms for c in m}
    rest = [c for i in bl.segs for wc in (segs[i].chars or ()) for c in wc if c not in own and not chars.text[c].isspace()]
    bb = []
    for m, l in forms:
        t = np.stack([chars.tight[c] for c in m]); bb.append([float(t[:, 0].min()), float(t[:, 1].min()), float(t[:, 2].max()), float(t[:, 3].max())])
    order = sorted((k for k in range(len(forms)) if not _EQ_NO.match(forms[k][1])), key=lambda k: bb[k][0])
    left = [k for k in range(len(forms)) if k not in set(order)]
    rows = []
    for k in order:
        b = bb[k]
        for r in rows:
            a = r[1]
            if b[0] >= a[2] - 1 and min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3] - a[1], b[3] - b[1]) and (MATH_TEXT and len(_between(chars, rest, a, b)) <= 60) or b[0] >= a[2] - 1 and min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3] - a[1], b[3] - b[1]) and not any(
                    a[2] <= (chars.tight[c][0] + chars.tight[c][2]) / 2 <= b[0] and a[1] <= (chars.tight[c][1] + chars.tight[c][3]) / 2 <= a[3] for c in rest):
                r[0].append(k); r[1] = [a[0], min(a[1], b[1]), b[2], max(a[3], b[3])]
                break
        else:
            rows.append([[k], b])
    if MATH_TEXT:
        out = []
        for ks, b in rows:
            mem, tex, p = [], "", None
            for k in ks:
                if p is not None:
                    words = _between(chars, rest, bb[p], bb[k])
                    if words:
                        w = "".join((" " if n and chars.tight[c][0] - chars.tight[words[n - 1]][2] > 0.18 * chars.size[c] else "") + chars.text[c] for n, c in enumerate(words))
                        w = re.sub(r"([#$%&_{}])", r"\\\1", w)
                        s = float(chars.size[words[0]]) or 10.0
                        l_, r_ = chars.tight[words[0]][0] - bb[p][2] > 0.8 * s, bb[k][0] - chars.tight[words[-1]][2] > 0.8 * s
                        tex += ("\\quad" if l_ else "") + "\\text{%s%s%s}" % ("" if l_ else " ", w, "" if r_ else " ") + ("\\quad " if r_ else "")
                        mem += words
                    else:
                        near = bb[k][0] - bb[p][2] < 0.4 * float(max(chars.size[c] for c in forms[k][0]))
                        tex += " " if near or _REL_START.match(forms[k][1]) or _REL_END.search(forms[p][1]) else "\\quad "
                tex += forms[k][1]; mem += list(forms[k][0]); p = k
            out.append((mem, tex, b))
    else:
        out = [([c for k in ks for c in forms[k][0]], "".join((" " if _REL_START.match(forms[k][1]) or _REL_END.search(forms[p][1]) else "\\quad ") + forms[k][1] if n else forms[k][1]
                                                              for n, (p, k) in enumerate(zip([None] + ks, ks))), b) for ks, b in rows]
    out.sort(key=lambda f: f[2][1])
    if MATH_JOIN >= 2 and len(out) > 1 and not rest:
        out = [([c for m, _, _ in out for c in m], "\\begin{aligned}" + "\\\\ ".join(
            ("&" if k == 0 or _REL_START.match(l) else "&\\quad ") + l for k, (_, l, _) in enumerate(out)) + "\\end{aligned}", None)]
    return [(m, l) for m, l, _ in out] + [forms[k] for k in left]


def _apply_math(segs: list[Seg], bl, forms: list, chars, display: bool) -> None:
    """Rewrite a block's segments with its formulas: each formula as LaTeX between $ ($$ in an
    equation block) where its first character comes in reading order; its other characters dropped."""
    if display and MATH_JOIN:
        forms = _join_display(segs, bl, forms, chars)
    owner = {c: k for k, (m, _) in enumerate(forms) for c in m}
    done: set[int] = set()
    d = "$$" if display else "$"
    for si in bl.segs:
        s = segs[si]
        if not s.chars or not any(c in owner for wc in s.chars for c in wc):
            continue
        words = []
        for (_, wt), wc in zip(s.words, s.chars):
            if not any(c in owner for c in wc):
                words.append(wt)
                continue
            buf = ""
            for c in wc:
                k = owner.get(c)
                if k is None:
                    buf += chars.text[c]
                elif k not in done:
                    done.add(k)
                    if MATH_PAIR and buf.endswith(d) and d == "$" and not chars.text[c].isspace():
                        buf = MT_join([buf[:-1], forms[k][1]]) + d   # touching formulas are one: '$a$$b$' opens a display
                    else:
                        buf += f"{d}{forms[k][1]}{d}"
            if buf:
                words.append(buf)
        s.text = " ".join(words)


def _ocr_words(text: str, xs: list[float], x0: float, sx: float, box, ideographs: bool = True) -> list:
    """Word boxes of an OCR line from its characters' positions (crop pixels -> page x).  A word's box runs
    from its leftmost to its rightmost character whatever the reading direction (right-to-left lines step
    leftwards, and Indic pre-base vowels are drawn left of their consonant), padded by half the pitch."""
    if len(xs) != len(text) or not text:
        return [(np.asarray(box, np.float32).copy(), text)]
    px = [x0 + u * sx for u in xs]
    pitch = float(_fmedian(np.abs(np.diff(px)))) if len(px) > 1 else float(box[3] - box[1]) * 0.5
    pitch = max(pitch, 1.0)
    out, cur = [], []

    def flush():
        if cur:
            wt = "".join(k for k, _ in cur)
            xa, xb = min(x for _, x in cur) - pitch / 2, max(x for _, x in cur) + pitch / 2
            out.append((np.array([xa, box[1], xb, box[3]], np.float32), wt))
            cur.clear()

    for c, x in list(zip(text, px)) + [(" ", None)]:
        if c == " ":
            flush()
        elif ideographs and _ideograph(c):   # Han / kana are written without spaces: each character a word of its own
            flush()
            cur.append((c, x))
            flush()
        else:
            cur.append((c, x))
    return out


def _spaced(seg):
    """The segment with its space-split words (OCR lines with Han / kana keep both word lists)."""
    return seg if seg.wspaced is None else replace(seg, words=seg.wspaced)


TABLE_HEADS = os.environ.get("MYNA_TABLE_HEADS", "1") == "1"   # 11-29: header rows split off a table glued back
_CAPTION_START = re.compile(r"^\s*(table|tab\.|tbl\.|figure|fig\.|source|note|notes|\*|表|图|圖)", re.I)


def _one_line(segs, ids) -> bool:
    cy = [(segs[i].box[1] + segs[i].box[3]) / 2 for i in ids]
    h = float(_fmedian([max(segs[i].box[3] - segs[i].box[1], 1.0) for i in ids]))
    return max(cy) - min(cy) < 0.6 * h


def _glue_table_heads(blocks, segs) -> list:
    """A table's header row read as a block of its own, directly above it (gap <= 2.5 line heights for a one-line table, 1.5 for a text line; within its width), joins
    the table: a one-line table at least half the table's width (a split-off header row: the table below kept empty
    headings), or a short one-line text / heading that starts right of the table's left edge (a column-group heading over
    some of its columns: 'Chromosome 5').  Captions ('Table 1.', 'Note', ...) and lines from the table's left edge stay."""
    changed = True
    while changed:
        changed = False
        for T in [b for b in blocks if b.label == "table"]:
            tx0, ty0, tx1, ty1 = [float(v) for v in T.box[:4]]
            tw = max(tx1 - tx0, 1.0)
            for B in blocks:
                if B is T or B.label not in ("table", "text", "heading") or not B.segs:
                    continue
                bx0, by0, bx1, by1 = [float(v) for v in B.box[:4]]
                h = float(_fmedian([max(segs[i].box[3] - segs[i].box[1], 1.0) for i in B.segs]))
                gap = ty0 - by1
                if not (-0.3 * h <= gap <= (2.5 if B.label == "table" else 1.5) * h) or bx0 < tx0 - 0.02 * tw or bx1 > tx1 + 0.02 * tw:
                    continue
                if not _one_line(segs, B.segs):
                    continue
                txt = " ".join(segs[i].text for i in B.segs).strip()
                if B.label == "table":
                    ok = (bx1 - bx0) >= 0.5 * tw
                else:
                    # not a title centred over the whole table ('Uniform Residential Appraisal Report' above a form table)
                    ok = (len(txt.split()) <= 8 and not _CAPTION_START.match(txt) and bx0 > tx0 + 0.08 * tw
                          and abs((bx0 + bx1) / 2 - (tx0 + tx1) / 2) > 0.10 * tw)
                if ok:
                    T.segs = list(B.segs) + list(T.segs)
                    T.box = union([T.box, B.box])
                    blocks = [b for b in blocks if b is not B]
                    changed = True
                    break
            if changed:
                break
    return blocks


BULLET_TABLES = os.environ.get("MYNA_BULLET_TABLES", "1") == "1"   # 11-30: a bullet column + text column 'table' is a list


def _demote_bullet_tables(blocks) -> None:
    """A two-column 'table' whose first column holds only bullet marks (1-2 non-digit characters per row: '•', '■' read as
    'I', 'o', '-') and whose second column is running text (>= 25 characters per row on average) is a bulleted list on a
    slide or in a textbook, not a table: its block becomes text."""
    for bl in blocks:
        if bl.label != "table" or not bl.html:
            continue
        rows = re.findall(r"<tr>(.*?)</tr>", bl.html, re.S)
        if len(rows) < 2:
            continue
        cells = [[re.sub(r"<[^>]+>", " ", x).strip() for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)] for r in rows]
        if any(len(c) != 2 for c in cells):
            continue
        first = [c[0] for c in cells]; second = [c[1] for c in cells]
        if all(len(f) <= 2 and not any(ch.isdigit() for ch in f) for f in first) and sum(len(x) for x in second) / len(second) >= 25:
            bl.label, bl.html = "text", None


def _merge_tables(blocks, alt, segs) -> list:
    """`blocks` (reading order) with the table blocks of the alternative layout `alt` put in: each table takes its
    segments out of the blocks that held them and stands where the first of them stood."""
    tabs = [b for b in alt if b.label == "table"]
    if not tabs:
        return blocks
    taken = {si for tb in tabs for si in tb.segs}
    out, placed = [], set()
    for bl in blocks:
        for k, tb in enumerate(tabs):
            if k not in placed and taken & set(bl.segs) & set(tb.segs):
                out.append(tb); placed.add(k)
        rest = [si for si in bl.segs if si not in taken]
        if rest:
            bx = np.array([segs[si].box[:4] for si in rest], np.float32)
            out.append(Block(label=bl.label, segs=rest, box=np.array([bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()], np.float32), html=bl.html))
    out += [tb for k, tb in enumerate(tabs) if k not in placed]
    return out


def _ideograph(c: str) -> bool:
    o = ord(c)
    return 0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FA1F


MARGINNUM = os.environ.get("MYNA_MARGINNUM", "1") == "1"   # 12-20 plan 1D (margin line numbers)
_INT_RE = re.compile(r"^\d{1,4}$")


def _margin_numbers(segs, blocks, W) -> list:
    """12-20 plan 1D: bare-integer segments in a vertically aligned column in the outer 15 % of the page, >= 5 of them,
    mostly increasing top to bottom in steps of 1 or 5, outside tables -> moved out of their blocks into one
    page_furniture block (line numbers of pleadings / manuscripts / code listings were read as part of the prose)."""
    in_tab = {i for bl in blocks if bl.label == "table" for i in bl.segs}
    cand = [i for i, sg in enumerate(segs) if i not in in_tab and _INT_RE.match(sg.text.strip())
            and (float(sg.box[2]) <= 0.15 * W or float(sg.box[0]) >= 0.85 * W)]
    best = []
    for side in ("L", "R"):
        c = [i for i in cand if (float(segs[i].box[2]) <= 0.15 * W) == (side == "L")]
        if len(c) < 5:
            continue
        xc = np.array([(float(segs[i].box[0]) + float(segs[i].box[2])) / 2 for i in c])
        med = float(np.median(xc))
        c = [i for i, x in zip(c, xc) if abs(x - med) <= 0.02 * W]
        if len(c) < 5:
            continue
        c.sort(key=lambda i: float(segs[i].box[1]))
        v = [int(segs[i].text.strip()) for i in c]
        steps = [b - a for a, b in zip(v, v[1:])]
        if sum(d in (1, 5) for d in steps) < 0.8 * len(steps):
            continue
        # line numbers mark every line at a steady pitch (agenda / section numbers sit at irregular gaps)
        ys = [float(segs[i].box[1]) for i in c]
        g = np.array([(y2 - y1) / d for y1, y2, d in zip(ys, ys[1:], steps) if d in (1, 5)])
        if len(g) < 4 or float(np.std(g) / max(np.mean(g), 1e-6)) > 0.25:
            continue
        if len(c) < 8:   # 12-20 review: >= 8 numbered lines (a split 5-item list / table index column is shorter)
            continue
        # 12-20 review: a clear gutter to the text on the same row, and that text mostly wrapped prose (>= 30 % of rows
        # start lowercase) - not a list's capitalised items or a borderless table's rows
        num = set(c); gaps, low, rows = [], 0, 0
        for i in c:
            y0, y1 = float(segs[i].box[1]), float(segs[i].box[3]); cw = max(float(segs[i].box[2] - segs[i].box[0]) / max(len(segs[i].text.strip()), 1), 1.0)
            row = [sg for j, sg in enumerate(segs) if j not in num and min(y1, float(sg.box[3])) - max(y0, float(sg.box[1])) > 0.5 * (y1 - y0)]
            if side == "L":
                row = [sg for sg in row if float(sg.box[0]) > float(segs[i].box[2])]
                if row:
                    nb = min(row, key=lambda sg: float(sg.box[0])); gaps.append((float(nb.box[0]) - float(segs[i].box[2])) / cw)
            else:
                row = [sg for sg in row if float(sg.box[2]) < float(segs[i].box[0])]
                if row:
                    nb = max(row, key=lambda sg: float(sg.box[2])); gaps.append((float(segs[i].box[0]) - float(nb.box[2])) / cw)
            if row:
                rows += 1; t = nb.text.lstrip()
                low += bool(t) and t[0].islower()
        if rows < 5 or float(np.median(gaps)) < 1.5 or low < 0.3 * rows:
            continue
        if len(c) > len(best):
            best = c
    if not best:
        return blocks
    take = set(best)
    for bl in blocks:
        if bl.label != "table":
            bl.segs = [i for i in bl.segs if i not in take]
    blocks = [bl for bl in blocks if bl.segs or bl.label in ("table", "figure") or bl.html]
    bx = np.array([segs[i].box for i in best], np.float32)
    box = np.array([bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()], np.float32)
    blocks.append(Block(label="page_furniture", segs=best, box=box, html=""))   # html "": layout only, not in the page text
    return blocks


CODEBLK = os.environ.get("MYNA_CODEBLK", "0") == "1"   # 12-20 plan 1D (code blocks); off until gated on its own
_CODE_PUNCT = set("{}();=<>[]")
_CODE_END = ("{", "}", ";", ")", ":")
_CODE_OPS = ("=>", "::", "==", "!=")
_CODE_SYN = re.compile(r"[;{}]|=>|::|==|!=|\b[A-Za-z_][\w.\[\]]*\s*=[^=]")   # 12-20 review: assignment / statement syntax
_CODE_FONT2 = re.compile(r"mono|monl|nimbusmon|courier|consol|code|menlo|inconsolata|lucida ?console|typewriter|\btt\b|cmtt", re.I)


def _code_blocks(segs, blocks, layer) -> None:
    """12-20 plan 1D: code listings.  Runs of vertically adjacent text / list / heading blocks sharing a left edge (within
    one character) and not clearly proportional block by block are judged as a whole (layout cuts a listing into
    comment 'headings' and 2-line list items): >= 3 lines, monospaced (text layer: >= 60 % of characters in a monospace
    font; OCR: word advance width / letter CV <= 0.12 over >= 5 words), code punctuation { } ( ) ; = < > [ ] >= 4 % and
    letters >= 30 % of its characters, lines indented on a character grid -> one 'code' block, <pre> with indentation."""
    import html as _html
    fnt = layer.chars.font if layer is not None and getattr(layer, "chars", None) is not None else None

    def adv_of(lines):
        return [float(b[2] - b[0]) / len(t) for sg in lines for b, t in sg.words if len(t) >= 3 and float(b[2] - b[0]) > 0]

    def cv(a):
        return float(np.std(a) / max(np.mean(a), 1e-6))

    cand = []
    for k, bl in enumerate(blocks):
        if bl.label not in ("text", "list", "heading") or not bl.segs:
            continue
        a = adv_of([segs[i] for i in bl.segs])
        if len(a) >= 3 and cv(a) > 0.15:
            continue   # clearly proportional type
        cand.append(k)
    cand.sort(key=lambda k: float(blocks[k].box[1]))
    runs = []   # 12-20 review: several open runs (two-column pages); indented continuations join (left edge within
    for k in cand:   # -1.5 .. +12 characters of the run's edge, horizontal overlap with the run)
        b = blocks[k]; placed = False
        for run in runs:
            p = blocks[run[-1]]
            lh = float(np.median([float(segs[i].box[3] - segs[i].box[1]) for i in p.segs]))
            unit = float(np.median(adv_of([segs[i] for i in p.segs]) or [lh * 0.6]))
            rx0 = min(float(blocks[j].box[0]) for j in run); rx1 = max(float(blocks[j].box[2]) for j in run)
            if (-0.5 * lh <= float(b.box[1]) - float(p.box[3]) <= 2.0 * lh and min(rx1, float(b.box[2])) - max(rx0, float(b.box[0])) > 0
                    and rx0 - 1.5 * unit - 1 <= float(b.box[0]) <= rx0 + 12 * unit):
                run.append(k); placed = True
                break
        if not placed:
            runs.append([k])
    drop = set()
    for ks in runs:
        lines_i = sorted({i for k in ks for i in blocks[k].segs}, key=lambda i: (float(segs[i].box[1]), float(segs[i].box[0])))
        if len(lines_i) < 3:
            continue
        lines = [segs[i] for i in lines_i]
        vis = [c for sg in lines for c in sg.text if not c.isspace()]
        if len(vis) < 20 or sum(c in _CODE_PUNCT for c in vis) < 0.04 * len(vis) or sum(c.isalpha() for c in vis) < 0.3 * len(vis):
            continue
        # 12-20 review: real code operators on >= 40 % of lines (parentheses alone are prose / metadata notes)
        if sum(bool(_CODE_SYN.search(sg.text)) for sg in lines) < 0.4 * len(lines):
            continue
        adv = adv_of(lines)
        if fnt is not None and all(sg.source == "text" for sg in lines) and any(sg.chars for sg in lines):
            ids = [c for sg in lines for wc in sg.chars for c in wc]
            if not ids or sum(bool(_CODE_FONT2.search(fnt[c] or "")) for c in ids) < 0.6 * len(ids) or not adv:
                continue
        elif len(adv) < 5 or cv(adv) > 0.12:
            continue
        unit = float(np.median(adv)); x0 = min(float(sg.box[0]) for sg in lines)
        ind = [(float(sg.box[0]) - x0) / unit for sg in lines]
        if sum(abs(v - round(v)) <= 0.25 for v in ind) < 0.8 * len(ind) or max(ind) > 16.5:   # > 16 spaces: table columns
            continue
        code = "\n".join(" " * int(round(v)) + sg.text.strip() for v, sg in zip(ind, lines))
        first = blocks[ks[0]]
        first.label = "code"; first.segs = lines_i; first.html = "<pre>" + _html.escape(code) + "</pre>"
        first.box = np.array([min(float(blocks[k].box[0]) for k in ks), min(float(blocks[k].box[1]) for k in ks),
                              max(float(blocks[k].box[2]) for k in ks), max(float(blocks[k].box[3]) for k in ks)], np.float32)
        drop |= set(ks[1:])
    if drop:
        blocks[:] = [bl for k, bl in enumerate(blocks) if k not in drop]


VECCHART = os.environ.get("MYNA_VECCHART", "1") == "1"   # 12-20 plan 6: de-render vector charts into data tables


VECCHART_OCR = os.environ.get("MYNA_VECCHART_OCR", "0") == "1"   # 12-20: OCR the axis strips of a chart whose labels are glyph outlines


VECCHART_RASTER = os.environ.get("MYNA_VECCHART_RASTER", "1") == "1"   # 12-21 night: flat-colour chart IMAGES on text-layer pages (colour segmentation + OCR)


VECCHART_GLYPHOCR = os.environ.get("MYNA_VECCHART_GLYPHOCR", "1") == "1"   # 12-21 night: OCR the empty label strips of a CONFIRMED chart only (coloured bars of varying length / a coloured data line; +-45 degree category labels too)


VECCHART_KEEPSMART = os.environ.get("MYNA_VECCHART_KEEPSMART", "0") == "1"   # 12-21 night (OFF: e3 -0.3, the layout table was often the better reading, 83 pages): a chart table whose values are >= 90 % printed data labels replaces the layout's table (both tables = every point repeated)


VECCHART_KEEP = os.environ.get("MYNA_VECCHART_KEEP", "1") == "1"   # 12-20: a confident chart over a layout table is added after it (measured better than replacing it: PB2 charts 32.85 vs 32.09, no layout table lost on table pages); "0" = replace


def _cover(a, b) -> float:
    """Share of box b (pixels) inside box a."""
    w = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    h = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    return w * h / max(float(b[2] - b[0]) * float(b[3] - b[1]), 1.0)


def _vector_charts(page, pdf_page, gray=None, conv=None) -> None:
    """Each vector chart on the page (vchart.charts_page) -> a table block (its data: categories x series) placed after the
    blocks above it; the page is re-rendered when one is added.  With gray + conv, a chart without a value axis gets its
    axis / category strips read by OCR (labels drawn as outlined glyphs have no text).  The rendered image starts at the
    CropBox corner; path / text coordinates are PDF user space (x = left + px / s, y = top - py / s)."""
    import html as _html
    from . import vchart
    cb = [float(v) for v in pdf_page.get_cropbox()]
    ocr = None
    if (VECCHART_OCR or VECCHART_GLYPHOCR) and gray is not None and conv is not None:
        from .vchart_ocr import make_ocr
        ocr = make_ocr(gray, cb, DPI, conv.ocr_segments)
    cl, ct, s = cb[0], cb[3], DPI / 72.0
    tabs = [bl.box for bl in page.blocks if bl.label == "table"]
    skip = [(cl + float(t[0]) / s, ct - float(t[3]) / s, cl + float(t[2]) / s, ct - float(t[1]) / s) for t in tabs]   # pixels -> PDF
    try:
        tbs = vchart.charts_page(pdf_page, ocr, skip, strict=not VECCHART_OCR)
    except Exception:   # noqa: BLE001  (a malformed drawing: no chart table, never a failed page)
        return
    if VECCHART_RASTER and gray is not None and conv is not None:   # 12-21 night: flat-colour chart images
        try:
            from . import vchart_raster
            if ocr is None:
                from .vchart_ocr import make_ocr
                ocr = make_ocr(gray, cb, DPI, conv.ocr_segments)
            tbs = list(tbs) + vchart_raster.raster_charts(pdf_page, conv.ocr_segments, ocr, skip, gray=gray, dpi=DPI)
        except Exception:   # noqa: BLE001
            pass
    if not tbs:
        return
    added = False; mine = set()   # chart blocks added here (never replaced by a later chart)
    conv_tabs = {id(bl) for bl in page.blocks if bl.label == "table"}   # layout tables (a chart may turn one into a figure)
    for tb in tbs:
        x0, y0, x1, y1 = tb["box"]
        box = np.array([(x0 - cl) * s, (ct - y1) * s, (x1 - cl) * s, (ct - y0) * s], np.float32)
        ab = max(float(box[2] - box[0]) * float(box[3] - box[1]), 1.0)
        def _ov(t):
            return (max(0.0, min(float(box[2]), float(t[2])) - max(float(box[0]), float(t[0])))
                    * max(0.0, min(float(box[3]), float(t[3])) - max(float(box[1]), float(t[1])))
                    >= 0.3 * min(ab, max(float(t[2] - t[0]) * float(t[3] - t[1]), 1.0)))
        k = None
        if tb.get("over_table"):   # a confident chart the layout read as a table: the chart table replaces that table
            hit = [i for i, bl in enumerate(page.blocks) if (bl.label == "table" or id(bl) in conv_tabs) and _ov(bl.box)]
            if hit and VECCHART_KEEP and not (VECCHART_KEEPSMART and tb.get("labshare", 0.0) >= 0.9):   # keep the layout's reading; that block IS the chart: a figure holding both tables
                blk = page.blocks[hit[0]]
                e = _html.escape
                h2 = "<table>\n<tr>" + "".join(f"<th>{e(c)}</th>" for c in tb["head"]) + "</tr>\n" + "".join(
                    "<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>\n" for r in tb["rows"]) + "</table>"
                if blk.label == "table" and blk.html is None:
                    blk.html = ""
                blk.label = "figure"; blk.html = (blk.html + "\n" if blk.html else "") + h2
                mine.add(id(blk)); added = True
                continue
            elif hit:
                k = hit[0]
                page.blocks[:] = [bl for i, bl in enumerate(page.blocks) if i not in set(hit)]
        elif any(_ov(t) for t in tabs):
            continue   # the layout already found a table here (shaded table rows are not a chart)
        e = _html.escape
        # no title line: the caption is already page text; a copy would be repeated text
        h = "<table>\n<tr>" + "".join(f"<th>{e(c)}</th>" for c in tb["head"]) + "</tr>\n" + "".join(
            "<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>\n" for r in tb["rows"]) + "</table>"
        # 12-21: a chart is a picture whose content is its data table - a figure block carrying the table (layout grading
        # reads a chart as Picture; a separate table box there cost PB2 layout 75.07 -> 74.58).  A layout figure block
        # already covering the chart takes the table; else a new figure block goes in.
        fig = next((bl for bl in page.blocks if bl.label == "figure" and not bl.html and id(bl) not in mine and _cover(bl.box, box) >= 0.5), None)
        if fig is not None:
            fig.html = h; mine.add(id(fig)); added = True
            continue
        if k is None:
            k = next((i for i, bl in enumerate(page.blocks) if float(bl.box[1]) > float(box[3])), len(page.blocks))
        nb = Block(label="figure", segs=[], box=box, html=h); mine.add(id(nb))
        page.blocks.insert(k, nb); added = True
    if added:
        page.html = page_html(page)
