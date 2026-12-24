"""Script-routed line recognition: one recognizer per script group (L: Latin / Cyrillic / Greek, C: CJK,
W: the other scripts; recdata/subvocab.py), a small router picks each line's group.

A drop-in for Recognizer (same call and line geometry).  A models folder routes when it holds router.onnx
next to rec.onnx (group L) and rec_C.onnx / meta_C.json, rec_W.onnx / meta_W.json.

Each line's group: the router's probabilities on the line's first RW columns, combined with the page's
(the width-weighted mean over the call's lines; one call = one page's lines): log p_line + PAGE x log p_page.
A line whose combined top choice is not sure (probability < SURE) is also read by the runner-up group's
model and the more confident reading is kept, so a routing slip costs time, not text.

Garbage recheck: an L line whose reading is mostly out-of-vocabulary words (a share >= GARB of its >= 3 words of
3+ letters) at a mean confidence below GARB_CONF is also read by the best other group (C or W); that reading wins
when it is GARB_GAIN more confident and has letters of its own scripts (a whole page of a non-Latin script routed
to L comes out as Latin garbage otherwise)."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs

from .lexicon import _words
from .ortsess import session
from .recognize import ISOLATE, Recognizer, isolated_batches

GROUPS = ("L", "C", "W")
RW = 320              # router input: a line's first RW crop columns
RWIN = int(os.environ.get("MYNA_RWIN", "2"))   # 12-02: router windows per wide line (see _probs)
ROUTER_BATCH = 32
PAGE = 1.0            # weight of the page's group probabilities against the line's own
SURE = 0.9            # a line routed with less combined probability is also read by the runner-up group
# 12-17 review fixes (flags, default off until gated):
R6FIX = os.environ.get("MYNA_R6FIX", "1") == "1"       # a W line whose OWN top group is W is never a "fallback" read (no conf 0 for digits / Latin)
LINE2ND = os.environ.get("MYNA_LINE2ND", "0") == "1"   # the line-only router argmax, when it differs from the page-weighted top, is read too
R6_SURE = float(os.environ.get("MYNA_R6_SURE", "0.95"))
FB_NATIVE = int(os.environ.get("MYNA_FB_NATIVE", "2"))          # router6 fallback reads: own-script letters needed
FB_MARGIN = float(os.environ.get("MYNA_FB_MARGIN", "0"))      # ... and the confidence margin over the line's own reading
FB_MARGIN_HI = float(os.environ.get("MYNA_FB_MARGIN_HI", "0"))  # ... on pages with almost no confident W lines
FB_PAGE_W = float(os.environ.get("MYNA_FB_PAGE_W", "0.05"))   # router6: a W line whose top expert holds less of the W mass is also read by the runner-up expert
GARB = 0.45           # garbage recheck: share of out-of-vocabulary words in the line
GARB_CONF = 0.85      # garbage recheck: only lines read below this mean confidence
GARB_GAIN = 0.05      # garbage recheck: confidence margin the other group's reading needs
# 2026-11-25 handwriting reader (rec_H.onnx / meta_H.json): an L line read below HW_CONF mean confidence is read again by
# H_rec, whose reading is kept when it is HW_GAIN more confident (a print line sent there costs time, not text)
FB_LAZY = float(os.environ.get("MYNA_FB_LAZY", "0.8"))   # 2026-11-26 speed: > 0 skips the other experts for a fallback W line
# whose first expert already read it with >= FB_NATIVE native letters at >= this confidence
FB_P6MIN = float(os.environ.get("MYNA_FB_P6MIN", "2"))  # 11-30 19z: fallback W reads off (router6 retrained on real lines; full OPB 19w+fboff 12,899, net -1 n.s., rare-script rows = 19o)   # 2026-11-26 speed: a fallback W line is read by another expert only
# when router6 gives that expert at least this probability for the line (per line; the page-level prior failed)
L2_CONF = float(os.environ.get("MYNA_L2_CONF", "0"))       # 12-22 night: > 0: L lines read below this confidence are read again by the 48-row L (rec_topk_L2)
L2_HSKIP = float(os.environ.get("MYNA_L2_HSKIP", "0"))   # > 0: a line the 48-row L has read again and that now stands at >= this is not sent to H
L2_AFTER = float(os.environ.get("MYNA_L2_AFTER", "0.95"))   # > 0: the 48-row L reads last: only lines that L and H both leave below this
L2_OMIT = os.environ.get("MYNA_L2_OMIT", "1") == "1"   # a shorter third reading is scored over the length of the line
L2_OOV = float(os.environ.get("MYNA_L2_OOV", "0"))   # > L2_AFTER: so are lines below this that hold a lower-case word the lexicon does not know
L2_AGREE = float(os.environ.get("MYNA_L2_AGREE", "0.7"))   # < 1: a line on which L and H read the same text needs no third reading at or above this
L2_BLEND = os.environ.get("MYNA_L2_BLEND", "0") == "1"   # a line it wins carries the mean of the two readers' confidences
L2_MARGIN = float(os.environ.get("MYNA_L2_MARGIN", "0"))   # its reading wins when its confidence > L's - this
RV2_GROUP = os.environ.get("MYNA_RV2_GROUP", "1") == "1"   # 12-22 route_v2 (rv2.py): its group head routes the lines
RV2_HW = float(os.environ.get("MYNA_RV2_HW", "0"))        # > 0: an L line goes to H only at route_v2 p(handwritten) >= this
RV2_HW_LOW = float(os.environ.get("MYNA_RV2_HW_LOW", "0"))   # with RV2_HW: an L line read below this confidence goes to H anyway
RV2_JUNK = float(os.environ.get("MYNA_RV2_JUNK", "0"))    # > 0: a line at route_v2 p(non-text) >= this reads nothing
HW_CONF = float(os.environ.get("MYNA_HW_CONF", "0.995"))   # 11-26 FiLM H: 0.97 (0.95: 284, 0.97: 285, 0.99: 286 hw; noise-level)
HW_GAIN = float(os.environ.get("MYNA_HW_GAIN", "0.0"))
# 2026-11-25 CJK rescue: on a page with >= CJK_PAGE of its lines routed to C, an L line read below CJK_CONF whose router
# probability of C is >= CJK_PC is read again by C; C's reading wins when it has Han / kana / Hangul and is CJK_GAIN more
# confident (the garbage recheck needs >= 3 Latin-looking words and misses short lines)
HW_SYMKEEP = os.environ.get("MYNA_HW_SYMKEEP", "1") == "1"   # 11-28 night: H may not change L's non-ASCII symbols
HW_LEXARB = os.environ.get("MYNA_HW_LEXARB", "1") == "1"   # 11-28 night: lexicon arbiter on H's line reading (print guard)
HW_LEXSKIP = float(os.environ.get("MYNA_HW_LEXSKIP", "0"))   # speed: > 0 skips the H re-read of an L line read at >= this
# confidence whose words (3+ letters) are all in L's lexicon
HW_TWIN_MARGIN = float(os.environ.get("MYNA_HW_TWIN_MARGIN", "5.2"))   # 2026-11-26: H lexicon margin for cursive look-alike swaps
HOMOGLYPH = os.environ.get("MYNA_HOMOGLYPH", "1") == "1"   # 2026-11-26: "2o19" -> "2019" in digit tokens on L / H lines
HW_DIAC = os.environ.get("MYNA_HW_DIAC", "1") == "1"   # 2026-11-25: H may not change L's accented letters (Romanian ţ/ş -> ț/ș, ş -> s)
# 2026-11-26 two-tier handwriting routing: a page-relative gate (hw_gate.npz, on L's pooled features + confidence stats) gives
# P(handwriting) per L line.  Tier A (P >= GATE_A, L conf < HW_CONF): the FiLM H reader in manuscript mode (style GATE_A_STYLE,
# or P when < 0).  Tier B (P < GATE_A, L conf < GATE_B_CONF): H in print mode (style GATE_B_STYLE), kept only with a GATE_B_GAIN
# confidence margin.  Other lines: no H read.
HW_GATE = os.environ.get("MYNA_HW_GATE", "0") == "1"   # 11-26: routing gate off — it missed form fill-ins (OPB hw 284 off vs 276 on)
HW_GATE_LAYOUT = os.environ.get("MYNA_HW_GATE_LAYOUT", "1") == "1"   # 11-26: the gate's page score (mean P) exposed as last_hwp
GATE_A = float(os.environ.get("MYNA_HW_GATE_A", "0.35"))
GATE_A_STYLE = float(os.environ.get("MYNA_HW_GATE_A_STYLE", "1.0"))
GATE_B_CONF = float(os.environ.get("MYNA_HW_GATE_B_CONF", "0.72"))
GATE_B_STYLE = float(os.environ.get("MYNA_HW_GATE_B_STYLE", "0.0"))
GATE_B_GAIN = float(os.environ.get("MYNA_HW_GATE_B_GAIN", "0.03"))
HW_SPLICE = os.environ.get("MYNA_HW_SPLICE", "0") == "1"   # word-span splicing of the L and H readings (else whole line)
HW_SPAN_GAIN = float(os.environ.get("MYNA_HW_SPAN_GAIN", str(HW_GAIN)))   # the margin an H span needs over L's span
CJK_RESCUE = os.environ.get("MYNA_CJK_RESCUE", "1") == "1"
CJK_CONF = float(os.environ.get("MYNA_CJK_CONF", "0.95"))
CJK_PAGE = float(os.environ.get("MYNA_CJK_PAGE", "0.15"))
CJK_PC = float(os.environ.get("MYNA_CJK_PC", "0"))   # 12-05: was 0.01 (captions like "图1-45 安装 apache" routed L at q_C 0.003 never reached C)
CJK_GAIN = float(os.environ.get("MYNA_CJK_GAIN", "0.0"))
# 2026-12-02 W rescue (the CJK rescue for W pages): on a page with >= W_PAGE of its lines routed to W, an L line read below
# W_CONF whose router probability of W is >= W_PC is read again by W (then by its expert, like every W line); W's reading
# wins when it has letters of the W scripts and is W_GAIN more confident.  Short headings on W pages ("ሮሜ 8") were read
# by L as Latin garbage ("(2d% 8"): the garbage recheck needs >= 3 words and misses them.
W_RESCUE = os.environ.get("MYNA_W_RESCUE", "1") == "1"
W_CONF = float(os.environ.get("MYNA_W_CONF", "0.95"))
W_PAGE = float(os.environ.get("MYNA_W_PAGE", "0.3"))
W_PC = float(os.environ.get("MYNA_W_PC", "0.01"))
W_GAIN = float(os.environ.get("MYNA_W_GAIN", "0.0"))
EXPERT_SLACK = float(os.environ.get("MYNA_EXPERT_SLACK", "1.0"))
SCRIPTFIX = os.environ.get("MYNA_SCRIPTFIX", "1") == "1"   # Final-11: on by default   # 2026-11-23: per-word Latin / Cyrillic / Greek consistency (scriptfix.py)   # an expert's reading is kept unless this much less confident
VAR_MIN, VAR_RATIO = 5, 4.0   # page variant prior: Simplified-only forms needed, and their ratio to Traditional-only
TALL_PAGE = float(os.environ.get("MYNA_TALL_PAGE", "0.3"))   # taller strips only on pages with >= this share of lines routed to W
TALL_KEYS = set(os.environ.get("MYNA_TALL_KEYS", "W_wsea,W_winb").split(","))   # experts that read the taller strips (pipeline TALL_MUL)
WPAD = float(os.environ.get("MYNA_WPAD", "0.4"))   # 12-21 night: > 0 = W experts read a strip padded WPAD x H beyond each end (crop.PadHi)
WPAD_KEYS = set(os.environ.get("MYNA_WPAD_KEYS", "W_wina,W_winb,W_woth,W_wsea").split(","))
WPAD_PAGE = float(os.environ.get("MYNA_WPAD_PAGE", "0.3"))   # padded strips only on pages with >= this share of lines routed to W (as TALL_PAGE)
EXPERT_MIN = 4        # a line's own script decides its expert when it has this many letters of an expert's scripts
EXPERT_AFTER_CJK = os.environ.get("MYNA_EXPERT_AFTER_CJK", "1") == "1"   # 12-15 24a: experts run after the CJK rescue (rescued Korean lines reach C_k)
KO_MIN1 = os.environ.get("MYNA_KO_MIN1", "1") == "1"   # 12-15 24a: on a Korean-majority page a C line with >= 1 Hangul letter goes to C_k

# script-family experts: group -> {tag: codepoint ranges}.  Models rec[_topk]_<G>_<tag>.onnx + meta_<G>_<tag>.json, read lines
# the group model read as one of the tag's scripts (each expert spends its <1M params on a few scripts)
EXPERTS = {
    "W": {"wsea": [(0x0E00, 0x0EFF), (0x1780, 0x17FF), (0x19E0, 0x19FF), (0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F)],
          "wina": [(0x0900, 0x0B7F), (0xA8E0, 0xA8FF)],
          "winb": [(0x0B80, 0x0DFF)],
          "woth": [(0x0590, 0x05FF), (0xFB1D, 0xFB4F), (0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF),
                   (0xFE70, 0xFEFF), (0x1200, 0x139F), (0x2D80, 0x2DDF), (0xAB00, 0xAB2F), (0x0530, 0x058F), (0x10A0, 0x10FF),
                   (0x2D00, 0x2D2F), (0x1C90, 0x1CBF)]},
    "C": {"k": [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xD7B0, 0xD7FF)],
          "h": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x20000, 0x2FA1F)]},
}
# a line with any of these characters never goes to that expert (kana: a Japanese line is not the Han expert's)
EXPERT_EXCLUDE = {"h": [(0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)]}

# 12-22 (myna105): convert(..., script=) hints.  A hint fixes the reader group of every OCR line (no rescue moves a line
# to another group) and, for the W experts, the expert; Cyrillic / Greek / non-Latin hints also keep the Latin-only
# handwriting reader off.  None / "auto" = the router decides, exactly as without hints.
_W_TAGS = ("wina", "winb", "woth", "wsea")
SCRIPT_HINTS = {
    "latin": ("L", None), "cyrillic": ("L", None), "greek": ("L", None),
    "cjk": ("C", None), "chinese": ("C", None), "japanese": ("C", None), "korean": ("C", "k"),
    "w": ("W", None), "wina": ("W", "wina"), "winb": ("W", "winb"), "woth": ("W", "woth"), "wsea": ("W", "wsea"),
    **{k: ("W", "wina") for k in ("devanagari", "bengali", "gurmukhi", "gujarati", "oriya", "odia")},
    **{k: ("W", "winb") for k in ("tamil", "telugu", "kannada", "malayalam", "sinhala")},
    **{k: ("W", "woth") for k in ("arabic", "hebrew", "armenian", "georgian", "ethiopic", "amharic")},
    **{k: ("W", "wsea") for k in ("khmer", "lao", "thai", "myanmar", "burmese")},
}
TEXT_TYPES = ("auto", "printed", "handwritten")


def _expert_of(text: str, table: dict) -> tuple[str | None, int]:
    """The expert tag whose scripts hold most of the text's letters, and that count."""
    n = {}
    for ch in text:
        o = ord(ch)
        for tag, rs in table.items():
            if any(a <= o <= b for a, b in rs):
                n[tag] = n.get(tag, 0) + 1
                break
    if not n:
        return None, 0
    tag = max(n, key=n.get)
    return tag, n[tag]


def has_routing(models: str) -> bool:
    m = Path(models)
    has = lambda g: (m / f"rec_{g}.onnx").exists() or (m / f"rec_topk_{g}.onnx").exists()   # slim folders: top-k only
    w_ok = has("W") or (m / "router6.onnx").exists()   # 2026-11-24 router6: W-script lines go straight to their expert
    return all((m / f).exists() for f in ("router.onnx", "meta_C.json", "meta_W.json")) and has("C") and w_ok


class RoutedRecognizer:
    def __init__(self, models: str, threads: int = 1):
        m = Path(models)
        self.main = Recognizer(str(m / "rec.onnx"), str(m / "meta.json"), threads)
        self.recs = {"L": self.main,
                     "C": Recognizer(str(m / "rec_C.onnx"), str(m / "meta_C.json"), threads),
                     "W": Recognizer(str(m / "rec_W.onnx"), str(m / "meta_W.json"), threads)}
        lex_ok = lambda n: (m / f"{n}.txt").exists() or any(m.glob(f"{n}*.marisa"))   # the text list or its prebuilt tries
        if os.environ.get("MYNA_LEX", "1") != "0" and (m / "rec_topk.onnx").exists() and lex_ok("lexicon_L"):
            self.main.enable_lexicon(str(m / "rec_topk.onnx"), str(m / "lexicon_L.txt"), threads)
        if (L2_CONF > 0 or L2_AFTER > 0) and (m / "rec_topk_L2.onnx").exists():   # 12-22 night: the 48-row L re-reads the lines the 32-row L is unsure of
            self.recs["L2"] = Recognizer(str(m / "rec_topk_L2.onnx"), str(m / "meta_L2.json"), threads)
            if self.main.lex is not None:
                self.recs["L2"].sess_topk = session(str(m / "rec_topk_L2.onnx"), threads); self.recs["L2"].lex = self.main.lex   # the L lexicon, shared
        self.r6 = None
        if (m / "router6.onnx").exists() and os.environ.get("MYNA_ROUTER6", "1") != "0":
            self.r6 = session(str(m / "router6.onnx"), threads)
        self._p6 = None
        self.hint = None   # 12-22: per-call {'script': ..., 'text_type': ...} set by Converter.convert
        lexw = os.environ.get("MYNA_LEXW", "1") != "0" and lex_ok("lexicon_W")
        if lexw and (m / "rec_topk_W.onnx").exists() and self.r6 is None:
            self.recs["W"].enable_lexicon(str(m / "rec_topk_W.onnx"), str(m / "lexicon_W.txt"), threads, "w")
        if os.environ.get("MYNA_CHARLM", "1") != "0" and (m / "rec_topk_C.onnx").exists() and (m / "charlm_C.npz").exists():
            self.recs["C"].enable_charlm(str(m / "rec_topk_C.onnx"), str(m / "charlm_C.npz"), threads)
        self.experts = {}   # group -> {tag: key in self.recs}
        for g, table in EXPERTS.items():
            if os.environ.get("MYNA_EXPERTS", "1") == "0":
                break
            for tag in table:
                if (m / f"meta_{g}_{tag}.json").exists() and ((m / f"rec_{g}_{tag}.onnx").exists() or (m / f"rec_topk_{g}_{tag}.onnx").exists()):
                    r = Recognizer(str(m / f"rec_{g}_{tag}.onnx"), str(m / f"meta_{g}_{tag}.json"), threads)
                    tk = m / f"rec_topk_{g}_{tag}.onnx"
                    if g == "W" and (self.recs["W"].lex is not None or (self.r6 is not None and lexw)) and tk.exists():
                        r.enable_lexicon(str(tk), str(m / "lexicon_W.txt"), threads, "w")
                    if g == "C" and self.recs["C"].clm is not None and tk.exists():
                        r.enable_charlm(str(tk), str(m / "charlm_C.npz"), threads)
                    self.recs[f"{g}_{tag}"] = r
                    self.experts.setdefault(g, {})[tag] = f"{g}_{tag}"
        if ((m / "rec_H.onnx").exists() or (m / "rec_topk_H.onnx").exists()) and os.environ.get("MYNA_HREC", "1") != "0":
            self.recs["H"] = Recognizer(str(m / "rec_H.onnx"), str(m / "meta_H.json"), threads)
            if (os.environ.get("MYNA_HW_LEX", "1") != "0" and (m / "rec_topk_H.onnx").exists() and self.main.lex is not None):
                self.recs["H"].enable_lexicon(str(m / "rec_topk_H.onnx"), str(m / "lexicon_L.txt"), threads)
                self.recs["H"].lex.twin_margin = HW_TWIN_MARGIN
            self.hwg = None
            if HWGATE2 and (m / "hwgate.onnx").exists():   # 12-20 plan 1C: print-vs-handwriting micro-gate
                import json as _json
                self.hwg = session(str(m / "hwgate.onnx"), threads)
                self.hwg_tau = float(_json.load(open(m / "meta_hwgate.json"))["tau"])
            self.gate = None
            if (HW_GATE or HW_GATE_LAYOUT) and (m / "hw_gate.npz").exists():
                z = np.load(m / "hw_gate.npz")
                self.gate = {k: z[k].astype(np.float32) for k in z.files}
                self.main.want_pooled = True
        if ((m / "rec_Clay.onnx").exists() or (m / "rec_topk_Clay.onnx").exists()) and os.environ.get("MYNA_CLAY", "1") != "0":
            # 12-20 diagnostic: a second C model whose readings only the LAYOUT passes see (pipeline swaps them back)
            self.recs["Clay"] = Recognizer(str(m / "rec_Clay.onnx"), str(m / "meta_Clay.json"), threads)
            if os.environ.get("MYNA_CHARLM", "1") != "0" and (m / "rec_topk_Clay.onnx").exists() and (m / "charlm_C.npz").exists():
                self.recs["Clay"].enable_charlm(str(m / "rec_topk_Clay.onnx"), str(m / "charlm_C.npz"), threads)
        for g, r in self.recs.items():   # every group model cuts lines the same way
            if (r.h_scale, r.dy) != (self.main.h_scale, self.main.dy):
                raise ValueError(f"group {g} model's line geometry (h_scale, dy) = {(r.h_scale, r.dy)} differs from "
                                 f"the L model's {(self.main.h_scale, self.main.dy)}")
        # a group model trained on taller crops (meta rec_height, e.g. W at 48 rows) reads the pipeline's hi crops
        self.heights = {g: r.rec_height for g, r in self.recs.items()}
        hs = {h for h in self.heights.values() if h != 32}
        if len(hs) > 1:
            raise ValueError(f"group models use more than one crop height besides 32: {self.heights}")
        self.hi = hs.pop() if hs else 0
        self.router = session(str(m / "router.onnx"), threads)
        # 12-22 route_v2 (rv2.py): page-level line model; the pipeline sets rv2_in = (boxes, (W, H)) before each call
        self.rv2 = None
        if (m / "route_v2.onnx").exists() and os.environ.get("MYNA_RV2", "1") != "0":
            from .rv2 import RouteV2
            self.rv2 = RouteV2(str(m / "route_v2.onnx"), threads)
        self.rv2_in = None
        self._rv2p = None
        self.variant = None   # Traditional / Japanese-only form -> Simplified (variant_map.json, wip/variant/build_map.py)
        if (m / "variant_map.json").exists() and os.environ.get("MYNA_VARIANT", "1") != "0":
            import json
            vm = json.load(open(m / "variant_map.json", encoding="utf-8"))
            self.variant = {**vm["to_sc"], **vm["jp_to_sc"]}
            self.var_sc, self.var_tc = set(vm["sc_only"]), set(vm["tc_only"]) | set(vm["jp_to_sc"])
        self.tall = None   # per call: taller strips for the TALL_KEYS experts (set by the pipeline)
        self.wpad = None   # per call: (normal, tall) padded strips for the WPAD_KEYS experts (set by the pipeline)
        self.stats = {"lines": 0, "second": 0, "garb": 0, "expert": 0, "variant": 0, "hw": 0, "hw_read": 0, "cjk": 0, "cjk_read": 0, "hw_splice": 0, **{g: 0 for g in GROUPS}}

    def line_geometry(self, centre, H):
        return self.main.line_geometry(centre, H)

    def probs(self, crops: list[np.ndarray]) -> np.ndarray:
        if self._rv2p is not None and RV2_GROUP:   # 12-22: route_v2's group head replaces router + router6
            g6 = self._rv2p["group"].astype(np.float32)
            p3 = np.stack([g6[:, 0], g6[:, 1], g6[:, 2:].sum(1)], 1)
            self._p6 = np.concatenate([p3[:, :2], g6[:, 2:]], 1)
            self._p3 = p3
            return p3
        if self.r6 is not None:   # router6 only chooses the expert of a W line; the L / C / W decision stays the old router's
            self._p6 = self._probs(crops, self.r6)
            self._p3 = self._probs(crops, self.router)
            return self._p3
        return self._probs(crops, self.router)

    def _probs(self, crops, sess) -> np.ndarray:
        """12-02: with RWIN > 1, a line wider than 1.5 RW is also judged on its middle RW columns (and one wider than
        2.5 RW on its last RW): the line's probabilities are the mean over its windows (a line that starts with a Latin
        name in a Gurmukhi / Myanmar text went to L on its first window alone)."""
        if RWIN <= 1:
            return self._probs1(crops, sess)
        wins, own = [], []
        for k, c in enumerate(crops):
            w = c.shape[1]; wins.append(c[:, :RW]); own.append(k)
            if w > 1.5 * RW:
                m = w // 2; wins.append(c[:, max(0, m - RW // 2): m - RW // 2 + RW]); own.append(k)
            if w > 2.5 * RW and RWIN >= 3:
                wins.append(c[:, w - RW:]); own.append(k)
        if len(wins) == len(crops):
            return self._probs1(crops, sess)
        pw = self._probs1(wins, sess); own = np.array(own)
        out = np.zeros((len(crops), pw.shape[1]), np.float32); np.add.at(out, own, pw)
        return out / np.bincount(own, minlength=len(crops))[:, None]

    def _probs1(self, crops, sess) -> np.ndarray:
        n_out = None
        if ISOLATE:   # line-isolated padding (recognize.ISOLATE): a line's probabilities do not depend on its batch-mates
            res = np.zeros((len(crops), sess.get_outputs()[0].shape[-1] if isinstance(sess.get_outputs()[0].shape[-1], int) else 3), np.float32)
            for ids, W in isolated_batches([min(c.shape[1], RW) for c in crops], ISOLATE, ROUTER_BATCH, 1 << 62):
                x = np.zeros((len(ids), 1, 32, W), np.float32)
                for j, k in enumerate(ids):
                    c = crops[k][:, :RW]
                    x[j, 0, :, :c.shape[1]] = c
                lg = sess.run(None, {"x": x, "widths": np.array([min(crops[k].shape[1], RW) for k in ids],
                                                                         np.int64)})[0]
                e = np.exp(lg - lg.max(1, keepdims=True))
                res[ids] = e / e.sum(1, keepdims=True)
            return res
        out = []
        for i in range(0, len(crops), ROUTER_BATCH):
            part = [c[:, :RW] for c in crops[i:i + ROUTER_BATCH]]
            W = max(8, int(np.ceil(max(c.shape[1] for c in part) / 8) * 8))
            x = np.zeros((len(part), 1, 32, W), np.float32)
            for j, c in enumerate(part):
                x[j, 0, :, :c.shape[1]] = c
            lg = sess.run(None, {"x": x, "widths": np.array([c.shape[1] for c in part], np.int64)})[0]
            e = np.exp(lg - lg.max(1, keepdims=True))
            out.append(e / e.sum(1, keepdims=True))
        return np.concatenate(out) if out else np.zeros((0, 3), np.float32)

    def route(self, crops: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-> per line: group index, runner-up group index (-1 when sure), the best group other than L."""
        p = np.clip(self.probs(crops), 1e-6, 1.0)
        w = np.array([min(c.shape[1], RW) for c in crops], np.float64)
        page = np.clip((p * w[:, None]).sum(0) / max(w.sum(), 1.0), 1e-6, 1.0)
        s = np.log(p) + PAGE * np.log(page)[None]
        q = np.exp(s - s.max(1, keepdims=True)); q = q / q.sum(1, keepdims=True)
        order = np.argsort(-q, 1)
        top, second = order[:, 0], order[:, 1]
        other = np.where(order[:, 1] == 0, order[:, 2], order[:, 1])
        sure = q[np.arange(len(q)), top] >= SURE
        self._q = q
        if LINE2ND:   # the line's own evidence disagrees with the page-weighted choice: read its own group too
            own = np.argmax(p, 1)
            dis = own != top
            second = np.where(dis, own, second)
            sure = sure & ~dis
        h = self.hint or {}
        if h.get("script") in SCRIPT_HINTS:   # 12-22: script hint: every line to that group, no runner-up
            gi = GROUPS.index(SCRIPT_HINTS[h["script"]][0])
            return np.full_like(top, gi), np.full_like(top, -1), other
        return top, np.where(sure, -1, second), other

    def _read(self, g, idx, crops, hi):
        """Lines idx read by group g's model -> (text, conf, xs in crop columns) per line.  With router6 the W group
        has no model of its own: each line is read by the expert router6 picks (W_wina / W_winb / W_woth / W_wsea)."""
        wt = SCRIPT_HINTS.get((self.hint or {}).get("script"), (None, None))[1]
        if wt is not None and g in self.experts and wt in self.experts[g] and not (g == "W" and self.r6 is not None):
            return self._read(self.experts[g][wt], idx, crops, hi)   # 12-22: hinted expert (Korean, or W without router6)
        if g == "W" and self.r6 is not None and self._p6 is not None:
            tags = ("wina", "winb", "woth", "wsea")
            ex = np.argmax(self._p6[np.asarray(idx, int), 2:], 1)
            wt = SCRIPT_HINTS.get((self.hint or {}).get("script"), (None, None))[1]
            if wt is not None:   # 12-22: hinted W expert
                ex = np.full(len(idx), tags.index(wt))
            out = [None] * len(idx)
            for e in range(4):
                sel = np.flatnonzero(ex == e)
                if len(sel) and tags[e] in self.experts.get("W", {}):
                    for j, r in zip(sel, self._read(self.experts["W"][tags[e]], np.asarray(idx)[sel], crops, hi)):
                        out[j] = r
            # a fallback W read (W is not the line's own group: an unsure L / C line's runner-up, or a garbage recheck): router6's
            # expert split means little there, so every other expert reads it too and the most confident reading is kept
            p3 = getattr(self, "_p3", None)
            if p3 is not None:
                # fallback W reads (W is not the line's own group): every expert reads the line, but a reading counts only
                # with >= FB_NATIVE letters of that expert's own scripts, and it must beat the line's own group reading by a
                # margin (applied as a confidence penalty, compared in __call__); on pages with almost no confident W lines
                # (< FB_PAGE_W of the page) the margin is FB_MARGIN_HI.  The best passing reading is returned, else none wins.
                wtop = getattr(self, "_wtop", set()) if R6FIX else set()
                weak = [j for j in range(len(idx)) if out[j] is not None and p3[int(idx[j]), 2] < 0.5 and int(idx[j]) not in wtop]
                if weak:
                    page_w = float(np.mean(p3[:, 2] >= 0.9)) if len(p3) else 0.0
                    margin = FB_MARGIN if page_w >= FB_PAGE_W else FB_MARGIN_HI
                    cands = {j: [] for j in weak}
                    for j in weak:
                        cands[j].append((ex[j], out[j]))
                    table0 = EXPERTS["W"]
                    def _native_ok(e, r):
                        return bool(r and r[0]) and sum(any(a <= ord(ch) <= b for a, b in table0[tags[e]]) for ch in r[0]) >= FB_NATIVE
                    # 2026-11-26 lazy fallback: the first expert's reading, if native and confident, settles the line
                    lazy_done = {j for j in weak if FB_LAZY and _native_ok(ex[j], out[j]) and out[j][1] >= FB_LAZY}
                    for e in range(4):
                        sel = [j for j in weak if ex[j] != e and j not in lazy_done and self._p6[int(idx[j]), 2 + e] >= FB_P6MIN]
                        if sel and tags[e] in self.experts.get("W", {}):
                            for j, r in zip(sel, self._read(self.experts["W"][tags[e]], np.asarray(idx)[sel], crops, hi)):
                                cands[j].append((e, r))
                            self.stats["second"] += len(sel)
                    table = EXPERTS["W"]
                    for j in weak:
                        ok = [(e, r) for e, r in cands[j] if r and r[0] and
                              sum(any(a <= ord(ch) <= b for a, b in table[tags[e]]) for ch in r[0]) >= FB_NATIVE]
                        if ok:
                            e, r = max(ok, key=lambda er: er[1][1])
                            out[j] = (r[0], r[1] - margin, r[2])
                        else:
                            out[j] = (out[j][0], 0.0, out[j][2])
            # unsure between experts (the top one holds < R6_SURE of the W mass): also read by the runner-up expert, keep the
            # more confident reading
            pw = self._p6[np.asarray(idx, int), 2:]
            pw = pw / np.maximum(pw.sum(1, keepdims=True), 1e-9)
            order = np.argsort(-pw, 1)
            unsure = np.flatnonzero(pw[np.arange(len(idx)), order[:, 0]] < R6_SURE)
            if p3 is not None:   # fallback lines were settled by the gated pass above
                wtop = getattr(self, "_wtop", set()) if R6FIX else set()
                unsure = np.array([j for j in unsure if p3[int(idx[j]), 2] >= 0.5 or int(idx[j]) in wtop], int)
            for e in range(4):
                sel = [j for j in unsure if order[j, 1] == e and out[j] is not None]
                if sel and tags[e] in self.experts.get("W", {}):
                    for j, r in zip(sel, self._read(self.experts["W"][tags[e]], np.asarray(idx)[sel], crops, hi)):
                        if r[0] and r[1] > out[j][1]:
                            out[j] = r
                    self.stats["second"] += len(sel)
            missing = [j for j in range(len(idx)) if out[j] is None]
            if missing:   # an expert not in the folder: the first available one
                key = next(iter(self.experts["W"].values()))
                for j, r in zip(missing, self._read(key, np.asarray(idx)[missing], crops, hi)):
                    out[j] = r
            return out
        sh = getattr(self.recs.get(g), "x_shift", (0.0, 0.0)) if g in self.recs else (0.0, 0.0)
        if sh != (0.0, 0.0) and os.environ.get("MYNA_XSHIFT", "1") != "0":
            res = self._read0(g, idx, crops, hi)
            out = []
            for k, (t, c, xs) in zip(idx, res):
                wk = float(crops[k].shape[1])
                out.append((t, c, [min(max(x + (sh[0] if j == 0 else sh[1]), 0.0), wk) for j, x in enumerate(xs)]))
            return out
        return self._read0(g, idx, crops, hi)

    def _read0(self, g, idx, crops, hi):
        if self.heights[g] == 32:
            return self.recs[g]([crops[k] for k in idx])
        if getattr(self.recs[g], "narrow", False):   # same columns as the 32-row crop: positions need no mapping
            h = self.heights[g]
            return self.recs[g]([hi[k].narrow(crops[k].shape[1]) if hi is not None and hasattr(hi[k], "narrow") else
                                 cv2.resize(hi[k] if hi is not None else crops[k], (crops[k].shape[1], h), interpolation=cv2.INTER_LINEAR) for k in idx])
        if hi is None:   # callers without hi crops (orientation checks): the crop scaled up
            h = self.heights[g]
            hi = {k: cv2.resize(crops[k], (max(8, round(crops[k].shape[1] * h / 32)), h), interpolation=cv2.INTER_LINEAR) for k in idx}
        wp = getattr(self, "wpad", None) if (g in WPAD_KEYS and getattr(self, "_wpad_ok", True)) else None
        if wp is not None:   # 12-21 night: padded strips, positions mapped exactly to the crop's columns
            tall = g in TALL_KEYS and getattr(self, "_tall_ok", True)
            pk = {k: (wp[1][k] if tall else wp[0][k]) for k in idx}
            out = []
            for k, (t, c, xs) in zip(idx, self.recs[g]([pk[k].get() for k in idx])):
                out.append((t, c, pk[k].map(xs, crops[k].shape[1])))
            return out
        src = self.tall if (g in TALL_KEYS and getattr(self, "tall", None) is not None and getattr(self, "_tall_ok", True)) else hi
        hk = {k: (src[k].get() if hasattr(src[k], "get") else src[k]) for k in idx}   # crop.LazyHi / TallHi: cut on first use
        out = []
        for k, (t, c, xs) in zip(idx, self.recs[g]([hk[k] for k in idx])):
            f = crops[k].shape[1] / max(hk[k].shape[1], 1)   # hi crop columns -> crop columns
            out.append((t, c, [x * f for x in xs]))
        return out

    def __call__(self, crops: list[np.ndarray], hi: list | None = None) -> list[tuple[str, float, list[float]]]:
        """crops: 32-row line crops; hi: the same lines cut at self.hi rows (crop.crop_line_geo_hi), when a group model
        reads taller crops."""
        if not crops:
            return []
        rin, self.rv2_in = self.rv2_in, None
        self._rv2p = rin if rin is not None and len(rin["hw"]) == len(crops) else None   # set by pipeline.ocr_segments
        self.last_rv2 = self._rv2p; self._l2k = set(); self._agree = set()
        hs0 = (self.hint or {}).get("script")
        if self.main.lex is not None:   # 12-22: per call; None (no hint) leaves the lexicon exactly as before
            self.main.lex.only_script = hs0 if hs0 in ("latin", "cyrillic", "greek") else None
        top, second, other = self.route(crops)
        self._wtop = set(np.flatnonzero(top == 2).tolist())
        self._tall_ok = TALL_PAGE <= 0 or (len(top) > 0 and float(np.mean(top == 2)) >= TALL_PAGE)   # a W-script page
        self._wpad_ok = WPAD_PAGE <= 0 or (len(top) > 0 and float(np.mean(top == 2)) >= WPAD_PAGE)   # 12-21 night: same page test for WPAD
        out: list = [None] * len(crops)
        src: list = [None] * len(crops)
        self._lcs = {}
        self._lfeat = {}
        self.last_alt = {}
        self.last_hwp = None
        for gi, g in enumerate(GROUPS):
            idx = np.flatnonzero(top == gi)
            if len(idx):
                for k, r in zip(idx, self._read(g, idx, crops, hi)):
                    out[k] = r; src[k] = g
                if g == "L" and L2_CONF > 0 and "L2" in self.recs:
                    lc = dict(zip(idx.tolist(), getattr(self.recs["L"], "last_cs", None) or [None] * len(idx)))
                    k2 = [int(k) for k in idx if out[k][1] < L2_CONF]; self._l2k = set(k2)
                    if k2:
                        r2 = self._read("L2", np.array(k2), crops, hi); c2 = getattr(self.recs["L2"], "last_cs", None) or [None] * len(k2)
                        for k, r, cs in zip(k2, r2, c2):
                            if r[1] > out[k][1] - L2_MARGIN:
                                out[k] = r; lc[k] = cs
                    self.recs["L"].last_cs = [lc[int(k)] for k in idx]
                    self.stats["l2"] = self.stats.get("l2", 0) + len(k2)
                if g == "L":
                    self._lcs = dict(zip(idx.tolist(), getattr(self.recs["L"], "last_cs", None) or [None] * len(idx)))
                    lp, ls = getattr(self.main, "last_pooled", None), getattr(self.main, "last_stats", None)
                    self._lfeat = ({int(k): (p, st) for k, p, st in zip(idx, lp, ls) if p is not None}
                                   if lp is not None and ls is not None else {})
            self.stats[g] += len(idx)
        for gi, g in enumerate(GROUPS):   # unsure lines: the runner-up group's reading, if more confident
            idx = np.flatnonzero(second == gi)
            if len(idx):
                for k, r in zip(idx, self._read(g, idx, crops, hi)):
                    if r[1] > out[k][1]:
                        out[k] = r; src[k] = g
            self.stats["second"] += len(idx)
        hs = (self.hint or {}).get("script")
        hinted = hs in SCRIPT_HINTS   # 12-22: a script hint keeps every line in its group: no group-moving rescue
        if self.main.lex is not None and not hinted:
            self._recheck_garbage(out, top, other, crops, hi, src)
        if W_RESCUE and not hinted:
            self._w_rescue(out, src, top, crops, hi)
        if self.experts and not (hinted and SCRIPT_HINTS[hs][1] is not None):   # a hinted expert is already the reader
            self._experts(out, src, crops, hi)
        self._last_cjk = []
        if CJK_RESCUE and not hinted:
            self._cjk_rescue(out, src, top, crops, hi)
        if self.experts and EXPERT_AFTER_CJK and self._last_cjk:
            # 12-15 24a v3: lines the CJK rescue just moved to C get their expert too, only on a Korean page
            self._experts(out, src, crops, hi, only=set(self._last_cjk), need_ko=True)
        if "H" in self.recs:
            self._hand(out, src, crops, hi)
        if L2_AFTER > 0 and "L2" in self.recs and (self.hint or {}).get("text_type") != "handwritten":
            self._third_reader(out, src, crops, hi)
        if self.variant is not None:
            self._variants(out, src)
        if HOMOGLYPH:
            for k in range(len(out)):
                if src[k] in ("L", "H") and out[k] is not None and out[k][0]:
                    t2 = _homoglyph(out[k][0])
                    if t2 != out[k][0]:
                        out[k] = (t2, out[k][1], out[k][2]); self.stats["homoglyph"] = self.stats.get("homoglyph", 0) + 1
        if SCRIPTFIX:
            from .scriptfix import fix_line, fix_page_cedilla
            ks = [k for k in range(len(out)) if src[k] in ("L", "H") and out[k] is not None and out[k][0]]
            fixed = fix_page_cedilla([fix_line(out[k][0]) for k in ks])
            for k, t2 in zip(ks, fixed):
                if t2 != out[k][0]:
                    out[k] = (t2, out[k][1], out[k][2])
        if hs in ("cyrillic", "greek"):   # 12-22: script hint: Latin look-alike letters in L lines become the hinted script
            for k in range(len(out)):
                if src[k] == "L" and out[k] is not None and out[k][0]:
                    t2 = _to_script(out[k][0], hs)
                    if t2 != out[k][0]:
                        out[k] = (t2, out[k][1], out[k][2]); self.stats["hint_script"] = self.stats.get("hint_script", 0) + 1
        self.last_clay = {}
        if "Clay" in self.recs:
            ks = [k for k in range(len(out)) if src[k] == "C" and out[k] is not None and out[k][0]]
            if ks:
                tmp = [None] * len(out)
                for k, r in zip(ks, self._read("Clay", np.array(ks), crops, hi)):
                    tmp[k] = r
                if self.variant is not None:
                    self._variants(tmp, src)
                self.last_clay = {k: tmp[k] for k in ks}
        if SCRIPTGATE:
            self._script_gate(out, src, crops, hi)
        self.stats["lines"] += len(crops)
        self.last_src = list(src)
        return out

    def _script_gate(self, out, src, crops, hi):
        """12-20 plan 1A: a W / C reading in a script family that is (nearly) absent from the rest of the page keeps its
        reading only with a strict margin: line confidence >= the expert's real-line 5th percentile AND stroke-width
        regularity (CV <= the expert's real-line 95th percentile); otherwise the line is read by L instead.  Page support
        = confidence-weighted letter share of the family on the page's OTHER lines, with a Dirichlet floor."""
        fams = [None] * len(out); let = [0] * len(out); cnt = {}
        for k, o in enumerate(out):
            if o is None or not o[0]:
                continue
            c = {}
            for ch in o[0]:
                f = _sg_family(ch)
                if f:
                    c[f] = c.get(f, 0) + 1
            if c:
                f = max(c, key=c.get); fams[k] = f; let[k] = c[f] * (2 if f == "CJK" else 1)   # a Han character ~ half a word: 4+ Han characters exempt
                if float(o[1]) < _SG_THR.get(_SG_EXPERT.get(f), _SG_THR["ALL"])[0] and f not in _SG_LATIN:
                    continue   # support comes only from confident readings (junk lines must not vouch for each other)
                for g, v in c.items():
                    cnt[g] = cnt.get(g, 0.0) + v * float(o[1])
        tot = sum(cnt.values())
        redo = []
        for k, f in enumerate(fams):
            if f is None or f in _SG_LATIN or src[k] not in ("W", "C") or let[k] >= SG_MINLET:
                continue   # a real line of a page's only Arabic / Chinese tagline is long; junk read in pictures is 1-6 letters
            own = (sum(1.0 for ch in out[k][0] if _sg_family(ch) == f) * float(out[k][1])
                   if float(out[k][1]) >= _SG_THR.get(_SG_EXPERT.get(f), _SG_THR["ALL"])[0] else 0.0)
            share = (cnt.get(f, 0.0) - own + SG_ALPHA) / max(tot - own + SG_ALPHA * len(cnt or {0: 0}), 1e-6)
            if share >= SG_SHARE:
                continue
            ex = _SG_EXPERT.get(f)
            cmin, cvmax = _SG_THR.get(ex, _SG_THR["ALL"])
            crop = hi[k] if hi is not None and k < len(hi) and hi[k] is not None else crops[k]
            if hasattr(crop, "get"):
                crop = crop.get()
            if float(out[k][1]) >= cmin and _stroke_cv(crop) <= cvmax:
                continue
            redo.append(k)
        if redo:
            for k, r in zip(redo, self._read("L", np.array(redo), crops, hi)):
                out[k] = r; src[k] = "L"
            self.stats["scriptgate"] = self.stats.get("scriptgate", 0) + len(redo)

    def _w_rescue(self, out, src, top, crops, hi):
        """Low-confidence L lines on a mostly-W page, with some router probability of W: read again by W."""
        if len(top) == 0 or float(np.mean(top == 2)) < W_PAGE:
            return
        q = self._q
        ks = [k for k in range(len(out)) if src[k] == "L" and out[k] is not None and out[k][1] < W_CONF and q[k, 2] >= W_PC]
        if not ks:
            return
        wl = lambda t: any(ch.isalpha() and 0x0530 <= ord(ch) < 0x2000 for ch in t)   # Armenian .. Ethiopic / Georgian / SEA blocks
        for k, r in zip(ks, self._read("W", np.array(ks), crops, hi)):
            if r[0] and wl(r[0]) and r[1] >= out[k][1] + W_GAIN:
                out[k] = r; src[k] = "W"; self.stats["w_rescue"] = self.stats.get("w_rescue", 0) + 1
        self.stats["w_rescue_read"] = self.stats.get("w_rescue_read", 0) + len(ks)

    def _cjk_rescue(self, out, src, top, crops, hi):
        """Low-confidence L lines on a mostly-CJK page, with some router probability of C: read again by C."""
        if len(top) == 0 or float(np.mean(top == 1)) < CJK_PAGE:
            return
        q = self._q
        ks = [k for k in range(len(out)) if src[k] == "L" and out[k] is not None and out[k][1] < CJK_CONF and q[k, 1] >= CJK_PC]
        if not ks:
            return
        cjk = lambda t: any(0x3040 <= ord(ch) <= 0x30FF or 0x3400 <= ord(ch) <= 0x9FFF or 0xAC00 <= ord(ch) <= 0xD7AF for ch in t)
        for k, r in zip(ks, self._read("C", np.array(ks), crops, hi)):
            if r[0] and cjk(r[0]) and r[1] >= out[k][1] + CJK_GAIN:
                out[k] = r; src[k] = "C"; self.stats["cjk"] += 1
                self._last_cjk.append(k)
        self.stats["cjk_read"] += len(ks)

    def _gate_p(self):
        """P(handwriting) per L-read line of the page (dict k -> P), page-relative: [f, page mean, f - page mean]."""
        g = self.gate
        ks = sorted(self._lfeat)
        if not ks:
            return {}
        F = np.array([np.concatenate([self._lfeat[k][0], self._lfeat[k][1]]) for k in ks], np.float32)
        F = (F - g["mu"]) / g["sd"]
        m = np.broadcast_to(F.mean(0, keepdims=True), F.shape)
        x = np.concatenate([F, m, F - m], 1)
        h = x @ g["0_weight"].T + g["0_bias"]
        h = h / (1.0 + np.exp(-h))
        z = (h @ g["2_weight"].T + g["2_bias"])[:, 0]
        return dict(zip(ks, (1.0 / (1.0 + np.exp(-z))).tolist()))

    def _odd_word(self, text):
        """The line holds a lower-case word of 3+ letters that is not in the lexicon."""
        return self.main.lex is not None and any(len(w) >= 3 and w.islower() and w not in self.main.lex.set for w in _words(text))

    def _third_reader(self, out, src, crops, hi):
        """12-23: a Latin line that neither the 32-row L nor H reads with confidence is read again from its 48-row crop;
        the more confident reading stands."""
        ks = [k for k in range(len(out)) if out[k] is not None and src[k] in ("L", "H") and out[k][0].strip() and not (k in self._agree and out[k][1] >= L2_AGREE)
              and (out[k][1] < L2_AFTER or (out[k][1] < L2_OOV and self._odd_word(out[k][0])))]
        if not ks:
            return
        for k, r in zip(ks, self._read("L2", np.array(ks), crops, hi)):
            c = r[1]
            if L2_OMIT:   # a line's confidence is a mean over what was read: leaving a word out must not raise it
                n0, n1 = (sum(not ch.isspace() for ch in t) for t in (out[k][0], r[0]))
                c *= min(1.0, n1 / max(n0, 1))
            if c > out[k][1] - L2_MARGIN and r[0].strip():
                old = out[k]; self.last_alt.setdefault(k, old); src[k] = "L"
                out[k] = (r[0], 0.5 * (r[1] + old[1]), *r[2:]) if L2_BLEND and r[0] != old[0] else r
        self.stats["l2"] = self.stats.get("l2", 0) + len(ks)

    def _hand(self, out, src, crops, hi):
        """Low-confidence L lines read again by the handwriting reader; its reading wins when more confident."""
        h = self.hint or {}
        tt = h.get("text_type") or "auto"
        if tt == "printed" or h.get("script") not in (None, "auto", "latin"):   # 12-22: H reads Latin handwriting only
            return
        if tt == "handwritten":   # 12-22: the caller says handwriting: H reads the lines and its reading is kept
            # every line with script="latin"; with auto, every line except those read as CJK / W-script text (H is Latin
            # only) - an L reading that is short, empty or looks Cyrillic is no reason to skip a handwritten line
            ks = [k for k in range(len(out)) if out[k] is not None and (h.get("script") == "latin" or src[k] == "L"
                  or not _non_latin_text(out[k][0]))]
            if ks:
                for k, r in zip(ks, self._read("H", np.array(ks), crops, hi)):
                    if r[0].strip():
                        self.last_alt[k] = out[k]; out[k] = r; src[k] = "H"; self.stats["hw"] += 1
                self.stats["hw_read"] += len(ks)
            return
        hw_conf = HW_CONF
        if HWPAGE:   # 12-20: a printed page (>= 80 % of its L lines at conf >= .95; handwriting: median L conf .845) needs H only below .97
            lc = [out[k][1] for k in range(len(out)) if src[k] == "L" and out[k] is not None]
            if lc and sum(c >= HWPAGE_PRINT for c in lc) >= 0.8 * len(lc):
                hw_conf = HWPAGE_CONF
        ks = [k for k in range(len(out)) if src[k] == "L" and out[k] is not None and out[k][1] < hw_conf
              and sum(ch.isalnum() for ch in out[k][0]) >= 2 and not ((HWPAGE or HW_CYRGREK) and _cyr_grek(out[k][0]))]
        if L2_HSKIP > 0 and self._l2k:
            ks = [k for k in ks if not (k in self._l2k and out[k][1] >= L2_HSKIP)]
        if RV2_HW > 0 and self._rv2p is not None:   # 12-22: only lines route_v2 calls handwritten go to H
            ph = self._rv2p["hw"]
            self.stats["rv2_hw_in"] = self.stats.get("rv2_hw_in", 0) + len(ks)
            ks = [k for k in ks if ph[k] >= RV2_HW or out[k][1] < RV2_HW_LOW]   # a mangled print line keeps its second reader
            self.stats["rv2_hw_pass"] = self.stats.get("rv2_hw_pass", 0) + len(ks)
        if HWGATE2 and getattr(self, "hwg", None) is not None and ks:   # 12-20 plan 1C: only lines the gate calls handwritten
            from .hwgate import batch_input, windows
            wins, own = [], []
            for j, k in enumerate(ks):
                for w in windows(crops[k]):
                    wins.append(w); own.append(j)
            x, wd, f = batch_input(wins)
            pw = 1.0 / (1.0 + np.exp(-self.hwg.run(None, {"x": x, "widths": wd, "feats": f})[0]))
            pr = np.zeros(len(ks), np.float32); np.maximum.at(pr, np.array(own), pw.astype(np.float32))   # max over windows
            n_l = sum(1 for g in src if g == "L")
            hw_page = float(pr.mean()) >= 0.5 and len(ks) >= 0.5 * max(n_l, 1)   # 12-20 review: the page, not 3 logo lines
            tau = self.hwg_tau * (0.5 if hw_page else 1.0)   # a handwritten page: its lines need less
            self.stats["hwg_in"] = self.stats.get("hwg_in", 0) + len(ks)
            ks = [k for k, q in zip(ks, pr.tolist()) if q >= tau]
            self.stats["hwg_pass"] = self.stats.get("hwg_pass", 0) + len(ks)
            if not ks:
                return
        gain = {}
        P = self._gate_p() if getattr(self, "gate", None) is not None else {}
        self.last_hwp = float(np.mean(list(P.values()))) if P else None
        if HW_GATE and getattr(self, "gate", None) is not None:   # two-tier routing (module HW_GATE)
            sty = {}
            for k in ks:
                p = P.get(k, 0.0)
                if p >= GATE_A:
                    sty[k] = p if GATE_A_STYLE < 0 else GATE_A_STYLE
                    self.stats["hw_tierA"] = self.stats.get("hw_tierA", 0) + 1
                elif out[k][1] < GATE_B_CONF:
                    sty[k] = GATE_B_STYLE; gain[k] = GATE_B_GAIN
                    self.stats["hw_tierB"] = self.stats.get("hw_tierB", 0) + 1
            ks = [k for k in ks if k in sty]
        else:
            sty = None
        if HW_LEXSKIP and self.main.lex is not None:
            vocab = self.main.lex.set
            def clean(t):
                ws = [w for w in _words(t) if len(w) >= 3]
                return bool(ws) and all(w.lower() in vocab for w in ws)
            ks = [k for k in ks if not (out[k][1] >= HW_LEXSKIP and clean(out[k][0]))]
        if not ks:
            return
        if sty is not None:
            self.recs["H"].next_style = [sty[k] for k in ks]
        rH = self._read("H", np.array(ks), crops, hi)
        before = {k: out[k] for k in ks}
        self._agree = {k for k, r in zip(ks, rH) if r[0] == out[k][0]}
        hcs = getattr(self.recs["H"], "last_cs", None) or [None] * len(ks)
        acc = lambda t: sorted(c for c in t if c.isalpha() and not c.isascii())
        for k, r, ch in zip(ks, rH, hcs):
            if HW_DIAC and acc(out[k][0]) and acc(r[0]) != acc(out[k][0]):
                continue
            if HW_SPLICE and ch is not None and self._lcs.get(k) is not None:
                sp = _splice(out[k], self._lcs[k], r, ch, HW_SPAN_GAIN)
                if sp is not None:
                    if sp[0] != out[k][0]:
                        self.stats["hw_splice"] += 1
                        out[k] = sp[:3]
                        if sp[3]:
                            src[k] = "H"
                    continue
            if r[1] > out[k][1] + gain.get(k, HW_GAIN):
                if HW_LEXARB and self.main.lex is not None and _lex_harm(out[k][0], r[0], self.main.lex.set) > 0:
                    self.stats["hw_lexarb"] = self.stats.get("hw_lexarb", 0) + 1
                    continue
                out[k] = r; src[k] = "H"; self.stats["hw"] += 1
        self.stats["hw_read"] += len(ks)
        for k in ks:
            if out[k] is not before[k]:
                self.last_alt[k] = before[k]

    def _variants(self, out, src):
        """Page-level Simplified / Traditional / Japanese prior: on a page whose CJK lines are clearly Simplified
        (Simplified-only forms >= VAR_RATIO x Traditional-only, >= VAR_MIN of them, kana < 5 %), Traditional-only and
        Japanese-only forms in its C lines are misreads of their Simplified twins (増 -> 增, 測 -> 测) and are mapped."""
        ks = [k for k in range(len(out)) if src[k] in ("C", "C_k") and out[k] is not None and out[k][0]]
        if not ks:
            return
        txt = "".join(out[k][0] for k in ks)
        sc = sum(c in self.var_sc for c in txt); tc = sum(c in self.var_tc for c in txt)
        kana = sum(0x3040 <= ord(c) <= 0x30FF for c in txt); n = sum(0x3400 <= ord(c) <= 0x9FFF for c in txt)
        if sc < VAR_MIN or sc < VAR_RATIO * tc or kana >= 0.05 * max(n, 1):
            return
        for k in ks:
            t, c, xs = out[k]
            t2 = "".join(self.variant.get(ch, ch) for ch in t)
            if t2 != t:
                out[k] = (t2, c, xs); self.stats["variant"] += sum(a != b for a, b in zip(t, t2))

    def _experts(self, out, src, crops, hi, only=None, need_ko=False):
        """Lines a group model read as scripts one of its experts covers: read again by that expert (module EXPERTS).
        A line with few letters of any expert's scripts takes the page's majority expert for its group."""
        for g, tags in self.experts.items():
            if g == "W" and self.r6 is not None:
                continue
            table = {t: EXPERTS[g][t] for t in tags}
            mine = [k for k in range(len(out)) if src[k] == g and out[k] is not None]
            if not mine or (only is not None and not any(k in only for k in mine)):
                continue
            per = {k: _expert_of(out[k][0] or "", table) for k in mine}
            tot = {}
            for t, n in per.values():
                if t:
                    tot[t] = tot.get(t, 0) + n
            page = max(tot, key=tot.get) if tot else None
            # 12-15 24a fix: a "Korean page" counts every line's letters, not only the C group's (an English page with a few
            # garbage C lines holding a Hangul letter is not Korean): >= 20 Hangul letters and >= 30 % of the page's letters
            ko_page = False
            if (KO_MIN1 or need_ko) and g == "C" and "k" in table:   # 12-16: need_ko pass must compute ko_page even with MYNA_KO_MIN1=0
                allt = "".join((r[0] or "") for r in out if r is not None)
                n_ko = sum(1 for ch in allt if any(a_ <= ord(ch) <= b_ for a_, b_ in EXPERTS["C"]["k"]))
                ko_page = n_ko >= 20 and n_ko >= 0.3 * max(1, sum(ch.isalpha() for ch in allt))
            if need_ko and not ko_page:
                continue
            want = {}
            for k in (mine if only is None else [k for k in mine if k in only]):
                t, n = per[k]
                if n < EXPERT_MIN:
                    # few letters of any expert's scripts: the page's expert only for a line with no letters at all
                    # (numbers, punctuation); a line of other letters (Han on a Korean page) stays with the group model
                    t = page if t is None and not any(ch.isalpha() for ch in (out[k][0] or "")) else (
                        t if n >= 2 or (ko_page and t == "k" and n >= 1) else None)
                if t:
                    want.setdefault(t, []).append(k)
            for t in list(want):
                ex = EXPERT_EXCLUDE.get(t)
                if ex:
                    want[t] = [k for k in want[t] if not any(a <= ord(ch) <= b for ch in (out[k][0] or "") for a, b in ex)]
            for t, ks in want.items():
                if not ks:
                    continue
                key = tags[t]
                for k, r in zip(ks, self._read(key, np.array(ks), crops, hi)):
                    if r[0] and r[1] >= out[k][1] - EXPERT_SLACK:
                        out[k] = r
                        self.stats["expert"] += 1

    def _recheck_garbage(self, out, top, other, crops, hi, src=None):
        """L lines read as mostly out-of-vocabulary words: also read by their best other group (see the module doc)."""
        vocab = self.main.lex.set
        cand = []
        for k in np.flatnonzero(top == 0):
            t, c, _ = out[k]
            ws = [w for w in _words(t or "") if len(w) >= 3]
            if len(ws) >= 3 and c < GARB_CONF and sum(w.lower() not in vocab for w in ws) / len(ws) >= GARB:
                cand.append(k)
        if not cand:
            return
        cand = np.array(cand)
        for gi, g in ((2, "W"), (1, "C")):
            sel = cand[other[cand] == gi]
            if not len(sel):
                continue
            for k, r in zip(sel, self._read(g, sel, crops, hi)):
                if r[0] and r[1] >= out[k][1] + GARB_GAIN and any(ch.isalpha() and ord(ch) >= 0x0530 for ch in r[0]):
                    out[k] = r
                    if src is not None:
                        src[k] = g
                    self.stats["garb"] += 1


def _words_x(text, xs, cs):
    """Words of a reading with their x span and per-character confidences: [(word, x0, x1, [conf])]."""
    out, cur = [], []
    for ch, x, c in zip(text, xs, cs):
        if ch == " ":
            if cur:
                out.append(cur); cur = []
            continue
        cur.append((ch, x, c))
    if cur:
        out.append(cur)
    return [("".join(t[0] for t in w), min(t[1] for t in w), max(t[1] for t in w), [t[2] for t in w]) for w in out]


def _splice(rl, cl, rh, ch, gain):
    """2026-11-25 span splicing: the two readers read the same crop, so their character x positions are comparable.
    Words whose x spans overlap (padded by half a character width) form one span; each span takes the reader whose
    characters there are more confident (H needs `gain` more).  -> (text, conf, xs, mostly_H) or None (no alignment)."""
    (tl, _, xl), (th, _, xh) = rl, rh
    if len(tl) != len(cl) or len(th) != len(ch) or len(xl) != len(tl) or len(xh) != len(th):
        return None
    wl, wh = _words_x(tl, xl, cl), _words_x(th, xh, ch)
    if not wl or not wh:
        return None
    allx = sorted(xl + xh)
    pad = 0.5 * float(_fmedian(np.diff(allx))) if len(allx) > 2 else 2.0
    items = [("L", w) for w in wl] + [("H", w) for w in wh]
    items.sort(key=lambda it: it[1][1])
    spans, end = [], -1e9
    for it in items:   # sweep: overlapping x spans join one span
        if spans and it[1][1] - pad <= end:
            spans[-1].append(it); end = max(end, it[1][2] + pad)
        else:
            spans.append([it]); end = it[1][2] + pad
    words, confs, xs, nh, nall = [], [], [], 0, 0
    for sp in spans:
        L = [w for s_, w in sp if s_ == "L"]; H = [w for s_, w in sp if s_ == "H"]
        cL = float(np.mean([c for w in L for c in w[3]])) if L else -1.0
        cH = float(np.mean([c for w in H for c in w[3]])) if H else -1.0
        pick = H if (H and (not L or cH > cL + gain)) else L
        if not pick:
            continue
        n = sum(len(w[0]) for w in pick); nall += n
        if pick is H:
            nh += n
        for w in pick:
            words.append(w[0]); confs.extend(w[3]); xs.append(w)
    if not words:
        return None
    text = " ".join(words)
    cx = []
    for w in xs:   # per character x: spread each word's characters over its span
        k = len(w[0])
        cx.extend([w[1] + (w[2] - w[1]) * (i / max(k - 1, 1)) for i in range(k)])
        cx.append(w[2])   # the space after the word
    return text, float(np.mean(confs)), cx[:len(text)], nh * 2 > nall


_HG = {"o": "0", "O": "0", "l": "1", "I": "1"}


def _homoglyph(text):
    """2026-11-26: in a token of digits with one o / O / l / I flanked by digits on both sides (>= 4 characters, >= 3 digits),
    the letter is the digit ("2o19" -> "2019"); same-length mapping, so character positions stay aligned.  CO2, H2O, 2nd,
    30oC are left alone (the letter is not between two digits, or the token has letters beyond one look-alike)."""
    import re
    def fix(m):
        tok = m.group(0)
        core = tok.strip(".,;:()[]")
        if len(core) < 4 or not re.fullmatch(r"[0-9oOlI]+", core) or sum(c.isdigit() for c in core) < 3:
            return tok
        hg = [i for i, c in enumerate(core) if c in _HG]
        if len(hg) != 1:
            return tok
        i = hg[0]
        if not (0 < i < len(core) - 1 and core[i - 1].isdigit() and core[i + 1].isdigit()):
            return tok
        return tok.replace(core, core[:i] + _HG[core[i]] + core[i + 1:], 1)
    return re.sub(r"\S+", fix, text)


_NUMTOK = __import__("re").compile(r"^[0-9][0-9.,:/%+\-]*$")


_BULLETS = set("●•○◦▪▫■□◆◇►▸‣⁃∙★☆➢➤✓✔")


def _lex_harm(lt: str, ht: str, vocab) -> int:
    """11-28 night: harmful minus helpful word changes when H's reading replaces L's (words aligned by difflib).
    Harmful: an L word in the lexicon (3+ letters) becomes a non-word, or an L number token gains letters (92835 -> S2835,
    10mm -> 1Omm).  Helpful: an L non-word becomes a lexicon word.  > 0: keep L's reading (H trained on manuscripts
    misreads print with high confidence: Style -> Styte, (c) -> O)."""
    import difflib
    lw, hw = lt.split(), ht.split()
    def inlex(w):   # every hyphen / slash part of 3+ letters in the lexicon (forty-two, and/or)
        ps = ["".join(ch for ch in q if ch.isalpha()) for q in __import__("re").split(r"[-/‐–]", w)]
        ps = [q for q in ps if q]
        return bool(ps) and sum(len(q) for q in ps) >= 3 and all(len(q) < 3 or q.lower() in vocab for q in ps)
    alpha3 = lambda w: sum(ch.isalpha() for ch in w) >= 3
    harm = help_ = 0
    # 11-29: CJK / full-width punctuation and bullet shapes are not guarded (on ODB en_ch_mixed pages the guard kept L's
    # ，。● where H differed and cost text_ed_mixed 0.4120 -> 0.4262 through layout flips); (c) (R) ° ± § · – still are
    sym = lambda t: sorted(c for c in t if not c.isascii() and not c.isalnum() and not c.isspace() and c not in "’‘“”′″"
                           and not ("\u3000" <= c <= "\u303f" or "\uff00" <= c <= "\uffef") and c not in _BULLETS)
    if HW_SYMKEEP and sym(lt) and sym(lt) != sym(ht):   # (c) (R) · – § ° ± kept as L read them (H: (c) -> O, · dropped)
        return 1
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, lw, hw, autojunk=False).get_opcodes():
        if op != "replace":
            continue
        for a, b in zip(lw[i1:i2], hw[j1:j2]):
            if _NUMTOK.match(a.strip("()[],.;:")) and any(ch.isalpha() for ch in b):
                harm += 1
            elif len(a) == len(b) and any(x.isdigit() and y.isalpha() for x, y in zip(a, b)):
                harm += 1
            elif "?" in b and "?" not in a:
                harm += 1
            elif inlex(a) and alpha3(b) and not inlex(b):
                harm += 1
            elif inlex(b) and alpha3(a) and not inlex(a):
                help_ += 1
    return harm - help_


# 12-20 plan 1A (SCRIPTGATE): thresholds calibrated on REAL validation lines with the shipped readers (scratchpad
# p1a/calib.py; 5th percentile line confidence, 95th percentile stroke-width CV), not on benchmark pages
SCRIPTGATE = os.environ.get("MYNA_SCRIPTGATE", "1") == "1"
HWGATE2 = os.environ.get("MYNA_HWGATE2", "0") == "1"   # 12-20 plan 1C (needs hwgate.onnx + meta_hwgate.json in the models)
SG_SHARE = float(os.environ.get("MYNA_SG_SHARE", "0.03"))   # family share of the page's other letters below this = absent
SG_ALPHA = 0.1                                              # Dirichlet floor (letters)
SG_MINLET = int(os.environ.get("MYNA_SG_MINLET", "8"))      # lines with this many letters of their script are never gated
_SG_THR = {"W_wina": (0.839, 0.387), "W_winb": (0.843, 0.398), "W_woth": (0.840, 0.361), "W_wsea": (0.751, 0.367),
           "C": (0.747, 0.386), "ALL": (0.821, 0.369)}
_SG_EXPERT = {**{f: "W_wina" for f in ("DEVANAGARI", "BENGALI", "GUJARATI", "ORIYA", "GURMUKHI")},
              **{f: "W_winb" for f in ("TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "SINHALA")},
              **{f: "W_woth" for f in ("ARABIC", "HEBREW", "ETHIOPIC", "ARMENIAN", "GEORGIAN")},
              **{f: "W_wsea" for f in ("THAI", "LAO", "KHMER", "MYANMAR")}, "CJK": "C"}
_SG_LATIN = ("LATIN", "GREEK", "CYRILLIC")


def _sg_family(ch):
    if not ch.isalpha():
        return None
    import unicodedata
    try:
        f = unicodedata.name(ch).split()[0]
    except ValueError:
        return None
    return "CJK" if f in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL") else f


def _stroke_cv(a) -> float:
    """Stroke-width coefficient of variation of a line crop (ink high), resized to 48 rows (as calibrated)."""
    import cv2
    a = np.asarray(a, np.float32)
    if a.ndim != 2 or a.size == 0:
        return 0.0
    if a.max() > 1.5:
        a = a / 255.0
    h, w = a.shape
    if h != 48:
        a = cv2.resize(np.clip(a, 0, 1), (max(1, round(w * 48 / h)), 48), interpolation=cv2.INTER_LINEAR)
    b = (a > 0.5).astype(np.uint8)
    if int(b.sum()) < 20:
        return 9.0   # (almost) no ink: irregular by definition
    dt = cv2.distanceTransform(b, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ridge = (b > 0) & (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8)))
    sw = 2 * dt[ridge]
    return float(sw.std() / max(sw.mean(), 1e-6))


HWPAGE = os.environ.get("MYNA_HWPAGE", "1") == "1"   # 12-20: page-level H trigger + Cyrillic / Greek lines never sent to H
HW_CYRGREK = os.environ.get("MYNA_HW_CYRGREK", "1") == "1"   # 12-21 night: Cyrillic / Greek lines never sent to H, without HWPAGE's page trigger
HWPAGE_CONF = float(os.environ.get("MYNA_HWPAGE_CONF", "0.97"))
HWPAGE_PRINT = float(os.environ.get("MYNA_HWPAGE_PRINT", "0.95"))   # line conf that counts as printed for the page test


_LOOK = {"cyrillic": dict(zip("ABCEHKMOPTXYaceopxy", "АВСЕНКМОРТХУасеорху")),
         "greek": dict(zip("ABEHIKMNOPTXYZov", "ΑΒΕΗΙΚΜΝΟΡΤΧΥΖον"))}


def _to_script(t: str, script: str) -> str:
    """12-22 (convert(script="cyrillic" / "greek")): in each word that has a letter of the script, or whose letters are all
    Latin look-alikes in a line that is mostly that script, the Latin look-alikes become the script's letters
    ("ООO" -> "ООО", "P" -> "Р" in a Cyrillic line).  Same length, so character positions stay aligned.  A word with
    any other Latin letter (a brand, a code) is kept."""
    import re
    look = _LOOK[script]
    lo, hi = (0x400, 0x52F) if script == "cyrillic" else (0x370, 0x3FF)
    let = [c for c in t if c.isalpha()]
    mostly = sum(lo <= ord(c) <= hi for c in let) >= 0.5 * max(len(let), 1)

    def fix(m):
        w = m.group(0)
        lat = [c for c in w if c.isascii() and c.isalpha()]
        if not lat or any(c not in look for c in lat) or any(c.isdigit() for c in w):   # codes (A2A, 1.0L) stay Latin
            return w
        if any(lo <= ord(c) <= hi for c in w) or mostly:
            return "".join(look.get(c, c) for c in w)
        return w
    return re.sub(r"\w+", fix, t)


def _non_latin_text(t: str) -> bool:
    """12-22: a reading with letters of a CJK / Hangul / W-expert script (H cannot read it)."""
    return any(any(a <= ord(ch) <= b for g in EXPERTS.values() for rs in g.values() for a, b in rs) or 0x3040 <= ord(ch) <= 0x30FF
               for ch in t if ch.isalpha())


def _cyr_grek(t: str) -> bool:
    """>= half of the line's letters Cyrillic / Greek (H was trained on Latin handwriting)."""
    import unicodedata
    let = [ch for ch in t if ch.isalpha()]
    if not let:
        return False
    n = sum(1 for ch in let if unicodedata.name(ch, "").startswith(("CYRILLIC", "GREEK")))
    return n >= 0.5 * len(let)
