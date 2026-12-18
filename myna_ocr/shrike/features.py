"""Per-word features from words + rules, and a hand-written baseline.

For each word, the rules that overlap it horizontally are split into two slots by vertical position:
  strike slot  : rule centre between 0.25 and 0.80 of the word's (loose) box height, nearest 0.52
  under slot   : rule centre between 0.75 and 1.45, nearest 0.95
Each slot gives a fixed-length feature block (zeros when empty), so a small model can learn the look-alikes.
"""
from __future__ import annotations

import bisect
import math

FEATS = ["present", "rel", "thick_rel", "cover", "len_rel", "over_left", "over_right", "line_cover", "n_words",
         "parallel", "verticals", "col_dist", "colored", "page_frac", "dash", "past_col_left", "past_col_right"]
WORD_FEATS = ["text_colored", "link", "urlish", "upper_frac", "size_rel", "n_line_words", "from_image"]
NAMES = [f"s_{f}" for f in FEATS] + [f"u_{f}" for f in FEATS] + WORD_FEATS


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def _cdist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) / 441.7


def _colored(rgb):
    return 1.0 if (max(rgb) - min(rgb)) > 60 else 0.0


def page_features(words, rules, page_wh, with_rules=False):
    W, H = page_wh
    rules = sorted(rules, key=lambda r: (r["y0"] + r["y1"]) / 2)
    keys = [(r["y0"] + r["y1"]) / 2 for r in rules]
    verts = []   # vertical-ish rules are filtered out by extract(); box detection uses parallels instead
    lines = {}
    for w in words:
        lines.setdefault(w["line"], []).append(w)
    line_ext = {k: (min(x["x0"] for x in v), max(x["x1"] for x in v), len(v)) for k, v in lines.items()}
    # column edges per group of lines that start at about the same x: the median right end of the long lines in the
    # group is that column's right edge (justified or ragged text both end near it); balloons and short lines don't count
    groups = {}
    for k, (a, b, n) in line_ext.items():
        groups.setdefault(round(a / 24), []).append((a, b, n))
    col_edge = {}
    for g, v in groups.items():
        long = sorted(b for a, b, n in v if n >= 5) or sorted(b for a, b, n in v)
        col_edge[g] = (min(a for a, b, n in v), long[len(long) // 2])
    sizes = sorted(w["size"] for w in words) or [10.0]
    med_size = sizes[len(sizes) // 2] or 10.0
    out, chosen = [], []
    for w in words:
        h = max(w["y1"] - w["y0"], 0.5)
        size = max(w["size"], 1.0)
        ww = max(w["x1"] - w["x0"], 0.5)
        lx0, lx1, nlw = line_ext[w["line"]]
        body_l, body_r = col_edge[round(lx0 / 24)]
        lo = bisect.bisect_left(keys, w["y0"] - 0.6 * h)
        hi = bisect.bisect_right(keys, w["y1"] + 0.6 * h)
        best = {"s": None, "u": None}
        for r in rules[lo:hi]:
            ov = _overlap(w["x0"], w["x1"], r["x0"], r["x1"])
            if ov < 0.3 * ww:
                continue
            rel = ((r["y0"] + r["y1"]) / 2 - w["y0"]) / h
            for slot, (a, b, target) in (("s", (0.25, 0.80, 0.52)), ("u", (0.75, 1.45, 0.95))):
                if a <= rel <= b:
                    d = abs(rel - target)
                    if best[slot] is None or d < best[slot][0]:
                        best[slot] = (d, r, rel, ov)
        vec = []
        chosen.append({k: (v[1] if v else None) for k, v in best.items()})
        for slot in ("s", "u"):
            if best[slot] is None:
                vec += [0.0] * len(FEATS)
                continue
            _, r, rel, ov = best[slot]
            rc = (r["y0"] + r["y1"]) / 2
            line_cov = _overlap(lx0, lx1, r["x0"], r["x1"]) / max(lx1 - lx0, 0.5)
            # words this rule passes through at the same height band
            nw = sum(1 for x in lines[w["line"]] if _overlap(x["x0"], x["x1"], r["x0"], r["x1"]) > 0.3 * max(x["x1"] - x["x0"], 0.5))
            # parallel rules with nearly the same horizontal extent within 3 line heights (table grids, boxes)
            j0 = bisect.bisect_left(keys, rc - 3 * h); j1 = bisect.bisect_right(keys, rc + 3 * h)
            par = sum(1 for q in rules[j0:j1] if q is not r and abs(q["x0"] - r["x0"]) < 2 and abs(q["x1"] - r["x1"]) < 2)
            vec += [1.0, rel, r["thick"] / size, ov / ww, (r["x1"] - r["x0"]) / size,
                    max(0.0, lx0 - r["x0"]) / size, max(0.0, r["x1"] - lx1) / size, line_cov, float(nw),
                    float(par), 0.0, _cdist(r["color"], w["color"]), _colored(r["color"]), (r["x1"] - r["x0"]) / W,
                    float(r.get("dash", 0)), max(0.0, body_l - r["x0"]) / size, max(0.0, r["x1"] - body_r) / size]
        t = w["text"]
        letters = [ch for ch in t if ch.isalpha()]
        vec += [_colored(w["color"]), 1.0 if w["link"] else 0.0,
                1.0 if ("://" in t or t.startswith("www.") or "@" in t) else 0.0,
                (sum(ch.isupper() for ch in letters) / len(letters)) if letters else 0.0,
                w["size"] / med_size, float(nlw), float(w.get("img", 0))]
        out.append(vec)
    return (out, chosen) if with_rules else out


def baseline(vec):
    """Hand-written rules on the feature vector -> (strike, underline) booleans."""
    f = dict(zip(NAMES, vec))
    strike = (f["s_present"] > 0 and f["s_cover"] > 0.5 and f["s_over_left"] < 1.5 and f["s_over_right"] < 1.5
              and f["s_parallel"] < 2)
    under = (f["u_present"] > 0 and f["u_cover"] > 0.5 and f["u_over_left"] < 1.5 and f["u_over_right"] < 1.5
             and f["u_parallel"] < 2 and f["link"] == 0 and f["urlish"] == 0)
    return strike, under
