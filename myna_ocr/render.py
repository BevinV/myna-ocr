"""HTML for a page: its blocks in reading order.

  heading           <h2>
  text, caption, footnote, page_furniture, form, code   <p> (code in <pre>)
  list              consecutive list blocks -> one <ul>, each block an <li>
  equation          <p> with the text as it was read (LaTeX when the math reader gives it)
  table             the block's own table HTML
  figure            the text found inside it, as a <p> (a reader sees it in the image)

A block's text joins its segments line by line.  At a line break: a hyphen the text layer marks as a
line-break hyphen is dropped; another hyphen after a letter, before a lowercase letter, is kept (text
layer: a real hyphen, the lines join without a space) or dropped (OCR, which cannot tell).
"""
from __future__ import annotations

import html as _h
import re as _re

from .document import Page

import os as _os
CROSS_BLOCK = _os.environ.get("MYNA_CROSS_BLOCK", "1") == "1"   # 12-04: rejoin words hyphenated across text blocks
_LIG_EXPAND = {0xFB00: "ff", 0xFB01: "fi", 0xFB02: "fl", 0xFB03: "ffi", 0xFB04: "ffl", 0xFB05: "ft", 0xFB06: "st"}
VOCAB = None   # 12-04: the L lexicon's lowercase word set (set by pipeline.Converter) for hyphen decisions at line breaks
_LAST = _re.compile(r"([^\W\d_]*)[-\u00ad]$")
_FIRST = _re.compile(r"([^\W\d_]+)")


def hyphen_join(a: str, b: str):
    """12-04: a line (or block / cell line) `a` ends with a hyphen and `b` follows.  'keep' -> a real hyphen (join, hyphen
    kept, no space); 'drop' -> a word broken at the line end (join without the hyphen); None -> no evidence either way.
    A single letter, digits or an acronym before the hyphen, or an upper-case continuation, is a compound (N-fertilization,
    4-N, TREC-8, Stroh- / Heu-); else the lexicon decides: the joined word known -> drop, both halves known -> keep."""
    if HYPH2:   # 12-20 PB2: 1991-|0111, 4-11-|2025, defesa-civil-|contabiliza: identifiers, dates, compound chains, URLs
        tok = a.rstrip("-\u00ad").rsplit(None, 1)[-1] if a.rstrip("-\u00ad").split() else ""
        if (a.rstrip("-\u00ad")[-1:].isdigit() or b[:1].isdigit()
                or ("-" in tok and len(tok) >= 3) or "/" in tok or "www." in tok.lower()):
            return "keep"
    ma, mb = _LAST.search(a), _FIRST.match(b)
    if not ma or not mb:
        return None
    x, y = ma.group(1), mb.group(1)
    if not x or len(x) == 1 or (len(x) > 1 and x.isupper()) or y[:1].isupper():
        return "keep"
    if VOCAB:
        if (x + y).lower() in VOCAB:
            return "drop"
        if x.lower() in VOCAB and y.lower() in VOCAB:
            return "weak"   # both halves are words: NOT used to keep a hyphen (multilingual lexicon: mis-sier, vera-ment)
    return None


HYPH2 = _os.environ.get("MYNA_HYPH2", "1") == "1"   # 12-20 PB2: keep line-break hyphens at digits / in compound chains / URLs
FIGALT = _os.environ.get("MYNA_FIGALT", "0") == "1"   # 12-20 PB2: a text block lying inside a figure box (chart ticks, legends, photo
# lettering) is the picture's content: written as <img alt="..."> (PB2 reads alt text as free unless it repeats page text)


def _in_figure(page: Page) -> set:
    """Indices of non-table blocks with >= 70 % of their area inside a figure block's box."""
    figs = [bl.box for bl in page.blocks if bl.label == "figure"]
    out = set()
    if not figs:
        return out
    for k, bl in enumerate(page.blocks):
        if bl.label in ("figure", "table") or not bl.segs:
            continue
        b = bl.box; a = float(b[2] - b[0]) * float(b[3] - b[1])
        if a <= 0:
            continue
        for g in figs:
            ix = max(0.0, min(float(b[2]), float(g[2])) - max(float(b[0]), float(g[0])))
            iy = max(0.0, min(float(b[3]), float(g[3])) - max(float(b[1]), float(g[1])))
            if ix * iy >= 0.7 * a:
                out.add(k)
                break
    return out
TXTFIX = _os.environ.get("MYNA_TXTFIX", "1") == "1"   # 12-17: digit-hyphen compounds + URLs at line breaks; junk Han runs
_URL_TAIL = __import__("re").compile(r"(?:https?://|www\.)\S*$")
_URL_CONT = __import__("re").compile(r"^[A-Za-z0-9/._%~#?=&+-]+(?:\s|$)")
_JUNK_HAN = __import__("re").compile("(?:[\u3400-\u9FFF](?:[ \u3000]*)){8,}")


def _junk_han(m):
    t = m.group(0)
    han = [c for c in t if "\u3400" <= c <= "\u9FFF"]
    top = max(han.count(c) for c in set(han))
    return "" if top >= 0.5 * len(han) else t   # 8+ Han characters, one of them half or more: a texture read as Han


def block_text(page: Page, ids: list[int]) -> str:
    """The text of segments `ids` of `page`, joined line by line (see the module docstring)."""
    out = ""
    prev_line = None
    for i in ids:
        s = page.segs[i]
        t = s.text.strip()
        if not t:
            continue
        if not out:
            out = t
        elif s.line != prev_line and out.endswith("\u00ad"):
            # a line-break hyphen the text layer marked (pdfium marks real compound hyphens too: N-fertilization)
            out = (out[:-1] + "-" + t) if hyphen_join(out, t) == "keep" else (out[:-1] + t)
        elif TXTFIX and s.line != prev_line and _URL_TAIL.search(out) and not out.endswith((".", ",", ";", ")")) and _URL_CONT.match(t):
            out += t   # a URL broken at the line end continues on the next line: no space
        elif s.line != prev_line and out.endswith("-") and len(out) > 1 and (out[-2].isalpha() or (TXTFIX and out[-2].isdigit())) and (t[:1].islower() or (TXTFIX and out[-2].isdigit() and t[:1].isalnum())):
            # a hyphen at a line end: kept from the text layer (a real hyphen), dropped from OCR -- unless the lexicon /
            # compound evidence says otherwise (12-04)
            d = hyphen_join(out, t)
            if s.source == "text":   # a visible hyphen in a text layer: kept unless the joined word is known
                keep = d != "drop"
            else:                     # OCR: a line-end hyphen is a syllable break unless there is compound evidence
                keep = d == "keep"
            out = (out + t) if keep else (out[:-1] + t)
        else:
            out += " " + t
        prev_line = s.line
    return out.replace("\u00ad", "-")


CROSS_URL = _os.environ.get("MYNA_CROSS_URL", "1") == "1"   # an address or a number range cut by a block break goes on in the next block


def _runs_on(page: Page, i: int, j: int, a: str, b: str):
    """Block i ends inside an address ('https://site.org/wp-', or the next line starts with '/', '-', '_') or a number range
    ('1993-' | '1994'), and block j is the line right below it: the characters of b that belong to a, else 0."""
    first = b.split(None, 1)[0]
    if _URL_TAIL.search(a) and _URL_CONT.match(b):
        if not (a[-1] in "-/_=&?%" or first[0] in "/-_=&?%"):
            return 0
    elif not (len(a) > 2 and a[-1] in "-\u2013" and a[-2].isdigit() and first[0].isdigit()):
        return 0
    p, q = page.segs[page.blocks[i].segs[-1]], page.segs[page.blocks[j].segs[0]]
    h = max(float(p.box[3] - p.box[1]), 1.0)
    below = -0.3 * h <= float(q.box[1] - p.box[3]) <= 1.2 * h and float(q.box[0]) < float(p.box[2]) and float(q.box[2]) > float(p.box[0])
    return len(first) if below else 0


def _cross_block(page: Page) -> dict:
    """12-04: a paragraph broken across blocks (a column / page-region break) with a hyphenated word at the break
    ('certifi-' | 'cates ...'): the word is rejoined in the first block.  -> {block index: text} overrides."""
    texts = {}
    order = [k for k, bl in enumerate(page.blocks) if bl.label == "text" or (CROSS_URL and bl.label in ("list", "heading") and bl.segs)]
    for i, j in zip(order, order[1:]):
        if j != i + 1:
            continue
        a = texts.get(i, block_text(page, page.blocks[i].segs)); b = texts.get(j, block_text(page, page.blocks[j].segs))
        if CROSS_URL and a and b:
            n = _runs_on(page, i, j, a, b)
            if n:
                texts[i], texts[j] = a + b[:n], b[n:].lstrip()
                continue
        if page.blocks[i].label != "text" or page.blocks[j].label != "text":
            continue
        if not a or not b or not (a.endswith("-") and len(a) > 1 and a[-2].isalpha()) or not b[:1].islower():
            continue
        m = _FIRST.match(b)
        d = hyphen_join(a, b)
        if d == "keep":
            texts[i] = a + m.group(1)
        else:
            texts[i] = a[:-1] + m.group(1)
        texts[j] = b[m.end():].lstrip()
    return texts


HEAD_LEVELS = _os.environ.get("MYNA_HEAD_LEVELS", "1") == "1"   # 12-14 #11c: h1 / h2 / h3 from heading size groups
OL_ITEMS = _os.environ.get("MYNA_OL_ITEMS", "1") == "1"         # 12-14 #11d: items with their own marker keep it
_OL_MARK = _re.compile(r"^\s*(\(?\d{1,3}[.)]|\(?[a-zA-Z][.)]|\(?(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)[.)])\s+\S", _re.I)


def _heading_levels(page: Page) -> dict:
    """{block index: level}: headings in >= 2 size groups (sizes within 8 % are one group) get 1, 2, 3 by group,
    largest first; with one group they all stay level 2 (the old output)."""
    hs = {}
    for k, bl in enumerate(page.blocks):
        if bl.label == "heading" and bl.segs:
            sz = sorted(float(page.segs[i].size) for i in bl.segs if page.segs[i].size)
            if sz:
                hs[k] = sz[len(sz) // 2]
    if len(hs) < 2:
        return {}
    groups = []
    for v in sorted(set(hs.values()), reverse=True):
        if groups and v >= 0.92 * groups[-1][-1]:
            groups[-1].append(v)
        else:
            groups.append([v])
    if len(groups) < 2:
        return {}
    rank = {v: min(g, 2) for g, grp in enumerate(groups) for v in grp}
    return {k: 1 + rank[v] for k, v in hs.items()}


CJK_JOIN = __import__("os").environ.get("MYNA_CJK_JOIN", "1") == "1"
_CJK_SP = __import__("re").compile("(?<=[\u3040-\u30FF\u3400-\u9FFF\uF900-\uFAFF])[ \u3000]+(?=[\u3040-\u30FF\u3400-\u9FFF\uF900-\uFAFF])")


def page_html(page: Page) -> str:
    """The page's blocks as HTML, one element per line."""
    parts: list[str] = []
    in_list = False
    over = _cross_block(page) if CROSS_BLOCK else {}
    lv = _heading_levels(page) if HEAD_LEVELS else {}
    infig = _in_figure(page) if FIGALT else set()
    for k, bl in enumerate(page.blocks):
        if k in infig:
            t = block_text(page, bl.segs)
            if t:
                if in_list:
                    parts.append("</ul>")
                    in_list = False
                parts.append(f'<img alt="{_h.escape(t, quote=True)}">')
            continue
        if bl.label == "list" and k in over and not over[k]:
            continue
        if bl.label == "list" and OL_ITEMS and _OL_MARK.match(over[k] if k in over else block_text(page, bl.segs)):
            if in_list:
                parts.append("</ul>")
                in_list = False
            parts.append(f"<p>{_h.escape(over[k] if k in over else block_text(page, bl.segs))}</p>")   # "1. ..." / "a) ...": its own marker
            continue
        if bl.label == "list":
            if not in_list:
                parts.append("<ul>")
                in_list = True
            parts.append(f"<li>{_h.escape(over[k] if k in over else block_text(page, bl.segs))}</li>")
            continue
        if in_list:
            parts.append("</ul>")
            in_list = False
        if bl.label in ("table", "code", "figure") and bl.html:   # 12-20 plan 1D: a code block's <pre> keeps its indentation; 12-21: a chart figure's data table
            parts.append(bl.html)
            continue
        if bl.label == "page_furniture" and bl.html == "":   # 12-20 plan 1D: margin line numbers (layout only)
            continue
        t = over[k] if k in over else block_text(page, bl.segs)
        if not t:
            continue
        if bl.label == "heading":
            n = lv.get(k, 2)
            parts.append(f"<h{n}>{_h.escape(t)}</h{n}>")
        elif bl.label == "code":
            parts.append(f"<pre>{_h.escape(t)}</pre>")
        else:
            parts.append(f"<p>{_h.escape(t)}</p>")
    if in_list:
        parts.append("</ul>")
    out = "\n".join(parts).translate(_LIG_EXPAND)
    if TXTFIX:
        out = _JUNK_HAN.sub(_junk_han, out)   # 12-04: ligature code points (text-layer repair) as plain letters
    if CJK_JOIN:   # 12-17: Chinese / Japanese do not space their characters: drop spaces between two Han / kana characters
        out = _CJK_SP.sub("", out)
    return out
