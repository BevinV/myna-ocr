"""Detected spans for a PDF page, and marking them in any parser's Markdown.

    spans = shrike.detect("file.pdf")        # see detect.py
    md2 = mark_markdown(md, spans)                # ~~struck~~ (<s> inside HTML tables) and <u>underlined</u>
"""
from __future__ import annotations

import bisect
import difflib
import re

from .extract import extract
from .features import baseline, page_features


CTX = 6   # words of context kept on each side of a span, to pick the right occurrence in the Markdown


def runs(words, preds):
    """Maximal runs of consecutive marked words on one line: [(kind, [word indices])], kind "strike" or "under"."""
    out = []
    for k, kind in ((0, "strike"), (1, "under")):
        run = []
        for i, w in enumerate(words):
            on = bool(preds[i][k])
            if on and run and words[run[-1]]["line"] != w["line"]:
                out.append((kind, run)); run = []
            if on:
                run.append(i)
            elif run:
                out.append((kind, run)); run = []
        if run:
            out.append((kind, run))
    return out


def context(words, run):
    a, b = run[0], run[-1]
    left = " ".join(w["text"] for w in words[max(0, a - CTX):a])
    right = " ".join(w["text"] for w in words[b + 1:b + 1 + CTX])
    return left, right


def detect_spans(pdf_path, index=0, model=None):
    """Text-layer path only: [(kind, text, left_context, right_context)] for one page."""
    words, rules, wh = extract(pdf_path, index)
    if not words:
        return []
    X = page_features(words, rules, wh)
    preds = model.predict(X) if model is not None else [baseline(v) for v in X]
    return [(kind, " ".join(words[j]["text"] for j in run), *context(words, run)) for kind, run in runs(words, preds)]


_SEP = r"(?:\s|\*|_|~|\\|</?\w+\b[^>]{0,40}>)+"   # whitespace or inline markup between words; \b leaves one way to match a tag, so a run of empty cells cannot blow up


def _pattern(text):
    toks = [re.escape(t) for t in text.split() if t]
    if not toks:
        return None
    # words may be separated by whitespace, line breaks, hyphenation or existing inline markup
    return re.compile(r"(?<![\w~])" + _SEP.join(toks) + r"(?![\w])")


_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]{0,300})?/?>")


def _compact(s):
    """Word characters only (lower-cased), with each one's index in s; the inside of HTML tags is skipped."""
    skip = set()
    if "<" in s:
        for m in _TAG.finditer(s):
            skip.update(range(m.start(), m.end()))
    keep = [(i, ch.lower()) for i, ch in enumerate(s) if ch.isalnum() and i not in skip]
    return "".join(ch for _, ch in keep), [i for i, _ in keep]


def _wordch(ch):
    return ch.isalnum() and ord(ch) < 0x2E80


def _ctx_score(comp, a, b, left, right):
    """Length of the common suffix of comp[:a] with left plus common prefix of comp[b:] with right."""
    n = 0
    for x, y in zip(reversed(comp[max(0, a - len(left)):a]), reversed(left)):
        if x != y:
            break
        n += 1
    m = 0
    for x, y in zip(comp[b:b + len(right)], right):
        if x != y:
            break
        m += 1
    return n + m


def _find(md, text, used, left="", right="", glue=(False, False)):
    """(start, end) in md of the unmarked occurrence of text whose surroundings best match the span's context.
    Matching ignores spaces, punctuation and markup (PDF word splits, CJK spacing, hyphenation all differ between
    parsers). Spans of fewer than 4 word characters must match whole words (context only picks among them); longer
    ones may be stretched to the nearest word boundaries by at most half their length, so a few letters can never
    claim an unrelated word ("l" in "plain", "inte" in "plain text")."""
    key, _ = _compact(text)
    if not key:
        return None
    comp, idx = _compact(md)
    lk, _ = _compact(left); rk, _ = _compact(right)
    best = None
    if len(key) < 4 and not (glue[0] or glue[1]):
        pat = _pattern(text)
        tags = [t.span() for t in _TAG.finditer(md)] if "<" in md else []   # 12-22: never a match inside an HTML tag ('p' of '<p>')
        for m in (pat.finditer(md) if pat else []):
            a, b = m.span()
            if any(a < e and b > s0 for s0, e in used) or any(s0 <= a < e or s0 <= b - 1 < e for s0, e in tags):   # starts / ends inside a tag
                continue
            k = bisect.bisect_left(idx, a)
            sc = _ctx_score(comp, k, k + len(key), lk, rk) if (lk or rk) else 0
            if best is None or sc > best[0]:
                best = (sc, a, b)
        return None if best is None else (best[1], best[2])
    limit = max(2, len(key) // 2)
    start = 0
    while True:
        k = comp.find(key, start)
        if k < 0:
            break
        start = k + 1
        a0, b0 = idx[k], idx[k + len(key) - 1] + 1
        a, b = a0, b0
        while a > 0 and not glue[0] and _wordch(md[a - 1]):
            a -= 1
        while b < len(md) and not glue[1] and _wordch(md[b]):
            b += 1
        if sum(1 for ch in md[a:a0] + md[b0:b] if ch.isalnum()) > limit:
            continue
        while a > 0 and md[a - 1] in "*_":
            a -= 1
        while b < len(md) and md[b] in "*_":
            b += 1
        if any(a < e and b > s0 for s0, e in used):
            continue
        sc = _ctx_score(comp, k, k + len(key), lk, rk)
        if best is None or sc > best[0]:
            best = (sc, a, b)
    return None if best is None else (best[1], best[2])


def _find_fuzzy(md, text, used, left="", right="", min_ratio=0.8):
    """Like _find, for text read by OCR (a few wrong letters): candidate places come from exact 4-letter pieces of
    the span, and the best window with a character similarity of at least min_ratio wins (context breaks ties)."""
    key, _ = _compact(text)
    if len(key) < 8:
        return None
    comp, idx = _compact(md)
    lk, _ = _compact(left); rk, _ = _compact(right)
    starts = set()
    for off in range(0, len(key) - 3, 2):
        piece = key[off:off + 4]
        k = comp.find(piece)
        n = 0
        while k >= 0 and n < 50:
            starts.add(max(0, k - off)); n += 1
            k = comp.find(piece, k + 1)
    best = None
    for st in sorted(starts):
        for ln in {len(key) - 2, len(key), len(key) + 2}:
            win = comp[st:st + ln]
            r = difflib.SequenceMatcher(None, win, key, autojunk=False).ratio()
            if r < min_ratio or not win:
                continue
            a, b = idx[st], idx[min(st + len(win), len(idx)) - 1] + 1
            while a > 0 and _wordch(md[a - 1]):
                a -= 1
            while b < len(md) and _wordch(md[b]):
                b += 1
            if any(a < e and b > s0 for s0, e in used):
                continue
            sc = (round(r, 2), _ctx_score(comp, st, st + len(win), lk, rk))
            if best is None or sc > best[0]:
                best = (sc, a, b)
    return None if best is None else (best[1], best[2])


def _in_html_block(md, pos):
    """True when pos lies inside an HTML table (Markdown emphasis is not parsed there)."""
    o = md.rfind("<table", 0, pos)
    return o >= 0 and md.rfind("</table>", o, pos) < 0


_EXISTING = re.compile(r"~~.+?~~|<(s|del|strike|u|ins)\b[^>]*>.*?</\1>", re.S)


def _wrap(seg, o, c):
    """o + seg + c, or, when seg contains HTML tags, each text piece between the tags wrapped on its own, so the
    result stays well nested (<b><s>five</s></b><s> dollars</s>)."""
    if "<" not in seg or not _TAG.search(seg):
        return o + seg + c
    out, last = [], 0
    for m in _TAG.finditer(seg):
        out.append((seg[last:m.start()], False)); out.append((m.group(0), True)); last = m.end()
    out.append((seg[last:], False))
    return "".join(t if tag or not t.strip() else o + t + c for t, tag in out)


_MARK_PAIR = re.compile(r"~~(.+?)~~|<(s|del|strike|u|ins)\b[^>]*>(.*?)</\2\s*>", re.S | re.I)
_LINKISH = re.compile(r"https?://|www\.|\]\(|<a\b|\b[\w-]+\.(?:com|org|net|gov|edu|io)\b", re.I)


def strip_marks(md, keep_links=True):
    """Remove strike / underline marks (~~x~~, <s>, <del>, <strike>, <u>, <ins>), keeping the text inside.
    keep_links: an underline around a URL or link stays (links are drawn underlined; shrike does not mark them)."""
    def sub(m):
        if m.group(1) is not None:
            return strip_marks(m.group(1), keep_links)
        inner = m.group(3)
        if keep_links and m.group(2).lower() in ("u", "ins") and _LINKISH.search(inner):
            return m.group(0)
        return strip_marks(inner, keep_links)
    return _MARK_PAIR.sub(sub, md)


def mark_html(html, spans, replace=True):
    """mark_markdown for HTML output: <s>struck</s> and <u>underlined</u> everywhere."""
    return mark_markdown(html, spans, html=True, replace=replace)


def mark_markdown(md, spans, html=False, replace=True):
    """Mark each span at its best-matching occurrence (~~text~~ / <u>text</u>; <s> inside HTML tables, or everywhere
    with html=True). Longest spans first, so a short span cannot split a long one. A strike and an underline may
    cover the same text (an insertion later deleted): the marks are nested, and re-opened where they cross.
    replace=True (default) first removes the parser's own strike / underline marks, except underlines around links,
    so the marks are shrike's alone: parsers that mark formatting themselves often get it wrong (on ParseBench-2
    dev this raised all three such parsers by 2-13 points). replace=False keeps the parser's marks and adds only
    the missing ones (never nested in or doubling them)."""
    if replace:
        md = strip_marks(md)
    existing = [m.span() for m in _EXISTING.finditer(md)]
    used = {"s": list(existing), "u": list(existing)}
    norm = []
    for sp in spans:
        if isinstance(sp, dict):
            norm.append((sp["kind"], sp["text"], sp.get("left", ""), sp.get("right", ""), sp.get("source") == "image",
                         (bool(sp.get("glue_left")), bool(sp.get("glue_right")))))
        else:   # (kind, text[, left, right[, fuzzy]])
            kind, text, *rest = sp
            left, right, fuzzy = (list(rest) + ["", "", False][len(rest):])[:3]
            norm.append((kind, text, left, right, bool(fuzzy), (False, False)))
    marks = []
    for kind, text, left, right, fuzzy, glue in sorted(norm, key=lambda s: -len(s[1])):
        k = "s" if kind in ("strike", "strikeout") else "u"
        hit = _find(md, text, used[k], left, right, glue)
        if hit is None and fuzzy:
            hit = _find_fuzzy(md, text, used[k], left, right)
        if hit is None:
            continue
        used[k].append(hit)
        marks.append((hit[0], hit[1], k))
    return _render(md, marks, html) if marks else md


def _render(md, marks, html):
    """md with the (start, end, kind) marks inserted, well nested: marks close before and re-open after any HTML
    tag, an inner mark closes and re-opens where an outer one ends, and whitespace stays outside the marks."""
    cuts = {0, len(md)}
    for a, b, _k in marks:
        cuts.update((a, b))
    for m in _TAG.finditer(md):
        cuts.update(m.span())
    cuts = sorted(cuts)
    tags = {m.start(): m.end() for m in _TAG.finditer(md)}

    def active(p):
        return {k for a, b, k in marks if a <= p < b}

    def end_of(k, p):
        return max(b for a, b, kk in marks if kk == k and a <= p < b)

    buf, stack = [], []          # stack: [kind, closer, index in buf of the opener]

    def close_top():
        k, c, at = stack.pop()
        tail = []
        while len(buf) > at + 1 and not buf[-1].strip():
            tail.append(buf.pop())
        if len(buf) == at + 1:   # nothing but whitespace inside: drop the empty mark
            buf.pop()
        else:
            buf.append(c)
        buf.extend(reversed(tail))

    for p, q in zip(cuts, cuts[1:]):
        piece = md[p:q]
        want = set() if p in tags else active(p)
        if any(k not in want for k, _c, _a in stack):
            i = min(n for n, (k, _c, _a) in enumerate(stack) if k not in want)
            while len(stack) > i:
                close_top()
        lead = piece[:len(piece) - len(piece.lstrip())]
        if lead and want - {k for k, _c, _a in stack}:
            buf.append(lead); piece = piece[len(lead):]
        # ties (both marks end here) broken by kind, not by set order (string hashes vary per process)
        for k in sorted(want - {k for k, _c, _a in stack}, key=lambda k: (-end_of(k, p), k)):
            if k == "s":
                o, c = ("<s>", "</s>") if html or _in_html_block(md, p) else ("~~", "~~")
            else:
                o, c = "<u>", "</u>"
            buf.append(o); stack.append([k, c, len(buf) - 1])
        buf.append(piece)
    while stack:
        close_top()
    return "".join(buf)


def mark_elements(elements, spans, text_key="text", unit="pt", origin="top", page_sizes=None, dpi=None, html=False,
                  replace=True):
    """For parsers that output elements with boxes (paragraphs, table cells, ...) instead of one Markdown string.

    Each element (dict with page = 0-based index, bbox = [x0, y0, x1, y1], and its text under text_key) gets only the
    marked words whose centre lies inside its box, so a struck table row is marked cell by cell and a phrase that
    occurs in several cells is marked only where it is struck. unit / origin / page_sizes / dpi describe the element
    boxes as in shrike.words.from_items. Returns new dicts with the marked text and "marks" (the pieces used).
    """
    from .words import to_points
    out = []
    for el in elements:
        page = int(el.get("page", 0))
        x0, y0, x1, y1 = to_points(el["bbox"], page, unit, origin, page_sizes, dpi)
        pieces = []
        for sp in spans:
            if int(sp.get("page", 0)) != page:
                continue
            run = []
            for w in sp.get("words") or [dict(text=sp["text"], bbox=sp["bbox"])]:
                b = w["bbox"]
                inside = x0 - 1 <= (b[0] + b[2]) / 2 <= x1 + 1 and y0 - 1 <= (b[1] + b[3]) / 2 <= y1 + 1
                if inside:
                    run.append(w["text"])
                elif run:
                    pieces.append(dict(kind=sp["kind"], text=" ".join(run), source=sp.get("source"))); run = []
            if run:
                pieces.append(dict(kind=sp["kind"], text=" ".join(run), source=sp.get("source")))
        new = dict(el)
        txt = el.get(text_key) or ""
        if pieces:
            new[text_key] = mark_markdown(txt, pieces, html=html, replace=replace)
        elif replace and txt:
            new[text_key] = strip_marks(txt)
        new["marks"] = pieces
        out.append(new)
    return out
