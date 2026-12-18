"""Synthetic recognizer training lines for every script in recdata.scripts: a text snippet (FinePDFs)
drawn with a font of that script (Google Fonts / system, shaped by HarfBuzz via Pillow's raqm), on a
small page with neighbouring lines, rules, slight rotation and a scan look, then cut with
myna_ocr.crop exactly as inference cuts a line.

Line geometry is our own definition, not a detector's: the centre line runs through the middle of
the font's ascent-descent band at the baseline, H = that band's height (as a PDF text layer's line
box); rotation is applied to it.  (The detector retrain uses the same definition.)

    python -m recdata.synth_lines OUT_DIR --scripts Hani:400000,Thai:60000,... [--procs 14] [--seed 0]
-> OUT_DIR/<script>_<k>.bin (uint8 crops, 32 rows each, row-major, concatenated) and
   OUT_DIR/<script>_<k>.jsonl (per line: off, w, text (logical), vis (as drawn, left to right),
   lang, font, size, deg)
"""
import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
import random
import re
import subprocess
import zlib
import unicodedata
from pathlib import Path

import numpy as np

from recdata.scripts import FC_LANG, SCRIPTS
from train.common import data_dir

# inputs: fetch_text.py output and fetch_fonts.py output, under $MYNA_DATA/recdata unless set directly
TEXT = Path(os.environ.get("MYNA_TEXT_DIR") or data_dir("recdata", "text"))
FONTS = Path(os.environ.get("MYNA_FONT_DIR") or data_dir("recdata", "fonts"))
TASK = 500           # lines per task

_W = {}


def _fonts(script):
    if os.environ.get("MYNA_SYN_FONTDIR"):   # only this font folder (e.g. LatT typewriter, LatH old book faces)
        d = FONTS / os.environ["MYNA_SYN_FONTDIR"]
        return sorted(str(p) for p in d.glob("*") if p.suffix.lower() in (".ttf", ".otf", ".ttc"))
    files = sorted(str(p) for p in (FONTS / script).glob("*") if p.suffix.lower() in (".ttf", ".otf", ".ttc"))
    lang = FC_LANG.get(script)
    if lang:
        out = subprocess.run(["fc-list", f":lang={lang}", "file"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            f = line.split(":")[0].strip()
            if f and not any(k in f.lower() for k in ("emoji", "symbol", "math", "color")) and f.lower().endswith((".ttf", ".otf", ".ttc")):
                files.append(f)
    return sorted(set(files))


_MD_RULE = re.compile(r"^[\s|:=+*#_\-]*$")
_MD_MARK = re.compile(r"(\*\*|__|^#+\s*|`+|!\[[^\]]*\]\([^)]*\))")


def _clean(line):
    """FinePDFs text -> printed-looking pieces: markdown table rules dropped, table rows split into
    their cells, emphasis / heading / code / image markers removed."""
    if _MD_RULE.match(line):
        return []
    parts = [p for p in line.split("|")] if line.count("|") >= 2 else [line]
    out = []
    for p in parts:
        p = " ".join(_MD_MARK.sub("", p).split())
        if len(p) >= 3:
            out.append(p)
    return out


def _accent_frac(t):
    letters = [c for c in t if c.isalpha()]
    return sum(1 for c in letters if c != unicodedata.normalize("NFD", c)[0] or c in "ƙɗɓđøłßħıŋ") / max(len(letters), 1)


def _snippets(script, rng):
    """[(lang, lines)].  MYNA_SYN_LANGS = 'vie_Latn:3,ces_Latn:1,...' replaces the script's languages
    (weight = how often the language is drawn); MYNA_SYN_MINACC = f keeps only source lines with at
    least that fraction of accented / special letters (diacritic-rich text)."""
    spec = os.environ.get("MYNA_SYN_LANGS")
    langs = [(x.split(":")[0], int(x.split(":")[1]) if ":" in x else 1) for x in spec.split(",")] if spec else \
        [(l, 1) for l in SCRIPTS[script][0]]
    minacc = float(os.environ.get("MYNA_SYN_MINACC", "0"))
    # clean text (all off by default): MYNA_SYN_MINSCRIPT = f keeps source lines whose non-space characters
    # are at least f letters of the script and MYNA_SYN_MINCHARS = n at least n of them (no table cells,
    # numbers or Latin passing as the script); MYNA_SYN_WELLFORMED = 1 drops lines that are not well-formed
    # Indic text (a vowel sign with no consonant, two on one: broken PDF extraction; labels.to_visual round trip)
    minsc = float(os.environ.get("MYNA_SYN_MINSCRIPT", "0"))
    minch = int(os.environ.get("MYNA_SYN_MINCHARS", "0"))
    wellformed = os.environ.get("MYNA_SYN_WELLFORMED", "0") == "1"
    if wellformed:
        from myna_ocr.labels import to_logical, to_visual
    # MYNA_SYN_PREFIXES = 'LATIN,...': Unicode-name prefixes MINSCRIPT counts (HndL's own is a placeholder)
    prefixes = tuple(os.environ["MYNA_SYN_PREFIXES"].split(",")) if os.environ.get("MYNA_SYN_PREFIXES") else SCRIPTS[script][4]

    def clean(x):
        if minsc or minch:
            body = [c for c in x if not c.isspace()]
            k = sum(1 for c in body if unicodedata.name(c, "").startswith(prefixes)
                    and (c.isalpha() or unicodedata.category(c).startswith("M")))
            if k < minch or k < minsc * max(len(body), 1):
                return False
        if wellformed and "".join(to_logical(list(to_visual(x)))) != x:
            return False
        return True
    out = []
    for lang, wt in langs:
        p = TEXT / f"{lang}.jsonl.gz"
        if not p.exists():
            continue
        lines = []
        # MYNA_SYN_JOIN = n: consecutive kept lines of a document joined (a space between) into passages of
        # up to n characters, so long snippets exist (PDF text lines are short); 0: each line on its own
        join = int(os.environ.get("MYNA_SYN_JOIN", "0"))
        for l in gzip.open(p, "rt"):
            run = ""
            for t in json.loads(l)["text"].split("\n"):
                kept = [x for x in _clean(unicodedata.normalize("NFC", t))
                        if (not minacc or _accent_frac(x) >= minacc) and clean(x)]
                if not join:
                    lines.extend(kept)
                    continue
                if not kept:
                    if run:
                        lines.append(run); run = ""
                    continue
                for x in kept:
                    run = f"{run} {x}" if run else x
                    if len(run) >= join:
                        lines.append(run); run = ""
            if join and run:
                lines.append(run)
        minpass = int(os.environ.get("MYNA_SYN_MINPASS", "0"))   # passages shorter than this dropped
        if minpass:
            lines = [x for x in lines if len(x) >= minpass]
        rng.shuffle(lines)
        lines = lines[:max(15000, 300000 // len(langs))]   # RAM: ~300k lines per worker whatever the language count
        out.extend([(lang, lines)] * wt)                     # same list object: weight costs no memory
    return out


def init(scripts, seed=0):
    from fontTools.ttLib import TTFont
    # the worker's text pool: reproducible from --seed, the script and the worker index (Pool workers are
    # numbered 1, 2, ... in start order); different workers still hold different samples of the text
    ident = mp.current_process()._identity
    rng = random.Random(seed * 1_000_003 + zlib.crc32(",".join(scripts).encode()) % 100_000 * 1000 + (ident[0] if ident else 0))
    for sc in scripts:
        fl = []
        for f in _fonts(sc):
            try:
                tt = TTFont(f, fontNumber=0, lazy=True)
                cmap = set(tt.getBestCmap() or {})
                axes = {a.axisTag: (a.minValue, a.maxValue) for a in tt["fvar"].axes} if "fvar" in tt else {}
                tt.close()
            except Exception:  # noqa: BLE001
                continue
            if len(cmap) > 50:
                fl.append((f, cmap, axes))
        _W[sc] = (fl, _snippets(sc, rng))
        if not fl or not _W[sc][1]:
            print(f"{sc}: {len(fl)} fonts, {len(_W[sc][1])} text sets - skipped", flush=True)


def pick_text(script, rng):
    fl, sn = _W[script]
    spaced = SCRIPTS[script][2]
    lang, lines = rng.choice(sn)
    t = rng.choice(lines)
    if spaced:
        words = t.split(" ")
        target = int(np.clip(rng.lognormvariate(math.log(float(os.environ.get("MYNA_SYN_LEN", "28"))), 0.65), 2, 95))
        i = rng.randrange(len(words))
        if os.environ.get("MYNA_SYN_FILL") == "1":   # start where enough text is left for the target length
            rest = np.cumsum([len(w) + 1 for w in words[::-1]])[::-1]
            ok = [k for k in range(len(words)) if rest[k] >= target]
            if ok:
                i = rng.choice(ok)
        out = [words[i]]
        j = i + 1
        while j < len(words) and len(" ".join(out)) + 1 + len(words[j]) <= target:
            out.append(words[j]); j += 1
        text = " ".join(out)
    else:
        L = int(np.clip(rng.lognormvariate(math.log(float(os.environ.get("MYNA_SYN_LEN_CJK", "14"))), 0.6), 1, 48))
        i = rng.randrange(max(1, len(t) - L + 1))
        j = min(len(t), i + L)
        while i < j and unicodedata.category(t[i]).startswith("M"):   # whole clusters only
            i += 1
        while j < len(t) and unicodedata.category(t[j]).startswith("M"):
            j += 1
        text = t[i:j].strip()
    if spaced and rng.random() < float(os.environ.get("MYNA_SYN_CAPS", "0")):   # headings: capitals keep their accents
        text = text.upper() if rng.random() < 0.7 else text.title()
    # MYNA_SYN_FORMS = p: a form entry instead (name / address / date / ID / amount);
    # MYNA_SYN_WCAP = p: each word capitalised with probability p (formal-script capitals are rare in prose)
    if spaced and rng.random() < float(os.environ.get("MYNA_SYN_FORMS", "0")):
        text = _form_entry(text, rng)
    wc = float(os.environ.get("MYNA_SYN_WCAP", "0"))
    if spaced and wc > 0:
        text = " ".join(w[:1].upper() + w[1:] if w and rng.random() < wc else w for w in text.split(" "))
    return lang, text


_MONTHS = "January February March April May June July August September October November December".split()


def _form_entry(text, rng):
    """A handwritten form field: words taken from the text (as names / places) or numbers in common layouts."""
    ws = [w.strip(".,;:()[]\"'") for w in text.split(" ")]
    ws = [w for w in ws if len(w) >= 3 and w.isalpha()] or ["Smith", "Jones"]
    cap = lambda w: w[:1].upper() + w[1:].lower()
    d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1850, 2030)
    k = rng.randrange(9)
    if k == 0:
        return " ".join(cap(rng.choice(ws)) for _ in range(rng.randint(2, 3)))                 # a name
    if k == 1:
        return f"{rng.randint(1, 9999)} {cap(rng.choice(ws))} {rng.choice(['Street', 'St.', 'Road', 'Avenue', 'Ave.', 'Lane', 'Lodge', 'Drive', 'Court', 'Place'])}"
    if k == 2:
        return rng.choice([f"{m:02d}/{d:02d}/{y}", f"{d:02d}/{m:02d}/{y}", f"{m}/{d}/{y % 100:02d}", f"{y}-{m:02d}-{d:02d}",
                           f"{_MONTHS[m - 1]} {d}, {y}", f"{d} {_MONTHS[m - 1]} {y}", f"{_MONTHS[m - 1][:3]}. {d}th {y}"])
    if k == 3:
        a = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(rng.randint(0, 3)))
        return a + "".join(rng.choice("0123456789") for _ in range(rng.randint(5, 10)))          # an ID
    if k == 4:
        return f"{rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}" if rng.random() < 0.5 else \
            f"({rng.randint(200, 999)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}"
    if k == 5:
        return rng.choice(["$", "", "£"]) + f"{rng.randint(1, 99999):,}" + rng.choice(["", f".{rng.randint(0, 99):02d}"])
    if k == 6:
        return f"{cap(rng.choice(ws))}, {rng.choice(['NY', 'CA', 'TX', 'KY', 'OH', 'PA', 'MA', 'IL', 'DE', 'VA'])} {rng.randint(10000, 99999)}"
    if k == 7:
        return f"{cap(rng.choice(ws))} {rng.choice('ABCDEFGHJKLMNPRSTW')}. {cap(rng.choice(ws))}"   # middle initial
    return f"{cap(rng.choice(ws))}-{cap(rng.choice(ws))}"                                          # double-barrelled


def render(script, rng):
    from PIL import Image, ImageDraw, ImageFont
    fl, _ = _W[script]
    # MYNA_SYN_FONT_TRIES = k: a text no font covers is tried with up to k fonts before another text is
    # drawn (1, the default, favours short texts: they are the ones a random font covers)
    tries = int(os.environ.get("MYNA_SYN_FONT_TRIES", "1"))
    found = False
    for _ in range(20):
        lang, text = pick_text(script, rng)
        if not text:
            continue
        for _ in range(tries):
            f, cmap, axes = rng.choice(fl)
            if all((ord(c) in cmap) or c == " " for c in text):
                found = True
                break
        if found:
            break
    else:
        return None
    # MYNA_SYN_SMALL = p: with probability p a small size (7-17 px, a 8-21 px font box: small print as
    # scanned), the rest 22-64 px
    size = rng.randint(7, 17) if rng.random() < float(os.environ.get("MYNA_SYN_SMALL", "0")) else rng.randint(22, 64)
    try:
        font = ImageFont.truetype(f, size, layout_engine=ImageFont.Layout.RAQM)
        if axes:
            w = rng.choice([400, 400, 400, 500, 700, 700, 300, 900])
            vals = []
            for ax in font.get_variation_axes():   # Pillow's axis order
                lo, hi = float(ax["minimum"]), float(ax["maximum"])
                nm = ax.get("name", b"")
                nm = nm.decode("latin-1", "ignore") if isinstance(nm, bytes) else str(nm)
                vals.append(float(np.clip(w, lo, hi)) if nm.lower().startswith("weight") else float(ax.get("default", (lo + hi) / 2)))
            font.set_variation_by_axes(vals)
    except Exception:  # noqa: BLE001
        return None
    asc, desc = font.getmetrics()
    d = ImageDraw.Draw(Image.new("L", (8, 8)))
    try:
        bb = d.textbbox((0, 0), text, font=font, anchor="ls")
    except Exception:  # noqa: BLE001
        return None
    tw = bb[2] - bb[0]
    if tw <= 2 or tw > 6000:
        return None
    m = int(size * rng.uniform(0.6, 1.6))
    lh = int(size * rng.uniform(1.15, 1.9))
    Wc = tw + 2 * m + int(rng.uniform(0, 1.5) * size)
    Hc = 3 * lh + asc + desc
    paper = int(rng.uniform(200, 256))
    ink = int(rng.uniform(0, 90))
    img = Image.new("L", (Wc, Hc), paper)
    dr = ImageDraw.Draw(img)
    x = m - bb[0] + int(rng.uniform(0, 0.5) * size)
    base = Hc // 2 + (asc - desc) // 2
    dr.text((x, base), text, font=font, fill=ink, anchor="ls")
    for k in (-1, 1):                                  # neighbouring lines (cut by the canvas edge)
        if rng.random() < 0.6:
            _, t2 = pick_text(script, rng)
            if t2 and all((ord(c) in cmap) or c == " " for c in t2):
                try:
                    dr.text((x + int(rng.uniform(-0.3, 0.3) * tw), base + k * lh), t2, font=font, fill=ink, anchor="ls")
                except Exception:  # noqa: BLE001
                    pass
    if rng.random() < float(os.environ.get("MYNA_SYN_RULED", "0")):   # ruled notepaper: faint lines at every baseline
        tone = int(rng.uniform(paper - 90, paper - 25))
        wd = max(1, int(round(size * rng.uniform(0.02, 0.06))))
        off = int(desc * rng.uniform(-0.1, 0.5))
        for k in (-1, 0, 1, 2):
            yy = base + off + k * lh
            dr.line([(0, yy), (Wc, yy)], fill=tone, width=wd)
        dr.text((x, base), text, font=font, fill=ink, anchor="ls")   # ink over the rule
    if rng.random() < 0.12:                            # underline / rule under the line
        y = base + int(desc * rng.uniform(0.3, 1.2))
        dr.line([(x - int(0.2 * size), y), (x + tw + int(0.2 * size), y)], fill=ink, width=max(1, size // 18))
    if rng.random() < 0.08:                            # table cell borders
        for xx in (x - int(rng.uniform(0.2, 0.8) * size), x + tw + int(rng.uniform(0.2, 0.8) * size)):
            dr.line([(xx, 0), (xx, Hc)], fill=ink, width=max(1, size // 20))
    g = np.array(img)
    cy = base - (asc - desc) / 2.0                     # middle of the ascent-descent band
    H = float(asc + desc)
    x0, x1 = float(x + bb[0]), float(x + bb[2])
    ang = rng.uniform(-1.2, 1.2) if rng.random() < 0.3 else 0.0
    import cv2
    if ang:
        M = cv2.getRotationMatrix2D((Wc / 2, Hc / 2), ang, 1.0)
        g = cv2.warpAffine(g, M, (Wc, Hc), flags=cv2.INTER_LINEAR, borderValue=paper)
        pts = np.array([[x0, cy, 1], [x1, cy, 1]], np.float32) @ M.T
    else:
        pts = np.array([[x0, cy], [x1, cy]], np.float32)
    deg = []
    if rng.random() < 0.7:
        from recdata.degrade import degrade, degrade_hard
        if rng.random() < float(os.environ.get("MYNA_SYN_HARD", "0")):   # old-scan / tiny-print look
            g, deg = degrade_hard(g, np.random.default_rng(rng.randrange(1 << 30)), size)
        else:
            g, deg = degrade(g, np.random.default_rng(rng.randrange(1 << 30)))
    from myna_ocr.crop import crop_line
    crop = crop_line(g, pts.astype(np.float32), H)
    from myna_ocr.labels import label_norm, to_classes
    text = label_norm(text)
    vis = to_classes(text)
    return {"crop": np.round(crop * 255).astype(np.uint8), "text": text, "vis": vis, "lang": lang,
            "font": os.path.basename(f), "size": size, "deg": deg, "H": H}


def work(task):
    script, k, n, seed, out = task
    if not _W[script][0] or not _W[script][1]:
        return script, 0
    rng = random.Random(seed)
    bin_p, idx_p = Path(out, f"{script}_{k}.bin"), Path(out, f"{script}_{k}.jsonl")
    done = 0
    with open(bin_p, "wb") as fb, open(str(idx_p) + ".part", "w") as fi:
        off = 0
        tries = 0
        while done < n and tries < 4 * n:
            tries += 1
            r = render(script, rng)
            if r is None:
                continue
            c = r.pop("crop")
            fb.write(c.tobytes())
            r.update(off=off, w=int(c.shape[1]))
            off += c.size
            fi.write(json.dumps(r, ensure_ascii=False) + "\n")
            done += 1
    os.replace(str(idx_p) + ".part", idx_p)   # a task's index appears only when it is complete
    return script, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--scripts", required=True, help="CODE:N,...")
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    want = [(s.split(":")[0], int(s.split(":")[1])) for s in a.scripts.split(",")]
    tasks = []
    for sc, n in want:
        for k in range(math.ceil(n / TASK)):
            tasks.append((sc, k, min(TASK, n - k * TASK), a.seed * 1_000_003 + zlib.crc32(sc.encode()) % 100_000 * 1000 + k, a.out))
    tot = {}
    for sc, _ in want:   # one script at a time: workers hold only that script's text and fonts
        ts = [t for t in tasks if t[0] == sc and not Path(a.out, f"{sc}_{t[1]}.jsonl").exists()]
        with mp.get_context("spawn").Pool(a.procs, initializer=init, initargs=([sc], a.seed)) as pool:
            for i, (s2, d) in enumerate(pool.imap_unordered(work, ts), 1):
                tot[s2] = tot.get(s2, 0) + d
                if i % 50 == 0:
                    print(f"{sc} {i}/{len(ts)} tasks", tot, flush=True)
        print(f"{sc} done", tot.get(sc, 0), flush=True)
    print("SYNTHDONE", tot, flush=True)


if __name__ == "__main__":
    main()
