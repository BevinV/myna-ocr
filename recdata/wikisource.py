"""Real scanned print from Wikisource: proofread page transcriptions (Page: namespace, quality 3 =
proofread once, 4 = validated by a second person) with the scan they were made from.  Transcriptions
of public-domain works are public domain (Wikisource:Reusing_Wikisource_content); the scans are
public-domain books on Wikimedia Commons.

Step 1 (this file, `fetch`): list pages of a quality category, download each page's rendered text
(action=parse: templates expanded, as readers see it) and its scan (the book's original PDF from
Commons, downloaded once and rendered locally: Commons serves only small thumbnails to scripts).  Polite: one request at a time, a pause between requests, back-off on
429 / maxlag.

    python -m recdata.wikisource fetch LANG OUT_DIR [--quality 4] [--pages 500] [--width 2000] [--per_book 40] [--pause 1.0]
-> OUT_DIR/<lang>/<id>.jpg + <id>.json {title, lang, quality, text, file, page}; books.txt = books done

Step 2 (wikisource_align.py): cut lines with our detector, read them with our recognizer and keep the
lines whose read matches a span of the transcription closely; the label is that span.
"""
import argparse
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "ocr-research-client/0.1 (dataset research; low rate)"}


class Api:
    def __init__(self, lang, pause):
        self.base = f"https://{lang}.wikisource.org/w/api.php?"
        self.pause = pause

    def get(self, url, raw=False):
        for k in range(6):
            time.sleep(self.pause)
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                    b = r.read()
                return b if raw else json.loads(b)
            except urllib.error.HTTPError as e:
                if e.code in (429, 503):   # honour Retry-After (Commons' file server asks for up to 10 min)
                    ra = e.headers.get("retry-after", "")
                    time.sleep(min(int(ra), 1200) + 5 if ra.isdigit() else 15 * (k + 1))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError):
                time.sleep(10 * (k + 1))
        raise RuntimeError("gave up: " + url[:120])

    def q(self, **p):
        p.update(format="json", maxlag=5)
        r = self.get(self.base + urllib.parse.urlencode(p))
        if "error" in r and r["error"].get("code") == "maxlag":
            time.sleep(10)
            return self.q(**p)
        return r


def quality_category(api, quality):
    lv = api.q(action="query", meta="proofreadinfo")["query"]["proofreadqualitylevels"]
    c = [l["category"] for l in lv if l["id"] == quality][0]
    return c if c.startswith("Category:") else "Category:" + c   # names may hold a colon themselves (cs: "Korektura:Ověřeno")


_BLOCK = re.compile(r"</?(p|div|br|tr|li|h\d|table|poem|center)\b[^>]*>", re.I)


def html_text(h):
    """Rendered page HTML -> plain text, one block per line; footnote markers / edit links dropped."""
    h = re.sub(r"<(sup|span)[^>]*class=\"[^\"]*(reference|mw-editsection|pagenum)[^\"]*\"[^>]*>.*?</\1>", "", h, flags=re.S)
    h = re.sub(r"<style.*?</style>|<script.*?</script>", "", h, flags=re.S)
    h = re.sub(r"<div[^>]*class=\"[^\"]*prp-page-qualityheader[^\"]*\"[^>]*>.*?</div>", "", h, flags=re.S)
    h = _BLOCK.sub("\n", h)
    t = html.unescape(re.sub(r"<[^>]+>", "", h))
    return "\n".join(" ".join(l.split()) for l in t.split("\n") if l.strip())


def fetch(a):
    """Pages of the quality category, grouped by book: each book's original scan (PDF) is downloaded
    once, its proofread pages rendered locally (~WIDTH px wide, grey JPEG), the PDF deleted.  At most
    PER_BOOK pages per book so the set spans many books.  DjVu books are skipped (no decoder here)."""
    import pypdfium2 as pdfium
    api = Api(a.lang, a.pause)
    out = Path(a.out, a.lang)
    out.mkdir(parents=True, exist_ok=True)
    cat = quality_category(api, a.quality)
    ns = api_page_ns(api)
    print("category", cat, flush=True)
    got, cont = len(list(out.glob("*.json"))), {}
    books = {}                     # file -> [(pageid, title, page)]
    done_books = set(l.strip() for l in open(Path(out, "books.txt"))) if Path(out, "books.txt").exists() else set()

    def flush(fname, items):
        nonlocal got
        if fname in done_books:
            return
        done_books.add(fname)
        open(Path(out, "books.txt"), "a").write(fname + "\n")
        ii = api.q(action="query", titles="File:" + fname, prop="imageinfo", iiprop="url|size")
        info = list(ii["query"]["pages"].values())[0].get("imageinfo", [{}])[0]
        if not info.get("url") or info.get("size", 0) > a.max_mb * 2**20:
            return
        tmp = Path(out, "_book.pdf")
        try:
            tmp.write_bytes(api.get(info["url"], raw=True))
            pdf = pdfium.PdfDocument(str(tmp))
        except Exception as e:  # noqa: BLE001
            print("skip book", fname[:70], str(e)[:60], flush=True)
            return
        try:
            for pid, title, page in items[:a.per_book]:
                if got >= a.pages or page > len(pdf):
                    continue
                try:
                    p = api.q(action="parse", pageid=pid, prop="text", disablelimitreport=1)
                    text = html_text(p["parse"]["text"]["*"])
                    if len(text) < 40:
                        continue
                    pg = pdf[page - 1]
                    w = pg.get_width()
                    im = pg.render(scale=a.width / max(w, 1)).to_pil().convert("L")
                except Exception as e:  # noqa: BLE001
                    print("skip", title[:70], str(e)[:60], flush=True)
                    continue
                im.save(Path(out, f"{pid}.jpg"), quality=92)
                json.dump({"title": title, "lang": a.lang, "quality": a.quality, "text": text, "file": fname,
                           "page": page, "img": f"{pid}.jpg"}, open(Path(out, f"{pid}.json"), "w"), ensure_ascii=False)
                got += 1
                if got % 25 == 0:
                    print(f"{a.lang}: {got} pages, {len(done_books)} books", flush=True)
        finally:
            pdf.close()
            tmp.unlink(missing_ok=True)

    while got < a.pages:
        r = api.q(action="query", list="categorymembers", cmtitle=cat, cmnamespace=ns, cmlimit=500,
                  cmsort="sortkey", cmstartsortkeyprefix=a.start, **cont)
        for m in r["query"]["categorymembers"]:
            mm = re.match(r"^[^:]+:(.+\.pdf)/(\d+)$", m["title"], re.I)
            if mm and mm.group(1) not in done_books:
                books.setdefault(mm.group(1), []).append((m["pageid"], m["title"], int(mm.group(2))))
        # a book is complete once the listing has moved past it
        for fname in list(books)[:-1]:
            flush(fname, books.pop(fname))
            if got >= a.pages:
                break
        if "continue" not in r or got >= a.pages:
            break
        cont = r["continue"]
    for fname in list(books):
        if got < a.pages:
            flush(fname, books.pop(fname))
    print("FETCHDONE", a.lang, got, flush=True)


def api_page_ns(api):
    return api.q(action="query", meta="proofreadinfo")["query"]["proofreadnamespaces"]["page"]["id"]


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch")
    f.add_argument("lang"); f.add_argument("out")
    f.add_argument("--quality", type=int, default=4)
    f.add_argument("--pages", type=int, default=500)
    f.add_argument("--width", type=int, default=2000)
    f.add_argument("--per_book", type=int, default=40)
    f.add_argument("--max_mb", type=float, default=200)
    f.add_argument("--pause", type=float, default=1.0)
    f.add_argument("--start", default="", help="sort-key prefix to start from (spreads samples over the category)")
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a)


if __name__ == "__main__":
    main()
