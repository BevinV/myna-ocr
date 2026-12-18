"""Box output: a converted page as JSON with boxes, as an overlay image, and as a searchable PDF.

  page_json(page, index, dpi)          blocks (label, box, reading order, text, table HTML) -> lines (box, text,
                                       confidence, direction, source) -> words (box, text); boxes in page pixels at
                                       `dpi`, normalised 0..1, and PDF points
  overlay(page, gray)                  RGB image: blocks coloured by label (with the label), lines thin grey
  SearchablePDF().add(gray, page, dpi) the page image with the recognised text as an invisible layer (render mode 3)
                                       on each word's box, any script: a CID font whose codes are the Unicode code
                                       points (Identity-H) with a ToUnicode map, so copy / search / pdftotext read it
                                       .save(path)

Pure Python + numpy / OpenCV (no PDF library): the writer emits the objects itself.
"""
from __future__ import annotations

import unicodedata
import zlib

import cv2
import numpy as np

from .document import Page
from .render import block_text

COLOURS = {"text": (0, 120, 255), "table": (230, 0, 0), "heading": (0, 170, 0), "page_furniture": (160, 0, 200),
           "list": (255, 140, 0), "caption": (0, 170, 170), "footnote": (120, 80, 0), "equation": (255, 0, 180),
           "figure": (90, 90, 90), "code": (60, 60, 160), "form": (200, 120, 0)}


# ------------------------------------------------------------------------------------------------ JSON
def _norm(b):
    """[x0, y0, x1, y1] with x0 <= x1, y0 <= y1 (right-to-left OCR words come with x0 > x1)."""
    x0, y0, x1, y1 = (float(v) for v in b[:4])
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def _visual(text: str) -> str:
    """A word as drawn, left to right: right-to-left runs reversed and the run order reversed (digits and Latin inside
    an Arabic / Hebrew word keep their own order).  PDF text extractors read RTL text in this order and turn it back."""
    if not any(unicodedata.bidirectional(c) in ("R", "AL") for c in text):
        return text
    runs, cur, cur_rtl = [], "", None
    for c in text:
        bd = unicodedata.bidirectional(c)
        r = bd in ("R", "AL", "NSM") or (bd in ("ON", "CS", "WS") and cur_rtl is not False)
        if cur and r != cur_rtl:
            runs.append((cur, cur_rtl)); cur = ""
        cur += c; cur_rtl = r
    if cur:
        runs.append((cur, cur_rtl))
    return "".join(t[::-1] if r else t for t, r in reversed(runs))


def _box(b, W, H, dpi):
    b = _norm(b)
    pt = 72.0 / dpi
    return {"px": [round(v, 1) for v in b],
            "norm": [round(min(1.0, max(0.0, v / n)), 5) for v, n in zip(b, (W, H, W, H))],
            "pt": [round(v * pt, 2) for v in b]}


DEFAULT_DPI = 200.0   # for pages whose resolution is unknown (an image file that declares none)


def resolution(page: Page, dpi: float | None = None) -> float:
    """The pixels per inch of a page's boxes: `dpi` when given, else the page's own, else DEFAULT_DPI."""
    return float(dpi or page.dpi or DEFAULT_DPI)


def page_json(page: Page, index: int = 0, dpi: float | None = None) -> dict:
    """A page as a JSON-ready dict:

        {index, width, height, dpi, source, rotation, html,
         blocks: [{id, order, label, box, lines: [line ids], text, html (tables only)}],   (in reading order)
         lines:  [{id, block, box, text, conf, direction, source, words: [{box, text}]}]}

    Every box is {"px": page pixels, "norm": 0..1 of the page, "pt": PDF points}; `dpi` (default: the page's own
    resolution, see resolution()) converts pixels to points.  `direction`: the
    line's text direction in degrees (its quarter turn x 90; 0 upright), None when unknown;
    `source`: "text" (text layer) or "ocr"."""
    dpi = resolution(page, dpi)
    W, H = int(page.width), int(page.height)
    in_block = {}
    for bi, bl in enumerate(page.blocks):
        for si in bl.segs:
            in_block[si] = bi
    lines = []
    for si, s in enumerate(page.segs):
        lines.append({"id": si, "block": in_block.get(si), "box": _box(s.box, W, H, dpi), "text": s.text,
                      "conf": round(float(s.conf), 4), "direction": int(s.quarter) * 90 if s.quarter >= 0 else None,
                      "source": s.source,
                      "words": [{"box": _box(b, W, H, dpi), "text": t} for b, t in s.words]})
    blocks = []
    for bi, bl in enumerate(page.blocks):
        d = {"id": bi, "order": bi, "label": bl.label, "box": _box(bl.box, W, H, dpi), "lines": list(bl.segs),
             "text": " ".join(block_text(page, bl.segs).split())}
        if bl.html:
            d["html"] = bl.html
        blocks.append(d)
    return {"index": index, "width": W, "height": H, "dpi": dpi, "source": page.source, "rotation": int(page.rotation),
            "blocks": blocks, "lines": lines, "html": page.html}


# ------------------------------------------------------------------------------------------------ overlay
def overlay(page: Page, gray: np.ndarray) -> np.ndarray:
    """RGB uint8 [H, W, 3]: the page, its lines (thin grey) and blocks (coloured by label, label written)."""
    H, W = int(page.height), int(page.width)
    g = gray if gray.shape[:2] == (H, W) else cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
    im = cv2.cvtColor(np.ascontiguousarray(g), cv2.COLOR_GRAY2BGR)
    t = max(1, round(max(W, H) / 1400))
    for s in page.segs:
        x0, y0, x1, y1 = (int(round(v)) for v in _norm(s.box))
        cv2.rectangle(im, (x0, y0), (x1, y1), (170, 170, 170), 1)
    for bi, bl in enumerate(page.blocks):
        r, gg, b = COLOURS.get(bl.label, (0, 0, 0))
        x0, y0, x1, y1 = (int(round(float(v))) for v in bl.box[:4])
        cv2.rectangle(im, (x0, y0), (x1, y1), (b, gg, r), 2 * t)
        cv2.putText(im, f"{bi} {bl.label}", (x0 + 2, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (b, gg, r), t, cv2.LINE_AA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------------------------------------ searchable PDF
_ADV = 500   # every glyph's advance (1/1000 em): the text is stretched per word (Tz) to its box


def _tounicode(codes: dict) -> bytes:
    """ToUnicode CMap for the document's code table {character: CID}: each CID maps to its character in UTF-16BE
    (a surrogate pair beyond the Basic Multilingual Plane), so copy / search / pdftotext give the text back."""
    pairs = sorted((cid, ch) for ch, cid in codes.items())
    blocks = []
    for i in range(0, len(pairs), 100):   # at most 100 entries per bfchar block
        part = pairs[i:i + 100]
        body = "\n".join(f"<{cid:04X}> <{ch.encode('utf-16-be').hex().upper()}>" for cid, ch in part)
        blocks.append(f"{len(part)} beginbfchar\n{body}\nendbfchar")
    s = ("/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
         "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
         "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
         "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
         + "\n".join(blocks) + "\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n")
    return s.encode("ascii")


class SearchablePDF:
    """A searchable PDF built page by page: add(gray, page, dpi) for each page, then save(path)."""

    def __init__(self):
        self.objs: list[bytes] = []     # object k+1 = objs[k]
        self.pages: list[int] = []
        self.codes: dict[str, int] = {}  # character -> CID (2-byte code, 1..65535), in order of first use
        self._pages_id = self._add(b"")  # the Pages object, written in save()
        self._tu_id = self._add(b"")     # the ToUnicode CMap, written in save() once every character is known
        self.font = self._font()

    def _hex(self, text: str) -> str:
        """The text as 2-byte codes of this document's code table (any Unicode character, one code each)."""
        out = []
        for c in text:
            cid = self.codes.get(c)
            if cid is None:
                if len(self.codes) >= 0xFFFF:   # table full: the replacement character
                    c = "\ufffd"
                cid = self.codes.setdefault(c, len(self.codes) + 1)
            out.append(f"{cid:04X}")
        return "".join(out)

    def _add(self, body: bytes) -> int:
        self.objs.append(body)
        return len(self.objs)

    def _stream(self, dict_: str, data: bytes, compress: bool = True) -> int:
        if compress:
            data = zlib.compress(data, 6)
            dict_ += " /Filter /FlateDecode"
        return self._add(f"<< {dict_} /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream")

    def _font(self) -> int:
        desc = self._add(b"<< /Type /FontDescriptor /FontName /MynaInvisible /Flags 4 /FontBBox [0 -200 1000 800] "
                         b"/ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>")
        cid = self._add(f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /MynaInvisible "
                        f"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
                        f"/FontDescriptor {desc} 0 R /DW {_ADV} /CIDToGIDMap /Identity >>".encode())
        return self._add(f"<< /Type /Font /Subtype /Type0 /BaseFont /MynaInvisible /Encoding /Identity-H "
                         f"/DescendantFonts [{cid} 0 R] /ToUnicode {self._tu_id} 0 R >>".encode())

    def add(self, gray: np.ndarray, page: Page, dpi: float | None = None, jpeg_quality: int = 80) -> None:
        """Append a page: `gray` (the page image, resized to the page when it differs) as JPEG, with the page's
        words as invisible text.  `dpi`: the resolution of the page's pixel boxes (default: the page's own)."""
        dpi = resolution(page, dpi)
        H, W = int(page.height), int(page.width)
        g = gray if gray.shape[:2] == (H, W) else cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(g), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        img = self._stream(f"/Type /XObject /Subtype /Image /Width {W} /Height {H} /ColorSpace /DeviceGray "
                           f"/BitsPerComponent 8 /Filter /DCTDecode", jpg.tobytes(), compress=False)
        sc = 72.0 / dpi
        pw, ph = W * sc, H * sc
        ops = [f"q {pw:.3f} 0 0 {ph:.3f} 0 0 cm /Im0 Do Q", "BT 3 Tr"]
        for s in page.segs:
            for b, text in s.words:
                text = _visual(text.strip())
                if not text:
                    continue
                x0, y0, x1, y1 = _norm(b)
                q = int(s.quarter) % 4 if s.quarter >= 0 else 0
                along, across = (x1 - x0, y1 - y0) if q % 2 == 0 else (y1 - y0, x1 - x0)
                if along <= 0 or across <= 0:
                    continue
                fs = max(1.0, across * 0.85 * sc)                 # font size (pt)
                tz = 100.0 * along * sc / max(len(text) * _ADV / 1000.0 * fs, 1e-3)
                # baseline start and direction in page pixels, then PDF (y up)
                if q == 0:
                    ox, oy, dx, dy = x0, y1 - 0.18 * across, 1, 0
                elif q == 1:      # runs down the page, glyph tops toward +x
                    ox, oy, dx, dy = x0 + 0.18 * across, y0, 0, 1
                elif q == 2:
                    ox, oy, dx, dy = x1, y0 + 0.18 * across, -1, 0
                else:             # runs up the page
                    ox, oy, dx, dy = x1 - 0.18 * across, y1, 0, -1
                a, bb = dx, -dy                                   # direction in PDF axes
                ops.append(f"/F0 {fs:.2f} Tf {tz:.2f} Tz {a} {bb} {-bb} {a} {ox * sc:.2f} {ph - oy * sc:.2f} Tm <{self._hex(text)}> Tj")
        ops.append("ET")
        content = self._stream("", "\n".join(ops).encode("ascii"))
        self.pages.append(self._add(f"<< /Type /Page /Parent {self._pages_id} 0 R /MediaBox [0 0 {pw:.3f} {ph:.3f}] "
                                    f"/Resources << /XObject << /Im0 {img} 0 R >> /Font << /F0 {self.font} 0 R >> >> "
                                    f"/Contents {content} 0 R >>".encode()))

    def save(self, path: str) -> None:
        kids = " ".join(f"{p} 0 R" for p in self.pages)
        objs = list(self.objs)
        objs[self._pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(self.pages)} >>".encode()
        cmap = zlib.compress(_tounicode(self.codes), 6)
        objs[self._tu_id - 1] = f"<< /Filter /FlateDecode /Length {len(cmap)} >>\nstream\n".encode() + cmap + b"\nendstream"
        objs.append(f"<< /Type /Catalog /Pages {self._pages_id} 0 R >>".encode())
        root = len(objs)
        out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
        offs = []
        for k, o in enumerate(objs, 1):
            offs.append(len(out))
            out += f"{k} 0 obj\n".encode() + o + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
        out += "".join(f"{o:010d} 00000 n \n" for o in offs).encode()
        out += f"trailer\n<< /Size {len(objs) + 1} /Root {root} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
        with open(path, "wb") as f:
            f.write(out)
