"""The searchable PDF's invisible text gives back any Unicode character, including ones beyond the BMP.

Characters beyond the BMP are mapped with UTF-16 surrogate pairs in the ToUnicode CMap, as the PDF format allows.
Poppler (pdftotext) reads them back; pdfium's text extraction skips them, so they are checked with pdftotext."""
import shutil
import subprocess

import numpy as np
import pypdfium2 as pdfium
import pytest

from myna_ocr.document import Page, Seg
from myna_ocr.export import SearchablePDF

WORDS = ["Latin", "سلام", "𝑥", "𝔸", "𠀋", "naïve"]
REPLACEMENT = chr(0xFFFD)


def _write(tmp_path):
    words, x = [], 10
    for w in WORDS:
        words.append((np.array([x, 20, x + 60, 50], np.float32), w))
        x += 80
    seg = Seg(text=" ".join(WORDS), box=np.array([10, 20, x, 50], np.float32), size=30.0, source="ocr", conf=1.0,
              words=words)
    page = Page(width=x + 20, height=80, segs=[seg], blocks=[], source="ocr", dpi=72.0)
    pdf = SearchablePDF()
    pdf.add(np.full((80, x + 20), 255, np.uint8), page)
    out = tmp_path / "t.pdf"
    pdf.save(str(out))
    return out


def test_bmp_text_with_pdfium(tmp_path):
    text = pdfium.PdfDocument(str(_write(tmp_path)))[0].get_textpage().get_text_bounded()
    for w in ["Latin", "naïve"]:
        assert w in text, (w, text)
    assert REPLACEMENT not in text


def test_beyond_bmp_with_poppler(tmp_path):
    if shutil.which("pdftotext") is None:
        pytest.skip("pdftotext (poppler) not installed")
    text = subprocess.run(["pdftotext", str(_write(tmp_path)), "-"], capture_output=True, text=True, check=True).stdout
    for w in ["Latin", "𝑥", "𝔸", "𠀋", "naïve"]:
        assert w in text, (w, text)
    assert REPLACEMENT not in text
