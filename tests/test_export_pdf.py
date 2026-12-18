"""Searchable PDF writer (myna_ocr.export.SearchablePDF): the file parses and its text layer reads back."""
import numpy as np
import pytest

from myna_ocr.document import Page, Seg
from myna_ocr.export import SearchablePDF

pdfium = pytest.importorskip("pypdfium2")


def _page():
    box = np.array([20.0, 30.0, 120.0, 60.0])
    seg = Seg(text="Hello", box=box, size=30.0, words=[(box, "Hello")], source="ocr")
    return Page(width=200, height=100, segs=[seg], blocks=[], source="ocr")


def test_one_word_page(tmp_path):
    gray = np.full((100, 200), 255, np.uint8)
    gray[30:60, 20:120] = 0
    w = SearchablePDF()
    w.add(gray, _page(), dpi=200.0)
    out = tmp_path / "page.pdf"
    w.save(str(out))
    assert out.read_bytes().startswith(b"%PDF-")
    pdf = pdfium.PdfDocument(str(out))
    try:
        assert len(pdf) == 1
        page = pdf[0]
        width, height = page.get_size()
        assert width == pytest.approx(200 * 72 / 200, abs=0.01)     # 200 px at 200 dpi = 72 pt
        assert height == pytest.approx(100 * 72 / 200, abs=0.01)
        text = page.get_textpage().get_text_bounded()
        assert "Hello" in text
    finally:
        pdf.close()


def test_two_pages(tmp_path):
    gray = np.full((100, 200), 255, np.uint8)
    w = SearchablePDF()
    w.add(gray, _page())
    w.add(gray, _page())
    out = tmp_path / "two.pdf"
    w.save(str(out))
    pdf = pdfium.PdfDocument(str(out))
    try:
        assert len(pdf) == 2
    finally:
        pdf.close()
