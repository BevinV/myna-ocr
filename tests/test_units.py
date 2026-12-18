"""Page resolution: pixel boxes convert to PDF points at the page's own resolution."""
import numpy as np

from myna_ocr.document import Page, Seg
from myna_ocr.export import DEFAULT_DPI, page_json, resolution


def _page(dpi):
    seg = Seg(text="a", box=np.array([0, 0, 300, 30], np.float32), size=30.0, source="ocr", conf=1.0,
              words=[(np.array([0, 0, 300, 30], np.float32), "a")])
    return Page(width=600, height=900, segs=[seg], blocks=[], source="ocr", dpi=dpi)


def test_resolution_order():
    assert resolution(_page(300.0)) == 300.0
    assert resolution(_page(0.0)) == DEFAULT_DPI
    assert resolution(_page(300.0), 150.0) == 150.0


def test_points_follow_page_dpi():
    box = page_json(_page(300.0))["lines"][0]["box"]
    assert box["pt"][2] == round(300 * 72 / 300, 2)   # 300 px at 300 dpi = 1 inch = 72 pt
    assert page_json(_page(300.0))["dpi"] == 300.0
