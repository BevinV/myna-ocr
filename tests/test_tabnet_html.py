"""Table HTML from a decoded structure (myna_ocr.tabnet.html)."""
import re

from myna_ocr import tabnet as TN

# words: [x0, y0, x1, y1, text]
WORDS = [[0, 0, 40, 10, "Name"], [60, 0, 100, 10, "Score"], [0, 20, 40, 30, "a"],
         [60, 20, 100, 30, "x"], [60, 32, 100, 42, "y"], [110, 0, 150, 10, "<b>"]]


def _structure():
    # cells: (row0, row1, col0, col1, word ids, header, projected row header)
    return {"cells": [(0, 0, 0, 1, [0], True, False),
                      (0, 0, 2, 2, [1, 5], True, False),
                      (1, 2, 0, 0, [2], False, False),
                      (1, 1, 1, 2, [3, 4], False, False)],
            "nrow": 3, "ncol": 3}


def test_grid_spans_and_header():
    h = TN.html(WORDS, _structure())
    assert h.startswith("<table>") and h.endswith("</table>")
    assert h.count("<tr>") == 3
    assert '<th colspan="2">Name</th>' in h
    assert '<td rowspan="2">a</td>' in h
    first_row = h.split("<tr>")[1]
    assert "<td" not in first_row                                   # the all-header row is <th>


def test_cell_text_is_escaped():
    h = TN.html(WORDS, _structure())
    assert "&lt;b&gt;" in h and "<b>" not in h


def test_lines_of_a_cell():
    h = TN.html(WORDS, _structure())
    cell = re.search(r'<td colspan="2">(.*?)</td>', h).group(1)
    assert cell == "x<br>y"                                         # each printed line of a cell on its own line


def test_every_row_covers_every_column():
    h = TN.html(WORDS, _structure())
    rows = h.split("<tr>")[1:]
    taken = [0] * 3
    for r, row in enumerate(rows):
        width = 0
        for attrs in re.findall(r"<t[hd]([^>]*)>", row):
            cs = re.search(r'colspan="(\d+)"', attrs)
            rs = re.search(r'rowspan="(\d+)"', attrs)
            width += int(cs.group(1)) if cs else 1
            if rs:
                taken[r + 1] += 1                                    # rowspan 2 over a 1-column cell
        assert width + taken[r] == 3
