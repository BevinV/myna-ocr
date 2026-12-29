"""The pattern that finds styled words in the page's HTML must not blow up on runs of empty table cells (1.1.0 did)."""
import time

from myna_ocr.shrike.apply import _pattern


def test_long_run_of_empty_cells_is_fast():
    html = "<tr><td>alpha</td>" + "<td></td>" * 200 + "<td>gamma</td></tr>"
    t = time.perf_counter()
    assert _pattern("alpha beta").search(html) is None
    assert time.perf_counter() - t < 1.0


def test_words_still_match_across_markup():
    for between in (" ", "\n", "</td><td>", "<br/>", " <b>", "**", "</b> <i class='x'>", "<td></td>" * 5):
        assert _pattern("alpha beta").search("x alpha" + between + "beta y"), between
