"""Line crops (myna_ocr.crop) on synthetic pages: a dark-on-light line of thin strokes."""
import numpy as np

from myna_ocr import crop as C


def _page(slope=0.0):
    """A 400 px wide page with a 'line' of 2 px strokes, 16 px tall, centred on y = 50 + slope * (x - 50)."""
    g = np.full((200, 400), 255, np.uint8)
    for x in range(52, 348, 10):
        y = 50 + slope * (x - 50)
        g[int(y) - 8:int(y) + 8, x:x + 2] = 0
    return g


def test_crop_box_shape_and_range():
    c = C.crop_box(_page(), [50, 40, 350, 60])
    assert c.dtype == np.float32
    assert c.shape[0] == C.HEIGHT
    # the strip is one pixel per page pixel: the line plus PAD_X * H at each end, PAD_Y * H above and below
    # the body; it is resized to HEIGHT rows with the width in proportion
    H = 20.0
    strip_w = 300 + 2 * C.PAD_X * H + 1
    strip_h = 2 * round(H * (0.5 + C.PAD_Y)) + 1
    assert abs(c.shape[1] - strip_w * C.HEIGHT / strip_h) <= 1
    assert 0.0 <= c.min() and c.max() <= 1.0


def test_ink_is_centred_and_paper_is_zero():
    c = C.crop_box(_page(), [50, 40, 350, 60])
    rows = c.mean(1)
    assert rows[:4].max() == 0.0 and rows[-4:].max() == 0.0       # padding above / below is paper
    mid = C.HEIGHT // 2
    assert rows[mid] > 0.1                                          # the strokes are ink (1), not inverted


def test_slanted_line_comes_out_level():
    centre = np.array([[50, 50], [350, 110]], np.float32)           # slope 0.2
    c = C.crop_line(_page(slope=0.2), centre, 20.0)
    rows = c.mean(1)
    assert rows[:4].max() == 0.0 and rows[-4:].max() == 0.0
    level = C.crop_box(_page(), [50, 40, 350, 60]).mean(1)
    assert np.abs(rows - level).max() < 0.1


def test_crop_line_geo_maps_columns_to_page_x():
    centre = np.array([[50, 50], [350, 50]], np.float32)
    out, x0, sx = C.crop_line_geo(_page(), centre, 20.0)
    assert np.array_equal(out, C.crop_line(_page(), centre, 20.0))
    assert x0 == np.floor(50 - 20.0 * C.PAD_X)
    assert abs(x0 + out.shape[1] * sx - (350 + 20.0 * C.PAD_X)) <= 2
