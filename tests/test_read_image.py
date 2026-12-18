"""Image inputs: transparent PNGs are composited over white; multi-page TIFFs give one image per page."""
import cv2
import numpy as np
import pytest

from myna_ocr import pipeline


def test_transparent_png_over_white(tmp_path):
    im = np.zeros((40, 60, 4), np.uint8)          # black, fully transparent paper
    im[10:20, 10:50] = (0, 0, 0, 255)             # opaque black ink
    p = tmp_path / "t.png"
    cv2.imwrite(str(p), im)
    g = pipeline.read_image(str(p))
    assert g[0, 0] == 255 and g[15, 30] == 0


def test_opaque_png_unchanged(tmp_path):
    im = np.full((40, 60, 4), 255, np.uint8)
    im[10:20, 10:50, :3] = 30
    p = tmp_path / "o.png"
    cv2.imwrite(str(p), im)
    assert np.array_equal(pipeline.read_image(str(p)), cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))


def test_multipage_tiff(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    frames = [Image.fromarray(np.full((30, 40), v, np.uint8)) for v in (0, 128, 255)]
    p = tmp_path / "m.tif"
    frames[0].save(str(p), save_all=True, append_images=frames[1:])
    got = pipeline._tiff_frames(str(p))
    assert got is not None and [int(f[0, 0]) for f in got] == [0, 128, 255]
    single = tmp_path / "s.tif"
    frames[0].save(str(single))
    assert pipeline._tiff_frames(str(single)) is None
