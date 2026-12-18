"""Label conventions (myna_ocr.labels): what the recognizer is trained to emit and how a reading is turned back."""
import unicodedata

import pytest

from myna_ocr.labels import from_classes, label_norm, to_classes, to_logical, to_visual


@pytest.mark.parametrize("text", [
    "Hello, world!",
    "Größe 12,5 % — naïve café",
    "Привет, мир",
    "한국어 텍스트",          # Hangul: trained as conjoining jamo
    "שלום עולם",             # Hebrew: trained in visual order
    "مرحبا بالعالم",          # Arabic: trained in visual order
])
def test_classes_round_trip(text):
    assert from_classes(to_classes(text)) == label_norm(text)


def test_hangul_is_trained_as_jamo():
    cls = to_classes("한국어")
    assert len(cls) == 8
    assert all(0x1100 <= ord(c) <= 0x11FF for c in cls)
    assert from_classes(cls) == "한국어"


def test_rtl_is_trained_in_visual_order():
    assert to_classes("שלום") == "םולש"


def test_label_norm_folds_compatibility_forms():
    assert label_norm("ＡＢＣ１２３") == "ABC123"
    assert label_norm(unicodedata.normalize("NFD", "é")) == "é"


@pytest.mark.parametrize("logical, visual", [
    ("कि", "िक"),                    # Devanagari i-sign drawn before its consonant
    ("ক্ষি", "িক্ষ"),      # ... before the whole conjunct
    ("কোন", "েকান"),       # Bengali o split: e-sign left, aa-sign right
])
def test_visual_order(logical, visual):
    assert to_visual(logical) == visual


@pytest.mark.parametrize("text", ["कि", "किताब", "ক্ষি", "কোন", "স্ত্রী", "ലൊക്കേഷൻ", "Latin text", ""])
def test_to_logical_inverts_to_visual(text):
    assert "".join(to_logical(list(to_visual(text)))) == text


def test_to_logical_moves_positions_with_characters():
    chars, xs = to_logical(list("िक"), [0.0, 1.0])
    assert chars == ["क", "ि"]
    assert xs == [1.0, 0.0]
