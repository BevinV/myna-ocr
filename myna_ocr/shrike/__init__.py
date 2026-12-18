"""Vendored copy of shrike 0.2.0 (github.com/BevinV/shrike, the author's own project): strikeout / underline marks.
Inside Myna it runs only with Myna's own OCR words on scanned regions (never Tesseract)."""
from .apply import mark_html, mark_markdown
from .detect import detect, load_model

__all__ = ["detect", "load_model", "mark_html", "mark_markdown"]
