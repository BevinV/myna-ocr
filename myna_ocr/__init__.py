"""myna_ocr: PDF pages and scans to HTML, JSON with boxes, overlays and searchable PDFs.

    from myna_ocr import Converter
    conv = Converter("myna_models", threads=4)
    for index, page in conv.convert("paper.pdf"):
        print(page.html)

Command line: python -m myna_ocr.cli --help.  Converter is imported on first use, so that importing a
submodule (training code: myna_ocr.recmodel, myna_ocr.wordgraph, ...) does not load the whole pipeline.
"""
__version__ = "0.1.0"
__all__ = ["Converter", "__version__"]


def __getattr__(name):
    if name == "Converter":
        from .pipeline import Converter
        return Converter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
