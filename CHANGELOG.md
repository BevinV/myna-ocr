# Changelog

## 1.1.1 (2026-12-29)

Code only: the 1.1.0 models stay the same, nothing to download again.

**Fixed**
- Some pages never finished. While restoring bold, italics and superscripts, a run of empty table cells made one search pattern
  take about four times longer with every extra cell; 14 empty cells took 46 seconds. It is now instant.

## 1.1.0 (2026-12-24)

Upgrade the code and the models together: the 1.0.0 code fails on some pages with the 1.1.0 models.

**New**
- Charts as data: vector charts in PDFs, and flat-colour chart images on pages with a text layer, come back as data tables.
- Markdown output (`--md`, `page.markdown`). The command line now also writes a `.md` file by default.
- Hints: `script=` and `text_type=`, for a whole call or per box; `regions=` to ignore, add or re-read boxes.
- Section rows in tables are written as one cell across the table.

**Better reading**
- Formulas on scans: a new formula detector, trained on real pages as well as synthetic ones, that also finds formulas inside
  lines of text. olmOCR-Bench arXiv math 72.3 -> 84.7, old scans 39.5 -> 45.6.
- The main reader was trained further on lines cut by Myna's own line detector, including one-character table cells.
- New Chinese / Japanese reader, Southeast Asian reader and layout model. OmniDocBench Chinese text edit 0.206 -> 0.172.
- PDFs whose Indic text layer splits words inside drawn letter clusters are read by OCR.

**Scores, 1.0.0 -> 1.1.0**
- OmniParseBench 83.0 -> 84.0 (237 more tests passed), olmOCR-Bench 67.1 -> 69.6, ParseBench-2 63.7 -> 71.4. Charts account
  for 6.6 of the 7.7 points on ParseBench-2.

**Size**
- 21 networks, each under 1M weights, 11.1M stored in total (11.0M in 1.0.0).

**Fixed**
- `myna_ocr.__version__` now matches the release (1.0.0 reported 0.1.0).

## 1.0.0 (2026-12-18)

First public release.

- 21 ONNX networks, each under 1M weights, 11.0M stored in total; CPU only.
- Fine-tuned main reader (print and scan heavy mix, Cyrillic and Greek included); handwriting re-read cut-off
  recalibrated for it (0.995).
- Tables: table-pass WordGraph from 25e, one-line-row filter.
- Chinese / Japanese: no spaces between Han and kana in the output.
- Text fixes: URLs and digit-hyphen compounds joined across line breaks; junk repeated-Han runs dropped.
- Routing: lines whose own top script group is W are no longer zeroed as fallbacks.
- Zawgyi-encoded Myanmar fonts are read by OCR.
- Speed: faster deskew (same angles), formula detector only on pages with a math cue, vectorised CTC decoding,
  cap on very large PDF form objects.
