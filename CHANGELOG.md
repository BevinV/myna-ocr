# Changelog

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
