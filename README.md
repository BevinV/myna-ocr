# Myna OCR

A compact, CPU-first document OCR system. Every model is a small ONNX network with fewer than
one million parameters, and the whole pipeline runs on a CPU with no GPU.

<p align="center"><a href="https://github.com/BevinV/myna-ocr/releases/download/v1.0.0/myna_hero.mp4"><img alt="Myna reading three pages: a scanned table from 1844, a born-digital math page (arXiv, CC0) and a handwritten affidavit from 1832. Left: the page with blocks in reading order. Right: the unedited output." src="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/myna_hero.gif" width="640"></a></p>

<p align="center"><sub>Unedited Myna 1.0.0 output on a Wikisource scan (1844), arXiv:2612.29204 (CC0) and a US National Archives affidavit (1832). The pages were picked to show each feature; average accuracy is in the results below. Timings are single-thread CPU. Click for the full-resolution video.</sub></p>

**Try it in your browser:** [demo site](https://bevinv.github.io/myna-ocr/) (playground, results and write-up) or [Myna OCR on Hugging Face Spaces](https://huggingface.co/spaces/hugging-apps/myna-ocr)

## Features

- **PDF text layer plus OCR.** Pages with a usable text layer are read from it directly. Scanned
  pages and image regions go through line detection and recognition. Mixed pages combine both.
- **Layout.** Blocks are labelled (text, heading, list, caption, footnote, page furniture, figure,
  table, equation) and put in reading order by the WordGraph layout model.
- **Tables.** Table structure, with row and column spans and header rows, comes out as HTML from
  WordGraph and TabNet.
- **Math as LaTeX.** GlyphTree reads formulas from the PDF text layer. On scans, a glyph detector
  and classifier feed GlyphTree in the same way.
- **26 scripts.** Latin, Cyrillic, Greek, CJK, Hangul, Arabic, Hebrew, the Brahmic scripts, Thai,
  Lao, Khmer, Myanmar, Ethiopic, Armenian, Georgian and Sinhala are read by script-routed recognizers.
- **Output formats.** HTML in reading order; JSON with blocks, lines and words, each with boxes in
  pixels, normalised coordinates and PDF points; overlay images; searchable PDFs that carry an
  invisible text layer.

## Install

Python 3.10 or newer.

```bash
pip install myna-ocr
```

From source, with the optional extras:

```bash
git clone https://github.com/BevinV/myna-ocr && cd myna-ocr
pip install -e .            # runtime
pip install -e .[train]     # + training and data-building dependencies
pip install -e .[bench]     # + the OmniParseBench harness
pip install -e .[dev]       # + pytest, pyflakes
```

OpenCV and pypdfium2 are kept below version 5: their version 5 releases change the output slightly, and the
benchmark numbers were measured with 4.x.

### Models

The model weights are not stored in this repository. They are on Hugging Face at
[greasebird/myna-ocr](https://huggingface.co/greasebird/myna-ocr):

```bash
pip install huggingface_hub
hf download greasebird/myna-ocr --local-dir models/
```

The folder holds the line detector (`det.onnx`, `refine.onnx`, `orient.onnx`), the script routers
(`router.onnx`, `router6.onnx`), the readers (`rec_topk*.onnx` with their `meta*.json`), the layout and table
models (`wordgraph_mt.onnx`, `wordgraph_tab.onnx`, `tab.onnx`, `order.onnx`), the math models
(`glyphtree_mt.onnx`, `formdet.onnx`, `mathenc.onnx`, `mathdec.onnx`), the inline-math gate (`inl_gate.npz`) and
the lexicons. Each optional model turns on its stage when it is present.

### Native helpers (optional)

`myna_ocr/native/build.sh` builds 13 small C libraries next to itself (PDF character extraction, line
decoding, lexicon scoring, WordGraph and table helpers, among others). They only make Myna faster: each has a
pure-Python fallback that gives byte-identical output. The libraries are not built by `pip install`. Build them once after installing:

```bash
bash myna_ocr/native/build.sh          # needs gcc; links against the libpdfium.so that pypdfium2 ships
PYTHON=.venv/bin/python bash myna_ocr/native/build.sh   # the interpreter whose pypdfium2 to use (default python3)
MYNA_NO_NATIVE=1 python -m ...     # force the Python fallbacks
```

### Building model folders

A model folder holds the exported ONNX files (see "Reproducing training") and, for lexicon
rescoring, word lists. `tools/build_lexicon.py` writes `lexicon_L.txt` and
`tools/build_lexicon_w.py` writes `lexicon_W.txt`. A slim folder ships prebuilt files instead of
the text lists: marisa tries, a front-coded word list and common-word flags. Pass `--prebuilt` to
write them, or call `myna_ocr.lexicon.write_prebuilt(path, script)` directly:

```bash
python -m tools.build_lexicon   models/lexicon_L.txt --prebuilt
python -m tools.build_lexicon_w models/lexicon_W.txt --prebuilt
python -m tools.build_charlm    models/charlm_C.npz           # CJK character bigram LM
```

## Quick start

Command line:

```bash
myna-ocr paper.pdf scan.png --models models/ --out out/      # or: python -m myna_ocr.cli ...
# writes out/<name>.json, .html, .p<k>.png overlays and .searchable.pdf
# (pass --json / --html / --overlay / --pdf to write only some of them)
```

Python:

```python
from myna_ocr import Converter
from myna_ocr.export import page_json

conv = Converter("models/", threads=4)
for index, page in conv.convert("paper.pdf"):
    print(page.html)                  # reading-order HTML
    data = page_json(page, index)     # blocks -> lines -> words, with boxes
```

Use one `Converter` per process, and processes rather than threads for parallel work: pdfium is not thread-safe,
and `convert()` re-initialises it for each PDF (so a page reads the same whatever the process read before), which
also means other pypdfium2 documents must not be held open across a `convert()` call.

## Results (1.0.0)

Measured by us on CPU. Competitor rows reuse each system's stored predictions, graded with the same benchmark version
and scorer; confidence intervals are paired bootstraps by page.


<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/accuracy_vs_size_dark.png">
  <img alt="OmniParseBench headline vs stored network weights" src="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/accuracy_vs_size_light.png" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/benchmarks_dark.png">
  <img alt="Myna 1.0.0, Indra OCR 1.2.0 and OCRia-nano 1.5.0 on three benchmarks" src="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/benchmarks_light.png" width="760">
</picture>

### OmniParseBench (v1.10.11 scorer, all 2,937 pages, 16,288 tests; higher is better)

| | Myna 1.0.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| **Headline** | **83.0** | 78.2 | 78.3 |
| Text | **73.8** | 66.4 | 65.2 |
| Tables | **83.4** | 75.6 | 76.7 |
| Layout | 91.8 | 92.6 | **92.9** |

Paired, page bootstrap: Myna passes 1,028 more tests than Indra OCR (95% CI +830 to +1,231) and 1,062 more than
OCRia-nano (+857 to +1,275). The layout differences are not significant.

### olmOCR-Bench (official scorer; mean of the 7 splits, baseline split excluded; higher is better)

| | Myna 1.0.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| **Headline (7 splits)** | **67.1** | 62.8 | 58.9 |
| arXiv math | **72.3** | 62.4 | 61.1 |
| Old scans, math | **39.5** | 29.5 | 0.0 |
| Tables | 76.1 | **76.8** | 75.8 |
| Old scans | **29.7** | 28.3 | 28.1 |
| Headers and footers | **89.7** | 89.5 | 88.4 |
| Multi-column | **78.4** | 76.2 | 76.8 |
| Long tiny text | **84.2** | 77.2 | 81.7 |

Paired headline difference: +4.3 points over Indra OCR (95% CI +2.7 to +6.0) and +8.3 over OCRia-nano (+6.4 to +10.3).

### OmniDocBench v1.5 (end-to-end; edit distance, lower is better; TEDS, higher is better)

| | Myna 1.0.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| Text edit | 0.1608 | 0.1612 | 0.2013 |
| Text edit, English | **0.077** | 0.095 | 0.142 |
| Text edit, Chinese | 0.206 | **0.193** | 0.236 |
| Formula edit | **0.283** | 0.500 | 0.994 |
| Table TEDS | 0.517 | **0.531** | 0.254 |
| Table TEDS (structure) | **0.647** | 0.629 | 0.285 |
| Reading order edit | **0.112** | 0.154 | 0.144 |

Against Indra OCR, English text, formulas and reading order are significantly better; no row is significantly worse.
Against OCRia-nano, every row is significantly better except mixed-language text (0.420 vs 0.370, worse).

### ParseBench-2 (higher is better)

| | Myna 1.0.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| **Overall** | **63.7** | 59.1 | 63.1 |
| Text | 69.2 | 71.3 | **74.7** |
| Formatting | **86.6** | 77.1 | 84.6 |
| Tables | **68.7** | 63.1 | 67.7 |
| Charts | **4.7** | 3.1 | 3.5 |
| Layout | **75.0** | 66.0 | 74.2 |
| Forms | **77.8** | 73.7 | 74.0 |

Scored with the benchmark's own scorer; no paired confidence interval is available, so the 0.5-point overall lead over
OCRia-nano should be read as a tie.

### Speed

Pages per second on one Intel i7-10700K (8 cores, 16 threads), 300 OmniParseBench pages, one single-threaded worker
process per column entry. Workers load their models and read one warm-up page before the clock starts, so model
loading is not included. Indra OCR and OCRia-nano were measured with the same script on the same machine in earlier sessions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/speed_dark.png">
  <img alt="Pages per second at 1, 4 and 8 workers" src="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/speed_light.png" width="760">
</picture>

| Workers | Myna 1.0.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---:|---:|---:|---:|
| 1 | **1.61** | 1.04 | 0.68 |
| 4 | **5.26** | 2.45 | 2.18 |
| 8 | **6.76** | 2.38 | 2.71 |

`tools/run_full.sh` (run plus grade) and `tools/speed_pair.sh` (throughput) reproduce the OmniParseBench numbers; both
need the `bench` extra.

## Repository layout

| Path | Contents |
|---|---|
| `myna_ocr/` | Runtime package: pipeline, models' pre- and post-processing, exporters, CLI, native helpers |
| `train/` | Trainers and ONNX exporters (recognizer, router, orientation, refine, WordGraph, GlyphTree, scanned-math detector and classifier); `train/common.py` holds shared helpers |
| `recdata/` | Recognizer data: text and font fetching, synthetic lines, real printed and handwritten lines, Wikisource alignment, vocabulary and packing |
| `mathdata/` | Math data: arXiv corpus, pdflatex typesetting, per-glyph tree labels, scanned-math crops; vendored KaTeX |
| `detector/` | Line detector (LineNet2): page geometry builders, trainer, exporter |
| `tools/` | Benchmark runner and grading wrappers, diagnostics, lexicon and character-LM builders |
| `tests/` | Unit tests (no models or benchmark data needed) |

## Tests

```bash
pip install -e .[dev]
python -m pytest -q tests
```

## Reproducing training

Training and data code run from the repository root as modules, for example
`python -m train.train_rec --help`. Generated data lives under `$MYNA_DATA`, which defaults to
`./data`. Each script's docstring gives its inputs and outputs. Every trainer takes `--seed`.
The sources and their licences are listed in [DATA.md](https://github.com/BevinV/myna-ocr/blob/main/DATA.md).

1. **Text and fonts:** `recdata/fetch_text.py` (FinePDFs, decontaminated against the benchmark),
   `recdata/fetch_fonts.py` and `fetch_fonts_extra.py`.
2. **Recognizer lines:** `recdata/synth_lines.py` (synthetic), `real_lines.py` (DocLayNet text
   layers), `hand_lines.py` and `hand_lineimg.py` (handwriting), `wikisource*.py` and
   `btp_prep.py` (aligned scans). Then `build_vocab.py`, `codes.py`, `subvocab.py` and `pack.py`;
   the per-script group packs are re-indexed with `remap_pack.py`, and the world-script (W) packs
   put in visual order with `visual_pack.py`.
3. **Recognizers:** `train/train_rec.py`, then `train/export_rec.py` (W models with
   `--order visual`). Group models start from `train/sub_init.py`. The router is
   `train/router_train.py`.
4. **Detector:** `detector/pages.py` and `detector/print_pages.py` build pages with line
   geometry. Train with `detector/train_det.py` and export with `detector/export_det.py`. The
   line-refine net is `train/refine_data.py` and `train/refine_train.py`.
5. **Layout and tables:** `train/train_wordgraph.py` and `train/export_wordgraph.py`.
6. **Math:** `mathdata/corpus.py`, then `typeset.py` and `label_records.py`, then
   `train/train_glyphtree.py` (`typeset.py` and `typeset_img.py` take an explicit `--split`).
   Scans add `typeset_img.py`, `train/train_mathdet.py` (needs `--val`),
   `train/train_glyphcls.py` and `make_detlab.py`. pdflatex must be on `PATH`, or you can set
   `MYNA_TEX_BIN`. KaTeX runs in an embedded V8 (`mini-racer`). `mathdata/make_cmds.py OUT.json`
   regenerates the shipped `myna_ocr/math_cmds.json`.

Trainers use the GPU when one is available (`DEV=cpu` or `DEV=cuda:1` overrides).

### What this repository cannot rebuild yet

- The builders of the layout-page records and the table records consumed by `train_wordgraph.py`,
  the table-pass WordGraph recipe (`wordgraph_tab.onnx`) and a TabNet trainer (`tab.onnx`).
- The word list behind the shipped Latin lexicon tries (`lexicon_L.lx.*`).
- The exact flags and data mixes of the released runs are not recorded in the checkpoints yet;
  defaults reproduce the released architectures, not necessarily their training schedules.
- Fonts come from the Google Fonts repository at its current state (not pinned) plus fonts the
  machine has installed.

## Custom tuning

Need it tuned for your documents? Get in touch: bevinalpaca@gmail.com

## Licence

Code and weights are released under the [Apache License 2.0](https://github.com/BevinV/myna-ocr/blob/main/LICENSE). Third-party code and data are listed in [NOTICE](https://github.com/BevinV/myna-ocr/blob/main/NOTICE) and [DATA.md](https://github.com/BevinV/myna-ocr/blob/main/DATA.md).
