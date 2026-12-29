# Myna OCR

A compact, CPU-first document OCR system. Every model is a small ONNX network with fewer than
one million parameters, and the whole pipeline runs on a CPU with no GPU.

<p align="center"><a href="https://github.com/BevinV/myna-ocr/releases/download/v1.1.0/myna_hero.mp4"><img alt="Myna reading three pages: a scanned table from 1844, a born-digital math page (arXiv, CC0) and a handwritten affidavit from 1832. Left: the page with blocks in reading order. Right: the unedited output." src="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/1.1.0/myna_hero.webp" width="640"></a></p>

<p align="center"><sub>Unedited Myna 1.1.0 output on a Wikisource scan (1844), arXiv:2612.29204 (CC0) and a US National Archives affidavit (1832). The pages were picked to show each feature; average accuracy is in the results below. Timings are for one CPU thread of an Intel Core Ultra 7 265K. Click for the full-resolution video.</sub></p>

**Scope.** Built for documents: PDFs, scans and photographs of pages. Not for scene text or app screenshots.

**Try it:** [run Myna in your browser](https://bevinv.github.io/myna-ocr/browser/) (it reads files on your own computer; nothing is uploaded),
the [demo site](https://bevinv.github.io/myna-ocr/) (playground, results and write-up) or [Myna OCR on Hugging Face Spaces](https://huggingface.co/spaces/hugging-apps/myna-ocr)

## Features

- **PDF text layer plus OCR.** Pages with a usable text layer are read from it directly. Scanned
  pages and image regions go through line detection and recognition. Mixed pages combine both.
- **Layout.** Blocks are labelled (text, heading, list, caption, footnote, page furniture, figure,
  table, equation) and put in reading order by the WordGraph layout model.
- **Tables.** Table structure, with row and column spans and header rows, comes out as HTML from
  WordGraph and TabNet.
- **Math as LaTeX.** GlyphTree reads formulas from the PDF text layer. On scans, a formula detector finds
  them, also inside lines of text, and a small image-to-LaTeX reader reads them.
- **26 scripts.** Latin, Cyrillic, Greek, CJK, Hangul, Arabic, Hebrew, the Brahmic scripts, Thai,
  Lao, Khmer, Myanmar, Ethiopic, Armenian, Georgian and Sinhala are read by script-routed recognizers.
- **Charts as data.** Vector charts in PDFs (and flat-colour chart images on text-layer pages) are read back
  into data tables: bars, lines, pies, axes and legends.
- **Broken text layers.** A PDF whose Indic text layer splits words inside drawn letter clusters is read by OCR
  instead of being trusted.
- **Output formats.** HTML and Markdown in reading order; JSON with blocks, lines and words, each with boxes in
  pixels, normalised coordinates and PDF points; overlay images; searchable PDFs that carry an
  invisible text layer.
- **Your hints.** Tell Myna the script (`script="cyrillic"`, `"tamil"`, `"korean"`, ...) or whether text is printed or
  handwritten, for a whole call or per box; drop boxes you do not want and add boxes it missed (`regions=`).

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

Use the 1.1.0 models with the 1.1.0 and 1.1.1 code. The 1.0.0 code fails on some pages with them; for 1.0.0, add
`--revision v1.0.0` to the download.

The folder holds the line detector (`det.onnx`, `refine.onnx`, `orient.onnx`), the script routers
(`router.onnx`, `router6.onnx`), the readers (`rec_topk*.onnx` with their `meta*.json`), the layout and table
models (`wordgraph_mt.onnx`, `wordgraph_tab.onnx`, `tab.onnx`, `order.onnx`), the math models
(`glyphtree_mt.onnx`, `formdet.onnx`, `mathenc.onnx`, `mathdec.onnx`), the inline-math gate (`inl_gate.npz`) and
the lexicons. Each optional model turns on its stage when it is present.

### Native helpers (optional, for full speed)

`myna_ocr/native/build.sh` builds 13 small C libraries next to itself (PDF character extraction, line
decoding, lexicon scoring, WordGraph and table helpers, among others). They only make Myna faster: each has a
pure-Python fallback that gives byte-identical output. The libraries are not built by `pip install`. Build them once after installing:

```bash
bash myna_ocr/native/build.sh          # needs gcc; links against the libpdfium.so that pypdfium2 ships
PYTHON=.venv/bin/python bash myna_ocr/native/build.sh   # the interpreter whose pypdfium2 to use (default python3)
MYNA_NO_NATIVE=1 python -m ...     # force the Python fallbacks
```

The speed numbers below were measured with these libraries built.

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
# writes out/<name>.json, .html, .md, .p<k>.png overlays and .searchable.pdf
# (pass --json / --html / --md / --overlay / --pdf to write only some of them)

myna-ocr invoice.png --models models/ --md --script cyrillic     # every line read as Cyrillic
myna-ocr notes.png --models models/ --md --text-type handwritten
myna-ocr form.pdf --models models/ --json --regions regions.json # per-box instructions (below)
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

Hints and regions hold for one call; with the defaults the output is exactly that of a call without them:

```python
page = next(conv.convert("scan.png", script="greek"))[1]       # or text_type="printed" / "handwritten"
print(page.markdown)                                             # Markdown (tables stay HTML)

regions = {"pages": [{"index": 0, "regions": [
    {"box": [0, 0, 1654, 180], "ignore": True},                  # a letterhead you do not want
    {"box": [120, 400, 900, 640], "script": "cyrillic"},          # re-read this box as Cyrillic
    {"box": [1100, 60, 1600, 140], "add": True},                 # a box the page reading missed
]}]}
page = next(conv.convert("form.pdf", regions=regions))[1]
```

Region boxes are in the same pixels as `--json` output (the page as given, before any turn Myna applies to read it;
`{"norm": [...]}` and `{"pt": [...]}` work too), so you can edit a `--json` file's boxes and feed them back with
`--regions`. A hint changes lines Myna reads from the image; a PDF's own text layer is kept. `add` reads the box on its
own and replaces what was found inside it; an `ignore` box always wins. `script` takes `auto`, `latin`, `cyrillic`,
`greek`, `cjk`, `chinese`, `japanese`, `korean` or a script name such as `devanagari`, `tamil`, `arabic`, `hebrew`,
`thai` or `khmer`; non-Latin scripts keep the Latin-only handwriting reader off.

Use one `Converter` per process, and processes rather than threads for parallel work: pdfium is not thread-safe,
and `convert()` re-initialises it for each PDF (so a page reads the same whatever the process read before), which
also means other pypdfium2 documents must not be held open across a `convert()` call.

## Results (1.1.0)

Measured by us, with the same scorer and the same pages for every system. The other parsers' rows reuse the outputs we stored
for the versions named. Confidence intervals (CI) are paired bootstraps by page or document. We used these benchmarks to choose
between builds, so read small leads with care. They are not training data, apart from a known overlap of 7 training lines
described in DATA.md.

In the first four tables each parser may use a PDF's own text layer. The table after them reads every page as an image.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/1.1.0/accuracy_vs_size_dark.png">
  <img alt="OmniParseBench headline vs stored network weights" src="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/1.1.0/accuracy_vs_size_light.png" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/1.1.0/benchmarks_dark.png">
  <img alt="Myna 1.1.0, Indra OCR 1.2.0 and OCRia-nano 1.5.0 on three benchmarks" src="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/1.1.0/benchmarks_light.png" width="760">
</picture>

### OmniParseBench (v1.10.11 scorer, all 2,937 pages, 16,288 tests; higher is better)

| | Myna 1.1.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| **Headline** | **84.0** | 78.2 | 78.3 |
| Text | **75.7** | 66.4 | 65.2 |
| Tables | **84.9** | 75.6 | 76.7 |
| Layout | 91.5 | 92.6 | **92.9** |

Myna passes 1,265 more tests than Indra OCR (95% CI +1,067 to +1,453) and 1,299 more than OCRia-nano (+1,084 to
+1,514).

### olmOCR-Bench (official scorer; mean of the 7 splits, baseline split excluded; higher is better)

| | Myna 1.1.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| **Headline (7 splits)** | **69.6** | 62.8 | 58.9 |
| arXiv math | **84.7** | 62.4 | 61.1 |
| Old scans, math | **45.6** | 29.5 | 0.0 |
| Tables | 75.3 | **76.8** | 75.8 |
| Old scans | **29.5** | 28.3 | 28.1 |
| Headers and footers | 89.3 | **89.5** | 88.4 |
| Multi-column | **78.5** | 76.2 | 76.8 |
| Long tiny text | **84.4** | 77.2 | 81.7 |

Headline difference: +6.8 points over Indra OCR (95% CI +5.2 to +8.4) and +10.8 over
OCRia-nano (+8.9 to +12.8).
The table and header differences to Indra OCR are not significant.

### OmniDocBench v1.5 (end to end, pages are images; edit distance, lower is better; TEDS, higher is better)

| | Myna 1.1.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| Text edit | **0.142** | 0.161 | 0.201 |
| Text edit, English | **0.070** | 0.095 | 0.142 |
| Text edit, Chinese | **0.172** | 0.193 | 0.236 |
| Text edit, mixed languages | 0.428 | 0.391 | **0.370** |
| Formula edit | **0.313** | 0.500 | 0.994 |
| Table TEDS | **0.536** | 0.531 | 0.254 |
| Table TEDS (structure) | **0.663** | 0.629 | 0.285 |
| Reading order edit | **0.107** | 0.154 | 0.144 |

Against Indra OCR, the text (all, English, Chinese), formula and reading-order leads are significant; mixed-language text
and both table rows are not. Against OCRia-nano every lead is significant, and its lead on mixed-language text is too.

### ParseBench-2 (higher is better)

| | Myna 1.1.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| **Overall** | **71.4** | 59.1 | 63.1 |
| Text | 73.7 | 71.3 | **74.7** |
| Formatting | **87.7** | 77.1 | 84.6 |
| Tables | **69.2** | 63.1 | 67.7 |
| Charts | **44.4** | 3.1 | 3.5 |
| Layout | **75.2** | 66.0 | 74.2 |
| Forms | **78.2** | 73.7 | 74.0 |

Charts are one of six equally weighted parts and account for about 6.8 points of the overall lead over each rival. Myna reads
them from the PDF's drawing commands. On text, OCRia-nano's lead of 1.0 is not significant (95% CI -0.6 to +2.5).

### Every page read as an image

This is what to expect on scans and photos. Here Pleias-OCR 2.0.0, which only reads images, is included.

| | Myna 1.1.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 | Pleias-OCR 2.0.0 |
|---|---:|---:|---:|---:|
| OmniParseBench headline | **76.6** | 74.3 | 63.5 | 73.7 |
| olmOCR-Bench, 7 splits | 66.5 | 62.6 | 49.5 | **69.3** |
| ParseBench-2 overall | 57.0 | 57.7 | **58.3** | 51.9 |

Bold marks the highest score in each row. Most ParseBench-2 charts can only be read as data from a PDF's drawing commands, so chart
scores drop when pages are images.

### Speed

Pages per second on one Intel Core Ultra 7 265K (CPU only; 20 cores: 8 performance, 12 efficiency; 2 of them left unused for
every system), 300 OmniParseBench pages, one single-threaded worker process per column entry; the middle of three runs. Workers load their models and read
one warm-up page before the clock starts. Myna runs with its optional native helpers built. The 4-worker row was timed in a
separate session, and the machine was not idle: another program used about one core.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/1.1.0/speed_dark.png">
  <img alt="Pages per second at 1, 4 and 8 workers" src="https://raw.githubusercontent.com/BevinV/myna-ocr/main/assets/1.1.0/speed_light.png" width="760">
</picture>

| Workers | Myna 1.1.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---:|---:|---:|---:|
| 1 | **2.41** | 1.67 | 1.39 |
| 4 | **8.0** | 5.3 | 5.0 |
| 8 | **13.5** | 7.3 | 7.5 |

With every page read as an image: 1.23 pages per second on 1 worker and 6.9 on 8, against 1.41 and 6.5 for Indra OCR and 0.73
and 3.3 for Pleias-OCR (its 1-worker figure is a single run). OCRia-nano was not timed on images.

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
- The 1.1.0 formula detector's trainer and the builder of the reader lines cut by Myna's own detector.
- The word list behind the shipped Latin lexicon tries (`lexicon_L.lx.*`).
- The exact flags and data mixes of the released runs are not recorded in the checkpoints yet;
  defaults reproduce the released architectures, not necessarily their training schedules.
- Fonts come from the Google Fonts repository at its current state (not pinned) plus fonts the
  machine has installed.

## Custom tuning

Need it tuned for your documents? Get in touch: bevinalpaca@gmail.com

## Licence

Code and weights are released under the [Apache License 2.0](https://github.com/BevinV/myna-ocr/blob/main/LICENSE). Third-party code and data are listed in [NOTICE](https://github.com/BevinV/myna-ocr/blob/main/NOTICE) and [DATA.md](https://github.com/BevinV/myna-ocr/blob/main/DATA.md).
