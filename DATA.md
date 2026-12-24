# Training data

This file lists every source the data-building code in `recdata/`, `mathdata/`, `detector/` and
`train/` fetches or reads, with its licence. The goal is training data that is safe for
commercial use. Benchmark data is used for evaluation and decontamination; the one known overlap
with training data is described under Decontamination.

Each licence is given as its publisher states it (dataset card, repository or archive).

## Sources

| Source | Used for | Code | Licence |
|---|---|---|---|
| FinePDFs (`HuggingFaceFW/finepdfs`) | Text for synthetic lines, vocabulary, lexicons, character LM | `recdata/fetch_text.py`, `tools/build_*` | ODC-By 1.0 (dataset). The underlying documents are web PDFs collected by Common Crawl. |
| Common Crawl PDFs, located through FinePDFs metadata | Printed pages with exact line geometry for the detector; real printed lines for the Chinese / Japanese and world-script readers | `detector/ccfetch.py`, `detector/print_pages.py` | Common Crawl terms of use. The documents remain their authors' copyright; only line geometry, line images with their text, and degraded renders are derived from them; no documents are redistributed. |
| DocLayNet v1.2 (`ds4sd/DocLayNet`) | Real printed lines from text layers (since 1.1.0 also cut by Myna's own line detector), orientation / refine / geometry data, WordGraph layout pages, real pages for the formula detector | `recdata/real_lines.py`, `train/orient_data.py`, `train/refine_data.py`, `train/geo_targets.py`, `train/train_wordgraph.py` | CDLA-Permissive-1.0 |
| PubTables-1M | WordGraph / TabNet table structure; table pages without formulas for the formula detector | `train/train_wordgraph.py` (records built outside this repository) | CDLA-Permissive-2.0, as published. |
| FinTabNet.c (the PubTables-1M authors' cleaned FinTabNet) | WordGraph / TabNet table structure; table pages without formulas for the formula detector | `train/train_wordgraph.py` (records built outside this repository) | CDLA-Permissive-1.0, as published for the original FinTabNet. |
| Wikisource (proofread `Page:` transcriptions) and Wikimedia Commons scans | Real scanned print lines, labelled by alignment | `recdata/wikisource.py`, `wikisource_align.py`, `wikisource_anchor.py` | Transcription text: CC BY-SA (attribution required: page title and URL are kept with each record). Scans: public-domain works on Commons. |
| Library of Congress "By the People" | Handwritten / historical lines, labelled by alignment | `recdata/btp_prep.py` | Public domain (transcriptions and images of public-domain items; items after 1929 are skipped) |
| US National Archives, Revolutionary War pension files (Citizen Archivist transcriptions) | Handwritten lines, labelled by alignment | (packs built outside this repository) | Transcriptions: CC0, as published. Images: US federal records, public domain. |
| GNHK (GoodNotes Handwriting Kollection) | Handwriting line geometry for the detector | `detector/pages.py` (`gnhk`) | CC BY 4.0, as published for GNHK; read from a Hugging Face re-upload (`aryaman27/goodnotes-handwritten-dataset`). |
| school_notebooks EN / RU (`ai-forever`) | Handwritten lines, detector geometry | `recdata/hand_lines.py`, `detector/pages.py` (`nb_EN`, `nb_RU`) | MIT, as published. |
| Digital Peter (`ai-forever/Peter`) | Handwritten lines, detector geometry | `recdata/hand_lines.py`, `detector/pages.py` (`peter`) | MIT, as published. |
| Teklia NorHand v3, Belfort, POPP line sets (`Teklia/NorHand-v3-line`, `Teklia/Belfort-line`, `Teklia/POPP-line`) | Handwritten lines | `recdata/hand_lineimg.py` (only these three repositories are accepted) | CC BY 4.0, as published. |
| cBAD 2019, READ 2016 (PAGE XML) | Detector line geometry | `detector/pages.py` (`pagexml:`) | CC BY 4.0 |
| arXiv papers via Common Pile v0.1 | Math corpus: formulas and paragraphs typeset for GlyphTree and the scanned-math detector; since 1.1.0 also real pages of CC BY papers for the formula detector | `mathdata/corpus.py` | Per paper: only CC BY, CC BY-SA, CC0 or public-domain-mark papers are used (`licence_ok` is enforced per record; each record keeps its paper id and licence). |
| Google Fonts (`google/fonts`) | Rendering synthetic lines | `recdata/fetch_fonts.py`, `fetch_fonts_extra.py` | SIL OFL 1.1, Apache 2.0 or Ubuntu Font Licence (per family; the manifest records each file's licence directory) |
| System fonts found by `fc-list` | Rendering synthetic lines (added to the Google Fonts) | `recdata/synth_lines.py`, `recdata/codes.py` | Whatever is installed on the build machine. No font files are distributed. |
| TeX fonts and packages (Computer Modern, Latin Modern, newtx, newpx, STIX2, Libertinus, Fourier, ...) | Typesetting math crops | `mathdata/typeset.py` | Only rendered images are used. Font licences (OFL, GUST, LPPL, public domain) vary per package. |
| KaTeX 0.16.22 (vendored in `mathdata/katex/`) | LaTeX to MathML for labels and checks | `mathdata/katexpy.py` | MIT |

## Benchmark data (evaluation only)

OmniParseBench (`datalab-to/omni_parse_bench`, per-source licences) is used to evaluate the
system (`tools/`) and to decontaminate training data.

## Decontamination

- **Text (FinePDFs).** `recdata/fetch_text.py` builds 24-character shingles from every string in
  the benchmark's gold tests (NFC, whitespace removed, lower case). A document that shares any
  shingle, sampled every 4 characters (so any common run of 27 or more characters is found), is
  dropped. Without the benchmark gold the script stops rather than run unfiltered.
- **Detector pages (Common Crawl).** `detector/print_pages.py` skips pages that share a shingle
  with the gold in the same way.
- **Math.** `mathdata/corpus.py` skips every arXiv paper the benchmark's pages come from
  (`mathdata/opb_arxiv_ids.txt`). With `--opb_gold`, it also drops formulas that render to the
  same symbol sequence as a benchmark equation. That guard is off by default.
- **Layout.** `train/train_wordgraph.py --exclude` drops listed page hashes and documents.
- **Library of Congress By the People.** The benchmark's handwriting suite includes 25 pages of the
  Carrie Chapman Catt Papers, a By the People campaign the recognizer data also uses. The builder of
  the 0.1.0 models had no exclusion list: 2 of those 25 pages contributed 7 training lines (of about
  383,000 By the People lines), and 157 other pages of the same 20 letters contributed 2,060 lines (same
  writers, not benchmark pages). The released scores on the two overlapping pages equal the reference
  system's, so at most 2 tests (under 0.01 headline points) can be affected directly. `recdata/btp_prep.py` now skips every
  page of the 20 benchmark items (`recdata/benchmark_btp_items.txt`).
- **Not decontaminated:** Wikisource and DocLayNet lines (no benchmark gold is drawn from either, but
  no check is run).

Known limitation: a 24-character shingle cannot match gold strings shorter than 24 characters.
