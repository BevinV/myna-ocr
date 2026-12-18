# Benchmarks: Myna OCR vs Indra OCR 1.2.0

Both systems run **CPU only**. Indra OCR 1.2.0 (released 2026-11-24) runs with its defaults (math on). Every number on
this page comes from paired comparisons on the same pages: **sig** = the 95% bootstrap interval excludes zero, **tie** =
it does not. Wins, ties and losses are all shown.

## At a glance

| Axis | Indra OCR 1.2.0 | Myna m1tk | Verdict |
|---|---:|---:|---|
| OmniParseBench 1.7.0 headline | 78.8 | **82.9** | Myna +4.1 [+2.8, +5.4], sig |
| OPB handwriting tag | **35.0** | 31.6 | Indra, sig |
| ODB English text / formulas / reading order | | | Myna, all sig |
| ODB overall text / Chinese / mixed / table structure | | | ties |
| ODB table TEDS | **57.8** | 51.2 | Indra, sig |
| olmOCR-bench overall | 67.4 | 67.6 | tie |
| olmOCR arXiv math / long tiny text | | | Myna, sig |
| olmOCR old-scans math | **29.5** | 12.7 | Indra, sig |
| Neural weights (stored float) | 16,907,107 | **11,068,849** | Myna 35 % smaller |
| Throughput, 1 / 4 / 8 workers (i7-10700K, p/s) | 1.04 / 2.45 / 2.38 | **1.62 / 5.27 / 6.98** | Myna 1.6x / 2.2x / 2.9x (vs Indra's default, math on) |

Both systems run on CPU only. Indra 1.2.0 runs with its defaults (math on); its own changelog reports 78.9 on OPB 1.7.0 and we reproduce 78.8 (78.83).

## OmniParseBench 1.7.0

Dataset `datalab-to/omni_parse_bench` commit `c7afc687` (2,937 pages; page files and gold byte-identical to the earlier pin `1045c429`). Indra 1.2.0 was run through OPB 1.7.0's own `indra-ocr` system (served revision v1.2.0, mode auto, math on, furniture on, dpi 200). Myna's predictions were graded with the same scorer; the comparison is `opb compare` (paired by document, 1,000 draws). Gap shown as Myna − Indra in points.

| Row | Indra 1.2.0 | Myna m1tk | Myna − Indra | 95% CI | Docs | Verdict |
|---|---:|---:|---:|---|---:|---|
| **Headline** (mean of text / tables / layout) | 78.8 | 82.9 | +4.1 | [+2.8, +5.4] | 2343 | **Myna, sig** |
| text | 67.9 | 73.7 | +5.7 | [+4.0, +7.7] | 1791 | **Myna, sig** |
| tables | 75.9 | 82.8 | +6.9 | [+3.7, +10.1] | 591 | **Myna, sig** |
| layout | 92.6 | 92.2 | -0.5 | [-1.8, +0.9] | 632 | tie (n.s.) |

**Tags with a significant difference** (all 143 tags were compared):

| Row | Indra 1.2.0 | Myna m1tk | Myna − Indra | 95% CI | Docs | Verdict |
|---|---:|---:|---:|---|---:|---|
| math | 63.9 | 79.3 | +15.4 | [+10.7, +20.1] | 532 | **Myna, sig** |
| rotated | 63.8 | 79.2 | +15.4 | [+6.7, +23.9] | 153 | **Myna, sig** |
| multi_column | 73.3 | 79.5 | +6.1 | [+3.6, +8.9] | 635 | **Myna, sig** |
| table | 78.6 | 83.8 | +5.2 | [+2.6, +7.7] | 875 | **Myna, sig** |
| eng | 76.0 | 79.9 | +3.9 | [+2.1, +5.7] | 1612 | **Myna, sig** |
| Latn | 75.4 | 78.6 | +3.2 | [+1.6, +5.0] | 1816 | **Myna, sig** |
| handwriting | 35.0 | 31.6 | -3.4 | [-5.1, -1.6] | 172 | **Indra, sig** |

**Suites with a significant difference** (22 suites):

| Row | Indra 1.2.0 | Myna m1tk | Myna − Indra | 95% CI | Docs | Verdict |
|---|---:|---:|---:|---|---:|---|
| olmo_arxiv_math | 71.3 | 89.7 | +18.4 | [+16.7, +20.2] | 514 | **Myna, sig** |
| tables_derived | 79.1 | 86.4 | +7.3 | [+4.2, +10.2] | 475 | **Myna, sig** |
| multiling_finepdfs | 86.8 | 82.0 | -4.9 | [-7.9, -1.7] | 92 | **Indra, sig** |
| olmo_old_scans_math | 40.7 | 21.3 | -19.3 | [-30.8, -4.5] | 5 | **Indra, sig** |

## OmniDocBench v1.5 (1,355 pages)

Paired page-level bootstrap. For edit distances lower is better; for TEDS higher is better.

| Row | Indra 1.2.0 | Myna m1tk | Diff | 95% CI | Pages | Verdict |
|---|---:|---:|---:|---|---:|---|
| text | 0.1612 | 0.1529 | -0.0083 | [-0.0179, +0.0013] | 1290 | tie (n.s.) |
| text_en | 0.0951 | 0.0742 | -0.0209 | [-0.0341, -0.0078] | 609 | **Myna, sig** |
| text_zh | 0.1928 | 0.1943 | +0.0015 | [-0.0123, +0.0154] | 587 | tie (n.s.) |
| text_mixed | 0.3914 | 0.4040 | +0.0126 | [-0.0336, +0.0578] | 94 | tie (n.s.) |
| formula | 0.5003 | 0.2777 | -0.2227 | [-0.3431, -0.1067] | 190 | **Myna, sig** |
| TEDS | 0.5309 | 0.4808 | -0.0501 | [-0.0864, -0.0138] | 351 | **Indra, sig** |
| TEDS_s | 0.6294 | 0.6222 | -0.0072 | [-0.0495, +0.0344] | 351 | tie (n.s.) |
| order | 0.1544 | 0.1087 | -0.0456 | [-0.0577, -0.0341] | 1290 | **Myna, sig** |

ODB's own aggregate numbers:

| Metric | Indra 1.2.0 | Myna m1tk |
|---|---:|---:|
| text_ed | 0.1612 | 0.1529 |
| text_ed_en | 0.0951 | 0.0742 |
| text_ed_zh | 0.1928 | 0.1943 |
| text_ed_mixed | 0.3914 | 0.4040 |
| formula_ed | 0.4738 | 0.3577 |
| table_teds | 57.7918 | 51.1612 |
| table_teds_s | 67.4725 | 65.2806 |
| table_ed | 0.3218 | 0.3745 |
| order_ed | 0.1544 | 0.1087 |

## olmOCR-bench

| Split | Indra 1.2.0 | Myna m1tk | Diff | 95% CI | Verdict |
|---|---:|---:|---:|---|---|
| headline(7) | 62.83 | 62.96 | +0.13 | [-1.58, +1.79] | tie (n.s.) |
| arxiv_math | 62.35 | 72.39 | +10.04 | [+7.46, +12.66] | **Myna, sig** |
| old_scans_math | 29.48 | 12.66 | -16.81 | [-24.20, -10.10] | **Indra, sig** |
| table_tests | 76.81 | 74.36 | -2.45 | [-6.97, +2.01] | tie (n.s.) |
| old_scans | 28.33 | 28.52 | +0.19 | [-2.68, +3.11] | tie (n.s.) |
| headers_footers | 89.47 | 90.13 | +0.66 | [-2.36, +3.64] | tie (n.s.) |
| multi_column | 76.24 | 78.51 | +2.26 | [-0.11, +4.70] | tie (n.s.) |
| long_tiny_text | 77.15 | 84.16 | +7.01 | [+0.74, +13.10] | **Myna, sig** |

## Speed

300 OPB pages (fixed seed), one single-threaded worker per process, all workers loaded and warmed before the clock starts; interleaved runs in one session. Indra capped to 1 thread per worker (ORT intra/inter-op 1, OpenCV 1, threadpoolctl 1).

| Workers | Indra 1.2.0 math on (default) | Indra 1.2.0 math off | Myna m1tk | vs Indra on | vs Indra off |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.04 | 1.57 | **1.62** | 1.55x | 1.03x |
| 4 | 2.45 | 3.80 | **5.27** | 2.15x | 1.39x |
| 8 | 2.38 | 3.66 | **6.98** | 2.93x | 1.91x |

Pages per second. Myna keeps its math reader on in every row. For reference, m1d (previous build) in the same session: 1.67 / 5.43 / 7.20 p/s (m1tk is ~3 % slower).

**Per-worker CPU check (8 workers).** Sampled every 5 s from /proc utime+stime of each pool worker, corrected for the idle `resource_tracker` child. (The raw log printed each block under the next run's header because the sampler buffered its writes; the mapping was recovered from sample counts.) Indra 1.2.0 math on: ~99 % busy per worker, 1 thread each, at 8 workers. Myna m1tk: ~95 %. Indra's throughput is flat from 4 to 8 workers (2.45 -> 2.38 p/s) even though its workers are fully busy: each worker runs ~2x slower when eight share this CPU's memory and cache. This is a property of this machine; on other hardware the scaling differs (on a Core Ultra 7 265K's efficiency cores, Indra 1.1.2 out-scaled an earlier Myna build), so speed claims should name the CPU.


Note on the two ODB tables: the first is ODB's official aggregation; the paired table averages per page over the pages both systems have (so e.g. formula 0.5003 vs 0.4738 for Indra). The verdicts come from the paired table.

## Model size

Stored learned weights (float ONNX initializers and constants), counted the same way for both systems:

| System | Neural weights |
|---|---:|
| Myna OCR (mynan21m1tk) | **11,068,849** |
| Indra OCR 1.2.0 | **16,907,107** |

Indra 1.2.0 also ships n-gram language-model tables (8,836,846 float values); Myna's language data are integer
tables. Neither is counted above.

## Caveats, and where Indra 1.2.0 still leads

- ODB and olmOCR were run with our own runners (same runner and HTML -> Markdown conversion for both systems), not an official leaderboard submission.
- Speed is one machine (i7-10700K); on other CPUs the scaling differs.
- Myna's handwriting reader was trained partly on non-commercial data (Bentham); the system is a non-commercial research build.
- Indra 1.2.0 still leads on handwriting, ODB tables (TEDS and table edit distance) and olmOCR old-scans math.

## Check the numbers yourself

The predictions and per-test scores of both systems on all three benchmarks are kept, including the OPB 1.7.0 run
folders. They are available on request, so `opb grade` and `opb compare` can be run on them independently.
