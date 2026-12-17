# Reproducibility

This repository supports three different activities. They have different requirements and must not
be confused:

| | Activity | Needs market data | Typical time |
| :--- | :--- | :--- | :--- |
| **A** | Regenerate the consolidated report and figures from committed aggregate outputs | no | ~10 s |
| **B** | Rebuild the research inputs and the development experiments from the external archives | yes | ~1 h |
| **C** | The single holdout evaluation | — | was run once; **must not be repeated** |

No standard workflow in this repository executes the holdout evaluation. Commands below are run from
the repository root.

## 1 Environment

| Item | Tested | Declared |
| :--- | :--- | :--- |
| Python | 3.14.10 (Linux x86-64) | `>=3.11` in `pyproject.toml`; other versions are untested |
| numpy / scipy / pyarrow | 2.5.5 / 1.18.1 / 26.0.1 | extras `store`, `pricing` |
| matplotlib | 3.11.2 | extra `figures` (report figures) |
| pytest / mpmath | 9.2.0 / 1.4.1 | extra `dev` |
| pandoc | 3.11 (reference) | `>=3.0`, system tool, required for both report editions (activity A) |
| pdfTeX | 1.40.29, TeX Live 2026 (reference) | system tool with `pdflatex.fmt`, required for the PDF only |

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,store,pricing,figures]"     # research code and tests
.venv/bin/pip install -e ".[report]"                        # report layer (matplotlib only)
```

The report layer needs no Python package beyond matplotlib. Its external tools are pandoc (Markdown
and LaTeX conversion with citeproc) and, for the PDF, `pdflatex` with its format file and these LaTeX
packages: `XCharter`, `mathdesign`, `beramono`, `microtype`, `titlesec`, `fancyhdr`, `caption`,
`float`, `placeins`, `needspace`, `booktabs`, `longtable`, `etoolbox`, `hyperref`, `xurl`, `amsmath`,
`bookmark` (TeX Live collections `fontsrecommended`, `fontsextra` and `latexextra` provide them). The
build checks pandoc's version, the format file and every package before compiling and names whatever
is missing; `--no-pdf` needs pandoc only. Python modules are run
with `PYTHONPATH=src`, because the repository root contains a `data/` directory that would otherwise
shadow the `data` package.

Measured hardware for the runtimes below: Intel Core i7-13620H (16 logical CPUs), 16 GB RAM, Linux.

## 2 A — Reproduce the published report from committed aggregates

```bash
PYTHONPATH=src .venv/bin/python -m publication.build           # figures + Markdown + PDF (~10 s)
PYTHONPATH=src .venv/bin/python -m publication.build --no-pdf  # without LaTeX
PYTHONPATH=src .venv/bin/python -m publication.checks          # links, values, hygiene, integrity
```

The build:

1. verifies the SHA-256 digests of `reports/hedging_holdout.json`,
   `reports/hedging_development.json`, both hedging manifests and `reports/phase5_protocol.md`, and
   stops if any differs;
2. reads only committed JSON in `reports/` (no Parquet, no archive, no holdout code path);
3. writes `reports/figures/publication/*.{pdf,png}`, `reports/research_report.md` and
   `reports/research_report.pdf`.

The editable source is [`reports/paper/research_report.src.md`](../reports/paper/research_report.src.md).
Every table and almost every empirical number in it is a placeholder filled from JSON by
[`src/publication/values.py`](../src/publication/values.py). The numbers still written literally are
model and protocol constants (cost grid, block lengths, thresholds), calendar facts and a few
data-construction counts; `tests/test_publication.py` checks each of these against the stage report
that records it or recomputes the qualitative statements ("in all eight cells") from the JSON. Two
legacy outputs, `reports/pricing_model_validation.json` and `reports/iv_solver_validation.json`,
predate the strict-JSON convention and contain `NaN` tokens for undefined statistics; they are read
with Python's permissive parser and never rewritten, while every other input must be strict JSON.
The bibliography is [`reports/paper/references.bib`](../reports/paper/references.bib) and the LaTeX
preamble [`reports/paper/preamble.tex`](../reports/paper/preamble.tex).

**What is reproduced, and how exactly.** With the reference toolchain (pandoc 3.11, pdfTeX 1.40.29)
the build reproduces the committed Markdown byte for byte and the PDF byte for byte (timestamps are
fixed with `SOURCE_DATE_EPOCH`). Only this toolchain has been tested here. Other pandoc 3.x versions are
expected to produce the same content (numbers, sections, figures, tables and references) but may
format citations, mathematical markup and tables differently, and this is not guaranteed; such output
should be checked semantically (`publication.checks.semantic_report`), not byte for byte. An
independent review environment reported that pandoc 3.1.11.1 built the Markdown edition, with
different citation, mathematics and table formatting. The tests distinguish four situations: no pandoc (clear error), pandoc without LaTeX
(Markdown builds; the PDF step names the missing tool), an incomplete LaTeX installation (the missing
format file, package or font is named and the original pdflatex output is preserved), and the
reference toolchain (exact comparison).

The earlier stage reports can also be regenerated from their JSON without market data, for example
`PYTHONPATH=src .venv/bin/python -m hedging.report_holdout`.

Headline values reproduced by activity A include 70,991,605 raw and 70,514,807 canonical
observations, 37,593,857 reliable implied volatilities, and the holdout results summarised in the
[README](../README.md).

## 3 B — Rebuild inputs and development experiments

### 3.1 External data

| Input | Source | Location (git-ignored) |
| :--- | :--- | :--- |
| Rahul (Dhan) one-minute options, 2025-01-01 to 2026-07-24 | Kaggle, [`rahultr1/nifty-options-weekly-1min-2025-01-01-to-2026-07-25`](https://www.kaggle.com/datasets/rahultr1/nifty-options-weekly-1min-2025-01-01-to-2026-07-25) | `data/raw/rahul/nifty-options-weekly-1min-2025-01-01-to-2026-07-25.zip` |
| Senthil one-minute options and index bars, 2024 | Kaggle, [`senthilkumarvaithi/historical-nifty-options-2024-all-expiries`](https://www.kaggle.com/datasets/senthilkumarvaithi/historical-nifty-options-2024-all-expiries) | `data/raw/senthil/historical-nifty-options-2024-all-expiries.zip` |
| NSE F&O UDiFF bhavcopies (official contract lists, Rahul dates) | `https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip` | `data/reference/nse_udiff_cache/` |
| RBI T-bill auction releases, BIS policy rate | see [`data/reference/RATE_SOURCES.md`](../data/reference/RATE_SOURCES.md) | parsed values committed in `data/reference/` |

The vendor archives are third-party datasets subject to the terms on their Kaggle pages; they are not
redistributed here, and the archives are never modified or extracted in place. Recorded SHA-256
digests (checked before and after every build):

| Archive | SHA-256 |
| :--- | :--- |
| Rahul | `05d6adb6cfa9d66433101930658b723fcf97f85b17357d2be16f331fca138626` |
| Senthil | `14b8bbe6b04869ee12f029b71cb3e2aabb52ebf7cafdf92c023a9fad28b1ecef` |

```bash
sha256sum data/raw/*/*.zip
```

Committed reference data (no download needed): the NSE expiry listings and realignments, the trading
holiday calendar, the bhavcopy ledger with URL and SHA-256 per date
(`data/reference/nse_udiff_provenance.csv`), Rahul trade dates, and the parsed rate series.

The Rahul store build needs one official contract list per Rahul trade date in
`data/reference/nse_udiff_cache/probes/`. Create it online with `python -m data.expiry_audit`
(downloads each bhavcopy and checks its SHA-256 against the committed ledger) or offline with
`python -m data.expiry_audit --import-dir DIR`, where `DIR` holds the official
`BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip` files. The build never downloads and fails closed,
naming any missing file.

### 3.2 Pipeline

```bash
PYTHONPATH=src .venv/bin/python -m data.expiry_audit            # official calendar audit (uses the NSE cache)
PYTHONPATH=src .venv/bin/python -m data.build_store rahul       # ~6 min, ~0.9 GB peak RSS
PYTHONPATH=src .venv/bin/python -m data.build_store senthil     # ~13 min, ~1.1 GB peak RSS
PYTHONPATH=src .venv/bin/python -m data.dataset_profile         # ~5 min -> reports/phase2b_dataset_profile.*
PYTHONPATH=src .venv/bin/python -m pricing.experiments          # ~10 min, 12 workers (synthetic inputs)
PYTHONPATH=src .venv/bin/python -m pricing.report
PYTHONPATH=src .venv/bin/python -m iv.validation                # ~50 s, synthetic
PYTHONPATH=src .venv/bin/python -m iv.build senthil rahul       # ~47 s wall, 8 workers, ~2.1 GB output
PYTHONPATH=src .venv/bin/python -m iv.analysis                  # ~55 s
PYTHONPATH=src .venv/bin/python -m iv.review                    # ~40 s
PYTHONPATH=src .venv/bin/python -m iv.report
PYTHONPATH=src .venv/bin/python -m hedging.synthetic            # ~5 s
PYTHONPATH=src .venv/bin/python -m hedging.experiment rahul senthil   # ~2 min, 4 workers (development dates only)
PYTHONPATH=src .venv/bin/python -m hedging.stats                # ~2 min, incl. multiplicity (B = 10,000)
PYTHONPATH=src .venv/bin/python -m hedging.reconcile            # ~3 min
PYTHONPATH=src .venv/bin/python -m hedging.review               # ~1 min
PYTHONPATH=src .venv/bin/python -m hedging.audit                # ~2 min
PYTHONPATH=src .venv/bin/python -m hedging.decompose            # ~3 min
PYTHONPATH=src .venv/bin/python -m hedging.report
```

`python -m iv.rate_sources` re-fetches the RBI and BIS pages (about 4 minutes, rate-limited); the parsed
rates are committed, so this step is optional. The store builds, IV partitions and development
simulations are deterministic: re-running them reproduces the committed aggregates (store rebuilds and
forced IV recomputation were verified byte-identical during development).

**Caution.** Re-running `hedging.experiment`, `hedging.synthetic`, `hedging.stats`, `hedging.review`,
`hedging.reconcile` or `hedging.freeze` rewrites development results or the candidate manifest, all of
which are hashed in the authorisation manifest. Any change to those files
breaks the integrity checks of activity A. Run these steps in a separate clone if the aim is to
verify, not to replace, the committed results.

### 3.3 Tests

```bash
.venv/bin/python -m pytest                                   # full suite
.venv/bin/python -m pytest tests/test_publication.py         # report layer only
```

Without the archives and local stores, real-data tests skip and name the missing input; synthetic,
protocol and publication tests run. No test executes the real holdout evaluation: the holdout tests
use synthetic markets in temporary directories, and the command itself refuses to run because its
outputs exist.

## 4 C — Provenance of the single holdout evaluation

The holdout (Rahul trade dates 2026-04-01 to 2026-07-24) was evaluated once, on 2026-12-17, with

```bash
PYTHONPATH=src python -m hedging.holdout --confirm-single-holdout-evaluation
```

after an independent review authorised the frozen candidate manifest. The command verified the
protocol, every material code and reference file, the configuration, statistical rules, data
boundaries and development results against `reports/hedging_development_final.json` before running.

| Item | Value |
| :--- | :--- |
| Frozen code and candidate manifest | commit `d67dd5e469f9e24f3b962ed9235641347871e2a3` |
| Authorisation (final manifest added) | commit `1b23872c031f62b2793b0e97486e573231aac1cf` |
| Reviewer declaration (manifest) | ChatGPT (AI code and statistical review), 2026-12-17 |
| Final manifest SHA-256 | `716e73d8ecec8c88f8bcfa69471ff3f2153cf4672c8f8895e50b087302a9ba30` |
| Holdout result SHA-256 | `d5a364b6d90d01fe7ce473a1f270e13ffcbb7e6aa2439c11e8c497f68b76f308` |
| Development result SHA-256 | `4303392530caa6cf5e45d7d2c117b1be0f2675d612cceb27b48f4785acd31c35` |
| Protocol SHA-256 | `8618f1881847b1158c7c42667e6d555eb79396d8c6c377a01b06db0b70a0dd0d` |
| Simulation / statistics runtime (saved) | 51.8 s / 2.8 s |

The command refuses to run once `reports/hedging_holdout.json` or `data/derived/hedging_holdout/`
exists, and any change to a material file would also make it refuse. The holdout results are
immutable evidence: they can be re-reported from JSON (activity A) but must not be recomputed.

## 5 Known limitations and troubleshooting

* `ModuleNotFoundError: No module named 'data.xxx'` or a wrong `data` package: run modules with
  `PYTHONPATH=src` from the repository root.
* `build failed: pandoc not found` / `pdflatex not found`: install pandoc ≥ 3 and a TeX Live
  distribution with the packages above, or use `--no-pdf` to build the Markdown edition only.
* `the pdflatex format file (pdflatex.fmt) is missing`: run `fmtutil-user --byfmt pdflatex` (or
  reinstall TeX Live), or use `--no-pdf`.
* `missing LaTeX packages or fonts: ...`: install the named packages (TeX Live collections
  `fontsrecommended`, `fontsextra`, `latexextra`), or use `--no-pdf`.
* `pdflatex exited ... without writing a log`: pdflatex could not start a run; the message includes
  its own output.
* `pdflatex` error `File 'binhex.tex' not found`: some TeX distributions ship `newtxmath` without
  this dependency; the preamble therefore uses `mathdesign` for mathematics.
* `IntegrityError: reports/... SHA-256 ... != recorded`: a frozen research output was modified.
  Restore it from version control; do not regenerate it.
* The Rahul store build stops with a missing-probe message: create the official contract-list cache
  as described in §3.1.
* Timings vary with machine load; measured values are from the hardware above.
