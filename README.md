# NIFTY Index Options: Pricing, Implied Volatility and Dynamic Delta Hedging

How much does more frequent delta rebalancing reduce the risk of a hedged NIFTY option position, and
when do transaction costs outweigh the gain? This repository contains the data pipeline, pricing and
implied-volatility engines, hedging simulation and research paper that address the question with
one-minute option data for 2024 to mid-2026, with the main comparisons tested once on a
pre-specified holdout.

On the 78-day holdout, hourly rebalancing reduced the gross standard deviation of discounted hedging
P&L relative to a static hedge by 19.7–45.0% in all eight at-the-money cells. Beyond hourly, gross SD
changed by at most 1.28 index points between adjacent schedules, and no such difference was
significant after Holm adjustment. At hypothetical one-way costs of 5 and 10 bp, 15-minute hedging
had a higher net root-mean-square error than 30-minute hedging in every cell.

**[Research paper (PDF)](reports/research_report.pdf)** · [Markdown edition](reports/research_report.md) ·
[Methodology notes](docs/methodology.md) · [Reproducibility guide](docs/reproducibility.md) ·
[Holdout evaluation report](reports/hedging_holdout.md)

![Holdout effect sizes for the eight primary at-the-money cells: reduction in gross SD from hourly versus static rebalancing, and the net-RMSE penalty of 15- versus 30-minute rebalancing at 5 and 10 bp](reports/figures/publication/fig_readme_summary.png)

*Holdout estimates for the eight primary cells (horizons of 1, 2, 3 and 5 trading days; calls and
puts) with unadjusted 95% paired moving-block bootstrap intervals. Panel A shows the reduction in
gross SD from static to hourly rebalancing in index points (development estimates in grey); panel B
shows the net-RMSE difference between 15- and 30-minute rebalancing.*

## Key results

Five comparisons were fixed before the holdout was evaluated, each over the same eight at-the-money
cells with Holm adjustment within the family.

| Comparison (finer − coarser) | Holdout differences (index points) | Holm-significant | Result |
| :--- | ---: | ---: | :--- |
| Gross SD, 60 min − static | −26.39 to −5.05 | 8 / 8 | replicated |
| Gross SD, 30 min − 60 min | −1.28 to −0.31 | 0 / 8 | inconclusive |
| Gross SD, 15 min − 30 min | −1.01 to +0.05 | 0 / 8 | inconclusive |
| Net RMSE at 5 bp, 15 min − 30 min | +0.75 to +5.97 | 8 / 8 | replicated |
| Net RMSE at 10 bp, 15 min − 30 min | +3.17 to +13.59 | 8 / 8 | replicated |

Thirty-minute rebalancing had a lower gross SD than hourly rebalancing in all eight cells, and
15-minute rebalancing a lower gross SD than 30-minute rebalancing in seven of eight. Hedging
effectiveness, the variance reduction relative to the unhedged option, was 0.902–0.943 at hourly or
finer frequency. The short holdout limits the precision of these comparisons; the inconclusive ones
do not establish that the schedules are equivalent, and no optimal frequency is implied. A higher
net RMSE measures a larger expected squared hedging error, not a trading loss: the figures describe
hedging risk on completed paths with a theoretical index hedge, not trading or profitability results.

## Data and method

The study uses two Kaggle archives of NIFTY option minute bars: full strike chains for 2024
([Senthil](https://www.kaggle.com/datasets/senthilkumarvaithi/historical-nifty-options-2024-all-expiries))
and the three nearest expiries within ten strikes of the money for January 2025 to July 2026
([Rahul/Dhan](https://www.kaggle.com/datasets/rahultr1/nifty-options-weekly-1min-2025-01-01-to-2026-07-25)).
In all, 70,991,605 raw rows reconcile exactly to 70,514,807 canonical rows and 476,798 quarantined
rows. Expiry dates come from official NSE contract files, including later exchange realignments.
Neither archive contains futures, and the raw archives are not redistributed.

Implied volatilities are recovered from put-call parity forwards that exclude the option's own
strike, using Treasury-bill rates known at the time. A value counts as reliable only if the full
width between the implied volatilities at the observed price minus and plus half a tick (0.025
points) is at most one volatility point, and if the forward's own uncertainty moves it by at most one
volatility point; 37,593,857 values qualify. Each long option is hedged with a fractional position in the spot index under
static, daily, 60-, 30- and 15-minute schedules on identical paths. A decision for the bar labelled
15:15, for example, is taken at 15:16 IST with information available by then, and the trade fills at
the close of the first valid bar between 15:17 and 15:21.
A self-financing cash account and hypothetical costs of 0–10 bp complete the accounting.

Inference uses a paired moving-block bootstrap over entry dates. Design choices were made on
development data (32,786 completed path configurations), then frozen and hash-verified before the
single holdout run. The holdout was not untouched: it had been inspected for data quality, and two of
its days entered an implied-volatility threshold calibration. No hedging statistic had been computed
on it. Of 5,064 initiated holdout configurations, 3,896 (76.9%) could be completed.

## Installation and quick start

Requirements:

- Python 3.11 or later (tested with 3.14.10).
- pandoc 3 or later, to build the report.
- For the PDF only, pdfLaTeX from TeX Live with the packages listed in the
  [reproducibility guide](docs/reproducibility.md#1-environment).

```bash
git clone https://github.com/ankitraj-23/nifty-options-pricing-hedging.git
cd nifty-options-pricing-hedging
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,store,pricing,figures]"
.venv/bin/python -m pytest                                    # real-data tests skip without the archives

PYTHONPATH=src .venv/bin/python -m publication.build --no-pdf # Markdown edition only (pandoc, no LaTeX)
PYTHONPATH=src .venv/bin/python -m publication.build          # Markdown and PDF
PYTHONPATH=src .venv/bin/python -m publication.checks         # links, headline values, integrity
```

```python
from pricing.black_scholes import price          # PYTHONPATH=src
price(100, 100, 1.0, 0.05, 0.0, 0.20, "call")    # 10.450583572185565
```

## Reproducibility

- **From committed results.** The report build needs no market data. It verifies the digests of the
  frozen holdout result and manifests, then regenerates the paper, its tables and figures from the
  saved JSON in about ten seconds. The committed outputs are reproduced byte for byte with pandoc
  3.11 and pdfTeX 1.40.29, the only toolchain tested here. Other pandoc 3.x versions are expected
  to produce the same content but may format citations, mathematics and tables differently.
- **From the archives.** With the two Kaggle archives and the official NSE contract lists, the
  datasets, implied volatilities and development experiments rebuild in about an hour; see the
  [reproducibility guide](docs/reproducibility.md).
- **Holdout.** The holdout was evaluated once. Its outputs are immutable, and the evaluation command
  refuses to run again.

## Limitations

- The hedge is a theoretical spot-index position rather than a futures position, and option prices
  are minute-bar last trades rather than executable quotes. Costs are hypothetical rates.
- Results are conditional on completed paths. Completion falls after large moves, and the P&L of
  broken paths is unknown.
- The holdout covers 78 trading days with overlapping paths, which limits the precision of the
  comparisons between intraday schedules.
- Implied volatilities use calendar time and parity-implied carry, which cannot be validated without
  futures. The 2025–26 archive covers only ten strikes either side of the money.

## Repository

```
src/data/          vendor readers, NSE expiry calendar, canonical Parquet store, quality flags
src/pricing/       Black–Scholes, Greeks, binomial and Monte Carlo pricing, numerical validation
src/iv/            rates, parity forwards, implied-volatility solver and analysis
src/hedging/       hedging engine, ledger, statistics, multiplicity control, holdout protection
src/publication/   research report, summary figures and consistency checks (saved results only)
reports/           research paper, stage reports, JSON results, figures; reports/paper/ holds the source
docs/              methodology notes and reproducibility guide
data/reference/    committed official reference data (calendars, rates, provenance)
tests/             unit, synthetic, protocol and publication tests
```

| Stage reports | |
| :--- | :--- |
| [Holdout evaluation](reports/hedging_holdout.md) | single out-of-sample run with full statistical appendix |
| [Development hedging](reports/hedging_development.md) | development results, review and diagnostics |
| [Frozen protocol](reports/phase5_protocol.md) | design, metrics and holdout specification |
| [Implied volatility analysis](reports/implied_volatility_analysis.md) and [review](reports/implied_volatility_review.md) | historical implied volatility, skew and term structure |
| [Pricing validation](reports/pricing_model_validation.md) | numerical validation of the pricing models |
| [Dataset profile](reports/phase2b_dataset_profile.md), [expiry audit](reports/expiry_calendar_audit.md), [data audit](reports/data_foundation_audit.md) | data construction |
| [Project record](PROJECT_STATUS.md) | decisions, digests and validation history |

Author: Ankit Raj (independent research).
