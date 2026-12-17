# NIFTY Options — Pricing, Implied Volatility & Dynamic Delta Hedging

Research stack for NIFTY index options built on 1-minute historical data.

> **Status: Phase 5A complete and independently reviewed (historical dynamic delta hedging on
> development data only: unhedged, static, daily, 60/30/15-minute index hedges; candidate
> methodological freeze prepared; holdout not evaluated), on top of Phase 4
> (historical IVs and surfaces), Phase 3 (European pricing models and Greeks) and the data phases
> (1, 2a, 2b).** See [PROJECT_STATUS.md](PROJECT_STATUS.md) for the full state,
> [reports/hedging_development.md](reports/hedging_development.md) for Phase 5A,
> [reports/implied_volatility_analysis.md](reports/implied_volatility_analysis.md) for Phase 4,
> [reports/pricing_model_validation.md](reports/pricing_model_validation.md) for the pricing-model
> validation and [reports/phase2b_dataset_profile.md](reports/phase2b_dataset_profile.md) for the data.

## Data

| Source | Kaggle | Coverage | Canonical rows |
| --- | --- | --- | --- |
| Rahul / Dhan | `rahultr1/nifty-options-weekly-1min-2025-01-01-to-2026-07-25` | 2025-01-01 .. 2026-07-24, 387 days, 3 nearest expiries, ATM±10 strikes | 15,324,047 of 15,504,535 |
| Senthil | `senthilkumarvaithi/historical-nifty-options-2024-all-expiries` | 2024, 245 days, 1,402 expiry×day files, full strike chains, + index minute bars | 55,190,760 of 55,487,070 |

17,224 unique physical contracts in total (7,031 Rahul + 10,579 Senthil − 386 seen in both: 2025
expiries that Senthil already traded in 2024).

Raw archives live in `data/raw/`, are **never modified or extracted**, and are **not committed**
(their SHA256 is checked before and after every build). Processed Parquet lives in
`data/processed/` (git-ignored, ~0.75 GB). **Neither archive contains NIFTY futures**; Senthil's
index bars are spot (volume always 0), Rahul has options only.

## The canonical store

```
data/processed/<source>/trade_date=YYYY-MM-DD/part-00000.parquet     canonical rows, one sorted file per day
data/processed/<source>/_quarantine/reason=<why>/trade_date=.../      rows read but not canonical
data/processed/<source>/_manifest.json                                written last; its absence = incomplete
```

Columns: `timestamp_utc, timestamp_ist, trade_date, expiry_date, contract_expiry, dte, strike,
option_type, open, high, low, close, volume, open_interest, spot, source, tradeable` plus
non-canonical `meta_*` (ATM label, vendor IV, expiry code, spot source, vendor spot, source file).
Bars are labelled by **minute start** (09:15 … 15:29 IST) in both sources.

**Contract identity** is `(contract_expiry, strike, option_type)` — never the ATM label.
`expiry_date` is **point-in-time**: the expiry NSE listed on that trade date, the only one that
may be used to price that observation. `contract_expiry` is **retrospective**: the expiry the
same contract finally settled on, following NSE realignments
(`data/reference/nse_expiry_realignments.csv`), used only to follow a contract across days. The
one realigned case in the data is Senthil's December-2025 quarterly: 6,760 rows dated 2024 with
`expiry_date=2025-12-24`, `contract_expiry=2025-12-30`, DTE measured to 2025-12-24.

**Spot.** Senthil: exact-minute join to the bundled index bars (100% matched; never filled).
Rahul: `spot` is the per-minute consensus (median vendor spot over traded rows — all traded rows
agree within 0.0085%); the vendor's own value is kept in `meta_source_spot`. Validated on all
387 days against NSE's put-call-parity forward (within ±0.5%).

**Quarantine, never silent deletion.** `raw = canonical + quarantined + rejected` holds exactly
for both sources (70,991,605 = 70,514,807 + 476,798 + 0). Rahul quarantine (180,488 rows, all
zero-volume): another index's rows mixed into the file (`foreign_underlying`, 39,798 — this is the
whole 10,800–67,100 "extreme strike" range), contracts NSE did not list that day (2,782), and
same-key duplicates (137,908). Senthil quarantine (296,310): same-key duplicates in 12 files on
2024-04-18/19 whose values conflict with no evidence to choose.

**Quality flags** (`data.quality`, computed at read time, never stored): `valid_price`,
`has_volume`, `spot_valid`, `in_regular_window`, `stale_suspect` (zero volume or vendor spot off
consensus), `at_tick_floor`, `volume_overflow_suspect`, and the *preliminary*
`iv_candidate` / `backtest_candidate`. Zero-volume bars repeat an earlier close (sometimes days
old) and are kept for the minute grid but are never fresh prices. Positive volume is a necessary,
not sufficient, condition for an execution.

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,store]"
#   tested with Python 3.14.10, pytest 9.2.0, pyarrow 26.0.1, numpy 2.5.5

.venv/bin/python -m pytest                                   # full suite

PYTHONPATH=src .venv/bin/python -m data.build_store rahul     # ~6 min, ~0.9 GB peak RSS
PYTHONPATH=src .venv/bin/python -m data.build_store senthil   # ~13 min, ~1.0 GB peak RSS
PYTHONPATH=src .venv/bin/python -m data.dataset_profile       # ~5 min -> reports/phase2b_dataset_profile.*
PYTHONPATH=src .venv/bin/python -m data.expiry_audit          # calendar audit (uses the local NSE cache)

# one physical contract's minute history, option + spot, across days
PYTHONPATH=src .venv/bin/python -m data.query rahul 2025-09-30 24800 CE --from 2025-09-22 --to 2025-09-30
```

Local inputs (git-ignored): the two Kaggle zips in `data/raw/`, and for the Rahul build one
official contract list per Rahul trade date in `data/reference/nse_udiff_cache/probes/`. Those are
created by `python -m data.expiry_audit` (downloads NSE bhavcopies and checks each SHA256 against
the committed ledger) or offline by `python -m data.expiry_audit --import-dir DIR` from saved
official `BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip` files. The build never downloads and
fails closed, naming any missing file. Without local data, all synthetic tests run and real-data
tests skip with the missing input in the reason. Rebuilds are atomic (staging → partial →
rename) and byte-identical.

```python
import datetime as dt
from data.query import contract_history          # PYTHONPATH=src

t = contract_history("rahul", dt.date(2025, 9, 30), 24800, "CE",
                     start=dt.date(2025, 9, 22), end=dt.date(2025, 9, 30))
fresh = t.filter(t["iv_candidate"])              # traded, non-stale, valid price and spot
print(t.num_rows, fresh.num_rows)               # 2624 2506 (7 days; vendor label ATM-10 -> ATM+4)

from data.canonical_store import open_store      # any pyarrow.dataset query, quarantine excluded
ds = open_store("data/processed/senthil")
print(ds.count_rows())                           # 55190760
```

## Pricing models (Phase 3)

`src/pricing/` implements European option pricing on a continuously dividend-paying index, directly
from the equations (SciPy only for the normal CDF and, in validation, quadrature):

| module | contents |
| --- | --- |
| `conventions` | notation; ACT/365F time to expiry between timezone-aware instants; expiry instant = point-in-time `expiry_date` at 15:30 IST (configurable, per-date overrides); bar valued at label + 1 minute; premium vs contract value |
| `black_scholes` | `price`, `call_price`, `put_price`, `d1_d2`, `forward`, `intrinsic_value`; scalar or vectorised; zero-maturity and zero-volatility limits; invalid inputs raise |
| `greeks` | `greeks()` (price + delta, gamma, vega, theta, rho in one pass) and per-Greek functions; internal units per 1.00 vol / per year / per 1.00 rate with `vega_per_vol_point`, `theta_per_calendar_day`, `rho_per_rate_point`; `NaN` at the expiry kink |
| `binomial` | Cox-Ross-Rubinstein tree, O(N) memory, risk-neutral probability checked |
| `monte_carlo` | exact-GBM terminal sampling: standard, antithetic (pair-level SE), control variate (`e^{-rT} S_T`, known mean `S e^{-qT}`; coefficient in-sample, from an independent pilot, or fixed); SE, 95% CI, seed, runtime; batched |
| `validation` | no-arbitrage bounds, put-call parity residual, quadrature reference price, finite-difference Greeks |
| `references` | published values from QuantLib's European option tests (pinned commit, SHA-256; cited there to Haug 1998) |
| `experiments`, `report` | numerical study -> `reports/pricing_model_validation.{json,md}`, `reports/figures/pricing/` |

```python
from pricing.black_scholes import price          # PYTHONPATH=src
from pricing.greeks import greeks, vega_per_vol_point

price(100, 100, 1.0, 0.05, 0.0, 0.20, "call")    # 10.450583572185565
g = greeks(24000, 24000, 30 / 365, 0.065, 0.012, 0.15, "CE")   # dict: price, delta, gamma, vega, theta, rho
vega_per_vol_point(g["vega"])                     # index points per 1 vol point
```

```bash
.venv/bin/pip install -e ".[dev,store,pricing,figures]"
PYTHONPATH=src .venv/bin/python -m pricing.experiments   # ~10 min, 12 workers -> reports/pricing_model_validation.json
PYTHONPATH=src .venv/bin/python -m pricing.experiments --only reproducibility,benchmarks,greek_review,price_precision,coverage,maturity_census,dataset,throughput,cv_bias
                                                          # review sections (~10 min), merged into the JSON
PYTHONPATH=src .venv/bin/python -m pricing.report        # figures + reports/pricing_model_validation.md
.venv/bin/python -m pytest tests/test_pricing_*.py       # pricing tests (dataset test skips without the stores)
```

Validation is against independent references: 54 published values from QuantLib's test suite
(52 within half a unit of their 4th decimal; the 2 others are published one unit high, shown by
quadrature), the task benchmark, quadrature of the lognormal payoff integral, a 50-digit (mpmath)
reference for every Greek (float64 Greeks agree to <= 3.4e-14 relative), finite differences, the
BSM PDE, the binomial-sum closed form and seeded statistical tests. Agreement of the tree and Monte Carlo with Black-Scholes measures numerical
error under shared assumptions; it is not evidence that the model prices NIFTY options well. All
experiment inputs (S = 24,000, r = 6.5%, q = 1.2%, volatilities) are synthetic and labelled.

## Implied volatility (Phase 4)

`src/iv/` recovers implied volatilities from minute closes with point-in-time inputs only:

| module | contents |
| --- | --- |
| `rate_sources`, `rates` | RBI 91/182/364-day T-bill auction cut-offs (press-release archive; URL + SHA-256 per release; yield convention verified per row; attribution and terms in `data/reference/RATE_SOURCES.md`) -> continuously compounded zero curve used from the day after release; BIS policy rate as a labelled proxy |
| `forwards` | put-call parity `F = K + (C - P)/D` from same-minute matched pairs, median of the 5 strikes nearest spot, **leave-one-strike-out** (no option prices itself), reliability by pair count and spread |
| `solver` | vectorised Black-76 IV on `(F, D)` through the Phase-3 engine: Manaster-Koehler start, bracket-safeguarded Newton with analytical vega, Brent fallback, float64-noise convergence, explicit statuses (bounds, bracket, invalid, `vega_too_small`) |
| `build` | IV for every `iv_candidate` row -> `data/derived/iv/<source>/trade_date=*/` (git-ignored, resumable, byte-reproducible, exact reconciliation), half-tick IV interval, `available_at_utc = label + 1 min` |
| `validation`, `analysis`, `report` | synthetic solver validation; vendor comparison, smiles, skew, term structure, surface, robustness -> `reports/implied_volatility_analysis.{json,md}`, `reports/figures/iv/` |
| `review`, `review_report` | pre-commit methodological review (holdout audit, delta conventions, carry, regimes, drift, butterflies, identifiability, vendor, skew robustness) -> `reports/iv_review.json`, `reports/implied_volatility_review.md` |
| `delta` | forward-to-spot delta conversion (`D x (F/S) x delta_fwd`) |
| `query` | one contract's minute IV history |

```bash
PYTHONPATH=src .venv/bin/python -m iv.rate_sources        # re-fetch RBI/BIS (rates are committed; --offline re-parses the cache)
PYTHONPATH=src .venv/bin/python -m iv.validation          # synthetic validation (~50 s)
PYTHONPATH=src .venv/bin/python -m iv.build senthil rahul # ~47 s wall with 8 workers, 2.09 GB
PYTHONPATH=src .venv/bin/python -m iv.analysis            # ~55 s
PYTHONPATH=src .venv/bin/python -m iv.review              # ~40 s, pre-commit review
PYTHONPATH=src .venv/bin/python -m iv.report              # figures + both markdown reports
PYTHONPATH=src .venv/bin/python -m iv.query rahul 2025-09-30 24800 CE --from 2025-09-22 --to 2025-09-30
```

Of 40,491,907 candidates, 37,593,857 IVs are reliable (numerically solved, identified to within 1 vol
point by a half-tick price change, and not dominated by forward uncertainty); every exclusion has a
reported status. Findings that survived the pre-commit review
([reports/implied_volatility_review.md](reports/implied_volatility_review.md)): a persistent
downside skew (25-delta risk reversal negative on 87-100% of days for 2-90 day maturities in both
sources, robust to block length, reliability rule, synchronisation, liquidity and forward method);
strongly convex expiry-day smiles; a front ATM term structure that is more inverted after
high-volatility periods (robust in 2025-26, weaker in 2024). Rates barely matter once forwards are
implied from parity (±100 bp moves IVs by ~0.002 vol points). Weakened or corrected: "upward
term structure in calm regimes", the intraday-drift and expiry-day explanations, the butterfly
"price floor" explanation, and vendor-value "errors" (see the review). Spot hedge ratio from the
stored forward delta: `D x (F/S) x delta_fwd` (`iv.delta`). Phase 5 rules are frozen in
[reports/phase5_protocol.md](reports/phase5_protocol.md); the holdout (>= 2026-04-01) is partially
exposed (data-quality inspection only).

## Dynamic delta hedging (Phase 5A, development data only)

`src/hedging/` simulates long NIFTY options (one option per index unit) hedged with a **theoretical,
fractional position in the price index** (no futures exist in the data; nothing here is an
executable or profitability result) under the frozen
[reports/phase5_protocol.md](reports/phase5_protocol.md) (section 6 was added before any hedging
statistic existed).

| module | contents |
| --- | --- |
| `guard` | development-period guard: no date >= 2026-04-01 is loaded, simulated or reported |
| `market` | per-day minute arrays (spot, option closes, traded/observed masks, reliable IV rows), official calendar |
| `engine` | prospective entries (ATM/OTM/ITM, expiry rank 1-3, CE/PE), decisions at bar end with IV <= 15 min old (OTM-leg rule), held-type delta `D (F/S) delta_fwd`, next-bar execution, missed rebalances, exits, six strategies, five scenarios |
| `ledger` | self-financing cash ledger with exact P&L decomposition (vectorised + independent loop version) |
| `experiment`, `stats`, `report` | development run -> `data/derived/hedging/` (git-ignored); aggregates, paired block bootstrap, break-even costs -> `reports/hedging_development.{json,md}`, `reports/figures/hedging/` |
| `synthetic` | Black-Scholes synthetic market for model checks -> `reports/hedging_synthetic.json` |
| `inspect_path`, `reconcile` | one path's ledger; independent recomputation of selected and random paths -> `reports/hedging_reconciliation.json` |
| `holdout`, `freeze` | protected single holdout evaluation (refuses without confirmation and a reviewer-authorised manifest whose code/config hashes match; **not run**); candidate freeze manifest |
| `inference`, `identity`, `audit`, `review`, `decompose`, `report_review` | review: multiplicity (Holm, Romano-Wolf), independent P&L identity, accounting/timing audit, sample waterfall, horizons, survivorship, P&L decomposition, influence |

```bash
PYTHONPATH=src .venv/bin/python -m hedging.synthetic                  # model check (~5 s)
PYTHONPATH=src .venv/bin/python -m hedging.experiment rahul senthil   # ~2 min, 4 workers, < 0.75 GB per worker
PYTHONPATH=src .venv/bin/python -m hedging.stats                      # aggregates, bootstrap, multiplicity (~1.5 min)
PYTHONPATH=src .venv/bin/python -m hedging.reconcile                  # independent reconciliation (~3 min)
PYTHONPATH=src .venv/bin/python -m hedging.review                     # review analyses (~1 min)
PYTHONPATH=src .venv/bin/python -m hedging.audit                      # accounting + timing audit (~2 min)
PYTHONPATH=src .venv/bin/python -m hedging.decompose                  # P&L decomposition (~3 min)
PYTHONPATH=src .venv/bin/python -m hedging.report                     # figures + markdown
PYTHONPATH=src .venv/bin/python -m hedging.freeze                     # candidate freeze manifest
PYTHONPATH=src .venv/bin/python -m hedging.inspect_path rahul 2025-03-04 1 CE ATM --horizon 1 --strategy 15min
```

Development results (ATM, discounted terminal P&L in index points; gross SD unhedged / static /
60 / 30 / 15 min): Rahul intraday calls 76.4 / 29.4 / 23.0 / 22.2 / 22.1 (HE of 15 min 0.916);
Senthil 5-day calls 188.9 / 99.7 / 46.2 / 43.0 / 42.4 (daily 68.2; HE 0.950). After the review's
multiplicity control (48-cell families, null-centred paired block bootstrap, Holm): going from
static to hourly rebalancing reduces dispersion significantly in 46 of 48 cells; 30 vs 60 minutes
in **0** of 48 (19 unadjusted intervals excluded zero; the Phase 5A "20 of 48" does not survive);
15 vs 30 minutes in none, while 15 minutes has a significantly higher net RMSE than 30 minutes in
26 of 48 cells at 5 bp and 48 at 10 bp. Exact RMSE break-even in the ATM headline cells: 1.4-4.0 bp
(15 vs 30; poorly identified) and 1.3-6.3 bp (30 vs 60), one way on hedge notional. Rahul 5-day:
15 minutes has a higher SD than 30 minutes only because of 6-7 positions held through the
2026-02-01 Budget session (106% of the variance difference, intraday re-hedging, not the overnight
gap). Multi-day hedged risk is mostly IV changes and intraday gamma/theta (overnight segments
17-41% of variance). Rahul multi-day paths are a survivor subsample (5-day ATM call completion
84%); broken paths' P&L is unidentified. No holdout hedging result exists; the pre-specified
holdout procedure is in `reports/phase5_protocol.md` §7.4; a corrective review of the holdout
machinery (8-cell primary families, degenerate-inference handling, replication scoring, explicit
Parquet schemas, strict JSON, full freeze verification) is recorded in §7.5 and left every
development result unchanged.

## Expiry calendar (Phase 2a)

Expiries come only from NSE's own F&O UDiFF bhavcopies: 656 files + 308 official 404s cover every
calendar date 2024-01-01 .. 2026-08-21, each with URL and SHA256, all independently re-retrieved
byte-identical. 25-SEP-2025 was never an expiry (realigned to 30-SEP-2025 at 31-JUL-2025 EOD,
NSE/FAOP/68747). All 387 Rahul days resolve expiry codes 1–3, confirmed on 1,161/1,161
(date, code) pairs by NSE's official daily ranges and open interest
([reports/expiry_calendar_audit.md](reports/expiry_calendar_audit.md)). No weekday arithmetic
exists anywhere.

## Known limitations (details in PROJECT_STATUS.md)

* Rahul follows only ATM±10 strikes of the 3 nearest expiries: 39.75% of contracts that expire
  inside the archive disappear before their last trading day. Of 2,306 prospective 5-day entries,
  974 break after entry; complete paths are a calm-market survivor subsample (median |spot move|
  complete vs broken 0.58% vs 1.66%). Senthil: 256 of 1,470 break (0.92% vs 1.41%).
* Spot and option bars are start-labelled: information in bar t may be acted on at t+1 minute
  at the earliest (this includes Rahul's per-minute spot consensus).
* No futures in either archive; Phase 5A hedges with a theoretical fractional index position (a
  proxy: costs are hypothetical scenarios, nothing is an executable trading result).
* Verification against NSE is end-of-day; individual minute bars are vendor data.
* Senthil (2024) and Rahul (2025-26) do not overlap.
* Pricing time is ACT/365F calendar time to a 15:30 IST expiry instant (a convention, not NSE's
  settlement methodology): the expiry-day 15:29 bar has T = 0 (4,320 `iv_candidate` rows across
  both stores, leaving 40,487,587 with T > 0) and has no implied volatility; nights and weekends
  count as volatility time.
* Rates are RBI T-bill auction cut-offs (flat below 91 days); there is no dividend-yield series:
  carry comes from put-call-parity forwards on asynchronous minute closes, unvalidated without
  futures. IVs use calendar time (ACT/365F), which produces a systematic intraday IV drift.
* Vendor IVs (Rahul) follow an undocumented convention: from 2025-08 and again from 2025-12 they
  imply an expiry instant shifted by a constant ~8.4 h and ~5.4 h (inferred, not confirmed); they
  are compared with, never substituted for, recovered IVs.
