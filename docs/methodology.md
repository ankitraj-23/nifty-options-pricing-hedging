# Methodology and implementation conventions

This document records the conventions implemented in the code, at a level of detail that would make
the [README](../README.md) or the [research report](../reports/research_report.pdf) too long. Each
section names the module that implements it. Where this document and the code differ, the code and
the frozen protocol ([`reports/phase5_protocol.md`](../reports/phase5_protocol.md)) are authoritative.

Contents: [1 Data](#1-data) · [2 Pricing](#2-pricing) · [3 Implied volatility](#3-implied-volatility) ·
[4 Hedging simulation](#4-hedging-simulation) · [5 Statistics](#5-statistics) ·
[6 Holdout protection](#6-holdout-protection) · [7 Module map](#7-module-map)

## 1 Data

### 1.1 Canonical store (`src/data/canonical_store.py`, `build_store.py`)

* One ZSTD Parquet file per trade date, `data/processed/<source>/trade_date=YYYY-MM-DD/part-00000.parquet`,
  sorted by `(contract_expiry, strike, option_type, timestamp_utc)`. Rows that are read but not
  canonical go to `_quarantine/reason=<why>/`; `_manifest.json` is written last and its absence marks an
  incomplete store. Builds stream into a staging directory and are renamed atomically; reruns are
  byte-identical.
* Columns: `timestamp_utc, timestamp_ist, trade_date, expiry_date, contract_expiry, dte, strike,
  option_type, open, high, low, close, volume, open_interest, spot, source, tradeable` and
  non-canonical `meta_*` fields (vendor ATM label, vendor IV, expiry code, spot source, vendor spot,
  source file).
* Reconciliation identity, checked per source: raw rows = canonical + quarantined + rejected.

### 1.2 Contract identity (`src/data/contract_identity.py`, `expiry_calendar.py`)

* A physical contract is `(contract_expiry, strike, option_type)`; the vendor's ATM label is never an
  identifier.
* `expiry_date` is **point in time**: the expiry NSE listed on the trade date. It is the only expiry
  used for pricing, maturity and prospective contract selection.
* `contract_expiry` is **retrospective**: the expiry on which the contract finally settled after any
  NSE realignment (`data/reference/nse_expiry_realignments.csv`). It is used only to follow a contract
  across days and to end a held position at its actual settlement date.
* The calendar comes from official NSE F&O UDiFF bhavcopies (URL and SHA-256 per date in
  `data/reference/nse_udiff_provenance.csv`). No expiry is derived from weekday arithmetic.

### 1.3 Time, spot and quality flags

* Bars are minute-start labelled (09:15 to 15:29 IST, 375 bars). A bar labelled `t` is available at
  `t + 1 minute`; `available_at_utc` stores this instant for every IV row.
* Senthil spot: exact-minute join to the bundled index bars. Rahul spot: median vendor spot over the
  traded rows of the same minute (fallback: all rows of that minute); the vendor value is retained in
  `meta_source_spot`. Only rows stamped `t` contribute to the spot of minute `t`.
* Quality flags (`src/data/quality.py`) are computed at read time and never stored: `valid_price`,
  `invalid_ohlc`, `has_volume`, `spot_valid`, `in_regular_window`, `expired`, `source_spot_deviates`,
  `stale_suspect`, `at_tick_floor`, `volume_overflow_suspect`, `iv_candidate`, `backtest_candidate`.
  `iv_candidate` requires a valid price, positive volume, a valid spot, the regular session, a
  non-stale bar, an unexpired contract and a close above the 0.05 tick floor.

## 2 Pricing

### 2.1 Units and time (`src/pricing/conventions.py`)

| Quantity | Convention |
| :--- | :--- |
| Prices | index points per unit of the index; lot size is an explicit input, never hard-coded |
| Time to expiry `T` | ACT/365F years between timezone-aware instants |
| Expiry instant | point-in-time `expiry_date` at 15:30 IST (configurable; per-date overrides) |
| Bar valuation instant | label + 1 minute |
| Rates `r`, `q` | continuously compounded decimals |
| Volatility | decimal internally; reports use volatility points (1 point = 0.01) |
| Vega, rho | per 1.00 of sigma / rate (helpers convert to per point) |
| Theta | per year of calendar time (helper converts to per calendar day) |

### 2.2 Models

* `black_scholes.py`: $V = D\,w[F N(w d_1) - K N(w d_2)]$ with $F = Se^{(r-q)T}$, $D = e^{-rT}$.
  $T = 0$ returns intrinsic value; $\sigma = 0$ with $T > 0$ returns the discounted forward payoff;
  invalid inputs (negative $T$ or $\sigma$, non-positive $S$ or $K$, non-finite values) raise
  `ValueError`. Nothing is clipped.
* `greeks.py`: analytical delta, gamma, vega, theta, rho in one pass; `NaN` at the payoff kink.
* `binomial.py`: Cox–Ross–Rubinstein, $u = e^{\sigma\sqrt{\Delta t}}$, $p = (e^{(r-q)\Delta t} - d)/(u-d)$
  with $0 < p < 1$ checked, $O(N)$ memory.
* `monte_carlo.py`: exact terminal sampling; antithetic standard errors use the $n/2$ pair means; the
  control variate $X = e^{-rT}S_T$ has known mean $Se^{-qT}$ and an in-sample (default), pilot or
  fixed coefficient. Batches are reduced to mergeable centred moments.
* `references.py`: published values from QuantLib's `test-suite/europeanoption.cpp` at commit
  `0bfbd2d3e33b8ea4f7ad7eec5d1543c88fe80630` (file SHA-256 recorded), cited there to Haug (1998).

## 3 Implied volatility

### 3.1 Rates (`src/iv/rate_sources.py`, `src/iv/rates.py`)

* RBI 91/182/364-day T-bill auction cut-off prices `P` (per 100) from the RBI press-release archive,
  each release with URL and SHA-256 (`data/reference/rate_sources_provenance.json`). Quoted yields
  `(100/P - 1)·365/d` are verified per row; the zero rate is `r = ln(100/P)·365/d`.
* A release is used from the calendar day after its release date; per tenor the latest cut-off
  applies; rates older than 30 days are treated as missing (maximum observed age: 22 days).
* The curve is linear in maturity between knots and flat at the 91-day rate below 91 days. The BIS
  India policy rate (lagged one day) is a labelled sensitivity only.

### 3.2 Forwards (`src/iv/forwards.py`)

* Pairs: same source, minute, point-in-time expiry and strike; both legs `iv_candidate`; `T > 0`.
* Strike-level forward `F_K = K + (C - P)/D`. For an option at strike `K` the forward is the median of
  `F_K'` over the **five** matched strikes nearest the spot, excluding `K` (leave-one-strike-out).
* Reliable if at least **two** pairs remain and `(max - min)/median <= 0.2%`. No forward is carried
  from another minute (`no_forward` otherwise).

### 3.3 Solver and statuses (`src/iv/solver.py`, `src/iv/build.py`)

* Black-76 on `(F, D)`, evaluated through the BSM engine with `S = F`, `q = r`.
* Bounds: `D max(w(F - K), 0) < price < D F` (call) or `D K` (put); violations are classified.
* Manaster–Koehler start, bracket-safeguarded Newton with analytical vega, Brent fallback,
  convergence at float64 noise; `vega_too_small`, `outside_bracket`, `numerical_failure` statuses.
* Identifiability: the half-tick interval `[σ(p − 0.025), σ(p + 0.025)]` is computed by re-inversion;
  its full width must be at most 1 volatility point (`poorly_identified` otherwise). The
  forward-induced error `D |Δ_fwd| δF / vega`, with `δF` half the cross-strike pair range (at least one
  tick), must be at most 1 volatility point (`forward_sensitive` otherwise).
* Final statuses, in order: `zero_maturity`, `missing_rate`, `no_forward`, `dispersed_forward`,
  `below_lower_bound`, `above_upper_bound`, `outside_bracket`, `numerical_failure`, `vega_too_small`,
  `poorly_identified`, `forward_sensitive`, `reliable`. They reconcile exactly with the candidate count.
* Frozen configuration digest `25ddfcd745ff1d52` (`n_pairs=5, min_pairs=2, max_spread=0.2%,
  half_tick=0.025, iv_width_max=1 vol pt, iv_fwd_max=1 vol pt, leave_one_out=True,
  rate_source=rbi_tbill_cutoff`). Partitions are reused only on a digest match.

Totals: 37,593,857 reliable IVs out of 40,487,587 positive-maturity candidates (40,491,907
candidates in all; 4,320 expiry-day 15:29 bars have `T = 0`).

### 3.4 Deltas (`src/iv/delta.py`)

`delta_fwd` is the undiscounted Black forward delta, `N(d1)` (call) or `N(d1) − 1` (put). The spot
hedge ratio is `D (F/S) delta_fwd`, which equals the BSM delta with `q = r − ln(F/S)/T` under a
fixed proportional carry. `D delta_fwd` (fixed additive basis) is a sensitivity.

## 4 Hedging simulation

All rules below are frozen in [`reports/phase5_protocol.md`](../reports/phase5_protocol.md) §6.

### 4.1 Paths (`src/hedging/engine.py`)

| Element | Rule |
| :--- | :--- |
| Position | long one option per index unit; hedge `h = −Δ^S` in a fractional spot-index position |
| Entry decision | first 15-minute grid bar of the session (bar 0, labelled 09:15, decided at 09:16 IST; special sessions: first in-session point) |
| Contract | r-th point-in-time expiry (r = 1, 2, 3) among contracts observed at the entry bar; ATM = strike nearest spot; OTM/ITM = nearest `S(1 ± 1%)` strictly on the correct side; ties to the lower strike |
| Horizons | H = 1, 2, 3, 5 official trading days, cut at the contract's expiry day (known at entry) |
| Planned exit | grid bar 360 (labelled 15:15) of the last path day: decision at 15:16 IST, option and hedge filled together at the close of the first valid bar labelled 15:16–15:20 (15:17–15:21 IST) |
| E2 exit (sensitivity) | liquidate at the first 15-minute decision with `|K/S − 1| > 1.5%` |
| Strategies | unhedged, static, daily (grid bar labelled 15:15, decision 15:16 IST), 60/30/15-minute grids from the 09:15 bar; identical paths |
| Boundary exclusions | paths crossing the development–holdout boundary or ending after the last available day are excluded at selection |

### 4.2 Decisions and executions

* Decision instant `τ_g` = end of grid bar `g`. Information: reliable IV rows with
  `available_at_utc ≤ τ_g` from bars `g − 15 … g`, and the spot of bar `g`.
* IV row: the out-of-the-money leg at the held strike (OTM judged by that row's own forward: call row
  with `K ≥ F`, put row with `K < F`), latest bar first; otherwise the held contract's own row;
  otherwise `stale_iv_skip`.
* Delta from that row's `σ, F, D, T, S`: `Δ^S = D (F/S) Δ_fwd(σ, F, K, T)`.
* Execution: close of the first bar `k ∈ {g+1, …, g+5}` in session with a valid spot; option trades
  (entry and exit) also require a traded, non-stale option bar. Missed rebalances keep the hedge:
  `stale_iv_skip`, `no_spot_at_decision`, `no_execution`, `missing_session`.
* Outcomes: `no_entry`, `excluded_holdout_crossing`, `excluded_sample_end`, `eligible_not_initiated`
  (`no_iv_at_entry`, `no_entry_execution`), `completed`, `broken` (`no_exit_execution`,
  `missing_session_at_exit`). Broken paths have no P&L.

### 4.3 Ledger (`src/hedging/ledger.py`)

Events are executions `i = 0 … n`; `δh_i = h_i − h_{i−1}` (`h_{−1} = 0`, `h_n = 0`); cost rate `k`.

```
C_0 = −P_entry − δh_0 S_0 − c_0
C_i = C_{i−1} exp(r_{i−1}(t_i − t_{i−1})) + κ_i − δh_i S_i − c_i,      c_i = k |δh_i| S_i
C_n += P_exit                                                         terminal P&L = C_n
κ_i = h_{i−1} q_{i−1} S_{i−1} (t_i − t_{i−1})   (implied-carry scenario only; otherwise 0)
```

* `r` is the 91-day T-bill rate known on the day the accrual interval starts; ACT/365F, so overnight
  and weekend accrual are included; the same rate applies to positive and negative balances.
* Exact decomposition with `G_i = exp(Σ_{j≥i} r_j Δt_j)`: option `P_exit − P_entry`; hedge
  `Σ h_i (S_{i+1} − S_i)`; carry `Σ κ_i`; financing `Σ cf_i (G_i − 1)` over non-cost cash flows; cost
  `Σ c_i G_i`. Values are reported discounted to the entry instant (`× 1/G_0`).
* Net P&L is linear in the cost rate: `net(k) = gross − k · Σ|δh_i| S_i G_i`, so one zero-cost run
  gives all six cost scenarios (0, 0.5, 1, 2, 5, 10 bp one way). Option costs (0.25%, 1% of premium
  per side) are a separate sensitivity.
* `reference_ledger` is an independent event loop used by the tests; `src/hedging/identity.py`
  re-derives the result from the discounted-gains identity for the audit.

### 4.4 Scenarios

`baseline`, `delta_updated` (spot and maturity moved to `τ_g`, row carry and rate fixed),
`delta_additive` (`D Δ_fwd`), `zero_financing`, `implied_carry`, `delta_updated_trading_clock`
(updated delta on the trading-time clock), `iv_fallback` (exploratory: latest same-day reliable row of
any age when the 15-minute rule finds none). Under the frozen rule the trading-time clock gives
deltas identical to the calendar clock because `d1` depends on `σ²T` only.

### 4.5 Constants

| Constant | Value |
| :--- | :--- |
| Execution window | 5 minutes |
| IV maximum age | 15 minutes |
| Moneyness offset | 1% |
| E2 threshold | 1.5% |
| Expiry ranks / horizons | 1–3 / 1, 2, 3, 5 trading days |
| Hedge costs | 0, 0.5, 1, 2, 5, 10 bp one way on traded index notional |
| Base seed | 20261217 |

## 5 Statistics

### 5.1 Metrics (`src/hedging/stats.py`)

Per cell (source × horizon × type × moneyness × exit rule), over completed paths: mean, median,
sample SD (`ddof = 1`), RMSE about zero, mean absolute value, 5th and 95th percentiles, ES5 (mean of
the worst `⌊0.05 n⌋` values, only for `n ≥ 200`), HE `= 1 − Var(hedged)/Var(unhedged)`, trades, missed
rebalances by reason, turnover in units and notional, mean discounted cost.

### 5.2 Bootstrap

* Replicates resample the ordered distinct entry dates of a cell in moving blocks: `⌈n_dates/b⌉`
  block starts drawn uniformly, concatenated and truncated to `n_dates`; each path receives the
  count of its date. All strategies are recomputed with the same weights (paired).
* Frozen per-cell intervals: block `max(5, 2H)`, 2,000 replicates, seed 20261217, percentile 95%.
* Multiplicity families (`src/hedging/inference.py`): `B = 10,000`, blocks 5 / 10 (primary) / 20;
  common date draws within a source (development) or within the primary ATM cells (holdout);
  effective seed `20261217 + 1000 × block + offset` (holdout ATM 0, OTM 500, ITM 600; development:
  source index).
* Statistics: `se` is the standard deviation of the valid replicates `D*` of a cell; `T = D̂ / se` and
  the null-centred replicates are `T* = (D* − D̂) / se`; `p = (1 + #{|T*| ≥ |T|}) / (B_valid + 1)`.
  The same `se` scales the observed and the replicate statistics, so for one cell the marginal
  p-value equals that of comparing `|D* − D̂|` with `|D̂|`: a null-centred percentile test, not a
  bootstrap-t test with a standard error recomputed in each replicate: each cell is tested with a
  two-sided, null-centred moving-block bootstrap test. The protocol and the code describe the
  statistics as "studentised"; the common scale matters in the Romano–Wolf step-down max-T
  adjustment, where it puts cells with different variability on a common footing. The reported 95%
  intervals are percentile intervals of the uncentred replicates and are distinct from the tests. Holm within
  family; Romano–Wolf (sensitivity); Benjamini–Hochberg (exploratory, development only).
* Non-testable cells (fewer than 30 paths, fewer than `2 × block` dates, fewer than 50% valid
  replicates, non-finite estimate, or bootstrap SE ≤ `1e−12 × max(1, |coarser metric|)`) receive
  `p = 1` and stay in the family.

### 5.3 Replication scoring (`src/hedging/replication.py`)

Per primary family of eight holdout ATM cells, against the matching Rahul development cell
(unrounded, block 10): **replicated** if at least 6 of 8 holdout estimates have the development sign
and at least 4 of 8 are Holm-significant (`p_Holm < 0.05` strictly) in that direction;
**contradicted** if at least 4 are Holm-significant in the opposite direction; otherwise
**inconclusive**. Missing or non-testable cells stay in the denominator.

### 5.4 Break-even costs

For strategies `a` and `b` on the same paths, each discounted P&L is `x(c) = g − c a` with `a` the
discounted, financed cost exposure per bp. The loss difference is quadratic in `c` for the mean
square and the variance and linear for the mean; every non-negative sign change is found exactly and
the dominant strategy on each interval recorded. An interval is *poorly identified* when its lower
end is 0, its upper end is unbounded, or upper/lower > 3. A dense-grid check confirms every crossing.

## 6 Holdout protection

* `src/hedging/guard.py` refuses any development load, simulation or statistic with a date on or after
  2026-04-01.
* `python -m hedging.holdout` runs only with `--confirm-single-holdout-evaluation`, a reviewer-authorised
  `reports/hedging_development_final.json` whose material, configuration, protocol, data-boundary and
  development-result hashes equal the repository, and **no existing holdout output**. Because
  `reports/hedging_holdout.json` and `data/derived/hedging_holdout/` exist, the command now refuses to
  run.
* The publication layer (`src/publication/`) reads only committed JSON, verifies the digests of the
  frozen outputs first and imports no data, pricing, IV or hedging module.

## 7 Module map

| Path | Role |
| :--- | :--- |
| [`src/data/`](../src/data) | readers, NSE calendar, canonical store, quality flags, profile, contract query |
| [`src/pricing/`](../src/pricing) | conventions, BSM, Greeks, CRR, Monte Carlo, validation, references, experiments |
| [`src/iv/`](../src/iv) | rates, forwards, solver, IV build, analysis, review, delta conversion, query |
| [`src/hedging/`](../src/hedging) | guard, market loader, engine, ledger, experiment, statistics, inference, replication, audit, review, decomposition, freeze, holdout, reports |
| [`src/publication/`](../src/publication) | consolidated report, summary figures, consistency checks (aggregate JSON only) |
| [`tests/`](../tests) | unit, synthetic, protocol and publication tests |
