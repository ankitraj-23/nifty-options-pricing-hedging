# Phase 5 protocol (frozen before any hedging result exists)

Frozen on 2026-12-16 at the end of Phase 4, before any hedging engine or hedging statistic exists.
Any later change must be listed in a "protocol deviations" section of the Phase-5 report with the
reason and whether holdout results had been seen.

## 1. Samples

* **Development sample:** every trade date before 2026-04-01 (Senthil 2024: 245 days; Rahul
  2025-01-01 .. 2026-03-31: 309 days). All method choices, parameters and diagnostics are made here.
* **Holdout:** Rahul trade dates 2026-04-01 .. 2026-07-24 (78 days). Status: **partially exposed**.
  Its rows were built mechanically and inspected for data quality (status counts, tick grid, the
  vendor expiry-day clock), and 2 of its days were among the 12 Rahul days used to calibrate the
  forward-dispersion threshold (re-checked on development data; decision unchanged). No economic or
  hedging statistic has been computed on it. It is evaluated **once**, with this protocol, after the
  development results are final. The boundary is never moved.
* Senthil has no holdout; its results are development-sample results.

## 2. Implied-volatility input (fixed)

* IV partitions built by `python -m iv.build` with configuration digest `25ddfcd745ff1d52`
  (format `iv-parquet-v2`; `n_pairs=5, min_pairs=2, max_spread=0.2%, half_tick=0.025,
  iv_width_max=1 vol pt, iv_fwd_max=1 vol pt, leave_one_out=True, rate_source=rbi_tbill_cutoff`).
* Only rows with `status == reliable` are used.
* **Information set at decision time t:** rows with `available_at_utc <= t` (bar label + 1 minute);
  the spot of the bar that ends at or before t; nothing later. `contract_expiry` is used only to
  follow a contract; pricing uses the point-in-time `expiry_date`.

## 3. Delta

* IV at a strike K and time t: the **out-of-the-money leg's** reliable IV at K (put if K < F, call
  if K >= F) from the latest bar with `available_at_utc <= t` and age <= 15 minutes; if missing, the
  held contract's own reliable IV under the same age limit; otherwise **no rebalance at t** (the
  previous hedge is kept and the event is counted as `stale_iv_skip`). No future bar is ever used.
* With that IV and the row's `F`, `D`, `T` (calendar ACT/365F, 15:30 IST expiry instant), the held
  contract's undiscounted forward delta `N(d1)` (call) / `N(d1) - 1` (put) is converted to the spot
  hedge ratio **`D x (F/S) x delta_fwd`** (`iv.delta.spot_delta`; fixed proportional carry, verified
  in Phase 4). The additive-basis alternative `D x delta_fwd` is reported only as a sensitivity.
* Secondary sensitivity only: the trading-time clock defined in `iv.review`
  (`sigma_tr = sigma_cal sqrt(T_cal / T_tr)`), applied identically to development and holdout.

## 4. Hedging design carried over from Phase 2b (unchanged)

* Hedge instrument: the index (no futures exist in the data).
* Rebalancing grids 15 / 30 / 60 minutes from 09:15 and daily at 15:15 IST; official NSE trading
  days; special sessions use in-session grid points only.
* Prospective entry: ATM by the entry-minute spot among contracts of the r-th point-in-time expiry
  available at that minute.
* Every entry is reported with its outcome (`complete`, `broken`, `no_entry`); results are never
  restricted to complete paths without also reporting broken ones (survivorship, Phase 2b §6).
* Statistics are aggregated per path and per trade day with block-bootstrap intervals, separately per
  source.

## 5. Open items that must be fixed on development data before the holdout is evaluated

* Transaction-cost and slippage model for the option and the index hedge.
* Hedging-error metric definitions (P&L units, normalisation by premium or notional).
* Any filter beyond those above. Each such choice is recorded here before the holdout run.

## 6. Phase 5A specification (recorded 2026-12-17, before any hedging statistic was computed)

Sections 1-5 above are unchanged. This section closes the open items of section 5 and makes the
ambiguous points of sections 2-4 precise. It was written before the hedging engine existed; no
hedging P&L, error or ranking had been computed on any sample, and no holdout row is read by
Phase 5A. Conflicts with the Phase 5A task brief are listed in 6.10.

### 6.1 Samples and holdout guard

Development only: Senthil 2024 and Rahul trade dates < 2026-04-01. An entry is excluded
(`excluded_holdout_crossing`) if any official trading day of its planned path is >= 2026-04-01;
the loader never opens a partition dated >= 2026-04-01 (`hedging.guard`). The holdout command
(`python -m hedging.holdout`) exists but is not run in Phase 5A.

### 6.2 Timing (minute bars are start-labelled; bar m = 09:15 + m minutes IST)

* Grid point g (section 4 grids) = bar g. **Decision instant** = end of bar g (its
  `available_at_utc`). Information: IV rows with `available_at_utc <=` decision instant and age
  <= 15 minutes (bars g-15 .. g), the spot of bar g.
* **Execution** = close of the first later bar k in g+1 .. g+5 (within the session) that has a valid
  spot (hedge trade) or a valid spot **and** a traded, non-stale option bar (`backtest_candidate`;
  option entry and exit). No bar of the decision is ever used as its own execution price; nothing
  is forward-filled. No eligible bar in the window: the rebalance is missed (`no_execution`) and
  the previous hedge is kept.
* **Valuation / accrual instants** = execution instants. Interest accrues in ACT/365F calendar
  time between consecutive executions (overnight and weekends included).

### 6.3 Entry, exit and paths

* Entry decision at the day's first 15-minute grid point in session (bar 0, or the first
  in-session point on a special session); contract selection exactly as section 4 / Phase 2b
  (`observed` mode at that bar, r-th point-in-time expiry, r = 1, 2, 3; CE and PE).
* Moneyness (extension, decided now): **ATM** = strike nearest the entry-bar spot S (primary);
  **OTM** = nearest S(1 + 1%) for calls / S(1 - 1%) for puts, **ITM** = the reverse, each required
  to lie strictly on its side of S (else `no_strike_in_band`). Ties -> lower strike.
* Initiation requires an eligible IV at the entry decision (else `no_iv_at_entry`) and an entry
  execution bar (else `no_entry_execution`). The option is bought at that bar's close and the
  initial hedge is set at the same bar's spot.
* Horizons H = 1, 2, 3, 5 official trading days (H = 1 is intraday); the path is cut at the
  contract's expiry day, which is known at entry. **Planned exit** = the decision at grid point 360
  (15:15 bar; the last in-session point on special sessions) of the last path day; the option and
  the hedge are both liquidated at the exit execution bar (same rule as 6.2). No position is held
  to settlement (no official settlement prices are in the data); the 15:29 index bar is never used
  as a settlement value.
* Rebalance decisions: grid points strictly after the entry decision and strictly before the exit
  decision. Static = entry hedge only; daily = 15:15 points; 60/30/15-minute = their grids. For
  H = 1 the daily schedule coincides with static (its only point is the exit) and is reported as
  identical, not as a separate strategy.
* Outcomes: `eligible` (a contract selected), `initiated`, `completed` (exit executed), `broken`
  (no exit execution: option or spot missing in the exit window, or the exit day missing from
  the data). Broken paths have **no** P&L; no exit price is invented. An official trading day
  missing from the data inside a path makes its decisions `missing_session` misses.
* Prospective early-exit sensitivity (E2, identical for all strategies): at each 15-minute grid
  decision, if |K/S - 1| > 1.5% the position is liquidated at that decision's execution window,
  retried at later 15-minute points up to the planned exit; never at a past price.

### 6.4 Delta (section 3, made precise)

* IV row: the OTM leg's latest reliable row at the held strike and expiry within the age limit,
  OTM judged by **that row's own** parity forward (call row with K >= F, put row with K < F); else
  the held contract's own latest reliable row; else `stale_iv_skip`.
* **Primary (frozen, section 3):** with that row's sigma, F, D, T and spot S, the held type's
  `delta_fwd` (`N(d1)` or `N(d1) - 1`) is recomputed and converted to `D x (F/S) x delta_fwd`. The
  opposite leg's delta is never used. Target hedge = -delta (one long option per unit).
* Sensitivities (predefined, never used to choose): (a) additive basis `D x delta_fwd`;
  (b) the same IV with spot and maturity updated to the decision instant (carry rate ln(F/S)/T and
  rate -ln(D)/T of the row held fixed). The trading-time clock of section 3 changes sigma and T so
  that sigma^2 T is unchanged at the row's instant; d1 depends on sigma sqrt(T) only, so under the
  primary rule the trading clock gives **identical** deltas and is not run separately.

### 6.5 Hedge instrument and accounting

* Theoretical, fractional position in the NIFTY 50 **price index** at the observed minute spot (a
  proxy; no futures exist in the data; nothing is executable). Index points per option unit;
  no lot sizes.
* Self-financing, zero initial wealth: the premium and every hedge trade are financed in one cash
  account; short-sale proceeds are credited in full to cash. Cash accrues continuously at the
  point-in-time RBI 91-day T-bill rate known on the day the accrual interval starts
  (`iv.rates.TbillCurve`, flat below 91 days; the same curve that discounts the IV), for positive
  and negative balances alike.
* Baseline carry: price index, **no dividend cash flows** (no dividend series exists; the
  parity-implied yields of Phase 4 are uncertain market carry, not dividends). Sensitivities:
  zero financing rate; implied-carry hedge, in which the hedge position also receives
  `q = r - ln(F/S)/T` (from the decision row) on its notional, so that financing plus carry equals
  the option market's implied carry (no double counting: cash still accrues at r only).
* P&L decomposition (terminal, exact): option `P_exit - P_entry`; hedge `sum h_i (S_{i+1} - S_i)`;
  carry; financing (interest on non-cost cash flows); transaction costs carried to the exit date.
  Net = sum of components = terminal cash; reported discounted to the entry instant.

### 6.6 Transaction costs (hypothetical scenarios, not NSE charges)

* Index hedge, one way, on traded notional `|dh| x S`: **0, 0.5, 1, 2, 5, 10 basis points**,
  including the initial hedge and the final liquidation.
* Option: **0** in the baseline (isolates the hedge-frequency effect); sensitivity 0.25% and 1% of
  premium per side (identical for all strategies, so it shifts levels only).

### 6.7 Metrics (fixed now)

* Unit: discounted terminal P&L per option unit, index points. Sample: completed paths, every
  strategy on identical paths (matched); secondary: the clean sample (no missed rebalance in any
  strategy).
* **Primary:** SD of discounted terminal P&L across positions within a cell (source x horizon x
  option type x moneyness), gross (0 bp) and net at each cost.
* Secondary: mean, median, RMSE about zero, mean absolute P&L, 5th / 95th percentiles, 5% expected
  shortfall (mean of the worst 5%, only for n >= 200), hedge trades, missed rebalances (by reason),
  turnover `sum |dh|` (units) and notional, transaction cost, hedging effectiveness
  `HE = 1 - Var(hedged) / Var(unhedged)` (negative values reported as they are).
* Normalised sensitivities: P&L in basis points of entry spot; P&L / entry premium only for
  premium >= 0.1% of spot.
* Break-even cost between two frequencies: the smallest one-way cost (bp) at which the finer
  frequency's net RMSE reaches the coarser one's (exact, net P&L is linear in the cost); also for
  the SD.
* Uncertainty: paired, moving-block bootstrap over the ordered distinct entry dates of a cell
  (block = max(5, 2H) trading days, 2,000 replicates, seed 20261217), all paths of a sampled date
  kept together; percentile 95% intervals for SD and RMSE differences, HE and cost differences.
* Regimes: lagged realised volatility (5-minute index returns over the previous 5 trading days in
  the data), labelled by expanding-window terciles of earlier days only (burn-in 40 days, as in
  `iv.review`). DTE buckets and expiry-day positions as further strata; no subgroup claim from
  small samples (n < 100 paths is flagged).

### 6.8 Survivorship

For every cell: eligible, initiated, completed, broken, completion rate, attrition reasons,
missed-rebalance rates and the absolute log spot move to the planned exit (diagnostic only) for
completed vs broken paths. Diagnostics: HE by move tercile (terciles over all initiated paths) and a
completion-rate reweighted SD; the E2 exit-rule sample.

### 6.9 Fixed constants

`EXEC_WINDOW = 5` min, `IV_MAX_AGE = 15` min, moneyness offset 1%, E2 threshold 1.5%, ranks 1-3,
horizons 1/2/3/5, cost grids above, bootstrap seed 20261217.

### 6.10 Conflicts between the Phase 5A task brief and sections 1-5

* Brief: update spot and maturity to the decision instant. Section 3 fixes the delta from the IV
  row's F, D, T. Not a defect (the row's values are mutually consistent; they are at most 15
  minutes old) -> frozen rule is primary, the update is sensitivity (b).
* Brief: ITM/OTM, unhedged and static strategies. Section 4 has ATM and the four grids only ->
  added as extensions (6.3), ATM remains primary.
* Brief: settlement must not be taken from the last index minute. Section 3 ("paths end at the
  contract's settlement") -> paths end at the 15:15 liquidation on the expiry day (6.3).
* "Complete" in Phase 2b means every 15-minute grid point observed. In Phase 5A `completed` means
  the exit was executed; the Phase 2b notion is the clean sample (6.7).

## 7. Phase 5A methodological review and holdout specification (recorded 2026-12-17, development results known)

Sections 1-6 are unchanged. This section was written during the independent review of the Phase
5A implementation, **after** the development results had been seen and **before** any holdout
hedging statistic exists (none has been computed). Nothing here changes the primary design.

### 7.1 Implementation corrections (each rerun on development data)

* Boundary exclusions (6.1, 6.3) are classified at contract selection, before initiation; before
  the review a path that would cross the holdout or the sample end was counted as "not
  initiated" when its initiation failed. Classification only (16 Rahul / 19 Senthil
  configurations per exit rule); every ledger value is bit-identical.
* Break-even costs (6.7) are the exact sign changes of `loss_a(c) - loss_b(c)` for MSE, variance
  (quadratic in c) and mean P&L (linear), with every non-negative root and the dominant strategy
  on each interval; linear, degenerate and no-root cases are classified, no crossing is forced.
  Rates are one-way bp of hedge notional, financed to the exit. Paired block-bootstrap
  distributions of the break-even are reported for the ATM cells.
* The holdout command (section 1) could not have computed the frozen statistics (the statistics
  loader refused holdout dates; no run file was written). It now runs the frozen statistics with
  an explicit holdout flag that only `hedging.holdout` passes, and it refuses to run unless the
  reviewer's authorisation file matches the current SHA-256 of every material code, configuration
  and reference file (`hedging.freeze.verify`).
* Validation corrections: the synthetic convergence benchmark is the leading-order variance for
  the engine's schedule (`Var ~ sigma^4 sum E[Gamma^2 S^4](lag L + L^2/2)`; 15/60-minute intraday
  SD ratio 0.524 with the one-bar delay), not `sqrt(rebalance-count ratio)`; the independent
  reconciliation uses the discounted-gains identity instead of the engine module's loop ledger.

### 7.2 Sensitivities completed

* Trading-time clock (section 3): identical to the calendar clock under the frozen rule (d1 depends
  on sigma^2 T only; verified to 1e-13 on development decisions); run for the updated-delta
  variant (`delta_updated_trading_clock`).
* Missing IV (exploratory, not pre-specified): `iv_fallback` uses the latest same-day reliable
  row of any age with spot and maturity updated, instead of keeping the hedge.

### 7.3 Additional development analysis and post-hoc diagnostics (defined after results)

Multiplicity families with null-centred studentised paired block-bootstrap p-values (common date
draws within a source, B = 10,000, blocks 5 / 10 / 20, Holm, Romano-Wolf step-down max-T, BH as
exploratory); the full-horizon subset (paths whose planned horizon ends before the contract's
expiry, known at entry); prospective (entry-time) completion weighting next to the retrospective
move-tercile weighting; exact P&L decomposition by 15-minute segment and the attribution of
Var(15 min) - Var(30 min); leave-one-entry-date-out and leave-one-market-day-out influence. The
2026-02-01 Budget session remains in every primary result.

### 7.4 Holdout evaluation (pre-specified; to be run once after reviewer authorisation)

* **Sample:** Rahul trade dates 2026-04-01 .. 2026-07-24; entries on every holdout day with the
  frozen selection rule; paths planned on the holdout calendar; paths ending after 2026-07-24
  excluded (sample end); development days are not re-entered.
* **Primary cells:** ATM, baseline exit rule, CE and PE, H = 1, 2, 3, 5 (8 cells), ranks pooled.
* **Primary metric:** SD of discounted terminal P&L per option unit (index points), completed
  paths, strategies matched.
* **Primary comparisons:** SD(60) - SD(static), SD(30) - SD(60), SD(15) - SD(30) (gross); net RMSE
  (15) - net RMSE(30) at 5 and at 10 bp.
* **Secondary:** every cost scenario (0, 0.5, 1, 2, 5, 10 bp; option costs 0.25% / 1%), break-even
  costs (RMSE, SD, mean) with bootstrap intervals, HE, ES5, mean, RMSE, turnover, OTM/ITM cells,
  E2, the full-horizon subset, the sensitivities of 6.4-6.5 and 7.2, attrition and survivorship.
* **Statistics:** paired moving-block bootstrap over distinct entry dates with common draws
  across cells, block 10 trading days (sensitivity 5 and 20), B = 10,000, seed 20261217;
  null-centred studentised two-sided p-values; Holm within each primary family of 8 cells;
  Romano-Wolf as sensitivity; the frozen per-cell intervals (6.7) are also reported.
* **Interpretation:** a cell shows a reduction (increase) only if its Holm-adjusted p < 0.05 with
  a negative (positive) difference, otherwise "not distinguishable" (not equivalence). A
  development finding is *replicated* if the point estimate has the development sign in at least
  6 of 8 primary cells and at least 4 of 8 are Holm-significant in that direction,
  *contradicted* if at least 4 are Holm-significant in the opposite direction, otherwise
  *inconclusive*. No winning frequency or cost rate is selected; all cost scenarios are reported.
  78 holdout days give about 8 independent 10-day blocks: low power is expected and stated.
* **Procedure:** (1) independent review of `reports/hedging_development.md` and the candidate
  manifest `reports/hedging_development_freeze_candidate.json`; (2) the reviewer copies the
  approved candidate to `reports/hedging_development_final.json` with `authorised: true`, name
  and date, and commits it; (3) `python -m hedging.holdout --confirm-single-holdout-evaluation`
  verifies every hash, runs once and writes `data/derived/hedging_holdout/rahul` and
  `reports/hedging_holdout.json`; (4) results are reported under these criteria; any deviation
  is reported with the fact that holdout results had been seen.

### 7.5 Corrective review of the holdout implementation (recorded 2026-12-17, before any holdout statistic)

An independent code review of commit 96b20af found implementation defects in the holdout
machinery. They were corrected without changing the research design, the strategies, the cost
grid, the metrics or any economic assumption; no holdout statistic exists.

* **Holdout inference family (7.4).** Each primary family consists of exactly the 8 planned Rahul
  ATM cells (H = 1, 2, 3, 5 x CE/PE, baseline exit, ranks pooled); before the fix the holdout
  statistics would have used 24 cells (all moneyness). Date draws use only the primary cells'
  dates (block 10; sensitivity 5 and 20; B = 10,000; seed 20261217 + 1000 x block). OTM and ITM are
  separate secondary families of 8 cells with their own date universes and seeds, so they cannot
  change any primary result. A planned cell with fewer than 30 completed paths or fewer than
  2 x block distinct dates is *non-testable*: it keeps p = 1, stays in the family (m = 8 for Holm),
  is excluded from the Romano-Wolf maximum and counts as neither agreeing nor significant in the
  replication score. The development design (48 cells per family) is unchanged.
* **Degenerate inference.** A bootstrap SE at or below 1e-12 x max(1, |coarser metric|) is never
  studentised: zero difference -> `zero_difference_zero_se`, non-zero difference ->
  `degenerate_nonzero_zero_se`, both p = 1. Non-finite estimates and replicates (e.g. a replicate
  with fewer than 2 paths in the cell) are excluded; a cell with fewer than 50% valid replicates is
  non-testable; invalid replicates count as exceeding every threshold in the max-T step. Before
  the fix identical strategies produced p = 1/(B + 1). No development result changed (all 372
  development family cells are testable; every p-value identical).
* **Replication scoring (7.4), made deterministic.** Per cell the reference is the matching Rahul
  development cell (unrounded difference, block 10); a zero development difference gives no
  reference direction; a zero, missing or non-finite holdout difference cannot agree; missing or
  non-testable cells stay in the denominator of 8; Holm significance is p_holm < 0.05 strictly.
  Replicated: agrees >= 6 and significant in the development direction >= 4; contradicted:
  significant in the opposite direction >= 4; otherwise inconclusive.
* **Serialization.** Path and result tables are written with explicit Arrow schemas (missing
  fields -> null, unknown fields refused); reports are strict JSON (unbounded break-even ends are
  `null` with an explicit flag).
* **Authorisation.** The final manifest must equal the committed candidate except the
  authorisation block (authorised, reviewer, date) and the status line; every material code,
  protocol, reference, configuration, statistical rule, data boundary, development result, local
  data manifest and replication-reference hash is re-verified before the run.
