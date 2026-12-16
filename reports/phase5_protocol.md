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
