# PROJECT STATUS

Project record: current state, methodological decisions, provenance and validation history. The
current status is summarised first; sections 1–14 are the dated records of each research stage and
are kept as historical documentation. Sections 15 and 16 record the holdout evaluation and the
publication stage.

## Current status (2026-12-17)

- **Stage:** research complete. The single holdout evaluation (Phase 5B) was run once on 2026-12-17,
  after reviewer authorisation of the hash-verified manifest, and its results were committed in
  `aaed1e9`. Phase 6 adds the consolidated research report, publication figures, technical
  documentation and automated consistency checks (§16). No research result, frozen file, protocol
  or methodology was changed by Phase 6.
- **Holdout result (§15):** 78 trading days; 5,064 initiated and 3,896 completed (76.9%) baseline
  path configurations. Of five pre-specified primary families, 3 replicated (gross SD, 60 min −
  static; net RMSE at 5 bp and 10 bp, 15 min − 30 min), 2 were inconclusive (gross SD, 30 − 60 min
  and 15 − 30 min) and 0 were contradicted. Hourly versus static reduced the gross SD by 19.7–45.0%;
  the 15- minus 30-minute net RMSE difference was +0.75 to +5.97 points at 5 bp and +3.17 to +13.59
  points at 10 bp.
- **Frozen evidence (must never change):** `reports/hedging_holdout.json` (SHA-256 `d5a364b6…68b76f308`),
  `reports/hedging_development_final.json` (`716e73d8…a9ba30`), the candidate manifest, the
  development results hashed in the manifest and the 42 material files it lists. The holdout command
  refuses to run again because its outputs exist. `python -m publication.checks` verifies these digests.
- **Phase commits:** data foundation `1855144`; expiry calendar `44a86b5`; canonical stores `fbfc757`;
  pricing `cbe6059`; implied volatility `e3efadf`; development hedging `96b20af`; holdout-machinery
  review and frozen code `d67dd5e`; authorisation `1b23872`; holdout evaluation `aaed1e9`.
- **Public entry points:** [README.md](README.md), [reports/research_report.pdf](reports/research_report.pdf)
  ([Markdown](reports/research_report.md)), [docs/methodology.md](docs/methodology.md),
  [docs/reproducibility.md](docs/reproducibility.md).
- **Stage reports:** `reports/hedging_holdout.{json,md}` + `reports/figures/hedging_holdout/` (§15),
  `reports/hedging_development.{json,md}` + `reports/figures/hedging/`, `reports/hedging_reconciliation.json`,
  `reports/hedging_synthetic.json`, `reports/hedging_review.json`, both hedging manifests (§14),
  `reports/phase5_protocol.md` (frozen), `reports/implied_volatility_analysis.{json,md}`,
  `reports/implied_volatility_review.md` + `reports/iv_review.json`, `reports/iv_solver_validation.json`
  + `reports/figures/iv/` (§11–12), `reports/pricing_model_validation.{json,md}` +
  `reports/figures/pricing/` (§10), `reports/phase2b_dataset_profile.{json,md}` (§5–6),
  `reports/expiry_calendar_audit.{json,md}`, `reports/data_foundation_audit.{json,md}`.
- **Next step:** external technical and presentation review. No further experiment is planned.

---

## 1. Objective and ground rules

NIFTY options pricing, implied volatility and dynamic delta hedging (15 / 30 / 60-minute and
daily rebalancing) on 1-minute historical data. Pricing models and Greeks (Phase 3), the IV solver,
historical IV partitions and surface analysis (Phase 4), development-sample hedging (Phase 5A, §14),
the single holdout evaluation (Phase 5B, §15) and the publication layer (Phase 6, §16) are complete.

## 2. Data sources

| Source | Path (git-ignored, immutable) | Size | Span |
| --- | --- | --- | --- |
| Rahul / Dhan (`rahultr1/nifty-options-weekly-1min-2025-01-01-to-2026-07-25`) | `data/raw/rahul/…zip` | 340 MB zip / 1.88 GB CSV | 2025-01-01 .. 2026-07-24 |
| Senthil (`senthilkumarvaithi/historical-nifty-options-2024-all-expiries`) | `data/raw/senthil/…zip` | 426 MB zip / 2.72 GB | 2024 |

SHA256 of both zips is identical before and after every build of this session. Recorded 2026-12-16
(Phase 4 commit): Rahul `05d6adb6cfa9d66433101930658b723fcf97f85b17357d2be16f331fca138626`, Senthil
`14b8bbe6b04869ee12f029b71cb3e2aabb52ebf7cafdf92c023a9fad28b1ecef`.
**Neither archive contains NIFTY futures**: Rahul is options only; Senthil has option files,
12 NIFTY index (spot) minute files (volume always 0) and its own `expiry.csv`.

Official NSE sources (Phase 2a, details in `reports/expiry_calendar_audit.md`): F&O UDiFF
bhavcopies for every calendar date 2024-01-01 .. 2026-08-21 (656 files + 308 official 404s, URL +
SHA256 per date in `data/reference/nse_udiff_provenance.csv`, all re-retrieved byte-identical);
per-contract official rows for all 387 Rahul trade dates in the git-ignored cache
`data/reference/nse_udiff_cache/probes/` (needed by the Rahul build); circulars NSE/FAOP/68747
and 71876 (realignments) and six holiday circulars.

## 3. Canonical store design (`src/data/canonical_store.py`, `build_store.py`)

* Layout: `data/processed/<source>/trade_date=YYYY-MM-DD/part-00000.parquet` — one ZSTD file per
  trade date, sorted by `(contract_expiry, strike, option_type, timestamp_utc)`;
  `_quarantine/reason=<why>/trade_date=…/` for rows read but not canonical (skipped by
  `pyarrow.dataset`); `_manifest.json` written last. Format `canonical-parquet-v2`.
* Build protocol: stream → `<root>.staging` (bounded buffers, ~0.9–1.0 GB peak RSS) → per-day
  dedupe/sort into `<root>.partial` → manifest → atomic rename over `<root>`. Interrupted builds
  leave only `.staging`/`.partial` wreckage, which `open_store`/`read_manifest` refuse and the next
  build deletes. Reruns are byte-identical (verified on the full stores, §5).
* Columns: `timestamp_utc, timestamp_ist, trade_date, expiry_date, contract_expiry, dte, strike,
  option_type, open, high, low, close, volume, open_interest, spot, source, tradeable,
  meta_strike_relative, meta_source_iv, meta_expiry_code, meta_spot_source, meta_source_spot,
  meta_source_file`. Same schema for both sources; `source` and `meta_*` keep them separable.
* Bars are **minute-start labelled** in both sources (09:15 … 15:29 IST, 375 bars): no 15:30
  label in Senthil; option-vs-spot minute changes correlate 0.866 (Rahul) / 0.868 (Senthil) at
  lag 0 and ≤ 0.06 at ±1, ±2 (inferred convention, measured alignment).

### Contract identity (`src/data/contract_identity.py`)

* Identity of a physical contract = `(contract_expiry, strike, option_type)`; ATM labels never.
* `expiry_date` = **point-in-time** expiry NSE listed on the trade date (Rahul: via
  `ListedExpiryCalendar`; Senthil: filename, verified listed by NSE on that day for 1,402/1,402
  files). `dte` is measured to it. Only this may be used to price an observation.
* `contract_expiry` = **retrospective** settled expiry, following circular realignments whose
  cut-over is on/after the trade date (chains supported, e.g. 2026-03-26→03-31→03-30). Used only
  for continuity joins; using it to price earlier observations would be look-ahead.
* Only realigned case in the data: Senthil Dec-2025 quarterly — 6,760 rows (2024 trade dates)
  `expiry_date=2025-12-24 → contract_expiry=2025-12-30`. Rahul has none (codes 1–3 never reach a
  realigned contract). Point-in-time violations: 0 in both stores; Rahul expiry-code rank
  violations: 0; `dte == expiry_date - trade_date` for every row of both stores (tested).
* Where `contract_expiry` is used: store keys/sort/dedup, `query.contract_history`, the
  cross-source contract count, the `expired` validity flag, and hedging-path termination (a held
  position ends at the contract's actual settlement; realignments were public ~5 weeks before
  taking effect). Pricing inputs (DTE) and prospective entry ranking use `expiry_date` only;
  quality-flag eligibility provably does not depend on `contract_expiry` (tested).

## 4. Data-quality decisions (detection, evidence, false positives, bias)

| Decision | Detection | Evidence | False-positive risk | Bias for later work |
| --- | --- | --- | --- | --- |
| Rahul `foreign_underlying` (39,798 rows quarantined) | vendor spot > 10% from minute consensus | spots −50% / +116…166% (MIDCPNIFTY / BANKNIFTY levels); empty gap 10–30%; **0** rows match any NIFTY contract NSE listed on any Rahul day; strikes within 16% of their own spot; all zero-volume; codes 3 (38,194) / 2 (1,604) | none found: the NSE-listing rule alone would also reject every row | none: no traded print removed; whole 10,800–67,100 strike range explained |
| Rahul `contract_not_listed_by_nse` (2,782) | (expiry, strike, type) absent from that day's bhavcopy | all zero-volume code 3 on 5 days; vendor spot 5.8–8.8% stale; only 42 rows match a contract NSE listed on some other day | low: the bhavcopy lists untraded contracts too | none (no traded print) |
| Duplicates (Rahul 137,908; Senthil 296,310) | same (contract, minute) twice in a partition | Rahul: conflicting copies are a stale zero-volume label series overlapping the live one; every quarantined Rahul row is zero-volume. Senthil: 147,261 keys twice in 12 files on 2024-04-18/19, both copies traded; 85,848 groups differ only in open/high/low, 44,331 in volume, 25,524 in close, 6,624 in OI | identical → one kept (lossless); one traded → traded kept; else no evidence to choose → all quarantined | Senthil loses ≈50% of rows on 2024-04-18 (an expiry day) and 2024-04-19, concentrated near the money (median abs(K/S−1) 2.5%): ATM/expiry-day studies have gaps on those 2 of 245 days |
| Senthil `volume_overflow_suspect` (6 rows, flagged only) | volume ≥ 2³² | 4.308–4.327 × 10⁹ on 6 expiry days, late session, near-money (5 PE, 1 CE); value − 2³² = 13–32 M, inside the 8–57 M range of neighbouring minutes | a genuine 4.3 × 10⁹ minute is implausible | affects only volume-based filters; prices untouched |
| Rahul `spot` = minute consensus | median vendor spot over traded rows stamped minute t (fallback: all rows, 50 minutes) | traded rows agree within 0.0085%; vs NSE put-call-parity forward on all 387 days: median −0.09%, range −0.50…+0.31%; lag-0 alignment 0.866 | dispersion only on zero-volume (stale) rows | see timing below |

**Spot timing (look-ahead).** The consensus for minute t uses only rows stamped t (contemporaneous
contracts), never later minutes. Bars are start-labelled, so a bar stamped t — its close, its
volume, and the spot recorded with it — is complete only at the end of the minute. **Earliest
legitimate use in a backtest: `timestamp_utc + 1 minute`** (decide on bar t, act at t+1 or
later). The same holds for Senthil's index bars and for every option bar.

**Other Rahul facts.** Vendor spot disagrees within a minute on 38,457 of 144,864 minutes, only on
zero-volume rows. Sessions: 16 days carry an extra 15:30 bar (720 rows, `outside_regular_window`);
Muhurat 2025-10-21 13:45–15:29; budget weekends 2025-02-01 and 2026-02-01; short days 2026-03-27
(from 09:19), 2026-04-28 (374 min), 2026-07-20 (from 09:17). Rahul has all 387 NSE days in range.
**Senthil**: index bars 91,875 = 375 × 245, 0 duplicates, 100% exact-minute spot join; 245 of
NSE's 249 trading days (missing 2024-01-20, 03-02, 05-18 Saturday sessions and 11-01 Muhurat);
2024-12-19 lacks one minute.

## 5. Phase-2b results (`reports/phase2b_dataset_profile.md`)

| Measure | Rahul | Senthil | Combined |
| --- | --- | --- | --- |
| raw rows | 15,504,535 | 55,487,070 | 70,991,605 |
| canonical rows | 15,324,047 | 55,190,760 | 70,514,807 |
| quarantined | 180,488 | 296,310 | 476,798 |
| rejected (malformed) | 0 | 0 | 0 |
| reconciliation raw = canonical + quarantined + rejected | exact | exact | exact |
| trading days | 387 | 245 | 632 |
| unique physical contracts | 7,031 | 10,579 | **17,224** (386 in both) |
| unique expiries | 85 | 60 | |
| CE / PE rows | 7,658,357 / 7,665,690 | 28,306,806 / 26,883,954 | |
| zero-volume % | 12.76 | 50.51 | |
| missing spot % | 0 | 0 | |
| duplicate keys / invalid prices | 0 / 0 | 0 / 0 | |
| DTE range | 0 .. 30 | 0 .. >90 | |
| IV candidates (preliminary) | 13,348,810 (87.1%) | 27,143,097 (49.2%) | 40,491,907 |
| backtest candidates (preliminary) | 13,367,437 | 27,315,564 | 40,683,001 |
| store size (incl. quarantine) | 307 MB | 440 MB | 747 MB |
| build time / peak RSS | 347 s / 0.91 GB | 781 s / 1.08 GB | |
| profile (both sources) | | | 280 s / 2.6 GB peak RSS |

**Cross-source contracts.** Identity `(contract_expiry, strike, option_type)`: 386 physical
contracts appear in both sources (Senthil traded 2025 expiries in 2024): 2025-01-02 (68),
01-09 (69), 01-16 (72), 01-23 (48), 01-30 (74), 03-27 (49), 06-26 (4), 12-30 (2). Union 17,224 =
6,645 Rahul-only + 10,193 Senthil-only + 386 shared. The realignment matters: by point-in-time
`expiry_date` only 384 match — the 2 Dec-2025 contracts Senthil listed as 2025-12-24 are Rahul's
2025-12-30 contracts. A shared physical contract is counted once; each source's rows remain a
separate, source-labelled observation series (no cross-source merging of bars).

Quality flags (`src/data/quality.py`, computed at read time): `valid_price`, `invalid_ohlc`,
`has_volume`, `spot_valid`, `in_regular_window`, `expired`, `source_spot_deviates`,
`stale_suspect`, `at_tick_floor`, `volume_overflow_suspect`, `iv_candidate`,
`backtest_candidate`. The profile's mutually exclusive status sums exactly to canonical rows.
Eligibility is deliberately minimal (no moneyness/DTE/arbitrage filters).

## 6. Fixed-contract continuity and hedging feasibility

| | Rahul | Senthil |
| --- | --- | --- |
| contracts seen ≥ 1 / 2 / 3 / 5 trading days | 7,031 / 6,240 / 5,660 / 4,660 | 10,579 / 10,398 / 10,220 / 9,430 |
| contracts with contiguous day runs | 4,451 | 9,176 |
| contracts expiring in-archive that vanish before their last trading day | 2,728 / 6,863 (39.75%) | 570 / 9,750 (5.85%) |
| contract-days with all 375 minutes | 51.38% | 42.01% |

Rules in `src/data/hedging_feasibility.py` (18 synthetic unit tests): official NSE trading days
(a session absent from the data breaks a path); grids 15/30/60 min from 09:15 and daily at 15:15 —
nested, and the matched sample is **computed** per path (it equals 15-min completeness in every
case); special sessions use only in-session grid points; entry is **prospective** (ATM by the
entry-minute spot among contracts of the r-th point-in-time expiry available at that minute;
nothing later is used); outcomes per start: `no_entry`, `complete` (retrospective: every grid
point available), `broken` (entered, then a later point unavailable).

| H (trading days) | mode | Rahul entries → complete (broken) | Rahul full-horizon | Senthil entries → complete (broken) | Senthil full-horizon |
| --- | --- | --- | --- | --- | --- |
| 1 | observed | 2,306 → 2,016 (290) | 2,306 → 2,016 | 1,470 → 1,374 (96) | 1,470 → 1,374 |
| 1 | fresh | 2,306 → 2,009 (297) | | 1,469 → 1,357 (112) | |
| 2 | observed | 2,306 → 1,728 (578) | 2,136 → 1,558 | 1,470 → 1,312 (158) | 1,360 → 1,204 |
| 3 | observed | 2,306 → 1,566 (740) | 1,970 → 1,242 | 1,470 → 1,270 (200) | 1,250 → 1,054 |
| 5 | observed | 2,306 → 1,332 (974) | **1,636 → 756** | 1,470 → 1,214 (256) | **1,036 → 788** |
| 5 | fresh | 2,306 → 1,320 (986) | 1,636 → 744 | 1,469 → 1,107 (362) | 1,035 → 686 |

Starts: Rahul 2,322 (387 days × 3 expiries × CE/PE), 16 without an eligible entry; Senthil 1,494
(249 official days), 24 without entry (the 4 missing sessions). "Complete" counts include paths
cut short by expiry; "full-horizon" excludes them.

**Survivorship.** Requiring a complete path conditions on the future. Median |log spot move| over
the path, complete vs broken (H=5, observed): Rahul 0.58% vs 1.66%; Senthil 0.92% vs 1.41%. In
Rahul most breaks occur because the contract leaves the vendor's ATM±10 window (first break on
trading day 0/1/2/3/4 of the path: 290/288/162/144/90). **Data availability ≠ executable trading:**
a complete path means marks existed at every grid point, not that trades could be filled there.
Conclusion: a matched four-frequency sample is feasible in both sources; Rahul multi-day paths are
a calm-market survivor subsample, so Rahul suits intraday/≤1-day hedging and Senthil (2024, full
chains) multi-day hedging; any study must report the broken paths, not only the complete ones.
No futures exist; the hedge instrument is the index (spot).

## 7. Open issues and assumptions

1. Minute-level prices are vendor data; NSE verification is end-of-day only.
2. Minute-start labelling is inferred from bounds + lag-0 alignment, not vendor-documented.
3. Rahul spot is a derived consensus (validated against NSE parity within ±0.5%).
4. Senthil 2024-04-18/19 near-money gaps; Senthil lacks 4 official 2024 sessions.
5. Senthil strikes are not checked against NSE per-contract lists (none cached for 2024).
6. The 2³² volume interpretation is an inference; raw values are kept.
7. Eligibility flags are preliminary; tick-floor exclusion is the only price-level rule.
8. `processed_audit.py` overlaps `dataset_profile.py` (counts, duplicates, OHLC). It is kept as
   the small writer-level integrity audit used by the store unit tests; merging would only move
   code between tests and the report, with no clear benefit.
9. Pricing time is ACT/365F calendar time to a 15:30 IST expiry instant (a modelling convention;
   NSE's settlement-price methodology is not modelled). The expiry-day 15:29 bar has T = 0
   (Senthil 2,482 + Rahul 1,838 `iv_candidate` rows) and no IV. Rahul's 84 extra 15:30 bars on
   expiry days complete after the expiry instant and are refused by `bars_time_to_expiry`
   (all are outside the regular window, so no `iv_candidate` is affected).
10. Phase 3 used labelled synthetic rate/dividend inputs only. Phase 4 added historical RBI T-bill
    rates (and a BIS policy-rate proxy); no dividend-yield series exists: carry comes from
    put-call-parity forwards (§11).
11. Published pricing references come from QuantLib's test suite at a pinned commit (cited there to
    Haug 1998); the book itself was not consulted. Two published entries (1.8734) are one unit high
    in their last digit, established by quadrature. An earlier draft used values recalled from
    memory; they were replaced (a recalled vega example had wrong inputs, r = 0.105 / b = 0.0695
    instead of r = 0.10 / q = 0).
12. The in-sample control-variate estimator is biased O(1/n): measured -4.1 points (13% of one
    run's SD) at n = 100, below 5% of SD for n >= 1,000. It stays the default; `pilot_samples`
    gives an unbiased estimator at a 5-24% RMSE cost.

## 8. Repository map

```
src/data/schema.py             CanonicalBar, OHLC rules, SourceMeta (incl. spot_source)
src/data/timeutils.py          UTC <-> IST, session bounds
src/data/expiry_calendar.py    ListedExpiryCalendar (authoritative) + flat ExpiryCalendar
src/data/contract_identity.py  point-in-time vs retrospective expiry (realignments)
src/data/nse_udiff.py, nse_acquire.py, build_calendar.py, calendar_validation.py, expiry_audit.py   Phase 2a
src/data/rahul_reader.py       streaming Rahul reader (+ classified rejections, trade-date scan)
src/data/senthil_reader.py     streaming Senthil reader (+ exact-minute spot join)
src/data/spot_index.py         audited Senthil index minute bars
src/data/canonical_store.py    writer, finalize (dedupe/sort/quarantine/atomic swap), open_store
src/data/build_store.py        Rahul + Senthil builds (consensus spot, NSE-listing check)
src/data/quality.py            read-time quality flags
src/data/hedging_feasibility.py  path rules (entry, grids, outcomes), unit-tested
src/data/dataset_profile.py    profile + continuity + feasibility -> reports/phase2b_*
src/data/query.py              fixed-contract minute history (option + spot)
src/data/processed_audit.py    store integrity audit used by the writer tests
src/data/audit.py, validation.py   Phase 1
src/pricing/conventions.py     notation, ACT/365F time to expiry, bar availability, units
src/pricing/black_scholes.py   BSM prices, d1/d2, intrinsic, limits, input validation
src/pricing/greeks.py          analytical delta/gamma/vega/theta/rho + unit conversions
src/pricing/binomial.py        CRR tree (European, O(N) memory)
src/pricing/monte_carlo.py     exact-GBM MC: standard, antithetic, control variate
src/pricing/validation.py      bounds, parity, quadrature reference, finite-difference Greeks
src/pricing/references.py      published QuantLib/Haug values with provenance
src/pricing/experiments.py     numerical study -> reports/pricing_model_validation.json
src/pricing/report.py          figures + reports/pricing_model_validation.md
src/iv/rate_sources.py         RBI T-bill auction releases + BIS policy rate -> data/reference CSVs
src/iv/rates.py                point-in-time T-bill zero curve, BIS proxy, shifted curves
src/iv/forwards.py             put-call parity pairs, median forward, leave-one-strike-out
src/iv/solver.py               vectorised safeguarded Newton + Brent IV on (F, D), statuses
src/iv/build.py                historical IV partitions (resumable, reconciled) -> data/derived/iv
src/iv/validation.py           synthetic solver validation -> reports/iv_solver_validation.json
src/iv/analysis.py             forwards, tick, vendor, smile/skew, term structure, surface, robustness
src/iv/report.py               figures + reports/implied_volatility_analysis.md
src/iv/query.py                one contract's minute IV history
src/iv/delta.py                forward -> spot delta (D x (F/S) x delta_fwd), implied yield
src/iv/review.py               pre-commit review -> reports/iv_review.json
src/iv/review_report.py        reports/implied_volatility_review.md
src/hedging/guard.py           development-period guard (holdout >= 2026-04-01 refused)
src/hedging/market.py          per-day minute arrays from canonical store + IV partitions; official calendar
src/hedging/engine.py          entries, IV sourcing, delta, decisions/executions, strategies, exits
src/hedging/ledger.py          self-financing ledger + exact decomposition (vectorised and loop reference)
src/hedging/experiment.py      development run -> data/derived/hedging/<source>/{paths,results}.parquet
src/hedging/stats.py           matched metrics, break-even, paired block bootstrap -> reports/hedging_development.json
src/hedging/report.py          figures + reports/hedging_development.md
src/hedging/synthetic.py       Black-Scholes synthetic market (model check)
src/hedging/inspect_path.py    one path's ledger + independent recomputation
src/hedging/reconcile.py       selected/random path reconciliation -> reports/hedging_reconciliation.json
src/hedging/holdout.py         protected single holdout evaluation (run once 2026-12-17; refuses to run again)
src/hedging/replication.py     per-cell replication scoring of the holdout primary families
src/hedging/report_holdout.py  reports/hedging_holdout.md from saved JSON only
src/hedging/inference.py       multiplicity: null-centred block bootstrap, Holm, Romano-Wolf, BH (review)
src/hedging/identity.py        discounted-gains P&L identity, independent of the ledger (review)
src/hedging/audit.py           accounting + timing audit of engine event records (review)
src/hedging/review.py          sample waterfall, horizons, survivorship, influence (review)
src/hedging/decompose.py       exact P&L decomposition by 15-min segment; Budget attribution (review)
src/hedging/freeze.py          candidate freeze manifest + hash verification (review)
src/hedging/report_review.py   review sections and figures of the report
src/publication/values.py      headline values and tables from committed JSON (digest-checked)
src/publication/figures.py     publication figures from aggregates -> reports/figures/publication/
src/publication/build.py       reports/research_report.{md,pdf} from reports/paper/research_report.src.md
src/publication/checks.py      links, headline consistency, hygiene, frozen-file integrity
```

## 9. Reproduce

Required local inputs (all git-ignored):

| Input | Needed for | How to obtain |
| --- | --- | --- |
| `data/raw/rahul/nifty-options-weekly-1min-2025-01-01-to-2026-07-25.zip` | Rahul build, real-data tests | Kaggle `rahultr1/...` |
| `data/raw/senthil/historical-nifty-options-2024-all-expiries.zip` | Senthil build, real-data tests | Kaggle `senthilkumarvaithi/...` |
| `data/reference/nse_udiff_cache/probes/nifty_contracts_YYYYMMDD.csv`, one per Rahul trade date (387) | Rahul build (NSE-listing check), parity check | `python -m data.expiry_audit` downloads the official bhavcopies, SHA256-checks them against the committed ledger and caches the NIFTY rows; offline: `python -m data.expiry_audit --import-dir DIR` with the official `BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip` files in DIR (each must match the ledger SHA256) |

Committed inputs: everything else in `data/reference/` (listings, provenance, realignments,
holidays, Rahul trade dates). A fresh clone with no local data runs all synthetic tests; real-data
tests skip with the missing input named in the reason. The Rahul build fails closed, naming the
missing probe file.

Validation state (2026-12-16, Phase 2b): `pytest` 357 passed, 0 failed, 0 skipped; both stores
rebuilt twice with all 1,040 Parquet files byte-identical; raw archive SHA256 unchanged;
`data.expiry_audit` all gates pass. Phase 3: see §10.

```
.venv/bin/pip install -e ".[dev,store,pricing,figures]"
.venv/bin/python -m pytest
PYTHONPATH=src .venv/bin/python -m data.build_store rahul      # needs the probe cache
PYTHONPATH=src .venv/bin/python -m data.build_store senthil
PYTHONPATH=src .venv/bin/python -m data.dataset_profile
PYTHONPATH=src .venv/bin/python -m data.query rahul 2025-09-30 24800 CE --from 2025-09-22 --to 2025-09-30
PYTHONPATH=src .venv/bin/python -m pricing.experiments   # ~10 min with 12 workers
PYTHONPATH=src .venv/bin/python -m pricing.experiments --only reproducibility,benchmarks,greek_review,price_precision,coverage,maturity_census,dataset,throughput,cv_bias
PYTHONPATH=src .venv/bin/python -m pricing.report
# Phase 4 (rates are committed; --offline re-parses the git-ignored RBI/BIS cache)
PYTHONPATH=src .venv/bin/python -m iv.rate_sources             # fetch + parse RBI T-bills, BIS (~4 min, polite)
PYTHONPATH=src .venv/bin/python -m iv.validation               # synthetic solver validation (~50 s)
PYTHONPATH=src .venv/bin/python -m iv.build senthil rahul      # IV partitions (~47 s wall, 8 workers; resumable)
PYTHONPATH=src .venv/bin/python -m iv.analysis                 # empirical analysis (~55 s)
PYTHONPATH=src .venv/bin/python -m iv.review                   # pre-commit review (~40 s)
PYTHONPATH=src .venv/bin/python -m iv.report                   # figures + markdown
PYTHONPATH=src .venv/bin/python -m iv.query rahul 2025-09-30 24800 CE --from 2025-09-22 --to 2025-09-30
# Phase 5A (development data only)
PYTHONPATH=src .venv/bin/python -m hedging.synthetic                  # BS model check (~5 s)
PYTHONPATH=src .venv/bin/python -m hedging.experiment rahul senthil   # ~2 min wall, 4 workers
PYTHONPATH=src .venv/bin/python -m hedging.stats                      # ~1.5 min (incl. multiplicity, B = 10,000)
PYTHONPATH=src .venv/bin/python -m hedging.reconcile                  # ~3 min (128 paths)
PYTHONPATH=src .venv/bin/python -m hedging.review                     # ~1 min
PYTHONPATH=src .venv/bin/python -m hedging.audit                      # ~2 min
PYTHONPATH=src .venv/bin/python -m hedging.decompose                  # ~3 min
PYTHONPATH=src .venv/bin/python -m hedging.report
PYTHONPATH=src .venv/bin/python -m hedging.freeze                     # candidate manifest (last; hashes results)
PYTHONPATH=src .venv/bin/python -m hedging.inspect_path rahul 2025-03-04 1 CE ATM --horizon 1 --strategy 15min
# Run once on 2026-12-17 (§15); now refuses to run: python -m hedging.holdout --confirm-single-holdout-evaluation
# Report layer (committed JSON only, §16)
PYTHONPATH=src .venv/bin/python -m publication.build
PYTHONPATH=src .venv/bin/python -m publication.checks
```

Environment: project `.venv`, Python 3.14.10, pytest 9.2.0, pyarrow 26.0.1, numpy 2.5.5, scipy
1.18.1, matplotlib 3.11.2, mpmath 1.4.1 (scipy/matplotlib/mpmath added in Phase 3). The old
broken venv is kept, git-ignored, as `.venv.broken-py3.13-20261216/`.

## 10. Phase 3 results (`reports/pricing_model_validation.md`)

Conventions (`src/pricing/conventions.py`): S, K in index points; T in years, ACT/365F between
timezone-aware instants; r, q continuous decimals; sigma decimal. Expiry instant =
point-in-time `expiry_date` at 15:30 IST (configurable; per-date overrides). Bar valued at label +
1 minute. Premium per unit in index points; contract value = premium x lot size (input, never
hard-coded). T = 0 -> intrinsic; sigma = 0 -> discounted forward payoff; invalid inputs raise.
Greek units: per 1.00 vol / per year / per 1.00 rate internally, with explicit per-point /
per-day helpers; Greeks are `NaN` at the expiry kink.

Measured (synthetic S = 24,000, r = 6.5%, q = 1.2%; seeded, deterministic unless stated):

* Published values: 54 QuantLib/Haug values (43 prices, 11 Greek values incl. derived elasticity,
  theta/day, dividend rho), pinned commit `0bfbd2d3`, file SHA-256 `2ba32c18...`: 52 within half a
  unit of the 4th decimal, 54 within QuantLib's 1e-4; the 2 exceptions (published 1.8734) round to
  1.8733 by quadrature. Vega at QuantLib line 420 = 18.93577734961786 exactly as supplied. Task
  benchmark 10.450583572186 / 5.573526022257 (|diff| 1.4e-11 / 4.3e-11). Max |BSM - quadrature|
  5.7e-12 points over 250 grid contracts; parity residual <= 4.3e-12; 0 bound violations.
* Greeks vs a 50-digit (mpmath) reference over 600 contracts: max relative error 3.4e-14 (price
  7.8e-12). Central finite differences reach 5.9e-3 (gamma) only where the Greek is tiny relative
  to the option value; those errors are FD rounding (FD vs reference shows the same error).
  Float64 price relative error <= 1.3e-11 down to prices of 1e-30 points (Phase-4 readiness).
* CRR: N x |error| bounded (max ~179 on the subset); RMSE over 250 grid contracts
  1.05 / 0.20 / 0.055 points at N = 100 / 500 / 2000; not monotone (|error| rose in 29 of 210 step
  comparisons); ATM errors alternate sign with N's parity (390 of 390 consecutive N).
* MC (200 seeds x 30 contracts x n = 1e3..1e6; 6,000 runs per method and n): RMSE slope -0.50
  (median; rare-event / degenerate contract-method pairs excluded by a fixed rule and listed).
  Degenerate runs 3.0-13.4%; conditional coverage 92.1-95.4%; coverage is consistent with 95%
  (Wilson) for >= 1,000 expected informative paths and 83-92% below 100. SE calibration
  (mean SE / empirical SD) 0.98-1.02. ATM 30-day call RMSE at n = 1e6: 0.61 (standard), 0.46
  (antithetic), 0.29 (control variate) points.
* Control-variate bias (3 contracts x n = 100..100,000, up to 200,000 paired seeds): in-sample bias
  O(1/n), significant in 12/12 cells, 13% of one SD at n = 100, <= 4.2% at n >= 1,000; pilot
  (n/10) unbiased but RMSE +5-24%; exact-coefficient estimator unbiased (|t| <= 2.2).
* Performance (i7-13620H, single process): measured 13.1 M prices/s and 5.4 M price + 5 Greeks/s
  on a 1 M batch (162 B/option peak); measured end to end over all partitions 12.0 s (Senthil)
  and 4.8 s (Rahul) wall incl. read, flags and maturity; 7.5 s for 40.5 M rows is an
  extrapolation of pricing only. No IV solver exists, so no IV runtime is claimed.
* Dataset: all 40,491,907 `iv_candidate` rows priced with illustrative sigma/r/q (not estimates):
  0 NaN Greeks, 0 bound violations, 6,760 realigned Senthil rows priced to their point-in-time
  expiry. Independent census: 4,320 rows with T = 0 (exactly the expiry-day 15:29 bars), 0 with
  T < 0, **40,487,587 with T > 0**.
* Reproducibility: re-running the seeded sections reproduced 4,418 stored values bit-identically.

Validation state (2026-12-16, Phase 3): `pytest` 522 passed (357 existing + 165 pricing), 0
failed, 0 skipped; `src/data/` unchanged. Mutation check: 9 deliberately injected bugs (missing
e^{-qT} in delta, theta q-term sign, put rho, control-variate mean without q, antithetic pairs
treated as i.i.d., pilot outside the budget, pilot coefficient ignored, CRR ignoring q, bar
valued at its label) were each caught by the suite.

## 11. Phase 4 decisions and inputs

* **Rates** (`src/iv/rates.py`, `data/reference/rbi_tbill_auctions.csv`, attribution/terms in
  `data/reference/RATE_SOURCES.md`, provenance in `rate_sources_provenance.json`): RBI 91/182/364-day
  T-bill cut-offs (139 "Full Auction Result" + 111 "Cut-off" releases, 2023-11 .. 2026-07; identical
  wherever both exist; quoted yield `(100/P-1)·365/D` verified per row; converted to `ln(100/P)·365/D`).
  Used from the day after release; per-tenor latest cut-off; linear in maturity, flat below 91 days;
  > 30 days old = missing (max observed 22). Sep 2024 auctions cancelled (recorded). BIS policy rate =
  labelled sensitivity proxy. Raw pages local only (`rate_cache/`, git-ignored).
* **Forwards**: same-minute CE/PE pairs (both `iv_candidate`), median of 5 strikes nearest spot,
  leave-one-strike-out per row, reliable if >= 2 pairs remain and spread <= 0.2%; no cross-minute fallback.
* **Solver**: Black-76 on (F, D) via the Phase-3 engine; Manaster-Koehler start, bracket-safeguarded
  Newton, Brent fallback, float64-noise convergence, explicit statuses, no clipping.
* **Identifiability**: reliable = half-tick IV interval <= 1 vol pt **and** forward-induced IV
  uncertainty `D|delta_fwd|dF/vega` <= 1 vol pt (`dF` = max(half pair range, 1 tick); added in the
  review: `forward_sensitive` status).
* **Output** `data/derived/iv/<source>/` (git-ignored, 2.1 GB): one row per `iv_candidate` row,
  `available_at_utc = label + 1 min`, statuses, half-tick interval, `iv_fwd_uncertainty`, undiscounted
  `delta_fwd`, vendor IV. Config digest `25ddfcd745ff1d52` (`iv-parquet-v2`);
  partitions are reused only on a digest match.
* **Holdout** >= 2026-04-01 (78 Rahul days): **partially exposed** (processed; data-quality inspection;
  2 of 12 forward-threshold calibration days). No economic statistic uses it.

## 12. Phase 4 results (`reports/implied_volatility_analysis.md`, `reports/implied_volatility_review.md`)

| | Senthil | Rahul |
| --- | --- | --- |
| iv_candidate rows | 27,143,097 | 13,348,810 |
| zero maturity / missing rate | 2,482 / 0 | 1,838 / 0 |
| no forward / dispersed forward | 803,900 / 45,610 | 137,208 / 616 |
| below lower bound / above upper | 392,689 / 0 | 83,954 / 0 |
| outside bracket / not converged / vega_too_small | 2,615 / 0 / 9 | 3 / 0 / 22 |
| Newton / Brent (solved) | 25,888,280 / 7,512 | 13,125,103 / 66 |
| poorly identified / forward-sensitive | 791,295 / 314,507 | 81,903 / 239,399 |
| **reliable** | **24,789,990** | **12,803,867** |

Statuses reconcile exactly; Newton + Brent = reliable + poorly identified + forward-sensitive.

* Synthetic validation (38,016 cases): every non-converged case explained (bound within float64 noise,
  or vega too small); recovery error max 1.5e-7; 50-digit reference max 1.0e-7; ~0.6 M IVs/s.
* Delta: `delta_fwd` is undiscounted; spot delta `D·(F/S)·delta_fwd` equals the Phase-3 BSM delta to
  1e-14 (synthetic, carry -3.5%..8%) and to float32 precision on historical rows; finite differences agree.
* Skew (strongest result): 25-delta RR negative on 87-100% of days for 2-90 d maturities, all 56
  robustness CIs below zero; Senthil about -1.6..-2.4, Rahul -1.0..-1.2 vol pts (period/source not separable).
* Term structure: with lagged (expanding-window) regimes the front is more inverted after high
  volatility in Rahul (9/9 combinations significant) but only 3/12 in Senthil; "upward in calm regimes"
  not established; Senthil's average inversion is a near-expiry effect.
* Carry: Rahul BSM-equivalent yield about -2% (2-20 d, robust across strata/estimators): implied
  financing above T-bills (INFERRED); Senthil ~0 by maturity but positive in 2024Q3 (dividend season).
* Intraday drift: front ATM IV falls 09:30-10:00 -> 15:00-15:30 on ~81-84% of days (mean -7.7% / -6.4%);
  a pure trading-time clock reverses it; the expiry-day collapse is not a clock effect (UNRESOLVED).
* Butterflies: violation rates fall with leg volume and near-ATM restriction (to ~1% Rahul, ~5% Senthil
  beyond rounding); the price-floor explanation was not supported; no arbitrage-free claim.
* Vendor IV: percent units; constant expiry-instant offsets ~8.4 h (2025-08..11) and ~5.4 h
  (2025-12..2026-06) at all maturities (INFERRED shifted expiry instant: 24:00 IST / 15:30 UTC).
* Performance: build ~46 s wall (8 workers), peak worker RSS 0.75 GB; analysis ~56 s; review ~37 s.

Validation state (2026-12-16, Phase 4 commit): `pytest` 916 passed (522 existing + 394 Phase 4, of which
323 are parametrised delta cases), 0 failed, 0 skipped; reruns reuse all 632 partitions and a forced recompute is byte-identical; 12 injected bugs (7 before and 5 after the review: double/missing discount in spot delta, no
forward-uncertainty rule, look-ahead regime terciles, calendar-day trading clock) were all caught;
canonical stores and raw archives unmodified (no file newer than Phase 3; archive sizes match the
build manifests; SHA-256 recorded in §2).

Open issues: no futures/OIS to validate carry; sub-91-day rates flat; calendar vs trading clock;
closes are not quotes; Rahul ATM±10 only; vendor methodology undocumented; holdout partially exposed;
forward-uncertainty proxy is conservative and ad hoc.

## 13. Phase 5 (dynamic delta hedging) - original brief

Follow the frozen `reports/phase5_protocol.md`: reliable rows only, `available_at_utc <= t`, OTM-leg
IV at the strike (age <= 15 min) else the contract's own, else skip; spot hedge ratio
`D·(F/S)·delta_fwd`; index hedge; Phase-2b grids and prospective entries; broken paths reported;
holdout evaluated once after development results are final.

## 14. Phase 5A results (`reports/hedging_development.md`; development data only)

### 14.1 Design (frozen protocol §1-5 + §6, recorded before any hedging statistic)

* Long one option per index unit; hedge = -delta in a **theoretical fractional price-index
  position** (no futures; not executable). Self-financing cash at the RBI 91-day T-bill rate
  (ACT/365F, overnight/weekend included); no dividends in the baseline; sensitivities: zero
  financing, implied carry `q = r - ln(F/S)/T`, additive-basis delta, delta updated to the decision
  instant.
* Decision at the end of grid bar g (IV rows <= 15 min old, OTM leg by its own forward, else own,
  else `stale_iv_skip`); held-type delta recomputed, `D (F/S) delta_fwd`; execution at the close of
  the first bar g+1..g+5 with a valid spot (options: traded, non-stale bar). Entry at the first
  15-min point (ATM / +-1% OTM / ITM, expiry rank 1-3, CE/PE), exit decision 15:15 of day H
  (H = 1, 2, 3, 5; cut at expiry), liquidation at market; E2 prospective exit at |K/S - 1| > 1.5%.
* Strategies unhedged, static, daily, 60/30/15 min on identical paths; costs 0/0.5/1/2/5/10 bp
  one way on index notional (hypothetical), option 0 (sensitivity 0.25% / 1% of premium).
* Metrics: SD of discounted terminal P&L (primary), mean, median, RMSE, MAE, p5/p95, ES5, HE,
  trades, missed, turnover, cost; exact break-even costs; paired moving-block bootstrap over entry
  dates (block max(5, 2H), 2,000 reps, seed 20261217).

### 14.2 Samples (baseline exit; all cells; review waterfall)

| | Rahul | Senthil |
| --- | --- | --- |
| potential configurations (official days x 72) | 22,248 (309 x 72) | 17,928 (249 x 72) |
| no contract selected | 144 (2026-03-27 no entry-bar spot 72; 2026-02-03 opening gaps 24; OTM/ITM strike missing 48) | 288 (4 official days missing from the data) |
| selected / boundary-excluded (holdout crossing / sample end) | 22,104 / 47 (47 / 0) | 17,640 / 120 (0 / 120) |
| not initiated (no IV at entry / no entry execution) | 684 (454 / 230) | 2,665 (2,520 / 145) |
| initiated / completed / broken | 21,373 / 18,288 / 3,085 | 14,855 / 14,498 / 357 |
| completed: full horizon / shortened by expiry / clean | 15,767 / 2,521 / 15,327 | 12,345 / 2,153 / 12,635 |
| distinct entry positions (date x contract) / strikes / dates | 5,343 / 2,996 / 308 | 3,738 / 1,955 / 245 |

### 14.3 Headline (ATM, gross SD in index points: unhedged / static / daily / 60 / 30 / 15 min)

| cell | n | SD | HE 15 min | net RMSE at 5 bp: static / 60 / 30 / 15 |
| --- | --- | --- | --- | --- |
| Rahul H1 CE | 873 | 76.4 / 29.4 / = static / 23.0 / 22.2 / 22.1 | 0.916 | 33.3 / 29.1 / 29.5 / 30.6 |
| Rahul H1 PE | 873 | 66.8 / 27.3 / = static / 21.4 / 21.0 / 20.8 | 0.903 | 31.1 / 27.8 / 28.5 / 29.5 |
| Senthil H1 CE | 655 | 82.3 / 30.6 / = static / 25.4 / 23.6 / 22.9 | 0.923 | 33.3 / 30.5 / 30.0 / 30.4 |
| Senthil H5 CE | 629 | 188.9 / 99.7 / 68.2 / 46.2 / 43.0 / 42.4 | 0.950 | 101.1 / 59.8 / 61.6 / 65.2 |
| Senthil H5 PE | 607 | 210.5 / 95.4 / 69.7 / 47.4 / 43.8 / 43.2 | 0.958 | 97.1 / 59.9 / 61.5 / 65.2 |
| Rahul H5 CE | 753 | 147.4 / 64.4 / 59.2 / 43.4 / 42.7 / 46.6 | 0.900 | 80.5 / 65.0 / 68.1 / 74.1 |
| Rahul H5 PE | 750 | 130.0 / 60.7 / 56.9 / 42.0 / 41.5 / 46.0 | 0.875 | 73.8 / 60.1 / 63.1 / 69.5 |

Multiplicity-adjusted (review; 48-cell families, null-centred paired block bootstrap with common
date draws, block 10, B = 10,000; Holm / Romano-Wolf):

| comparison | finer lower (point) | percentile CI excludes 0 | Holm | Romano-Wolf |
| --- | --- | --- | --- | --- |
| static -> 60 min, gross SD | 48 | 47 | 46 | 46 |
| 60 -> 30 min, gross SD | 42 | 19 | **0** (block 20: 1) | 0 |
| 30 -> 15 min, gross SD | 20 | 0 | 0 | 0 |
| 15 vs 30 min net RMSE, 5 bp (15 worse) | - | 35 | 26 | 28 |
| 15 vs 30 min net RMSE, 10 bp (15 worse) | - | 48 | 48 | 48 |

* Revised: the 60 -> 30 minute reduction (Phase 5A: "significant in 20 of 48") is not
  distinguishable from zero after multiplicity control. Static/daily -> hourly is robust.
  30 -> 15 minutes shows no benefit (absence of evidence, not equivalence).
* Exact break-even (RMSE, ATM headline cells; one-way bp on hedge notional): 15 vs 30 min
  1.4-4.0 bp (Rahul H5: 15 min worse even at 0 bp), bootstrap intervals touch 0 in all 8 cells
  (poorly identified); 30 vs 60 min 1.3-6.3 bp. Dense-grid validation: 1,728 comparisons match.
* Horizon comparability: restricting to paths that can reach their full horizon (expiry known at
  entry) changes SDs by at most 8%; 4 Senthil cells flip the sign of a < 0.6-point 15-vs-30
  difference (intervals include 0). Rank-1 entries reach a 5-day horizon in only 15% of cases.
* Budget session (exact decomposition, post hoc): in Rahul H5 the 6-7 positions held through
  2026-02-01 account for 106% of Var(15) - Var(30) (Budget-day intraday segments +231 / +276
  points^2, their other intraday sessions +140 / +146, overnight gaps +2 / +4; all other paths
  -22 / -26). The earlier attribution to the 2026-02-03 gap was not supported and was corrected.
* Multi-day risk composition: overnight segments carry 17-41% of hedged variance in 5-day cells;
  IV changes (vega term) 33-55%. The synthetic "overnight floor" is only partly supported.
* Survivorship: the Phase 5A move-tercile reweighting used the realised future move
  (retrospective only; up to 10% SD change); prospective entry-time IPW changes SD(15) by <= 1%.
  Rahul H5 ATM CE completion 84% (E2: 96%). Broken paths' P&L is unidentified.
* Sensitivities (delta variants incl. trading clock, financing, implied carry, IV fallback) change
  headline gross SDs by a few points at most; zero financing shifts means (Senthil H5 CE 15 min
  -13.3 -> -24.4). Negative HE: none.

### 14.4 Validation

* Accounting audit: the discounted-gains identity (independent formula) equals the ledger and the
  stored results to <= 1.0e-10 points over 42,360 strategy x scenario x cost ledgers of 884
  stratified/targeted paths (negative and positive hedges, financing, carry, missed rebalances,
  expiry-shortened, delayed executions, E2 exits, 0 and 5 bp). Costs are discounted from their own
  dates (interest on early costs included; mean excess over exit-discounted sum 0.018%, max 0.10%).
* Independent raw-row reconciliation: 128 paths (127 completed), 4,572 scenario x cost x strategy
  comparisons, max |difference| 1.3e-10 points, prices and trade counts identical.
* Timing audit: 0 violations; IV rows never after the decision; all rebalances execute one bar after
  the decision; option and hedge legs on the same bar at entry and exit (asynchronous exposure would
  have been mean 0.3 / p99 7.9 points at entry).
* Synthetic BS: corrected leading-order theory for the engine schedule gives SD(15)/SD(60) = 0.524
  (0.5 without the 1-bar delay); simulations 0.524 / 0.530 / 0.519 (3 seeds x 1,500 paths, CIs
  cover 0.524 and exclude the old benchmark 0.47); 5-day theory 26.6-26.8 vs simulated 26.9-28.1.
* Tests: see §14.8.

### 14.5 Defects found (development, and in the review)

During development (before performance results were inspected): paths planned over the
development-only day list (fixed), 2030 synthetic dates (moved to 2020), vendor closes in the
reconciliation JSON (removed). In the review (development results known; no holdout result
exists): holdout command unable to compute statistics and blind to configuration changes (fixed;
hash-verified manifest), boundary exclusions classified after initiation (classification only),
incomplete break-even analysis, wrong synthetic benchmark, unsupported Budget/overnight
explanations, missing multiplicity control, reconciliation sharing the engine module's ledger.
Every previous ledger value is bit-identical after the re-run (1.19 M result rows compared).

### 14.6 Runtime and storage

Experiment 77 s (Rahul) + 65 s (Senthil) wall, 4 workers, peak worker RSS 0.38 / 0.73 GB (7
scenarios); local outputs 22 MB + 18 MB (`data/derived/hedging/`, git-ignored); stats incl.
multiplicity ~1.5 min; review ~0.5-1 min; audit ~2 min; decomposition ~3 min; reconciliation ~3 min.

### 14.7 Candidate freeze

`reports/hedging_development_freeze_candidate.json`: protocol version + SHA-256, SHA-256 of 21
material code / protocol / reference files, frozen configuration and its hash, IV digest, data
boundaries, rules, costs, metrics, statistical method, seeds, development result hashes, holdout
plan, limitations. Status CANDIDATE, `authorised: false`.

### 14.8 Tests

Full suite after the review: **1,064 passed, 0 failed, 0 skipped** (916 pre-Phase-5A + 115 Phase 5A
+ 33 review regression tests in `tests/test_hedging_review.py`).

### 14.8a Corrective review of 96b20af (holdout machinery; no holdout statistic exists)

* Holdout inference now tests exactly the 8 planned Rahul ATM cells per primary family (it would
  have used 24); OTM / ITM are separate secondary families with independent date draws
  (`inference.analyse_holdout`; protocol §7.5). Development 48-cell families unchanged.
* Zero / negligible bootstrap SE, non-finite estimates or replicates and sparse cells get explicit
  non-testable statuses with p = 1 (identical strategies previously gave p = 1/(B+1)). No
  development result changed: all 372 family cells testable, every p-value identical.
* `replication.score`: deterministic per-cell replication classification against the matching
  Rahul development cell (unrounded differences now stored), fixed denominator 8.
* Explicit Arrow schemas for path/result Parquet (first-record schema inference could drop
  columns; development outputs already complete); strict JSON everywhere (1,728 `Infinity` tokens
  replaced by `null` + unbounded flags).
* `freeze.verify` now checks material list (= holdout import closure: 13 modules and 3 reference
  files were missing), protocol, configuration, statistical rules, plan, boundaries, development
  results, local data manifests, replication reference, reviewer identity and date, and equality
  with the reviewed candidate except the authorisation block; outdated "overnight floor"
  limitation corrected.
* `holdout.run_pipeline` / `summarise` produce every pre-specified output with a checklist; tested
  end to end on a synthetic market in temporary directories; repository-state tests isolated.

### 14.9 Holdout status and next steps (historical record, before the holdout evaluation)

No holdout row was read and no holdout hedging statistic exists (guarded and tested; max exit date
2026-03-30). `python -m hedging.holdout` refuses unless `--confirm-single-holdout-evaluation` is
given, `reports/hedging_development_final.json` exists with `authorised: true`, every material
hash in it equals the repository, and no holdout output exists. The pre-specified holdout
procedure, primary comparisons and interpretation criteria are in protocol §7.4. Next: independent
reviewer authorisation, then the single holdout run.

## 15. Phase 5B: single holdout evaluation (`reports/hedging_holdout.md`; run once 2026-12-17)

* **Procedure.** The reviewer copied the candidate manifest to `reports/hedging_development_final.json`
  with `authorised: true` (reviewer declaration: "ChatGPT (AI code and statistical review)",
  2026-12-17) in commit `1b23872`. `python -m hedging.holdout --confirm-single-holdout-evaluation`
  verified every material, configuration, protocol, boundary and development-result hash, ran the
  frozen engine once on Rahul trade dates 2026-04-01 .. 2026-07-24 and wrote
  `data/derived/hedging_holdout/rahul/` (local) and `reports/hedging_holdout.json` (SHA-256
  `d5a364b6d90d01fe7ce473a1f270e13ffcbb7e6aa2439c11e8c497f68b76f308`). Simulation 51.8 s, statistics
  2.8 s. The report `reports/hedging_holdout.md` is generated from saved JSON only
  (`python -m hedging.report_holdout`; 28 of 28 output checks pass). No method, parameter, filter or
  boundary was changed after any holdout statistic was seen.
* **Sample.** 78 official trading days; 5,064 initiated and 3,896 completed baseline configurations
  (76.9%; development Rahul 85.6%), 1,168 broken. Primary ATM cells: 1,732 initiated, 1,408 completed,
  161–202 completed paths per cell from at most 77 entry dates. Missed 15-minute rebalances 7.24%
  (development 3.24%), almost all `stale_iv_skip`.
* **Primary families** (8 Rahul ATM cells each, block 10, B = 10,000, Holm):

| family | holdout differences | development sign | Holm, development direction | classification |
| --- | --- | --- | --- | --- |
| gross SD, 60 min − static | −26.39 to −5.05 | 8/8 | 8/8 | replicated |
| gross SD, 30 min − 60 min | −1.28 to −0.31 | 8/8 | 0/8 | inconclusive |
| gross SD, 15 min − 30 min | −1.01 to +0.05 | 3/8 | 0/8 | inconclusive |
| net RMSE 5 bp, 15 min − 30 min | +0.75 to +5.97 | 8/8 | 8/8 | replicated |
| net RMSE 10 bp, 15 min − 30 min | +3.17 to +13.59 | 8/8 | 8/8 | replicated |

* Hourly versus static: gross SD reduction 5.05–26.39 index points (19.7–45.0% of the static SD).
  HE 0.902–0.943 at hourly or finer frequency (static 0.752–0.863). Break-even RMSE costs: hourly vs
  static 8.77–15.37 bp (identified in 8/8 cells); 30 vs 60 and 15 vs 30 minutes poorly identified in
  8/8 cells. No primary family contradicted; no frequency selected.
* Not identified from the saved aggregates: the causes of the lower completion, the doubled
  missed-rebalance rate, the more negative mean P&L of hedged puts and the larger implied-carry
  sensitivity (up to 17.3% of hedged SD versus 3.4% in development).

## 16. Phase 6: research publication and repository integration (2026-12-17)

* **Consolidated paper:** `reports/research_report.pdf` (A4, pandoc + pdfLaTeX) and
  `reports/research_report.md` (GitHub Markdown), both generated from the single source
  `reports/paper/research_report.src.md` with `reports/paper/references.bib` (every journal entry
  checked against its Crossref record) and `reports/paper/preamble.tex`.
* **Single source of numbers:** `src/publication/values.py` reads committed JSON only, verifies the
  SHA-256 of the holdout result, both manifests, the development result and the protocol before
  reading, and supplies every headline value and table to the paper. README, this file and
  `docs/` quote the same values; `src/publication/checks.py` verifies them.
* **Figures:** `reports/figures/publication/` (vector PDF for the paper, PNG for GitHub) drawn from
  saved aggregates only, including vector redraws of the binomial-convergence, variance-reduction and
  skew figures from the same JSON series; the stage-report figures are unchanged.
* **Documentation:** `README.md` rewritten as the public landing page; `docs/methodology.md`
  (implementation conventions) and `docs/reproducibility.md` (A: report from aggregates; B: rebuild
  from archives; C: holdout provenance) added; `pyproject.toml` description, version and the `report`
  extra updated (no dependency of the research code changed).
* **Integrity:** no file in `src/data`, `src/pricing`, `src/iv`, `src/hedging`, `data/`, the protocol,
  either manifest or any `reports/*.json` was modified; the 42 material hashes, the development
  result hashes and the holdout digest still match (`python -m publication.checks`).
* **Bibliography note:** the Liu and Singh (1992) moving-block chapter could not be verified at page
  level and was not cited; Merton (1973) and Hall and Wilson (1991) are cited without page ranges
  because their Crossref records give the first page only.
* **Editorial and technical revision (2026-12-17, after external review of the first Phase 6
  package).** The paper, README and docs were rewritten for an external readership (abstract 211
  words; main text about 15% shorter including tables). Corrections: the residual-delta sign in the
  discretisation-variance derivation (now `Δ_t + h_t = Δ_t − Δ_decision` with `h = −Δ`); the
  bootstrap tests are described as null-centred percentile tests with a common bootstrap scale (the
  protocol's word "studentised" is retained only as a quotation); the holdout's prior data-quality
  exposure is stated wherever design freezing is mentioned; the residual-risk decomposition is
  labelled as development-only; execution timing distinguishes bar label, availability, decision and
  the one-to-five-bar fill window; the risk-reversal finding states its source-specific maturity
  coverage (Senthil 2–90 days, Rahul 2–30 days). The README figure's panel A now plots absolute
  SD reductions with the saved interval endpoints reversed and negated (the previous version divided
  the interval by the observed static SD, which treated the denominator as fixed). Pricing, IV,
  data and development-diagnostic numbers in the paper are now filled from JSON; the remaining
  literal facts are tested against their stage reports. The build checks pandoc's version, the TeX
  format file and the LaTeX packages before compiling and preserves pdflatex's own output when no log
  is written.
* **Control-variate bias estimates (reconciliation with §10).** §10's "<= 4.2% at n >= 1,000" is
  the paired estimate of the pricing validation: |mean(in-sample − exact-coefficient estimate on the
  same draws)| divided by the SD of one exact-coefficient run, maximum 4.16% (call K/S = 1.00,
  n = 1,000; 4.15% with the in-sample SD as denominator) and 13.4% at n = 100. The direct estimate,
  |mean error of the in-sample estimator against the closed form| / its SD, gives 4.47% (call K/S =
  1.05, n = 1,000) and 13.0% at n = 100. The two differ because the direct estimate also contains the
  exact-coefficient estimator's own realised mean error (−0.71% of SD, standard error 0.32%, at K/S =
  1.05, n = 1,000), which the paired difference cancels. The paper reports the paired estimate as the
  principal figure and the direct estimate as a cross-check. (An earlier draft of this section
  described §10's 4.2% as incorrect; that was a misreading and has been withdrawn.)
* **Validation state (2026-12-17, Phase 6 final correction pass):** full suite 1,166 passed, 0 failed, 0 skipped
  (1,109 existing + 57 in `tests/test_publication.py`), with the local archives and stores present.
  `python -m publication.checks`: 8 of 8 checks pass. A clean-directory build with no `data/` tree
  reproduces the committed Markdown and PDF byte for byte on the reference toolchain (pandoc 3.11,
  pdfTeX 1.40.29); tests also cover a missing pandoc, pandoc without LaTeX and an incomplete LaTeX
  installation.
