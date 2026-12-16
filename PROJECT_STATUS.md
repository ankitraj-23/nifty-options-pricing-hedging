# PROJECT STATUS

Single source of truth for future sessions. Read this instead of relying on chat history.

- **Phases completed:** Phase 1 (data foundation), Phase 2a (authoritative NSE expiry calendar,
  commit `44a86b5`, pushed), Phase 2b (canonical Parquet stores, quality flags, profiling,
  hedging-feasibility study; committed as `feat: build and validate canonical NIFTY options
  datasets`, not pushed).
- **Reports:** `reports/phase2b_dataset_profile.{json,md}` (all Phase-2b numbers below),
  `reports/expiry_calendar_audit.{json,md}`, `reports/data_foundation_audit.{json,md}`.
- **Next phase:** Phase 3, defined at the bottom of this file.

---

## 1. Objective and ground rules

NIFTY options pricing, implied volatility and dynamic delta hedging (15 / 30 / 60-minute and
daily rebalancing) on 1-minute historical data. No Black-Scholes, Greeks, IV solver, Monte Carlo,
binomial pricing or hedging exists yet. Every phase leaves the repo resumable from this file.

## 2. Data sources

| Source | Path (git-ignored, immutable) | Size | Span |
| --- | --- | --- | --- |
| Rahul / Dhan (`rahultr1/nifty-options-weekly-1min-2025-01-01-to-2026-07-25`) | `data/raw/rahul/…zip` | 340 MB zip / 1.88 GB CSV | 2025-01-01 .. 2026-07-24 |
| Senthil (`senthilkumarvaithi/historical-nifty-options-2024-all-expiries`) | `data/raw/senthil/…zip` | 426 MB zip / 2.72 GB | 2024 |

SHA256 of both zips is identical before and after every build of this session.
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

Validation state (2026-12-16): `pytest` 357 passed, 0 failed, 0 skipped; both stores rebuilt
twice with all 1,040 Parquet files byte-identical; raw archive SHA256 unchanged;
`data.expiry_audit` all gates pass.

```
.venv/bin/pip install -e ".[dev,store]"
.venv/bin/python -m pytest
PYTHONPATH=src .venv/bin/python -m data.build_store rahul      # needs the probe cache
PYTHONPATH=src .venv/bin/python -m data.build_store senthil
PYTHONPATH=src .venv/bin/python -m data.dataset_profile
PYTHONPATH=src .venv/bin/python -m data.query rahul 2025-09-30 24800 CE --from 2025-09-22 --to 2025-09-30
```

Environment: project `.venv`, Python 3.14.10, pytest 9.2.0, pyarrow 26.0.1, numpy 2.5.5. The old
broken venv is kept, git-ignored, as `.venv.broken-py3.13-20261216/`.

## 10. Recommended Phase 3

Black-Scholes pricing and implied-volatility solving on `iv_candidate` rows, acting only on bar t
at t+1 minute, with documented rate/dividend assumptions and arbitrage-bound checks; start with
Senthil (full chains) and Rahul ≤ 1-day horizons; report IV-solve failure rates per moneyness/DTE
bucket. Hedging (Phase 4) must use prospective entries, report broken as well as complete paths,
and quantify the survivorship bias of §6.
