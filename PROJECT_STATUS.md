# PROJECT STATUS

Single source of truth for future sessions. Read this instead of relying on chat history.

- **Phases completed:** Phase 1 (data foundation) and Phase 2a (authoritative expiry calendar)
- **Last audits run (2026-12-16):** `reports/expiry_calendar_audit.{json,md}` (calendar + full
  Rahul pass + official per-contract check on every Rahul trade date) and
  `reports/data_foundation_audit.{json,md}` (Phase-1 full 15,504,535-row pass, re-run)
- **Next phase:** Phase 2b, defined at the bottom of this file
- **Git:** the calendar work is committed as `fix: rebuild and validate NSE expiry calendar`.
  The Parquet-store work (§7.7) is deliberately **still uncommitted** in the working tree.

---

## 1. Objective

NIFTY options pricing, implied volatility and dynamic delta hedging, built on 1-minute
historical option data. Each phase must leave the repo in a state a fresh session can pick up
from this file alone.

**No Black-Scholes, Greeks, IV solver, Monte Carlo, binomial pricing or hedging exists yet.**
Do not add them before the canonical store validates (Phase 2b).

## 2. Data sources

### Kaggle archives (immutable, git-ignored, always read as compressed streams)

| Source | Path | Kaggle slug | Size | Span |
| --- | --- | --- | --- | --- |
| Rahul / Dhan | `data/raw/rahul/nifty-options-weekly-1min-2025-01-01-to-2026-07-25.zip` | `rahultr1/nifty-options-weekly-1min-2025-01-01-to-2026-07-25` | 340 MB zip / 1.88 GB CSV | 2025-01-01 .. 2026-07-24 |
| Senthil | `data/raw/senthil/historical-nifty-options-2024-all-expiries.zip` | `senthilkumarvaithi/historical-nifty-options-2024-all-expiries` | 426 MB zip / 2.72 GB | 2024 trade dates |

Both are present locally; SHA256 of each zip was identical before and after this session's
reads.

### Official NSE sources (expiry authority)

| Source | Use | Where recorded |
| --- | --- | --- |
| NSE F&O UDiFF Common Bhavcopy Final, `https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip` | per-trade-date listed NIFTY index-option expiries (`TckrSymb=NIFTY`, `FinInstrmTp=IDO`); official daily OHLC + OI per contract | `data/reference/nse_udiff_provenance.csv` (URL, HTTP status, time, bytes, SHA256, parser version per date) |
| Independent re-retrieval of every ledger date | authenticity of the cache | `data/reference/nse_udiff_verification.csv` |
| Circular NSE/FAOP/68747 (25-Jun-2025) | Thursday→Tuesday switch; long-dated realignments at 31-Jul-2025 EOD | `data/reference/nse_expiry_realignments.csv` |
| Circular NSE/FAOP/71876 (18-Dec-2025) | 31-Mar-2026 → 30-Mar-2026 | same |
| Holiday circulars NSE/FAOP/59723, 61517, 64959, 65588, 71777, 72262 | F&O trading holidays 2024–2026 | `data/reference/nse_fo_trading_holidays.csv` |

Circular rows carry the PDF URL and the SHA256 of the copy read on 2026-12-16. Circulars are
used only to **cross-check** the bhavcopies, never to create or move an expiry.

## 3. Validated dataset facts (measured by `src/data/audit.py`)

### Rahul (full-file pass)

- 15,504,535 data rows; header matches the documented 15-column schema exactly.
- Timestamps `2025-01-01T03:45:00+00:00` .. **`2026-07-24T09:59:00+00:00`** (UTC, all
  offset-aware). **This end date differs from the earlier note of 2026-07-14** — the extra
  days are real rows. Do not hard-code the older bound.
- 387 distinct IST trade dates; 03:45 UTC = 09:15 IST, 09:59 UTC = 15:29 IST.
- `expiry_code` ∈ {1, 2, 3} only (6,083,791 / 5,142,131 / 4,278,613 rows).
- CE 7,746,493 / PE 7,758,042.
- 21 `strike_relative` labels (ATM, ATM±1..±10). **All 21 map to many physical strikes**
  (ATM alone spans 108 distinct strikes) — proof the label cannot be identity.
- Strikes 10800 .. 67100.
- Zero-volume rows: 2,136,362 = **13.7789%**.
- Non-positive supplied IV: 485,015 = **3.1282%**.
- OHLC violations: **0**.

### Senthil

- 1,402 per-contract option CSVs + 12 NIFTY **index** minute files (`2024/2024Nifty/`) +
  one dataset-supplied `2024/expiry.csv`.
- Every option filename parses as `NIFTY-<expiry>-<tradedate>.csv` with expiry ≥ trade date.
- 60 distinct expiries from filenames; **exactly equal**, both directions, to the dataset's
  own `expiry.csv`. That file also lists 02/09/16/23/30-JAN-2025, matching the NSE-verified
  January 2025 dates — independent corroboration.
- Reference member `2024/2024APR/NIFTY-02MAY24-30APR24.csv` reproduces the prior audit
  **exactly**: 60,601 rows, 375 minutes, 86 CE / 86 PE strikes, 20250–24500 at 50-point
  spacing, 36.07% zero-volume, 12.30% zero-OI, 0 duplicates, 0 OHLC violations.
- Option rows carry a bare `HH:MM` clock — **the date comes from the filename**.
- No spot column. `spot` is `None` for this source; the bundled index files are a candidate
  join for a later phase.
- Its 60 filename expiries are all **officially listed by NSE on the file's trade date**
  (1,402/1,402 members); 59 settled, and `2025-12-24` is the pre-realignment date of the
  Dec-2025 quarterly (see §5).

## 4. Canonical schema (`src/data/schema.py`)

`CanonicalBar` fields, in order:

```
timestamp_utc  timestamp_ist  trade_date  expiry_date  dte  strike  option_type
open  high  low  close  volume  open_interest  spot  source  tradeable
```

plus `meta: SourceMeta(strike_relative, source_iv, expiry_code, source_file, spot_source)` — non-canonical,
never usable for identity, joins or pricing truth.

**Canonical contract identity: `(expiry_date, strike, option_type)`** — `ContractId`.
Bar identity: `BarKey = (contract_id, timestamp_utc)`.

Invariants enforced in `__post_init__` (a violating bar cannot be constructed):

- both timestamps timezone-aware, same instant, correct zones;
- `dte == (expiry_date - trade_date).days`, `expiry_date >= trade_date`;
- `tradeable == (volume > 0)`;
- OHLC ordering and non-negativity.

## 5. Expiry calendar and expiry-code semantics

### 5.1 How expiries are resolved

`ListedExpiryCalendar` (authoritative) reads `data/reference/nse_expiry_listings.csv`: for every
trade date, the ascending NIFTY index-option expiries **NSE listed in that day's bhavcopy**.
`expiry_code N` → the N-th entry. The expiry day itself is code 1. No weekday rule, no holiday
guess, no third-party calendar, no vendor expiry list.

`ExpiryCalendar` (flat, derived) reads `data/reference/nifty_expiries.csv`, where
`verified=true` ⇔ the expiry **settled** (it appears in its own trade date's listing), with
machine-derived coverage `2024-01-01..2026-08-21`. It agrees with the listings on all
1,161 Rahul (trade_date, code) pairs. Both fail closed with `InsufficientCalendarError`.

### 5.2 Calendar facts (measured)

- 964 calendar dates probed (2024-01-01..2026-08-21): **656 bhavcopies, 308 official 404s**.
  All 964 re-retrieved independently: 656/656 byte-identical SHA256 + identical listings,
  308/308 re-confirmed 404.
- **138 verified (settled) expiries**, 2024-01-04 .. 2026-08-18 (52 in 2024, 53 in 2025,
  33 in 2026). 12 dates were listed then realigned and never settled; 18 listed expiries lie
  beyond coverage (verified=false). 0 duplicate rows, 0 verified/status conflicts.
- Weekdays of settled expiries: 83 Thu, 47 Tue, 4 Wed, 4 Mon. Holiday-shifted:
  2024-04-10, 2024-08-14, 2025-04-09, 2025-04-30 (Wed); 2025-10-20, 2026-03-02, 2026-03-30,
  2026-04-13 (Mon). **No weekday rule reproduces this.**
- 38/39 weekday 404s match a located NSE holiday circular. **2024-01-22** (special closure)
  has no located F&O circular; neither dataset has rows on it. Muhurat sessions 2024-11-01 and
  2025-10-21 have bhavcopies; weekend sessions 2024-01-20, 2024-03-02, 2024-05-18,
  2025-02-01, 2026-02-01 have bhavcopies. No settled expiry falls on a holiday.
- All 12 circular realignments appear exactly at the documented cut-over, with identical
  contract counts on both sides.
- Rahul codes 1–3 use 85 distinct expiries, 2025-01-02 .. 2026-08-11 (code 3 on the final
  trade date 2026-07-24 → 2026-08-11); all are settled inside coverage.

### 5.3 September 2025 (Phase-1 error, corrected)

Phase 1 listed both 25-SEP-2025 and 30-SEP-2025 as verified and resolved 24-SEP-2025 code 1 →
25-SEP. **That was wrong.** 25-SEP-2025 was a listed NIFTY contract date from 2024-09-27 to
**2025-07-31** (198 contracts that day); in the **2025-08-01** bhavcopy it is gone and
30-SEP-2025 appears with the same 198 contracts. The two were never listed together and
25-SEP never settled. This is NSE/FAOP/68747's realignment "on July 31, 2025 EOD".
Phase 1's manual lookup most likely saw a contract that traded until 31-Jul (inference).

| Trade date | code 1 | code 2 | code 3 | Phase-1 answer |
| --- | --- | --- | --- | --- |
| 2025-09-10 | 2025-09-16 | 2025-09-23 | 2025-09-30 | code 3 = 25-SEP ✗ |
| 2025-09-17 | 2025-09-23 | 2025-09-30 | 2025-10-07 | codes 2,3 wrong |
| 2025-09-24 | 2025-09-30 | 2025-10-07 | 2025-10-14 | all three wrong |
| 2025-09-25 | 2025-09-30 | 2025-10-07 | 2025-10-14 | all three wrong |

The Phase-1 calendar was wrong on 21 of the 218 pairs it answered (10–25 Sep 2025). Regression
tests pin all 12 cells above for both resolvers (`tests/test_expiry_calendar.py`).
`25-SEP-2025` is preserved in `nifty_expiries.csv` as `listed_then_migrated` with
`first_listed_on=2024-09-27`, `last_listed_on=2025-07-31`.

### 5.4 What expiry_code means for this download

**CONFIRMED (measured on every Rahul trade date):**
- Official fingerprints, all 387 trade dates × 3 codes: on **1,161/1,161** pairs both
  (a) traded (volume > 0) Rahul daily high/low inside NSE's official traded range and
  (b) Rahul 15:29 OI within 10% of NSE end-of-day OI peak at the expiry the calendar resolves,
  among the first 6 listed expiries. Traded containment rate for the resolved expiry: 1.0 on
  every pair (51,631 fragments); best other expiry median 0.074. OI-match median 0.976 vs 0.048.
  384 official per-contract bhavcopies were downloaded for this; all byte-identical to the ledger.
- Data-quality finding: 478 Rahul fragments have only zero-volume minutes; **385 of them carry
  prices outside that day's official traded range** (closes carried from earlier sessions), and
  229 fragments map to contracts NSE reports as untraded that day. Zero-volume bars are not
  prices and must never feed pricing or IV.
- Rollover continuity: of 1,158 code transitions across 386 consecutive day pairs, 1,107 agree
  with the calendar's prediction (open interest carried overnight by the same contract), 9 agree
  weakly, 42 lack boundary-spanning fragments, **0 contradict**. Codes shift by one on all 82
  post-expiry days.
- ATM straddle rises strictly with code on 690/690 (date, minute) probes; 12/12 supplied
  Phase-1 straddle values reproduce within 0.25. On the 82 days code 1 expires, its 15:29
  straddle is a median 0.16× its 09:15 value (other days 0.87×); code-1 15:29 straddle median
  is 24.05 at DTE 0 vs ≥140 at every DTE ≥ 1.

**INFERRED:** expiry_code N = the N-th nearest NIFTY expiry listed by NSE on that trade date —
weekly, monthly or quarterly alike, following holiday shifts and realignments, rolling the
trading day after each expiry. The vendor does not document this; it is established for this
download only. Straddle evidence alone is necessary but not sufficient.

**UNRESOLVED:** verification is end-of-day (daily range + OI); individual minute bars are
vendor-supplied and not checked against an official minute source.

## 6. Architectural decisions

1. **Streaming everywhere.** `zipfile` + `TextIOWrapper`; generators only. The full
   calendar-validation pass over 15.5M rows peaks at ~120 MB RSS.
2. **Raw immutability.** Archives opened read-only; tests assert bytes and mtime unchanged.
3. **Identity never floats.** `strike_relative` is metadata; `strike_price` is identity.
4. **Supplied IV is not truth.** Kept as `meta.source_iv`; zero/negative becomes `None`.
5. **Zero-volume bars are kept**, flagged `tradeable=False`.
6. **Expiries come only from official NSE bhavcopies**, per trade date, with SHA256 provenance;
   no weekday arithmetic in any derivation module (a structural test enforces it; the
   audit-only `calendar_validation.py` may classify official 404s by weekday and is proven not
   to be imported by derivation code).
7. **Fail closed.** Uncovered trade dates or short listings raise; `RahulReader` defaults to
   `on_unresolved="raise"`.
8. **Dataset-supplied expiry lists are cross-checks only**, never sources.
   Zero-volume Rahul bars are excluded from price evidence (they can be stale by days).
9. **Circulars annotate, bhavcopies decide.** Realignment/holiday CSVs are hand-transcribed
   from circulars and audited against the bhavcopies; they never create a date.

## 7. Open issues and assumptions

1. **Contract identity across a realignment.** `(expiry_date, strike, option_type)` is correct
   per trade date, but a contract's expiry_date can change mid-life (Senthil 2024 files carry
   `2025-12-24`, realigned to `2025-12-30`). Cross-period joins must map via
   `nse_expiry_realignments.csv`. No Rahul code 1–3 contract is affected.
2. **End-of-day verification only** (§5.4).
3. **2024-01-22** non-trading day lacks a located F&O circular (secondary sources confirm the
   closure).
4. **Coverage ends 2026-08-21.** 18 listed expiries after that are unverified; none is needed by
   either dataset. Extend with `nse_acquire --from 2026-08-22 --to <today>` if ever needed.
5. **No cross-source bar reconciliation** (Senthil 2024 vs Rahul 2025-26 do not overlap).
6. **Senthil spot** relies on the dataset's own index minute files (not officially reconciled).
7. **Uncommitted Parquet-store work (Phase 2b, not validated):** untracked
   `canonical_store.py`, `build_store.py`, `processed_audit.py`, `spot_index.py`,
   `phase2_audit.py` and their tests (`test_canonical_store.py`, `test_build_store.py`,
   `test_spot_index.py`, `test_phase2_real_data.py`); plus unstaged edits to `schema.py`
   (`meta.spot_source`), `senthil_reader.py` (spot join, rejection counting), `errors.py`
   (`classify_rejection`) and the rejection-counting part of `rahul_reader.py`. The committed
   calendar does not import any of it. A **stale** `data/processed/senthil/` store (444 MB,
   git-ignored) predates `build_store.py`, so 2 tests in `test_phase2_real_data.py` fail
   (`rows_reconcile`, `expiry_authority` missing). Rebuilding it is Phase 2b work.
8. **Environment.** `.venv/` was rebuilt on 2026-12-16 with Python 3.14.10 (the only interpreter
   installed; no 3.12/3.13, conda, pyenv or uv) via
   `pip install "pytest>=8" "pyarrow>=15" "numpy>=1.26"` → pytest 9.2.0, pyarrow 26.0.1,
   numpy 2.5.5. The old venv (dead miniconda 3.13 interpreter) is kept, git-ignored, as
   `.venv.broken-py3.13-20261216/` (353 MB) and can be deleted once no longer wanted.

## 8. Repository map

```
src/data/schema.py              canonical bar, contract identity, OHLC rules
src/data/timeutils.py           UTC <-> Asia/Kolkata, session bounds
src/data/expiry_calendar.py     ListedExpiryCalendar (authoritative) + flat ExpiryCalendar
src/data/nse_udiff.py           official bhavcopy download/parse, provenance records
src/data/nse_acquire.py         acquire (online or --import-dir), --verify re-retrieval
src/data/build_calendar.py      listings -> reference CSVs (+ realignment annotations)
src/data/calendar_validation.py audit-only checks (structure, fingerprints, rollover, circulars)
src/data/expiry_audit.py        calendar audit CLI -> reports/expiry_calendar_audit.*
src/data/rahul_reader.py        streaming Rahul ZIP reader
src/data/senthil_reader.py      streaming Senthil ZIP reader
src/data/validation.py          streaming integrity stats, duplicate detection
src/data/audit.py               Phase-1 real-data audit CLI -> reports/data_foundation_audit.*
src/data/errors.py              exception hierarchy
src/data/{canonical_store,build_store,processed_audit,spot_index,phase2_audit}.py  Phase 2b (uncommitted, not validated)

data/reference/nse_expiry_listings.csv     per-trade-date official listings (11,808 rows)
data/reference/nifty_expiries.csv          flat calendar with status + evidence per expiry
data/reference/nifty_expiry_coverage.csv   machine-derived coverage window
data/reference/nse_udiff_provenance.csv    retrieval ledger (964 dates)
data/reference/nse_udiff_verification.csv  independent re-retrieval (964 dates)
data/reference/nse_expiry_realignments.csv circular-documented realignments (12)
data/reference/nse_fo_trading_holidays.csv circular-documented F&O holidays (46)
data/reference/rahul_trade_dates.csv       387 Rahul trade dates + codes present
data/reference/nse_udiff_cache/            distilled listings + probe rows (git-ignored)
```

Reproduce (with a working venv; `PYTHONPATH=src` is needed because the repo root has `data/`):

```
.venv/bin/python -m pytest
PYTHONPATH=src .venv/bin/python -m data.nse_acquire --from 2024-01-01 --to 2026-08-21           # cached dates are skipped
PYTHONPATH=src .venv/bin/python -m data.nse_acquire --from 2024-01-01 --to 2026-08-21 --verify  # ~16 min
PYTHONPATH=src .venv/bin/python -m data.build_calendar --rescan-rahul
PYTHONPATH=src .venv/bin/python -m data.expiry_audit        # writes reports/expiry_calendar_audit.*
PYTHONPATH=src .venv/bin/python -m data.audit               # writes reports/data_foundation_audit.*
```

## 9. Recommended Phase 2b (do this next)

**Canonical processed store. Still no pricing.**

1. Review the uncommitted Phase-2b files (§7.7) and commit them separately once validated.
2. Build the Rahul canonical store with `RahulReader(..., ListedExpiryCalendar, on_unresolved="raise")`
   — the preflight now passes for all 387 days / 15,504,535 rows.
3. Rebuild the stale Senthil store with the current `build_store.py` so its manifest carries
   `rows_reconcile` / `expiry_authority`; fix the 2 failing tests by rebuilding, not by editing
   assertions.
4. Decide and document how realigned contracts (2025-12-24 → 2025-12-30) are keyed across
   periods before any cross-period analysis.
5. Only after the stores validate clean, start Phase 3 (Black-Scholes + IV solving).
