# PROJECT STATUS

Single source of truth for future sessions. Read this instead of relying on chat history.

- **Phase completed:** Phase 1 — durable data foundation
- **Last audit run:** full 15,504,535-row Rahul pass + 12 Senthil members
  (`reports/data_foundation_audit.json`)
- **Next phase:** Phase 2, defined at the bottom of this file

---

## 1. Objective

NIFTY options pricing, implied volatility and dynamic delta hedging, built on 1-minute
historical option data. Planned as a <10-prompt build; each phase must leave the repo in a
state a fresh session can pick up from this file alone.

**Phase 1 deliberately contains no Black-Scholes, no Greeks, no IV solver, no Monte Carlo,
no binomial pricing and no hedging logic.** Do not add them retroactively; they belong to
later phases.

## 2. Raw data sources

Both archives live in `data/raw/`, are **immutable**, **git-ignored**, and are always read
as compressed streams — never extracted, never fully loaded.

| Source | Path | Kaggle slug | Size | Span |
| --- | --- | --- | --- | --- |
| Rahul / Dhan | `data/raw/rahul/nifty-options-weekly-1min-2025-01-01-to-2026-07-25.zip` | `rahultr1/nifty-options-weekly-1min-2025-01-01-to-2026-07-25` | 340 MB zip / 1.88 GB CSV | 2025-01-01 .. 2026-07-24 |
| Senthil | `data/raw/senthil/historical-nifty-options-2024-all-expiries.zip` | `senthilkumarvaithi/historical-nifty-options-2024-all-expiries` | 426 MB zip / 2.72 GB | 2024 trade dates |

The two sources are treated as **independent**; Senthil semantics are never assumed to
match Rahul.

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

## 4. Canonical schema (`src/data/schema.py`)

`CanonicalBar` fields, in order:

```
timestamp_utc  timestamp_ist  trade_date  expiry_date  dte  strike  option_type
open  high  low  close  volume  open_interest  spot  source  tradeable
```

plus `meta: SourceMeta(strike_relative, source_iv, expiry_code, source_file)` — non-canonical,
never usable for identity, joins or pricing truth.

**Canonical contract identity: `(expiry_date, strike, option_type)`** — `ContractId`.
Bar identity: `BarKey = (contract_id, timestamp_utc)`.

Invariants enforced in `__post_init__` (a violating bar cannot be constructed):

- both timestamps timezone-aware, same instant, correct zones;
- `dte == (expiry_date - trade_date).days`, `expiry_date >= trade_date`;
- `tradeable == (volume > 0)`;
- OHLC ordering and non-negativity.

## 5. Expiry-code evidence

`expiry_code` 1/2/3 = 1st/2nd/3rd upcoming expiry **for this download**. Evidence, all
re-measured by `data.audit` from the archive itself:

| Trade date | code 1 | code 2 | code 3 |
| --- | --- | --- | --- |
| 2025-01-02 | 38.65 | 369.00 | 515.75 |
| 2025-08-28 | 49.05 | 226.00 | 373.10 |
| 2025-09-09 | 31.40 | 248.65 | 362.65 |
| 2026-01-06 | 28.70 | 225.15 | 350.25 |

ATM straddle close at **15:29 IST** — 12/12 values match the supplied empirical evidence to
within 0.25. Straddle level rises monotonically with `expiry_code` on 8/8 probes (4 dates ×
open and close). This empirical definition **overrides current Dhan documentation**.

## 6. Architectural decisions

1. **Streaming everywhere.** `zipfile` + `TextIOWrapper` + `csv` reader; generators only.
   A 200k-bar walk of the 1.88 GB CSV grows RSS by well under 200 MB (asserted in tests).
2. **Raw immutability.** Archives are opened read-only; a test asserts bytes and mtime are
   unchanged after a read.
3. **Identity never floats.** `strike_relative` is metadata; `strike_price` is identity.
4. **Supplied IV is not truth.** Kept as `meta.source_iv`; zero/negative becomes `None`.
5. **Zero-volume bars are kept, not dropped**, and flagged `tradeable=False`.
6. **Fail closed on expiries.** No weekday arithmetic anywhere. Two reference files:
   - `data/reference/nifty_expiries.csv` — 20 NSE-verified 2025 dates only;
   - `data/reference/nifty_expiry_coverage.csv` — windows over which the manual NSE listing
     was read contiguously (2025-01-01..2025-01-30, 2025-07-24..2025-10-20).
   Resolution requires the trade date to sit inside a window **and** the window to contain
   the requested code; otherwise `InsufficientCalendarError`. This stops a March-2025 trade
   date from silently resolving "code 1" across a gap to the July-2025 expiry.
7. **Explicit skip policy.** `RahulReader(on_unresolved="skip")` is opt-in for auditing and
   counts every skipped row plus its trade date. The default is `"raise"`.
8. **Dataset-supplied expiry lists stay out of the reference file** even when they agree.

## 7. Unresolved issues

1. **(Major) No authoritative NSE expiry calendar.** Only 20 verified dates, all 2025.
   Consequence: only **63 of 387** Rahul trading days (16.28%) can resolve all three expiry
   codes; the rest fail closed. This is the single blocker for using the full archive.
2. **Coverage-window completeness is operator-asserted**, not machine-verified. If the
   manual NSE listing skipped a date inside a window, resolution there could be wrong.
3. **No cross-source reconciliation** — Senthil is 2024, Rahul is 2025-26, so the spans do
   not overlap and no bar-level cross-validation is possible.
4. **Senthil has no spot**; index minute files exist but are not joined.
5. **The 2026-07-14 vs 2026-07-24 discrepancy** in the pre-existing notes is resolved in
   favour of the measurement, but the vendor's own coverage claim was never verified.
6. Weekly-expiry weekday rules are unusable: verified data contains overlapping
   25-SEP-2025 / 30-SEP-2025, a 5-day 28-AUG→02-SEP gap, and a **Monday** 20-OCT-2025.

## 8. Repository map

```
src/data/schema.py           canonical bar, contract identity, OHLC rules
src/data/timeutils.py        UTC <-> Asia/Kolkata, session bounds
src/data/expiry_calendar.py  verified calendar + coverage windows + code resolution
src/data/rahul_reader.py     streaming Rahul ZIP reader
src/data/senthil_reader.py   streaming Senthil ZIP reader
src/data/validation.py       streaming integrity stats, duplicate detection
src/data/audit.py            real-data audit CLI -> reports/
src/data/errors.py           explicit exception hierarchy
data/reference/*.csv         NSE-verified expiries + coverage windows (committed)
tests/                       143 tests, all passing
reports/data_foundation_audit.{json,md}
```

Run tests: `.venv/bin/python -m pytest`
Run audit: `PYTHONPATH=src .venv/bin/python -m data.audit`
(`PYTHONPATH=src` is required: the repo root also has a `data/` directory.)

## 9. Recommended Phase 2 (do this next)

**Phase 2 = authoritative expiry calendar + canonical processed store. Still no pricing.**

1. Acquire a complete, verifiable NIFTY expiry calendar for 2024-01 .. 2026-12 from NSE
   (contract-wise price-volume listings, or the derivatives contract master), storing
   provenance per date. Extend `data/reference/nifty_expiries.csv` with `verified=true`
   rows and widen `nifty_expiry_coverage.csv` to the windows actually read.
2. Add a calendar-integrity checker: no duplicate dates, no expiry on a known market
   holiday, every Rahul trade date inside some coverage window; report gaps explicitly.
3. Promote the full Rahul archive to a partitioned canonical store under
   `data/processed/` (Parquet, partitioned by `trade_date`, written in streaming chunks
   with the `RahulReader` default `on_unresolved="raise"` policy so nothing silent slips
   through). Do the same for Senthil, joining `2024/2024Nifty/` index bars to fill `spot`.
4. Emit per-partition manifests (row counts, contract counts, zero-volume share, duplicate
   check) into `data/audit/`.
5. Only after the store validates clean, start Phase 3 (Black-Scholes + IV solving).
