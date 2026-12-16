# NIFTY Options — Pricing, Implied Volatility & Dynamic Delta Hedging

Research stack for NIFTY index options built on 1-minute historical data.

> **Status: Phase 1 (data foundation) and the authoritative expiry calendar are complete.**
> There is deliberately no pricing model, no implied-volatility solver, no Greeks and no hedging
> logic in this repository yet. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for the full state and
> the exact next phase.

## Purpose

Phase 1 builds the durable layer everything later depends on: one canonical representation of
an option bar, two streaming readers that never extract or fully load their multi-gigabyte
archives, an expiry calendar that refuses to guess, and an audit that measures the data rather
than trusting claims about it.

## Data provenance

| Source | Kaggle | Coverage | Notes |
| --- | --- | --- | --- |
| Rahul / Dhan | `rahultr1/nifty-options-weekly-1min-2025-01-01-to-2026-07-25` | 2025-01-01 .. 2026-07-24, 15,504,535 rows | UTC timestamps, ATM-relative labels, supplied IV, spot |
| Senthil | `senthilkumarvaithi/historical-nifty-options-2024-all-expiries` | 2024, 1,402 per-contract files | IST `HH:MM` clocks, date from filename, no spot |

Raw archives live under `data/raw/`, are **never modified or extracted**, and are **not
committed**. The two sources are treated as independent; nothing about Senthil's semantics is
assumed to match Rahul's.

## Known data limitations

**Zero-volume / stale bars.** 13.78% of Rahul rows and ~36% of a typical Senthil file have
`volume == 0`. These bars simply repeat the previous close: they are quotes, not trades.
They are **kept** (dropping them would silently distort minute grids) and flagged
`tradeable=False`. Any later backtest must not treat them as executable. Checked against NSE's official
daily ranges, the carried price can be days old: of 478 Rahul contract-days with only
zero-volume minutes, 385 lie outside that day's official traded range. Never use them as prices
or IV inputs.

**Supplied IV is not canonical.** The Rahul `iv` column contains zeros and other invalid
values (3.13% of rows are ≤ 0), and its pricing convention is undocumented. It is preserved
only as `meta.source_iv` and must never be used as ground-truth volatility. Phase 3 will
solve IV from prices.

**Contract identity is fixed, labels are not.** `strike_relative` (`ATM`, `ATM±1..±10`) is an
ATM-*relative label*, and spot moves: all 21 labels in the archive map to many different
physical strikes (`ATM` alone spans 108). Canonical identity is therefore

```
contract_id = (expiry_date, strike, option_type)
```

and `strike_relative` is metadata that structurally cannot participate in identity.

**Expiry resolution comes from NSE's own end-of-day files and fails closed.** Rahul stores only
`expiry_code ∈ {1,2,3}`. For each trade date, NSE's F&O UDiFF bhavcopy lists every live NIFTY
index-option expiry; sorted ascending, that listing *is* the 1st/2nd/3rd upcoming expiry. 656
bhavcopies + 308 official 404s cover every calendar date 2024-01-01 .. 2026-08-21, each with URL
and SHA256 (`data/reference/nse_udiff_provenance.csv`), and all 964 were independently
re-retrieved byte-identical (`data/reference/nse_udiff_verification.csv`).

No weekday rule is correct: NIFTY moved from Thursday to Tuesday expiries (NSE/FAOP/68747),
holidays move individual expiries (Monday 20-OCT-2025, Monday 30-MAR-2026, Monday 13-APR-2026),
and existing contracts were **realigned** mid-life. In particular **25-SEP-2025 was never an
expiry**: it was a listed contract date until 31-JUL-2025 EOD, when NSE realigned it to
30-SEP-2025. The two were never live together. (The Phase-1 manual calendar listed both and
resolved 24-SEP-2025 code 1 to 25-SEP; that is corrected.)

Result: **all 387 Rahul trading days resolve all three expiry codes, and all 15,504,535 option
rows resolve** (Phase 1: 63 days, 3,320,270 rows). Resolution outside official coverage still
raises `InsufficientCalendarError`; there is no weekday-arithmetic fallback anywhere.

**Contract identity across realignments.** A contract's `expiry_date` can change during its
life (Senthil's 2024 files carry `2025-12-24`, later realigned to `2025-12-30`). Identity
`(expiry_date, strike, option_type)` is correct per trade date; joins across a realignment must
map old → new via `data/reference/nse_expiry_realignments.csv`. No Rahul code 1-3 contract is
affected.

**Other limitations.** Official NSE data is end-of-day, so Rahul is verified per day (range and
open interest), not per minute. Senthil (2024) and Rahul (2025-26) do not overlap, so no
bar-level cross-source check is possible. The earlier note that the Rahul archive ends
2026-07-14 is wrong: a full pass measures 2026-07-24.

## Layout

```
data/raw/         immutable source archives (git-ignored)
data/reference/   official NSE expiry listings, calendar, provenance, circulars (committed)
data/reference/nse_udiff_cache/   distilled listings + probe rows (git-ignored, regenerable)
data/processed/   canonical store (Phase 2, git-ignored)
data/audit/       per-partition manifests (Phase 2)
src/data/         schema, timeutils, readers, calendar, NSE acquisition, validation, audits
tests/            pytest suite
reports/          data_foundation_audit.{json,md}, expiry_calendar_audit.{json,md}
```

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"   # calendar: stdlib + pytest
.venv/bin/pip install -e ".[store]"                           # Parquet store work: pyarrow, numpy
#   tested with Python 3.14.10, pytest 9.2.0, pyarrow 26.0.1, numpy 2.5.5

.venv/bin/python -m pytest                                # full suite

# Expiry calendar: acquire -> re-verify -> build -> audit
PYTHONPATH=src .venv/bin/python -m data.nse_acquire --from 2024-01-01 --to 2026-08-21
PYTHONPATH=src .venv/bin/python -m data.nse_acquire --from 2024-01-01 --to 2026-08-21 --verify
PYTHONPATH=src .venv/bin/python -m data.build_calendar --rescan-rahul
PYTHONPATH=src .venv/bin/python -m data.expiry_audit      # ~40 s + ~7 min first-run downloads

PYTHONPATH=src .venv/bin/python -m data.audit             # Phase-1 real-data audit (~60 s)
```

If NSE is unreachable, the calendar still builds from the git-ignored cache
(`data/reference/nse_udiff_cache/`) — and the committed `data/reference/nse_expiry_listings.csv`
alone is enough for `ListedExpiryCalendar`. To rebuild the cache offline, save the official
`BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip` files in a directory and run
`python -m data.nse_acquire --from ... --to ... --import-dir DIR`; each import records the SHA256
of the exact local bytes, which can be compared with the committed ledger. A missing local file
is recorded as an error, never as a holiday.

`PYTHONPATH=src` is required because the repository root also contains a `data/` directory.

```python
from data.expiry_calendar import ListedExpiryCalendar
from data.rahul_reader import RahulReader

calendar = ListedExpiryCalendar.from_csv()    # official per-trade-date NSE listings
reader = RahulReader("data/raw/rahul/....zip", calendar)   # fails closed by default

for bar in reader.iter_bars(limit=1000):      # streams; never extracts the CSV
    print(bar.contract_id, bar.timestamp_ist, bar.close, bar.tradeable)
```

Every check the audit makes is reproducible: `reports/data_foundation_audit.md` separates
findings into CONFIRMED, INFERRED and UNRESOLVED, and nothing is asserted about NSE data that
was not actually observed.
