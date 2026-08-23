# NIFTY Options — Pricing, Implied Volatility & Dynamic Delta Hedging

Research stack for NIFTY index options built on 1-minute historical data.

> **Status: Phase 1 (data foundation) complete.** There is deliberately no pricing model, no
> implied-volatility solver, no Greeks and no hedging logic in this repository yet. See
> [PROJECT_STATUS.md](PROJECT_STATUS.md) for the full state and the exact next phase.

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
`tradeable=False`. Any later backtest must not treat them as executable.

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

**Expiry resolution is fail-closed.** Rahul stores only `expiry_code ∈ {1,2,3}`, meaning the
1st/2nd/3rd upcoming expiry (empirically re-confirmed here from ATM straddle levels — see
PROJECT_STATUS.md). Turning a code into a date needs a real calendar, and NIFTY's weekly
expiry weekday changed during 2025. Verified data contains overlapping **25-SEP-2025 and
30-SEP-2025**, a 5-day 28-AUG → 02-SEP gap, and a **Monday** 20-OCT-2025 — so no weekday rule
("Thursday before September, Tuesday after") is correct.

The calendar therefore serves only manually NSE-verified dates
(`data/reference/nifty_expiries.csv`, 20 dates) plus the windows over which that listing was
read contiguously (`data/reference/nifty_expiry_coverage.csv`). Resolution outside a window,
or where a window does not extend far enough, raises `InsufficientCalendarError`. There is no
weekday-arithmetic fallback anywhere in the codebase.

**Consequence — the main open issue:** only **63 of 387** Rahul trading days (16.28%) can
currently resolve all three expiry codes. Acquiring an authoritative NSE expiry calendar is
Phase 2's first task.

**Other limitations.** Senthil option files carry no spot (the archive's index minute files
are not yet joined). The two sources' date ranges do not overlap, so no bar-level
cross-validation is possible. The earlier note that the Rahul archive ends 2026-07-14 is
wrong: a full pass measures 2026-07-24.

## Layout

```
data/raw/         immutable source archives (git-ignored)
data/reference/   NSE-verified expiry calendar + coverage windows (committed)
data/processed/   canonical store (Phase 2, git-ignored)
data/audit/       per-partition manifests (Phase 2)
src/data/         schema, timeutils, readers, calendar, validation, audit
tests/            pytest suite
reports/          data_foundation_audit.{json,md}
```

## Usage

```bash
python -m venv .venv && .venv/bin/pip install pytest      # only pytest is required

.venv/bin/python -m pytest                                # full suite
PYTHONPATH=src .venv/bin/python -m data.audit             # full real-data audit (~60 s)
PYTHONPATH=src .venv/bin/python -m data.audit --rahul-rows 500000 --senthil-files 4
```

`PYTHONPATH=src` is required because the repository root also contains a `data/` directory.

```python
from data.expiry_calendar import ExpiryCalendar
from data.rahul_reader import RahulReader

calendar = ExpiryCalendar.from_csv()          # verified dates + coverage windows
reader = RahulReader("data/raw/rahul/....zip", calendar)   # fails closed by default

for bar in reader.iter_bars(limit=1000):      # streams; never extracts the CSV
    print(bar.contract_id, bar.timestamp_ist, bar.close, bar.tradeable)
```

Every check the audit makes is reproducible: `reports/data_foundation_audit.md` separates
findings into CONFIRMED, INFERRED and UNRESOLVED, and nothing is asserted about NSE data that
was not actually observed.
