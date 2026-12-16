"""Retrieve one physical contract's minute history (option + spot) from a store.

Example (executed and shown in README.md)::

    PYTHONPATH=src python -m data.query rahul 2025-09-30 25000 CE --from 2025-09-24 --to 2025-09-30

Identity is ``(contract_expiry, strike, option_type)`` -- never an ATM label --
so the same contract is followed across days whatever label the vendor gave
it, and across an NSE realignment (Senthil's ``2025-12-24`` rows are returned
for ``contract_expiry=2025-12-30``).  Quarantined rows are not returned; the
quality flags from :mod:`data.quality` are appended so callers can select
fresh observations without deleting anything.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from .canonical_store import open_store
from .quality import add_flags

PROCESSED = Path(__file__).resolve().parents[2] / "data/processed"

COLUMNS = [
    "timestamp_ist", "trade_date", "expiry_date", "contract_expiry", "dte", "strike", "option_type",
    "open", "high", "low", "close", "volume", "open_interest", "spot",
    "meta_strike_relative", "meta_source_spot", "timestamp_utc", "source",
]


def contract_history(
    source: str,
    contract_expiry: date,
    strike: float,
    option_type: str,
    *,
    start: date | None = None,
    end: date | None = None,
    root: Path | None = None,
) -> pa.Table:
    """Minute rows of one physical contract, sorted by time, with quality flags."""
    expr = (
        (ds.field("contract_expiry") == contract_expiry)
        & (ds.field("strike") == float(strike))
        & (ds.field("option_type") == option_type)
    )
    if start is not None:
        expr &= ds.field("trade_date") >= start
    if end is not None:
        expr &= ds.field("trade_date") <= end
    table = open_store(root or PROCESSED / source).to_table(columns=COLUMNS, filter=expr)
    table = table.take(pc.sort_indices(table, sort_keys=[("timestamp_utc", "ascending")]))
    return add_flags(table, ("has_volume", "stale_suspect", "spot_valid", "iv_candidate"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", choices=("rahul", "senthil"))
    parser.add_argument("contract_expiry", type=date.fromisoformat)
    parser.add_argument("strike", type=float)
    parser.add_argument("option_type", choices=("CE", "PE"))
    parser.add_argument("--from", dest="start", type=date.fromisoformat)
    parser.add_argument("--to", dest="end", type=date.fromisoformat)
    args = parser.parse_args(argv)
    t = contract_history(args.source, args.contract_expiry, args.strike, args.option_type,
                         start=args.start, end=args.end)
    print(f"{t.num_rows:,} minute rows")
    if t.num_rows == 0:
        return 0
    days = pc.unique(t.column("trade_date")).to_pylist()
    for day in days:
        d = t.filter(pc.equal(t.column("trade_date"), day))
        fresh = pc.sum(d.column("has_volume")).as_py()
        print(f"  {day}: {d.num_rows:>3} minutes ({fresh} traded), expiry_date={d['expiry_date'][0]}, "
              f"close {d['close'][0]} -> {d['close'][-1]}, spot {d['spot'][0]} -> {d['spot'][-1]}, "
              f"labels {sorted(set(d['meta_strike_relative'].to_pylist()) - {None})[:4]}")
    print("  first rows:")
    for row in t.slice(0, 3).select(["timestamp_ist", "close", "volume", "spot", "has_volume",
                                     "iv_candidate"]).to_pylist():
        print("   ", row)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
