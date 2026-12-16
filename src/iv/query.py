"""Historical implied volatility of one physical contract.

Run::

    PYTHONPATH=src python -m iv.query rahul 2025-09-30 24800 CE --from 2025-09-22 --to 2025-09-30

Identity is ``(source, contract_expiry, strike, option_type)`` as in
:mod:`data.query`; rows come from the derived IV partitions (``iv.build``).
Every row carries ``available_at_utc`` (bar label + 1 minute): a backtest at
instant ``t`` may only use rows with ``available_at_utc <= t``.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from .build import DERIVED, FINAL_STATUS, FINAL_STATUS_NAMES

COLUMNS = ["timestamp_utc", "available_at_utc", "trade_date", "expiry_date", "contract_expiry",
           "strike", "option_type", "close", "volume", "spot", "T", "forward", "log_moneyness", "iv",
           "iv_lo_halftick", "iv_hi_halftick", "delta_fwd", "status", "method", "vendor_iv_raw"]


def contract_iv_history(source: str, contract_expiry: date, strike: float, option_type: str, *,
                        start: date | None = None, end: date | None = None,
                        reliable_only: bool = False, root: Path | None = None) -> pa.Table:
    """Minute IV rows of one contract (all statuses unless ``reliable_only``), time-sorted."""
    expr = ((ds.field("contract_expiry") == contract_expiry) & (ds.field("strike") == float(strike))
            & (ds.field("option_type") == option_type))
    if start is not None:
        expr &= ds.field("trade_date") >= start
    if end is not None:
        expr &= ds.field("trade_date") <= end
    if reliable_only:
        expr &= ds.field("status") == FINAL_STATUS["reliable"]
    dataset = ds.dataset(root or DERIVED / source, format="parquet")
    t = dataset.to_table(columns=COLUMNS, filter=expr)
    return t.take(pc.sort_indices(t, sort_keys=[("timestamp_utc", "ascending")]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", choices=("rahul", "senthil"))
    parser.add_argument("contract_expiry", type=date.fromisoformat)
    parser.add_argument("strike", type=float)
    parser.add_argument("option_type", choices=("CE", "PE"))
    parser.add_argument("--from", dest="start", type=date.fromisoformat)
    parser.add_argument("--to", dest="end", type=date.fromisoformat)
    parser.add_argument("--reliable-only", action="store_true")
    args = parser.parse_args(argv)
    t = contract_iv_history(args.source, args.contract_expiry, args.strike, args.option_type,
                            start=args.start, end=args.end, reliable_only=args.reliable_only)
    print(f"{t.num_rows:,} IV rows (iv_candidate minutes of this contract)")
    if t.num_rows == 0:
        return 0
    st = t["status"].to_numpy()
    iv = t["iv"].to_numpy()
    days = t["trade_date"].to_numpy()
    for day in np.unique(days):
        m = days == day
        rel = m & (st == FINAL_STATUS["reliable"])
        counts = {FINAL_STATUS_NAMES[c]: int((st[m] == c).sum()) for c in np.unique(st[m])}
        med = f"{np.median(iv[rel]) * 100:.2f}%" if rel.any() else "n/a"
        print(f"  {day}: {int(m.sum())} rows, reliable {int(rel.sum())}, median IV {med}, {counts}")
    print("  first reliable rows:")
    first = t.filter(pc.equal(t["status"], FINAL_STATUS["reliable"])).slice(0, 3)
    for row in first.select(["available_at_utc", "close", "forward", "iv", "iv_lo_halftick",
                             "iv_hi_halftick", "delta_fwd"]).to_pylist():
        print("   ", row)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
