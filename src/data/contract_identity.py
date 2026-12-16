"""Physical contract identity across NSE expiry realignments.

Two expiry notions, kept deliberately separate
----------------------------------------------
``expiry_date`` (point-in-time)
    The expiry NSE listed for the contract **on that trade date**.  This is what
    the market priced, so it is the only expiry that may be used to price or
    value an observation on that date.  Using anything later is look-ahead.

``contract_expiry`` (retrospective)
    The date the same physical contract finally settled, obtained by following
    the circular-documented realignments in
    ``data/reference/nse_expiry_realignments.csv``.  It exists only so one
    physical contract can be followed across a realignment (Senthil's 2024 rows
    for ``2025-12-24`` and later rows for ``2025-12-30`` are the same contract).
    It must never be used to price an observation dated before the realignment.

Identity of a physical contract is ``(contract_expiry, strike, option_type)``.
ATM-relative labels never participate.

A realignment applies to an observation only if its trade date is on or before
the realignment's last trade date with the old expiry -- so the mapping is a
pure function of information NSE had published, and a date that merely shares
the old expiry's value after the cut-over (impossible in the official listings,
which never list both) is not rewritten.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

REALIGNMENTS_CSV = Path(__file__).resolve().parents[2] / "data/reference/nse_expiry_realignments.csv"


class ContractIdentity:
    """Maps a point-in-time expiry to the contract's final (settled) expiry."""

    def __init__(self, realignments: list[tuple[date, date, date]]) -> None:
        # old_expiry -> (new_expiry, last trade date that still listed old)
        self._by_old: dict[date, tuple[date, date]] = {}
        for old, new, cutover in realignments:
            if old in self._by_old:
                raise ValueError(f"realignment for {old} defined twice")
            if old == new:
                raise ValueError(f"realignment {old} -> {new} is a no-op")
            self._by_old[old] = (new, cutover)

    @classmethod
    def from_csv(cls, path: str | Path = REALIGNMENTS_CSV) -> "ContractIdentity":
        with Path(path).open(newline="", encoding="utf-8") as handle:
            rows = [
                (
                    date.fromisoformat(r["old_expiry"]),
                    date.fromisoformat(r["new_expiry"]),
                    date.fromisoformat(r["last_trade_date_with_old_expiry"]),
                )
                for r in csv.DictReader(handle)
            ]
        return cls(rows)

    def contract_expiry(self, expiry_date: date, trade_date: date) -> date:
        """Follow realignments (possibly chained) that post-date ``trade_date``."""
        current = expiry_date
        for _ in range(len(self._by_old) + 1):
            step = self._by_old.get(current)
            if step is None or trade_date > step[1]:
                return current
            current = step[0]
        raise ValueError(f"realignment cycle starting at {expiry_date}")

    @property
    def realigned_expiries(self) -> frozenset[date]:
        return frozenset(self._by_old)
