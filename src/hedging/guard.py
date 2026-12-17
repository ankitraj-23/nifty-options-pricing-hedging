"""Development-period guard: no hedging experiment may read or evaluate holdout observations.

The holdout (``reports/phase5_protocol.md`` §1) starts on 2026-04-01 and is evaluated once,
later, by :mod:`hedging.holdout`.  Every loader and path builder of Phase 5A calls
:func:`assert_development` on the trade dates it is about to use, so a holdout date raises
instead of silently entering a development statistic.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

HOLDOUT_START = date(2026, 4, 1)


class HoldoutViolation(RuntimeError):
    """A development experiment tried to use a trade date in the reserved holdout."""


def is_development(day: date) -> bool:
    return day < HOLDOUT_START


def assert_development(days: Iterable[date] | date, *, allow_holdout: bool = False) -> None:
    """Raise :class:`HoldoutViolation` if any date is on/after :data:`HOLDOUT_START`."""
    if allow_holdout:
        return
    if isinstance(days, date):
        days = (days,)
    bad = sorted(d for d in days if not is_development(d))
    if bad:
        raise HoldoutViolation(f"{len(bad)} holdout trade date(s) requested in a development run, "
                               f"first {bad[0].isoformat()} (boundary {HOLDOUT_START.isoformat()})")


def development_days(days: Iterable[date]) -> list[date]:
    """The development subset of ``days`` (sorted); holdout dates are dropped, never read."""
    return sorted(d for d in days if is_development(d))
