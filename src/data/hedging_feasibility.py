"""Hedging-path feasibility: what the data supports, separated from what survives.

Pure functions over per-contract minute bitmaps, so every rule is unit-tested on
synthetic data (``tests/test_hedging_feasibility.py``).  No pricing, no hedging.

Definitions (fixed before measuring)
------------------------------------
Minute index ``m`` = minutes after 09:15 IST (0 .. 374 = 09:15 .. 15:29).

Grids
    15min = {0, 15, ..., 360}; 30min = {0, 30, ..., 360}; 60min = {0, 60, ..., 360};
    daily = {360} (15:15 IST).  Every 30-, 60-minute and daily point is a
    15-minute point, and availability of a point does not depend on which grid
    asks for it, so *complete at 15 min* implies *complete at all four*.  The
    matched sample is nevertheless computed path by path, not assumed.
    On an official special session (Muhurat) only grid points inside the
    session window are used; elsewhere a missing grid point is missing data.

Trading days
    The official NSE trading days (bhavcopy dates) in the source's span -- not
    the dataset's own days.  A session the dataset lacks is a missing day, so a
    path across it is incomplete rather than silently shortened.

Availability of a grid point for a contract on a day
    ``observed``: a row with a valid price at that minute and a valid spot.
    ``fresh``: a traded, non-stale row within the 5 minutes ending at that
    minute (as-of, never forward) and a valid spot at that minute.

Entry (prospective; uses nothing after the entry minute)
    At the first grid point of the day's session, rank the **point-in-time**
    expiries listed in the data at that minute; for rank r and CE/PE pick, among
    contracts of that expiry available at the entry minute (in the given mode),
    the strike nearest the entry-minute spot.  Ties -> lower strike.

Path
    Follow the same physical contract (``contract_expiry, strike, type``) over
    the next H official trading days, ending early on the contract's actual
    expiry day (``truncated``).  Complete = every grid point available.

Outcomes per start (day x rank x type)
    ``no_entry``         no eligible contract or no spot at the entry minute;
    ``complete``         entered and every grid point available (retrospective);
    ``broken``           entered but a later grid point unavailable -- the path
                         became unusable after entry (survivorship risk).
    Conditioning an analysis on ``complete`` paths is survivorship selection;
    the report gives the broken share and how the two groups differ.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np

SESSION_MINUTES = 375
GRIDS: dict[str, tuple[int, ...]] = {
    "15min": tuple(range(0, 361, 15)),
    "30min": tuple(range(0, 361, 30)),
    "60min": tuple(range(0, 361, 60)),
    "daily": (360,),
}
MODES = ("observed", "fresh")
FRESH_LOOKBACK = 5

Key = tuple[int, float, bool]  # (contract_expiry days since epoch, strike, is_call)


@dataclass
class PathInputs:
    trading_days: list[date]
    #: per day: (observed spot bits, spot values), each length SESSION_MINUTES
    spot_ok: dict[date, np.ndarray] = field(default_factory=dict)
    spot_at: dict[date, np.ndarray] = field(default_factory=dict)
    #: per (key, day): (observed bits, fresh bits)
    bits: dict[tuple[Key, date], tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    #: per (key, day): point-in-time expiry (days since epoch) listed that day
    pit_expiry: dict[tuple[Key, date], int] = field(default_factory=dict)
    #: per day: allowed minute window (lo, hi); default full session
    sessions: dict[date, tuple[int, int]] = field(default_factory=dict)
    keys_by_day: dict[date, list[Key]] = field(default_factory=dict)

    def add(self, key: Key, day: date, observed: np.ndarray, fresh: np.ndarray, pit: int) -> None:
        self.bits[(key, day)] = (observed, fresh)
        self.pit_expiry[(key, day)] = pit
        self.keys_by_day.setdefault(day, []).append(key)


def session_grid(grid: tuple[int, ...], window: tuple[int, int]) -> list[int]:
    lo, hi = window
    return [m for m in grid if lo <= m <= hi]


def point_available(inp: PathInputs, key: Key, day: date, m: int, mode: str) -> bool:
    spot = inp.spot_ok.get(day)
    rec = inp.bits.get((key, day))
    if spot is None or rec is None or not spot[m]:
        return False
    if mode == "observed":
        return bool(rec[0][m])
    lo = max(0, m - FRESH_LOOKBACK + 1)
    return bool(rec[1][lo:m + 1].any())


def entry_minute(inp: PathInputs, day: date) -> int | None:
    window = inp.sessions.get(day, (0, SESSION_MINUTES - 1))
    points = session_grid(GRIDS["15min"], window)
    return points[0] if points else None


def select_entry(inp: PathInputs, day: date, rank: int, is_call: bool, mode: str) -> Key | None:
    """Prospective ATM selection at the day's entry minute (no later data used)."""
    m = entry_minute(inp, day)
    spot_ok = inp.spot_ok.get(day)
    if m is None or spot_ok is None or not spot_ok[m]:
        return None
    spot = inp.spot_at[day][m]
    live = [k for k in inp.keys_by_day.get(day, []) if point_available(inp, k, day, m, "observed")]
    expiries = sorted({inp.pit_expiry[(k, day)] for k in live})
    if len(expiries) < rank:
        return None
    target = expiries[rank - 1]
    candidates = [
        k for k in live
        if k[2] == is_call and inp.pit_expiry[(k, day)] == target and point_available(inp, k, day, m, mode)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda k: (abs(k[1] - spot), k[1]))


def path_days(inp: PathInputs, start: int, horizon: int, contract_expiry: int) -> tuple[list[date], bool]:
    """Next ``horizon`` official trading days, cut at the contract's actual expiry."""
    epoch = date(1970, 1, 1)
    days = [d for d in inp.trading_days[start:start + horizon] if (d - epoch).days <= contract_expiry]
    return days, len(days) < horizon


def follow(inp: PathInputs, key: Key, days: list[date], grid: tuple[int, ...], mode: str):
    """Return (complete, first failure (day_offset, minute) or None)."""
    for offset, day in enumerate(days):
        window = inp.sessions.get(day, (0, SESSION_MINUTES - 1))
        points = session_grid(grid, window)
        if not points:
            return False, (offset, None)
        for m in points:
            if not point_available(inp, key, day, m, mode):
                return False, (offset, m)
    return True, None


def evaluate(inp: PathInputs, horizons=(1, 2, 3, 5), ranks=(1, 2, 3)) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for horizon in horizons:
        res: dict[str, Any] = {}
        for mode in MODES:
            starts = entries = truncated = matched = 0
            complete = Counter()
            complete_full = Counter()
            full_entries = 0
            first_break_day = Counter()
            moves = {"complete": [], "broken": []}
            for i, day in enumerate(inp.trading_days):
                for rank in ranks:
                    for is_call in (True, False):
                        starts += 1
                        key = select_entry(inp, day, rank, is_call, mode)
                        if key is None:
                            continue
                        entries += 1
                        days, cut = path_days(inp, i, horizon, key[0])
                        truncated += cut
                        full_entries += not cut
                        flags = {}
                        for g, grid in GRIDS.items():
                            ok, failure = follow(inp, key, days, grid, mode)
                            flags[g] = ok
                            complete[g] += ok
                            complete_full[g] += ok and not cut
                            if g == "15min" and not ok:
                                first_break_day[failure[0]] += 1
                        both = all(flags.values())
                        matched += both
                        if both != flags["15min"]:  # pragma: no cover - nesting violated
                            raise AssertionError(f"nested-grid property violated at {day} {key}")
                        m0 = entry_minute(inp, day)
                        last = days[-1]
                        lw = inp.sessions.get(last, (0, SESSION_MINUTES - 1))
                        m1 = max(session_grid(GRIDS["15min"], lw) or [m0])
                        s0 = inp.spot_at[day][m0]
                        s1 = inp.spot_at.get(last, np.full(SESSION_MINUTES, np.nan))[m1]
                        if s1 > 0 and s0 > 0:
                            moves["complete" if flags["15min"] else "broken"].append(abs(np.log(s1 / s0)))
            res[mode] = {
                "starts": starts,
                "entries": entries,
                "no_entry": starts - entries,
                "complete": dict(complete),
                "complete_pct_of_entries": {g: round(100.0 * v / entries, 2) if entries else 0.0
                                            for g, v in complete.items()},
                "matched_all_four_computed": matched,
                "broken_after_entry": entries - complete["15min"],
                "first_break_trading_day_offset": {str(k): v for k, v in sorted(first_break_day.items())},
                "truncated_by_expiry": truncated,
                "full_horizon_entries": full_entries,
                "complete_full_horizon": dict(complete_full),
                "abs_log_spot_move": {
                    part: {"n": len(v), "p50": round(float(np.median(v)), 6) if v else None,
                           "p90": round(float(np.quantile(v, 0.9)), 6) if v else None}
                    for part, v in moves.items()
                },
            }
        out[f"H{horizon}"] = res
    return out
