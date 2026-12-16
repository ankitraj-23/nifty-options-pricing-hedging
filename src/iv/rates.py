"""Point-in-time historical INR discount rates for option valuation.

Primary curve: RBI 91/182/364-day Treasury Bill auction cut-offs
(``data/reference/rbi_tbill_auctions.csv``, built by :mod:`iv.rate_sources`).

Methodology
-----------
* **Quoted convention preserved.**  RBI quotes the cut-off price ``P`` per 100
  and the yield ``y = (100/P - 1) * 365/D`` (simple, ACT/365; checked on every
  row at parse time).  The continuously compounded zero rate over the bill's
  ``D`` days is ``r_D = ln(100/P) * 365/D``, consistent with the ACT/365F
  option time ``T`` (:mod:`pricing.conventions`), so the discount factor to
  expiry is ``exp(-r T)``.
* **Publication lag.**  A release's time of day is not published in a machine
  readable form, so an auction is used only from the **next calendar day**
  after its release date: an observation on trade date ``d`` uses the latest
  release dated strictly before ``d``.  No later auction is ever used (no
  backward filling), and nothing is interpolated in calendar time.
* **Per tenor.**  Each tenor uses its own latest cut-off (a tenor whose bids
  were rejected in an auction keeps its previous cut-off, and its age shows
  it).  Where an auction appears in both the early "Cut-off" release and the
  later "Full Auction Result" they must agree exactly (checked on load).
* **Maturity.**  Linear interpolation of ``r_D`` in maturity between the
  91/182/364-day knots; **flat at the 91-day rate below 91 days** (no shorter
  official INR term rate was acquired: the 91-day bill is the shortest T-bill)
  and flat above 364 days.  Nearly every NIFTY option is shorter than 91 days,
  so the 91-day bill is the relevant knot; the resulting term mismatch is part
  of the rate sensitivity analysis.
* **Staleness.**  ``age_days`` = trade date - release date of the oldest knot
  used.  An age above :data:`MAX_RATE_AGE_DAYS` makes the rate *missing*
  (never silently reused).

Alternative proxy (sensitivity only): the BIS daily India policy (repo) rate,
an overnight administered rate converted from simple ACT/365 to continuous
compounding by ``365 * ln(1 + repo/365)``, lagged one calendar day.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TBILL_CSV = REPO_ROOT / "data/reference/rbi_tbill_auctions.csv"
BIS_CSV = REPO_ROOT / "data/reference/bis_policy_rate_in.csv"
KNOTS_DAYS = (91, 182, 364)
#: A rate older than this many calendar days is treated as missing.  The
#: longest gap between usable auctions in 2023-11 .. 2026-07 is 22 days (two
#: auctions cancelled in Sep 2024), so 30 days keeps every trade date while
#: refusing anything materially stale.
MAX_RATE_AGE_DAYS = 30


@dataclass(frozen=True)
class RateSnapshot:
    """The curve as known at the start of one trade date."""

    trade_date: date
    knot_days: tuple[int, ...]
    knot_rates: tuple[float, ...]          # continuously compounded, decimal
    knot_release_dates: tuple[date, ...]
    source: str

    @property
    def max_age_days(self) -> int:
        return max((self.trade_date - d).days for d in self.knot_release_dates)

    @property
    def usable(self) -> bool:
        return self.max_age_days <= MAX_RATE_AGE_DAYS

    def rate(self, T_years) -> np.ndarray:
        """Zero rate at maturity ``T`` (years): linear between knots, flat outside."""
        days = np.asarray(T_years, dtype=np.float64) * 365.0
        return np.interp(days, np.asarray(self.knot_days, float), np.asarray(self.knot_rates))

    def discount(self, T_years) -> np.ndarray:
        T = np.asarray(T_years, dtype=np.float64)
        return np.exp(-self.rate(T) * T)


def _read(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


class TbillCurve:
    """Point-in-time T-bill zero curve (see module docstring)."""

    source = "rbi_tbill_cutoff"

    def __init__(self, path: Path = TBILL_CSV):
        by_key: dict[tuple[str, int], dict] = {}
        for row in _read(path):
            key = (row["release_date"], int(row["tenor_days"]))
            if key in by_key and by_key[key]["cutoff_price"] != row["cutoff_price"]:
                raise ValueError(f"cut-off and full-result releases disagree for {key}")
            by_key.setdefault(key, row)
        self.series: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for tenor in KNOTS_DAYS:
            items = sorted((date.fromisoformat(d), float(r["continuous_rate"]))
                           for (d, t), r in by_key.items() if t == tenor)
            dates = np.array([d for d, _ in items], dtype="datetime64[D]")
            self.series[tenor] = (dates, np.array([v for _, v in items]))

    def on(self, trade_date: date) -> RateSnapshot | None:
        """Curve known before ``trade_date`` (releases dated strictly earlier); None if none."""
        day = np.datetime64(trade_date, "D")
        rates, released = [], []
        for tenor in KNOTS_DAYS:
            dates, values = self.series[tenor]
            i = int(np.searchsorted(dates, day, side="left")) - 1
            if i < 0:
                return None
            rates.append(float(values[i]))
            released.append(dates[i].astype(object))
        return RateSnapshot(trade_date, KNOTS_DAYS, tuple(rates), tuple(released), self.source)


class PolicyRateProxy:
    """BIS daily RBI policy (repo) rate as a flat continuously compounded proxy."""

    source = "bis_policy_rate_proxy"

    def __init__(self, path: Path = BIS_CSV):
        rows = sorted((date.fromisoformat(r["date"]), float(r["policy_rate_pct"]) / 100.0)
                      for r in _read(path))
        self.dates = np.array([d for d, _ in rows], dtype="datetime64[D]")
        self.values = np.array([v for _, v in rows])

    def on(self, trade_date: date) -> RateSnapshot | None:
        day = np.datetime64(trade_date, "D")
        i = int(np.searchsorted(self.dates, day, side="left")) - 1   # strictly before
        if i < 0:
            return None
        simple = float(self.values[i])
        cont = 365.0 * math.log1p(simple / 365.0)
        released = self.dates[i].astype(object)
        return RateSnapshot(trade_date, (1,), (cont,), (released,), self.source)


class ShiftedCurve:
    """Another curve shifted in parallel (rate sensitivity analysis)."""

    def __init__(self, base, shift: float):
        self.base, self.shift = base, shift
        self.source = f"{base.source}{shift:+.4f}"

    def on(self, trade_date: date) -> RateSnapshot | None:
        snap = self.base.on(trade_date)
        if snap is None:
            return None
        return RateSnapshot(snap.trade_date, snap.knot_days,
                            tuple(r + self.shift for r in snap.knot_rates),
                            snap.knot_release_dates, self.source)
