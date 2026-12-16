"""Conventions shared by every pricing model in :mod:`pricing`.

Notation (identical in every module)
------------------------------------
``S``      current underlying index level, index points (> 0)
``K``      strike, index points (> 0)
``T``      remaining time to expiry in years (>= 0), ACT/365F calendar time
``r``      continuously compounded annual risk-free rate, decimal (0.065 = 6.5%)
``q``      continuous annual dividend yield, decimal
``sigma``  annualised volatility of log returns, decimal (0.15 = 15 vol points)

Rates and volatility are always decimals internally; "per point" conversions
are explicit helpers in :mod:`pricing.greeks`.

Valuation
---------
European options on an index that pays a continuous dividend yield ``q``.
Under the risk-neutral measure the index follows geometric Brownian motion
``dS = (r - q) S dt + sigma S dW``, so the forward is ``F = S exp((r - q) T)``
and an option is worth the discounted risk-neutral expectation of its payoff:
``V = exp(-r T) E[payoff(S_T)]``.  Discount factor to expiry ``exp(-r T)``;
dividend factor ``exp(-q T)`` (the index loses ``q`` per year in dividends,
so holding it for ``T`` is worth ``S exp(-q T)`` at today's prices).

Call payoff ``max(S_T - K, 0)``; put payoff ``max(K - S_T, 0)``.  NSE calls
are labelled ``CE`` and puts ``PE`` (European style for NIFTY).

Units: premium versus contract value
------------------------------------
Every model returns the option **premium per unit of the index, in index
points** (1 NIFTY point = 1 rupee per unit).  The rupee value of one contract
is ``premium * lot_size``; position Greeks scale the same way.  The NIFTY lot
size has changed over time and is not hard-coded here: callers pass the lot
size in force on the trade date (:func:`contract_value`).

Time to expiry (day count)
--------------------------
``T = (expiry instant - valuation instant) / 365 days``, measured in exact
seconds between timezone-aware instants (ACT/365F).  Calendar time, not
trading time: discounting and dividend accrual run on calendar time, theta
per calendar day is ``theta / 365``, and the convention needs no holiday
calendar.  It treats overnight and weekend hours like trading hours, so an
implied volatility measured with it is a calendar-time volatility; a
trading-time variance clock is a possible later refinement, not a fix
applied here.  365 is used in leap years too (``F`` = fixed); the 1/366
difference is 0.27% of ``T`` and only has to be applied consistently.

Expiry instant
--------------
``expiry_date`` at ``expiry_time`` in ``Asia/Kolkata``.  The default
``15:30 IST`` is a **modelling convention** -- the end of NSE's continuous
session, the last moment a minute bar can describe -- not a claim about when
NSE computes the settlement price.  It is configurable per call, and
``session_close`` overrides it for individual exceptional expiry days.  Only
the point-in-time ``expiry_date`` of an observation may be used: the
retrospective ``contract_expiry`` (after an NSE realignment) was not known on
the trade date and using it would be look-ahead.

Minute bars are labelled by their start (09:15 ... 15:29 IST).  A bar's close
is known only when the bar ends, so the valuation instant of bar ``t`` is
``t + 1 minute`` (:func:`bar_available_at`).  The 15:29 bar on the expiry day
therefore has ``T = 0`` under the default convention.

Zero maturity and zero volatility
---------------------------------
``T = 0``: the option is worth its intrinsic value ``max(S - K, 0)`` /
``max(K - S, 0)``.  ``sigma = 0, T > 0``: the terminal index is the forward
``F`` with certainty, so ``V = exp(-r T) max(F - K, 0)`` (call) or
``exp(-r T) max(K - F, 0)`` (put).  Both are exact limits of the BSM formula,
not clipped values.  Valuation after expiry (``T < 0``) is an error.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, time, timedelta, timezone

import numpy as np
import pyarrow as pa

from data.timeutils import IST

DAYS_PER_YEAR = 365.0
SECONDS_PER_YEAR = DAYS_PER_YEAR * 86_400.0
#: Modelling convention for the expiry instant (IST); see the module docstring.
DEFAULT_EXPIRY_TIME = time(15, 30)
#: Bars in the canonical stores are one minute long and labelled by their start.
BAR_LENGTH = timedelta(minutes=1)
#: NSE minimum price increment for NIFTY options, index points.
NIFTY_TICK = 0.05


def _require_aware(moment: datetime, name: str) -> None:
    if not isinstance(moment, datetime) or moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime, got {moment!r}")


def expiry_instant(expiry_date: date, expiry_time: time = DEFAULT_EXPIRY_TIME, tz=IST) -> datetime:
    """Timezone-aware instant at which an option with this expiry date expires."""
    if isinstance(expiry_date, datetime) or not isinstance(expiry_date, date):
        raise ValueError(f"expiry_date must be a datetime.date, got {expiry_date!r}")
    return datetime.combine(expiry_date, expiry_time, tzinfo=tz)


def year_fraction(start: datetime, end: datetime) -> float:
    """ACT/365F year fraction ``(end - start) / 365 days``; negative if end < start."""
    _require_aware(start, "start")
    _require_aware(end, "end")
    return (end - start).total_seconds() / SECONDS_PER_YEAR


def bar_available_at(label: datetime, bar_length: timedelta = BAR_LENGTH) -> datetime:
    """Earliest instant at which a start-labelled bar's close is known."""
    _require_aware(label, "label")
    return label + bar_length


def time_to_expiry(
    valuation: datetime,
    expiry_date: date,
    *,
    expiry_time: time = DEFAULT_EXPIRY_TIME,
    tz=IST,
) -> float:
    """Years from ``valuation`` to the expiry instant (ACT/365F); raises if expired.

    ``expiry_date`` must be the observation's point-in-time expiry date.
    """
    t = year_fraction(valuation, expiry_instant(expiry_date, expiry_time, tz))
    if t < 0:
        raise ValueError(f"valuation {valuation.isoformat()} is after expiry {expiry_date}")
    return t


def seconds_to_expiry_utc(
    valuation_utc: np.ndarray,
    expiry_date: np.ndarray,
    *,
    expiry_time: time = DEFAULT_EXPIRY_TIME,
    session_close: Mapping[date, time] | None = None,
    tz=IST,
) -> np.ndarray:
    """Signed seconds from each valuation instant to its expiry instant (diagnostic).

    Negative values mean the valuation instant is after expiry.  Arguments as in
    :func:`time_to_expiry_utc`, which is the function to use for pricing.
    """
    valuation_utc = np.asarray(valuation_utc).astype("datetime64[us]")
    expiry_date = np.asarray(expiry_date).astype("datetime64[D]")
    if valuation_utc.shape != expiry_date.shape:
        raise ValueError("valuation_utc and expiry_date must have the same shape")
    if np.isnat(valuation_utc).any() or np.isnat(expiry_date).any():
        raise ValueError("missing (NaT) valuation instant or expiry date")
    # The zone offset is resolved once per distinct expiry date (few of them).
    days, inverse = np.unique(expiry_date, return_inverse=True)
    overrides = session_close or {}
    instants = np.empty(days.shape, dtype="datetime64[us]")
    for i, day in enumerate(days.astype(object)):
        moment = expiry_instant(day, overrides.get(day, expiry_time), tz)
        instants[i] = np.datetime64(moment.astimezone(timezone.utc).replace(tzinfo=None), "us")
    return (instants[inverse] - valuation_utc) / np.timedelta64(1, "s")


def time_to_expiry_utc(
    valuation_utc: np.ndarray,
    expiry_date: np.ndarray,
    *,
    expiry_time: time = DEFAULT_EXPIRY_TIME,
    session_close: Mapping[date, time] | None = None,
    tz=IST,
) -> np.ndarray:
    """Vectorised ACT/365F time to expiry in years.

    ``valuation_utc``: ``datetime64`` instants **in UTC** (NumPy has no zones;
    :func:`bars_time_to_expiry` converts a zone-checked Arrow column).
    ``expiry_date``: ``datetime64[D]`` point-in-time expiry dates.
    ``session_close`` maps exceptional expiry dates to their own expiry time.
    Raises if any valuation instant is after its expiry instant.
    """
    seconds = seconds_to_expiry_utc(valuation_utc, expiry_date, expiry_time=expiry_time,
                                    session_close=session_close, tz=tz)
    late = seconds < 0
    if late.any():
        bad = int(np.argmax(late))
        raise ValueError(f"{int(late.sum())} valuation instant(s) after expiry; first at index "
                         f"{bad}: {np.asarray(valuation_utc)[bad]} UTC > expiry "
                         f"{np.asarray(expiry_date)[bad]}")
    return seconds / SECONDS_PER_YEAR


def bars_time_to_expiry(
    table: pa.Table,
    *,
    expiry_time: time = DEFAULT_EXPIRY_TIME,
    session_close: Mapping[date, time] | None = None,
    bar_length: timedelta = BAR_LENGTH,
) -> np.ndarray:
    """Time to expiry of each canonical-store bar, valued when the bar completes.

    Uses ``timestamp_utc`` (must be a zone-aware UTC Arrow timestamp) plus
    ``bar_length`` as the valuation instant and the point-in-time
    ``expiry_date``.  ``contract_expiry`` is deliberately never read.
    """
    ts_type = table.schema.field("timestamp_utc").type
    if not pa.types.is_timestamp(ts_type) or ts_type.tz not in ("UTC", "+00:00", "Etc/UTC"):
        raise ValueError(f"timestamp_utc must be a UTC-zoned Arrow timestamp, got {ts_type}")
    labels = table.column("timestamp_utc").combine_chunks().to_numpy(zero_copy_only=False)
    valuation = labels.astype("datetime64[us]") + np.timedelta64(bar_length)
    expiry = table.column("expiry_date").combine_chunks().to_numpy(zero_copy_only=False)
    return time_to_expiry_utc(valuation, expiry, expiry_time=expiry_time,
                              session_close=session_close)


def contract_value(premium_points, lot_size: int):
    """Rupee value of one contract: premium (index points per unit) x lot size."""
    if isinstance(lot_size, bool) or not isinstance(lot_size, (int, np.integer)) or lot_size <= 0:
        raise ValueError(f"lot_size must be a positive integer, got {lot_size!r}")
    return np.multiply(premium_points, lot_size)
