"""Reusable observation-quality flags for the canonical stores.

Flags are computed at read time from stored columns, never stored, so they
cannot drift from the data and every rule lives in one place.  Nothing here
deletes or edits an observation: callers *select* with the flags.

Rules (all vectorised; ``t`` is a canonical-schema pyarrow Table)
-----------------------------------------------------------------
``valid_price``       OHLC ordered (low <= open,close <= high) and low > 0.
                      NSE's minimum tick is 0.05, so a zero/negative price is
                      not a price.
``invalid_ohlc``      ordering violated (independent of the > 0 test).
``has_volume``        volume > 0: a trade printed in that minute.  It does
                      **not** prove a trader could have executed at that price.
``spot_valid``        spot present and > 0.
``in_regular_window`` 09:15 <= IST minute <= 15:29 (start-labelled bars).  A
                      15:30 bar or a pre-open bar is outside it.
``expired``           trade_date after contract_expiry (cannot occur in a
                      valid store; checked rather than assumed).
``source_spot_deviates``  Rahul only: the vendor's own spot on the row differs
                      from the minute consensus by more than 0.5% -- the row's
                      fields were carried from another time.
``stale_suspect``     no fresh print (volume == 0) or ``source_spot_deviates``.
                      Zero-volume bars repeat an earlier close (measured: 385
                      of 478 zero-volume-only Rahul contract-days lie outside
                      NSE's official traded range), so they are kept for the
                      minute grid but never treated as fresh prices.
``at_tick_floor``     close <= 0.05: the price is bounded by the tick, so an
                      implied volatility is not identifiable from it.
``iv_candidate``      valid_price & has_volume & spot_valid & in_regular_window
                      & ~stale_suspect & ~at_tick_floor & ~expired.
                      *Preliminary*: no moneyness, DTE or arbitrage-bound
                      filter is applied here, to avoid selection bias before
                      the IV phase defines its own documented rules.
``volume_overflow_suspect``  volume >= 2**32.  Six Senthil rows (expiry days,
                      late session, near-money options) carry 4.308e9-4.327e9: just
                      above 2**32 (5 puts, 1 call), the signature of a wrapped 32-bit cumulative
                      volume counter.  Flagged, never edited; the price is
                      unaffected, so eligibility does not depend on it.
``backtest_candidate``  valid_price & has_volume & spot_valid &
                      in_regular_window & ~stale_suspect & ~expired.  A
                      necessary condition for a fill, not a sufficient one.

Duplicate keys and unresolved identities never reach a canonical store (they
are quarantined at build time); :func:`duplicate_key_mask` re-checks that.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

SOURCE_SPOT_TOLERANCE = 0.005
TICK = 0.05
VOLUME_WRAP = 2**32
_IST_OFFSET_MIN = 330
REGULAR_FIRST_MINUTE = 9 * 60 + 15
REGULAR_LAST_MINUTE = 15 * 60 + 29

FLAG_NAMES = (
    "valid_price",
    "invalid_ohlc",
    "has_volume",
    "spot_valid",
    "in_regular_window",
    "expired",
    "source_spot_deviates",
    "stale_suspect",
    "at_tick_floor",
    "volume_overflow_suspect",
    "iv_candidate",
    "backtest_candidate",
)


def _np(t: pa.Table, name: str) -> np.ndarray:
    return t.column(name).combine_chunks().to_numpy(zero_copy_only=False)


def ist_minute_of_day(t: pa.Table) -> np.ndarray:
    utc_minutes = _np(t, "timestamp_utc").astype("datetime64[m]").astype(np.int64)
    return (utc_minutes + _IST_OFFSET_MIN) % 1440


def flags(t: pa.Table) -> dict[str, np.ndarray]:
    """Every flag in :data:`FLAG_NAMES` as a boolean NumPy array."""
    o, h, low, c = (_np(t, n) for n in ("open", "high", "low", "close"))
    volume = _np(t, "volume")
    spot_col = t.column("spot")
    spot = spot_col.combine_chunks().fill_null(0.0).to_numpy(zero_copy_only=False)
    ordered = (low <= np.minimum(o, c)) & (np.maximum(o, c) <= h) & (low <= h)
    minute = ist_minute_of_day(t)
    trade = _np(t, "trade_date").astype("datetime64[D]")
    contract_expiry = _np(t, "contract_expiry").astype("datetime64[D]")

    out: dict[str, np.ndarray] = {}
    out["valid_price"] = ordered & (low > 0)
    out["invalid_ohlc"] = ~ordered
    out["has_volume"] = volume > 0
    out["spot_valid"] = spot > 0
    out["in_regular_window"] = (minute >= REGULAR_FIRST_MINUTE) & (minute <= REGULAR_LAST_MINUTE)
    out["expired"] = trade > contract_expiry
    source_spot = t.column("meta_source_spot").combine_chunks()
    if source_spot.null_count == len(source_spot):
        out["source_spot_deviates"] = np.zeros(len(t), dtype=bool)
    else:
        raw = source_spot.fill_null(np.nan).to_numpy(zero_copy_only=False)
        with np.errstate(invalid="ignore", divide="ignore"):
            dev = np.abs(raw - spot) / np.where(spot > 0, spot, np.nan)
        out["source_spot_deviates"] = np.nan_to_num(dev, nan=0.0) > SOURCE_SPOT_TOLERANCE
    out["stale_suspect"] = ~out["has_volume"] | out["source_spot_deviates"]
    out["at_tick_floor"] = c <= TICK + 1e-9
    out["volume_overflow_suspect"] = volume >= VOLUME_WRAP
    base = (
        out["valid_price"]
        & out["has_volume"]
        & out["spot_valid"]
        & out["in_regular_window"]
        & ~out["stale_suspect"]
        & ~out["expired"]
    )
    out["backtest_candidate"] = base
    out["iv_candidate"] = base & ~out["at_tick_floor"]
    return out


def add_flags(t: pa.Table, names: tuple[str, ...] = FLAG_NAMES) -> pa.Table:
    """Return ``t`` with the requested flags appended as boolean columns."""
    computed = flags(t)
    for name in names:
        t = t.append_column(name, pa.array(computed[name]))
    return t


def duplicate_key_mask(t: pa.Table) -> np.ndarray:
    """True for every row whose (contract, minute) key occurs more than once."""
    keys = np.rec.fromarrays(
        [
            _np(t, "contract_expiry").astype("datetime64[D]").astype(np.int64),
            _np(t, "strike"),
            pc.equal(t.column("option_type"), "CE").combine_chunks().to_numpy(zero_copy_only=False),
            _np(t, "timestamp_utc").astype("datetime64[us]").astype(np.int64),
        ],
        names="e,s,c,t",
    )
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return counts[inverse] > 1
