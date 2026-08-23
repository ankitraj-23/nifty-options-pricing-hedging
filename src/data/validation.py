"""Streaming integrity checks over canonical bars.

Everything here is single-pass and bounded in memory so the same code can run
over a 60k-row Senthil file or a 15.5M-row Rahul archive.  Duplicate detection
is the one check that needs state; its key set is capped and truncation is
reported rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Iterable, Iterator

from .errors import DuplicateBarError
from .schema import BarKey, CanonicalBar, validate_ohlc

DEFAULT_MAX_TRACKED_KEYS = 4_000_000


@dataclass(slots=True)
class ValidationReport:
    """Counters accumulated while walking a stream of canonical bars."""

    bars: int = 0
    tradeable: int = 0
    zero_volume: int = 0
    zero_open_interest: int = 0
    null_open_interest: int = 0
    invalid_ohlc: int = 0
    duplicate_keys: list[BarKey] = field(default_factory=list)
    duplicate_tracking_truncated: bool = False
    contracts: int = 0
    trade_dates: set[date] = field(default_factory=set)
    expiry_dates: set[date] = field(default_factory=set)
    min_timestamp_utc: str | None = None
    max_timestamp_utc: str | None = None
    min_strike: float | None = None
    max_strike: float | None = None
    option_types: set[str] = field(default_factory=set)
    sources: set[str] = field(default_factory=set)

    @property
    def zero_volume_pct(self) -> float:
        return 100.0 * self.zero_volume / self.bars if self.bars else 0.0

    @property
    def zero_open_interest_pct(self) -> float:
        return 100.0 * self.zero_open_interest / self.bars if self.bars else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "bars": self.bars,
            "tradeable": self.tradeable,
            "zero_volume": self.zero_volume,
            "zero_volume_pct": round(self.zero_volume_pct, 4),
            "zero_open_interest": self.zero_open_interest,
            "zero_open_interest_pct": round(self.zero_open_interest_pct, 4),
            "null_open_interest": self.null_open_interest,
            "invalid_ohlc": self.invalid_ohlc,
            "duplicate_bar_keys": len(self.duplicate_keys),
            "duplicate_tracking_truncated": self.duplicate_tracking_truncated,
            "distinct_contracts": self.contracts,
            "distinct_trade_dates": len(self.trade_dates),
            "distinct_expiry_dates": len(self.expiry_dates),
            "min_timestamp_utc": self.min_timestamp_utc,
            "max_timestamp_utc": self.max_timestamp_utc,
            "min_strike": self.min_strike,
            "max_strike": self.max_strike,
            "option_types": sorted(self.option_types),
            "sources": sorted(self.sources),
        }


class StreamValidator:
    """Accumulate integrity statistics while a bar stream is consumed."""

    def __init__(
        self,
        *,
        track_duplicates: bool = True,
        track_contracts: bool = True,
        max_tracked_keys: int = DEFAULT_MAX_TRACKED_KEYS,
    ) -> None:
        self.report = ValidationReport()
        self._track_duplicates = track_duplicates
        self._track_contracts = track_contracts
        self._max_tracked_keys = max_tracked_keys
        self._seen_keys: set[BarKey] = set()
        self._seen_contracts: set[tuple[date, float, str]] = set()

    def observe(self, bar: CanonicalBar) -> None:
        rep = self.report
        rep.bars += 1
        if bar.tradeable:
            rep.tradeable += 1
        if bar.volume == 0:
            rep.zero_volume += 1
        if bar.open_interest is None:
            rep.null_open_interest += 1
        elif bar.open_interest == 0:
            rep.zero_open_interest += 1

        try:
            validate_ohlc(bar.open, bar.high, bar.low, bar.close)
        except Exception:  # noqa: BLE001 - counted, not raised: this is an audit pass
            rep.invalid_ohlc += 1

        rep.trade_dates.add(bar.trade_date)
        rep.expiry_dates.add(bar.expiry_date)
        rep.option_types.add(bar.option_type)
        rep.sources.add(bar.source)

        stamp = bar.timestamp_utc.isoformat()
        if rep.min_timestamp_utc is None or stamp < rep.min_timestamp_utc:
            rep.min_timestamp_utc = stamp
        if rep.max_timestamp_utc is None or stamp > rep.max_timestamp_utc:
            rep.max_timestamp_utc = stamp
        if rep.min_strike is None or bar.strike < rep.min_strike:
            rep.min_strike = bar.strike
        if rep.max_strike is None or bar.strike > rep.max_strike:
            rep.max_strike = bar.strike

        if self._track_contracts:
            self._seen_contracts.add(tuple(bar.contract_id))
            rep.contracts = len(self._seen_contracts)

        if self._track_duplicates:
            if len(self._seen_keys) >= self._max_tracked_keys:
                rep.duplicate_tracking_truncated = True
            else:
                key = bar.bar_key
                if key in self._seen_keys:
                    rep.duplicate_keys.append(key)
                else:
                    self._seen_keys.add(key)

    def consume(self, bars: Iterable[CanonicalBar]) -> ValidationReport:
        for bar in bars:
            self.observe(bar)
        return self.report

    def tee(self, bars: Iterable[CanonicalBar]) -> Iterator[CanonicalBar]:
        """Pass bars through while observing them."""
        for bar in bars:
            self.observe(bar)
            yield bar


def assert_no_duplicates(bars: Iterable[CanonicalBar]) -> int:
    """Raise :class:`DuplicateBarError` on the first repeated canonical bar key."""
    seen: set[BarKey] = set()
    count = 0
    for bar in bars:
        key = bar.bar_key
        if key in seen:
            raise DuplicateBarError(f"duplicate canonical bar {key.contract_id} @ {key.timestamp_utc.isoformat()}")
        seen.add(key)
        count += 1
    return count
