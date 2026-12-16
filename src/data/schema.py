"""Canonical option-bar representation shared by every data source.

The single most important decision encoded here is contract identity:

    contract_id = (expiry_date, strike, option_type)

An option contract is a *fixed physical* instrument.  Labels that float with
the underlying -- ``ATM``, ``ATM-3``, ``ATM+7`` -- describe where a strike sat
relative to spot at some moment, not which contract was traded.  The Rahul
dataset carries such a label (``strike_relative``); it is preserved only as
source metadata and is structurally incapable of participating in identity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Iterable, NamedTuple

from .errors import MalformedRowError
from .timeutils import IST, UTC

OPTION_TYPES = ("CE", "PE")

#: Strikes are quoted in rupees; two decimals is finer than any NIFTY strike
#: increment and keeps identity free of binary-float noise.
STRIKE_QUANTUM = 2

CANONICAL_FIELDS = (
    "timestamp_utc",
    "timestamp_ist",
    "trade_date",
    "expiry_date",
    "dte",
    "strike",
    "option_type",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "open_interest",
    "spot",
    "source",
    "tradeable",
)


class ContractId(NamedTuple):
    """Canonical identity of an option contract."""

    expiry_date: date
    strike: float
    option_type: str

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"NIFTY-{self.expiry_date:%Y%m%d}-{self.strike:g}-{self.option_type}"


class BarKey(NamedTuple):
    """Canonical identity of a single bar: a contract at an instant."""

    contract_id: ContractId
    timestamp_utc: datetime


def normalize_strike(value: Any) -> float:
    """Coerce a raw strike into the canonical rounded float form."""
    try:
        strike = round(float(value), STRIKE_QUANTUM)
    except (TypeError, ValueError) as exc:
        raise MalformedRowError(f"unparseable strike {value!r}") from exc
    if strike <= 0:
        raise MalformedRowError(f"non-positive strike {value!r}")
    return strike


def normalize_option_type(value: Any) -> str:
    """Coerce a raw option type into ``CE``/``PE``."""
    text = str(value or "").strip().upper()
    if text in OPTION_TYPES:
        return text
    # Senthil writes the column as ``right``; some vendors emit CALL/PUT there.
    if text in ("CALL", "C"):
        return "CE"
    if text in ("PUT", "P"):
        return "PE"
    raise MalformedRowError(f"unknown option type {value!r}")


@dataclass(frozen=True, slots=True)
class SourceMeta:
    """Non-canonical, source-specific annotations.

    Nothing in here may be used for identity, joins, or pricing truth.
    """

    strike_relative: str | None = None
    source_iv: float | None = None
    expiry_code: int | None = None
    source_file: str | None = None
    #: How ``spot`` was obtained, or why it is absent.  Recorded explicitly so a
    #: null spot is never mistaken for a value and never forward-filled.
    spot_source: str | None = None

    def is_empty(self) -> bool:
        return all(v is None for v in asdict(self).values())


@dataclass(frozen=True, slots=True)
class CanonicalBar:
    """One minute of one option contract, normalized across sources."""

    timestamp_utc: datetime
    timestamp_ist: datetime
    trade_date: date
    expiry_date: date
    dte: int
    strike: float
    option_type: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    open_interest: int | None
    spot: float | None
    source: str
    tradeable: bool
    meta: SourceMeta = field(default_factory=SourceMeta)

    def __post_init__(self) -> None:
        if self.timestamp_utc.tzinfo is None or self.timestamp_ist.tzinfo is None:
            raise MalformedRowError("canonical bars require timezone-aware timestamps")
        if self.timestamp_utc.utcoffset() != UTC.utcoffset(None):
            raise MalformedRowError("timestamp_utc must be expressed in UTC")
        if self.timestamp_ist.utcoffset() != IST.utcoffset(self.timestamp_ist.replace(tzinfo=None)):
            raise MalformedRowError("timestamp_ist must be expressed in Asia/Kolkata")
        if self.timestamp_utc != self.timestamp_ist:
            raise MalformedRowError("timestamp_utc and timestamp_ist must be the same instant")
        if self.option_type not in OPTION_TYPES:
            raise MalformedRowError(f"invalid option_type {self.option_type!r}")
        if self.expiry_date < self.trade_date:
            raise MalformedRowError(
                f"expiry {self.expiry_date} precedes trade date {self.trade_date}"
            )
        if self.dte != (self.expiry_date - self.trade_date).days:
            raise MalformedRowError("dte is inconsistent with expiry_date - trade_date")
        if self.tradeable != (self.volume > 0):
            raise MalformedRowError("tradeable must equal volume > 0")
        validate_ohlc(self.open, self.high, self.low, self.close)

    @property
    def contract_id(self) -> ContractId:
        return ContractId(self.expiry_date, self.strike, self.option_type)

    @property
    def bar_key(self) -> BarKey:
        return BarKey(self.contract_id, self.timestamp_utc)

    def to_dict(self, include_meta: bool = True) -> dict[str, Any]:
        """Flat, serialization-friendly mapping in canonical field order."""
        row: dict[str, Any] = {
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "timestamp_ist": self.timestamp_ist.isoformat(),
            "trade_date": self.trade_date.isoformat(),
            "expiry_date": self.expiry_date.isoformat(),
            "dte": self.dte,
            "strike": self.strike,
            "option_type": self.option_type,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "open_interest": self.open_interest,
            "spot": self.spot,
            "source": self.source,
            "tradeable": self.tradeable,
        }
        if include_meta:
            row.update(
                {
                    "meta_strike_relative": self.meta.strike_relative,
                    "meta_source_iv": self.meta.source_iv,
                    "meta_expiry_code": self.meta.expiry_code,
                    "meta_source_file": self.meta.source_file,
                    "meta_spot_source": self.meta.spot_source,
                }
            )
        return row


def validate_ohlc(open_: float, high: float, low: float, close: float) -> None:
    """Reject bars that cannot describe a real minute of trading."""
    values = (open_, high, low, close)
    if any(v is None for v in values):
        raise MalformedRowError("OHLC contains a null")
    if any(v < 0 for v in values):
        raise MalformedRowError(f"negative OHLC value in {values}")
    if high < low:
        raise MalformedRowError(f"high {high} below low {low}")
    if high < max(open_, close) or low > min(open_, close):
        raise MalformedRowError(f"open/close outside high-low range in {values}")


def find_duplicate_bars(bars: Iterable[CanonicalBar]) -> list[BarKey]:
    """Return every canonical bar key that occurs more than once."""
    seen: set[BarKey] = set()
    duplicates: dict[BarKey, None] = {}
    for bar in bars:
        key = bar.bar_key
        if key in seen:
            duplicates[key] = None
        seen.add(key)
    return list(duplicates)
