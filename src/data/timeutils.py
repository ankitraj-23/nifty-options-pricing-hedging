"""Timezone handling for Indian equity-derivatives minute bars.

Two rules hold everywhere in this project:

1. ``timestamp_utc`` is always timezone-aware UTC.
2. ``timestamp_ist`` is always the same instant rendered in ``Asia/Kolkata``
   and ``trade_date`` is always the *IST calendar date* of that instant.

Asia/Kolkata is UTC+05:30 with no DST for the whole period covered by both
datasets, but the conversion is done via :mod:`zoneinfo` rather than a hard
coded offset so the code stays correct if it is ever pointed at older data.
"""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

from .errors import MalformedRowError

UTC = timezone.utc
IST = ZoneInfo("Asia/Kolkata")

#: NSE equity-derivatives continuous session (IST).  The last one-minute bar of
#: the session opens at 15:29, so 15:30 is an exclusive upper bound.
SESSION_START = time(9, 15)
SESSION_END_EXCLUSIVE = time(15, 30)


def parse_utc_timestamp(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp that must already carry a UTC offset.

    Naive timestamps are rejected: guessing a zone is exactly the kind of
    silent inference this project forbids.
    """
    text = (raw or "").strip()
    if not text:
        raise MalformedRowError("empty timestamp")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise MalformedRowError(f"unparseable timestamp {raw!r}") from exc
    if parsed.tzinfo is None:
        raise MalformedRowError(f"timestamp {raw!r} is timezone-naive; refusing to assume a zone")
    return parsed.astimezone(UTC)


def to_ist(moment: datetime) -> datetime:
    """Convert a timezone-aware instant to Asia/Kolkata."""
    if moment.tzinfo is None:
        raise MalformedRowError("cannot convert a timezone-naive datetime to IST")
    return moment.astimezone(IST)


def ist_from_local(day: date, clock: time) -> datetime:
    """Build a timezone-aware IST instant from an IST calendar date and clock time."""
    return datetime.combine(day, clock, tzinfo=IST)


def to_utc(moment: datetime) -> datetime:
    """Convert a timezone-aware instant to UTC."""
    if moment.tzinfo is None:
        raise MalformedRowError("cannot convert a timezone-naive datetime to UTC")
    return moment.astimezone(UTC)


def in_session(clock: time) -> bool:
    """True when an IST clock time falls inside the continuous NSE session."""
    return SESSION_START <= clock < SESSION_END_EXCLUSIVE
