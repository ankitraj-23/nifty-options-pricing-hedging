"""Exception hierarchy for the data foundation.

Every failure mode in Phase 1 is explicit: the readers and the expiry calendar
fail closed rather than guessing.  Nothing in this package is allowed to invent
an expiry date, repair a malformed bar, or silently drop a row.
"""

from __future__ import annotations


class DataFoundationError(Exception):
    """Base class for all data-foundation failures."""


class MalformedRowError(DataFoundationError):
    """A raw row could not be parsed, or violated a hard integrity rule."""


class MalformedFilenameError(DataFoundationError):
    """A raw filename did not match the expected source convention."""


class SchemaError(DataFoundationError):
    """A raw file header did not match the expected source schema."""


class ExpiryCalendarError(DataFoundationError):
    """Base class for expiry-calendar failures."""


class InsufficientCalendarError(ExpiryCalendarError):
    """The verified expiry calendar cannot answer the question asked.

    Raised instead of falling back to weekday arithmetic or to an unverified
    guess.  Carries enough context for the caller to widen the calendar.
    """


class DuplicateBarError(DataFoundationError):
    """The same canonical bar key appeared more than once."""


#: Coarse reject buckets shared by every reader.  Phase 2 requires that no row
#: is dropped silently: each rejection is counted under one of these reasons and
#: the original message is retained as a sample.
_REJECT_PATTERNS = (
    ("short_row", "short row"),
    ("bad_timestamp", "timestamp"),
    ("bad_clock", "clock"),
    ("outside_session", "outside the NSE session"),
    ("filename_date_mismatch", "disagrees with filename"),
    ("bad_strike", "strike"),
    ("bad_option_type", "option type"),
    ("ohlc_violation", "OHLC"),
    ("ohlc_violation", "below low"),
    ("ohlc_violation", "open/close outside"),
    ("dte_mismatch", "dte is inconsistent"),
    ("expiry_before_trade_date", "precedes trade date"),
    ("tradeable_mismatch", "tradeable"),
    ("bad_numeric", "unparseable"),
)


def classify_rejection(exc: Exception) -> str:
    """Bucket a rejection message; returns ``"other_malformed"`` when unmatched."""
    message = str(exc)
    for reason, needle in _REJECT_PATTERNS:
        if needle in message:
            return reason
    return "other_malformed"
