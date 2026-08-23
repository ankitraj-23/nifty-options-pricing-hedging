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
