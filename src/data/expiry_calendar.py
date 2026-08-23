"""Verified NIFTY expiry calendar and Rahul expiry-code resolution.

Design stance
-------------
The NIFTY weekly expiry weekday changed during 2025 and the transition left
genuinely overlapping expiries in the listing (both 25-SEP-2025 and
30-SEP-2025 exist).  Any rule of the form "Thursday before September, Tuesday
afterwards" is therefore wrong on real data.  This module refuses to derive
expiries at all: it only serves dates that a human verified against the NSE
Historical Contract-wise Price Volume interface and recorded in
``data/reference/nifty_expiries.csv``.

Because "the first upcoming expiry" is only answerable when the calendar is
*complete* around the trade date, a verified date list is not sufficient on its
own.  A second file, ``data/reference/nifty_expiry_coverage.csv``, declares the
windows over which the operator asserts the listing was read contiguously.
Resolution outside those windows fails closed, which stops a March-2025 trade
date from silently resolving "code 1" to the July-2025 expiry across a gap.
"""

from __future__ import annotations

import csv
from bisect import bisect_left
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, Sequence

from .errors import ExpiryCalendarError, InsufficientCalendarError

DEFAULT_CALENDAR_PATH = Path("data/reference/nifty_expiries.csv")
DEFAULT_COVERAGE_PATH = Path("data/reference/nifty_expiry_coverage.csv")

EXPIRY_COLUMNS = ("expiry_date", "source", "verified")
COVERAGE_COLUMNS = ("start_date", "end_date", "basis")

#: Rahul's ``expiry_code`` column is documented (and empirically confirmed, see
#: PROJECT_STATUS.md) to take values 1, 2, 3 meaning the 1st/2nd/3rd upcoming
#: expiry relative to the trade date.
VALID_EXPIRY_CODES = (1, 2, 3)

_TRUE = {"true", "t", "yes", "y", "1"}
_FALSE = {"false", "f", "no", "n", "0"}


def _parse_date(value: str, *, field: str) -> date:
    try:
        return date.fromisoformat((value or "").strip())
    except ValueError as exc:
        raise ExpiryCalendarError(f"invalid {field} {value!r}: expected ISO YYYY-MM-DD") from exc


def _parse_bool(value: str, *, field: str) -> bool:
    text = (value or "").strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ExpiryCalendarError(f"invalid {field} {value!r}: expected a boolean")


@dataclass(frozen=True, slots=True)
class ExpiryRecord:
    expiry_date: date
    source: str
    verified: bool
    notes: str = ""


@dataclass(frozen=True, slots=True)
class CoverageWindow:
    """A date range over which the verified expiry list is asserted complete."""

    start_date: date
    end_date: date
    basis: str
    notes: str = ""

    def contains(self, day: date) -> bool:
        return self.start_date <= day <= self.end_date


class ExpiryCalendar:
    """Read-only view over the verified expiry reference data."""

    def __init__(
        self,
        records: Iterable[ExpiryRecord],
        coverage: Iterable[CoverageWindow] = (),
    ) -> None:
        seen: dict[date, ExpiryRecord] = {}
        for record in records:
            existing = seen.get(record.expiry_date)
            if existing is not None and existing.verified != record.verified:
                raise ExpiryCalendarError(
                    f"conflicting verified flags for expiry {record.expiry_date}"
                )
            seen[record.expiry_date] = record
        self._records: tuple[ExpiryRecord, ...] = tuple(
            sorted(seen.values(), key=lambda r: r.expiry_date)
        )
        self._verified: tuple[date, ...] = tuple(
            r.expiry_date for r in self._records if r.verified
        )
        self._coverage: tuple[CoverageWindow, ...] = tuple(
            sorted(coverage, key=lambda w: w.start_date)
        )
        for window in self._coverage:
            if window.end_date < window.start_date:
                raise ExpiryCalendarError(f"inverted coverage window {window}")

    # ------------------------------------------------------------------ load

    @classmethod
    def from_csv(
        cls,
        path: str | Path = DEFAULT_CALENDAR_PATH,
        coverage_path: str | Path | None = DEFAULT_COVERAGE_PATH,
    ) -> "ExpiryCalendar":
        records = list(_read_expiries(Path(path)))
        windows: list[CoverageWindow] = []
        if coverage_path is not None:
            coverage_file = Path(coverage_path)
            if coverage_file.exists():
                windows = list(_read_coverage(coverage_file))
        return cls(records, windows)

    # ----------------------------------------------------------------- views

    @property
    def records(self) -> tuple[ExpiryRecord, ...]:
        return self._records

    @property
    def coverage_windows(self) -> tuple[CoverageWindow, ...]:
        return self._coverage

    def verified_expiries(self) -> tuple[date, ...]:
        """Every verified expiry, ascending."""
        return self._verified

    def contains(self, day: date) -> bool:
        return day in set(self._verified)

    def upcoming(self, trade_date: date, limit: int | None = None) -> tuple[date, ...]:
        """Verified expiries on or after ``trade_date`` (expiry day itself counts)."""
        start = bisect_left(self._verified, trade_date)
        window = self._verified[start:]
        return window if limit is None else window[:limit]

    def coverage_for(self, trade_date: date) -> CoverageWindow | None:
        for window in self._coverage:
            if window.contains(trade_date):
                return window
        return None

    # ------------------------------------------------------------ resolution

    def resolve_expiry_code(self, trade_date: date, expiry_code: int) -> date:
        """Map a Rahul ``expiry_code`` to a concrete verified expiry date.

        ``1`` is the nearest upcoming expiry, ``2`` the second, ``3`` the third,
        counting expiries on or after ``trade_date``.

        Raises :class:`InsufficientCalendarError` whenever the verified calendar
        cannot answer with certainty -- outside a declared coverage window, or
        when the window does not extend far enough to contain the requested
        code.  There is deliberately no weekday-arithmetic fallback.
        """
        if expiry_code not in VALID_EXPIRY_CODES:
            raise ExpiryCalendarError(
                f"unsupported expiry_code {expiry_code!r}; expected one of {VALID_EXPIRY_CODES}"
            )

        window = self.coverage_for(trade_date)
        if window is None:
            raise InsufficientCalendarError(
                f"trade date {trade_date} lies outside every declared expiry-calendar "
                f"coverage window {self.coverage_summary()}; refusing to infer an expiry"
            )

        candidates = [d for d in self.upcoming(trade_date) if d <= window.end_date]
        if len(candidates) < expiry_code:
            raise InsufficientCalendarError(
                f"expiry_code {expiry_code} for trade date {trade_date} needs "
                f"{expiry_code} verified expiries inside coverage window "
                f"{window.start_date}..{window.end_date}, found {len(candidates)}; "
                "extend data/reference/nifty_expiries.csv with NSE-verified dates"
            )
        return candidates[expiry_code - 1]

    def can_resolve(self, trade_date: date, expiry_code: int) -> bool:
        """Non-raising probe for auditing coverage."""
        try:
            self.resolve_expiry_code(trade_date, expiry_code)
        except ExpiryCalendarError:
            return False
        return True

    def coverage_summary(self) -> list[str]:
        return [f"{w.start_date}..{w.end_date}" for w in self._coverage]


def _require_columns(header: Sequence[str] | None, required: Sequence[str], path: Path) -> None:
    present = set(header or ())
    missing = [c for c in required if c not in present]
    if missing:
        raise ExpiryCalendarError(f"{path}: missing required column(s) {missing}")


def _read_expiries(path: Path) -> Iterable[ExpiryRecord]:
    if not path.exists():
        raise ExpiryCalendarError(f"expiry calendar not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader.fieldnames, EXPIRY_COLUMNS, path)
        for line_no, row in enumerate(reader, start=2):
            try:
                yield ExpiryRecord(
                    expiry_date=_parse_date(row["expiry_date"], field="expiry_date"),
                    source=(row["source"] or "").strip(),
                    verified=_parse_bool(row["verified"], field="verified"),
                    notes=(row.get("notes") or "").strip(),
                )
            except ExpiryCalendarError as exc:
                raise ExpiryCalendarError(f"{path}:{line_no}: {exc}") from exc


def _read_coverage(path: Path) -> Iterable[CoverageWindow]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader.fieldnames, COVERAGE_COLUMNS, path)
        for line_no, row in enumerate(reader, start=2):
            try:
                yield CoverageWindow(
                    start_date=_parse_date(row["start_date"], field="start_date"),
                    end_date=_parse_date(row["end_date"], field="end_date"),
                    basis=(row["basis"] or "").strip(),
                    notes=(row.get("notes") or "").strip(),
                )
            except ExpiryCalendarError as exc:
                raise ExpiryCalendarError(f"{path}:{line_no}: {exc}") from exc
