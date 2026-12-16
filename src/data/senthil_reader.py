"""Streaming reader for the Senthil 2024 NIFTY options archive.

Kaggle: ``senthilkumarvaithi/historical-nifty-options-2024-all-expiries``

The ZIP holds ~1,400 per-(expiry, trade-date) CSVs laid out as::

    2024/2024APR/NIFTY-02MAY24-30APR24.csv
                       ^expiry   ^trade date

Each member is decompressed and parsed as a stream; the archive is never
extracted to disk.

This source is treated as *independent* of the Rahul dataset -- nothing about
its semantics is assumed to match.  Two structural differences matter:

* Option rows carry a bare ``HH:MM`` clock, not a date.  The trade date comes
  from the filename, and the reader validates that every row is a plausible
  session minute for that date; rows that do carry a full datetime (the bundled
  index files do) must agree with the filename or the row is rejected.
* There is no spot column, so ``spot`` is ``None``.  The archive does ship
  NIFTY index minute bars under ``2024/2024Nifty/`` which could supply spot in a
  later phase; joining them is out of scope for Phase 1.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import Counter
from datetime import date, datetime, time
from pathlib import Path
from typing import Iterator

from .errors import (
    MalformedFilenameError,
    MalformedRowError,
    SchemaError,
    classify_rejection,
)
from .schema import CanonicalBar, SourceMeta, normalize_option_type, normalize_strike
from .spot_index import SPOT_SOURCE_INDEX, SPOT_SOURCE_MISSING, SpotIndex
from .timeutils import in_session, ist_from_local, to_utc

SOURCE_NAME = "senthil"

EXPECTED_HEADER = (
    "datetime",
    "strike_price",
    "right",
    "open",
    "high",
    "low",
    "close",
    "open_interest",
    "volume",
)

#: ``NIFTY-<EXPIRY>-<TRADEDATE>.csv`` with dates as ``DDMMMYY``.
FILENAME_PATTERN = re.compile(
    r"^NIFTY-(?P<expiry>\d{2}[A-Z]{3}\d{2})-(?P<trade>\d{2}[A-Z]{3}\d{2})\.csv$",
    re.IGNORECASE,
)

#: Explicit month map: ``%b`` in :func:`datetime.strptime` is locale dependent.
_MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

#: Members that are not per-contract option files.
EXPIRY_REFERENCE_MEMBER = "expiry.csv"
INDEX_DIR_MARKER = "2024Nifty/"


def parse_ddmmmyy(token: str) -> date:
    """Parse a ``DDMMMYY`` token such as ``02MAY24`` into a date (20xx)."""
    text = (token or "").strip().upper()
    if len(text) != 7:
        raise MalformedFilenameError(f"bad DDMMMYY token {token!r}")
    day_text, month_text, year_text = text[:2], text[2:5], text[5:]
    month = _MONTHS.get(month_text)
    if month is None:
        raise MalformedFilenameError(f"unknown month {month_text!r} in {token!r}")
    try:
        return date(2000 + int(year_text), month, int(day_text))
    except ValueError as exc:
        raise MalformedFilenameError(f"invalid date in token {token!r}: {exc}") from exc


def parse_senthil_filename(name: str) -> tuple[date, date]:
    """Split ``NIFTY-02MAY24-30APR24.csv`` into ``(expiry_date, trade_date)``."""
    basename = name.rsplit("/", 1)[-1]
    match = FILENAME_PATTERN.match(basename)
    if match is None:
        raise MalformedFilenameError(f"filename {name!r} does not match NIFTY-<expiry>-<trade>.csv")
    expiry_date = parse_ddmmmyy(match.group("expiry"))
    trade_date = parse_ddmmmyy(match.group("trade"))
    if expiry_date < trade_date:
        raise MalformedFilenameError(
            f"filename {basename!r} claims expiry {expiry_date} before trade date {trade_date}"
        )
    return expiry_date, trade_date


def parse_row_clock(raw: str, trade_date: date) -> time:
    """Parse a Senthil ``datetime`` cell and validate it against the filename date.

    Accepts a bare ``HH:MM`` clock (option files) or a full ``YYYY-MM-DD HH:MM``
    stamp (index files).  A full stamp whose date disagrees with the filename is
    a hard error -- that mismatch is the whole point of the check.
    """
    text = (raw or "").strip()
    if not text:
        raise MalformedRowError("empty datetime cell")
    if " " in text or "T" in text:
        try:
            stamp = datetime.fromisoformat(text.replace("T", " "))
        except ValueError as exc:
            raise MalformedRowError(f"unparseable datetime {raw!r}") from exc
        if stamp.date() != trade_date:
            raise MalformedRowError(
                f"row date {stamp.date()} disagrees with filename trade date {trade_date}"
            )
        return stamp.time().replace(second=0, microsecond=0)
    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise MalformedRowError(f"unparseable clock {raw!r}")
    try:
        return time(int(parts[0]), int(parts[1]))
    except ValueError as exc:
        raise MalformedRowError(f"unparseable clock {raw!r}") from exc


def _to_float(value: str, field_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise MalformedRowError(f"unparseable {field_name} {value!r}") from exc


def _to_int(value: str, field_name: str) -> int:
    try:
        return int(float((value or "").strip()))
    except (TypeError, ValueError) as exc:
        raise MalformedRowError(f"unparseable {field_name} {value!r}") from exc


class SenthilReader:
    """Stream canonical bars out of the Senthil ZIP without extracting it."""

    def __init__(
        self,
        zip_path: str | Path,
        *,
        strict: bool = True,
        enforce_session: bool = True,
        spot_index: SpotIndex | None = None,
    ) -> None:
        """``spot_index`` is optional and defaults to off, preserving the
        Phase-1 behaviour of ``spot = None`` for this source.  When supplied,
        spot is joined on ``trade_date + exact minute`` only -- never
        forward-filled -- and every bar records how spot was obtained (or that
        it was not) in ``meta.spot_source``.
        """
        self.zip_path = Path(zip_path)
        self.strict = strict
        self.enforce_session = enforce_session
        self.spot_index = spot_index
        self.rows_skipped_malformed = 0
        self.malformed_reasons: Counter = Counter()
        self.malformed_samples: dict[str, list[str]] = {}
        self.rows_read = 0
        self.spot_joined = 0
        self.spot_missing = 0

    # ------------------------------------------------------------- inventory

    def list_option_files(self) -> list[str]:
        """Every per-contract option CSV member, sorted."""
        with zipfile.ZipFile(self.zip_path) as archive:
            names = archive.namelist()
        return sorted(
            n
            for n in names
            if n.lower().endswith(".csv")
            and not n.endswith(EXPIRY_REFERENCE_MEMBER)
            and INDEX_DIR_MARKER not in n
        )

    def list_index_files(self) -> list[str]:
        """NIFTY index minute-bar members bundled with the archive."""
        with zipfile.ZipFile(self.zip_path) as archive:
            names = archive.namelist()
        return sorted(n for n in names if INDEX_DIR_MARKER in n and n.lower().endswith(".csv"))

    def read_dataset_expiry_list(self) -> list[date]:
        """Expiry dates from the archive's own ``expiry.csv``.

        Dataset-supplied evidence, **not** NSE-verified.  Deliberately not fed
        into ``data/reference/nifty_expiries.csv``.
        """
        with zipfile.ZipFile(self.zip_path) as archive:
            member = next(
                (n for n in archive.namelist() if n.endswith(EXPIRY_REFERENCE_MEMBER)), None
            )
            if member is None:
                return []
            with archive.open(member) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                reader = csv.DictReader(text)
                if not reader.fieldnames or "ExpiryDate" not in reader.fieldnames:
                    raise SchemaError(f"{member}: expected an ExpiryDate column")
                return [parse_ddmmmyy(row["ExpiryDate"]) for row in reader if row.get("ExpiryDate")]

    def expiry_dates_from_filenames(self) -> list[date]:
        """Distinct expiry dates implied by option filenames, sorted."""
        return sorted({parse_senthil_filename(n)[0] for n in self.list_option_files()})

    # ---------------------------------------------------------------- bars

    def iter_bars(self, member: str, limit: int | None = None) -> Iterator[CanonicalBar]:
        """Yield canonical bars for one member CSV."""
        expiry_date, trade_date = parse_senthil_filename(member)
        emitted = 0
        with zipfile.ZipFile(self.zip_path) as archive, archive.open(member, "r") as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            reader = csv.DictReader(text)
            actual = tuple(h.strip() for h in (reader.fieldnames or ()))
            if actual != EXPECTED_HEADER:
                raise SchemaError(
                    f"{member}: unexpected header.\n expected {EXPECTED_HEADER}\n actual   {actual}"
                )
            for row in reader:
                self.rows_read += 1
                try:
                    bar = self._build_bar(row, member, expiry_date, trade_date)
                except MalformedRowError as exc:
                    reason = classify_rejection(exc)
                    self.rows_skipped_malformed += 1
                    self.malformed_reasons[reason] += 1
                    bucket = self.malformed_samples.setdefault(reason, [])
                    if len(bucket) < 5:
                        bucket.append(f"{member}: {exc}"[:500])
                    if self.strict:
                        raise
                    continue
                emitted += 1
                yield bar
                if limit is not None and emitted >= limit:
                    return

    def iter_all_bars(self, limit: int | None = None) -> Iterator[CanonicalBar]:
        """Yield canonical bars across every option member in the archive."""
        emitted = 0
        for member in self.list_option_files():
            for bar in self.iter_bars(member):
                emitted += 1
                yield bar
                if limit is not None and emitted >= limit:
                    return

    def _build_bar(
        self, row: dict[str, str], member: str, expiry_date: date, trade_date: date
    ) -> CanonicalBar:
        if any(row.get(col) is None for col in EXPECTED_HEADER):
            raise MalformedRowError(f"{member}: short row {row!r}")

        clock = parse_row_clock(row["datetime"], trade_date)
        if self.enforce_session and not in_session(clock):
            raise MalformedRowError(f"{member}: {clock} falls outside the NSE session")

        timestamp_ist = ist_from_local(trade_date, clock)
        volume = _to_int(row["volume"], "volume")

        spot: float | None = None
        spot_source: str | None = None
        if self.spot_index is not None:
            spot = self.spot_index.close_at(trade_date, clock)
            if spot is None:
                self.spot_missing += 1
                spot_source = SPOT_SOURCE_MISSING
            else:
                self.spot_joined += 1
                spot_source = SPOT_SOURCE_INDEX

        return CanonicalBar(
            timestamp_utc=to_utc(timestamp_ist),
            timestamp_ist=timestamp_ist,
            trade_date=trade_date,
            expiry_date=expiry_date,
            dte=(expiry_date - trade_date).days,
            strike=normalize_strike(row["strike_price"]),
            option_type=normalize_option_type(row["right"]),
            open=_to_float(row["open"], "open"),
            high=_to_float(row["high"], "high"),
            low=_to_float(row["low"], "low"),
            close=_to_float(row["close"], "close"),
            volume=volume,
            open_interest=_to_int(row["open_interest"], "open_interest"),
            # No spot column in this source; the value, when present, comes
            # from the bundled 2024Nifty/ index minute bars via an exact-minute
            # join.  A miss stays null and is labelled, never filled.
            spot=spot,
            source=SOURCE_NAME,
            tradeable=volume > 0,
            meta=SourceMeta(source_file=member, spot_source=spot_source),
        )

