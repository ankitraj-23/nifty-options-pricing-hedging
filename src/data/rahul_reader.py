"""Streaming reader for the Rahul/Dhan 1-minute NIFTY options archive.

Kaggle: ``rahultr1/nifty-options-weekly-1min-2025-01-01-to-2026-07-25``

The archive holds a single ~1.88 GB CSV.  It is never extracted and never
loaded into memory: :mod:`zipfile` decompresses it as a stream, a
:class:`csv.DictReader` walks it row by row, and each row is converted into a
:class:`~data.schema.CanonicalBar` and yielded immediately.  Peak RSS is a few
megabytes regardless of file size.

Source quirks handled here
--------------------------
``strike_relative``
    An ATM-relative *label* (``ATM``, ``ATM-10``, ...).  Because the physical
    strike is fixed and spot moves, the same contract carries different labels
    on different days.  It is stored in :class:`~data.schema.SourceMeta` only.
``iv``
    Contains zeros and other invalid values; retained as ``meta.source_iv`` and
    never treated as canonical implied volatility.
``volume == 0``
    ~13.8% of rows.  Such bars repeat the previous close and are marked
    ``tradeable=False`` rather than dropped.
``expiry_code``
    Only 1/2/3.  Resolved against the verified expiry calendar; the file itself
    contains no expiry date.
"""

from __future__ import annotations

import csv
import io
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterator, Literal

from .errors import ExpiryCalendarError, MalformedRowError, SchemaError, classify_rejection
from .expiry_calendar import ExpiryCalendar
from .schema import CanonicalBar, SourceMeta, normalize_option_type, normalize_strike
from .timeutils import parse_utc_timestamp, to_ist

SOURCE_NAME = "rahul"

EXPECTED_HEADER = (
    "timestamp",
    "expiry_code",
    "strike_relative",
    "option_type",
    "open",
    "high",
    "low",
    "close",
    "iv",
    "volume",
    "strike_price",
    "oi",
    "spot_price",
    "from_date",
    "to_date",
)

UnresolvedPolicy = Literal["raise", "skip"]


@dataclass(slots=True)
class ReaderStats:
    """Counters describing what a streaming pass actually did."""

    rows_read: int = 0
    bars_emitted: int = 0
    rows_skipped_unresolved_expiry: int = 0
    rows_skipped_malformed: int = 0
    unresolved_trade_dates: set[date] = field(default_factory=set)
    #: Phase 2: rejected rows are classified, not just counted, so the build
    #: manifest can reconcile rows_read == bars_emitted + every rejection reason.
    malformed_reasons: Counter = field(default_factory=Counter)
    malformed_samples: dict[str, list[str]] = field(default_factory=dict)

    def record_malformed(self, reason: str, detail: str) -> None:
        self.rows_skipped_malformed += 1
        self.malformed_reasons[reason] += 1
        bucket = self.malformed_samples.setdefault(reason, [])
        if len(bucket) < 5:
            bucket.append(detail[:500])

    def as_dict(self) -> dict[str, object]:
        return {
            "rows_read": self.rows_read,
            "bars_emitted": self.bars_emitted,
            "rows_skipped_unresolved_expiry": self.rows_skipped_unresolved_expiry,
            "rows_skipped_malformed": self.rows_skipped_malformed,
            "malformed_reasons": dict(sorted(self.malformed_reasons.items())),
            "malformed_samples": {k: v for k, v in sorted(self.malformed_samples.items())},
            "unresolved_trade_dates": sorted(d.isoformat() for d in self.unresolved_trade_dates),
        }

    def reconciles(self) -> bool:
        """Every row read must be accounted for exactly once."""
        return self.rows_read == (
            self.bars_emitted
            + self.rows_skipped_unresolved_expiry
            + self.rows_skipped_malformed
        )


def _to_float(value: str, field_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise MalformedRowError(f"unparseable {field_name} {value!r}") from exc


def _to_int(value: str, field_name: str) -> int:
    text = (value or "").strip()
    try:
        return int(float(text))
    except (TypeError, ValueError) as exc:
        raise MalformedRowError(f"unparseable {field_name} {value!r}") from exc


class RahulReader:
    """Stream canonical bars out of the Rahul ZIP without extracting it.

    Parameters
    ----------
    zip_path:
        Path to the Kaggle ZIP.  Opened read-only; raw data is never modified.
    calendar:
        Verified :class:`~data.expiry_calendar.ExpiryCalendar` used to turn
        ``expiry_code`` into a real expiry date.
    on_unresolved:
        ``"raise"`` (default) fails closed on the first trade date the verified
        calendar cannot cover.  ``"skip"`` is an explicit opt-in for auditing:
        such rows are counted in :attr:`stats` and their trade dates recorded,
        so nothing is dropped silently.
    """

    def __init__(
        self,
        zip_path: str | Path,
        calendar: ExpiryCalendar,
        *,
        on_unresolved: UnresolvedPolicy = "raise",
        member: str | None = None,
        strict: bool = True,
    ) -> None:
        if on_unresolved not in ("raise", "skip"):
            raise ValueError(f"invalid on_unresolved policy {on_unresolved!r}")
        self.zip_path = Path(zip_path)
        self.calendar = calendar
        self.on_unresolved: UnresolvedPolicy = on_unresolved
        self.strict = strict
        self._member = member
        self.stats = ReaderStats()

    def member_name(self) -> str:
        """Name of the single CSV member inside the archive."""
        if self._member is not None:
            return self._member
        with zipfile.ZipFile(self.zip_path) as archive:
            members = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise SchemaError(f"{self.zip_path}: expected exactly one CSV member, found {members}")
        self._member = members[0]
        return self._member

    def iter_bars(self, limit: int | None = None) -> Iterator[CanonicalBar]:
        """Yield canonical bars, streaming the compressed CSV."""
        member = self.member_name()
        with zipfile.ZipFile(self.zip_path) as archive, archive.open(member, "r") as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            reader = csv.DictReader(text)
            self._check_header(reader.fieldnames)
            expiry_cache: dict[tuple[date, int], date | None] = {}
            for row in reader:
                self.stats.rows_read += 1
                try:
                    bar = self._build_bar(row, expiry_cache)
                except MalformedRowError as exc:
                    self.stats.record_malformed(classify_rejection(exc), f"row {self.stats.rows_read}: {exc}")
                    if self.strict:
                        raise
                    continue
                if bar is None:
                    continue
                self.stats.bars_emitted += 1
                yield bar
                if limit is not None and self.stats.bars_emitted >= limit:
                    return

    # ---------------------------------------------------------------- helpers

    def _check_header(self, header: list[str] | None) -> None:
        actual = tuple(h.strip() for h in (header or ()))
        if actual != EXPECTED_HEADER:
            raise SchemaError(
                f"{self.zip_path}: unexpected header.\n expected {EXPECTED_HEADER}\n actual   {actual}"
            )

    def _build_bar(
        self, row: dict[str, str], expiry_cache: dict[tuple[date, int], date | None]
    ) -> CanonicalBar | None:
        if any(row.get(col) is None for col in EXPECTED_HEADER):
            raise MalformedRowError(f"short row: {row!r}")

        timestamp_utc = parse_utc_timestamp(row["timestamp"])
        timestamp_ist = to_ist(timestamp_utc)
        trade_date = timestamp_ist.date()
        expiry_code = _to_int(row["expiry_code"], "expiry_code")

        cache_key = (trade_date, expiry_code)
        if cache_key in expiry_cache:
            expiry_date = expiry_cache[cache_key]
        else:
            try:
                expiry_date = self.calendar.resolve_expiry_code(trade_date, expiry_code)
            except ExpiryCalendarError:
                if self.on_unresolved == "raise":
                    raise
                expiry_date = None
            expiry_cache[cache_key] = expiry_date

        if expiry_date is None:
            self.stats.rows_skipped_unresolved_expiry += 1
            self.stats.unresolved_trade_dates.add(trade_date)
            return None

        volume = _to_int(row["volume"], "volume")
        raw_iv = _to_float(row["iv"], "iv")

        return CanonicalBar(
            timestamp_utc=timestamp_utc,
            timestamp_ist=timestamp_ist,
            trade_date=trade_date,
            expiry_date=expiry_date,
            dte=(expiry_date - trade_date).days,
            # Identity uses the actual traded strike, never strike_relative.
            strike=normalize_strike(row["strike_price"]),
            option_type=normalize_option_type(row["option_type"]),
            open=_to_float(row["open"], "open"),
            high=_to_float(row["high"], "high"),
            low=_to_float(row["low"], "low"),
            close=_to_float(row["close"], "close"),
            volume=volume,
            open_interest=_to_int(row["oi"], "oi"),
            spot=_to_float(row["spot_price"], "spot_price"),
            source=SOURCE_NAME,
            tradeable=volume > 0,
            meta=SourceMeta(
                strike_relative=(row["strike_relative"] or "").strip() or None,
                # Zero/negative IV is a vendor placeholder, not a measurement.
                source_iv=raw_iv if raw_iv > 0 else None,
                expiry_code=expiry_code,
                source_file=self.member_name(),
            ),
        )


# ---------------------------------------------------------------------------
# Phase 2: cheap raw scans that do not build canonical bars
# ---------------------------------------------------------------------------

#: Column positions in ``EXPECTED_HEADER``; used by the fast raw scan below.
COL_TIMESTAMP = EXPECTED_HEADER.index("timestamp")
COL_EXPIRY_CODE = EXPECTED_HEADER.index("expiry_code")

_IST_OFFSET_TD = None


def scan_trade_date_codes(
    zip_path: str | Path, *, member: str | None = None, progress: object = None
) -> dict[date, set[int]]:
    """Map every IST trade date in the archive to the ``expiry_code``\\ s present.

    A single streamed pass with no canonical-bar construction: this is how the
    build learns which (trade_date, expiry_code) pairs the calendar must be able
    to answer *before* any processing starts, so the pipeline can fail closed up
    front instead of half way through a 15.5M-row run.
    """
    from datetime import datetime, timedelta

    ist_offset = timedelta(hours=5, minutes=30)
    found: dict[date, set[int]] = {}
    path = Path(zip_path)
    with zipfile.ZipFile(path) as archive:
        name = member or next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        with archive.open(name, "r") as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            header = tuple(h.strip() for h in text.readline().rstrip("\n").split(","))
            if header != EXPECTED_HEADER:
                raise SchemaError(f"{path}: unexpected header {header}")
            rows = 0
            for line in text:
                fields = line.split(",", COL_EXPIRY_CODE + 1)
                stamp = fields[COL_TIMESTAMP]
                trade_date = (datetime.fromisoformat(stamp) + ist_offset).date()
                code = int(fields[COL_EXPIRY_CODE])
                bucket = found.get(trade_date)
                if bucket is None:
                    found[trade_date] = {code}
                elif code not in bucket:
                    bucket.add(code)
                rows += 1
                if progress is not None and rows % 2_000_000 == 0:
                    progress(rows)
    return dict(sorted(found.items()))

