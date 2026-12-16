"""NIFTY index minute bars bundled with the Senthil archive, as a spot source.

The archive ships twelve monthly files under ``2024/2024Nifty/`` with the
header ``datetime,open,high,low,close,volume``.  They are the only candidate
spot series for that source, so they are audited before they are trusted:

* **Schema** -- the header must match exactly; a drift is a hard error.
* **Timestamp semantics** -- the stamps are *naive* ``YYYY-MM-DD HH:MM``.  They
  are treated as Asia/Kolkata wall-clock only because the audit shows every one
  of the 91,875 bars falls in ``09:15..15:29`` with exactly 375 bars on each of
  245 days, which is the NSE continuous session to the minute.  That is
  evidence, not an assumption, and :meth:`SpotIndex.audit` recomputes it.
* **Duplicates / OHLC / coverage** -- counted, never repaired.
* **Alignment** -- the 245 index days must cover the option files' trade dates.

Join policy (deterministic, documented, never silent)
----------------------------------------------------
Spot is joined on ``trade_date + exact minute``.  There is **no** forward fill,
no nearest-minute search and no interpolation.  A minute with no index bar
yields ``spot = None`` and ``meta.spot_source = "missing_index_minute"``; the
count and rate of those are reported by the build and the audit.  Bars are kept
rather than rejected, because dropping them would silently distort the minute
grid the option series lives on -- the same reasoning that keeps zero-volume
bars.
"""

from __future__ import annotations

import csv
import io
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Iterator

from .errors import MalformedRowError, SchemaError
from .schema import validate_ohlc
from .timeutils import SESSION_END_EXCLUSIVE, SESSION_START, in_session

INDEX_DIR_MARKER = "2024Nifty/"
EXPECTED_INDEX_HEADER = ("datetime", "open", "high", "low", "close", "volume")

#: Recorded on every canonical bar so a null spot is always explainable.
SPOT_SOURCE_INDEX = "senthil_index_minute"
SPOT_SOURCE_MISSING = "missing_index_minute"


@dataclass(slots=True)
class SpotIndexAudit:
    members: list[str] = field(default_factory=list)
    rows: int = 0
    distinct_minutes: int = 0
    duplicate_minutes: int = 0
    duplicate_examples: list[str] = field(default_factory=list)
    invalid_ohlc: int = 0
    outside_session: int = 0
    nonzero_volume_rows: int = 0
    days: int = 0
    bars_per_day_histogram: dict[int, int] = field(default_factory=dict)
    first_minute: str | None = None
    last_minute: str | None = None
    min_close: float | None = None
    max_close: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "members": self.members,
            "rows": self.rows,
            "distinct_minutes": self.distinct_minutes,
            "duplicate_minutes": self.duplicate_minutes,
            "duplicate_examples": self.duplicate_examples,
            "invalid_ohlc_rows": self.invalid_ohlc,
            "rows_outside_nse_session": self.outside_session,
            "nonzero_volume_rows": self.nonzero_volume_rows,
            "distinct_days": self.days,
            "bars_per_day_histogram": {str(k): v for k, v in sorted(self.bars_per_day_histogram.items())},
            "first_minute": self.first_minute,
            "last_minute": self.last_minute,
            "min_close": self.min_close,
            "max_close": self.max_close,
            "session_window_assumed": f"{SESSION_START:%H:%M}..{SESSION_END_EXCLUSIVE:%H:%M} IST",
        }

    @property
    def clean(self) -> bool:
        return (
            self.rows > 0
            and self.duplicate_minutes == 0
            and self.invalid_ohlc == 0
            and self.outside_session == 0
        )


class SpotIndex:
    """Minute-resolution NIFTY index closes keyed by ``(trade_date, HH:MM)``."""

    def __init__(self, closes: dict[tuple[date, time], float]) -> None:
        self._closes = closes
        self._days = {d for d, _ in closes}

    # ------------------------------------------------------------------ load

    @classmethod
    def list_members(cls, zip_path: str | Path) -> list[str]:
        with zipfile.ZipFile(zip_path) as archive:
            names = archive.namelist()
        return sorted(n for n in names if INDEX_DIR_MARKER in n and n.lower().endswith(".csv"))

    @classmethod
    def iter_rows(cls, zip_path: str | Path, member: str) -> Iterator[tuple[datetime, float, float, float, float, int]]:
        with zipfile.ZipFile(zip_path) as archive, archive.open(member, "r") as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            reader = csv.DictReader(text)
            actual = tuple(h.strip() for h in (reader.fieldnames or ()))
            if actual != EXPECTED_INDEX_HEADER:
                raise SchemaError(
                    f"{member}: unexpected index header.\n expected {EXPECTED_INDEX_HEADER}"
                    f"\n actual   {actual}"
                )
            for row in reader:
                stamp = (row["datetime"] or "").strip()
                try:
                    moment = datetime.strptime(stamp, "%Y-%m-%d %H:%M")
                except ValueError as exc:
                    raise MalformedRowError(f"{member}: unparseable index stamp {stamp!r}") from exc
                if moment.tzinfo is not None:  # pragma: no cover - strptime cannot produce this
                    raise MalformedRowError(f"{member}: unexpected timezone in {stamp!r}")
                yield (
                    moment,
                    float(row["open"]),
                    float(row["high"]),
                    float(row["low"]),
                    float(row["close"]),
                    int(float(row["volume"])),
                )

    @classmethod
    def audit(cls, zip_path: str | Path) -> tuple["SpotIndex", SpotIndexAudit]:
        """Parse and audit the bundled index files in one pass."""
        report = SpotIndexAudit()
        closes: dict[tuple[date, time], float] = {}
        per_day: Counter = Counter()

        for member in cls.list_members(zip_path):
            report.members.append(member)
            for moment, open_, high, low, close, volume in cls.iter_rows(zip_path, member):
                report.rows += 1
                key = (moment.date(), moment.time())
                if key in closes:
                    report.duplicate_minutes += 1
                    if len(report.duplicate_examples) < 5:
                        report.duplicate_examples.append(moment.isoformat(sep=" "))
                else:
                    closes[key] = close
                per_day[moment.date()] += 1

                try:
                    validate_ohlc(open_, high, low, close)
                except MalformedRowError:
                    report.invalid_ohlc += 1
                if not in_session(moment.time()):
                    report.outside_session += 1
                if volume != 0:
                    report.nonzero_volume_rows += 1

                stamp = moment.isoformat(sep=" ")
                if report.first_minute is None or stamp < report.first_minute:
                    report.first_minute = stamp
                if report.last_minute is None or stamp > report.last_minute:
                    report.last_minute = stamp
                if report.min_close is None or close < report.min_close:
                    report.min_close = close
                if report.max_close is None or close > report.max_close:
                    report.max_close = close

        report.distinct_minutes = len(closes)
        report.days = len(per_day)
        report.bars_per_day_histogram = dict(Counter(per_day.values()))
        return cls(closes), report

    # ------------------------------------------------------------------ join

    def close_at(self, trade_date: date, clock: time) -> float | None:
        """Exact-minute lookup. Never forward-fills, never interpolates."""
        return self._closes.get((trade_date, clock.replace(second=0, microsecond=0)))

    def covers_day(self, trade_date: date) -> bool:
        return trade_date in self._days

    @property
    def days(self) -> frozenset[date]:
        return frozenset(self._days)

    def __len__(self) -> int:
        return len(self._closes)
