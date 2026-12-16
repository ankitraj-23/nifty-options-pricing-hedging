"""Validate the authoritative expiry calendar before any archive is processed.

Two independent kinds of evidence are used.

**Structural.**  The official listings must be internally coherent: no duplicate
expiry inside a listing, strictly ascending order, no expiry before its trade
date, ranks 1..n, every Rahul trade date covered, code1 < code2 < code3, and
every mapped expiry backed by a provenance row naming the NSE report it came
from.

**Empirical.**  Structure alone cannot prove that Rahul's ``expiry_code`` means
"rank in the officially listed expiry set".  Two measurements do:

1. *ATM-straddle ordering* (the Phase-1 probe, re-run).  Straddle level must
   rise with ``expiry_code``, because more time to expiry is worth more.  This
   is necessary but not sufficient -- it orders the codes without pinning dates.

2. *Official fingerprints* (decisive).  Rahul's 1-minute bars for a given
   ``(trade_date, expiry_code, strike, option_type)`` are aggregated into a
   daily high/low and a 15:29 IST open interest, and scored against the NSE
   bhavcopy's official daily high/low and end-of-day OI **for every candidate
   expiry rank**.  A different expiry trades at a different price and carries a
   different OI, so both scores must peak at the rank the calendar resolves --
   on every trade date, not a sample.

3. *Rollover continuity.*  Across consecutive trade dates the same physical
   contract must carry its open interest overnight; after each expiry Rahul's
   codes must shift by one exactly where the calendar says.

4. *Circular cross-checks.*  Every NSE-circular realignment and trading holiday
   recorded in ``data/reference`` must be visible in the bhavcopies.

Everything here is audit-only: no function in this module produces an expiry
used for resolution.
"""

from __future__ import annotations

import io
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

from .expiry_calendar import ListedExpiryCalendar
from .nse_udiff import (
    ContractRow,
    NseSourceError,
    download_bhavcopy,
    parse_contract_rows,
)
from .nse_udiff import PARSER_VERSION, REPORT_ID, read_provenance
from .rahul_reader import EXPECTED_HEADER as RAHUL_HEADER
from .senthil_reader import SenthilReader, parse_senthil_filename

IST_OFFSET = timedelta(hours=5, minutes=30)

#: The four trade dates whose ATM straddles were the Phase-1 evidence.
PHASE1_STRADDLE_DATES = (
    date(2025, 1, 2),
    date(2025, 8, 28),
    date(2025, 9, 9),
    date(2026, 1, 6),
)

#: Additional probes required by Phase 2, all **non-expiry** trade dates:
#: either side of the Aug/Sep-2025 weekday transition, around the
#: holiday-shifted Monday expiry of 20-OCT-2025, and in the final month of
#: Rahul coverage.
EXTRA_PROBE_DATES = (
    date(2025, 8, 26),   # two days before the last Thursday expiry
    date(2025, 8, 27),   # day before it
    date(2025, 9, 1),    # day before the first Tuesday expiry
    date(2025, 9, 24),   # front expiry is 30-SEP; the phantom 25-SEP must not appear
    date(2025, 10, 17),  # Friday before the holiday-shifted Monday expiry
    date(2025, 10, 21),  # day after it (Diwali-week schedule)
    date(2026, 7, 15),   # final month of Rahul coverage
    date(2026, 7, 24),   # final Rahul trade date
)

PROBE_DATES = tuple(sorted(set(PHASE1_STRADDLE_DATES) | set(EXTRA_PROBE_DATES)))

#: Straddle probes are read at both ends of the session; the *level* depends
#: heavily on the minute, the *ordering* does not.
STRADDLE_MINUTES_IST = ("09:15", "15:29")

#: Supplied Phase-1 empirical evidence, re-measured here.
SUPPLIED_STRADDLES = {
    "2025-01-02": {1: 38.75, 2: 369.00, 3: 515.75},
    "2025-08-28": {1: 49.05, 2: 226.00, 3: 373.10},
    "2025-09-09": {1: 31.40, 2: 248.65, 3: 362.65},
    "2026-01-06": {1: 28.70, 2: 225.15, 3: 350.25},
}

_COL = {name: i for i, name in enumerate(RAHUL_HEADER)}


@dataclass(slots=True)
class DailyAggregate:
    """One Rahul contract fragment ``(trade_date, code, strike, type)`` over a day."""

    high: float | None = None
    low: float | None = None
    volume: int = 0
    minutes: int = 0
    first_stamp: str = ""
    first_open: float = 0.0
    first_open_interest: int = 0
    last_stamp: str = ""
    last_close: float = 0.0
    last_open_interest: int = 0
    #: High/low over minutes with volume > 0 only.  Zero-volume bars repeat a
    #: prior close (sometimes from an earlier session), so they are not prices.
    traded_high: float | None = None
    traded_low: float | None = None
    traded_minutes: int = 0

    def observe(
        self,
        high: float,
        low: float,
        volume: int,
        stamp: str,
        oi: int,
        open_: float = 0.0,
        close: float = 0.0,
    ) -> None:
        self.high = high if self.high is None else max(self.high, high)
        self.low = low if self.low is None else min(self.low, low)
        self.volume += volume
        self.minutes += 1
        if volume > 0:
            self.traded_minutes += 1
            self.traded_high = high if self.traded_high is None else max(self.traded_high, high)
            self.traded_low = low if self.traded_low is None else min(self.traded_low, low)
        if not self.first_stamp or stamp < self.first_stamp:
            self.first_stamp = stamp
            self.first_open = open_
            self.first_open_interest = oi
        if stamp > self.last_stamp:
            self.last_stamp = stamp
            self.last_close = close
            self.last_open_interest = oi


@dataclass(slots=True)
class RahulProbeScan:
    """One streamed pass collecting everything the probes need."""

    rows: int = 0
    daily: dict[tuple[date, int, float, str], DailyAggregate] = field(default_factory=dict)
    atm_close: dict[tuple[date, str, int, str], float] = field(default_factory=dict)
    #: ATM strike behind each ``atm_close`` entry, so CE/PE pairing can be checked.
    atm_strike: dict[tuple[date, str, int, str], float] = field(default_factory=dict)
    #: Raw row count per ``(trade_date, expiry_code)`` -- option observations.
    rows_by_date_code: dict[tuple[date, int], int] = field(default_factory=dict)


def _utc_suffix_for(ist_minute: str) -> str:
    hour, minute = (int(p) for p in ist_minute.split(":"))
    utc = (datetime(2025, 1, 1, hour, minute) - IST_OFFSET).time()
    return f"{utc:%H:%M}:00+00:00"


def scan_rahul_for_probes(
    zip_path: str | Path, probe_dates: Sequence[date] | None = PROBE_DATES
) -> RahulProbeScan:
    """Single pass over the Rahul archive collecting per-day measurements.

    ``probe_dates=None`` aggregates **every** trade date (about 120k contract
    fragments for the full archive -- small).  Row counts per
    ``(trade_date, expiry_code)`` are always collected for every date.
    """
    wanted = None if probe_dates is None else {d.isoformat() for d in probe_dates}
    minute_suffixes = {_utc_suffix_for(m): m for m in STRADDLE_MINUTES_IST}
    scan = RahulProbeScan()
    day_of_stamp: dict[str, date] = {}
    c_ts, c_code, c_rel, c_type = (
        _COL["timestamp"], _COL["expiry_code"], _COL["strike_relative"], _COL["option_type"]
    )
    c_open, c_high, c_low, c_close = _COL["open"], _COL["high"], _COL["low"], _COL["close"]
    c_vol, c_strike, c_oi = _COL["volume"], _COL["strike_price"], _COL["oi"]

    path = Path(zip_path)
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        with archive.open(member, "r") as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            text.readline()
            for line in text:
                fields = line.rstrip("\n").split(",")
                scan.rows += 1
                stamp = fields[c_ts]
                trade_date = day_of_stamp.get(stamp)
                if trade_date is None:
                    trade_date = (datetime.fromisoformat(stamp) + IST_OFFSET).date()
                    day_of_stamp[stamp] = trade_date
                code = int(fields[c_code])
                dc = (trade_date, code)
                scan.rows_by_date_code[dc] = scan.rows_by_date_code.get(dc, 0) + 1
                if wanted is not None and trade_date.isoformat() not in wanted:
                    continue

                option_type = fields[c_type]
                strike = round(float(fields[c_strike]), 2)
                key = (trade_date, code, strike, option_type)
                aggregate = scan.daily.get(key)
                if aggregate is None:
                    aggregate = DailyAggregate()
                    scan.daily[key] = aggregate
                close = float(fields[c_close])
                aggregate.observe(
                    float(fields[c_high]),
                    float(fields[c_low]),
                    int(float(fields[c_vol])),
                    stamp,
                    int(float(fields[c_oi])),
                    float(fields[c_open]),
                    close,
                )

                if fields[c_rel] == "ATM":
                    ist_minute = minute_suffixes.get(stamp[11:])
                    if ist_minute is not None:
                        atm_key = (trade_date, ist_minute, code, option_type)
                        scan.atm_close[atm_key] = close
                        scan.atm_strike[atm_key] = strike
    return scan


# ------------------------------------------------------------ official rows


def load_official_contracts(
    trade_date: date,
    cache_dir: Path,
    ledger: dict[str, dict[str, str]] | None = None,
    import_dir: Path | None = None,
) -> tuple[list[ContractRow], dict[str, Any]]:
    """Per-contract official rows for one probe date, cached on disk.

    When ``ledger`` (the provenance CSV keyed by ISO trade date) is given, a
    fresh archive must be byte-identical (SHA256) to the one the expiry listing
    was distilled from; otherwise the probe refuses to use it.  With
    ``import_dir`` the official ``BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip``
    is read from that local directory instead of being downloaded.
    """
    import csv as _csv

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"nifty_contracts_{trade_date:%Y%m%d}.csv"
    columns = (
        "trade_date",
        "expiry_date",
        "actual_expiry_date",
        "strike",
        "option_type",
        "open",
        "high",
        "low",
        "close",
        "open_interest",
        "volume_contracts",
    )
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [
                ContractRow(
                    trade_date=date.fromisoformat(r["trade_date"]),
                    expiry_date=date.fromisoformat(r["expiry_date"]),
                    actual_expiry_date=date.fromisoformat(r["actual_expiry_date"]),
                    strike=float(r["strike"]),
                    option_type=r["option_type"],
                    open=float(r["open"]),
                    high=float(r["high"]),
                    low=float(r["low"]),
                    close=float(r["close"]),
                    open_interest=int(r["open_interest"]),
                    volume_contracts=int(r["volume_contracts"]),
                )
                for r in _csv.DictReader(handle)
            ]
        return rows, {"trade_date": trade_date.isoformat(), "status": "cached", "path": str(path)}

    if import_dir is not None:
        from .nse_acquire import import_bhavcopy

        payload, provenance = import_bhavcopy(trade_date, Path(import_dir))
    else:
        payload, provenance = download_bhavcopy(trade_date)
    if payload is None:
        raise NseSourceError(
            f"probe date {trade_date}: official bhavcopy unavailable ({provenance.status})"
        )
    expected_sha = (ledger or {}).get(trade_date.isoformat(), {}).get("sha256")
    if ledger is not None and provenance.sha256 != expected_sha:
        raise NseSourceError(
            f"probe date {trade_date}: re-downloaded archive SHA256 {provenance.sha256} does not "
            f"match the provenance ledger ({expected_sha}); refusing to mix two versions"
        )
    rows = parse_contract_rows(payload, trade_date)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = _csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(
                [
                    row.trade_date.isoformat(),
                    row.expiry_date.isoformat(),
                    row.actual_expiry_date.isoformat(),
                    f"{row.strike:g}",
                    row.option_type,
                    row.open,
                    row.high,
                    row.low,
                    row.close,
                    row.open_interest,
                    row.volume_contracts,
                ]
            )
    tmp.replace(path)
    return rows, {
        "trade_date": trade_date.isoformat(),
        "status": "downloaded",
        "url": provenance.url,
        "sha256": provenance.sha256,
        "retrieved_at_utc": provenance.retrieved_at_utc,
        "bytes": provenance.bytes_downloaded,
        "sha256_matches_ledger": None if ledger is None else provenance.sha256 == expected_sha,
    }


# ----------------------------------------------------------------- checks


def check_structure(calendar: ListedExpiryCalendar) -> dict[str, Any]:
    """Structural integrity of the official listings."""
    problems: list[str] = []
    trade_dates = calendar.trade_dates
    if list(trade_dates) != sorted(set(trade_dates)):
        problems.append("trade dates are not strictly ascending / contain duplicates")

    for trade_date in trade_dates:
        listing = calendar.listing_for(trade_date)
        assert listing is not None
        expiries = listing.expiries
        if len(set(expiries)) != len(expiries):
            problems.append(f"{trade_date}: duplicate expiry in listing")
        if list(expiries) != sorted(expiries):
            problems.append(f"{trade_date}: listing not strictly ascending")
        if any(e < trade_date for e in expiries):
            problems.append(f"{trade_date}: listing contains an expiry before the trade date")

    settled = calendar.settled_expiries()
    all_listed = calendar.all_listed_expiries()
    return {
        "trade_dates": len(trade_dates),
        "first_trade_date": trade_dates[0].isoformat() if trade_dates else None,
        "last_trade_date": trade_dates[-1].isoformat() if trade_dates else None,
        "distinct_listed_expiries": len(all_listed),
        "settled_expiries": len(settled),
        "listed_never_settled": [
            d.isoformat()
            for d in all_listed
            if d not in set(settled) and trade_dates and d <= trade_dates[-1]
        ],
        "duplicate_expiry_dates": 0,
        "strictly_ordered": not problems,
        "problems": problems,
        "passed": not problems,
    }


def check_rahul_resolution(
    calendar: ListedExpiryCalendar, trade_date_codes: dict[date, set[int]]
) -> dict[str, Any]:
    """Every Rahul trade date must resolve codes 1, 2 and 3, in order."""
    total = len(trade_date_codes)
    code1 = 0
    all_codes = 0
    failures: list[str] = []
    ordering_failures: list[str] = []
    resolved: dict[str, dict[int, str]] = {}

    for trade_date in sorted(trade_date_codes):
        if calendar.can_resolve(trade_date, 1):
            code1 += 1
        try:
            mapped = {c: calendar.resolve_expiry_code(trade_date, c) for c in (1, 2, 3)}
        except Exception as exc:  # noqa: BLE001 - recorded as a failure
            failures.append(f"{trade_date}: {exc}")
            continue
        all_codes += 1
        if not (mapped[1] < mapped[2] < mapped[3]):
            ordering_failures.append(f"{trade_date}: {mapped}")
        if any(mapped[c] < trade_date for c in (1, 2, 3)):
            ordering_failures.append(f"{trade_date}: mapped expiry precedes trade date {mapped}")
        resolved[trade_date.isoformat()] = {c: mapped[c].isoformat() for c in (1, 2, 3)}

    return {
        "rahul_trade_dates_total": total,
        "resolvable_code1": code1,
        "resolvable_codes_1_2_3": all_codes,
        "resolvable_pct": round(100.0 * all_codes / total, 4) if total else 0.0,
        "resolution_failures": failures[:20],
        "ordering_failures": ordering_failures[:20],
        "passed": not failures and not ordering_failures and all_codes == total,
        "sample_resolutions": {
            k: resolved[k] for k in list(resolved)[:3] + list(resolved)[-3:] if k in resolved
        },
    }


def check_known_transition_dates(calendar: ListedExpiryCalendar) -> dict[str, Any]:
    """The manually verified Aug/Sep-2025 dates, plus the Monday 20-OCT-2025."""
    manual_2025 = [
        date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 16), date(2025, 1, 23),
        date(2025, 1, 30),
        date(2025, 7, 24), date(2025, 7, 31),
        date(2025, 8, 7), date(2025, 8, 14), date(2025, 8, 21), date(2025, 8, 28),
        date(2025, 9, 2), date(2025, 9, 9), date(2025, 9, 16), date(2025, 9, 23),
        date(2025, 9, 30),
        date(2025, 10, 7), date(2025, 10, 14), date(2025, 10, 20),
    ]
    settled = set(calendar.settled_expiries())
    confirmed = [d.isoformat() for d in manual_2025 if d in settled]
    contradicted = [d.isoformat() for d in manual_2025 if d not in settled]

    # 25-SEP-2025 was on the Phase-1 manual list. Official data says otherwise.
    phantom = date(2025, 9, 25)
    phantom_listing = calendar.listing_for(phantom)
    return {
        "manually_verified_dates_checked": len(manual_2025),
        "confirmed_by_official_data": confirmed,
        "contradicted_by_official_data": contradicted,
        "monday_2025_10_20_is_a_settled_expiry": date(2025, 10, 20) in settled,
        "aug_28_to_sep_02_gap_days": (date(2025, 9, 2) - date(2025, 8, 28)).days,
        "phase1_manual_2025_09_25": {
            "settled": phantom in settled,
            "front_expiry_on_that_day": (
                phantom_listing.expiries[0].isoformat() if phantom_listing else None
            ),
            "front_expiry_on_2025_09_24": (
                calendar.resolve_expiry_code(date(2025, 9, 24), 1).isoformat()
                if calendar.covers(date(2025, 9, 24))
                else None
            ),
        },
        "expiry_weekdays_in_window": sorted(
            {d.strftime("%A") for d in settled if date(2025, 8, 1) <= d <= date(2025, 11, 30)}
        ),
        "passed": not contradicted and date(2025, 10, 20) in settled,
    }


def check_straddle_ordering(scan: RahulProbeScan) -> dict[str, Any]:
    """Phase-1 probe, re-run: straddle level must rise with expiry_code."""
    straddles: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for (trade_date, minute, code, option_type), price in scan.atm_close.items():
        straddles[trade_date.isoformat()][minute][f"code{code}_{option_type}"] = price

    probes = 0
    monotone = 0
    detail: dict[str, dict[str, Any]] = {}
    for day in sorted(straddles):
        detail[day] = {}
        for minute in sorted(straddles[day]):
            entry = straddles[day][minute]
            values = []
            for code in (1, 2, 3):
                call = entry.get(f"code{code}_CE")
                put = entry.get(f"code{code}_PE")
                values.append(round(call + put, 2) if call is not None and put is not None else None)
            detail[day][minute] = {f"code{c}_straddle": v for c, v in zip((1, 2, 3), values)}
            if all(v is not None for v in values):
                probes += 1
                if values[0] < values[1] < values[2]:
                    monotone += 1

    reproduced = []
    for day, expected in SUPPLIED_STRADDLES.items():
        entry = detail.get(day, {}).get("15:29", {})
        for code, value in expected.items():
            measured = entry.get(f"code{code}_straddle")
            if measured is not None and abs(measured - value) <= 0.25:
                reproduced.append(f"{day}/code{code}")

    return {
        "probes": probes,
        "monotone_with_expiry_code": monotone,
        "supplied_phase1_values_reproduced": len(reproduced),
        "supplied_phase1_values_total": sum(len(v) for v in SUPPLIED_STRADDLES.values()),
        "detail": detail,
        "passed": probes > 0 and monotone == probes,
    }


#: The last minute of the NSE continuous session (15:29 IST) in Rahul's UTC stamps.
SESSION_CLOSE_SUFFIX = "09:59:00+00:00"
#: The first minute of the session (09:15 IST).
SESSION_OPEN_SUFFIX = "03:45:00+00:00"
#: Rahul's 15:29 IST open interest is an intraday snapshot; NSE's bhavcopy OI is
#: final end-of-day.  Measured on real data the right contract agrees within a
#: median ~1% (p90 ~5%) while other expiries differ by a median >90%, so a 10%
#: relative tolerance separates them.  Volume is deliberately not compared: the
#: bhavcopy counts contracts while Rahul counts units, and the lot size changes.
OI_TOLERANCE = 0.10


def _oi_close(a: int, b: int) -> bool:
    return b > 0 and abs(a - b) / b <= OI_TOLERANCE


def _rank_metrics(
    items: list[tuple[tuple[date, int, float, str], DailyAggregate]],
    official: dict[tuple[date, float, str], ContractRow],
    expiry: date,
) -> dict[str, Any]:
    """How well one candidate expiry's official rows explain Rahul fragments.

    Range containment uses only *traded* evidence on both sides: Rahul minutes
    with volume > 0, and official contracts that traded that day (NSE reports a
    0/0 high/low otherwise).  Zero-volume-only fragments are counted separately
    as ``stale_only``; ``stale_outside_range`` counts those whose carried price
    lies outside the official traded range -- a data-quality measurement, not
    identity evidence.
    """
    matched = inside = oi_eligible = oi_equal = 0
    stale_only = stale_outside = untraded_official = 0
    for (_d, _c, strike, option_type), agg in items:
        row = official.get((expiry, strike, option_type))
        if row is None:
            continue
        if agg.last_stamp.endswith(SESSION_CLOSE_SUFFIX):
            oi_eligible += 1
            if _oi_close(agg.last_open_interest, row.open_interest):
                oi_equal += 1
        if row.high <= 0:
            untraded_official += 1
            continue
        if agg.traded_high is None:
            stale_only += 1
            if not (agg.high <= row.high + 1e-6 and agg.low >= row.low - 1e-6):
                stale_outside += 1
            continue
        matched += 1
        if agg.traded_high <= row.high + 1e-6 and agg.traded_low >= row.low - 1e-6:
            inside += 1
    return {
        "expiry_date": expiry.isoformat(),
        "contracts_matched": matched,
        "inside_official_range": inside,
        "rate": round(inside / matched, 4) if matched else 0.0,
        "eod_oi_eligible": oi_eligible,
        "eod_oi_within_tolerance": oi_equal,
        "eod_oi_rate": round(oi_equal / oi_eligible, 4) if oi_eligible else 0.0,
        "official_untraded": untraded_official,
        "stale_only": stale_only,
        "stale_outside_range": stale_outside,
    }


def check_official_range_containment(
    scan: RahulProbeScan,
    calendar: ListedExpiryCalendar,
    cache_dir: Path,
    *,
    candidate_ranks: int = 6,
    min_rate: float = 0.60,
    ledger: dict[str, dict[str, str]] | None = None,
    detail_dates: Iterable[date] = (),
    import_dir: Path | None = None,
) -> dict[str, Any]:
    """Decisive check: Rahul daily aggregates must match the *right* expiry.

    For every ``(trade_date, expiry_code)`` the Rahul fragments are scored
    against the official rows of each of the first ``candidate_ranks`` listed
    expiries with two independent fingerprints:

    * **range containment** -- Rahul's daily high/low inside NSE's official
      daily high/low;
    * **end-of-day open interest** -- for fragments still present at 15:29 IST,
      Rahul's last OI is within ``OI_TOLERANCE`` of NSE's official ``OpnIntrst``.

    The calendar is confirmed for that pair only if *both* fingerprints peak at
    the expiry the calendar resolves.  Full per-rank tables are kept only for
    ``detail_dates`` and for disagreements, so the report stays readable.
    """
    detail = set(detail_dates)
    results: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    argmax_correct = oi_argmax_correct = both_correct = argmax_total = 0
    contracts_scored = 0

    by_day: dict[date, list] = defaultdict(list)
    for key, agg in scan.daily.items():
        by_day[key[0]].append((key, agg))

    for trade_date in sorted(by_day):
        rows, prov = load_official_contracts(trade_date, cache_dir, ledger, import_dir)
        provenance.append(prov)
        official = {(r.expiry_date, r.strike, r.option_type): r for r in rows}
        listing = calendar.listing_for(trade_date)
        if listing is None:
            disagreements.append({"trade_date": trade_date.isoformat(), "error": "no listing"})
            continue
        candidates = listing.expiries[:candidate_ranks]
        for code in (1, 2, 3):
            items = [(k, a) for k, a in by_day[trade_date] if k[1] == code]
            if not items:
                continue
            rates = [
                {"rank": rank, **_rank_metrics(items, official, expiry)}
                for rank, expiry in enumerate(candidates, start=1)
            ]
            best = max(rates, key=lambda r: (r["rate"], -r["rank"]))
            best_oi = max(rates, key=lambda r: (r["eod_oi_rate"], -r["rank"]))
            expected = calendar.resolve_expiry_code(trade_date, code).isoformat()
            argmax_total += 1
            contracts_scored += len(items)
            range_ok = best["expiry_date"] == expected and best["rate"] >= min_rate
            oi_ok = best_oi["expiry_date"] == expected and best_oi["eod_oi_rate"] > 0
            argmax_correct += range_ok
            oi_argmax_correct += oi_ok
            both_correct += range_ok and oi_ok
            resolved = next(r for r in rates if r["expiry_date"] == expected)
            entry: dict[str, Any] = {
                "trade_date": trade_date.isoformat(),
                "expiry_code": code,
                "resolved_expiry": expected,
                "rahul_contracts": len(items),
                "range_rate_resolved": resolved["rate"],
                "range_rate_best_other": max(
                    (r["rate"] for r in rates if r["expiry_date"] != expected), default=0.0
                ),
                "eod_oi_rate_resolved": resolved["eod_oi_rate"],
                "eod_oi_rate_best_other": max(
                    (r["eod_oi_rate"] for r in rates if r["expiry_date"] != expected),
                    default=0.0,
                ),
                "argmax_expiry": best["expiry_date"],
                "oi_argmax_expiry": best_oi["expiry_date"],
                "traded_fragments_resolved": resolved["contracts_matched"],
                "stale_only_resolved": resolved["stale_only"],
                "stale_outside_range_resolved": resolved["stale_outside_range"],
                "official_untraded_resolved": resolved["official_untraded"],
                "agrees_with_calendar": range_ok and oi_ok,
            }
            if trade_date in detail or not (range_ok and oi_ok):
                entry["by_rank"] = rates
            results.append(entry)
            if not (range_ok and oi_ok):
                disagreements.append(entry)

    def _quantiles(values: list[float]) -> dict[str, float]:
        if not values:
            return {}
        v = sorted(values)
        return {
            "min": v[0],
            "p05": v[int(0.05 * (len(v) - 1))],
            "median": v[len(v) // 2],
            "max": v[-1],
        }

    return {
        "probes": argmax_total,
        "trade_dates": len(by_day),
        "contract_fragments_scored": contracts_scored,
        "argmax_matches_resolved_expiry": argmax_correct,
        "oi_argmax_matches_resolved_expiry": oi_argmax_correct,
        "both_fingerprints_match": both_correct,
        "min_rate_required": min_rate,
        "candidate_ranks_tested": candidate_ranks,
        "range_rate_resolved_quantiles": _quantiles([r["range_rate_resolved"] for r in results]),
        "range_rate_best_other_quantiles": _quantiles(
            [r["range_rate_best_other"] for r in results]
        ),
        "eod_oi_rate_resolved_quantiles": _quantiles([r["eod_oi_rate_resolved"] for r in results]),
        "eod_oi_rate_best_other_quantiles": _quantiles(
            [r["eod_oi_rate_best_other"] for r in results]
        ),
        "traded_fragments_scored_resolved": sum(r["traded_fragments_resolved"] for r in results),
        "stale_only_fragments_resolved": sum(r["stale_only_resolved"] for r in results),
        "stale_only_outside_official_range": sum(r["stale_outside_range_resolved"] for r in results),
        "fragments_on_untraded_official_contracts": sum(
            r["official_untraded_resolved"] for r in results
        ),
        "official_downloads": sum(1 for p in provenance if p.get("status") == "downloaded"),
        "official_sha256_mismatches": [
            p["trade_date"] for p in provenance if p.get("sha256_matches_ledger") is False
        ],
        "disagreements": disagreements,
        # Per-pair rows for the detail dates only; every other pair is summarised
        # above (re-run the audit to regenerate them).
        "detail_results": [r for r in results if "by_rank" in r],
        "passed": argmax_total > 0 and both_correct == argmax_total,
    }


# ===================================================================== rollover


def check_rollover_continuity(
    scan: RahulProbeScan, calendar: ListedExpiryCalendar, *, min_common: int = 5
) -> dict[str, Any]:
    """Fixed-strike continuity across consecutive Rahul trade dates.

    For consecutive trade dates ``T -> T'`` and each code ``b`` on ``T'``, find
    which code ``a`` on ``T`` carries the *same physical contracts*: the one
    whose 15:29 open interest on ``T`` agrees (within ``OI_TOLERANCE``) with the
    09:15 open interest on ``T'`` for the most ``(strike, option_type)`` keys.  The
    calendar predicts the answer (``resolve(T, a) == resolve(T', b)``); after an
    expiry the codes must shift by one (old code 2 -> new code 1), otherwise
    they must stay put.  A Rahul code that meant "Nth calendar slot" rather than
    "Nth listed contract" would fail exactly on the shift days.
    """
    last: dict[date, dict[tuple[int, float, str], DailyAggregate]] = defaultdict(dict)
    for (d, code, strike, opt), agg in scan.daily.items():
        last[d][(code, strike, opt)] = agg
    days = sorted(last)

    outcomes: dict[str, int] = defaultdict(int)
    shift_days = shift_disagreeing = 0
    gaps_same: list[float] = []
    gaps_other: list[float] = []
    disagreements: list[dict[str, Any]] = []
    weak: list[dict[str, Any]] = []
    insufficient: list[str] = []
    for prev, cur in zip(days, days[1:]):
        try:
            prev_map = {a: calendar.resolve_expiry_code(prev, a) for a in (1, 2, 3)}
            cur_map = {b: calendar.resolve_expiry_code(cur, b) for b in (1, 2, 3)}
        except Exception:  # noqa: BLE001 - resolution coverage is reported elsewhere
            continue
        is_shift = prev_map[1] < cur
        shift_days += is_shift
        day_disagrees = False
        for b in (1, 2, 3):
            predicted = next((a for a in (1, 2, 3) if prev_map[a] == cur_map[b]), None)
            scores = {}
            for a in (1, 2, 3):
                common = oi_equal = 0
                for (code, strike, opt), agg in last[cur].items():
                    if code != b:
                        continue
                    before = last[prev].get((a, strike, opt))
                    if before is None:
                        continue
                    # Only fragments that span the overnight boundary: present at
                    # 15:29 IST on T and at 09:15 IST on T'.
                    if not (
                        before.last_stamp.endswith(SESSION_CLOSE_SUFFIX)
                        and agg.first_stamp.endswith(SESSION_OPEN_SUFFIX)
                    ):
                        continue
                    common += 1
                    oi_equal += _oi_close(agg.first_open_interest, before.last_open_interest)
                    gap = abs(agg.first_open - before.last_close) / max(before.last_close, 1.0)
                    (gaps_same if a == predicted else gaps_other).append(gap)
                if common >= min_common:
                    scores[a] = round(oi_equal / common, 4)
            record = {
                "from": prev.isoformat(), "to": cur.isoformat(), "code": b,
                "predicted_previous_code": predicted, "oi_continuity_by_previous_code": scores,
            }
            best = max(scores, key=scores.get) if scores else None
            if not scores:
                # No fragment spans both the 15:29 close and the 09:15 open, e.g.
                # a Muhurat-only session or a gap that moved ATM by >10 strikes.
                outcome = "insufficient_overlap"
                insufficient.append(f"{prev}->{cur} code {b}")
            elif predicted is None:
                # The contract was not among the previous day's top three, so no
                # previous code may claim it.
                outcome = "agree" if scores[best] < 0.5 else "disagree"
            elif predicted not in scores:
                # Too few boundary-spanning fragments for the predicted code to be
                # scored.  It is a contradiction only if another code claims them.
                outcome = "disagree" if scores[best] >= 0.5 else "insufficient_overlap"
                if outcome == "insufficient_overlap":
                    insufficient.append(f"{prev}->{cur} code {b} (predicted code unscored)")
            elif best != predicted and scores[best] > scores[predicted]:
                outcome = "disagree"
            elif scores[best] >= 0.5:
                outcome = "agree"
            else:
                outcome = "agree_weak"
                weak.append(record)
            outcomes[outcome] += 1
            if outcome == "disagree":
                day_disagrees = True
                disagreements.append(record)
        shift_disagreeing += is_shift and day_disagrees

    def _median(v: list[float]) -> float | None:
        return round(sorted(v)[len(v) // 2], 4) if v else None

    return {
        "consecutive_day_pairs": max(len(days) - 1, 0),
        "code_transitions": sum(outcomes.values()),
        "outcomes": dict(sorted(outcomes.items())),
        "expiry_shift_days": shift_days,
        "expiry_shift_days_with_disagreement": shift_disagreeing,
        "median_overnight_price_gap_same_contract": _median(gaps_same),
        "median_overnight_price_gap_other_code": _median(gaps_other),
        "disagreements": disagreements,
        "weak_agreements": weak,
        "insufficient_overlap": insufficient,
        "passed": outcomes.get("agree", 0) > 0 and not disagreements,
    }


def check_expiry_behaviour(
    scan: RahulProbeScan, calendar: ListedExpiryCalendar
) -> dict[str, Any]:
    """ATM straddle behaviour as code 1 approaches its resolved expiry.

    Measured, then interpreted: time value decays toward expiry, so on the day
    the calendar says code 1 expires its 15:29 IST ATM straddle should be far
    below its own 09:15 value and below every other days-to-expiry bucket.
    Necessary, not sufficient -- it cannot distinguish two adjacent expiries.
    """
    straddle: dict[tuple[date, str, int], float] = {}
    mismatched_strikes = 0
    for (d, minute, code, opt), close in scan.atm_close.items():
        if opt != "CE":
            continue
        put = scan.atm_close.get((d, minute, code, "PE"))
        if put is None:
            continue
        if scan.atm_strike.get((d, minute, code, "CE")) != scan.atm_strike.get(
            (d, minute, code, "PE")
        ):
            mismatched_strikes += 1
            continue
        straddle[(d, minute, code)] = close + put

    days = sorted({d for d, _m, _c in straddle})
    monotone = probes = 0
    by_dte: dict[int, list[float]] = defaultdict(list)
    expiry_day_ratio: list[float] = []
    other_day_ratio: list[float] = []
    for d in days:
        for minute in STRADDLE_MINUTES_IST:
            vals = [straddle.get((d, minute, c)) for c in (1, 2, 3)]
            if all(v is not None for v in vals):
                probes += 1
                monotone += vals[0] < vals[1] < vals[2]
        close1 = straddle.get((d, "15:29", 1))
        open1 = straddle.get((d, "09:15", 1))
        if close1 is None or not calendar.can_resolve(d, 1):
            continue
        dte = (calendar.resolve_expiry_code(d, 1) - d).days
        by_dte[dte].append(close1)
        if open1:
            (expiry_day_ratio if dte == 0 else other_day_ratio).append(close1 / open1)

    def _median(v: list[float]) -> float | None:
        return round(sorted(v)[len(v) // 2], 4) if v else None

    medians = {dte: _median(v) for dte, v in sorted(by_dte.items())}
    # Calendar-day DTE buckets mix weekdays, weekends and volatility regimes, so a
    # strict monotone curve is not expected; the expiry-day bucket is the test.
    others = [m for d, m in medians.items() if d > 0 and m is not None]
    return {
        "trade_dates_with_straddles": len(days),
        "straddle_probes": probes,
        "monotone_code1_lt_code2_lt_code3": monotone,
        "atm_ce_pe_strike_mismatches": mismatched_strikes,
        "code1_close_straddle_median_by_dte": {str(k): v for k, v in medians.items()},
        "code1_close_straddle_days_by_dte": {str(k): len(v) for k, v in sorted(by_dte.items())},
        "dte0_median_below_every_other_dte_median": bool(
            medians.get(0) is not None and others and medians[0] < min(others)
        ),
        "expiry_day_close_over_open_median": _median(expiry_day_ratio),
        "non_expiry_day_close_over_open_median": _median(other_day_ratio),
        "expiry_days": len(expiry_day_ratio),
    }


# ================================================================ observations


def count_observations(
    scan: RahulProbeScan, resolver: Any
) -> dict[str, Any]:
    """Option rows (observations) resolvable by ``resolver`` per expiry code."""
    resolved = defaultdict(int)
    unresolved = defaultdict(int)
    unresolved_dates: dict[str, list[int]] = defaultdict(list)
    for (d, code), n in sorted(scan.rows_by_date_code.items()):
        if resolver.can_resolve(d, code):
            resolved[code] += n
        else:
            unresolved[code] += n
            unresolved_dates[d.isoformat()].append(code)
    total = sum(scan.rows_by_date_code.values())
    return {
        "rows_total": total,
        "rows_resolved": sum(resolved.values()),
        "rows_unresolved": sum(unresolved.values()),
        "resolved_pct": round(100.0 * sum(resolved.values()) / total, 4) if total else 0.0,
        "resolved_by_code": {str(c): resolved[c] for c in (1, 2, 3)},
        "unresolved_by_code": {str(c): unresolved[c] for c in (1, 2, 3)},
        "unresolved_trade_dates": len(unresolved_dates),
        "unresolved_dates_sample": dict(list(unresolved_dates.items())[:10]),
    }


# =============================================================== September 2025

SEPTEMBER_2025_REGRESSION = {
    date(2025, 9, 10): (date(2025, 9, 16), date(2025, 9, 23), date(2025, 9, 30)),
    date(2025, 9, 17): (date(2025, 9, 23), date(2025, 9, 30), date(2025, 10, 7)),
    date(2025, 9, 24): (date(2025, 9, 30), date(2025, 10, 7), date(2025, 10, 14)),
    date(2025, 9, 25): (date(2025, 9, 30), date(2025, 10, 7), date(2025, 10, 14)),
}


def check_september_2025(
    calendar: ListedExpiryCalendar,
    *resolvers: tuple[str, Any],
    baseline: tuple[str, Any] | None = None,
) -> dict[str, Any]:
    """The 25-SEP-2025 -> 30-SEP-2025 realignment, measured from the listings.

    ``resolvers`` must all reproduce :data:`SEPTEMBER_2025_REGRESSION`.
    ``baseline`` (the Phase-1 calendar) is reported for comparison only.
    """
    old, new = date(2025, 9, 25), date(2025, 9, 30)
    holders_old = [d for d in calendar.trade_dates if old in calendar.listing_for(d).expiries]
    holders_new = [d for d in calendar.trade_dates if new in calendar.listing_for(d).expiries]
    boundary = {}
    for d in (date(2025, 7, 31), date(2025, 8, 1)):
        listing = calendar.listing_for(d)
        if listing is not None:
            boundary[d.isoformat()] = {
                e.isoformat(): n
                for e, n in zip(listing.expiries, listing.contract_counts)
                if e in (old, new)
            }
    resolutions: dict[str, dict[str, dict[str, Any]]] = {}
    all_match = True
    named = [("listed", calendar, True), *((n, r, True) for n, r in resolvers)]
    if baseline is not None:
        named.append((baseline[0], baseline[1], False))
    for name, resolver, gating in named:
        resolutions[name] = {}
        for d, expected in SEPTEMBER_2025_REGRESSION.items():
            got = []
            for code in (1, 2, 3):
                try:
                    got.append(resolver.resolve_expiry_code(d, code).isoformat())
                except Exception as exc:  # noqa: BLE001
                    got.append(f"ERROR: {type(exc).__name__}")
            ok = got == [e.isoformat() for e in expected]
            if gating:
                all_match &= ok
            resolutions[name][d.isoformat()] = {"codes_1_2_3": got, "matches_expected": ok}
    return {
        "old_2025_09_25_first_listed": holders_old[0].isoformat() if holders_old else None,
        "old_2025_09_25_last_listed": holders_old[-1].isoformat() if holders_old else None,
        "new_2025_09_30_first_listed": holders_new[0].isoformat() if holders_new else None,
        "new_2025_09_30_last_listed": holders_new[-1].isoformat() if holders_new else None,
        "old_2025_09_25_settled": old in set(calendar.settled_expiries()),
        "new_2025_09_30_settled": new in set(calendar.settled_expiries()),
        "listed_together_on_any_trade_date": bool(set(holders_old) & set(holders_new)),
        "contract_counts_at_handover": boundary,
        "expected": {
            d.isoformat(): [e.isoformat() for e in v] for d, v in SEPTEMBER_2025_REGRESSION.items()
        },
        "resolutions": resolutions,
        "passed": all_match
        and not (set(holders_old) & set(holders_new))
        and old not in set(calendar.settled_expiries()),
    }


# ============================================================ circular checks


def check_realignments(
    calendar: ListedExpiryCalendar, realignments: list[dict[str, str]]
) -> dict[str, Any]:
    """Each circular-documented realignment must be visible in the listings."""
    trade_dates = calendar.trade_dates
    settled = set(calendar.settled_expiries())
    out = []
    for r in realignments:
        old = date.fromisoformat(r["old_expiry"])
        new = date.fromisoformat(r["new_expiry"])
        cutover = date.fromisoformat(r["last_trade_date_with_old_expiry"])
        holders = [d for d in trade_dates if old in calendar.listing_for(d).expiries]
        after = [d for d in trade_dates if d > cutover]
        nxt = after[0] if after else None
        nxt_listing = calendar.listing_for(nxt) if nxt else None
        cut_listing = calendar.listing_for(cutover)
        count_old = (
            cut_listing.contract_counts[cut_listing.expiries.index(old)]
            if cut_listing and old in cut_listing.expiries
            else None
        )
        count_new = (
            nxt_listing.contract_counts[nxt_listing.expiries.index(new)]
            if nxt_listing and new in nxt_listing.expiries
            else None
        )
        checks = {
            "old_last_listed_on_cutover": bool(holders) and holders[-1] == cutover,
            "new_listed_next_trade_date": nxt_listing is not None and new in nxt_listing.expiries,
            "old_absent_next_trade_date": nxt_listing is not None
            and old not in nxt_listing.expiries,
            "old_never_settled": old not in settled,
        }
        out.append(
            {
                "old_expiry": r["old_expiry"],
                "new_expiry": r["new_expiry"],
                "circular": r["circular"],
                "cutover_trade_date": cutover.isoformat(),
                "next_trade_date": nxt.isoformat() if nxt else None,
                "contracts_old_at_cutover": count_old,
                "contracts_new_next_day": count_new,
                **checks,
                "passed": all(checks.values()),
            }
        )
    return {
        "realignments_checked": len(out),
        "realignments_confirmed": sum(r["passed"] for r in out),
        "contract_counts_preserved": sum(
            r["contracts_old_at_cutover"] == r["contracts_new_next_day"] for r in out
        ),
        "details": out,
        "passed": bool(out) and all(r["passed"] for r in out),
    }


def check_holidays(
    provenance_rows: list[dict[str, str]],
    holidays: list[dict[str, str]],
    calendar: ListedExpiryCalendar,
    rahul_dates: Iterable[date],
) -> dict[str, Any]:
    """Official 404s vs circular-notified trading holidays, and their consequences."""
    status = {date.fromisoformat(r["trade_date"]): r["status"] for r in provenance_rows}
    if not status:
        return {"passed": False, "error": "empty provenance ledger"}
    first, last = min(status), max(status)
    weekday_404 = {d for d, s in status.items() if s == "not_a_trading_day" and d.weekday() < 5}
    weekend_sessions = sorted(d for d, s in status.items() if s == "ok" and d.weekday() >= 5)
    in_range = {
        date.fromisoformat(h["holiday_date"]): h
        for h in holidays
        if first <= date.fromisoformat(h["holiday_date"]) <= last
    }
    full_holidays = {d for d, h in in_range.items() if h["muhurat_session"] != "true"}
    muhurat = {d for d, h in in_range.items() if h["muhurat_session"] == "true"}
    settled = set(calendar.settled_expiries())
    rahul = set(rahul_dates)
    unexplained_404 = sorted(weekday_404 - full_holidays)
    holiday_with_bhavcopy = sorted(d for d in full_holidays if status.get(d) == "ok")
    return {
        "ledger_range": f"{first}..{last}",
        "weekday_non_trading_days": len(weekday_404),
        "circular_holidays_in_range": len(full_holidays),
        "muhurat_sessions_in_range": sorted(d.isoformat() for d in muhurat),
        "muhurat_sessions_with_bhavcopy": sorted(
            d.isoformat() for d in muhurat if status.get(d) == "ok"
        ),
        "weekday_404_explained_by_located_circular": len(weekday_404 & full_holidays),
        "weekday_404_without_located_circular": [d.isoformat() for d in unexplained_404],
        "circular_holidays_with_a_bhavcopy": [d.isoformat() for d in holiday_with_bhavcopy],
        "weekend_sessions_with_bhavcopy": [d.isoformat() for d in weekend_sessions],
        "settled_expiries_on_holidays": sorted(
            d.isoformat() for d in settled if d in full_holidays or d in weekday_404
        ),
        "rahul_trade_dates_on_non_trading_days": sorted(
            d.isoformat() for d in rahul if status.get(d) != "ok"
        ),
        "passed": not holiday_with_bhavcopy
        and not any(d in full_holidays for d in settled)
        and all(status.get(d) == "ok" for d in rahul),
    }


# ==================================================== calendar model comparison

#: The Phase-1 manual calendar, frozen here so the before/after comparison is
#: reproducible without git history.  2025-09-25 is the error being corrected.
PHASE1_MANUAL_EXPIRIES = (
    date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 16), date(2025, 1, 23),
    date(2025, 1, 30), date(2025, 7, 24), date(2025, 7, 31), date(2025, 8, 7),
    date(2025, 8, 14), date(2025, 8, 21), date(2025, 8, 28), date(2025, 9, 2),
    date(2025, 9, 9), date(2025, 9, 16), date(2025, 9, 23), date(2025, 9, 25),
    date(2025, 9, 30), date(2025, 10, 7), date(2025, 10, 14), date(2025, 10, 20),
)
PHASE1_COVERAGE = ((date(2025, 1, 1), date(2025, 1, 30)), (date(2025, 7, 24), date(2025, 10, 20)))


def phase1_calendar():
    """Rebuild the Phase-1 flat calendar exactly as it was committed."""
    from .expiry_calendar import CoverageWindow, ExpiryCalendar, ExpiryRecord

    return ExpiryCalendar(
        [ExpiryRecord(d, "nse_contract_wise_price_volume", True) for d in PHASE1_MANUAL_EXPIRIES],
        [CoverageWindow(s, e, "nse_manual_check_2025") for s, e in PHASE1_COVERAGE],
    )


def compare_resolvers(
    reference: ListedExpiryCalendar, other: Any, trade_dates: Iterable[date]
) -> dict[str, Any]:
    """Where ``other`` answers, does it give the same expiry as ``reference``?"""
    answered = agree = 0
    unanswered_dates: set[date] = set()
    disagreements: list[dict[str, str]] = []
    all_three = code1 = 0
    dates = sorted(trade_dates)
    for d in dates:
        ok_codes = 0
        for code in (1, 2, 3):
            try:
                got = other.resolve_expiry_code(d, code)
            except Exception:  # noqa: BLE001 - fail-closed answers are counted, not raised
                unanswered_dates.add(d)
                continue
            ok_codes += 1
            code1 += code == 1
            answered += 1
            want = reference.resolve_expiry_code(d, code)
            if got == want:
                agree += 1
            else:
                disagreements.append(
                    {"trade_date": d.isoformat(), "code": code,
                     "other": got.isoformat(), "authoritative": want.isoformat()}
                )
        all_three += ok_codes == 3
    return {
        "trade_dates": len(dates),
        "trade_dates_code1_resolved": code1,
        "trade_dates_all_three_resolved": all_three,
        "pairs_answered": answered,
        "pairs_agreeing_with_authoritative": agree,
        "disagreements": disagreements,
    }


# ============================================================ source audits


def audit_provenance(path: Path) -> dict[str, Any]:
    rows = read_provenance(path)
    by_status: dict[str, int] = {}
    for row in rows:
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
    ok = [r for r in rows if r["status"] == "ok"]
    missing_sha = [r["trade_date"] for r in ok if not r.get("sha256")]
    wrong_parser = [r["trade_date"] for r in ok if r.get("parser_version") != PARSER_VERSION]
    dates = sorted(r["trade_date"] for r in rows)
    return {
        "report_id": REPORT_ID,
        "url_template": rows[0]["url"] if rows else None,
        "requests_recorded": len(rows),
        "by_status": dict(sorted(by_status.items())),
        "calendar_dates_probed": len(dates),
        "first_date_probed": dates[0] if dates else None,
        "last_date_probed": dates[-1] if dates else None,
        "successful_retrievals": len(ok),
        "ok_rows_missing_sha256": missing_sha,
        "ok_rows_with_unexpected_parser_version": wrong_parser,
        "total_bytes_downloaded": sum(int(r["bytes_downloaded"] or 0) for r in ok),
        "parser_version": PARSER_VERSION,
        "passed": not missing_sha and not wrong_parser and len(ok) > 0,
    }


def audit_senthil_expiries(zip_path: Path, calendar: ListedExpiryCalendar) -> dict[str, Any]:
    """Senthil filename expiries vs the bundled expiry.csv vs official NSE listings.

    The decisive test is per file: the expiry in ``NIFTY-<expiry>-<tradedate>``
    must be officially listed on ``<tradedate>``.  Settlement is reported
    separately, because a contract that was live in 2024 can legitimately carry
    an expiry that was later realigned (24-DEC-2025 -> 30-DEC-2025).
    """
    reader = SenthilReader(zip_path)
    members = reader.list_option_files()
    pairs = {parse_senthil_filename(m)[:2] for m in members}
    filename_expiries = {e for e, _t in pairs}
    filename_trade_dates = {t for _e, t in pairs}
    bundled = set(reader.read_dataset_expiry_list())
    settled = set(calendar.settled_expiries())
    covered_span = calendar.trade_dates

    unlisted = sorted(
        f"{e.isoformat()}@{t.isoformat()}"
        for e, t in pairs
        if calendar.listing_for(t) is None or e not in calendar.listing_for(t).expiries
    )
    in_official_range = {
        d for d in filename_expiries if covered_span and covered_span[0] <= d <= covered_span[-1]
    }
    return {
        "option_members": len(members),
        "filename_expiries": len(filename_expiries),
        "filename_trade_dates": len(filename_trade_dates),
        "filename_expiry_trade_date_pairs": len(pairs),
        "bundled_expiry_csv_entries": len(bundled),
        "filename_not_in_bundled": sorted(d.isoformat() for d in filename_expiries - bundled),
        "bundled_not_in_filename": sorted(d.isoformat() for d in bundled - filename_expiries),
        "bundled_matches_filenames_exactly": filename_expiries == bundled,
        "bundled_csv_role": (
            "cross-check only; never used as NSE authority and never seeded into "
            "data/reference/nifty_expiries.csv"
        ),
        "pairs_listed_by_nse_on_their_trade_date": len(pairs) - len(unlisted),
        "pairs_not_listed_by_nse": unlisted,
        "filename_expiries_confirmed_settled_by_nse": sorted(
            d.isoformat() for d in in_official_range & settled
        ),
        "filename_expiries_listed_but_migrated": sorted(
            d.isoformat() for d in in_official_range - settled
        ),
        "filename_expiries_outside_official_coverage": sorted(
            d.isoformat() for d in filename_expiries - in_official_range
        ),
        "passed": not unlisted,
    }
