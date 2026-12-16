"""Consolidate the official NSE listings into the committed reference calendar.

Run (after ``python -m data.nse_acquire``)::

    PYTHONPATH=src python -m data.build_calendar

Inputs
------
``data/reference/nse_udiff_cache/nifty_expiry_listing_*.csv``
    Distilled per-trade-date NIFTY index-option expiry listings.
``data/reference/nse_udiff_provenance.csv``
    The retrieval ledger; every listing must have an ``ok`` row here or the
    build refuses to use it.

Outputs (all committed)
-----------------------
``data/reference/nse_expiry_listings.csv``
    trade_date, rank, expiry_date, contract_count -- the authoritative
    per-trade-date evidence that :class:`ListedExpiryCalendar` serves.
``data/reference/nifty_expiries.csv``
    The flat expiry calendar required by the project spec: expiry_date, source,
    verified, evidence.  ``verified`` is true only for expiries NSE actually
    **settled** (the date appears in its own trading day's listing).  Contracts
    that were listed and then migrated away -- 25-SEP-2025 is the real example
    -- are carried with ``verified=false`` and an evidence string saying so.
``data/reference/nifty_expiry_coverage.csv``
    Machine-derived, no longer operator-asserted: one window per contiguous run
    of official trade-date coverage.
``data/reference/rahul_trade_dates.csv``
    The 387 IST trade dates measured from the Rahul archive, with the expiry
    codes each one uses.

Nothing here derives a date from a weekday, a holiday guess, a third-party
calendar, or the datasets' own bundled expiry lists.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

from .expiry_calendar import ListedExpiryCalendar, TradeDateListing
from .nse_udiff import PARSER_VERSION, REPORT_ID, read_listing_cache, read_provenance
from .rahul_reader import scan_trade_date_codes

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data/reference/nse_udiff_cache"
PROVENANCE_CSV = REPO_ROOT / "data/reference/nse_udiff_provenance.csv"
LISTINGS_CSV = REPO_ROOT / "data/reference/nse_expiry_listings.csv"
EXPIRIES_CSV = REPO_ROOT / "data/reference/nifty_expiries.csv"
COVERAGE_CSV = REPO_ROOT / "data/reference/nifty_expiry_coverage.csv"
RAHUL_TRADE_DATES_CSV = REPO_ROOT / "data/reference/rahul_trade_dates.csv"
RAHUL_ZIP = REPO_ROOT / "data/raw/rahul/nifty-options-weekly-1min-2025-01-01-to-2026-07-25.zip"
#: Hand-transcribed from official NSE circulars (URL + SHA256 per row).  Used
#: only to annotate and cross-check; never to create or move an expiry.
REALIGNMENTS_CSV = REPO_ROOT / "data/reference/nse_expiry_realignments.csv"

EXPIRY_STATUS_SETTLED = "settled"
EXPIRY_STATUS_MIGRATED = "listed_then_migrated"
EXPIRY_STATUS_LISTED_ONLY = "listed_beyond_coverage"


def load_cached_listings(
    cache_dir: Path = CACHE_DIR, provenance_csv: Path = PROVENANCE_CSV
) -> list[TradeDateListing]:
    """Read every distilled listing whose retrieval is recorded as ``ok``."""
    ledger = {row["trade_date"]: row for row in read_provenance(provenance_csv)}
    listings: list[TradeDateListing] = []
    for path in sorted(cache_dir.glob("nifty_expiry_listing_*.csv")):
        raw = read_listing_cache(path)
        record = ledger.get(raw.trade_date.isoformat())
        if record is None or record.get("status") != "ok":
            raise ValueError(
                f"{path}: no successful retrieval recorded in {provenance_csv.name}; "
                "refusing to use a listing without provenance"
            )
        if record.get("parser_version") != PARSER_VERSION:
            raise ValueError(
                f"{path}: parsed by {record.get('parser_version')!r} but this build expects "
                f"{PARSER_VERSION!r}; re-run data.nse_acquire --refresh"
            )
        listings.append(
            TradeDateListing(
                trade_date=raw.trade_date,
                expiries=raw.expiries,
                contract_counts=raw.contract_counts,
            )
        )
    return listings


def write_listings_csv(path: Path, listings: Iterable[TradeDateListing]) -> int:
    rows = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("trade_date", "rank", "expiry_date", "contract_count"))
        for listing in sorted(listings, key=lambda l: l.trade_date):
            counts = listing.contract_counts or (0,) * len(listing.expiries)
            for rank, (expiry, count) in enumerate(zip(listing.expiries, counts), start=1):
                writer.writerow([listing.trade_date.isoformat(), rank, expiry.isoformat(), count])
                rows += 1
    tmp.replace(path)
    return rows


def read_realignments(path: Path = REALIGNMENTS_CSV) -> list[dict[str, str]]:
    """Circular-documented expiry realignments (old -> new), if the file exists."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_expiry_records(
    calendar: ListedExpiryCalendar,
    ledger: dict[str, dict[str, str]],
    realignments: list[dict[str, str]] | None = None,
) -> list[dict[str, object]]:
    """One row per distinct expiry date ever officially listed, with evidence.

    ``first_listed_on`` / ``last_listed_on`` preserve the historical window in
    which a contract with that expiry existed, so a migrated contract (e.g.
    25-SEP-2025, listed until 2025-07-31) keeps its effective dates even though
    it never settled.
    """
    first_seen: dict[date, date] = {}
    last_seen: dict[date, date] = {}
    for trade_date in calendar.trade_dates:
        listing = calendar.listing_for(trade_date)
        assert listing is not None
        for expiry in listing.expiries:
            first_seen.setdefault(expiry, trade_date)
            last_seen[expiry] = trade_date

    settled = set(calendar.settled_expiries())
    covered = set(calendar.trade_dates)
    last_covered = max(covered) if covered else None
    by_old = {r["old_expiry"]: r for r in realignments or ()}
    by_new = {r["new_expiry"]: r for r in realignments or ()}

    records: list[dict[str, object]] = []
    for expiry in sorted(first_seen):
        listing = calendar.listing_for(expiry)
        notes = ""
        if expiry.isoformat() in by_old:
            r = by_old[expiry.isoformat()]
            notes = f"realigned to {r['new_expiry']} by {r['circular']} ({r['circular_date']})"
        elif expiry.isoformat() in by_new:
            r = by_new[expiry.isoformat()]
            notes = f"replaces {r['old_expiry']} per {r['circular']} ({r['circular_date']})"
        if expiry in settled:
            status = EXPIRY_STATUS_SETTLED
            verified = True
            rank = listing.expiries.index(expiry) + 1 if listing else 1
            count = listing.contract_counts[rank - 1] if listing and listing.contract_counts else 0
            evidence = (
                f"{REPORT_ID} for {expiry.isoformat()} lists XpryDt={expiry.isoformat()} "
                f"as rank {rank} with {count} NIFTY index-option contracts"
            )
        elif (
            last_covered is not None
            and expiry > last_covered
            and last_seen[expiry] == last_covered
        ):
            status = EXPIRY_STATUS_LISTED_ONLY
            verified = False
            evidence = (
                f"still listed on the last acquired trade date {last_covered.isoformat()}; "
                "the expiry lies beyond acquired coverage, so settlement is not observed"
            )
        elif last_covered is not None and expiry > last_covered:
            # Withdrawn while still in the future: absent from every official
            # listing after ``last_seen`` although coverage continues.
            status = EXPIRY_STATUS_MIGRATED
            verified = False
            evidence = (
                f"listed {first_seen[expiry].isoformat()}..{last_seen[expiry].isoformat()}, then "
                f"absent from every official {REPORT_ID} listing through "
                f"{last_covered.isoformat()}: the contract was migrated before its date"
            )
        else:
            status = EXPIRY_STATUS_MIGRATED
            verified = False
            own_day = (
                f"the {REPORT_ID} for {expiry.isoformat()} contains no NIFTY index option with "
                f"XpryDt={expiry.isoformat()}"
                if listing is not None
                else f"NSE published no {REPORT_ID} for {expiry.isoformat()} (not a trading day)"
            )
            evidence = (
                f"listed {first_seen[expiry].isoformat()}..{last_seen[expiry].isoformat()} but "
                f"{own_day}: the contract was migrated and this date never became an expiry"
            )
        record = ledger.get(expiry.isoformat(), {})
        records.append(
            {
                "expiry_date": expiry.isoformat(),
                "source": ListedExpiryCalendar.source,
                "verified": "true" if verified else "false",
                "evidence": evidence,
                "status": status,
                "first_listed_on": first_seen[expiry].isoformat(),
                "last_listed_on": last_seen[expiry].isoformat(),
                "evidence_url": record.get("url", ""),
                "evidence_sha256": record.get("sha256", ""),
                "evidence_retrieved_at_utc": record.get("retrieved_at_utc", ""),
                "parser_version": PARSER_VERSION,
                "notes": notes,
            }
        )
    return records


EXPIRY_CSV_COLUMNS = (
    "expiry_date",
    "source",
    "verified",
    "evidence",
    "status",
    "first_listed_on",
    "last_listed_on",
    "evidence_url",
    "evidence_sha256",
    "evidence_retrieved_at_utc",
    "parser_version",
    "notes",
)


def write_expiries_csv(path: Path, records: list[dict[str, object]]) -> int:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPIRY_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)
    return len(records)


def contiguous_coverage_windows(
    calendar: ListedExpiryCalendar, cache_dir: Path | None = None
) -> list[tuple[date, date, int]]:
    """Maximal runs of official trade-date coverage.

    A run breaks only where a calendar date between two covered trade dates has
    neither an official listing nor a recorded "NSE published no bhavcopy"
    answer.  Weekends and holidays therefore do not split a window: they are
    covered by an explicit official 404, not by an assumption.
    """
    cache_dir = cache_dir or CACHE_DIR
    dates = list(calendar.trade_dates)
    if not dates:
        return []
    windows: list[tuple[date, date, int]] = []
    start = previous = dates[0]
    count = 1
    for current in dates[1:]:
        gap_ok = _gap_is_explained(previous, current, cache_dir)
        if gap_ok:
            previous = current
            count += 1
            continue
        windows.append((start, previous, count))
        start = previous = current
        count = 1
    windows.append((start, previous, count))
    return windows


def _gap_is_explained(previous: date, current: date, cache_dir: Path) -> bool:
    from .nse_udiff import absent_marker_for, cache_path_for

    day = previous + timedelta(days=1)
    while day < current:
        if not absent_marker_for(cache_dir, day).exists() and not cache_path_for(
            cache_dir, day
        ).exists():
            return False
        day += timedelta(days=1)
    return True


def write_coverage_csv(
    path: Path, calendar: ListedExpiryCalendar, cache_dir: Path | None = None
) -> int:
    windows = contiguous_coverage_windows(calendar, cache_dir)
    settled = calendar.settled_expiries()
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("start_date", "end_date", "basis", "notes"))
        for start, end, count in windows:
            inside = [d for d in settled if start <= d <= end]
            writer.writerow(
                [
                    start.isoformat(),
                    end.isoformat(),
                    ListedExpiryCalendar.source,
                    (
                        f"Machine-derived, not operator-asserted: {count} consecutive official "
                        f"{REPORT_ID} trade-date listings with every intervening calendar date "
                        f"explained by an official 404. {len(inside)} settled NIFTY expiries "
                        "fall inside this window."
                    ),
                ]
            )
    tmp.replace(path)
    return len(windows)


def write_rahul_trade_dates_csv(path: Path, codes: dict[date, set[int]]) -> int:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("trade_date", "expiry_codes"))
        for trade_date in sorted(codes):
            writer.writerow([trade_date.isoformat(), " ".join(str(c) for c in sorted(codes[trade_date]))])
    tmp.replace(path)
    return len(codes)


def read_rahul_trade_dates_csv(path: Path = RAHUL_TRADE_DATES_CSV) -> dict[date, set[int]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            date.fromisoformat(row["trade_date"]): {int(c) for c in row["expiry_codes"].split()}
            for row in csv.DictReader(handle)
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rescan-rahul",
        action="store_true",
        help="re-measure the Rahul trade dates from the archive (~20 s)",
    )
    args = parser.parse_args(argv)

    print("[1/5] loading distilled official listings...", flush=True)
    listings = load_cached_listings()
    calendar = ListedExpiryCalendar(listings)
    print(f"      {len(listings)} official trade-date listings", flush=True)

    print("[2/5] writing data/reference/nse_expiry_listings.csv ...", flush=True)
    rows = write_listings_csv(LISTINGS_CSV, listings)
    print(f"      {rows} listing rows", flush=True)

    print("[3/5] writing data/reference/nifty_expiries.csv ...", flush=True)
    ledger = {row["trade_date"]: row for row in read_provenance(PROVENANCE_CSV)}
    records = build_expiry_records(calendar, ledger, read_realignments())
    written = write_expiries_csv(EXPIRIES_CSV, records)
    settled = sum(1 for r in records if r["status"] == EXPIRY_STATUS_SETTLED)
    migrated = sum(1 for r in records if r["status"] == EXPIRY_STATUS_MIGRATED)
    print(
        f"      {written} expiry rows ({settled} settled, {migrated} listed-then-migrated)",
        flush=True,
    )

    print("[4/5] writing data/reference/nifty_expiry_coverage.csv ...", flush=True)
    windows = write_coverage_csv(COVERAGE_CSV, calendar)
    print(f"      {windows} machine-derived coverage window(s)", flush=True)

    print("[5/5] Rahul trade dates ...", flush=True)
    if args.rescan_rahul or not RAHUL_TRADE_DATES_CSV.exists():
        codes = scan_trade_date_codes(RAHUL_ZIP)
        write_rahul_trade_dates_csv(RAHUL_TRADE_DATES_CSV, codes)
        print(f"      measured {len(codes)} trade dates from the archive", flush=True)
    else:
        codes = read_rahul_trade_dates_csv()
        print(f"      reusing {len(codes)} trade dates (pass --rescan-rahul to re-measure)")

    missing = [d for d in codes if not calendar.covers(d)]
    if missing:
        print(f"BLOCKER: {len(missing)} Rahul trade dates have no official listing: {missing[:5]}")
        return 1
    unresolved = [
        (d, c) for d, cs in codes.items() for c in sorted(cs) if not calendar.can_resolve(d, c)
    ]
    if unresolved:
        print(f"BLOCKER: {len(unresolved)} (trade_date, code) pairs unresolvable: {unresolved[:5]}")
        return 1
    print(f"OK: all {len(codes)} Rahul trade dates resolve every expiry code they use.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
