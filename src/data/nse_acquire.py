"""Acquire official NSE F&O UDiFF bhavcopies and distil the NIFTY expiry listings.

Run::

    PYTHONPATH=src python -m data.nse_acquire --from 2025-01-01 --to 2026-08-21

Every *calendar* date in the range is requested.  Weekends and holidays are not
skipped by weekday arithmetic: NSE answering 404 is what establishes that a date
was not a trading day, and that answer is recorded in the provenance ledger like
any other.  Nothing about the trading calendar is assumed.

Outputs
-------
``data/reference/nse_udiff_cache/nifty_expiry_listing_YYYYMMDD.csv``
    Distilled per-trade-date NIFTY index-option expiry listing (a few hundred
    bytes each).  Git-ignored; regenerable from the URLs in the ledger.
``data/reference/nse_udiff_cache/no_bhavcopy_YYYYMMDD.txt``
    Marker for a date NSE has no F&O bhavcopy for.
``data/reference/nse_udiff_provenance.csv``
    One row per request: URL, report id, HTTP status, retrieval time, byte
    count, SHA256 of the retrieved archive, member name, parser version and
    outcome.  Committed.

The ~1.1 MB archives themselves are discarded after parsing unless
``--keep-raw`` is given, so the official reference footprint stays in the low
megabytes and never mingles with the Kaggle archives under ``data/raw/``.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

from .nse_udiff import (
    PARSER_VERSION,
    REPORT_ID,
    NseSourceError,
    Provenance,
    bhavcopy_url,
    absent_marker_for,
    cache_path_for,
    download_bhavcopy,
    parse_expiry_listing,
    read_listing_cache,
    read_provenance,
    write_listing_cache,
    write_provenance,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data/reference/nse_udiff_cache"
RAW_DIR = CACHE_DIR / "raw"
PROVENANCE_CSV = REPO_ROOT / "data/reference/nse_udiff_provenance.csv"


def daterange(start: date, end: date):
    day = start
    while day <= end:
        yield day
        day += timedelta(days=1)


def acquire(
    start: date,
    end: date,
    *,
    cache_dir: Path = CACHE_DIR,
    provenance_csv: Path = PROVENANCE_CSV,
    delay: float = 0.25,
    keep_raw: bool = False,
    refresh: bool = False,
    progress_every: int = 25,
    import_dir: Path | None = None,
) -> dict[str, int]:
    """Download (or, with ``import_dir``, locally import) and distil each date.

    ``import_dir`` supports reproducible offline rebuilds: an official archive
    saved under its NSE file name is used in place of a download and gets the
    same parsing, caching and provenance (SHA256 of the exact local bytes, plus
    ``detail="imported from local file"``).  A date with no local file is
    recorded as ``http_error`` -- never as a non-trading day -- so a missing
    file can never masquerade as a holiday.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    existing = {row["trade_date"]: row for row in read_provenance(provenance_csv)}
    records: list[Provenance] = []
    counts = {"ok": 0, "not_a_trading_day": 0, "cached": 0, "http_error": 0, "parse_error": 0}

    days = list(daterange(start, end))
    for index, day in enumerate(days, start=1):
        listing_path = cache_path_for(cache_dir, day)
        absent_path = absent_marker_for(cache_dir, day)
        prior = existing.get(day.isoformat())

        if not refresh and (listing_path.exists() or absent_path.exists()) and prior is not None:
            counts["cached"] += 1
            records.append(_provenance_from_row(prior))
            continue

        if import_dir is None:
            payload, provenance = download_bhavcopy(day)
        else:
            payload, provenance = import_bhavcopy(day, import_dir)

        if provenance.status == "not_a_trading_day":
            absent_path.write_text(
                f"{provenance.url}\nHTTP 404 at {provenance.retrieved_at_utc}\n", encoding="utf-8"
            )
            if listing_path.exists():
                listing_path.unlink()
            counts["not_a_trading_day"] += 1
            records.append(provenance)
        elif payload is None:
            counts["http_error"] += 1
            records.append(provenance)
        else:
            try:
                listing, member, rows = parse_expiry_listing(payload, day)
            except NseSourceError as exc:
                counts["parse_error"] += 1
                records.append(
                    Provenance(
                        trade_date=provenance.trade_date,
                        url=provenance.url,
                        report_id=provenance.report_id,
                        http_status=provenance.http_status,
                        retrieved_at_utc=provenance.retrieved_at_utc,
                        bytes_downloaded=provenance.bytes_downloaded,
                        sha256=provenance.sha256,
                        member_name=None,
                        parser_version=provenance.parser_version,
                        status="parse_error",
                        detail=str(exc),
                    )
                )
            else:
                write_listing_cache(listing_path, listing)
                if absent_path.exists():
                    absent_path.unlink()
                if keep_raw:
                    RAW_DIR.mkdir(parents=True, exist_ok=True)
                    (RAW_DIR / f"BhavCopy_NSE_FO_{day:%Y%m%d}.csv.zip").write_bytes(payload)
                counts["ok"] += 1
                records.append(
                    Provenance(
                        trade_date=provenance.trade_date,
                        url=provenance.url,
                        report_id=provenance.report_id,
                        http_status=provenance.http_status,
                        retrieved_at_utc=provenance.retrieved_at_utc,
                        bytes_downloaded=provenance.bytes_downloaded,
                        sha256=provenance.sha256,
                        member_name=member,
                        parser_version=provenance.parser_version,
                        status="ok",
                        nifty_index_option_rows=rows,
                        distinct_expiries=len(listing.expiries),
                        detail=provenance.detail,
                    )
                )
            if import_dir is None:
                time.sleep(delay)

        if index % progress_every == 0 or index == len(days):
            print(
                f"  [{index}/{len(days)}] {day}  ok={counts['ok']} "
                f"holiday/weekend={counts['not_a_trading_day']} cached={counts['cached']} "
                f"errors={counts['http_error'] + counts['parse_error']}",
                flush=True,
            )

    # Merge with any provenance outside the requested range so the ledger only grows.
    merged = {r.trade_date.isoformat(): r for r in records}
    for iso, row in existing.items():
        merged.setdefault(iso, _provenance_from_row(row))
    write_provenance(provenance_csv, merged.values())
    return counts


def _provenance_from_row(row: dict[str, str]) -> Provenance:
    def _int(value: str) -> int | None:
        text = (value or "").strip()
        return int(text) if text else None

    return Provenance(
        trade_date=date.fromisoformat(row["trade_date"]),
        url=row["url"],
        report_id=row.get("report_id", ""),
        http_status=_int(row.get("http_status", "")),
        retrieved_at_utc=row.get("retrieved_at_utc", ""),
        bytes_downloaded=_int(row.get("bytes_downloaded", "")),
        sha256=(row.get("sha256") or "") or None,
        member_name=(row.get("member_name") or "") or None,
        parser_version=row.get("parser_version", ""),
        status=row.get("status", ""),
        nifty_index_option_rows=_int(row.get("nifty_index_option_rows", "")),
        distinct_expiries=_int(row.get("distinct_expiries", "")),
        detail=row.get("detail", ""),
    )


def import_bhavcopy(trade_date: date, import_dir: Path) -> tuple[bytes | None, Provenance]:
    """Read an official archive saved locally under its NSE file name."""
    import hashlib
    from datetime import datetime, timezone

    url = bhavcopy_url(trade_date)
    path = import_dir / url.rsplit("/", 1)[-1]
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    if not path.exists():
        return None, Provenance(
            trade_date, url, REPORT_ID, None, now, None, None, None, PARSER_VERSION,
            "http_error", detail=f"local import: {path.name} not found in {import_dir}",
        )
    payload = path.read_bytes()
    return payload, Provenance(
        trade_date, url, REPORT_ID, None, now, len(payload),
        hashlib.sha256(payload).hexdigest(), None, PARSER_VERSION, "ok",
        detail=f"imported from local file {path.name}",
    )


VERIFICATION_CSV = REPO_ROOT / "data/reference/nse_udiff_verification.csv"
VERIFICATION_COLUMNS = (
    "trade_date",
    "ledger_status",
    "recheck_status",
    "ledger_sha256",
    "recheck_sha256",
    "sha256_match",
    "listing_match",
    "verified_at_utc",
    "outcome",
)


def verify(
    start: date,
    end: date,
    *,
    cache_dir: Path = CACHE_DIR,
    provenance_csv: Path = PROVENANCE_CSV,
    out_csv: Path = VERIFICATION_CSV,
    delay: float = 0.25,
    progress_every: int = 50,
) -> dict[str, int]:
    """Independently re-retrieve every ledger date and compare it with the cache.

    A date passes only if NSE gives the same answer again: the same 404 for a
    non-trading day, or byte-identical archive bytes (SHA256) *and* a re-parsed
    listing equal to the cached one for a trading day.  Nothing is rewritten in
    the cache or the provenance ledger; the outcome goes to ``out_csv``.
    """
    import csv
    from datetime import datetime, timezone

    ledger = {row["trade_date"]: row for row in read_provenance(provenance_csv)}
    counts = {"pass": 0, "fail": 0, "not_in_ledger": 0}
    out_rows: list[dict[str, object]] = []
    days = list(daterange(start, end))
    for index, day in enumerate(days, start=1):
        prior = ledger.get(day.isoformat())
        if prior is None:
            counts["not_in_ledger"] += 1
            continue
        payload, provenance = download_bhavcopy(day)
        sha_match: bool | None = None
        listing_match: bool | None = None
        if prior["status"] == "not_a_trading_day":
            ok = provenance.status == "not_a_trading_day" and not cache_path_for(cache_dir, day).exists()
        elif prior["status"] == "ok" and payload is not None:
            sha_match = provenance.sha256 == prior["sha256"]
            try:
                fresh, _member, _rows = parse_expiry_listing(payload, day)
                cached = read_listing_cache(cache_path_for(cache_dir, day))
                listing_match = (fresh.expiries, fresh.contract_counts) == (
                    cached.expiries,
                    cached.contract_counts,
                )
            except (NseSourceError, OSError):
                listing_match = False
            ok = bool(sha_match and listing_match)
        else:
            ok = False
        counts["pass" if ok else "fail"] += 1
        out_rows.append(
            {
                "trade_date": day.isoformat(),
                "ledger_status": prior["status"],
                "recheck_status": provenance.status,
                "ledger_sha256": prior.get("sha256", ""),
                "recheck_sha256": provenance.sha256 or "",
                "sha256_match": "" if sha_match is None else str(sha_match).lower(),
                "listing_match": "" if listing_match is None else str(listing_match).lower(),
                "verified_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "outcome": "pass" if ok else "fail",
            }
        )
        time.sleep(delay)
        if index % progress_every == 0 or index == len(days):
            print(f"  [{index}/{len(days)}] {day}  {counts}", flush=True)

    tmp = out_csv.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=VERIFICATION_COLUMNS)
        writer.writeheader()
        writer.writerows(out_rows)
    tmp.replace(out_csv)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="start", required=True, help="first calendar date (ISO)")
    parser.add_argument("--to", dest="end", required=True, help="last calendar date (ISO)")
    parser.add_argument("--delay", type=float, default=0.25, help="seconds between requests")
    parser.add_argument("--keep-raw", action="store_true", help="also keep the ~1.1 MB archives")
    parser.add_argument("--refresh", action="store_true", help="re-fetch dates already cached")
    parser.add_argument(
        "--import-dir",
        type=Path,
        help="offline: read official BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip files from "
        "this directory instead of downloading (non-trading days must still come from NSE)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="re-retrieve every ledger date and compare SHA256 + listing (writes "
        "data/reference/nse_udiff_verification.csv; changes nothing else)",
    )
    args = parser.parse_args(argv)

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    if args.verify:
        print(f"re-verifying official NSE F&O UDiFF bhavcopies {start} .. {end}", flush=True)
        counts = verify(start, end, delay=args.delay)
        print(f"done: {counts}")
        return 0 if counts["fail"] == 0 else 1
    print(f"acquiring official NSE F&O UDiFF bhavcopies {start} .. {end}", flush=True)
    counts = acquire(
        start, end, delay=args.delay, keep_raw=args.keep_raw, refresh=args.refresh,
        import_dir=args.import_dir,
    )
    print(f"done: {counts}")
    if counts["http_error"] or counts["parse_error"]:
        print("FAILED: some official retrievals did not succeed; not safe to build a calendar")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
