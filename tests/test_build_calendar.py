"""Consolidating official listings into the committed reference calendar."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pytest

from data.build_calendar import (
    EXPIRY_STATUS_LISTED_ONLY,
    EXPIRY_STATUS_MIGRATED,
    EXPIRY_STATUS_SETTLED,
    build_expiry_records,
    contiguous_coverage_windows,
    load_cached_listings,
    read_rahul_trade_dates_csv,
    write_coverage_csv,
    write_expiries_csv,
    write_listings_csv,
    write_rahul_trade_dates_csv,
)
from data.expiry_calendar import ExpiryCalendar, ListedExpiryCalendar, TradeDateListing
from data.nse_udiff import (
    PARSER_VERSION,
    ExpiryListing,
    Provenance,
    absent_marker_for,
    cache_path_for,
    write_listing_cache,
    write_provenance,
)


def _seed(cache_dir: Path, provenance_csv: Path, listings: dict[str, list[str]],
          absent: list[str] = ()) -> None:
    records = []
    for trade_date, expiries in listings.items():
        day = date.fromisoformat(trade_date)
        listing = ExpiryListing(
            day,
            tuple(date.fromisoformat(e) for e in expiries),
            tuple(10 for _ in expiries),
        )
        write_listing_cache(cache_path_for(cache_dir, day), listing)
        records.append(
            Provenance(day, f"url/{trade_date}", "NSE", 200, "t", 100, "sha", "m",
                       PARSER_VERSION, "ok", 10, len(expiries))
        )
    for iso in absent:
        day = date.fromisoformat(iso)
        absent_marker_for(cache_dir, day).write_text("404\n", encoding="utf-8")
        records.append(
            Provenance(day, f"url/{iso}", "NSE", 404, "t", None, None, None,
                       PARSER_VERSION, "not_a_trading_day")
        )
    write_provenance(provenance_csv, records)


# ------------------------------------------------------- provenance gating


def test_a_listing_without_provenance_is_refused(tmp_path: Path):
    cache = tmp_path / "cache"
    prov = tmp_path / "prov.csv"
    _seed(cache, prov, {"2025-09-23": ["2025-09-23", "2025-09-30"]})
    # An extra cached listing that the ledger knows nothing about.
    write_listing_cache(
        cache_path_for(cache, date(2025, 9, 24)),
        ExpiryListing(date(2025, 9, 24), (date(2025, 9, 30),), (10,)),
    )
    with pytest.raises(ValueError, match="no successful retrieval recorded"):
        load_cached_listings(cache, prov)


def test_a_listing_parsed_by_another_parser_version_is_refused(tmp_path: Path):
    cache = tmp_path / "cache"
    prov = tmp_path / "prov.csv"
    _seed(cache, prov, {"2025-09-23": ["2025-09-23"]})
    rows = list(csv.DictReader(prov.open(encoding="utf-8")))
    rows[0]["parser_version"] = "something-else"
    with prov.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="re-run data.nse_acquire"):
        load_cached_listings(cache, prov)


def test_provenance_backed_listings_load(tmp_path: Path):
    cache = tmp_path / "cache"
    prov = tmp_path / "prov.csv"
    _seed(cache, prov, {"2025-09-23": ["2025-09-23", "2025-09-30"],
                        "2025-09-24": ["2025-09-30", "2025-10-07"]})
    listings = load_cached_listings(cache, prov)
    assert [l.trade_date for l in listings] == [date(2025, 9, 23), date(2025, 9, 24)]


# ------------------------------------------------------------- expiry rows


def _calendar() -> ListedExpiryCalendar:
    return ListedExpiryCalendar(
        [
            TradeDateListing(date(2025, 9, 23),
                             (date(2025, 9, 23), date(2025, 9, 30), date(2025, 10, 7)), (1, 2, 3)),
            TradeDateListing(date(2025, 9, 24),
                             (date(2025, 9, 30), date(2025, 10, 7)), (2, 3)),
            TradeDateListing(date(2025, 9, 25),
                             (date(2025, 9, 30), date(2025, 10, 7)), (2, 3)),
            TradeDateListing(date(2025, 9, 30),
                             (date(2025, 9, 30), date(2025, 10, 7)), (2, 3)),
        ]
    )


def test_settled_expiries_are_verified_true():
    records = {r["expiry_date"]: r for r in build_expiry_records(_calendar(), {})}
    assert records["2025-09-23"]["verified"] == "true"
    assert records["2025-09-23"]["status"] == EXPIRY_STATUS_SETTLED
    assert "lists XpryDt=2025-09-23" in records["2025-09-23"]["evidence"]


def test_a_date_listed_but_never_settled_is_verified_false():
    """This is the 25-SEP-2025 shape: a trading day whose own listing omits it."""
    records = {r["expiry_date"]: r for r in build_expiry_records(_calendar(), {})}
    assert "2025-09-25" not in records  # never listed as an expiry at all


def test_a_migrated_expiry_is_carried_with_evidence():
    calendar = ListedExpiryCalendar(
        [
            TradeDateListing(date(2025, 6, 30),
                             (date(2025, 7, 3), date(2025, 9, 25)), (1, 2)),
            TradeDateListing(date(2025, 7, 3), (date(2025, 7, 3), date(2025, 9, 30)), (1, 2)),
            TradeDateListing(date(2025, 9, 25), (date(2025, 9, 30),), (2,)),
            TradeDateListing(date(2025, 9, 30), (date(2025, 9, 30),), (2,)),
        ]
    )
    records = {r["expiry_date"]: r for r in build_expiry_records(calendar, {})}
    phantom = records["2025-09-25"]
    assert phantom["verified"] == "false"
    assert phantom["status"] == EXPIRY_STATUS_MIGRATED
    assert "never became an expiry" in phantom["evidence"]
    assert records["2025-09-30"]["verified"] == "true"


def test_future_expiries_beyond_coverage_are_listed_only():
    calendar = ListedExpiryCalendar(
        [TradeDateListing(date(2025, 9, 23), (date(2025, 9, 23), date(2026, 6, 25)), (1, 2))]
    )
    records = {r["expiry_date"]: r for r in build_expiry_records(calendar, {})}
    assert records["2026-06-25"]["status"] == EXPIRY_STATUS_LISTED_ONLY
    assert records["2026-06-25"]["verified"] == "false"


def test_evidence_carries_the_retrieval_url_and_sha(tmp_path: Path):
    ledger = {"2025-09-23": {"url": "https://nse/x.zip", "sha256": "abc",
                             "retrieved_at_utc": "2026-08-23T00:00:00+00:00"}}
    records = {r["expiry_date"]: r for r in build_expiry_records(_calendar(), ledger)}
    assert records["2025-09-23"]["evidence_url"] == "https://nse/x.zip"
    assert records["2025-09-23"]["evidence_sha256"] == "abc"
    assert records["2025-09-23"]["parser_version"] == PARSER_VERSION


# ------------------------------------------------------- coverage windows


def test_a_gap_explained_by_an_official_404_does_not_split_a_window(tmp_path: Path):
    cache = tmp_path / "cache"
    prov = tmp_path / "prov.csv"
    _seed(
        cache, prov,
        {"2025-09-25": ["2025-09-30"], "2025-09-29": ["2025-09-30"]},
        absent=["2025-09-26", "2025-09-27", "2025-09-28"],
    )
    calendar = ListedExpiryCalendar(load_cached_listings(cache, prov))
    windows = contiguous_coverage_windows(calendar, cache)
    assert windows == [(date(2025, 9, 25), date(2025, 9, 29), 2)]


def test_an_unexplained_gap_splits_the_window(tmp_path: Path):
    cache = tmp_path / "cache"
    prov = tmp_path / "prov.csv"
    _seed(cache, prov, {"2025-09-25": ["2025-09-30"], "2025-09-29": ["2025-09-30"]})
    calendar = ListedExpiryCalendar(load_cached_listings(cache, prov))
    windows = contiguous_coverage_windows(calendar, cache)
    assert len(windows) == 2


# ------------------------------------------------------------- csv outputs


def test_written_reference_files_reload_through_both_calendars(tmp_path: Path):
    calendar = _calendar()
    listings_csv = tmp_path / "nse_expiry_listings.csv"
    expiries_csv = tmp_path / "nifty_expiries.csv"
    write_listings_csv(listings_csv, [calendar.listing_for(d) for d in calendar.trade_dates])
    write_expiries_csv(expiries_csv, build_expiry_records(calendar, {}))

    reloaded = ListedExpiryCalendar.from_csv(listings_csv)
    assert reloaded.trade_dates == calendar.trade_dates
    assert reloaded.resolve_expiry_code(date(2025, 9, 24), 1) == date(2025, 9, 30)

    # The Phase-1 ExpiryCalendar must still be able to read the same file.
    phase1 = ExpiryCalendar.from_csv(expiries_csv, None)
    assert date(2025, 9, 23) in set(phase1.verified_expiries())


def test_rahul_trade_dates_csv_round_trips(tmp_path: Path):
    path = tmp_path / "rahul_trade_dates.csv"
    codes = {date(2025, 1, 1): {1, 2, 3}, date(2025, 1, 2): {1, 3}}
    assert write_rahul_trade_dates_csv(path, codes) == 2
    assert read_rahul_trade_dates_csv(path) == codes


def test_reference_writes_are_atomic(tmp_path: Path):
    calendar = _calendar()
    write_listings_csv(tmp_path / "a.csv", [calendar.listing_for(d) for d in calendar.trade_dates])
    write_expiries_csv(tmp_path / "b.csv", build_expiry_records(calendar, {}))
    write_coverage_csv(tmp_path / "c.csv", calendar)
    assert list(tmp_path.glob("*.tmp")) == []


# ------------------------------------------- withdrawn future expiries (fixed)


def test_a_future_expiry_withdrawn_before_coverage_ends_is_migrated_not_listed_only():
    """Old long-dated Thursday contracts vanished on 2025-08-01; they are not 'still listed'."""
    calendar = ListedExpiryCalendar(
        [
            TradeDateListing(date(2025, 7, 31), (date(2025, 7, 31), date(2026, 12, 31)), (1, 2)),
            TradeDateListing(date(2025, 8, 1), (date(2025, 8, 7), date(2026, 12, 29)), (1, 2)),
            TradeDateListing(date(2025, 8, 4), (date(2025, 8, 7), date(2026, 12, 29)), (1, 2)),
        ]
    )
    records = {r["expiry_date"]: r for r in build_expiry_records(calendar, {})}
    assert records["2026-12-31"]["status"] == EXPIRY_STATUS_MIGRATED
    assert records["2026-12-31"]["last_listed_on"] == "2025-07-31"
    assert records["2026-12-29"]["status"] == EXPIRY_STATUS_LISTED_ONLY


def test_a_migrated_expiry_on_a_holiday_says_no_bhavcopy_existed():
    calendar = ListedExpiryCalendar(
        [
            TradeDateListing(date(2025, 12, 26), (date(2025, 12, 30), date(2026, 3, 31)), (1, 2)),
            TradeDateListing(date(2025, 12, 29), (date(2025, 12, 30), date(2026, 3, 30)), (1, 2)),
            TradeDateListing(date(2026, 3, 30), (date(2026, 3, 30),), (1,)),
            TradeDateListing(date(2026, 4, 1), (date(2026, 4, 7),), (1,)),
        ]
    )
    records = {r["expiry_date"]: r for r in build_expiry_records(calendar, {})}
    assert records["2026-03-31"]["status"] == EXPIRY_STATUS_MIGRATED
    assert "not a trading day" in records["2026-03-31"]["evidence"]
    assert records["2026-03-30"]["verified"] == "true"


def test_circular_realignments_annotate_both_dates():
    calendar = ListedExpiryCalendar(
        [
            TradeDateListing(date(2025, 7, 31), (date(2025, 7, 31), date(2025, 9, 25)), (1, 2)),
            TradeDateListing(date(2025, 8, 1), (date(2025, 8, 7), date(2025, 9, 30)), (1, 2)),
            TradeDateListing(date(2025, 9, 30), (date(2025, 9, 30),), (1,)),
        ]
    )
    realignments = [{"old_expiry": "2025-09-25", "new_expiry": "2025-09-30",
                     "circular": "NSE/FAOP/68747", "circular_date": "2025-06-25"}]
    records = {r["expiry_date"]: r for r in build_expiry_records(calendar, {}, realignments)}
    assert "realigned to 2025-09-30 by NSE/FAOP/68747" in records["2025-09-25"]["notes"]
    assert "replaces 2025-09-25" in records["2025-09-30"]["notes"]
    # Annotation never changes verification: that comes only from the listings.
    assert records["2025-09-25"]["verified"] == "false"
    assert records["2025-09-30"]["verified"] == "true"
