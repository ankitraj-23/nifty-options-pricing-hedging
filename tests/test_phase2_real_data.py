"""Phase-2 assertions against the real committed reference data and stores.

These are the tests that would catch a regression in the *actual* artefacts:
the official listings file, the rebuilt expiry calendar, and (when built) the
canonical Parquet stores.  Each block skips cleanly when its artefact is absent,
because ``data/processed/`` and the NSE cache are not committed.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pytest

from data.build_calendar import read_rahul_trade_dates_csv
from data.canonical_store import read_manifest
from data.expiry_calendar import ExpiryCalendar, ListedExpiryCalendar

REPO_ROOT = Path(__file__).resolve().parents[1]
LISTINGS_CSV = REPO_ROOT / "data/reference/nse_expiry_listings.csv"
EXPIRIES_CSV = REPO_ROOT / "data/reference/nifty_expiries.csv"
COVERAGE_CSV = REPO_ROOT / "data/reference/nifty_expiry_coverage.csv"
PROVENANCE_CSV = REPO_ROOT / "data/reference/nse_udiff_provenance.csv"
TRADE_DATES_CSV = REPO_ROOT / "data/reference/rahul_trade_dates.csv"
RAHUL_STORE = REPO_ROOT / "data/processed/rahul"
SENTHIL_STORE = REPO_ROOT / "data/processed/senthil"

listings_only = pytest.mark.skipif(
    not LISTINGS_CSV.exists(), reason="official listings not built (run data.nse_acquire)"
)
rahul_store_only = pytest.mark.skipif(
    not (RAHUL_STORE / "_manifest.json").exists(), reason="Rahul store not built"
)
senthil_store_only = pytest.mark.skipif(
    not (SENTHIL_STORE / "_manifest.json").exists(), reason="Senthil store not built"
)
trade_dates_only = pytest.mark.skipif(
    not TRADE_DATES_CSV.exists(), reason="Rahul trade dates not measured"
)


@pytest.fixture(scope="module")
def official() -> ListedExpiryCalendar:
    return ListedExpiryCalendar.from_csv(LISTINGS_CSV)


# --------------------------------------------------------- official calendar


@listings_only
def test_every_listing_is_ascending_deduplicated_and_forward_looking(official):
    for trade_date in official.trade_dates:
        listing = official.listing_for(trade_date)
        assert list(listing.expiries) == sorted(set(listing.expiries))
        assert min(listing.expiries) >= trade_date


@listings_only
def test_the_manually_verified_2025_expiries_are_confirmed_by_nse(official):
    """Phase-1's human-read NSE dates, re-checked against official settlement."""
    settled = set(official.settled_expiries())
    for day in (
        date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 16), date(2025, 1, 23),
        date(2025, 1, 30),
        date(2025, 7, 24), date(2025, 7, 31),
        date(2025, 8, 7), date(2025, 8, 14), date(2025, 8, 21), date(2025, 8, 28),
        date(2025, 9, 2), date(2025, 9, 9), date(2025, 9, 16), date(2025, 9, 23),
        date(2025, 9, 30),
        date(2025, 10, 7), date(2025, 10, 14), date(2025, 10, 20),
    ):
        assert day in settled, f"{day} was manually verified but NSE does not show it settled"


@listings_only
def test_the_monday_expiry_survives(official):
    """2025-10-20 is a Monday. Any weekday rule would delete it."""
    assert date(2025, 10, 20) in set(official.settled_expiries())
    assert official.resolve_expiry_code(date(2025, 10, 20), 1) == date(2025, 10, 20)
    assert official.resolve_expiry_code(date(2025, 10, 17), 1) == date(2025, 10, 20)


@listings_only
def test_2025_09_25_was_listed_but_never_settled(official):
    """The Phase-1 manual list contained it; official NSE data contradicts that."""
    assert date(2025, 9, 25) in official.all_listed_expiries()
    assert date(2025, 9, 25) not in set(official.settled_expiries())
    assert date(2025, 9, 25) in official.trade_dates
    # On 25-SEP-2025 the front NIFTY expiry was 30-SEP-2025.
    assert official.resolve_expiry_code(date(2025, 9, 25), 1) == date(2025, 9, 30)
    # ...and the day before, code 1 was 30-SEP too, not the phantom date.
    assert official.resolve_expiry_code(date(2025, 9, 24), 1) == date(2025, 9, 30)


@listings_only
def test_the_august_to_september_2025_transition_matches_official_data(official):
    settled = set(official.settled_expiries())
    august = sorted(d for d in settled if (d.year, d.month) == (2025, 8))
    assert august == [date(2025, 8, 7), date(2025, 8, 14), date(2025, 8, 21), date(2025, 8, 28)]
    september = sorted(d for d in settled if (d.year, d.month) == (2025, 9))
    assert september == [
        date(2025, 9, 2), date(2025, 9, 9), date(2025, 9, 16),
        date(2025, 9, 23), date(2025, 9, 30),
    ]
    assert (date(2025, 9, 2) - date(2025, 8, 28)).days == 5


@listings_only
def test_no_weekday_rule_can_reproduce_the_expiry_sequence(official):
    """Both a Thursday-only and a Tuesday-only rule are falsified by real data."""
    settled = [d for d in official.settled_expiries() if date(2025, 8, 1) <= d <= date(2025, 11, 30)]
    weekdays = {d.weekday() for d in settled}
    assert len(weekdays) > 2, weekdays


@listings_only
def test_holiday_dates_have_no_listing_and_fail_closed(official):
    """2025-08-15 is Independence Day: NSE published nothing, so nothing resolves."""
    assert not official.covers(date(2025, 8, 15))
    assert official.can_resolve(date(2025, 8, 15), 1) is False


# ------------------------------------------------------ Rahul resolvability


@listings_only
@trade_dates_only
def test_every_rahul_trade_date_resolves_all_three_codes_in_order(official):
    codes = read_rahul_trade_dates_csv(TRADE_DATES_CSV)
    assert len(codes) == 387
    for trade_date in sorted(codes):
        mapped = [official.resolve_expiry_code(trade_date, c) for c in (1, 2, 3)]
        assert mapped[0] < mapped[1] < mapped[2], trade_date
        assert mapped[0] >= trade_date, trade_date


@listings_only
@trade_dates_only
def test_the_final_rahul_trade_date_resolves_beyond_the_archive(official):
    """2026-07-24 needs expiries that fall after the archive itself ends."""
    codes = read_rahul_trade_dates_csv(TRADE_DATES_CSV)
    last = max(codes)
    assert last == date(2026, 7, 24)
    mapped = [official.resolve_expiry_code(last, c) for c in (1, 2, 3)]
    assert mapped == [date(2026, 7, 28), date(2026, 8, 4), date(2026, 8, 11)]
    assert all(d > last for d in mapped)


# -------------------------------------------------------- committed evidence


@listings_only
def test_every_expiry_row_carries_official_evidence():
    with EXPIRIES_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    for row in rows:
        assert row["source"] == "nse_udiff_fo_bhavcopy"
        assert row["evidence"].strip()
        assert row["status"] in (
            "settled", "listed_then_migrated", "listed_beyond_coverage"
        )
        if row["status"] == "settled":
            assert row["verified"] == "true"
            assert row["evidence_sha256"]
            assert row["evidence_url"].startswith("https://nsearchives.nseindia.com/")


@listings_only
def test_the_expiry_file_has_no_duplicates_and_is_chronological():
    with EXPIRIES_CSV.open(newline="", encoding="utf-8") as handle:
        dates = [date.fromisoformat(r["expiry_date"]) for r in csv.DictReader(handle)]
    assert dates == sorted(dates)
    assert len(dates) == len(set(dates))


@listings_only
def test_the_phase1_calendar_still_loads_the_rebuilt_files():
    """Phase-1's ExpiryCalendar API is preserved, now on official data."""
    calendar = ExpiryCalendar.from_csv(EXPIRIES_CSV, COVERAGE_CSV)
    assert calendar.verified_expiries()
    assert calendar.coverage_windows
    assert all(r.source == "nse_udiff_fo_bhavcopy" for r in calendar.records)


@listings_only
def test_the_phase1_window_model_now_agrees_with_the_official_listings(official):
    """The coverage-window workaround is replaced by something provably equivalent.

    For every Rahul trade date, the rebuilt Phase-1 calendar (settled expiries +
    machine-derived windows) must give exactly the same answer as the
    per-trade-date official listing. That equivalence is what makes it safe to
    keep the old API around.
    """
    if not TRADE_DATES_CSV.exists():
        pytest.skip("Rahul trade dates not measured")
    phase1 = ExpiryCalendar.from_csv(EXPIRIES_CSV, COVERAGE_CSV)
    disagreements = []
    for trade_date in sorted(read_rahul_trade_dates_csv(TRADE_DATES_CSV)):
        for code in (1, 2, 3):
            authoritative = official.resolve_expiry_code(trade_date, code)
            try:
                legacy = phase1.resolve_expiry_code(trade_date, code)
            except Exception as exc:  # noqa: BLE001 - collected, not raised
                disagreements.append(f"{trade_date} code{code}: phase1 raised {exc}")
                continue
            if legacy != authoritative:
                disagreements.append(
                    f"{trade_date} code{code}: phase1={legacy} official={authoritative}"
                )
    assert disagreements == [], disagreements[:10]


@listings_only
def test_provenance_covers_every_listing():
    with PROVENANCE_CSV.open(newline="", encoding="utf-8") as handle:
        ledger = {r["trade_date"]: r for r in csv.DictReader(handle)}
    with LISTINGS_CSV.open(newline="", encoding="utf-8") as handle:
        listed = {r["trade_date"] for r in csv.DictReader(handle)}
    assert listed <= set(ledger)
    for trade_date in listed:
        row = ledger[trade_date]
        assert row["status"] == "ok"
        assert row["http_status"] == "200"
        assert len(row["sha256"]) == 64
        assert row["url"].startswith("https://nsearchives.nseindia.com/content/fo/")


@listings_only
def test_non_trading_days_are_recorded_as_official_404s_not_assumed():
    with PROVENANCE_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    absent = [r for r in rows if r["status"] == "not_a_trading_day"]
    assert absent, "no 404s recorded: weekends/holidays would then be an assumption"
    assert all(r["http_status"] == "404" for r in absent)
    assert {r["trade_date"] for r in absent}.isdisjoint(
        {r["trade_date"] for r in rows if r["status"] == "ok"}
    )


# ------------------------------------------------------------ built stores


@rahul_store_only
def test_rahul_store_manifest_is_coherent():
    manifest = read_manifest(RAHUL_STORE)
    assert manifest["source"] == "rahul"
    assert manifest["compression"] == "zstd"
    assert manifest["rows"] > 15_000_000
    assert manifest["partitions"] == 387
    assert manifest["rows_reconcile"] is True
    assert manifest["expiry_authority"] == "nse_udiff_fo_bhavcopy"
    assert manifest["on_unresolved_policy"] == "raise"
    assert manifest["reader_stats"]["rows_skipped_unresolved_expiry"] == 0
    assert sum(manifest["partition_rows"].values()) == manifest["rows"]


@rahul_store_only
def test_rahul_partitions_cover_exactly_the_measured_trade_dates():
    manifest = read_manifest(RAHUL_STORE)
    codes = read_rahul_trade_dates_csv(TRADE_DATES_CSV)
    assert set(manifest["partition_rows"]) == {d.isoformat() for d in codes}


@senthil_store_only
def test_senthil_store_manifest_records_the_spot_policy():
    manifest = read_manifest(SENTHIL_STORE)
    assert manifest["source"] == "senthil"
    assert manifest["rows_reconcile"] is True
    spot = manifest["spot_join"]
    assert "never forward-filled" in spot["policy"]
    # Every streamed bar was joined or labelled missing, canonical or quarantined.
    assert spot["joined"] + spot["missing"] == manifest["rows"] + manifest["quarantine"]["total"]
    assert spot["index_audit"]["duplicate_minutes"] == 0
    assert spot["index_audit"]["invalid_ohlc_rows"] == 0
    assert spot["option_trade_dates_without_index_day"] == []


@senthil_store_only
def test_senthil_expiries_come_from_filenames_not_the_bundled_csv():
    manifest = read_manifest(SENTHIL_STORE)
    assert manifest["expiry_authority"] == "senthil_filename"
    assert "never as NSE authority" in manifest["expiry_authority_note"]


# ------------------------------------------------------------ Phase 2b stores


def _partition_file_rows(root: Path) -> dict[str, int]:
    import pyarrow.parquet as pq

    out = {}
    for directory in sorted(root.glob("trade_date=*")):
        files = list(directory.glob("*.parquet"))
        assert [f.name for f in files] == ["part-00000.parquet"], directory
        out[directory.name.split("=", 1)[1]] = pq.ParquetFile(files[0]).metadata.num_rows
    return out


@rahul_store_only
def test_rahul_raw_rows_reconcile_exactly_with_stored_rows():
    manifest = read_manifest(RAHUL_STORE)
    rec = manifest["reconciliation"]
    assert rec["raw_rows_read"] == 15_504_535
    assert rec["reconciles"] is True
    assert _partition_file_rows(RAHUL_STORE) == manifest["partition_rows"]
    assert manifest["store_format_version"] == "canonical-parquet-v2"
    assert set(manifest["quarantine"]["by_reason"]) <= {
        "foreign_underlying", "contract_not_listed_by_nse", "duplicate_identical",
        "duplicate_conflict_untraded", "duplicate_conflict_unresolved",
    }


@senthil_store_only
def test_senthil_raw_rows_reconcile_and_every_member_is_point_in_time_listed():
    manifest = read_manifest(SENTHIL_STORE)
    assert manifest["option_members"] == 1402
    assert manifest["members_with_expiry_not_listed_on_trade_date"] == []
    assert manifest["reconciliation"]["reconciles"] is True
    assert _partition_file_rows(SENTHIL_STORE) == manifest["partition_rows"]
    assert len(manifest["partition_rows"]) == 245


@senthil_store_only
def test_senthil_december_2025_quarterly_is_followed_through_its_realignment():
    import datetime as dt

    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    from data.canonical_store import open_store

    table = open_store(SENTHIL_STORE).to_table(
        columns=["trade_date", "expiry_date", "contract_expiry", "dte"],
        filter=ds.field("expiry_date") == dt.date(2025, 12, 24),
    )
    assert table.num_rows > 0
    assert set(table.column("contract_expiry").to_pylist()) == {dt.date(2025, 12, 30)}
    # point-in-time DTE is measured to the expiry listed at the time, not the later one
    td = table.column("trade_date").to_pylist()
    assert table.column("dte").to_pylist() == [(dt.date(2025, 12, 24) - d).days for d in td]
    # every other Senthil row is unaffected
    others = open_store(SENTHIL_STORE).to_table(
        columns=["expiry_date", "contract_expiry"],
        filter=ds.field("expiry_date") != dt.date(2025, 12, 24),
    )
    assert pc.all(pc.equal(others.column("expiry_date"), others.column("contract_expiry"))).as_py()


@rahul_store_only
def test_rahul_has_no_realigned_contracts_and_one_spot_per_minute():
    import pyarrow.compute as pc

    from data.canonical_store import open_store

    import datetime as dt
    import pyarrow.dataset as ds

    table = open_store(RAHUL_STORE).to_table(
        columns=["expiry_date", "contract_expiry", "timestamp_utc", "spot"],
        filter=ds.field("trade_date") == dt.date(2025, 9, 24),
    )
    assert pc.all(pc.equal(table.column("expiry_date"), table.column("contract_expiry"))).as_py()
    assert set(table.column("expiry_date").to_pylist()) == {
        dt.date(2025, 9, 30), dt.date(2025, 10, 7), dt.date(2025, 10, 14)
    }
    grouped = table.group_by("timestamp_utc").aggregate([("spot", "count_distinct")])
    assert set(grouped.column("spot_count_distinct").to_pylist()) == {1}


@rahul_store_only
@senthil_store_only
def test_dte_is_always_measured_to_the_point_in_time_expiry():
    import pyarrow.compute as pc

    from data.canonical_store import open_store

    for root in (RAHUL_STORE, SENTHIL_STORE):
        t = open_store(root).to_table(columns=["trade_date", "expiry_date", "dte"])
        days = pc.days_between(t.column("trade_date"), t.column("expiry_date"))
        assert pc.all(pc.equal(days, pc.cast(t.column("dte"), "int64"))).as_py(), root
