"""Expiry-code resolution, fail-closed behaviour, and the Sep-2025 realignment."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from data.errors import ExpiryCalendarError, InsufficientCalendarError
from data.expiry_calendar import CoverageWindow, ExpiryCalendar, ExpiryRecord

REPO_ROOT = Path(__file__).resolve().parents[1]
CALENDAR_CSV = REPO_ROOT / "data/reference/nifty_expiries.csv"
COVERAGE_CSV = REPO_ROOT / "data/reference/nifty_expiry_coverage.csv"


# --------------------------------------------------------------- code mapping


def test_codes_map_to_first_second_third_upcoming_expiry(january_calendar):
    trade_date = date(2025, 1, 3)
    assert january_calendar.resolve_expiry_code(trade_date, 1) == date(2025, 1, 9)
    assert january_calendar.resolve_expiry_code(trade_date, 2) == date(2025, 1, 16)
    assert january_calendar.resolve_expiry_code(trade_date, 3) == date(2025, 1, 23)


def test_expiry_day_itself_is_code_one(january_calendar):
    """On expiry day the expiring contract still trades, so it remains the nearest."""
    assert january_calendar.resolve_expiry_code(date(2025, 1, 9), 1) == date(2025, 1, 9)
    assert january_calendar.resolve_expiry_code(date(2025, 1, 9), 2) == date(2025, 1, 16)


def test_resolution_matches_the_empirically_probed_dates(repo_calendar):
    """Trade dates used for the ATM-straddle expiry-code evidence."""
    assert repo_calendar.resolve_expiry_code(date(2025, 1, 2), 1) == date(2025, 1, 2)
    assert repo_calendar.resolve_expiry_code(date(2025, 1, 2), 2) == date(2025, 1, 9)
    assert repo_calendar.resolve_expiry_code(date(2025, 1, 2), 3) == date(2025, 1, 16)
    assert repo_calendar.resolve_expiry_code(date(2025, 8, 28), 1) == date(2025, 8, 28)
    assert repo_calendar.resolve_expiry_code(date(2025, 8, 28), 2) == date(2025, 9, 2)
    assert repo_calendar.resolve_expiry_code(date(2025, 9, 9), 1) == date(2025, 9, 9)


@pytest.mark.parametrize("code", [0, 4, -1, 99])
def test_unsupported_codes_are_rejected(january_calendar, code):
    with pytest.raises(ExpiryCalendarError, match="unsupported expiry_code"):
        january_calendar.resolve_expiry_code(date(2025, 1, 3), code)


# ------------------------------------------------------------- fail-closed


def test_insufficient_calendar_fails_closed(january_calendar):
    """Late in the coverage window there is no 2nd/3rd upcoming expiry left."""
    assert january_calendar.resolve_expiry_code(date(2025, 1, 27), 1) == date(2025, 1, 30)
    with pytest.raises(InsufficientCalendarError, match="found 1"):
        january_calendar.resolve_expiry_code(date(2025, 1, 27), 2)
    with pytest.raises(InsufficientCalendarError):
        january_calendar.resolve_expiry_code(date(2025, 1, 27), 3)


def test_trade_date_outside_coverage_fails_closed(repo_calendar):
    """Before the first official listing there is no coverage; never guess."""
    first = repo_calendar.coverage_windows[0].start_date
    assert first == date(2024, 1, 1)
    with pytest.raises(InsufficientCalendarError, match="outside every declared"):
        repo_calendar.resolve_expiry_code(date(2023, 12, 29), 1)


def test_resolution_fails_closed_past_the_last_settled_expiry(repo_calendar):
    """Coverage ends 2026-08-21: a code needing an unsettled expiry must raise."""
    window = repo_calendar.coverage_windows[-1]
    assert window.end_date == date(2026, 8, 21)
    assert repo_calendar.resolve_expiry_code(date(2026, 8, 18), 1) == date(2026, 8, 18)
    with pytest.raises(InsufficientCalendarError):
        repo_calendar.resolve_expiry_code(date(2026, 8, 20), 1)


def test_2026_trade_dates_resolve_from_official_data(repo_calendar):
    assert repo_calendar.resolve_expiry_code(date(2026, 1, 6), 1) == date(2026, 1, 6)
    assert repo_calendar.resolve_expiry_code(date(2026, 7, 24), 1) == date(2026, 7, 28)


def test_resolution_never_crosses_a_coverage_boundary():
    """A window that ends before the 2nd expiry must fail, not borrow from the next window."""
    calendar = ExpiryCalendar(
        [
            ExpiryRecord(date(2025, 1, 30), "test", True),
            ExpiryRecord(date(2025, 7, 24), "test", True),
        ],
        [
            CoverageWindow(date(2025, 1, 1), date(2025, 1, 30), "test"),
            CoverageWindow(date(2025, 7, 1), date(2025, 7, 24), "test"),
        ],
    )
    assert calendar.resolve_expiry_code(date(2025, 1, 20), 1) == date(2025, 1, 30)
    with pytest.raises(InsufficientCalendarError):
        calendar.resolve_expiry_code(date(2025, 1, 20), 2)


def test_no_weekday_inference_happens():
    """An empty calendar produces an error, never an arithmetic guess."""
    calendar = ExpiryCalendar([], [CoverageWindow(date(2025, 1, 1), date(2025, 12, 31), "test")])
    with pytest.raises(InsufficientCalendarError):
        calendar.resolve_expiry_code(date(2025, 6, 3), 1)


def test_unverified_rows_are_never_served():
    calendar = ExpiryCalendar(
        [
            ExpiryRecord(date(2025, 1, 2), "nse", True),
            ExpiryRecord(date(2025, 1, 9), "guessed", False),
        ],
        [CoverageWindow(date(2025, 1, 1), date(2025, 1, 31), "test")],
    )
    assert calendar.verified_expiries() == (date(2025, 1, 2),)
    with pytest.raises(InsufficientCalendarError):
        calendar.resolve_expiry_code(date(2025, 1, 3), 1)


# ------------------------------------------------- committed reference data


def test_reference_calendar_comes_only_from_official_bhavcopies(repo_calendar):
    assert {r.source for r in repo_calendar.records} == {"nse_udiff_fo_bhavcopy"}
    verified = repo_calendar.verified_expiries()
    assert len(verified) == 138
    assert verified[0] == date(2024, 1, 4) and verified[-1] == date(2026, 8, 18)


def test_reference_csv_rows_carry_provenance():
    import csv

    with CALENDAR_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    dates = [r["expiry_date"] for r in rows]
    assert len(dates) == len(set(dates)), "duplicate expiry rows"
    for r in rows:
        assert (r["verified"] == "true") == (r["status"] == "settled"), r
        if r["status"] == "settled":
            assert r["evidence_url"].startswith("https://nsearchives.nseindia.com/content/fo/")
            assert len(r["evidence_sha256"]) == 64


def test_september_2025_has_no_overlapping_expiries(repo_calendar):
    """25-SEP-2025 was realigned to 30-SEP-2025 at 2025-07-31 EOD (NSE/FAOP/68747)."""
    verified = set(repo_calendar.verified_expiries())
    assert date(2025, 9, 25) not in verified
    assert date(2025, 9, 30) in verified
    september = sorted(d for d in verified if (d.year, d.month) == (2025, 9))
    assert september == [
        date(2025, 9, 2), date(2025, 9, 9), date(2025, 9, 16),
        date(2025, 9, 23), date(2025, 9, 30),
    ]
    phantom = next(r for r in repo_calendar.records if r.expiry_date == date(2025, 9, 25))
    assert phantom.verified is False
    assert "NSE/FAOP/68747" in phantom.notes


def test_historical_listing_window_of_25_sep_2025_is_preserved():
    import csv

    with CALENDAR_CSV.open(newline="", encoding="utf-8") as handle:
        rows = {r["expiry_date"]: r for r in csv.DictReader(handle)}
    assert rows["2025-09-25"]["status"] == "listed_then_migrated"
    assert rows["2025-09-25"]["last_listed_on"] == "2025-07-31"
    assert rows["2025-09-30"]["first_listed_on"] == "2025-08-01"


def test_august_to_october_2025_expiries(repo_calendar):
    """Thursdays to the end of August, then Tuesdays -- except a Monday 20-OCT."""
    verified = repo_calendar.verified_expiries()
    august = [d for d in verified if (d.year, d.month) == (2025, 8)]
    assert august == [date(2025, 8, 7), date(2025, 8, 14), date(2025, 8, 21), date(2025, 8, 28)]
    october = [d for d in verified if (d.year, d.month) == (2025, 10)]
    assert october == [date(2025, 10, 7), date(2025, 10, 14), date(2025, 10, 20), date(2025, 10, 28)]
    # 2025-08-28 -> 2025-09-02 is a 5-day gap, not the 7 a weekly rule would assume.
    assert (date(2025, 9, 2) - date(2025, 8, 28)).days == 5


def test_holiday_realigned_march_2026_expiry(repo_calendar):
    """31-MAR-2026 is a holiday; NSE/FAOP/71876 moved the expiry to 30-MAR-2026."""
    verified = set(repo_calendar.verified_expiries())
    assert date(2026, 3, 30) in verified
    assert date(2026, 3, 31) not in verified


SEPTEMBER_2025 = {
    date(2025, 9, 10): (date(2025, 9, 16), date(2025, 9, 23), date(2025, 9, 30)),
    date(2025, 9, 17): (date(2025, 9, 23), date(2025, 9, 30), date(2025, 10, 7)),
    date(2025, 9, 24): (date(2025, 9, 30), date(2025, 10, 7), date(2025, 10, 14)),
    date(2025, 9, 25): (date(2025, 9, 30), date(2025, 10, 7), date(2025, 10, 14)),
}


@pytest.mark.parametrize("code", [1, 2, 3])
@pytest.mark.parametrize("trade_date", sorted(SEPTEMBER_2025))
def test_september_2025_regression_flat_calendar(repo_calendar, trade_date, code):
    assert repo_calendar.resolve_expiry_code(trade_date, code) == SEPTEMBER_2025[trade_date][code - 1]


@pytest.mark.parametrize("code", [1, 2, 3])
@pytest.mark.parametrize("trade_date", sorted(SEPTEMBER_2025))
def test_september_2025_regression_listed_calendar(trade_date, code):
    from data.expiry_calendar import ListedExpiryCalendar

    listed = ListedExpiryCalendar.from_csv(REPO_ROOT / "data/reference/nse_expiry_listings.csv")
    assert listed.resolve_expiry_code(trade_date, code) == SEPTEMBER_2025[trade_date][code - 1]


def test_september_2025_regression_matches_the_audit_constant():
    from data.calendar_validation import SEPTEMBER_2025_REGRESSION

    assert SEPTEMBER_2025_REGRESSION == SEPTEMBER_2025


def test_coverage_windows_only_span_verified_ranges(repo_calendar):
    verified = set(repo_calendar.verified_expiries())
    for window in repo_calendar.coverage_windows:
        inside = [d for d in verified if window.start_date <= d <= window.end_date]
        assert inside, f"coverage window {window} contains no verified expiry"


# ------------------------------------------------------------ malformed input


def test_missing_calendar_file_raises(tmp_path):
    with pytest.raises(ExpiryCalendarError, match="not found"):
        ExpiryCalendar.from_csv(tmp_path / "nope.csv", None)


def test_missing_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("expiry_date,source\n2025-01-02,nse\n", encoding="utf-8")
    with pytest.raises(ExpiryCalendarError, match="missing required column"):
        ExpiryCalendar.from_csv(path, None)


@pytest.mark.parametrize(
    "row,pattern",
    [
        ("02-01-2025,nse,true", "invalid expiry_date"),
        ("2025-01-02,nse,maybe", "invalid verified"),
        ("2025-02-30,nse,true", "invalid expiry_date"),
    ],
)
def test_malformed_calendar_rows_raise(tmp_path, row, pattern):
    path = tmp_path / "bad.csv"
    path.write_text(f"expiry_date,source,verified\n{row}\n", encoding="utf-8")
    with pytest.raises(ExpiryCalendarError, match=pattern):
        ExpiryCalendar.from_csv(path, None)


def test_conflicting_verified_flags_raise():
    with pytest.raises(ExpiryCalendarError, match="conflicting"):
        ExpiryCalendar(
            [
                ExpiryRecord(date(2025, 1, 2), "nse", True),
                ExpiryRecord(date(2025, 1, 2), "other", False),
            ]
        )


def test_inverted_coverage_window_raises():
    with pytest.raises(ExpiryCalendarError, match="inverted"):
        ExpiryCalendar([], [CoverageWindow(date(2025, 2, 1), date(2025, 1, 1), "test")])


def test_committed_reference_files_load_cleanly():
    calendar = ExpiryCalendar.from_csv(CALENDAR_CSV, COVERAGE_CSV)
    assert calendar.verified_expiries()
    assert calendar.coverage_windows
