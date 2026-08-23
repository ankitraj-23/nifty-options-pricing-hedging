"""Expiry-code resolution, fail-closed behaviour, and the Sep-2025 transition."""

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
    """March 2025 is unverified; resolution must not jump the gap to July 2025."""
    with pytest.raises(InsufficientCalendarError, match="outside every declared"):
        repo_calendar.resolve_expiry_code(date(2025, 3, 3), 1)
    assert repo_calendar.upcoming(date(2025, 3, 3))[0] == date(2025, 7, 24)


def test_2026_trade_dates_are_unresolvable(repo_calendar):
    """The Rahul archive runs into 2026 but no 2026 expiry has been verified."""
    with pytest.raises(InsufficientCalendarError):
        repo_calendar.resolve_expiry_code(date(2026, 1, 6), 1)
    assert repo_calendar.can_resolve(date(2026, 1, 6), 1) is False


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


def test_reference_calendar_only_holds_nse_verified_dates(repo_calendar):
    assert len(repo_calendar.records) == 20
    assert all(r.verified for r in repo_calendar.records)
    assert {r.source for r in repo_calendar.records} == {"nse_contract_wise_price_volume"}
    assert all(r.expiry_date.year == 2025 for r in repo_calendar.records)


def test_september_2025_transition_contains_overlapping_expiries(repo_calendar):
    """Both 25-SEP and 30-SEP exist; no weekday rule can produce that pair."""
    verified = set(repo_calendar.verified_expiries())
    assert date(2025, 9, 25) in verified
    assert date(2025, 9, 30) in verified
    september = sorted(d for d in verified if (d.year, d.month) == (2025, 9))
    assert september == [
        date(2025, 9, 2), date(2025, 9, 9), date(2025, 9, 16),
        date(2025, 9, 23), date(2025, 9, 25), date(2025, 9, 30),
    ]
    # Thursday-only or Tuesday-only rules both fail on this month.
    weekdays = {d.weekday() for d in september}
    assert len(weekdays) > 1


def test_august_to_september_2025_transition_is_contiguous(repo_calendar):
    """The Thu->Tue switch: August expiries are Thursdays, later ones are Tuesdays."""
    verified = repo_calendar.verified_expiries()
    august = [d for d in verified if (d.year, d.month) == (2025, 8)]
    assert august == [date(2025, 8, 7), date(2025, 8, 14), date(2025, 8, 21), date(2025, 8, 28)]
    assert {d.weekday() for d in august} == {3}  # Thursday
    october = [d for d in verified if (d.year, d.month) == (2025, 10)]
    assert october == [date(2025, 10, 7), date(2025, 10, 14), date(2025, 10, 20)]
    # Post-transition expiries are Tuesdays -- except 2025-10-20, a Monday. Even the
    # "Tuesday after September" rule is wrong on verified data, so no weekday rule survives.
    assert date(2025, 10, 20).weekday() == 0  # Monday
    assert {d.weekday() for d in october} == {0, 1}
    # 2025-08-28 -> 2025-09-02 is a 5-day gap, not the 7 a weekly rule would assume.
    assert (date(2025, 9, 2) - date(2025, 8, 28)).days == 5


def test_resolution_walks_the_overlapping_pair_in_order(repo_calendar):
    assert repo_calendar.resolve_expiry_code(date(2025, 9, 24), 1) == date(2025, 9, 25)
    assert repo_calendar.resolve_expiry_code(date(2025, 9, 24), 2) == date(2025, 9, 30)
    assert repo_calendar.resolve_expiry_code(date(2025, 9, 24), 3) == date(2025, 10, 7)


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
