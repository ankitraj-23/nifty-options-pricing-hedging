"""Authoritative per-trade-date expiry resolution.

These tests pin the two properties that make ``ListedExpiryCalendar`` stronger
than the Phase-1 coverage-window model:

* completeness is **intrinsic** -- the answer for a trade date comes from that
  date's own official listing, so there is no operator assertion to be wrong;
* it still **fails closed** -- an unheld trade date or a listing too short for
  the requested code raises rather than guessing.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from data.errors import ExpiryCalendarError, InsufficientCalendarError
from data.expiry_calendar import ListedExpiryCalendar, TradeDateListing

REPO_ROOT = Path(__file__).resolve().parents[1]
LISTINGS_CSV = REPO_ROOT / "data/reference/nse_expiry_listings.csv"


# ------------------------------------------------------------- code mapping


def test_codes_are_ranks_in_that_days_official_listing(listed_calendar):
    assert listed_calendar.resolve_expiry_code(date(2025, 9, 23), 1) == date(2025, 9, 23)
    assert listed_calendar.resolve_expiry_code(date(2025, 9, 23), 2) == date(2025, 9, 30)
    assert listed_calendar.resolve_expiry_code(date(2025, 9, 23), 3) == date(2025, 10, 7)


def test_expiry_day_itself_is_code_one(listed_calendar):
    assert listed_calendar.resolve_expiry_code(date(2025, 9, 23), 1) == date(2025, 9, 23)


def test_the_day_after_an_expiry_rolls_forward(listed_calendar):
    assert listed_calendar.resolve_expiry_code(date(2025, 9, 24), 1) == date(2025, 9, 30)
    assert listed_calendar.resolve_expiry_code(date(2025, 9, 24), 2) == date(2025, 10, 7)


@pytest.mark.parametrize("code", [0, 4, -1, 99])
def test_unsupported_codes_are_rejected(listed_calendar, code):
    with pytest.raises(ExpiryCalendarError, match="unsupported expiry_code"):
        listed_calendar.resolve_expiry_code(date(2025, 9, 23), code)


# --------------------------------------------------------------- fail closed


def test_a_trade_date_with_no_official_listing_fails_closed(listed_calendar):
    with pytest.raises(InsufficientCalendarError, match="no official NSE"):
        listed_calendar.resolve_expiry_code(date(2025, 9, 22), 1)
    assert listed_calendar.can_resolve(date(2025, 9, 22), 1) is False


def test_a_listing_too_short_for_the_code_fails_closed(listed_calendar):
    assert listed_calendar.resolve_expiry_code(date(2025, 9, 26), 2) == date(2025, 10, 7)
    with pytest.raises(InsufficientCalendarError, match="contains only 2 expiries"):
        listed_calendar.resolve_expiry_code(date(2025, 9, 26), 3)


def test_an_empty_calendar_never_invents_a_date():
    calendar = ListedExpiryCalendar([])
    with pytest.raises(InsufficientCalendarError):
        calendar.resolve_expiry_code(date(2025, 6, 3), 1)


def test_duplicate_listings_for_one_trade_date_are_rejected():
    listing = TradeDateListing(date(2025, 9, 23), (date(2025, 9, 23),), (1,))
    with pytest.raises(ExpiryCalendarError, match="duplicate listing"):
        ListedExpiryCalendar([listing, listing])


@pytest.mark.parametrize(
    "expiries,pattern",
    [
        ((date(2025, 9, 30), date(2025, 9, 23)), "not ascending"),
        ((date(2025, 9, 30), date(2025, 9, 30)), "duplicate expiry"),
        ((date(2025, 9, 22),), "precedes the trade date"),
    ],
)
def test_malformed_listings_cannot_be_constructed(expiries, pattern):
    with pytest.raises(ExpiryCalendarError, match=pattern):
        TradeDateListing(date(2025, 9, 23), expiries)


# ------------------------------------------------ settled vs merely listed


def test_settled_expiries_exclude_dates_that_were_listed_but_never_arrived(listed_calendar):
    """25-SEP-2025 in miniature: a trading day whose own listing does not contain it."""
    settled = listed_calendar.settled_expiries()
    assert date(2025, 9, 23) in settled
    assert date(2025, 9, 25) not in settled
    assert date(2025, 9, 25) in listed_calendar.trade_dates
    assert date(2025, 9, 30) in listed_calendar.all_listed_expiries()


def test_all_listed_includes_future_expiries_settled_does_not(listed_calendar):
    assert date(2025, 10, 14) in listed_calendar.all_listed_expiries()
    assert date(2025, 10, 14) not in listed_calendar.settled_expiries()


# ------------------------------------------------------------- csv loading


def test_missing_listings_file_raises_with_a_recovery_hint(tmp_path):
    with pytest.raises(ExpiryCalendarError, match="data.nse_acquire"):
        ListedExpiryCalendar.from_csv(tmp_path / "nope.csv")


def test_listings_csv_round_trip(tmp_path):
    path = tmp_path / "listings.csv"
    path.write_text(
        "trade_date,rank,expiry_date,contract_count\n"
        "2025-09-23,1,2025-09-23,10\n"
        "2025-09-23,2,2025-09-30,20\n",
        encoding="utf-8",
    )
    calendar = ListedExpiryCalendar.from_csv(path)
    assert calendar.resolve_expiry_code(date(2025, 9, 23), 2) == date(2025, 9, 30)
    assert calendar.listing_for(date(2025, 9, 23)).contract_counts == (10, 20)


def test_broken_ranks_in_the_csv_raise(tmp_path):
    path = tmp_path / "listings.csv"
    path.write_text(
        "trade_date,rank,expiry_date,contract_count\n"
        "2025-09-23,1,2025-09-23,10\n"
        "2025-09-23,3,2025-09-30,20\n",
        encoding="utf-8",
    )
    with pytest.raises(ExpiryCalendarError, match="ranks for"):
        ListedExpiryCalendar.from_csv(path)


def test_missing_column_in_the_csv_raises(tmp_path):
    path = tmp_path / "listings.csv"
    path.write_text("trade_date,expiry_date\n2025-09-23,2025-09-23\n", encoding="utf-8")
    with pytest.raises(ExpiryCalendarError, match="missing required column"):
        ListedExpiryCalendar.from_csv(path)


# ------------------------------------------------------ no weekday arithmetic


#: Audit-only module allowed to *classify* official NSE 404 dates as weekday or
#: weekend when cross-checking holiday circulars.  It never yields an expiry, and
#: the guard below proves no derivation module imports it.
AUDIT_ONLY_WEEKDAY_USERS = {"calendar_validation.py"}
DERIVATION_MODULES = (
    "expiry_calendar.py", "build_calendar.py", "nse_udiff.py", "nse_acquire.py",
    "rahul_reader.py", "senthil_reader.py", "schema.py",
)


def test_no_module_derives_an_expiry_from_a_weekday():
    """A structural guard: production code must never branch on a weekday."""
    banned = ("weekday()", "isoweekday()", "MO(", "relativedelta")
    offenders = []
    for path in sorted((REPO_ROOT / "src/data").glob("*.py")):
        if path.name in AUDIT_ONLY_WEEKDAY_USERS:
            continue
        text = path.read_text(encoding="utf-8")
        for token in banned:
            if token in text:
                offenders.append(f"{path.name}:{token}")
    assert offenders == []


def test_derivation_modules_never_import_the_audit_only_module():
    for name in DERIVATION_MODULES:
        text = (REPO_ROOT / "src/data" / name).read_text(encoding="utf-8")
        assert "calendar_validation" not in text, name
