"""UTC <-> Asia/Kolkata conversion must be deterministic and explicit."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import pytest

from data.errors import MalformedRowError
from data.timeutils import IST, UTC, in_session, ist_from_local, parse_utc_timestamp, to_ist, to_utc


def test_utc_to_ist_is_plus_0530():
    moment = parse_utc_timestamp("2025-01-01T03:45:00+00:00")
    ist = to_ist(moment)
    assert ist.utcoffset() == timedelta(hours=5, minutes=30)
    assert (ist.hour, ist.minute) == (9, 15)
    assert ist.date() == date(2025, 1, 1)


def test_session_open_and_close_map_to_expected_utc():
    assert to_utc(ist_from_local(date(2024, 4, 30), time(9, 15))).strftime("%H:%M") == "03:45"
    assert to_utc(ist_from_local(date(2024, 4, 30), time(15, 29))).strftime("%H:%M") == "09:59"


def test_late_utc_timestamp_rolls_into_the_next_ist_date():
    """19:00 UTC is already the next calendar day in IST."""
    ist = to_ist(parse_utc_timestamp("2025-06-30T19:00:00+00:00"))
    assert ist.date() == date(2025, 7, 1)


def test_round_trip_is_lossless():
    original = parse_utc_timestamp("2026-07-14T09:59:00+00:00")
    assert to_utc(to_ist(original)) == original


def test_non_utc_offset_is_normalized_not_rejected():
    """Any offset-aware stamp is accepted; it is normalized to the same instant."""
    plus_two = parse_utc_timestamp("2025-01-01T05:45:00+02:00")
    assert plus_two == datetime(2025, 1, 1, 3, 45, tzinfo=UTC)


def test_naive_timestamp_is_rejected():
    with pytest.raises(MalformedRowError, match="timezone-naive"):
        parse_utc_timestamp("2025-01-01T03:45:00")


@pytest.mark.parametrize("raw", ["", "   ", "not-a-time", "2025-13-45T00:00:00+00:00"])
def test_unparseable_timestamps_are_rejected(raw):
    with pytest.raises(MalformedRowError):
        parse_utc_timestamp(raw)


def test_naive_datetime_cannot_be_converted():
    with pytest.raises(MalformedRowError):
        to_ist(datetime(2025, 1, 1, 3, 45))
    with pytest.raises(MalformedRowError):
        to_utc(datetime(2025, 1, 1, 3, 45))


@pytest.mark.parametrize(
    "clock,expected",
    [
        (time(9, 14), False),
        (time(9, 15), True),
        (time(12, 0), True),
        (time(15, 29), True),
        (time(15, 30), False),
        (time(16, 0), False),
    ],
)
def test_session_bounds(clock, expected):
    assert in_session(clock) is expected


def test_ist_zone_has_no_dst_across_the_dataset_span():
    """Both archives are parsed with a fixed +05:30; assert the zone really is flat."""
    offsets = {
        IST.utcoffset(datetime(2024, 1, 1) + timedelta(days=step * 30)) for step in range(36)
    }
    assert offsets == {timedelta(hours=5, minutes=30)}
    assert timezone.utc.utcoffset(None) == timedelta(0)
