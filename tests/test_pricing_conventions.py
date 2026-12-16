"""Time-to-expiry, bar availability, timezone handling and contract units."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pytest

from pricing.conventions import (
    DEFAULT_EXPIRY_TIME,
    SECONDS_PER_YEAR,
    bar_available_at,
    bars_time_to_expiry,
    contract_value,
    expiry_instant,
    time_to_expiry,
    time_to_expiry_utc,
    year_fraction,
)

IST = ZoneInfo("Asia/Kolkata")
UTC = timezone.utc


def test_year_fraction_is_act_365_fixed_including_leap_years():
    assert year_fraction(datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)) == 1.0
    # 2024 is a leap year: 366 calendar days are 366/365 years under ACT/365F.
    assert year_fraction(datetime(2024, 1, 1, tzinfo=UTC),
                         datetime(2025, 1, 1, tzinfo=UTC)) == pytest.approx(366 / 365, abs=1e-15)
    assert year_fraction(datetime(2025, 1, 2, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC)) < 0


def test_naive_datetimes_are_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        year_fraction(datetime(2025, 1, 1), datetime(2025, 1, 2, tzinfo=UTC))
    with pytest.raises(ValueError, match="timezone-aware"):
        time_to_expiry(datetime(2025, 1, 1, 9, 15), date(2025, 1, 2))
    with pytest.raises(ValueError, match="timezone-aware"):
        bar_available_at(datetime(2025, 1, 1, 9, 15))


def test_default_expiry_instant_is_1530_ist():
    inst = expiry_instant(date(2025, 1, 2))
    assert DEFAULT_EXPIRY_TIME == time(15, 30)
    assert inst.astimezone(UTC) == datetime(2025, 1, 2, 10, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        expiry_instant(datetime(2025, 1, 2, 12, 0))  # a datetime is not an expiry *date*


def test_time_to_expiry_same_instant_in_any_zone():
    ist = datetime(2025, 1, 2, 9, 16, tzinfo=IST)
    utc = ist.astimezone(UTC)
    ny = ist.astimezone(ZoneInfo("America/New_York"))
    expected = (6 * 3600 + 14 * 60) / SECONDS_PER_YEAR  # 09:16 -> 15:30 IST
    for moment in (ist, utc, ny):
        assert time_to_expiry(moment, date(2025, 1, 2)) == pytest.approx(expected, rel=1e-15)


def test_time_to_expiry_spans_weekends_in_calendar_time():
    friday_close = datetime(2025, 1, 3, 15, 30, tzinfo=IST)
    # Expiry the following Thursday: 6 calendar days, weekend included.
    assert time_to_expiry(friday_close, date(2025, 1, 9)) == pytest.approx(6 / 365, rel=1e-15)


def test_configurable_expiry_time_and_after_expiry_error():
    t = datetime(2025, 1, 2, 12, 0, tzinfo=IST)
    assert time_to_expiry(t, date(2025, 1, 2), expiry_time=time(13, 0)) == pytest.approx(
        3600 / SECONDS_PER_YEAR)
    with pytest.raises(ValueError, match="after expiry"):
        time_to_expiry(datetime(2025, 1, 2, 15, 31, tzinfo=IST), date(2025, 1, 2))


def test_minute_bar_valued_at_its_end():
    label = datetime(2025, 1, 2, 15, 29, tzinfo=IST)  # last regular bar of the expiry day
    available = bar_available_at(label)
    assert available == datetime(2025, 1, 2, 15, 30, tzinfo=IST)
    assert time_to_expiry(available, date(2025, 1, 2)) == 0.0


def _ts(*moments: datetime) -> np.ndarray:
    return np.array([m.astimezone(UTC).replace(tzinfo=None) for m in moments], dtype="datetime64[us]")


def test_vectorised_matches_scalar_and_handles_overrides():
    moments = [datetime(2024, 12, 31, 9, 15, tzinfo=IST), datetime(2025, 1, 1, 14, 0, tzinfo=IST),
               datetime(2025, 1, 2, 15, 0, tzinfo=IST)]
    expiries = [date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 2)]
    vec = time_to_expiry_utc(_ts(*moments), np.array(expiries, dtype="datetime64[D]"))
    scal = [time_to_expiry(m, e) for m, e in zip(moments, expiries)]
    np.testing.assert_allclose(vec, scal, rtol=1e-14, atol=0)
    # An exceptional session closing at 15:10 on 2025-01-02 is honoured per expiry date.
    over = time_to_expiry_utc(_ts(*moments), np.array(expiries, dtype="datetime64[D]"),
                              session_close={date(2025, 1, 2): time(15, 10)})
    assert over[1] == vec[1]
    assert over[2] == pytest.approx(10 * 60 / SECONDS_PER_YEAR)


def test_vectorised_rejects_expired_and_missing_values():
    with pytest.raises(ValueError, match="after expiry"):
        time_to_expiry_utc(_ts(datetime(2025, 1, 2, 15, 31, tzinfo=IST)),
                           np.array(["2025-01-02"], dtype="datetime64[D]"))
    with pytest.raises(ValueError, match="NaT"):
        time_to_expiry_utc(np.array(["NaT"], dtype="datetime64[us]"),
                           np.array(["2025-01-02"], dtype="datetime64[D]"))


def _bars(labels_ist: list[datetime], expiry: list[date], contract_expiry: list[date],
          tz: str | None = "UTC") -> pa.Table:
    utc = [m.astimezone(UTC).replace(tzinfo=None) for m in labels_ist]
    return pa.table({
        "timestamp_utc": pa.array(utc, type=pa.timestamp("us", tz=tz)),
        "expiry_date": pa.array(expiry, type=pa.date32()),
        "contract_expiry": pa.array(contract_expiry, type=pa.date32()),
    })


def test_bars_use_point_in_time_expiry_and_bar_end():
    # Senthil's realigned Dec-2025 quarterly: listed 2025-12-24, settled 2025-12-30.
    label = datetime(2024, 6, 3, 10, 0, tzinfo=IST)
    t = _bars([label], [date(2025, 12, 24)], [date(2025, 12, 30)])
    got = bars_time_to_expiry(t)[0]
    expected = time_to_expiry(label + timedelta(minutes=1), date(2025, 12, 24))
    assert got == pytest.approx(expected, rel=1e-15)
    assert got < time_to_expiry(label, date(2025, 12, 30))  # not the retrospective expiry


def test_bars_require_zoned_utc_timestamps():
    t = _bars([datetime(2025, 1, 2, 10, 0, tzinfo=IST)], [date(2025, 1, 2)], [date(2025, 1, 2)],
              tz=None)
    with pytest.raises(ValueError, match="UTC-zoned"):
        bars_time_to_expiry(t)


def test_contract_value_scales_premium_by_lot_size():
    assert contract_value(123.45, 75) == pytest.approx(9258.75)
    np.testing.assert_allclose(contract_value(np.array([1.0, 2.0]), 25), [25.0, 50.0])
    for bad in (0, -75, 7.5, True):
        with pytest.raises(ValueError):
            contract_value(1.0, bad)
