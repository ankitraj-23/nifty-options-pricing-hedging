"""Rahul streaming reader: schema, streaming, identity, fail-closed expiries."""

from __future__ import annotations

import zipfile
from datetime import date

import pytest

from data.errors import InsufficientCalendarError, MalformedRowError, SchemaError
from data.rahul_reader import RahulReader
from data.validation import assert_no_duplicates
from tests.conftest import rahul_row


def test_reads_a_bar_end_to_end(make_rahul_zip, january_calendar):
    path = make_rahul_zip([rahul_row()])
    (bar,) = list(RahulReader(path, january_calendar).iter_bars())
    assert bar.source == "rahul"
    assert bar.timestamp_ist.strftime("%Y-%m-%d %H:%M") == "2025-01-01 09:15"
    assert bar.timestamp_utc.strftime("%H:%M") == "03:45"
    assert bar.trade_date == date(2025, 1, 1)
    assert bar.expiry_date == date(2025, 1, 2)
    assert bar.dte == 1
    assert bar.strike == 23650.0
    assert bar.option_type == "CE"
    assert bar.spot == 23649.55
    assert bar.open_interest == 11250
    assert bar.tradeable is True


def test_strike_relative_never_defines_identity(make_rahul_zip, january_calendar):
    """Same physical strike, different ATM labels, different days -> one contract."""
    rows = [
        rahul_row(timestamp="2025-01-01T03:45:00+00:00", strike_relative="ATM"),
        rahul_row(timestamp="2025-01-02T03:45:00+00:00", strike_relative="ATM-4"),
    ]
    bars = list(RahulReader(make_rahul_zip(rows), january_calendar).iter_bars())
    assert [b.meta.strike_relative for b in bars] == ["ATM", "ATM-4"]
    assert len({b.contract_id for b in bars}) == 1


def test_different_strikes_under_one_label_are_different_contracts(
    make_rahul_zip, january_calendar
):
    rows = [
        rahul_row(strike_relative="ATM", strike_price=23650.0),
        rahul_row(strike_relative="ATM", strike_price=23700.0, timestamp="2025-01-02T03:45:00+00:00"),
    ]
    bars = list(RahulReader(make_rahul_zip(rows), january_calendar).iter_bars())
    assert len({b.contract_id for b in bars}) == 2


def test_zero_volume_is_flagged_not_dropped(make_rahul_zip, january_calendar):
    rows = [
        rahul_row(volume=0),
        rahul_row(timestamp="2025-01-01T03:46:00+00:00", volume=125),
    ]
    bars = list(RahulReader(make_rahul_zip(rows), january_calendar).iter_bars())
    assert [b.tradeable for b in bars] == [False, True]
    assert len(bars) == 2


@pytest.mark.parametrize("iv,expected", [("0.0", None), ("-1", None), ("18.25", 18.25)])
def test_source_iv_is_metadata_only(make_rahul_zip, january_calendar, iv, expected):
    path = make_rahul_zip([rahul_row(iv=iv)])
    (bar,) = list(RahulReader(path, january_calendar).iter_bars())
    assert bar.meta.source_iv == expected
    assert not hasattr(bar, "iv")
    assert "iv" not in bar.to_dict()


def test_expiry_codes_resolve_to_successive_expiries(make_rahul_zip, january_calendar):
    rows = [rahul_row(expiry_code=code) for code in (1, 2, 3)]
    bars = list(RahulReader(make_rahul_zip(rows), january_calendar).iter_bars())
    assert [b.expiry_date for b in bars] == [date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 16)]
    assert [b.meta.expiry_code for b in bars] == [1, 2, 3]
    assert [b.dte for b in bars] == [1, 8, 15]


def test_unresolvable_trade_date_fails_closed(make_rahul_zip, january_calendar):
    """Default policy raises rather than guessing an expiry."""
    path = make_rahul_zip([rahul_row(timestamp="2025-06-02T03:45:00+00:00")])
    with pytest.raises(InsufficientCalendarError):
        list(RahulReader(path, january_calendar).iter_bars())


def test_skip_policy_is_explicit_and_counted(make_rahul_zip, january_calendar):
    rows = [
        rahul_row(timestamp="2025-01-01T03:45:00+00:00"),
        rahul_row(timestamp="2025-06-02T03:45:00+00:00"),
    ]
    reader = RahulReader(make_rahul_zip(rows), january_calendar, on_unresolved="skip")
    bars = list(reader.iter_bars())
    assert len(bars) == 1
    assert reader.stats.rows_read == 2
    assert reader.stats.rows_skipped_unresolved_expiry == 1
    assert reader.stats.unresolved_trade_dates == {date(2025, 6, 2)}
    assert reader.stats.as_dict()["unresolved_trade_dates"] == ["2025-06-02"]


def test_invalid_policy_rejected(tmp_path, january_calendar):
    with pytest.raises(ValueError, match="on_unresolved"):
        RahulReader(tmp_path / "x.zip", january_calendar, on_unresolved="guess")


def test_bad_header_is_rejected(make_rahul_zip, january_calendar):
    path = make_rahul_zip(["2025-01-01T03:45:00+00:00,1"], header="timestamp,expiry_code")
    with pytest.raises(SchemaError, match="unexpected header"):
        list(RahulReader(path, january_calendar).iter_bars())


def test_multiple_csv_members_are_rejected(tmp_path, january_calendar):
    path = tmp_path / "two.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.csv", "x\n")
        archive.writestr("b.csv", "x\n")
    with pytest.raises(SchemaError, match="exactly one CSV member"):
        RahulReader(path, january_calendar).member_name()


@pytest.mark.parametrize(
    "row",
    [
        rahul_row(timestamp="2025-01-01 09:15:00"),        # naive timestamp
        rahul_row(timestamp="garbage"),
        rahul_row(option_type="XX"),
        rahul_row(strike_price="not-a-number"),
        rahul_row(strike_price="0"),
        rahul_row(volume="many"),
        rahul_row(high=1.0, low=5.0),                      # high below low
        rahul_row(open_=-5.0),                             # negative price
    ],
)
def test_malformed_rows_raise_in_strict_mode(make_rahul_zip, january_calendar, row):
    with pytest.raises(MalformedRowError):
        list(RahulReader(make_rahul_zip([row]), january_calendar).iter_bars())


def test_short_row_raises(make_rahul_zip, january_calendar):
    with pytest.raises(MalformedRowError, match="short row"):
        list(RahulReader(make_rahul_zip(["2025-01-01T03:45:00+00:00,1,ATM"]), january_calendar).iter_bars())


def test_non_strict_mode_counts_malformed_rows(make_rahul_zip, january_calendar):
    rows = [rahul_row(option_type="XX"), rahul_row(timestamp="2025-01-01T03:46:00+00:00")]
    reader = RahulReader(make_rahul_zip(rows), january_calendar, strict=False)
    bars = list(reader.iter_bars())
    assert len(bars) == 1
    assert reader.stats.rows_skipped_malformed == 1


def test_limit_stops_early_without_reading_the_rest(make_rahul_zip, january_calendar):
    rows = [
        rahul_row(timestamp=f"2025-01-01T03:{45 + i}:00+00:00") for i in range(10)
    ]
    reader = RahulReader(make_rahul_zip(rows), january_calendar)
    bars = list(reader.iter_bars(limit=3))
    assert len(bars) == 3
    assert reader.stats.rows_read == 3  # the remaining rows were never parsed


def test_reader_is_lazy(make_rahul_zip, january_calendar):
    """iter_bars must be a generator: nothing is read until it is consumed."""
    reader = RahulReader(make_rahul_zip([rahul_row()]), january_calendar)
    stream = reader.iter_bars()
    assert reader.stats.rows_read == 0
    next(stream)
    assert reader.stats.rows_read == 1


def test_no_duplicate_canonical_bars_in_a_clean_stream(make_rahul_zip, january_calendar):
    rows = [rahul_row(timestamp=f"2025-01-01T03:4{i}:00+00:00") for i in range(5, 10)]
    path = make_rahul_zip(rows)
    assert assert_no_duplicates(RahulReader(path, january_calendar).iter_bars()) == 5


def test_repeated_bar_is_detected_as_duplicate(make_rahul_zip, january_calendar):
    from data.errors import DuplicateBarError

    path = make_rahul_zip([rahul_row(), rahul_row(volume=5)])
    with pytest.raises(DuplicateBarError):
        assert_no_duplicates(RahulReader(path, january_calendar).iter_bars())


def test_raw_archive_is_never_modified(make_rahul_zip, january_calendar):
    path = make_rahul_zip([rahul_row()])
    before = path.stat().st_mtime_ns, path.read_bytes()
    list(RahulReader(path, january_calendar).iter_bars())
    assert (path.stat().st_mtime_ns, path.read_bytes()) == before
