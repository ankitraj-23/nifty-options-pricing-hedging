"""Senthil streaming reader: filename semantics, row/date agreement, integrity."""

from __future__ import annotations

from datetime import date

import pytest

from data.errors import MalformedFilenameError, MalformedRowError, SchemaError
from data.senthil_reader import (
    SenthilReader,
    parse_ddmmmyy,
    parse_senthil_filename,
)
from data.validation import assert_no_duplicates
from tests.conftest import senthil_row

MEMBER = "2024/2024APR/NIFTY-02MAY24-30APR24.csv"


# ------------------------------------------------------------ filename parsing


def test_filename_splits_into_expiry_then_trade_date():
    assert parse_senthil_filename(MEMBER) == (date(2024, 5, 2), date(2024, 4, 30))


def test_filename_parsing_ignores_directory_prefix():
    bare = parse_senthil_filename("NIFTY-02MAY24-30APR24.csv")
    assert bare == parse_senthil_filename(MEMBER)


@pytest.mark.parametrize(
    "name,expiry,trade",
    [
        ("NIFTY-04JAN24-01JAN24.csv", date(2024, 1, 4), date(2024, 1, 1)),
        ("NIFTY-26DEC24-26JUN24.csv", date(2024, 12, 26), date(2024, 6, 26)),
        ("NIFTY-26JUN25-19APR24.csv", date(2025, 6, 26), date(2024, 4, 19)),
        ("NIFTY-14NOV24-14NOV24.csv", date(2024, 11, 14), date(2024, 11, 14)),
    ],
)
def test_real_filename_shapes(name, expiry, trade):
    assert parse_senthil_filename(name) == (expiry, trade)


@pytest.mark.parametrize("token,expected", [("02MAY24", date(2024, 5, 2)), ("31OCT24", date(2024, 10, 31))])
def test_ddmmmyy_tokens(token, expected):
    assert parse_ddmmmyy(token) == expected


@pytest.mark.parametrize(
    "name",
    [
        "Nifty-2024APR.csv",                 # the bundled index files
        "NIFTY-02MAY24.csv",                 # missing a date
        "BANKNIFTY-02MAY24-30APR24.csv",     # wrong instrument
        "NIFTY-2024-05-02-2024-04-30.csv",   # wrong date format
        "NIFTY-32MAY24-30APR24.csv",         # impossible day
        "NIFTY-02XXX24-30APR24.csv",         # impossible month
        "expiry.csv",
    ],
)
def test_bad_filenames_are_rejected(name):
    with pytest.raises(MalformedFilenameError):
        parse_senthil_filename(name)


def test_expiry_before_trade_date_in_filename_is_rejected():
    with pytest.raises(MalformedFilenameError, match="before trade date"):
        parse_senthil_filename("NIFTY-01APR24-30APR24.csv")


# ------------------------------------------------------------------- bars


def test_reads_a_bar_end_to_end(make_senthil_zip):
    path = make_senthil_zip({MEMBER: [senthil_row()]})
    (bar,) = list(SenthilReader(path).iter_bars(MEMBER))
    assert bar.source == "senthil"
    assert bar.trade_date == date(2024, 4, 30)
    assert bar.expiry_date == date(2024, 5, 2)
    assert bar.dte == 2
    assert bar.timestamp_ist.strftime("%Y-%m-%d %H:%M") == "2024-04-30 09:15"
    assert bar.timestamp_utc.strftime("%Y-%m-%d %H:%M") == "2024-04-30 03:45"
    assert bar.spot is None                      # no spot column in this source
    assert bar.meta.source_iv is None            # no IV column in this source
    assert bar.meta.source_file == MEMBER


def test_row_clock_is_anchored_to_the_filename_trade_date(make_senthil_zip):
    rows = [senthil_row(clock="09:15"), senthil_row(clock="15:29")]
    bars = list(SenthilReader(make_senthil_zip({MEMBER: rows})).iter_bars(MEMBER))
    assert [b.trade_date for b in bars] == [date(2024, 4, 30)] * 2
    assert [b.timestamp_ist.strftime("%H:%M") for b in bars] == ["09:15", "15:29"]


def test_full_datetime_row_must_agree_with_the_filename(make_senthil_zip):
    good = make_senthil_zip({MEMBER: [senthil_row(clock="2024-04-30 09:15")]})
    (bar,) = list(SenthilReader(good).iter_bars(MEMBER))
    assert bar.trade_date == date(2024, 4, 30)

    bad = make_senthil_zip({MEMBER: [senthil_row(clock="2024-04-29 09:15")]})
    with pytest.raises(MalformedRowError, match="disagrees with filename trade date"):
        list(SenthilReader(bad).iter_bars(MEMBER))


def test_out_of_session_rows_are_rejected(make_senthil_zip):
    path = make_senthil_zip({MEMBER: [senthil_row(clock="15:45")]})
    with pytest.raises(MalformedRowError, match="outside the NSE session"):
        list(SenthilReader(path).iter_bars(MEMBER))
    relaxed = list(SenthilReader(path, enforce_session=False).iter_bars(MEMBER))
    assert relaxed[0].timestamp_ist.strftime("%H:%M") == "15:45"


def test_zero_volume_is_flagged_not_dropped(make_senthil_zip):
    rows = [senthil_row(volume=0), senthil_row(clock="09:16", volume=10)]
    bars = list(SenthilReader(make_senthil_zip({MEMBER: rows})).iter_bars(MEMBER))
    assert [b.tradeable for b in bars] == [False, True]


def test_ce_and_pe_at_one_strike_are_distinct_contracts(make_senthil_zip):
    rows = [senthil_row(right="CE"), senthil_row(right="PE")]
    bars = list(SenthilReader(make_senthil_zip({MEMBER: rows})).iter_bars(MEMBER))
    assert len({b.contract_id for b in bars}) == 2
    assert {b.option_type for b in bars} == {"CE", "PE"}


def test_no_duplicate_canonical_bars(make_senthil_zip):
    rows = [senthil_row(clock=f"09:1{i}", strike_price=23650 + 50 * i) for i in range(5, 9)]
    path = make_senthil_zip({MEMBER: rows})
    assert assert_no_duplicates(SenthilReader(path).iter_bars(MEMBER)) == 4


@pytest.mark.parametrize(
    "row",
    [
        senthil_row(clock=""),
        senthil_row(clock="9-15"),
        senthil_row(right="XX"),
        senthil_row(strike_price="abc"),
        senthil_row(volume="lots"),
        senthil_row(high=1.0, low=9.0),
        senthil_row(close=-3.0),
    ],
)
def test_malformed_rows_raise(make_senthil_zip, row):
    with pytest.raises(MalformedRowError):
        list(SenthilReader(make_senthil_zip({MEMBER: [row]})).iter_bars(MEMBER))


def test_non_strict_mode_counts_instead_of_raising(make_senthil_zip):
    rows = [senthil_row(right="XX"), senthil_row(clock="09:16")]
    reader = SenthilReader(make_senthil_zip({MEMBER: rows}), strict=False)
    bars = list(reader.iter_bars(MEMBER))
    assert len(bars) == 1
    assert reader.rows_skipped_malformed == 1


def test_bad_header_is_rejected(make_senthil_zip):
    path = make_senthil_zip({MEMBER: ["09:15,1"]}, header="datetime,close")
    with pytest.raises(SchemaError, match="unexpected header"):
        list(SenthilReader(path).iter_bars(MEMBER))


def test_inventory_separates_option_index_and_reference_members(make_senthil_zip):
    path = make_senthil_zip(
        {
            MEMBER: [senthil_row()],
            "2024/2024APR/NIFTY-04APR24-01APR24.csv": [senthil_row()],
            "2024/2024Nifty/Nifty-2024APR.csv": [senthil_row()],
        }
    )
    reader = SenthilReader(path)
    assert reader.list_option_files() == [
        "2024/2024APR/NIFTY-02MAY24-30APR24.csv",
        "2024/2024APR/NIFTY-04APR24-01APR24.csv",
    ]
    assert reader.list_index_files() == ["2024/2024Nifty/Nifty-2024APR.csv"]
    assert reader.expiry_dates_from_filenames() == [date(2024, 4, 4), date(2024, 5, 2)]


def test_iter_all_bars_walks_every_member(make_senthil_zip):
    path = make_senthil_zip(
        {
            MEMBER: [senthil_row(), senthil_row(clock="09:16")],
            "2024/2024APR/NIFTY-04APR24-01APR24.csv": [senthil_row()],
        }
    )
    bars = list(SenthilReader(path).iter_all_bars())
    assert len(bars) == 3
    assert {b.expiry_date for b in bars} == {date(2024, 5, 2), date(2024, 4, 4)}
    assert len(list(SenthilReader(path).iter_all_bars(limit=2))) == 2


def test_dataset_expiry_list_is_read_but_kept_separate(make_senthil_zip):
    """The archive's own expiry.csv is evidence, not verified reference data."""
    import zipfile

    path = make_senthil_zip({MEMBER: [senthil_row()]})
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("2024/expiry.csv", "ExpiryDate\n04JAN24\n02MAY24\n")
    reader = SenthilReader(path)
    assert reader.read_dataset_expiry_list() == [date(2024, 1, 4), date(2024, 5, 2)]
    assert "2024/expiry.csv" not in reader.list_option_files()
