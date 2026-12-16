"""The bundled NIFTY index minute bars, and the spot-join policy."""

from __future__ import annotations

import zipfile
from datetime import date, time
from pathlib import Path

import pytest

from data.errors import MalformedRowError, SchemaError
from data.schema import SourceMeta
from data.senthil_reader import SenthilReader
from data.spot_index import (
    SPOT_SOURCE_INDEX,
    SPOT_SOURCE_MISSING,
    SpotIndex,
)

INDEX_HEADER = "datetime,open,high,low,close,volume"


def index_rows(day: str = "2024-04-01", minutes: int = 5, start: int = 15) -> list[str]:
    out = []
    for i in range(minutes):
        close = 22000.0 + i
        out.append(f"{day} 09:{start + i:02d},{close - 1},{close + 2},{close - 3},{close},0")
    return out


@pytest.fixture
def make_index_zip(tmp_path: Path):
    def _make(members: dict[str, list[str]], header: str = INDEX_HEADER) -> Path:
        path = tmp_path / "senthil_index.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, rows in members.items():
                archive.writestr(name, "\n".join([header, *rows]) + "\n")
        return path

    return _make


# ------------------------------------------------------------------- audit


def test_audit_measures_rows_days_and_bars_per_day(make_index_zip):
    path = make_index_zip(
        {
            "2024/2024Nifty/Nifty-2024APR.csv": index_rows("2024-04-01", 5)
            + index_rows("2024-04-02", 5)
        }
    )
    index, report = SpotIndex.audit(path)
    assert report.rows == 10
    assert report.days == 2
    assert report.bars_per_day_histogram == {5: 2}
    assert report.duplicate_minutes == 0
    assert report.invalid_ohlc == 0
    assert report.outside_session == 0
    assert report.clean
    assert len(index) == 10


def test_duplicate_minutes_are_counted_not_repaired(make_index_zip):
    rows = index_rows("2024-04-01", 3)
    path = make_index_zip({"2024/2024Nifty/a.csv": rows + rows[:1]})
    _index, report = SpotIndex.audit(path)
    assert report.duplicate_minutes == 1
    assert report.duplicate_examples
    assert not report.clean


def test_ohlc_violations_are_counted(make_index_zip):
    path = make_index_zip(
        {"2024/2024Nifty/a.csv": ["2024-04-01 09:15,100,90,95,99,0"]}
    )
    _index, report = SpotIndex.audit(path)
    assert report.invalid_ohlc == 1
    assert not report.clean


def test_rows_outside_the_nse_session_are_counted(make_index_zip):
    path = make_index_zip(
        {"2024/2024Nifty/a.csv": ["2024-04-01 08:59,100,101,99,100,0"]}
    )
    _index, report = SpotIndex.audit(path)
    assert report.outside_session == 1
    assert not report.clean


def test_schema_drift_is_a_hard_error(make_index_zip):
    path = make_index_zip({"2024/2024Nifty/a.csv": ["x"]}, header="datetime,close")
    with pytest.raises(SchemaError, match="unexpected index header"):
        SpotIndex.audit(path)


def test_unparseable_stamp_is_a_hard_error(make_index_zip):
    path = make_index_zip({"2024/2024Nifty/a.csv": ["not-a-date,1,1,1,1,0"]})
    with pytest.raises(MalformedRowError, match="unparseable index stamp"):
        SpotIndex.audit(path)


# -------------------------------------------------------------------- join


def test_lookup_is_exact_minute_only():
    index = SpotIndex({(date(2024, 4, 1), time(9, 15)): 22000.0})
    assert index.close_at(date(2024, 4, 1), time(9, 15)) == 22000.0
    assert index.close_at(date(2024, 4, 1), time(9, 16)) is None
    assert index.close_at(date(2024, 4, 2), time(9, 15)) is None


def test_a_gap_is_never_forward_filled():
    """The minute after a known bar must not inherit that bar's close."""
    index = SpotIndex(
        {
            (date(2024, 4, 1), time(9, 15)): 22000.0,
            (date(2024, 4, 1), time(9, 17)): 22010.0,
        }
    )
    assert index.close_at(date(2024, 4, 1), time(9, 16)) is None


def test_seconds_are_ignored_but_minutes_are_not():
    index = SpotIndex({(date(2024, 4, 1), time(9, 15)): 22000.0})
    assert index.close_at(date(2024, 4, 1), time(9, 15, 45)) == 22000.0


# ----------------------------------------------- integration with the reader


def _senthil_zip(tmp_path: Path, option_rows: list[str], index_rows_: list[str]) -> Path:
    path = tmp_path / "senthil.zip"
    header = "datetime,strike_price,right,open,high,low,close,open_interest,volume"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "2024/2024APR/NIFTY-02MAY24-01APR24.csv",
            "\n".join([header, *option_rows]) + "\n",
        )
        archive.writestr(
            "2024/2024Nifty/Nifty-2024APR.csv",
            "\n".join([INDEX_HEADER, *index_rows_]) + "\n",
        )
    return path


def test_reader_without_a_spot_index_keeps_phase1_behaviour(tmp_path: Path):
    path = _senthil_zip(
        tmp_path,
        ["09:15,23000,CE,100,105,99,101,500,10"],
        index_rows("2024-04-01", 3),
    )
    bars = list(SenthilReader(path).iter_bars("2024/2024APR/NIFTY-02MAY24-01APR24.csv"))
    assert bars[0].spot is None
    assert bars[0].meta.spot_source is None


def test_reader_joins_spot_on_trade_date_plus_exact_minute(tmp_path: Path):
    path = _senthil_zip(
        tmp_path,
        ["09:15,23000,CE,100,105,99,101,500,10", "09:16,23000,CE,101,106,100,102,500,5"],
        index_rows("2024-04-01", 3),
    )
    index, _report = SpotIndex.audit(path)
    reader = SenthilReader(path, spot_index=index)
    bars = list(reader.iter_bars("2024/2024APR/NIFTY-02MAY24-01APR24.csv"))
    assert [b.spot for b in bars] == [22000.0, 22001.0]
    assert {b.meta.spot_source for b in bars} == {SPOT_SOURCE_INDEX}
    assert (reader.spot_joined, reader.spot_missing) == (2, 0)


def test_a_missing_index_minute_yields_a_labelled_null_and_keeps_the_bar(tmp_path: Path):
    path = _senthil_zip(
        tmp_path,
        ["09:15,23000,CE,100,105,99,101,500,10", "09:30,23000,CE,101,106,100,102,500,5"],
        index_rows("2024-04-01", 3),  # 09:15..09:17 only
    )
    index, _report = SpotIndex.audit(path)
    reader = SenthilReader(path, spot_index=index)
    bars = list(reader.iter_bars("2024/2024APR/NIFTY-02MAY24-01APR24.csv"))
    assert len(bars) == 2, "a missing spot must not drop the bar"
    assert bars[1].spot is None
    assert bars[1].meta.spot_source == SPOT_SOURCE_MISSING
    assert (reader.spot_joined, reader.spot_missing) == (1, 1)
    # ...and the neighbouring value was NOT carried forward.
    assert bars[1].spot != bars[0].spot


def test_spot_source_label_is_metadata_not_identity(tmp_path: Path):
    from data.schema import CanonicalBar

    assert "spot_source" in SourceMeta.__slots__
    assert "spot_source" not in CanonicalBar.__slots__
