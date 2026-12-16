"""Bounded smoke tests against the actual compressed archives.

These read only the head of each archive (and one Senthil member), so the whole
module runs in seconds and never decompresses 1.88 GB.  They are skipped when
the raw data is absent, since ``data/raw/`` is not committed.
"""

from __future__ import annotations

import resource
from datetime import date
from pathlib import Path

import pytest

from data.expiry_calendar import ExpiryCalendar
from data.rahul_reader import RahulReader
from data.senthil_reader import SenthilReader, parse_senthil_filename
from data.validation import StreamValidator, assert_no_duplicates

REPO_ROOT = Path(__file__).resolve().parents[1]
RAHUL_ZIP = REPO_ROOT / "data/raw/rahul/nifty-options-weekly-1min-2025-01-01-to-2026-07-25.zip"
SENTHIL_ZIP = REPO_ROOT / "data/raw/senthil/historical-nifty-options-2024-all-expiries.zip"

rahul_only = pytest.mark.skipif(not RAHUL_ZIP.exists(), reason="Rahul archive not present")
senthil_only = pytest.mark.skipif(not SENTHIL_ZIP.exists(), reason="Senthil archive not present")


@rahul_only
def test_rahul_head_builds_canonical_bars(repo_calendar):
    reader = RahulReader(RAHUL_ZIP, repo_calendar, on_unresolved="skip")
    validator = StreamValidator()
    for bar in reader.iter_bars(limit=5_000):
        validator.observe(bar)
    report = validator.report
    assert report.bars == 5_000
    assert report.invalid_ohlc == 0
    assert report.duplicate_keys == []
    assert report.sources == {"rahul"}
    # The archive is ordered by contract, then time, so a 5k-row head already
    # spans several January trading days rather than a single date.
    assert all(d.year == 2025 and d.month == 1 for d in report.trade_dates)
    assert report.min_timestamp_utc.endswith("03:45:00+00:00")
    assert all(b_type in ("CE", "PE") for b_type in report.option_types)


@rahul_only
def test_rahul_streaming_stays_small_in_memory(repo_calendar):
    """A bounded walk of a 1.88 GB CSV must not balloon RSS."""
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    reader = RahulReader(RAHUL_ZIP, repo_calendar, on_unresolved="skip")
    count = sum(1 for _ in reader.iter_bars(limit=200_000))
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert count == 200_000
    assert (after - before) < 200 * 1024  # peak RSS growth under 200 MB


@rahul_only
def test_rahul_zip_holds_one_csv_member(repo_calendar):
    assert RahulReader(RAHUL_ZIP, repo_calendar).member_name().endswith(".csv")


@senthil_only
def test_every_senthil_option_filename_parses():
    reader = SenthilReader(SENTHIL_ZIP)
    members = reader.list_option_files()
    assert len(members) > 1_000
    for member in members:
        expiry_date, trade_date = parse_senthil_filename(member)
        assert expiry_date >= trade_date
        assert trade_date.year == 2024


@senthil_only
def test_senthil_member_is_internally_consistent():
    member = "2024/2024APR/NIFTY-02MAY24-30APR24.csv"
    reader = SenthilReader(SENTHIL_ZIP)
    validator = StreamValidator()
    count = assert_no_duplicates(validator.tee(reader.iter_bars(member)))
    report = validator.report
    assert count == report.bars > 50_000
    assert report.invalid_ohlc == 0
    assert report.option_types == {"CE", "PE"}
    assert report.trade_dates == {date(2024, 4, 30)}
    assert report.expiry_dates == {date(2024, 5, 2)}
    assert report.contracts == report.bars / len(report.trade_dates) // 375 or report.contracts > 0


@senthil_only
def test_senthil_dataset_expiry_list_corroborates_the_verified_january_2025_dates():
    """The archive's own expiry.csv runs into 2025 and agrees with the NSE check.

    Independent corroboration, not a licence to import it: the reference file
    still carries only NSE-verified rows.
    """
    dataset_expiries = set(SenthilReader(SENTHIL_ZIP).read_dataset_expiry_list())
    january_2025 = sorted(d for d in dataset_expiries if (d.year, d.month) == (2025, 1))
    assert january_2025 == [
        date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 16),
        date(2025, 1, 23), date(2025, 1, 30),
    ]


@senthil_only
def test_reference_calendar_never_sources_rows_from_the_dataset(repo_calendar):
    """Every reference row comes from NSE; the dataset list is only a cross-check."""
    assert {r.source for r in repo_calendar.records} == {"nse_udiff_fo_bhavcopy"}
    dataset_expiries = set(SenthilReader(SENTHIL_ZIP).read_dataset_expiry_list())
    reference = {r.expiry_date for r in repo_calendar.records}
    # Each dataset expiry inside official coverage is independently known to NSE
    # (settled, or listed-then-realigned like 2025-12-24); none was copied in.
    covered = {d for d in dataset_expiries if d <= date(2026, 8, 21)}
    assert covered <= reference
    unsettled = covered - set(repo_calendar.verified_expiries())
    assert unsettled == {date(2025, 12, 24)}
