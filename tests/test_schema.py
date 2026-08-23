"""Canonical bar semantics: identity, tradeability, OHLC integrity, duplicates."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pytest

from data.errors import DuplicateBarError, MalformedRowError
from data.schema import (
    CanonicalBar,
    ContractId,
    SourceMeta,
    find_duplicate_bars,
    normalize_option_type,
    normalize_strike,
    validate_ohlc,
)
from data.timeutils import IST, ist_from_local, to_utc
from data.validation import StreamValidator, assert_no_duplicates


def make_bar(
    *,
    clock: time = time(9, 15),
    trade_date: date = date(2025, 1, 1),
    expiry_date: date = date(2025, 1, 2),
    strike: float = 23650.0,
    option_type: str = "CE",
    volume: int = 100,
    open_: float = 100.0,
    high: float = 105.0,
    low: float = 99.0,
    close: float = 101.0,
    strike_relative: str | None = None,
    source: str = "test",
) -> CanonicalBar:
    ist = ist_from_local(trade_date, clock)
    return CanonicalBar(
        timestamp_utc=to_utc(ist),
        timestamp_ist=ist,
        trade_date=trade_date,
        expiry_date=expiry_date,
        dte=(expiry_date - trade_date).days,
        strike=strike,
        option_type=option_type,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        open_interest=1000,
        spot=23600.0,
        source=source,
        tradeable=volume > 0,
        meta=SourceMeta(strike_relative=strike_relative),
    )


def test_contract_identity_is_expiry_strike_type():
    bar = make_bar()
    assert bar.contract_id == ContractId(date(2025, 1, 2), 23650.0, "CE")
    assert len(bar.contract_id) == 3


def test_identity_ignores_strike_relative_labels():
    """The same physical contract labelled ATM one day and ATM-3 another is one contract."""
    monday = make_bar(trade_date=date(2025, 1, 1), strike_relative="ATM")
    tuesday = make_bar(trade_date=date(2025, 1, 2), strike_relative="ATM-3", clock=time(10, 0))
    assert monday.meta.strike_relative != tuesday.meta.strike_relative
    assert monday.contract_id == tuesday.contract_id
    assert len({monday.contract_id, tuesday.contract_id}) == 1


def test_identity_separates_strike_expiry_and_right():
    base = make_bar()
    assert base.contract_id != make_bar(strike=23700.0).contract_id
    assert base.contract_id != make_bar(option_type="PE").contract_id
    assert base.contract_id != make_bar(expiry_date=date(2025, 1, 9)).contract_id


def test_strike_relative_is_not_a_canonical_field():
    row = make_bar(strike_relative="ATM+5").to_dict()
    assert "strike_relative" not in row
    assert row["meta_strike_relative"] == "ATM+5"


def test_zero_volume_is_not_tradeable():
    assert make_bar(volume=0).tradeable is False
    assert make_bar(volume=1).tradeable is True


def test_tradeable_flag_cannot_contradict_volume():
    ist = ist_from_local(date(2025, 1, 1), time(9, 15))
    with pytest.raises(MalformedRowError, match="tradeable"):
        CanonicalBar(
            timestamp_utc=to_utc(ist), timestamp_ist=ist, trade_date=date(2025, 1, 1),
            expiry_date=date(2025, 1, 2), dte=1, strike=23650.0, option_type="CE",
            open=1.0, high=1.0, low=1.0, close=1.0, volume=0, open_interest=0,
            spot=None, source="test", tradeable=True,
        )


def test_dte_matches_expiry_minus_trade_date():
    assert make_bar(trade_date=date(2025, 1, 1), expiry_date=date(2025, 1, 30)).dte == 29


@pytest.mark.parametrize(
    "kwargs",
    [
        {"high": 98.0},                                   # high below open/close
        {"low": 102.0},                                   # low above open/close
        {"high": 50.0, "low": 60.0},                      # high below low
        {"open_": -1.0, "low": -1.0},                     # negative price
    ],
)
def test_invalid_ohlc_is_rejected(kwargs):
    with pytest.raises(MalformedRowError):
        make_bar(**kwargs)


def test_zero_priced_bar_is_allowed():
    """Deep OTM options legitimately print at 0.0; that is not an integrity failure."""
    validate_ohlc(0.0, 0.0, 0.0, 0.0)


def test_expiry_before_trade_date_is_rejected():
    with pytest.raises(MalformedRowError, match="precedes trade date"):
        make_bar(trade_date=date(2025, 1, 10), expiry_date=date(2025, 1, 2))


def test_mismatched_timestamps_are_rejected():
    ist = ist_from_local(date(2025, 1, 1), time(9, 15))
    with pytest.raises(MalformedRowError, match="same instant"):
        CanonicalBar(
            timestamp_utc=to_utc(ist) + timedelta(minutes=1), timestamp_ist=ist,
            trade_date=date(2025, 1, 1), expiry_date=date(2025, 1, 2), dte=1,
            strike=23650.0, option_type="CE", open=1.0, high=1.0, low=1.0, close=1.0,
            volume=1, open_interest=0, spot=None, source="test", tradeable=True,
        )


def test_naive_timestamps_are_rejected():
    with pytest.raises(MalformedRowError, match="timezone-aware"):
        CanonicalBar(
            timestamp_utc=datetime(2025, 1, 1, 3, 45), timestamp_ist=datetime(2025, 1, 1, 9, 15),
            trade_date=date(2025, 1, 1), expiry_date=date(2025, 1, 2), dte=1,
            strike=23650.0, option_type="CE", open=1.0, high=1.0, low=1.0, close=1.0,
            volume=1, open_interest=0, spot=None, source="test", tradeable=True,
        )


def test_ist_timestamp_must_be_in_ist():
    ist = ist_from_local(date(2025, 1, 1), time(9, 15))
    with pytest.raises(MalformedRowError, match="Asia/Kolkata"):
        CanonicalBar(
            timestamp_utc=to_utc(ist), timestamp_ist=to_utc(ist), trade_date=date(2025, 1, 1),
            expiry_date=date(2025, 1, 2), dte=1, strike=23650.0, option_type="CE",
            open=1.0, high=1.0, low=1.0, close=1.0, volume=1, open_interest=0,
            spot=None, source="test", tradeable=True,
        )
    assert ist.tzinfo is IST


@pytest.mark.parametrize("raw,expected", [("ce", "CE"), (" pe ", "PE"), ("CALL", "CE"), ("put", "PE")])
def test_option_type_normalization(raw, expected):
    assert normalize_option_type(raw) == expected


@pytest.mark.parametrize("raw", ["XX", "", None, "CEE"])
def test_unknown_option_type_is_rejected(raw):
    with pytest.raises(MalformedRowError):
        normalize_option_type(raw)


def test_strike_normalization_and_rejection():
    assert normalize_strike("23650.0") == 23650.0
    assert normalize_strike(23650) == 23650.0
    for bad in ("abc", "0", "-50", None):
        with pytest.raises(MalformedRowError):
            normalize_strike(bad)


def test_duplicate_canonical_bars_are_detected():
    bar = make_bar()
    other_minute = make_bar(clock=time(9, 16))
    other_strike = make_bar(strike=23700.0)
    assert find_duplicate_bars([bar, other_minute, other_strike]) == []
    duplicates = find_duplicate_bars([bar, other_minute, bar])
    assert duplicates == [bar.bar_key]


def test_assert_no_duplicates_raises():
    bar = make_bar()
    assert assert_no_duplicates([bar, make_bar(clock=time(9, 16))]) == 2
    with pytest.raises(DuplicateBarError):
        assert_no_duplicates([bar, bar])


def test_same_minute_different_source_still_collides_on_contract_key():
    """Bar keys are source-agnostic on purpose: merging sources must dedupe."""
    a = make_bar(source="rahul")
    b = make_bar(source="senthil")
    assert a.bar_key == b.bar_key


def test_stream_validator_counts_zero_volume_and_contracts():
    bars = [make_bar(volume=0), make_bar(clock=time(9, 16)), make_bar(strike=23700.0)]
    report = StreamValidator().consume(bars)
    assert report.bars == 3
    assert report.zero_volume == 1
    assert report.tradeable == 2
    assert report.contracts == 2
    assert report.duplicate_keys == []
