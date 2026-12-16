"""The official NSE UDiFF parser, its provenance ledger, and its refusals."""

from __future__ import annotations

import csv
import hashlib
from datetime import date
from pathlib import Path

import pytest

from data.nse_udiff import (
    PARSER_VERSION,
    ExpiryListing,
    NseSourceError,
    Provenance,
    bhavcopy_url,
    cache_path_for,
    download_bhavcopy,
    parse_contract_rows,
    parse_expiry_listing,
    read_listing_cache,
    read_provenance,
    write_listing_cache,
    write_provenance,
)


# ------------------------------------------------------------------- parsing


def test_listing_is_the_sorted_distinct_nifty_index_option_expiries(make_udiff_zip, udiff_rows):
    payload = make_udiff_zip(udiff_rows)
    listing, member, rows = parse_expiry_listing(payload, date(2025, 1, 2))
    assert listing.expiries == (date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 16))
    assert listing.contract_counts == (2, 1, 1)
    assert rows == 4
    assert member.endswith(".csv")


def test_non_nifty_and_non_index_option_rows_are_excluded(make_udiff_zip):
    from tests.conftest import udiff_row

    payload = make_udiff_zip(
        [
            udiff_row("2025-01-02", "2025-01-02"),
            udiff_row("2025-01-02", "2025-01-30", symbol="BANKNIFTY"),
            udiff_row("2025-01-02", "2025-02-27", instrument="IDF"),
            udiff_row("2025-01-02", "2025-03-27", symbol="RELIANCE", instrument="STO"),
        ]
    )
    listing, _member, rows = parse_expiry_listing(payload, date(2025, 1, 2))
    assert listing.expiries == (date(2025, 1, 2),)
    assert rows == 1


def test_ranks_are_one_based_and_ascending(make_udiff_zip, udiff_rows):
    listing, _m, _r = parse_expiry_listing(make_udiff_zip(udiff_rows), date(2025, 1, 2))
    assert listing.nth(1) == date(2025, 1, 2)
    assert listing.nth(3) == date(2025, 1, 16)


def test_contract_rows_carry_official_daily_ohlc_volume_and_oi(make_udiff_zip):
    from tests.conftest import udiff_row

    payload = make_udiff_zip(
        [udiff_row("2025-01-02", "2025-01-09", strike=23500.0, option_type="PE",
                   open_=10.0, high=15.0, low=8.0, close=12.0,
                   open_interest=4242, volume=77)]
    )
    rows = parse_contract_rows(payload, date(2025, 1, 2))
    assert len(rows) == 1
    row = rows[0]
    assert (row.expiry_date, row.strike, row.option_type) == (date(2025, 1, 9), 23500.0, "PE")
    assert (row.high, row.low, row.open_interest, row.volume_contracts) == (15.0, 8.0, 4242, 77)


# ------------------------------------------------------------------ refusals


def test_schema_drift_is_a_hard_error(make_udiff_zip):
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("BhavCopy.csv", "TradDt,TckrSymb\n2025-01-02,NIFTY\n")
    with pytest.raises(NseSourceError, match="schema drift"):
        parse_expiry_listing(buffer.getvalue(), date(2025, 1, 2))


def test_a_file_for_the_wrong_trade_date_is_rejected(make_udiff_zip, udiff_rows):
    with pytest.raises(NseSourceError, match="declares TradDt"):
        parse_expiry_listing(make_udiff_zip(udiff_rows), date(2025, 1, 3))


def test_empty_nifty_section_is_rejected_not_treated_as_no_expiries(make_udiff_zip):
    from tests.conftest import udiff_row

    payload = make_udiff_zip([udiff_row("2025-01-02", "2025-01-30", symbol="BANKNIFTY")])
    with pytest.raises(NseSourceError, match="no NIFTY index-option rows"):
        parse_expiry_listing(payload, date(2025, 1, 2))


def test_divergent_actual_expiry_column_refuses_to_choose(make_udiff_zip):
    from tests.conftest import udiff_row

    payload = make_udiff_zip(
        [udiff_row("2025-01-02", "2025-01-09", actual_expiry="2025-01-10")]
    )
    with pytest.raises(NseSourceError, match="refusing to choose"):
        parse_expiry_listing(payload, date(2025, 1, 2))


@pytest.mark.parametrize(
    "expiries",
    [
        (date(2025, 1, 9), date(2025, 1, 2)),   # not ascending
        (date(2025, 1, 9), date(2025, 1, 9)),   # duplicate
        (date(2024, 12, 31),),                  # before the trade date
    ],
)
def test_malformed_listings_cannot_be_constructed(expiries):
    with pytest.raises(NseSourceError):
        ExpiryListing(date(2025, 1, 2), expiries, tuple(1 for _ in expiries))


def test_listing_rejects_mismatched_count_vector():
    with pytest.raises(NseSourceError, match="same length"):
        ExpiryListing(date(2025, 1, 2), (date(2025, 1, 9),), (1, 2))


# --------------------------------------------------------------- provenance


def test_url_shape_is_the_official_archive_path():
    url = bhavcopy_url(date(2026, 7, 24))
    assert url == (
        "https://nsearchives.nseindia.com/content/fo/"
        "BhavCopy_NSE_FO_0_0_0_20260724_F_0000.csv.zip"
    )


def test_a_404_is_recorded_as_not_a_trading_day_never_inferred(monkeypatch):
    import urllib.error
    import urllib.request

    def boom(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    payload, provenance = download_bhavcopy(date(2025, 8, 15), retries=1)
    assert payload is None
    assert provenance.status == "not_a_trading_day"
    assert provenance.http_status == 404
    assert provenance.sha256 is None


def test_transient_errors_retry_then_surface_as_http_error(monkeypatch):
    import urllib.error
    import urllib.request

    calls = []

    def boom(request, timeout=None):
        calls.append(1)
        raise urllib.error.URLError("connection reset")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    payload, provenance = download_bhavcopy(
        date(2025, 1, 2), retries=3, sleep=lambda _s: None
    )
    assert payload is None
    assert len(calls) == 3
    assert provenance.status == "http_error"


def test_successful_download_records_sha256_of_the_exact_bytes(monkeypatch, make_udiff_zip, udiff_rows):
    import urllib.request

    payload = make_udiff_zip(udiff_rows)

    class Response:
        status = 200

        def read(self):
            return payload

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Response())
    got, provenance = download_bhavcopy(date(2025, 1, 2))
    assert got == payload
    assert provenance.sha256 == hashlib.sha256(payload).hexdigest()
    assert provenance.bytes_downloaded == len(payload)
    assert provenance.parser_version == PARSER_VERSION
    assert provenance.report_id


def test_provenance_ledger_round_trips_and_sorts(tmp_path: Path):
    rows = [
        Provenance(date(2025, 1, 9), "u2", "r", 200, "t2", 10, "b", "m", PARSER_VERSION, "ok"),
        Provenance(date(2025, 1, 2), "u1", "r", 200, "t1", 10, "a", "m", PARSER_VERSION, "ok"),
    ]
    path = tmp_path / "prov.csv"
    assert write_provenance(path, rows) == 2
    back = read_provenance(path)
    assert [r["trade_date"] for r in back] == ["2025-01-02", "2025-01-09"]
    assert back[0]["sha256"] == "a"
    assert back[0]["parser_version"] == PARSER_VERSION


def test_provenance_write_is_atomic(tmp_path: Path):
    path = tmp_path / "prov.csv"
    write_provenance(path, [Provenance(date(2025, 1, 2), "u", "r", 200, "t", 1, "s", "m", "v", "ok")])
    assert not list(tmp_path.glob("*.tmp"))


# ------------------------------------------------------------ listing cache


def test_listing_cache_round_trips(tmp_path: Path):
    listing = ExpiryListing(
        date(2025, 1, 2), (date(2025, 1, 2), date(2025, 1, 9)), (198, 188)
    )
    path = cache_path_for(tmp_path, date(2025, 1, 2))
    write_listing_cache(path, listing)
    assert path.name == "nifty_expiry_listing_20250102.csv"
    assert read_listing_cache(path) == listing
    assert not list(tmp_path.glob("*.tmp"))


def test_listing_cache_rejects_broken_ranks(tmp_path: Path):
    path = tmp_path / "bad.csv"
    path.write_text(
        "trade_date,rank,expiry_date,contract_count\n"
        "2025-01-02,1,2025-01-02,1\n2025-01-02,3,2025-01-09,1\n",
        encoding="utf-8",
    )
    with pytest.raises(NseSourceError, match="ranks are not"):
        read_listing_cache(path)


# --------------------------------------------------------- independent re-check


def test_verify_passes_only_for_identical_bytes_and_listing(tmp_path, monkeypatch, make_udiff_zip, udiff_rows):
    import hashlib

    from data import nse_acquire
    from data.nse_udiff import parse_expiry_listing

    day = date(2025, 1, 2)
    payload = make_udiff_zip(udiff_rows)
    listing, member, rows = parse_expiry_listing(payload, day)
    cache = tmp_path / "cache"
    write_listing_cache(cache_path_for(cache, day), listing)
    ledger = tmp_path / "prov.csv"
    good_sha = hashlib.sha256(payload).hexdigest()

    def fake_download(d):
        return payload, Provenance(d, "u", "r", 200, "t", len(payload), good_sha, None, "v", "ok")

    monkeypatch.setattr(nse_acquire, "download_bhavcopy", fake_download)
    monkeypatch.setattr(nse_acquire.time, "sleep", lambda s: None)

    for ledger_sha, expected in ((good_sha, {"pass": 1, "fail": 0}), ("other", {"pass": 0, "fail": 1})):
        write_provenance(ledger, [Provenance(day, "u", "r", 200, "t", 1, ledger_sha, member, "v",
                                             "ok", rows, len(listing.expiries))])
        out = tmp_path / "verify.csv"
        counts = nse_acquire.verify(day, day, cache_dir=cache, provenance_csv=ledger, out_csv=out)
        assert {k: counts[k] for k in ("pass", "fail")} == expected
        assert out.exists()


def test_offline_import_uses_local_official_files_with_full_provenance(tmp_path, make_udiff_zip, udiff_rows):
    import hashlib

    from data import nse_acquire
    from data.nse_udiff import read_listing_cache, read_provenance

    day = date(2025, 1, 2)
    payload = make_udiff_zip(udiff_rows)
    import_dir = tmp_path / "official"
    import_dir.mkdir()
    (import_dir / "BhavCopy_NSE_FO_0_0_0_20250102_F_0000.csv.zip").write_bytes(payload)
    cache, ledger = tmp_path / "cache", tmp_path / "prov.csv"

    counts = nse_acquire.acquire(day, date(2025, 1, 3), cache_dir=cache, provenance_csv=ledger,
                                 import_dir=import_dir)
    # The missing 2025-01-03 file is an error, never silently a holiday.
    assert counts["ok"] == 1 and counts["http_error"] == 1 and counts["not_a_trading_day"] == 0
    rows = {r["trade_date"]: r for r in read_provenance(ledger)}
    assert rows["2025-01-02"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert "imported from local file" in rows["2025-01-02"]["detail"]
    assert rows["2025-01-03"]["status"] == "http_error"
    assert read_listing_cache(cache_path_for(cache, day)).expiries == (
        date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 16)
    )
