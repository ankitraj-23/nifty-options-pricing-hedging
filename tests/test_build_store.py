"""The two builders: pre-flight fail-closed, reject accounting, immutability."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pytest

from data.build_store import build_rahul, build_senthil, preflight_rahul  # noqa: F401
from data.canonical_store import read_manifest
from data.errors import InsufficientCalendarError
from data.expiry_calendar import ListedExpiryCalendar, TradeDateListing
from data.processed_audit import audit_store, check_expiry_code_consistency
from data.rahul_reader import RahulReader
from data.senthil_reader import SenthilReader

from tests.conftest import rahul_row


def _listings_csv(tmp_path: Path, rows: list[tuple[str, list[str]]]) -> Path:
    path = tmp_path / "listings.csv"
    lines = ["trade_date,rank,expiry_date,contract_count"]
    for trade_date, expiries in rows:
        for rank, expiry in enumerate(expiries, start=1):
            lines.append(f"{trade_date},{rank},{expiry},10")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _trade_dates_csv(tmp_path: Path, rows: dict[str, str]) -> Path:
    path = tmp_path / "trade_dates.csv"
    lines = ["trade_date,expiry_codes"] + [f"{d},{c}" for d, c in rows.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _official_dir(tmp_path: Path, days=("2025-01-01",), expiries=("2025-01-02", "2025-01-09", "2025-01-16"),
                  strikes=(23000.0, 23050.0, 23650.0)) -> Path:
    """Cached official contract lists (the build never downloads)."""
    directory = tmp_path / "official"
    directory.mkdir(exist_ok=True)
    header = ("trade_date,expiry_date,actual_expiry_date,strike,option_type,open,high,low,close,"
              "open_interest,volume_contracts")
    for day in days:
        lines = [header] + [
            f"{day},{e},{e},{k:g},{o},1,1,1,1,1,1" for e in expiries for k in strikes for o in ("CE", "PE")
        ]
        (directory / f"nifty_contracts_{day.replace('-', '')}.csv").write_text("\n".join(lines) + "\n")
    return directory


def _build(tmp_path: Path, **kwargs):
    kwargs.setdefault("official_dir", _official_dir(tmp_path))
    return build_rahul(**kwargs)


# ----------------------------------------------------------------- preflight


def test_preflight_passes_when_every_pair_resolves():
    calendar = ListedExpiryCalendar(
        [TradeDateListing(date(2025, 1, 1),
                          (date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 16)), (1, 2, 3))]
    )
    result = preflight_rahul(calendar, {date(2025, 1, 1): {1, 2, 3}})
    assert result["passed"]


def test_preflight_reports_the_exact_unresolvable_pairs():
    calendar = ListedExpiryCalendar(
        [TradeDateListing(date(2025, 1, 1), (date(2025, 1, 2), date(2025, 1, 9)), (1, 2))]
    )
    result = preflight_rahul(calendar, {date(2025, 1, 1): {1, 2, 3}})
    assert not result["passed"]
    assert result["unresolvable_trade_date_code_pairs"] == [("2025-01-01", 3)]


def test_preflight_flags_a_trade_date_with_no_listing_at_all():
    calendar = ListedExpiryCalendar([])
    result = preflight_rahul(calendar, {date(2025, 1, 1): {1}})
    assert result["trade_dates_without_official_listing"] == ["2025-01-01"]


def test_build_refuses_to_start_when_preflight_fails(tmp_path: Path, make_rahul_zip):
    zip_path = make_rahul_zip([rahul_row(expiry_code=3)])
    listings = _listings_csv(tmp_path, [("2025-01-01", ["2025-01-02"])])
    trade_dates = _trade_dates_csv(tmp_path, {"2025-01-01": "3"})
    with pytest.raises(SystemExit, match="FAIL-CLOSED"):
        _build(
            tmp_path,
            zip_path=zip_path,
            listings_csv=listings,
            trade_dates_csv=trade_dates,
            out_root=tmp_path / "store",
        )
    assert not (tmp_path / "store").exists()


# --------------------------------------------------------------- rahul build


def test_rahul_build_writes_partitions_and_reconciles(tmp_path: Path, make_rahul_zip):
    rows = [
        rahul_row(timestamp="2025-01-01T03:45:00+00:00", expiry_code=1, strike_price=23000.0),
        rahul_row(timestamp="2025-01-01T03:46:00+00:00", expiry_code=2, strike_price=23000.0),
        rahul_row(timestamp="2025-01-01T03:47:00+00:00", expiry_code=3, strike_price=23050.0),
    ]
    zip_path = make_rahul_zip(rows)
    listings = _listings_csv(
        tmp_path, [("2025-01-01", ["2025-01-02", "2025-01-09", "2025-01-16"])]
    )
    trade_dates = _trade_dates_csv(tmp_path, {"2025-01-01": "1 2 3"})
    out = tmp_path / "store"
    manifest = _build(
        tmp_path,
        zip_path=zip_path, listings_csv=listings, trade_dates_csv=trade_dates, out_root=out
    )
    assert manifest["rows"] == 3
    assert manifest["partitions"] == 1
    assert manifest["rows_reconcile"] is True
    assert manifest["expiry_authority"] == "nse_udiff_fo_bhavcopy"
    assert manifest["on_unresolved_policy"] == "raise"

    audit = audit_store(out)
    calendar = ListedExpiryCalendar.from_csv(listings)
    assert check_expiry_code_consistency(audit, calendar)["passed"]
    assert audit.expiry_dates == {date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 16)}


def test_malformed_rows_are_classified_never_silently_dropped(tmp_path: Path, make_rahul_zip):
    good = rahul_row(timestamp="2025-01-01T03:45:00+00:00")
    bad_ohlc = rahul_row(timestamp="2025-01-01T03:46:00+00:00", high=1.0, low=500.0)
    bad_number = rahul_row(timestamp="2025-01-01T03:47:00+00:00", volume="abc")
    zip_path = make_rahul_zip([good, bad_ohlc, bad_number])
    listings = _listings_csv(tmp_path, [("2025-01-01", ["2025-01-02", "2025-01-09", "2025-01-16"])])
    trade_dates = _trade_dates_csv(tmp_path, {"2025-01-01": "1"})
    manifest = _build(
        tmp_path,
        zip_path=zip_path,
        listings_csv=listings,
        trade_dates_csv=trade_dates,
        out_root=tmp_path / "store",
    )
    rejects = manifest["rejects"]
    assert rejects["total_rejected"] == 2
    assert set(rejects["by_reason"]) == {"ohlc_violation", "bad_numeric"}
    assert all(rejects["samples"][reason] for reason in rejects["by_reason"])
    assert manifest["rows"] == 1
    assert manifest["rows_reconcile"] is True
    assert (tmp_path / "store" / "_rejects.json").exists()


def test_zero_volume_bars_are_kept_and_marked_not_tradeable(tmp_path: Path, make_rahul_zip):
    zip_path = make_rahul_zip(
        [rahul_row(timestamp="2025-01-01T03:45:00+00:00", volume=0, high=101.0, low=101.0,
                   open_=101.0, close=101.0)]
    )
    listings = _listings_csv(tmp_path, [("2025-01-01", ["2025-01-02", "2025-01-09", "2025-01-16"])])
    trade_dates = _trade_dates_csv(tmp_path, {"2025-01-01": "1"})
    out = tmp_path / "store"
    _build(tmp_path, zip_path=zip_path, listings_csv=listings, trade_dates_csv=trade_dates, out_root=out)
    audit = audit_store(out)
    assert audit.rows == 1
    assert audit.zero_volume == 1
    assert audit.tradeable_mismatches == 0


def test_supplied_iv_of_zero_becomes_null_metadata(tmp_path: Path, make_rahul_zip):
    zip_path = make_rahul_zip([rahul_row(timestamp="2025-01-01T03:45:00+00:00", iv=0.0)])
    listings = _listings_csv(tmp_path, [("2025-01-01", ["2025-01-02", "2025-01-09", "2025-01-16"])])
    trade_dates = _trade_dates_csv(tmp_path, {"2025-01-01": "1"})
    out = tmp_path / "store"
    _build(tmp_path, zip_path=zip_path, listings_csv=listings, trade_dates_csv=trade_dates, out_root=out)
    assert audit_store(out).null_source_iv == 1


# --------------------------------------------------------------- immutability


def _digest(path: Path) -> tuple[str, int, float]:
    stat = path.stat()
    return hashlib.sha256(path.read_bytes()).hexdigest(), stat.st_size, stat.st_mtime


def test_the_rahul_archive_is_not_modified_by_a_build(tmp_path: Path, make_rahul_zip):
    zip_path = make_rahul_zip([rahul_row(timestamp="2025-01-01T03:45:00+00:00")])
    before = _digest(zip_path)
    listings = _listings_csv(tmp_path, [("2025-01-01", ["2025-01-02", "2025-01-09", "2025-01-16"])])
    trade_dates = _trade_dates_csv(tmp_path, {"2025-01-01": "1"})
    _build(
        tmp_path,
        zip_path=zip_path, listings_csv=listings, trade_dates_csv=trade_dates,
        out_root=tmp_path / "store",
    )
    assert _digest(zip_path) == before


def test_the_build_never_extracts_the_archive(tmp_path: Path, make_rahul_zip):
    """No member of the ZIP may ever appear as a file on disk."""
    import zipfile

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    built = make_rahul_zip([rahul_row(timestamp="2025-01-01T03:45:00+00:00")])
    zip_path = raw_dir / built.name
    zip_path.write_bytes(built.read_bytes())
    with zipfile.ZipFile(zip_path) as archive:
        members = {Path(n).name for n in archive.namelist()}

    listings = _listings_csv(tmp_path, [("2025-01-01", ["2025-01-02", "2025-01-09", "2025-01-16"])])
    trade_dates = _trade_dates_csv(tmp_path, {"2025-01-01": "1"})
    _build(
        tmp_path,
        zip_path=zip_path, listings_csv=listings, trade_dates_csv=trade_dates,
        out_root=tmp_path / "store",
    )
    on_disk = {p.name for p in tmp_path.rglob("*") if p.is_file()}
    assert members.isdisjoint(on_disk)
    assert [p.name for p in raw_dir.iterdir()] == [zip_path.name]
