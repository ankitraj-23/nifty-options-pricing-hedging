"""Shared fixtures: tiny synthetic archives that mirror the real sources.

Tests never touch ``data/raw/`` -- they build miniature ZIPs with the exact
headers and quirks of each vendor so the readers are exercised end to end
without a 1.88 GB dependency.
"""

from __future__ import annotations

import zipfile
from datetime import date
from pathlib import Path

import pytest

from data.expiry_calendar import CoverageWindow, ExpiryCalendar, ExpiryRecord

RAHUL_HEADER = (
    "timestamp,expiry_code,strike_relative,option_type,open,high,low,close,"
    "iv,volume,strike_price,oi,spot_price,from_date,to_date"
)
SENTHIL_HEADER = "datetime,strike_price,right,open,high,low,close,open_interest,volume"


def rahul_row(
    timestamp: str = "2025-01-01T03:45:00+00:00",
    expiry_code: int = 1,
    strike_relative: str = "ATM",
    option_type: str = "CE",
    open_: float = 100.0,
    high: float = 105.0,
    low: float = 99.0,
    close: float = 101.0,
    iv: float = 12.5,
    volume: int = 750,
    strike_price: float = 23650.0,
    oi: int = 11250,
    spot_price: float = 23649.55,
) -> str:
    return (
        f"{timestamp},{expiry_code},{strike_relative},{option_type},{open_},{high},{low},"
        f"{close},{iv},{volume},{strike_price},{oi},{spot_price},2025-01-01,2025-01-31"
    )


def senthil_row(
    clock: str = "09:15",
    strike_price: float = 23650.0,
    right: str = "CE",
    open_: float = 100.0,
    high: float = 105.0,
    low: float = 99.0,
    close: float = 101.0,
    open_interest: int = 5000,
    volume: int = 250,
) -> str:
    return (
        f"{clock},{strike_price},{right},{open_},{high},{low},{close},{open_interest},{volume}"
    )


@pytest.fixture
def make_rahul_zip(tmp_path: Path):
    def _make(rows: list[str], header: str = RAHUL_HEADER, name: str = "rahul.zip") -> Path:
        path = tmp_path / name
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("dhan_historical_options_1min.csv", "\n".join([header, *rows]) + "\n")
        return path

    return _make


@pytest.fixture
def make_senthil_zip(tmp_path: Path):
    def _make(
        members: dict[str, list[str]],
        header: str = SENTHIL_HEADER,
        name: str = "senthil.zip",
    ) -> Path:
        path = tmp_path / name
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            for member, rows in members.items():
                archive.writestr(member, "\n".join([header, *rows]) + "\n")
        return path

    return _make


@pytest.fixture
def january_calendar() -> ExpiryCalendar:
    """Verified January-2025 expiries with a matching coverage window."""
    dates = [date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 16), date(2025, 1, 23),
             date(2025, 1, 30)]
    return ExpiryCalendar(
        [ExpiryRecord(d, "test", True) for d in dates],
        [CoverageWindow(date(2025, 1, 1), date(2025, 1, 30), "test")],
    )


@pytest.fixture
def repo_calendar() -> ExpiryCalendar:
    """The real, committed reference calendar."""
    root = Path(__file__).resolve().parents[1]
    return ExpiryCalendar.from_csv(
        root / "data/reference/nifty_expiries.csv",
        root / "data/reference/nifty_expiry_coverage.csv",
    )
