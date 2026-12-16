"""Official NSE F&O UDiFF Common Bhavcopy (Final) client and parser.

Authoritative source
--------------------
Every expiry date this project trusts comes from one place::

    https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip

That is NSE's own end-of-day *UDiFF Common Bhavcopy Final* for the F&O segment.
For a given trading day it lists **every contract that was live on that day**,
with an explicit ``XpryDt`` column.  Filtering to ``TckrSymb == NIFTY`` and
``FinInstrmTp == IDO`` (index option) and taking the distinct ``XpryDt`` values
in ascending order yields, directly and without inference, the ordered set of
NIFTY index-option expiries that were listed on that trade date.

Why per-trade-date listings, not a global calendar
--------------------------------------------------
NSE migrated the NIFTY expiry weekday during 2025 and *moved existing
contracts* (circular NSE/FAOP/68747).  A contract expiring 25-SEP-2025 was
genuinely listed from 27-SEP-2024 through 31-JUL-2025 (198 rows in that day's
bhavcopy); from the 01-AUG-2025 bhavcopy onwards it is gone and 30-SEP-2025
appears with the same 198 rows.  **25-SEP-2025 never became an expiry date** --
the bhavcopy for 25-SEP-2025 contains no NIFTY index option with
``XpryDt == 2025-09-25``.

A single flat "list of expiry dates" therefore cannot answer "what was the 2nd
upcoming expiry on trade date T": the answer depends on what was listed *on T*.
Reading each trade date's own bhavcopy answers it exactly, with no completeness
assertion and no weekday arithmetic anywhere.

Provenance
----------
Every request records the URL, HTTP status, retrieval timestamp, byte count,
SHA256 of the retrieved archive, the member name inside it, the parser version
and the outcome.  Raw archives are ~1.1 MB each; by default only the distilled
NIFTY listing (a few hundred bytes) is cached, so the official reference data
stays small and well away from the multi-gigabyte Kaggle archives.
"""

from __future__ import annotations

import csv
import hashlib
import io
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .errors import DataFoundationError

#: Bump whenever the parsing rules below change; written into every provenance row.
PARSER_VERSION = "nse-udiff-fo-v1"

URL_TEMPLATE = (
    "https://nsearchives.nseindia.com/content/fo/"
    "BhavCopy_NSE_FO_0_0_0_{yyyymmdd}_F_0000.csv.zip"
)

REPORT_ID = "NSE F&O UDiFF Common Bhavcopy Final"

#: Columns this parser depends on.  A schema drift trips a hard error rather
#: than silently producing an empty listing.
REQUIRED_COLUMNS = (
    "TradDt",
    "TckrSymb",
    "FinInstrmTp",
    "XpryDt",
    "FininstrmActlXpryDt",
    "StrkPric",
    "OptnTp",
    "ClsPric",
    "OpnPric",
    "HghPric",
    "LwPric",
    "OpnIntrst",
    "TtlTradgVol",
)

NIFTY_SYMBOL = "NIFTY"
#: ``IDO`` = index option.  ``IDF`` (index future) and ``STO``/``STF`` (single
#: stock) are deliberately excluded: only index-option expiries are wanted.
INDEX_OPTION_TYPE = "IDO"

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


class NseSourceError(DataFoundationError):
    """The official NSE source could not be retrieved or parsed."""


class NseNotATradingDay(NseSourceError):
    """NSE has no F&O bhavcopy for this date (weekend, holiday, or pre-archive)."""


# --------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class Provenance:
    """Everything needed to re-derive or audit one official retrieval."""

    trade_date: date
    url: str
    report_id: str
    http_status: int | None
    retrieved_at_utc: str
    bytes_downloaded: int | None
    sha256: str | None
    member_name: str | None
    parser_version: str
    status: str  # ok | not_a_trading_day | http_error | parse_error | cached
    nifty_index_option_rows: int | None = None
    distinct_expiries: int | None = None
    detail: str = ""

    def as_row(self) -> dict[str, object]:
        row = asdict(self)
        row["trade_date"] = self.trade_date.isoformat()
        return row


@dataclass(frozen=True, slots=True)
class ExpiryListing:
    """The ordered NIFTY index-option expiry set listed on one trade date."""

    trade_date: date
    expiries: tuple[date, ...]
    contract_counts: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.expiries) != len(self.contract_counts):
            raise NseSourceError("expiries and contract_counts must be the same length")
        if list(self.expiries) != sorted(self.expiries):
            raise NseSourceError(f"{self.trade_date}: expiries are not ascending")
        if len(set(self.expiries)) != len(self.expiries):
            raise NseSourceError(f"{self.trade_date}: duplicate expiry in listing")
        for expiry in self.expiries:
            if expiry < self.trade_date:
                raise NseSourceError(
                    f"{self.trade_date}: listed expiry {expiry} precedes the trade date"
                )

    def nth(self, code: int) -> date:
        """1-based rank lookup; the caller is responsible for range checking."""
        return self.expiries[code - 1]


@dataclass(frozen=True, slots=True)
class ContractRow:
    """One official end-of-day NIFTY index-option contract record."""

    trade_date: date
    expiry_date: date
    actual_expiry_date: date
    strike: float
    option_type: str
    open: float
    high: float
    low: float
    close: float
    open_interest: int
    volume_contracts: int


@dataclass(slots=True)
class FetchResult:
    provenance: Provenance
    listing: ExpiryListing | None = None
    raw_bytes: bytes | None = field(default=None, repr=False)


# ----------------------------------------------------------------- retrieval


def bhavcopy_url(trade_date: date) -> str:
    return URL_TEMPLATE.format(yyyymmdd=f"{trade_date:%Y%m%d}")


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def download_bhavcopy(
    trade_date: date,
    *,
    user_agent: str = DEFAULT_USER_AGENT,
    timeout: float = 60.0,
    retries: int = 3,
    backoff: float = 2.0,
    sleep: "callable[[float], None]" = time.sleep,
) -> tuple[bytes | None, Provenance]:
    """Retrieve one official bhavcopy archive.

    Returns ``(payload, provenance)``.  A 404 is a normal answer -- it means the
    date was not an NSE trading day -- and yields ``(None, provenance)`` with
    ``status="not_a_trading_day"``.  Nothing is inferred from the absence.
    """
    url = bhavcopy_url(trade_date)
    last_detail = ""
    last_status: int | None = None

    for attempt in range(1, retries + 1):
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": user_agent,
                "Accept": "*/*",
                "Accept-Language": "en-US,en;q=0.9",
                "Referer": "https://www.nseindia.com/all-reports-derivatives",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
                status = response.status
            return payload, Provenance(
                trade_date=trade_date,
                url=url,
                report_id=REPORT_ID,
                http_status=status,
                retrieved_at_utc=_now_utc_iso(),
                bytes_downloaded=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
                member_name=None,
                parser_version=PARSER_VERSION,
                status="ok",
            )
        except urllib.error.HTTPError as exc:
            last_status = exc.code
            last_detail = f"HTTP {exc.code} {exc.reason}"
            if exc.code == 404:
                return None, Provenance(
                    trade_date=trade_date,
                    url=url,
                    report_id=REPORT_ID,
                    http_status=404,
                    retrieved_at_utc=_now_utc_iso(),
                    bytes_downloaded=None,
                    sha256=None,
                    member_name=None,
                    parser_version=PARSER_VERSION,
                    status="not_a_trading_day",
                    detail="NSE publishes no F&O bhavcopy for this date",
                )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:  # noqa: PERF203
            last_detail = f"{type(exc).__name__}: {exc}"
        if attempt < retries:
            sleep(backoff * attempt)

    return None, Provenance(
        trade_date=trade_date,
        url=url,
        report_id=REPORT_ID,
        http_status=last_status,
        retrieved_at_utc=_now_utc_iso(),
        bytes_downloaded=None,
        sha256=None,
        member_name=None,
        parser_version=PARSER_VERSION,
        status="http_error",
        detail=last_detail,
    )


# -------------------------------------------------------------------- parsing


def _open_member(payload: bytes) -> tuple[str, csv.DictReader, io.TextIOWrapper, zipfile.ZipFile]:
    archive = zipfile.ZipFile(io.BytesIO(payload))
    members = [n for n in archive.namelist() if n.lower().endswith(".csv")]
    if len(members) != 1:
        raise NseSourceError(f"expected exactly one CSV member, found {members}")
    handle = archive.open(members[0], "r")
    text = io.TextIOWrapper(handle, encoding="utf-8", newline="")
    reader = csv.DictReader(text)
    missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or ())]
    if missing:
        raise NseSourceError(
            f"{members[0]}: UDiFF schema drift, missing column(s) {missing}; "
            f"parser {PARSER_VERSION} refuses to guess"
        )
    return members[0], reader, text, archive


def _parse_iso(value: str, *, what: str) -> date:
    try:
        return date.fromisoformat((value or "").strip())
    except ValueError as exc:
        raise NseSourceError(f"unparseable {what} {value!r}") from exc


def iter_nifty_index_options(payload: bytes) -> Iterator[tuple[str, dict[str, str]]]:
    """Yield ``(member_name, row)`` for every NIFTY index-option row."""
    member, reader, text, archive = _open_member(payload)
    try:
        for row in reader:
            if row.get("TckrSymb") != NIFTY_SYMBOL:
                continue
            if row.get("FinInstrmTp") != INDEX_OPTION_TYPE:
                continue
            yield member, row
    finally:
        text.close()
        archive.close()


def parse_expiry_listing(payload: bytes, trade_date: date) -> tuple[ExpiryListing, str, int]:
    """Distil one bhavcopy into the ordered NIFTY index-option expiry listing.

    Returns ``(listing, member_name, nifty_index_option_row_count)``.
    """
    counts: dict[date, int] = {}
    member_name = ""
    rows = 0
    declared_trade_dates: set[str] = set()
    for member, row in iter_nifty_index_options(payload):
        member_name = member
        rows += 1
        declared_trade_dates.add((row.get("TradDt") or "").strip())
        expiry = _parse_iso(row["XpryDt"], what="XpryDt")
        actual = _parse_iso(row["FininstrmActlXpryDt"], what="FininstrmActlXpryDt")
        if actual != expiry:
            # Never observed in 2024-2026 NIFTY data; if NSE ever diverges the
            # two, the difference must be understood before it is used.
            raise NseSourceError(
                f"{trade_date}: XpryDt {expiry} != FininstrmActlXpryDt {actual}; "
                "refusing to choose between them"
            )
        counts[expiry] = counts.get(expiry, 0) + 1

    if rows == 0:
        raise NseSourceError(f"{trade_date}: bhavcopy contains no NIFTY index-option rows")
    if declared_trade_dates != {trade_date.isoformat()}:
        raise NseSourceError(
            f"requested {trade_date} but the file declares TradDt {sorted(declared_trade_dates)}"
        )

    ordered = sorted(counts)
    listing = ExpiryListing(
        trade_date=trade_date,
        expiries=tuple(ordered),
        contract_counts=tuple(counts[d] for d in ordered),
    )
    return listing, member_name, rows


def parse_contract_rows(payload: bytes, trade_date: date) -> list[ContractRow]:
    """Full per-contract NIFTY index-option records for one trade date.

    Used by the expiry-code cross-validation, which checks Rahul's intraday
    bars against official daily OHLC.  Much larger than a listing, so it is only
    materialised for the probe dates.
    """
    out: list[ContractRow] = []
    for _member, row in iter_nifty_index_options(payload):
        option_type = (row.get("OptnTp") or "").strip().upper()
        if option_type not in ("CE", "PE"):
            continue
        out.append(
            ContractRow(
                trade_date=trade_date,
                expiry_date=_parse_iso(row["XpryDt"], what="XpryDt"),
                actual_expiry_date=_parse_iso(
                    row["FininstrmActlXpryDt"], what="FininstrmActlXpryDt"
                ),
                strike=round(float(row["StrkPric"]), 2),
                option_type=option_type,
                open=float(row["OpnPric"]),
                high=float(row["HghPric"]),
                low=float(row["LwPric"]),
                close=float(row["ClsPric"]),
                open_interest=int(float(row["OpnIntrst"])),
                volume_contracts=int(float(row["TtlTradgVol"])),
            )
        )
    return out


# ----------------------------------------------------------------- distilled cache


LISTING_COLUMNS = ("trade_date", "rank", "expiry_date", "contract_count")


def write_listing_cache(path: Path, listing: ExpiryListing) -> None:
    """Persist one distilled listing (a few hundred bytes) atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(LISTING_COLUMNS)
        for rank, (expiry, count) in enumerate(
            zip(listing.expiries, listing.contract_counts), start=1
        ):
            writer.writerow([listing.trade_date.isoformat(), rank, expiry.isoformat(), count])
    tmp.replace(path)


def read_listing_cache(path: Path) -> ExpiryListing:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise NseSourceError(f"{path}: empty listing cache")
    trade_date = _parse_iso(rows[0]["trade_date"], what="trade_date")
    ordered = sorted(rows, key=lambda r: int(r["rank"]))
    if [int(r["rank"]) for r in ordered] != list(range(1, len(ordered) + 1)):
        raise NseSourceError(f"{path}: listing ranks are not 1..n")
    return ExpiryListing(
        trade_date=trade_date,
        expiries=tuple(_parse_iso(r["expiry_date"], what="expiry_date") for r in ordered),
        contract_counts=tuple(int(r["contract_count"]) for r in ordered),
    )


def cache_path_for(cache_dir: Path, trade_date: date) -> Path:
    return cache_dir / f"nifty_expiry_listing_{trade_date:%Y%m%d}.csv"


def absent_marker_for(cache_dir: Path, trade_date: date) -> Path:
    """Marker recording that NSE published no bhavcopy for this date."""
    return cache_dir / f"no_bhavcopy_{trade_date:%Y%m%d}.txt"


def write_provenance(path: Path, rows: Iterable[Provenance]) -> int:
    """Write the provenance ledger, sorted by trade date, atomically."""
    ordered = sorted(rows, key=lambda p: p.trade_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    columns: Sequence[str] = (
        "trade_date",
        "url",
        "report_id",
        "http_status",
        "retrieved_at_utc",
        "bytes_downloaded",
        "sha256",
        "member_name",
        "parser_version",
        "status",
        "nifty_index_option_rows",
        "distinct_expiries",
        "detail",
    )
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in ordered:
            writer.writerow(record.as_row())
    tmp.replace(path)
    return len(ordered)


def read_provenance(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
