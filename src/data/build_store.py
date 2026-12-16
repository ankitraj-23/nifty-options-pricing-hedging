"""Promote both raw archives to the canonical partitioned Parquet store.

Run::

    PYTHONPATH=src python -m data.build_store rahul
    PYTHONPATH=src python -m data.build_store senthil
    PYTHONPATH=src python -m data.build_store both

Neither archive is extracted, modified, or held in memory.  Bars stream out of
the compressed sources and into :class:`~data.canonical_store.PartitionedCanonicalWriter`,
which flushes bounded buffers to atomically-renamed part files.

Rahul is **fail-closed by construction**: before a single row is written, every
``(trade_date, expiry_code)`` pair the archive uses is checked against the
authoritative :class:`~data.expiry_calendar.ListedExpiryCalendar`.  If any pair
is unresolvable the build refuses to start, so the reader can then run with
``on_unresolved="raise"`` and no row can ever be silently dropped for want of an
expiry.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import io
import resource
import statistics
import time
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .build_calendar import RAHUL_TRADE_DATES_CSV, read_rahul_trade_dates_csv
from .canonical_store import (
    REJECTS_NAME,
    PartitionedCanonicalWriter,
    RejectLedger,
    finalize_store,
    staging_root,
    write_json_atomic,
)
from .contract_identity import REALIGNMENTS_CSV, ContractIdentity
from .expiry_calendar import ListedExpiryCalendar
from .nse_udiff import PARSER_VERSION
from .rahul_reader import EXPECTED_HEADER as RAHUL_HEADER
from .rahul_reader import RahulReader
from .rahul_reader import SOURCE_NAME as RAHUL_SOURCE
from .senthil_reader import SOURCE_NAME as SENTHIL_SOURCE
from .senthil_reader import SenthilReader, parse_senthil_filename
from .spot_index import SPOT_SOURCE_INDEX, SPOT_SOURCE_MISSING, SpotIndex

REPO_ROOT = Path(__file__).resolve().parents[2]
RAHUL_ZIP = REPO_ROOT / "data/raw/rahul/nifty-options-weekly-1min-2025-01-01-to-2026-07-25.zip"
SENTHIL_ZIP = REPO_ROOT / "data/raw/senthil/historical-nifty-options-2024-all-expiries.zip"
LISTINGS_CSV = REPO_ROOT / "data/reference/nse_expiry_listings.csv"
PROCESSED_ROOT = REPO_ROOT / "data/processed"
#: Official per-contract NIFTY rows for every Rahul trade date, cached by
#: ``data.expiry_audit`` (git-ignored; SHA256-checked against the ledger).
OFFICIAL_CONTRACTS_DIR = REPO_ROOT / "data/reference/nse_udiff_cache/probes"

#: Rahul rows whose vendor spot is more than this far from the minute's
#: consensus are another index's data (MIDCPNIFTY ~49% off, BANKNIFTY ~117% off).
#: Measured on the full archive: traded rows all lie within 0.05%, and no row at
#: all lies between 10% and 30%, so the threshold sits in an empty gap.
FOREIGN_SPOT_THRESHOLD = 0.10

QUARANTINE_FOREIGN = "foreign_underlying"
QUARANTINE_NOT_LISTED = "contract_not_listed_by_nse"
QUARANTINE_EXPIRY_NOT_LISTED = "expiry_not_listed_on_trade_date"
SPOT_SOURCE_RAHUL_CONSENSUS = "rahul_minute_consensus"


class Progress:
    """Visible, low-noise progress for multi-minute passes."""

    def __init__(self, label: str, every: int = 500_000, total: int | None = None) -> None:
        self.label = label
        self.every = every
        self.total = total
        self.started = time.perf_counter()
        self._last = 0

    def update(self, count: int, suffix: str = "") -> None:
        if count - self._last < self.every:
            return
        self._last = count
        elapsed = time.perf_counter() - self.started
        rate = count / elapsed if elapsed else 0.0
        share = f" ({100.0 * count / self.total:.1f}%)" if self.total else ""
        eta = ""
        if self.total and rate:
            eta = f" eta {int((self.total - count) / rate)}s"
        print(
            f"  {self.label}: {count:,} rows{share} in {elapsed:.0f}s "
            f"({rate:,.0f}/s){eta} {suffix}",
            flush=True,
        )

    def done(self, count: int, suffix: str = "") -> float:
        elapsed = time.perf_counter() - self.started
        print(f"  {self.label}: {count:,} rows in {elapsed:.0f}s {suffix}", flush=True)
        return elapsed


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _rel(path: Path) -> str:
    """Repo-relative when possible; absolute otherwise (tests use tmp paths)."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ------------------------------------------------------------------- Rahul


def preflight_rahul(calendar: ListedExpiryCalendar, codes: dict[date, set[int]]) -> dict[str, Any]:
    """Refuse to start unless every (trade_date, expiry_code) the archive uses resolves."""
    unresolvable = [
        (d.isoformat(), c)
        for d in sorted(codes)
        for c in sorted(codes[d])
        if not calendar.can_resolve(d, c)
    ]
    uncovered = [d.isoformat() for d in sorted(codes) if not calendar.covers(d)]
    return {
        "trade_dates": len(codes),
        "trade_dates_without_official_listing": uncovered,
        "unresolvable_trade_date_code_pairs": unresolvable,
        "passed": not unresolvable and not uncovered,
    }


def rahul_spot_consensus(zip_path: Path) -> tuple[dict[str, float], dict[str, Any]]:
    """Per-minute NIFTY spot: median vendor ``spot_price`` over *traded* rows.

    Every traded row in the archive agrees with its minute's median to within
    0.05%; zero-volume rows can carry another index's or a days-old spot.  A
    minute with no traded row falls back to the median of all its rows.
    """
    col_ts = RAHUL_HEADER.index("timestamp")
    col_vol = RAHUL_HEADER.index("volume")
    col_spot = RAHUL_HEADER.index("spot_price")
    traded: dict[str, list[float]] = {}
    every: dict[str, list[float]] = {}
    unparseable = 0
    with zipfile.ZipFile(zip_path) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        with archive.open(name, "r") as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            text.readline()
            for line in text:
                f = line.rstrip("\n").split(",")
                try:
                    spot = float(f[col_spot])
                    is_traded = int(float(f[col_vol])) > 0
                except (ValueError, IndexError):
                    # Malformed rows are classified and rejected by the reader;
                    # they simply contribute nothing to the consensus.
                    unparseable += 1
                    continue
                every.setdefault(f[col_ts], []).append(spot)
                if is_traded:
                    traded.setdefault(f[col_ts], []).append(spot)
    consensus: dict[str, float] = {}
    fallback = 0
    worst_traded_spread = 0.0
    for stamp, values in every.items():
        chosen = traded.get(stamp)
        if chosen:
            med = statistics.median(chosen)
            worst_traded_spread = max(worst_traded_spread, (max(chosen) - min(chosen)) / med)
        else:
            fallback += 1
            med = statistics.median(values)
        consensus[stamp] = med
    return consensus, {
        "minutes": len(consensus),
        "minutes_without_traded_row": fallback,
        "rows_unparseable_in_consensus_pass": unparseable,
        "max_relative_spread_among_traded_rows": round(worst_traded_spread, 6),
        "rule": "median of spot_price over rows with volume > 0 in that minute",
    }


def load_official_contract_sets(
    trade_dates: list[date], directory: Path = OFFICIAL_CONTRACTS_DIR
) -> dict[date, set[tuple[date, float, str]]]:
    """``{trade_date: {(expiry, strike, option_type)}}`` from the cached bhavcopies.

    Local only -- never downloads.  A missing file fails closed: build the
    cache with ``python -m data.expiry_audit``.
    """
    out: dict[date, set[tuple[date, float, str]]] = {}
    for day in trade_dates:
        path = directory / f"nifty_contracts_{day:%Y%m%d}.csv"
        if not path.exists():
            raise SystemExit(
                f"FAIL-CLOSED: official contract list for {day} missing ({path}); "
                "run `python -m data.expiry_audit` to cache it"
            )
        with path.open(newline="", encoding="utf-8") as handle:
            out[day] = {
                (date.fromisoformat(r["expiry_date"]), round(float(r["strike"]), 2), r["option_type"])
                for r in csv.DictReader(handle)
            }
    return out


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def build_rahul(
    *,
    zip_path: Path = RAHUL_ZIP,
    listings_csv: Path = LISTINGS_CSV,
    out_root: Path | None = None,
    trade_dates_csv: Path = RAHUL_TRADE_DATES_CSV,
    official_dir: Path = OFFICIAL_CONTRACTS_DIR,
    realignments_csv: Path = REALIGNMENTS_CSV,
    limit: int | None = None,
    flush_rows: int = 250_000,
) -> dict[str, Any]:
    started = time.perf_counter()
    out_root = out_root or (PROCESSED_ROOT / "rahul")
    calendar = ListedExpiryCalendar.from_csv(listings_csv)
    identity = ContractIdentity.from_csv(realignments_csv)
    codes = read_rahul_trade_dates_csv(trade_dates_csv)

    print("[rahul 1/5] pre-flight expiry resolution ...", flush=True)
    preflight = preflight_rahul(calendar, codes)
    if not preflight["passed"]:
        raise SystemExit(
            "FAIL-CLOSED: the authoritative calendar cannot resolve every Rahul "
            f"(trade_date, expiry_code) pair: {preflight}"
        )

    print("[rahul 2/5] per-minute spot consensus + official contract lists ...", flush=True)
    consensus, consensus_stats = rahul_spot_consensus(zip_path)
    official = load_official_contract_sets(sorted(codes), official_dir)
    print(f"           {consensus_stats['minutes']:,} minutes; {len(official)} official lists", flush=True)

    print("[rahul 3/5] streaming archive -> staging ...", flush=True)
    reader = RahulReader(zip_path, calendar, on_unresolved="raise", strict=False)
    staging = _fresh_staging(out_root)
    q_roots = {
        QUARANTINE_FOREIGN: staging / "_q_foreign",
        QUARANTINE_NOT_LISTED: staging / "_q_not_listed",
    }
    progress = Progress("rahul", every=2_000_000, total=None if limit else 15_504_535)
    counts = {"candidate": 0, QUARANTINE_FOREIGN: 0, QUARANTINE_NOT_LISTED: 0}
    # Consensus is keyed by the raw stamp; map parsed datetimes back once.
    by_instant = {datetime.fromisoformat(k): v for k, v in consensus.items()}

    candidates = PartitionedCanonicalWriter(staging / "candidates", source=RAHUL_SOURCE,
                                            flush_rows=flush_rows, overwrite=True)
    foreign = PartitionedCanonicalWriter(q_roots[QUARANTINE_FOREIGN], source=RAHUL_SOURCE,
                                         flush_rows=flush_rows, overwrite=True)
    not_listed = PartitionedCanonicalWriter(q_roots[QUARANTINE_NOT_LISTED], source=RAHUL_SOURCE,
                                            flush_rows=flush_rows, overwrite=True)
    for bar in reader.iter_bars(limit=limit):
        spot = by_instant[bar.timestamp_utc]
        kwargs = dict(
            contract_expiry=identity.contract_expiry(bar.expiry_date, bar.trade_date),
            spot=spot,
            source_spot=bar.spot,
        )
        if abs(bar.spot - spot) / spot > FOREIGN_SPOT_THRESHOLD:
            foreign.write(bar, **kwargs)
            counts[QUARANTINE_FOREIGN] += 1
        elif (bar.expiry_date, round(bar.strike, 2), bar.option_type) not in official[bar.trade_date]:
            not_listed.write(bar, **kwargs)
            counts[QUARANTINE_NOT_LISTED] += 1
        else:
            candidates.write(bar, **kwargs)
            counts["candidate"] += 1
        progress.update(reader.stats.rows_read)
    for writer in (candidates, foreign, not_listed):
        writer.close()
    stream_seconds = progress.done(reader.stats.rows_read)

    rejects = RejectLedger()
    for reason, count in reader.stats.malformed_reasons.items():
        rejects.reasons[reason] = count
        rejects.samples[reason] = reader.stats.malformed_samples.get(reason, [])

    print("[rahul 4/5] finalize: dedupe, sort, quarantine, manifest, swap ...", flush=True)
    # finalize reads the candidate partitions from <root>.staging; move them up.
    _promote_candidates(staging)
    manifest = finalize_store(
        out_root,
        source=RAHUL_SOURCE,
        staged_quarantine=q_roots,
        extra={
            "built_at_utc": _now(),
            "raw_archive": _rel(zip_path),
            "raw_archive_bytes": zip_path.stat().st_size,
            "raw_member": reader.member_name(),
            "expiry_authority": ListedExpiryCalendar.source,
            "expiry_parser_version": PARSER_VERSION,
            "expiry_listings_file": _rel(listings_csv),
            "contract_identity": {
                "point_in_time": "expiry_date = expiry NSE listed on the trade date",
                "retrospective": "contract_expiry = expiry_date followed through realignments",
                "realignments_file": _rel(realignments_csv),
            },
            "on_unresolved_policy": reader.on_unresolved,
            "spot": {
                "column_spot": SPOT_SOURCE_RAHUL_CONSENSUS,
                "column_meta_source_spot": "vendor spot_price of the row, unmodified",
                **consensus_stats,
            },
            "foreign_spot_threshold": FOREIGN_SPOT_THRESHOLD,
            "official_contract_check": "(expiry_date, strike, option_type) must appear in the NSE "
            "F&O UDiFF bhavcopy of the trade date (cached probes)",
            "reader_stats": reader.stats.as_dict(),
            "stream_counts": counts,
            "rejects": rejects.as_dict(),
            "preflight": preflight,
        },
    )
    write_json_atomic(out_root / REJECTS_NAME, rejects.as_dict())
    manifest = _close_out(out_root, manifest, rows_read=reader.stats.rows_read,
                          rejected=rejects.total, started=started, stream_seconds=stream_seconds)
    return manifest


def _promote_candidates(staging: Path) -> None:
    """Move ``staging/candidates/trade_date=*`` to ``staging/trade_date=*``."""
    source = staging / "candidates"
    for directory in sorted(source.glob("trade_date=*")):
        directory.rename(staging / directory.name)
    shutil.rmtree(source)


def _close_out(out_root: Path, manifest: dict[str, Any], *, rows_read: int, rejected: int,
               started: float, stream_seconds: float) -> dict[str, Any]:
    """Add the exact reconciliation and resource figures, then rewrite the manifest."""
    quarantined = manifest["quarantine"]["total"]
    manifest["reconciliation"] = {
        "raw_rows_read": rows_read,
        "canonical_rows": manifest["rows"],
        "quarantined_rows": quarantined,
        "rejected_malformed_rows": rejected,
        "formula": "raw_rows_read == canonical_rows + quarantined_rows + rejected_malformed_rows",
        "reconciles": rows_read == manifest["rows"] + quarantined + rejected,
    }
    manifest["rows_reconcile"] = manifest["reconciliation"]["reconciles"]
    manifest["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    manifest["stream_seconds"] = round(stream_seconds, 1)
    manifest["peak_rss_mb"] = _peak_rss_mb()
    from .canonical_store import MANIFEST_NAME, store_size_bytes

    manifest["bytes_on_disk"] = store_size_bytes(out_root)
    write_json_atomic(out_root / MANIFEST_NAME, manifest)
    print(
        f"[{manifest['source']} 5/5] {manifest['rows']:,} canonical rows in {manifest['partitions']} "
        f"partitions, {quarantined:,} quarantined {manifest['quarantine']['by_reason']}, "
        f"{rejected:,} rejected; reconciles={manifest['rows_reconcile']}; "
        f"{manifest['bytes_on_disk'] / 1e6:.0f} MB; {manifest['elapsed_seconds']}s; "
        f"peak RSS {manifest['peak_rss_mb']} MB",
        flush=True,
    )
    if not manifest["rows_reconcile"]:
        raise SystemExit(f"row accounting does not reconcile: {manifest['reconciliation']}")
    return manifest


# ----------------------------------------------------------------- Senthil


def _fresh_staging(out_root: Path) -> Path:
    """Remove wreckage of an interrupted build and return an empty staging dir."""
    staging = staging_root(out_root)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    return staging


def build_senthil(
    *,
    zip_path: Path = SENTHIL_ZIP,
    out_root: Path | None = None,
    listings_csv: Path = LISTINGS_CSV,
    realignments_csv: Path = REALIGNMENTS_CSV,
    members: list[str] | None = None,
    flush_rows: int = 250_000,
) -> dict[str, Any]:
    started = time.perf_counter()
    out_root = out_root or (PROCESSED_ROOT / "senthil")
    calendar = ListedExpiryCalendar.from_csv(listings_csv)
    identity = ContractIdentity.from_csv(realignments_csv)

    print("[senthil 1/5] auditing bundled NIFTY index minute bars ...", flush=True)
    spot_index, spot_audit = SpotIndex.audit(zip_path)
    print(
        f"              {spot_audit.rows:,} index minutes over {spot_audit.days} days, "
        f"clean={spot_audit.clean}",
        flush=True,
    )
    if not spot_audit.clean:
        raise SystemExit(
            "FAIL-CLOSED: the bundled index minute bars did not pass their audit; "
            f"refusing to join spot from them: {spot_audit.as_dict()}"
        )

    reader = SenthilReader(zip_path, strict=False, spot_index=spot_index)
    option_members = members if members is not None else reader.list_option_files()
    trade_dates = {parse_senthil_filename(m)[1] for m in option_members}
    missing_days = sorted(d.isoformat() for d in trade_dates - spot_index.days)

    print("[senthil 2/5] point-in-time expiry check against official listings ...", flush=True)
    # The filename expiry must be listed by NSE on the filename trade date.
    unlisted_members = []
    for member in option_members:
        expiry, trade_date = parse_senthil_filename(member)
        listing = calendar.listing_for(trade_date)
        if listing is None or expiry not in listing.expiries:
            unlisted_members.append(member)

    print(f"[senthil 3/5] streaming {len(option_members):,} members -> staging ...", flush=True)
    staging = _fresh_staging(out_root)
    q_root = staging / "_q_expiry_not_listed"
    candidates = PartitionedCanonicalWriter(staging / "candidates", source=SENTHIL_SOURCE,
                                            flush_rows=flush_rows, overwrite=True)
    unlisted = PartitionedCanonicalWriter(q_root, source=SENTHIL_SOURCE,
                                          flush_rows=flush_rows, overwrite=True)
    progress = Progress("senthil", every=10_000_000)
    written = 0
    for index, member in enumerate(option_members, start=1):
        target = unlisted if member in unlisted_members else candidates
        for bar in reader.iter_bars(member):
            target.write(bar, contract_expiry=identity.contract_expiry(bar.expiry_date, bar.trade_date))
            written += 1
        progress.update(written, suffix=f"[{index}/{len(option_members)} members]")
    candidates.close()
    unlisted.close()
    stream_seconds = progress.done(written)

    rejects = RejectLedger()
    for reason, count in reader.malformed_reasons.items():
        rejects.reasons[reason] = count
        rejects.samples[reason] = reader.malformed_samples.get(reason, [])

    print("[senthil 4/5] finalize: dedupe, sort, quarantine, manifest, swap ...", flush=True)
    _promote_candidates(staging)
    total = reader.spot_joined + reader.spot_missing
    manifest = finalize_store(
        out_root,
        source=SENTHIL_SOURCE,
        staged_quarantine={QUARANTINE_EXPIRY_NOT_LISTED: q_root},
        extra={
            "built_at_utc": _now(),
            "raw_archive": _rel(zip_path),
            "raw_archive_bytes": zip_path.stat().st_size,
            "option_members": len(option_members),
            "members_with_expiry_not_listed_on_trade_date": unlisted_members,
            "expiry_authority": "senthil_filename",
            "expiry_authority_note": (
                "trade_date and expiry_date come from the filename "
                "NIFTY-<expiry>-<tradedate>.csv and every pair is checked against the official "
                "NSE listing of that trade date; the bundled expiry.csv is used only as a "
                "cross-check and never as NSE authority"
            ),
            "contract_identity": {
                "point_in_time": "expiry_date = filename expiry (as listed by NSE that day)",
                "retrospective": "contract_expiry = expiry_date followed through realignments",
                "realignments_file": _rel(realignments_csv),
            },
            "spot_join": {
                "policy": "trade_date + exact minute; never forward-filled or interpolated",
                "timestamp_convention": "option and index bars both labelled by minute start "
                "(09:15..15:29, 375 bars); lag-0 return correlation verified by the profile",
                "source": SPOT_SOURCE_INDEX,
                "missing_label": SPOT_SOURCE_MISSING,
                "missing_policy": "keep the bar, leave spot null, label meta.spot_source",
                "joined": reader.spot_joined,
                "missing": reader.spot_missing,
                "coverage_pct": round(100.0 * reader.spot_joined / total, 4) if total else 0.0,
                "index_audit": spot_audit.as_dict(),
                "option_trade_dates_without_index_day": missing_days,
            },
            "reader_stats": {
                "rows_read": reader.rows_read,
                "bars_emitted": written,
                "rows_skipped_malformed": reader.rows_skipped_malformed,
                "malformed_reasons": dict(sorted(reader.malformed_reasons.items())),
                "malformed_samples": reader.malformed_samples,
            },
            "rejects": rejects.as_dict(),
        },
    )
    write_json_atomic(out_root / REJECTS_NAME, rejects.as_dict())
    return _close_out(out_root, manifest, rows_read=reader.rows_read, rejected=rejects.total,
                      started=started, stream_seconds=stream_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", choices=("rahul", "senthil", "both"))
    parser.add_argument("--limit", type=int, default=None, help="Rahul: cap bars (smoke run)")
    parser.add_argument("--members", type=int, default=None, help="Senthil: cap members")
    parser.add_argument("--flush-rows", type=int, default=250_000)
    parser.add_argument("--out-root", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.source in ("rahul", "both"):
        build_rahul(
            limit=args.limit,
            flush_rows=args.flush_rows,
            out_root=(args.out_root / "rahul") if args.out_root else None,
        )
    if args.source in ("senthil", "both"):
        members = None
        if args.members:
            members = SenthilReader(SENTHIL_ZIP).list_option_files()[: args.members]
        build_senthil(
            members=members,
            flush_rows=args.flush_rows,
            out_root=(args.out_root / "senthil") if args.out_root else None,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
