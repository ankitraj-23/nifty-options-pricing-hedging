"""Deterministic audit of the canonical Parquet stores.

Everything here reads the store that was *actually written*, one partition at a
time, rather than re-deriving numbers from the build.  That is deliberate: the
audit is an independent check on the build, so a bug that lost or duplicated
rows shows up as a disagreement instead of being echoed back.

Memory stays bounded: a single trade-date partition is materialised at a time.
Duplicate detection is **exact**, not sampled, and is sound precisely because a
partition is a trade date and ``trade_date`` is the IST calendar date of
``timestamp_utc`` -- two bars sharing a canonical key necessarily share a
partition.  The audit asserts that invariant rather than assuming it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .canonical_store import (
    iter_partition_tables,
    list_partitions,
    partition_trade_date,
    read_manifest,
    store_size_bytes,
)
from .expiry_calendar import ListedExpiryCalendar

#: A contract whose ATM-relative label never changes would make the label look
#: like identity.  Counting how many labels each physical contract wore is the
#: standing proof that it cannot be.
MAX_LABEL_EXAMPLES = 5

_EPOCH = date(1970, 1, 1)
_DAY_US = 86_400_000_000
_IST_OFFSET_US = (5 * 3600 + 30 * 60) * 1_000_000


def _iso_from_us(microseconds: int) -> str:
    return datetime.fromtimestamp(microseconds / 1_000_000, tz=timezone.utc).isoformat()


@dataclass(slots=True)
class StoreAudit:
    source: str = ""
    rows: int = 0
    partitions: int = 0
    files: int = 0
    bytes_on_disk: int = 0

    trade_dates: set[date] = field(default_factory=set)
    expiry_dates: set[date] = field(default_factory=set)
    contracts: set[tuple[date, float, str]] = field(default_factory=set)
    option_type_counts: Counter = field(default_factory=Counter)
    dte_counts: Counter = field(default_factory=Counter)

    min_timestamp_utc: str | None = None
    max_timestamp_utc: str | None = None
    min_strike: float | None = None
    max_strike: float | None = None

    zero_volume: int = 0
    invalid_ohlc: int = 0
    duplicate_bars: int = 0
    duplicate_examples: list[str] = field(default_factory=list)
    missing_spot: int = 0
    nonpositive_source_iv: int = 0
    null_source_iv: int = 0
    null_open_interest: int = 0
    partition_date_mismatches: int = 0
    dte_mismatches: int = 0
    expiry_before_trade_date: int = 0
    tradeable_mismatches: int = 0

    spot_source_counts: Counter = field(default_factory=Counter)
    # (trade_date, expiry_code) -> set of expiry_date seen
    code_to_expiry: dict[tuple[date, int], set[date]] = field(default_factory=dict)
    # contract -> set of strike_relative labels
    contract_labels: dict[tuple[date, float, str], set[str]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        trade_dates = sorted(self.trade_dates)
        expiries = sorted(self.expiry_dates)
        dtes = sorted(self.dte_counts)
        moving = {
            f"{c[0].isoformat()}|{c[1]:g}|{c[2]}": sorted(labels)
            for c, labels in self.contract_labels.items()
            if len(labels) > 1
        }
        return {
            "source": self.source,
            "rows": self.rows,
            "partitions": self.partitions,
            "part_files": self.files,
            "bytes_on_disk": self.bytes_on_disk,
            "date_range": {
                "first_trade_date": trade_dates[0].isoformat() if trade_dates else None,
                "last_trade_date": trade_dates[-1].isoformat() if trade_dates else None,
                "distinct_trade_dates": len(trade_dates),
                "min_timestamp_utc": self.min_timestamp_utc,
                "max_timestamp_utc": self.max_timestamp_utc,
            },
            "expiry_range": {
                "first_expiry": expiries[0].isoformat() if expiries else None,
                "last_expiry": expiries[-1].isoformat() if expiries else None,
                "distinct_expiries": len(expiries),
            },
            "distinct_contracts": len(self.contracts),
            "option_type_counts": dict(sorted(self.option_type_counts.items())),
            "strike_range": {"min": self.min_strike, "max": self.max_strike},
            "dte_distribution": {
                "min": dtes[0] if dtes else None,
                "max": dtes[-1] if dtes else None,
                "distinct_values": len(dtes),
                "counts": {str(d): self.dte_counts[d] for d in dtes},
            },
            "zero_volume": {
                "count": self.zero_volume,
                "rate_pct": round(100.0 * self.zero_volume / self.rows, 4) if self.rows else 0.0,
            },
            "missing_spot": {
                "count": self.missing_spot,
                "rate_pct": round(100.0 * self.missing_spot / self.rows, 4) if self.rows else 0.0,
                "spot_source_counts": dict(sorted(self.spot_source_counts.items())),
            },
            "duplicate_canonical_bars": self.duplicate_bars,
            "duplicate_examples": self.duplicate_examples,
            "invalid_ohlc_rows": self.invalid_ohlc,
            "null_open_interest": self.null_open_interest,
            "source_iv": {
                "null_or_nonpositive_count": self.null_source_iv,
                "rate_pct": round(100.0 * self.null_source_iv / self.rows, 4) if self.rows else 0.0,
            },
            "invariant_violations": {
                "partition_date_mismatch": self.partition_date_mismatches,
                "dte_mismatch": self.dte_mismatches,
                "expiry_before_trade_date": self.expiry_before_trade_date,
                "tradeable_mismatch": self.tradeable_mismatches,
            },
            "strike_relative_labels_per_contract": {
                "contracts_with_more_than_one_label": len(moving),
                "examples": dict(list(sorted(moving.items()))[:MAX_LABEL_EXAMPLES]),
            },
        }


def audit_store(root: str | Path, *, collect_labels: bool = True) -> StoreAudit:
    """Walk every partition of a canonical store and measure it exactly.

    Vectorised throughout: a 100M-row store is audited with NumPy/Arrow kernels
    over one partition at a time, never a per-row Python loop and never more
    than one partition resident.
    """
    root = Path(root)
    manifest = read_manifest(root)
    audit = StoreAudit(source=manifest["source"])
    audit.bytes_on_disk = store_size_bytes(root)

    for directory in list_partitions(root):
        trade_date = partition_trade_date(directory)
        audit.partitions += 1
        partition_keys: list[np.ndarray] = []

        for _part, table in iter_partition_tables(directory):
            audit.files += 1
            rows = table.num_rows
            audit.rows += rows
            if rows == 0:
                continue

            expiry = table.column("expiry_date").combine_chunks()
            strike = table.column("strike").combine_chunks()
            option_type = table.column("option_type").combine_chunks()
            stamp = table.column("timestamp_utc").combine_chunks()
            volume = table.column("volume").combine_chunks()
            dte = table.column("dte").combine_chunks()
            row_trade_date = table.column("trade_date").combine_chunks()

            expiry_days = expiry.cast(pa.int32()).to_numpy(zero_copy_only=False)
            trade_days = row_trade_date.cast(pa.int32()).to_numpy(zero_copy_only=False)
            stamp_us = stamp.cast(pa.int64()).to_numpy(zero_copy_only=False)
            strike_np = strike.to_numpy(zero_copy_only=False)
            volume_np = volume.to_numpy(zero_copy_only=False)
            dte_np = dte.to_numpy(zero_copy_only=False)
            # CE/PE only, so a single boolean discriminates the right.
            is_call = pc.equal(option_type, "CE").to_numpy(zero_copy_only=False)

            # ---- structural invariants (vectorised) -------------------------
            partition_epoch_day = (trade_date - _EPOCH).days
            audit.partition_date_mismatches += int(
                np.count_nonzero(trade_days != partition_epoch_day)
            )
            ist_days = (
                table.column("timestamp_ist").combine_chunks().cast(pa.int64()).to_numpy(
                    zero_copy_only=False
                )
                + _IST_OFFSET_US
            ) // _DAY_US
            audit.partition_date_mismatches += int(np.count_nonzero(ist_days != partition_epoch_day))
            audit.dte_mismatches += int(np.count_nonzero(dte_np != (expiry_days - trade_days)))
            audit.expiry_before_trade_date += int(np.count_nonzero(expiry_days < trade_days))
            tradeable = table.column("tradeable").combine_chunks().to_numpy(zero_copy_only=False)
            audit.tradeable_mismatches += int(np.count_nonzero(tradeable != (volume_np > 0)))

            # ---- OHLC ------------------------------------------------------
            open_ = table.column("open").combine_chunks().to_numpy(zero_copy_only=False)
            high = table.column("high").combine_chunks().to_numpy(zero_copy_only=False)
            low = table.column("low").combine_chunks().to_numpy(zero_copy_only=False)
            close = table.column("close").combine_chunks().to_numpy(zero_copy_only=False)
            bad = (
                (high < low)
                | (high < np.maximum(open_, close))
                | (low > np.minimum(open_, close))
                | (np.minimum(np.minimum(open_, high), np.minimum(low, close)) < 0.0)
            )
            audit.invalid_ohlc += int(np.count_nonzero(bad))

            # ---- counters --------------------------------------------------
            audit.zero_volume += int(np.count_nonzero(volume_np == 0))
            calls = int(np.count_nonzero(is_call))
            audit.option_type_counts["CE"] += calls
            audit.option_type_counts["PE"] += rows - calls
            values, counts = np.unique(dte_np, return_counts=True)
            for value, count in zip(values.tolist(), counts.tolist()):
                audit.dte_counts[int(value)] += count

            audit.null_open_interest += table.column("open_interest").null_count
            audit.missing_spot += table.column("spot").null_count
            audit.null_source_iv += table.column("meta_source_iv").null_count

            spot_source = table.column("meta_spot_source").combine_chunks()
            for entry in pc.value_counts(spot_source):
                label = entry["values"].as_py()
                audit.spot_source_counts[label or "unset"] += entry["counts"].as_py()

            # ---- ranges ----------------------------------------------------
            audit.trade_dates.add(trade_date)
            audit.expiry_dates.update(
                _EPOCH + timedelta(days=int(d)) for d in np.unique(expiry_days).tolist()
            )
            lo = float(strike_np.min())
            hi = float(strike_np.max())
            audit.min_strike = lo if audit.min_strike is None else min(audit.min_strike, lo)
            audit.max_strike = hi if audit.max_strike is None else max(audit.max_strike, hi)
            first = _iso_from_us(int(stamp_us.min()))
            last = _iso_from_us(int(stamp_us.max()))
            if audit.min_timestamp_utc is None or first < audit.min_timestamp_utc:
                audit.min_timestamp_utc = first
            if audit.max_timestamp_utc is None or last > audit.max_timestamp_utc:
                audit.max_timestamp_utc = last

            # ---- distinct contracts ---------------------------------------
            contract_keys = np.unique(
                np.rec.fromarrays(
                    [expiry_days, strike_np, is_call], names="e,s,c"
                )
            )
            for entry in contract_keys:
                audit.contracts.add(
                    (
                        _EPOCH + timedelta(days=int(entry["e"])),
                        float(entry["s"]),
                        "CE" if entry["c"] else "PE",
                    )
                )

            # ---- exact duplicate keys (accumulated across part files) -------
            partition_keys.append(
                np.rec.fromarrays(
                    [expiry_days, strike_np, is_call, stamp_us], names="e,s,c,t"
                )
            )

            # ---- expiry_code -> expiry ------------------------------------
            code_column = table.column("meta_expiry_code").combine_chunks()
            if code_column.null_count < rows:
                codes = code_column.fill_null(-1).cast(pa.int32()).to_numpy(zero_copy_only=False)
                pairs = np.unique(np.rec.fromarrays([codes, expiry_days], names="k,e"))
                for entry in pairs:
                    code = int(entry["k"])
                    if code < 0:
                        continue
                    audit.code_to_expiry.setdefault((trade_date, code), set()).add(
                        _EPOCH + timedelta(days=int(entry["e"]))
                    )

            # ---- strike_relative labels per physical contract --------------
            label_column = table.column("meta_strike_relative").combine_chunks()
            if collect_labels and label_column.null_count < rows:
                labels = np.asarray(label_column.fill_null("").to_pylist(), dtype=object)
                combos = np.unique(
                    np.rec.fromarrays(
                        [expiry_days, strike_np, is_call, labels.astype("U12")],
                        names="e,s,c,l",
                    )
                )
                for entry in combos:
                    if not entry["l"]:
                        continue
                    key = (
                        _EPOCH + timedelta(days=int(entry["e"])),
                        float(entry["s"]),
                        "CE" if entry["c"] else "PE",
                    )
                    audit.contract_labels.setdefault(key, set()).add(str(entry["l"]))

        if partition_keys:
            combined = np.concatenate(partition_keys)
            unique, counts = np.unique(combined, return_counts=True)
            repeated = int((counts - 1).sum())
            audit.duplicate_bars += repeated
            if repeated and len(audit.duplicate_examples) < 10:
                for entry, count in zip(unique[counts > 1][:10], counts[counts > 1][:10]):
                    audit.duplicate_examples.append(
                        f"{_EPOCH + timedelta(days=int(entry['e']))}|{float(entry['s']):g}|"
                        f"{'CE' if entry['c'] else 'PE'}@{_iso_from_us(int(entry['t']))} "
                        f"x{int(count)}"
                    )

    return audit


def check_expiry_code_consistency(
    audit: StoreAudit, calendar: ListedExpiryCalendar
) -> dict[str, Any]:
    """Every (trade_date, expiry_code) in the store must map to exactly one expiry."""
    ambiguous: list[str] = []
    disagreeing: list[str] = []
    checked = 0
    for (trade_date, code), expiries in sorted(audit.code_to_expiry.items()):
        checked += 1
        if len(expiries) != 1:
            ambiguous.append(f"{trade_date} code{code} -> {sorted(e.isoformat() for e in expiries)}")
            continue
        stored = next(iter(expiries))
        expected = calendar.resolve_expiry_code(trade_date, code)
        if stored != expected:
            disagreeing.append(f"{trade_date} code{code}: store={stored} authority={expected}")
    return {
        "pairs_checked": checked,
        "ambiguous_pairs": ambiguous[:20],
        "ambiguous_count": len(ambiguous),
        "disagreeing_with_authority": disagreeing[:20],
        "disagreeing_count": len(disagreeing),
        "passed": not ambiguous and not disagreeing and checked > 0,
    }


def check_manifest_agreement(root: str | Path, audit: StoreAudit) -> dict[str, Any]:
    manifest = read_manifest(root)
    return {
        "manifest_rows": manifest["rows"],
        "audited_rows": audit.rows,
        "manifest_partitions": manifest["partitions"],
        "audited_partitions": audit.partitions,
        "manifest_files": manifest["files"],
        "audited_files": audit.files,
        "passed": (
            manifest["rows"] == audit.rows
            and manifest["partitions"] == audit.partitions
            and manifest["files"] == audit.files
        ),
    }
