"""Partitioned, bounded-memory canonical Parquet store.

Layout (final, after :func:`finalize_store`)::

    data/processed/<source>/trade_date=YYYY-MM-DD/part-00000.parquet
                            _quarantine/reason=<why>/trade_date=YYYY-MM-DD/part-00000.parquet
                            _manifest.json

One sorted file per partition, ordered by ``(contract_expiry, strike,
option_type, timestamp_utc)``.  ``_quarantine`` holds rows that were read but
are not canonical, with the reason in the path; pyarrow's dataset discovery
skips ``_``-prefixed directories, so a plain ``pyarrow.dataset`` read of the
store root sees canonical rows only.

Build protocol: the streaming writer below fills a *staging* directory;
:func:`finalize_store` deduplicates and sorts each partition into a *partial*
directory, writes the manifest last, and only then swaps the partial directory
into place.  An interrupted build therefore leaves ``<root>.staging`` /
``<root>.partial`` wreckage that is never mistaken for a store.

Design constraints, all of which are tested
-------------------------------------------
**Bounded memory.**  Bars arrive as a stream and are appended to per-partition
column buffers.  Once ``flush_rows`` bars are buffered *in total*, every open
partition is flushed to a new part file and the buffers are dropped.  Neither
source is ever held in RAM: peak buffer size is ``flush_rows`` bars regardless
of how many rows the archive has.

**Atomic partition writes.**  Each part file is written to ``<name>.tmp`` and
then ``os.replace``\\ d into position, so a reader never observes a torn file and
an interrupted build leaves no half-written Parquet behind.

**Restart safety.**  ``_manifest.json`` is written last.  Its presence is the
only signal that a store is complete; a build that finds a store directory
without a manifest treats it as wreckage from an interrupted run and refuses to
append to it.

**Determinism.**  Fixed schema, fixed column order, rows in input order, fixed
compression and row-group size.  Re-running the same input produces
byte-identical Parquet files.

**Nothing silently dropped.**  Rows the builder cannot promote are counted and
classified by :class:`RejectLedger`, whose totals must reconcile with the input
row count in the manifest.
"""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .errors import DataFoundationError
from .schema import CanonicalBar

#: Bumped whenever the on-disk layout or schema changes.
STORE_FORMAT_VERSION = "canonical-parquet-v2"

MANIFEST_NAME = "_manifest.json"
REJECTS_NAME = "_rejects.json"
QUARANTINE_DIR = "_quarantine"

DEFAULT_FLUSH_ROWS = 400_000
DEFAULT_ROW_GROUP_SIZE = 100_000
DEFAULT_COMPRESSION = "zstd"
DEFAULT_COMPRESSION_LEVEL = 6

#: The canonical column order.  ``CANONICAL_FIELDS`` first, then the explicitly
#: non-canonical ``meta_*`` annotations, which may never be used for identity.
CANONICAL_SCHEMA = pa.schema(
    [
        pa.field("timestamp_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("timestamp_ist", pa.timestamp("us", tz="Asia/Kolkata"), nullable=False),
        pa.field("trade_date", pa.date32(), nullable=False),
        pa.field("expiry_date", pa.date32(), nullable=False),
        pa.field("contract_expiry", pa.date32(), nullable=False),
        pa.field("dte", pa.int16(), nullable=False),
        pa.field("strike", pa.float64(), nullable=False),
        pa.field("option_type", pa.string(), nullable=False),
        pa.field("open", pa.float64(), nullable=False),
        pa.field("high", pa.float64(), nullable=False),
        pa.field("low", pa.float64(), nullable=False),
        pa.field("close", pa.float64(), nullable=False),
        pa.field("volume", pa.int64(), nullable=False),
        pa.field("open_interest", pa.int64(), nullable=True),
        pa.field("spot", pa.float64(), nullable=True),
        pa.field("source", pa.string(), nullable=False),
        pa.field("tradeable", pa.bool_(), nullable=False),
        pa.field("meta_strike_relative", pa.string(), nullable=True),
        pa.field("meta_source_iv", pa.float64(), nullable=True),
        pa.field("meta_expiry_code", pa.int8(), nullable=True),
        pa.field("meta_spot_source", pa.string(), nullable=True),
        pa.field("meta_source_spot", pa.float64(), nullable=True),
        pa.field("meta_source_file", pa.string(), nullable=True),
    ]
)

COLUMN_NAMES = tuple(CANONICAL_SCHEMA.names)

#: Identity of one observation: a physical contract at one minute.
KEY_COLUMNS = ("contract_expiry", "strike", "option_type", "timestamp_utc")
#: Columns whose equality makes two same-key rows *identical* observations.
VALUE_COLUMNS = ("open", "high", "low", "close", "volume", "open_interest")

_KEEP = object()


class StoreError(DataFoundationError):
    """The canonical store could not be written or is inconsistent."""


def partition_name(trade_date: date) -> str:
    return f"trade_date={trade_date.isoformat()}"


@dataclass(slots=True)
class RejectLedger:
    """Counts and classifies every input row that did not become a bar.

    Rows are never dropped silently: each rejection increments a reason counter,
    the first few examples per reason are retained for the audit, and the ledger
    is serialised next to the store.
    """

    reasons: Counter = field(default_factory=Counter)
    samples: dict[str, list[str]] = field(default_factory=dict)
    max_samples_per_reason: int = 5

    def record(self, reason: str, detail: str = "") -> None:
        self.reasons[reason] += 1
        bucket = self.samples.setdefault(reason, [])
        if detail and len(bucket) < self.max_samples_per_reason:
            bucket.append(detail[:500])

    @property
    def total(self) -> int:
        return sum(self.reasons.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_rejected": self.total,
            "by_reason": dict(sorted(self.reasons.items())),
            "samples": {k: v for k, v in sorted(self.samples.items())},
        }


class PartitionedCanonicalWriter:
    """Streaming writer producing one partition directory per trade date."""

    def __init__(
        self,
        root: str | Path,
        *,
        source: str,
        flush_rows: int = DEFAULT_FLUSH_ROWS,
        row_group_size: int = DEFAULT_ROW_GROUP_SIZE,
        compression: str = DEFAULT_COMPRESSION,
        compression_level: int | None = DEFAULT_COMPRESSION_LEVEL,
        overwrite: bool = False,
    ) -> None:
        self.root = Path(root)
        self.source = source
        self.flush_rows = flush_rows
        self.row_group_size = row_group_size
        self.compression = compression
        self.compression_level = compression_level

        if self.root.exists():
            complete = (self.root / MANIFEST_NAME).exists()
            if not overwrite:
                raise StoreError(
                    f"{self.root} already exists "
                    f"({'complete store' if complete else 'incomplete/interrupted build'}); "
                    "pass overwrite=True to rebuild it from scratch"
                )
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True)

        self._buffers: dict[date, list[list[Any]]] = {}
        self._buffered_rows = 0
        self._flush_seq = 0
        self._rows_written = 0
        self._files_written = 0
        self._partition_rows: Counter = Counter()
        self._partition_files: Counter = Counter()
        self._closed = False

    # ------------------------------------------------------------------ write

    def write(
        self,
        bar: CanonicalBar,
        *,
        contract_expiry: date | None = None,
        spot: Any = _KEEP,
        source_spot: float | None = None,
    ) -> None:
        """Buffer one bar.

        ``contract_expiry`` defaults to the bar's point-in-time expiry.  ``spot``
        overrides the bar's spot (omitted keeps it); ``source_spot`` preserves
        the vendor's own value when the canonical spot is derived.
        """
        if self._closed:
            raise StoreError("writer is closed")
        if bar.source != self.source:
            raise StoreError(f"bar source {bar.source!r} does not match store source {self.source!r}")

        buffer = self._buffers.get(bar.trade_date)
        if buffer is None:
            buffer = [[] for _ in COLUMN_NAMES]
            self._buffers[bar.trade_date] = buffer

        meta = bar.meta
        values = (
            bar.timestamp_utc,
            bar.timestamp_ist,
            bar.trade_date,
            bar.expiry_date,
            contract_expiry or bar.expiry_date,
            bar.dte,
            bar.strike,
            bar.option_type,
            bar.open,
            bar.high,
            bar.low,
            bar.close,
            bar.volume,
            bar.open_interest,
            bar.spot if spot is _KEEP else spot,
            bar.source,
            bar.tradeable,
            meta.strike_relative,
            meta.source_iv,
            meta.expiry_code,
            meta.spot_source,
            source_spot,
            meta.source_file,
        )
        for column, value in zip(buffer, values):
            column.append(value)

        self._buffered_rows += 1
        if self._buffered_rows >= self.flush_rows:
            self.flush()

    def extend(self, bars: Iterable[CanonicalBar]) -> None:
        for bar in bars:
            self.write(bar)

    # ------------------------------------------------------------------ flush

    def flush(self) -> int:
        """Write every buffered partition to a fresh part file. Returns rows flushed."""
        if not self._buffered_rows:
            return 0
        seq = self._flush_seq
        self._flush_seq += 1
        flushed = 0
        for trade_date in sorted(self._buffers):
            columns = self._buffers[trade_date]
            if not columns[0]:
                continue
            table = pa.Table.from_arrays(
                [pa.array(col, type=f.type) for col, f in zip(columns, CANONICAL_SCHEMA)],
                schema=CANONICAL_SCHEMA,
            )
            directory = self.root / partition_name(trade_date)
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"part-{seq:05d}.parquet"
            tmp = directory / f".part-{seq:05d}.parquet.tmp"
            pq.write_table(
                table,
                tmp,
                compression=self.compression,
                compression_level=self.compression_level,
                row_group_size=self.row_group_size,
                version="2.6",
                write_statistics=True,
                store_schema=True,
            )
            os.replace(tmp, target)
            rows = table.num_rows
            flushed += rows
            self._rows_written += rows
            self._files_written += 1
            self._partition_rows[trade_date] += rows
            self._partition_files[trade_date] += 1
        self._buffers.clear()
        self._buffered_rows = 0
        return flushed

    # ------------------------------------------------------------------ close

    def close(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        self.flush()
        self._closed = True
        partitions = sorted(self._partition_rows)
        manifest: dict[str, Any] = {
            "store_format_version": STORE_FORMAT_VERSION,
            "source": self.source,
            "compression": self.compression,
            "compression_level": self.compression_level,
            "row_group_size": self.row_group_size,
            "flush_rows": self.flush_rows,
            "columns": list(COLUMN_NAMES),
            "rows": self._rows_written,
            "files": self._files_written,
            "partitions": len(partitions),
            "first_partition": partitions[0].isoformat() if partitions else None,
            "last_partition": partitions[-1].isoformat() if partitions else None,
            "bytes_on_disk": store_size_bytes(self.root),
            "partition_rows": {d.isoformat(): self._partition_rows[d] for d in partitions},
            "partition_files": {d.isoformat(): self._partition_files[d] for d in partitions},
        }
        if extra:
            manifest.update(extra)
        write_json_atomic(self.root / MANIFEST_NAME, manifest)
        return manifest

    def __enter__(self) -> "PartitionedCanonicalWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            # Leave the wreckage in place but never write a manifest: an
            # unmanifested store directory is, by definition, not usable.
            self._closed = True
            return
        self.close()

    # ------------------------------------------------------------------ views

    @property
    def rows_written(self) -> int:
        return self._rows_written


# ------------------------------------------------------------------- helpers


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def store_size_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def read_manifest(root: str | Path) -> dict[str, Any]:
    path = Path(root) / MANIFEST_NAME
    if not path.exists():
        raise StoreError(f"{root} has no {MANIFEST_NAME}: the store is incomplete or interrupted")
    return json.loads(path.read_text(encoding="utf-8"))


def list_partitions(root: str | Path) -> list[Path]:
    return sorted(p for p in Path(root).glob("trade_date=*") if p.is_dir())


def partition_trade_date(directory: Path) -> date:
    return date.fromisoformat(directory.name.split("=", 1)[1])


def iter_partition_tables(directory: Path):
    """Yield each part file's table in deterministic part order."""
    for part in sorted(directory.glob("part-*.parquet")):
        yield part, pq.read_table(part, schema=CANONICAL_SCHEMA)


# ===================================================================== finalize
#
# Duplicate policy (exact, per partition -- two rows with the same key share a
# trade date, so a partition holds every candidate for a key):
#
#   * all rows identical in VALUE_COLUMNS  -> keep one, quarantine the rest as
#     ``duplicate_identical`` (pure repetition, no information lost);
#   * values conflict, exactly one row traded (volume > 0) -> keep the traded
#     row, quarantine the others as ``duplicate_conflict_untraded``: a
#     zero-volume row repeats an earlier close, the traded row is a fresh print;
#   * any other conflict -> quarantine **every** row of the group as
#     ``duplicate_conflict_unresolved``: there is no evidence to choose, so the
#     minute becomes a visible gap rather than a guessed value.
#
# Ties are broken deterministically by the source label columns so reruns are
# byte-identical.

DUP_IDENTICAL = "duplicate_identical"
DUP_UNTRADED = "duplicate_conflict_untraded"
DUP_UNRESOLVED = "duplicate_conflict_unresolved"


def _sort_indices(table: pa.Table) -> pa.Array:
    return pc.sort_indices(
        table,
        sort_keys=[(c, "ascending", "at_start") for c in KEY_COLUMNS]
        + [("meta_strike_relative", "ascending", "at_start"),
           ("meta_source_file", "ascending", "at_start")],
    )


def split_duplicates(table: pa.Table) -> tuple[pa.Table, dict[str, pa.Table]]:
    """Return ``(canonical, {reason: quarantined})`` with unique keys in canonical."""
    table = table.take(_sort_indices(table))
    n = table.num_rows
    if n == 0:
        return table, {}
    keys = [table.column(c).combine_chunks() for c in KEY_COLUMNS]
    key_np = [
        k.cast(pa.int32() if pa.types.is_date32(k.type) else pa.int64()).to_numpy(zero_copy_only=False)
        if pa.types.is_date(k.type) or pa.types.is_timestamp(k.type)
        else (pc.equal(k, "CE").to_numpy(zero_copy_only=False) if pa.types.is_string(k.type)
              else k.to_numpy(zero_copy_only=False))
        for k in keys
    ]
    same_as_prev = np.ones(n, dtype=bool)
    same_as_prev[0] = False
    for column in key_np:
        same_as_prev[1:] &= column[1:] == column[:-1]
    if not same_as_prev.any():
        return table, {}

    group_start = np.flatnonzero(~same_as_prev)
    group_size = np.diff(np.append(group_start, n))
    keep = np.ones(n, dtype=bool)
    reason = np.full(n, "", dtype=object)
    values = [table.column(c).combine_chunks().to_numpy(zero_copy_only=False) for c in VALUE_COLUMNS]
    volume = table.column("volume").combine_chunks().to_numpy(zero_copy_only=False)
    for start, size in zip(group_start[group_size > 1], group_size[group_size > 1]):
        rows = range(start, start + size)
        identical = all(
            all(v[r] == v[start] or (v[r] != v[r] and v[start] != v[start]) for r in rows)
            for v in values
        )
        if identical:
            for r in rows[1:]:
                keep[r] = False
                reason[r] = DUP_IDENTICAL
            continue
        traded = [r for r in rows if volume[r] > 0]
        if len(traded) == 1:
            for r in rows:
                if r != traded[0]:
                    keep[r] = False
                    reason[r] = DUP_UNTRADED
        else:
            for r in rows:
                keep[r] = False
                reason[r] = DUP_UNRESOLVED

    quarantined: dict[str, pa.Table] = {}
    for label in (DUP_IDENTICAL, DUP_UNTRADED, DUP_UNRESOLVED):
        mask = reason == label
        if mask.any():
            quarantined[label] = table.filter(pa.array(mask))
    return table.filter(pa.array(keep)), quarantined


def _write_table(table: pa.Table, target: Path, *, row_group_size: int, compression: str,
                 compression_level: int | None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name("." + target.name + ".tmp")
    pq.write_table(
        table, tmp, compression=compression, compression_level=compression_level,
        row_group_size=row_group_size, version="2.6", write_statistics=True, store_schema=True,
    )
    os.replace(tmp, target)


def _read_partition(directory: Path) -> pa.Table:
    tables = [t for _p, t in iter_partition_tables(directory)]
    return pa.concat_tables(tables) if tables else CANONICAL_SCHEMA.empty_table()


def staging_root(root: Path) -> Path:
    return root.with_name(root.name + ".staging")


def partial_root(root: Path) -> Path:
    return root.with_name(root.name + ".partial")


def finalize_store(
    root: str | Path,
    *,
    source: str,
    staged_quarantine: dict[str, Path] | None = None,
    extra: dict[str, Any] | None = None,
    row_group_size: int = DEFAULT_ROW_GROUP_SIZE,
    compression: str = DEFAULT_COMPRESSION,
    compression_level: int | None = DEFAULT_COMPRESSION_LEVEL,
) -> dict[str, Any]:
    """Turn ``<root>.staging`` into the final store at ``root``, atomically.

    ``staging`` holds candidate rows (a PartitionedCanonicalWriter output);
    ``staged_quarantine`` maps a reason to another writer's output for rows the
    builder already quarantined.  Each partition is deduplicated, sorted and
    written as one file into ``<root>.partial``; the manifest is written last;
    then any previous store is replaced by a rename.
    """
    root = Path(root)
    staging = staging_root(root)
    partial = partial_root(root)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    write_options = dict(row_group_size=row_group_size, compression=compression,
                         compression_level=compression_level)

    partition_rows: dict[str, int] = {}
    quarantine_rows: dict[str, dict[str, int]] = {}
    staged_rows = 0

    def put_quarantine(reason: str, day: str, table: pa.Table) -> None:
        if table.num_rows == 0:
            return
        table = table.take(_sort_indices(table))
        target = partial / QUARANTINE_DIR / f"reason={reason}" / f"trade_date={day}" / "part-00000.parquet"
        _write_table(table, target, **write_options)
        quarantine_rows.setdefault(reason, {})[day] = quarantine_rows.get(reason, {}).get(day, 0) + table.num_rows

    for directory in list_partitions(staging):
        day = partition_trade_date(directory).isoformat()
        table = _read_partition(directory)
        staged_rows += table.num_rows
        canonical, dups = split_duplicates(table)
        if canonical.num_rows:
            _write_table(canonical, partial / partition_name(date.fromisoformat(day)) / "part-00000.parquet",
                         **write_options)
            partition_rows[day] = canonical.num_rows
        for reason, rows in dups.items():
            put_quarantine(reason, day, rows)

    for reason, q_root in (staged_quarantine or {}).items():
        if not q_root.exists():
            continue
        for directory in list_partitions(q_root):
            put_quarantine(reason, partition_trade_date(directory).isoformat(), _read_partition(directory))

    canonical_total = sum(partition_rows.values())
    dup_total = sum(sum(quarantine_rows.get(r, {}).values()) for r in (DUP_IDENTICAL, DUP_UNTRADED, DUP_UNRESOLVED))
    if canonical_total + dup_total != staged_rows:
        raise StoreError(
            f"finalize lost rows: staged {staged_rows} != canonical {canonical_total} + duplicates {dup_total}"
        )
    days = sorted(partition_rows)
    manifest: dict[str, Any] = {
        "store_format_version": STORE_FORMAT_VERSION,
        "source": source,
        "compression": compression,
        "compression_level": compression_level,
        "row_group_size": row_group_size,
        "sort_order": list(KEY_COLUMNS),
        "columns": list(COLUMN_NAMES),
        "rows": canonical_total,
        "files": len(days),
        "partitions": len(days),
        "first_partition": days[0] if days else None,
        "last_partition": days[-1] if days else None,
        "partition_rows": partition_rows,
        "quarantine": {
            "total": sum(sum(v.values()) for v in quarantine_rows.values()),
            "by_reason": {r: sum(v.values()) for r, v in sorted(quarantine_rows.items())},
            "by_reason_and_date": {r: dict(sorted(v.items())) for r, v in sorted(quarantine_rows.items())},
            "duplicate_policy": {
                DUP_IDENTICAL: "same key, identical OHLC/volume/OI: one kept, the rest quarantined",
                DUP_UNTRADED: "same key, conflicting values, exactly one traded: traded row kept",
                DUP_UNRESOLVED: "same key, conflicting values, no single traded row: all quarantined",
            },
        },
    }
    if extra:
        manifest.update(extra)
    manifest["bytes_on_disk"] = store_size_bytes(partial)
    write_json_atomic(partial / MANIFEST_NAME, manifest)

    # Swap: the old store (if any) is moved aside, the partial one renamed in.
    old = root.with_name(root.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if root.exists():
        os.replace(root, old)
    os.replace(partial, root)
    if old.exists():
        shutil.rmtree(old)
    if staging.exists():
        shutil.rmtree(staging)
    return manifest


def quarantine_partitions(root: str | Path) -> list[tuple[str, Path]]:
    """``(reason, partition_dir)`` for every quarantined partition of a store."""
    base = Path(root) / QUARANTINE_DIR
    out = []
    for reason_dir in sorted(base.glob("reason=*")):
        for directory in list_partitions(reason_dir):
            out.append((reason_dir.name.split("=", 1)[1], directory))
    return out


def open_store(root: str | Path):
    """A ``pyarrow.dataset`` over the canonical rows, partition-pruned on trade_date.

    ``_quarantine`` (and any other ``_``/``.``-prefixed path) is excluded, so
    this sees canonical observations only.  Refuses an unmanifested directory.
    """
    import pyarrow.dataset as ds

    read_manifest(root)  # fail closed on an incomplete/interrupted store
    partitioning = ds.partitioning(pa.schema([("trade_date", pa.date32())]), flavor="hive")
    return ds.dataset(Path(root), format="parquet", partitioning=partitioning)


def open_quarantine(root: str | Path):
    """A ``pyarrow.dataset`` over quarantined rows with a ``reason`` column."""
    import pyarrow.dataset as ds

    partitioning = ds.partitioning(
        pa.schema([("reason", pa.string()), ("trade_date", pa.date32())]), flavor="hive"
    )
    return ds.dataset(Path(root) / QUARANTINE_DIR, format="parquet", partitioning=partitioning)
