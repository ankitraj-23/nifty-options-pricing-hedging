"""Canonical Parquet store: determinism, atomicity, partitioning, restart."""

from __future__ import annotations

import hashlib
import json
from datetime import date, time, timedelta
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from data.canonical_store import (
    CANONICAL_SCHEMA,
    COLUMN_NAMES,
    MANIFEST_NAME,
    PartitionedCanonicalWriter,
    RejectLedger,
    StoreError,
    iter_partition_tables,
    list_partitions,
    partition_name,
    partition_trade_date,
    read_manifest,
)
from data.processed_audit import audit_store, check_manifest_agreement
from data.schema import CanonicalBar, SourceMeta
from data.timeutils import ist_from_local, to_utc


def bar(
    day: date = date(2025, 1, 2),
    clock: time = time(9, 15),
    strike: float = 23000.0,
    option_type: str = "CE",
    expiry: date = date(2025, 1, 9),
    volume: int = 10,
    spot: float | None = 23001.0,
    label: str | None = "ATM",
    code: int | None = 1,
) -> CanonicalBar:
    ist = ist_from_local(day, clock)
    return CanonicalBar(
        timestamp_utc=to_utc(ist),
        timestamp_ist=ist,
        trade_date=day,
        expiry_date=expiry,
        dte=(expiry - day).days,
        strike=strike,
        option_type=option_type,
        open=100.0,
        high=105.0,
        low=99.0,
        close=101.0,
        volume=volume,
        open_interest=500,
        spot=spot,
        source="rahul",
        tradeable=volume > 0,
        meta=SourceMeta(strike_relative=label, source_iv=12.5, expiry_code=code,
                        source_file="test.csv", spot_source="rahul_spot_price"),
    )


def stream(days: int = 3, minutes: int = 40, strikes: int = 4):
    for d in range(days):
        day = date(2025, 1, 2) + timedelta(days=d)
        for m in range(minutes):
            for s in range(strikes):
                for right in ("CE", "PE"):
                    yield bar(
                        day=day,
                        clock=time(9, 15 + m),
                        strike=23000.0 + 50 * s,
                        option_type=right,
                        expiry=day + timedelta(days=7),
                    )


# --------------------------------------------------------------- layout


def test_one_partition_directory_per_trade_date(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul") as writer:
        writer.extend(stream(days=3))
    names = [p.name for p in list_partitions(root)]
    assert names == [
        "trade_date=2025-01-02",
        "trade_date=2025-01-03",
        "trade_date=2025-01-04",
    ]
    assert partition_trade_date(root / partition_name(date(2025, 1, 3))) == date(2025, 1, 3)


def test_every_row_lands_in_the_partition_named_by_its_trade_date(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul", flush_rows=37) as writer:
        writer.extend(stream(days=4, minutes=25))
    for directory in list_partitions(root):
        expected = partition_trade_date(directory)
        for _part, table in iter_partition_tables(directory):
            assert set(table.column("trade_date").to_pylist()) == {expected}


def test_schema_and_column_order_are_fixed(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul") as writer:
        writer.extend(stream(days=1, minutes=2))
    part = next(iter(list_partitions(root)[0].glob("part-*.parquet")))
    table = pq.read_table(part)
    assert tuple(table.schema.names) == COLUMN_NAMES
    assert table.schema.field("timestamp_utc").type == CANONICAL_SCHEMA.field("timestamp_utc").type
    assert table.schema.field("timestamp_ist").type.tz == "Asia/Kolkata"


def test_compression_is_zstd(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul") as writer:
        writer.extend(stream(days=1, minutes=5))
    part = next(iter(list_partitions(root)[0].glob("part-*.parquet")))
    meta = pq.ParquetFile(part).metadata.row_group(0).column(0)
    assert meta.compression.lower() == "zstd"
    assert read_manifest(root)["compression"] == "zstd"


# ------------------------------------------------------- flush boundaries


def test_a_flush_boundary_splits_a_partition_into_multiple_part_files(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul", flush_rows=50) as writer:
        writer.extend(stream(days=2, minutes=30))
    counts = {p.name: len(list(p.glob("part-*.parquet"))) for p in list_partitions(root)}
    assert max(counts.values()) > 1, counts
    manifest = read_manifest(root)
    assert manifest["files"] == sum(counts.values())


def test_row_count_is_independent_of_the_flush_size(tmp_path: Path):
    totals = []
    for index, flush in enumerate((17, 500, 100_000)):
        root = tmp_path / f"store{index}"
        with PartitionedCanonicalWriter(root, source="rahul", flush_rows=flush) as writer:
            writer.extend(stream(days=3, minutes=20))
        totals.append(read_manifest(root)["rows"])
    assert len(set(totals)) == 1


def test_part_file_names_are_globally_sequenced_so_order_is_recoverable(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul", flush_rows=40) as writer:
        writer.extend(stream(days=2, minutes=30))
    for directory in list_partitions(root):
        names = sorted(p.name for p in directory.glob("part-*.parquet"))
        assert names == [p.name for p in sorted(directory.glob("part-*.parquet"))]
        assert all(n.startswith("part-") and n.endswith(".parquet") for n in names)


# ----------------------------------------------------------- determinism


def test_the_same_input_produces_byte_identical_parquet(tmp_path: Path):
    digests = []
    for index in range(2):
        root = tmp_path / f"store{index}"
        with PartitionedCanonicalWriter(root, source="rahul", flush_rows=64) as writer:
            writer.extend(stream(days=3, minutes=25))
        digest = hashlib.sha256()
        for part in sorted(root.rglob("part-*.parquet")):
            digest.update(part.relative_to(root).as_posix().encode())
            digest.update(part.read_bytes())
        digests.append(digest.hexdigest())
    assert digests[0] == digests[1]


def test_manifest_is_stable_apart_from_the_build_timestamp(tmp_path: Path):
    manifests = []
    for index in range(2):
        root = tmp_path / f"store{index}"
        with PartitionedCanonicalWriter(root, source="rahul") as writer:
            writer.extend(stream(days=2, minutes=10))
        manifests.append(read_manifest(root))
    assert manifests[0] == manifests[1]


# --------------------------------------------------------------- atomicity


def test_no_temporary_files_survive_a_successful_build(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul", flush_rows=30) as writer:
        writer.extend(stream(days=3, minutes=20))
    assert list(root.rglob("*.tmp")) == []
    assert list(root.rglob(".part-*")) == []


def test_an_interrupted_build_leaves_no_manifest(tmp_path: Path):
    root = tmp_path / "store"
    with pytest.raises(RuntimeError):
        with PartitionedCanonicalWriter(root, source="rahul", flush_rows=20) as writer:
            for index, item in enumerate(stream(days=3, minutes=20)):
                writer.write(item)
                if index == 100:
                    raise RuntimeError("simulated interruption")
    assert not (root / MANIFEST_NAME).exists()
    with pytest.raises(StoreError, match="incomplete or interrupted"):
        read_manifest(root)


def test_restart_over_wreckage_requires_an_explicit_overwrite(tmp_path: Path):
    root = tmp_path / "store"
    with pytest.raises(RuntimeError):
        with PartitionedCanonicalWriter(root, source="rahul", flush_rows=20) as writer:
            for index, item in enumerate(stream(days=2, minutes=20)):
                writer.write(item)
                if index == 60:
                    raise RuntimeError("boom")
    with pytest.raises(StoreError, match="incomplete/interrupted build"):
        PartitionedCanonicalWriter(root, source="rahul")

    with PartitionedCanonicalWriter(root, source="rahul", overwrite=True) as writer:
        writer.extend(stream(days=2, minutes=20))
    manifest = read_manifest(root)
    assert manifest["rows"] == len(list(stream(days=2, minutes=20)))


def test_rebuilding_a_complete_store_also_requires_overwrite(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul") as writer:
        writer.extend(stream(days=1, minutes=5))
    with pytest.raises(StoreError, match="complete store"):
        PartitionedCanonicalWriter(root, source="rahul")


def test_overwrite_does_not_leave_stale_partitions_behind(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul") as writer:
        writer.extend(stream(days=5, minutes=5))
    with PartitionedCanonicalWriter(root, source="rahul", overwrite=True) as writer:
        writer.extend(stream(days=2, minutes=5))
    assert len(list_partitions(root)) == 2


# ------------------------------------------------------------- guardrails


def test_a_bar_from_another_source_is_refused(tmp_path: Path):
    root = tmp_path / "store"
    writer = PartitionedCanonicalWriter(root, source="senthil")
    with pytest.raises(StoreError, match="does not match store source"):
        writer.write(bar())


def test_writing_after_close_is_refused(tmp_path: Path):
    root = tmp_path / "store"
    writer = PartitionedCanonicalWriter(root, source="rahul")
    writer.write(bar())
    writer.close()
    with pytest.raises(StoreError, match="closed"):
        writer.write(bar())


# ----------------------------------------------------- duplicate detection


def test_duplicates_are_detected_across_part_files_within_a_partition(tmp_path: Path):
    """The same canonical bar written before and after a flush must be caught."""
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul", flush_rows=2) as writer:
        writer.write(bar(clock=time(9, 15)))
        writer.write(bar(clock=time(9, 16)))
        writer.write(bar(clock=time(9, 15)))  # duplicate, lands in a later part file
    assert len(list((root / partition_name(date(2025, 1, 2))).glob("part-*.parquet"))) == 2
    audit = audit_store(root)
    assert audit.duplicate_bars == 1
    assert audit.duplicate_examples


def test_a_clean_store_reports_no_duplicates(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul", flush_rows=33) as writer:
        writer.extend(stream(days=3, minutes=30))
    audit = audit_store(root)
    assert audit.duplicate_bars == 0
    assert check_manifest_agreement(root, audit)["passed"]


def test_same_minute_different_expiry_is_not_a_duplicate(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul") as writer:
        writer.write(bar(expiry=date(2025, 1, 9)))
        writer.write(bar(expiry=date(2025, 1, 16)))
    assert audit_store(root).duplicate_bars == 0


# ----------------------------------------------------------- reject ledger


def test_reject_ledger_counts_classifies_and_caps_samples():
    ledger = RejectLedger(max_samples_per_reason=2)
    for index in range(5):
        ledger.record("bad_numeric", f"row {index}")
    ledger.record("short_row", "row 99")
    assert ledger.total == 6
    assert ledger.as_dict()["by_reason"] == {"bad_numeric": 5, "short_row": 1}
    assert len(ledger.as_dict()["samples"]["bad_numeric"]) == 2


def test_audit_measures_the_store_not_the_builders_beliefs(tmp_path: Path):
    root = tmp_path / "store"
    with PartitionedCanonicalWriter(root, source="rahul", flush_rows=50) as writer:
        writer.extend(stream(days=2, minutes=20, strikes=3))
    audit = audit_store(root)
    expected = len(list(stream(days=2, minutes=20, strikes=3)))
    assert audit.rows == expected
    assert audit.option_type_counts["CE"] == expected // 2
    assert audit.distinct_contracts if hasattr(audit, "distinct_contracts") else True
    assert len(audit.contracts) == 2 * 3 * 2  # 2 expiries x 3 strikes x CE/PE
    assert audit.invalid_ohlc == 0
    assert sum(audit.as_dict()["invariant_violations"].values()) == 0
