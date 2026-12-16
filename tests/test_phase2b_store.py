"""Phase 2b: contract identity, finalize/dedup/quarantine, safe reruns, quality flags."""

from __future__ import annotations

import hashlib
import zipfile
from datetime import date, time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from data.build_store import (
    QUARANTINE_EXPIRY_NOT_LISTED,
    QUARANTINE_FOREIGN,
    QUARANTINE_NOT_LISTED,
    build_rahul,
    build_senthil,
)
from data.canonical_store import (
    DUP_IDENTICAL,
    DUP_UNRESOLVED,
    DUP_UNTRADED,
    MANIFEST_NAME,
    PartitionedCanonicalWriter,
    StoreError,
    finalize_store,
    iter_partition_tables,
    list_partitions,
    open_quarantine,
    open_store,
    partial_root,
    quarantine_partitions,
    read_manifest,
    split_duplicates,
    staging_root,
)
from data.contract_identity import ContractIdentity
from data.quality import add_flags, duplicate_key_mask, flags
from data.schema import CanonicalBar, SourceMeta
from data.timeutils import ist_from_local, to_utc

from tests.conftest import rahul_row, senthil_row

D = date


def bar(clock=time(9, 15), strike=23000.0, volume=10, close=101.0, label="ATM", expiry=D(2025, 1, 9),
        day=D(2025, 1, 2), option_type="CE") -> CanonicalBar:
    ist = ist_from_local(day, clock)
    return CanonicalBar(
        timestamp_utc=to_utc(ist), timestamp_ist=ist, trade_date=day, expiry_date=expiry,
        dte=(expiry - day).days, strike=strike, option_type=option_type, open=close, high=close + 1,
        low=max(close - 1, close / 2), close=close, volume=volume, open_interest=500, spot=23001.0, source="rahul",
        tradeable=volume > 0, meta=SourceMeta(strike_relative=label, expiry_code=1),
    )


def _stage(root: Path, bars) -> None:
    with PartitionedCanonicalWriter(staging_root(root), source="rahul", overwrite=True) as w:
        for b in bars:
            w.write(b)


def _rows(root: Path) -> pa.Table:
    return open_store(root).to_table()


# ------------------------------------------------------------ contract identity


def test_identity_follows_a_realignment_only_up_to_its_cutover():
    ident = ContractIdentity([(D(2025, 12, 24), D(2025, 12, 30), D(2025, 7, 31))])
    # Senthil's 2024 observation of the Dec-2025 quarterly: same physical contract.
    assert ident.contract_expiry(D(2025, 12, 24), D(2024, 6, 3)) == D(2025, 12, 30)
    assert ident.contract_expiry(D(2025, 12, 24), D(2025, 7, 31)) == D(2025, 12, 30)
    # After the cut-over the old date is never rewritten (no look-ahead merging).
    assert ident.contract_expiry(D(2025, 12, 24), D(2025, 8, 1)) == D(2025, 12, 24)
    assert ident.contract_expiry(D(2025, 12, 30), D(2024, 6, 3)) == D(2025, 12, 30)


def test_identity_follows_chained_realignments():
    ident = ContractIdentity([
        (D(2026, 3, 26), D(2026, 3, 31), D(2025, 7, 31)),
        (D(2026, 3, 31), D(2026, 3, 30), D(2025, 12, 26)),
    ])
    assert ident.contract_expiry(D(2026, 3, 26), D(2025, 5, 2)) == D(2026, 3, 30)
    assert ident.contract_expiry(D(2026, 3, 31), D(2025, 9, 1)) == D(2026, 3, 30)
    assert ident.contract_expiry(D(2026, 3, 30), D(2026, 1, 5)) == D(2026, 3, 30)


def test_identity_rejects_inconsistent_tables():
    with pytest.raises(ValueError):
        ContractIdentity([(D(2025, 1, 1), D(2025, 1, 1), D(2024, 1, 1))])
    with pytest.raises(ValueError):
        ContractIdentity([(D(2025, 1, 1), D(2025, 1, 2), D(2024, 1, 1)),
                          (D(2025, 1, 1), D(2025, 1, 3), D(2024, 1, 1))])


def test_repo_realignment_table_maps_the_senthil_december_2025_case():
    ident = ContractIdentity.from_csv()
    assert ident.contract_expiry(D(2025, 12, 24), D(2024, 12, 31)) == D(2025, 12, 30)
    assert len(ident.realigned_expiries) == 12


# ------------------------------------------------------------- duplicates


def test_duplicate_policy_identical_untraded_and_unresolved(tmp_path: Path):
    root = tmp_path / "store"
    _stage(root, [
        bar(clock=time(9, 15), label="ATM"), bar(clock=time(9, 15), label="ATM+1"),       # identical
        bar(clock=time(9, 16), volume=5, close=110, label="ATM"),
        bar(clock=time(9, 16), volume=0, close=90, label="ATM-5"),                         # one traded
        bar(clock=time(9, 17), volume=0, close=110, label="ATM"),
        bar(clock=time(9, 17), volume=0, close=90, label="ATM-5"),                         # unresolved
        bar(clock=time(9, 18)),                                                             # unique
    ])
    manifest = finalize_store(root, source="rahul")
    assert manifest["quarantine"]["by_reason"] == {DUP_IDENTICAL: 1, DUP_UNRESOLVED: 2, DUP_UNTRADED: 1}
    table = _rows(root)
    assert table.num_rows == 3
    assert not duplicate_key_mask(table).any()
    kept_916 = [r for r in table.to_pylist() if r["timestamp_ist"].minute == 16]
    assert kept_916[0]["close"] == 110 and kept_916[0]["volume"] == 5
    assert not [r for r in table.to_pylist() if r["timestamp_ist"].minute == 17]


def test_same_minute_different_contract_is_not_a_duplicate():
    bars = [bar(strike=23000.0), bar(strike=23050.0), bar(option_type="PE"), bar(expiry=D(2025, 1, 16))]
    canonical, quarantined = split_duplicates(_to_table(bars))
    assert canonical.num_rows == 4 and quarantined == {}


def _to_table(bars) -> pa.Table:
    from data.canonical_store import CANONICAL_SCHEMA, COLUMN_NAMES

    rows = []
    for b in bars:
        rows.append({
            "timestamp_utc": b.timestamp_utc, "timestamp_ist": b.timestamp_ist, "trade_date": b.trade_date,
            "expiry_date": b.expiry_date, "contract_expiry": b.expiry_date, "dte": b.dte, "strike": b.strike,
            "option_type": b.option_type, "open": b.open, "high": b.high, "low": b.low, "close": b.close,
            "volume": b.volume, "open_interest": b.open_interest, "spot": b.spot, "source": b.source,
            "tradeable": b.tradeable, "meta_strike_relative": b.meta.strike_relative,
            "meta_source_iv": None, "meta_expiry_code": 1, "meta_spot_source": None,
            "meta_source_spot": None, "meta_source_file": None,
        })
    return pa.Table.from_pylist(rows, schema=CANONICAL_SCHEMA).select(list(COLUMN_NAMES))


# --------------------------------------------------- finalize / safe reruns


def test_quarantine_is_invisible_to_a_plain_dataset_read(tmp_path: Path):
    root = tmp_path / "store"
    _stage(root, [bar(label="ATM"), bar(label="ATM+1")])
    finalize_store(root, source="rahul")
    assert _rows(root).num_rows == 1
    assert [r for r, _d in quarantine_partitions(root)] == [DUP_IDENTICAL]
    q = open_quarantine(root).to_table()
    assert q.column("reason").to_pylist() == [DUP_IDENTICAL]


def test_one_sorted_file_per_partition(tmp_path: Path):
    root = tmp_path / "store"
    _stage(root, [bar(clock=time(9, 20), strike=23050.0), bar(clock=time(9, 15)), bar(clock=time(9, 16))])
    finalize_store(root, source="rahul")
    [directory] = list_partitions(root)
    [(part, table)] = list(iter_partition_tables(directory))
    assert part.name == "part-00000.parquet"
    keys = list(zip(table.column("strike").to_pylist(), table.column("timestamp_utc").to_pylist()))
    assert keys == sorted(keys)


def test_finalize_swaps_atomically_and_leaves_no_wreckage(tmp_path: Path):
    root = tmp_path / "store"
    _stage(root, [bar()])
    finalize_store(root, source="rahul")
    first = read_manifest(root)
    _stage(root, [bar(), bar(clock=time(9, 16))])
    finalize_store(root, source="rahul")
    assert read_manifest(root)["rows"] == 2 and first["rows"] == 1
    assert not staging_root(root).exists() and not partial_root(root).exists()
    assert not root.with_name("store.old").exists()


def test_open_store_refuses_an_unmanifested_directory(tmp_path: Path):
    (tmp_path / "store" / "trade_date=2025-01-02").mkdir(parents=True)
    with pytest.raises(StoreError):
        open_store(tmp_path / "store")


def test_partial_wreckage_is_never_a_store_and_is_replaced(tmp_path: Path):
    root = tmp_path / "store"
    partial = partial_root(root)
    (partial / "trade_date=2025-01-02").mkdir(parents=True)
    (partial / "trade_date=2025-01-02" / "part-00000.parquet").write_bytes(b"torn")
    assert not (root / MANIFEST_NAME).exists()
    with pytest.raises(StoreError):
        read_manifest(root)
    _stage(root, [bar()])
    finalize_store(root, source="rahul")
    assert read_manifest(root)["rows"] == 1


def test_reruns_are_byte_identical(tmp_path: Path):
    digests = []
    for run in range(2):
        root = tmp_path / f"run{run}"
        _stage(root, [bar(clock=time(9, 15 + m), strike=23000.0 + 50 * k) for m in range(10) for k in range(3)])
        finalize_store(root, source="rahul")
        part = next(list_partitions(root)[0].glob("*.parquet"))
        digests.append(hashlib.sha256(part.read_bytes()).hexdigest())
    assert digests[0] == digests[1]


# ------------------------------------------------------- Rahul quarantine rules


def _official(tmp_path: Path, strikes=(23000.0, 23650.0)) -> Path:
    directory = tmp_path / "official"
    directory.mkdir(exist_ok=True)
    head = "trade_date,expiry_date,actual_expiry_date,strike,option_type,open,high,low,close,open_interest,volume_contracts"
    lines = [head] + [f"2025-01-01,{e},{e},{k:g},{o},1,1,1,1,1,1"
                      for e in ("2025-01-02", "2025-01-09", "2025-01-16") for k in strikes for o in ("CE", "PE")]
    (directory / "nifty_contracts_20250101.csv").write_text("\n".join(lines) + "\n")
    return directory


def _rahul_inputs(tmp_path: Path) -> dict:
    listings = tmp_path / "listings.csv"
    listings.write_text("trade_date,rank,expiry_date,contract_count\n"
                        "2025-01-01,1,2025-01-02,1\n2025-01-01,2,2025-01-09,1\n2025-01-01,3,2025-01-16,1\n")
    trade_dates = tmp_path / "td.csv"
    trade_dates.write_text("trade_date,expiry_codes\n2025-01-01,1 2 3\n")
    return dict(listings_csv=listings, trade_dates_csv=trade_dates, official_dir=_official(tmp_path),
                out_root=tmp_path / "store")


def test_rahul_quarantines_foreign_and_unlisted_rows_and_uses_consensus_spot(tmp_path: Path, make_rahul_zip):
    stamp = "2025-01-01T03:45:00+00:00"
    rows = [
        rahul_row(timestamp=stamp, strike_price=23650.0, spot_price=23649.0, volume=75),
        rahul_row(timestamp=stamp, strike_price=23000.0, option_type="PE", spot_price=23651.0, volume=75),
        # BANKNIFTY-like row: zero volume, spot ~2x the minute consensus.
        rahul_row(timestamp=stamp, strike_price=49200.0, spot_price=51176.8, volume=0, strike_relative="ATM-10"),
        # NIFTY-like spot but a strike NSE did not list that day.
        rahul_row(timestamp=stamp, strike_price=23100.0, spot_price=23650.0, volume=0, strike_relative="ATM-9"),
    ]
    manifest = build_rahul(zip_path=make_rahul_zip(rows), **_rahul_inputs(tmp_path))
    assert manifest["quarantine"]["by_reason"] == {QUARANTINE_FOREIGN: 1, QUARANTINE_NOT_LISTED: 1}
    assert manifest["reconciliation"]["reconciles"] is True
    table = _rows(tmp_path / "store").to_pylist()
    assert len(table) == 2
    assert {r["spot"] for r in table} == {23650.0}            # median of the two traded rows
    assert {r["meta_source_spot"] for r in table} == {23649.0, 23651.0}
    assert {r["contract_expiry"] for r in table} == {D(2025, 1, 2)}


# ------------------------------------------------------- Senthil identity


def _senthil_zip(tmp_path: Path, members: dict[str, list[str]], index_day: str) -> Path:
    path = tmp_path / "senthil.zip"
    head = "datetime,strike_price,right,open,high,low,close,open_interest,volume"
    with zipfile.ZipFile(path, "w") as z:
        for name, rows in members.items():
            z.writestr(name, "\n".join([head, *rows]) + "\n")
        z.writestr("2024/2024Nifty/Nifty-2024JUN.csv", "datetime,open,high,low,close,volume\n"
                   + "\n".join(f"{index_day} 09:{15 + i:02d},1,3,1,2,0" for i in range(3)) + "\n")
    return path


def test_senthil_realigned_contract_keeps_point_in_time_expiry(tmp_path: Path):
    listings = tmp_path / "listings.csv"
    listings.write_text("trade_date,rank,expiry_date,contract_count\n"
                        "2024-06-03,1,2024-06-06,1\n2024-06-03,2,2025-12-24,1\n")
    zip_path = _senthil_zip(tmp_path, {
        "2024/2024JUN/NIFTY-24DEC25-03JUN24.csv": [senthil_row(clock="09:15"), senthil_row(clock="09:16")],
        "2024/2024JUN/NIFTY-13JUN24-03JUN24.csv": [senthil_row(clock="09:15")],   # not listed that day
    }, "2024-06-03")
    manifest = build_senthil(zip_path=zip_path, out_root=tmp_path / "store", listings_csv=listings)
    rows = _rows(tmp_path / "store").to_pylist()
    assert {(r["expiry_date"], r["contract_expiry"]) for r in rows} == {(D(2025, 12, 24), D(2025, 12, 30))}
    assert {r["dte"] for r in rows} == {(D(2025, 12, 24) - D(2024, 6, 3)).days}   # point-in-time DTE
    assert manifest["quarantine"]["by_reason"] == {QUARANTINE_EXPIRY_NOT_LISTED: 1}
    assert manifest["reconciliation"]["reconciles"] is True
    assert [r["spot"] for r in rows] == [2.0, 2.0]                                  # exact-minute join


def test_senthil_missing_index_minute_is_null_not_filled(tmp_path: Path):
    listings = tmp_path / "listings.csv"
    listings.write_text("trade_date,rank,expiry_date,contract_count\n2024-06-03,1,2024-06-06,1\n")
    zip_path = _senthil_zip(tmp_path, {
        "2024/2024JUN/NIFTY-06JUN24-03JUN24.csv": [senthil_row(clock="09:15"), senthil_row(clock="09:40")],
    }, "2024-06-03")
    manifest = build_senthil(zip_path=zip_path, out_root=tmp_path / "store", listings_csv=listings)
    rows = sorted(_rows(tmp_path / "store").to_pylist(), key=lambda r: r["timestamp_utc"])
    assert [r["spot"] for r in rows] == [2.0, None]
    assert rows[1]["meta_spot_source"] == "missing_index_minute"
    assert manifest["spot_join"]["missing"] == 1


# ------------------------------------------------------------- quality flags


def test_quality_flags_zero_volume_stale_and_eligibility():
    t = _to_table([
        bar(clock=time(9, 15), volume=10, close=101.0),       # fresh, eligible
        bar(clock=time(9, 16), volume=0, close=101.0),        # zero volume -> stale
        bar(clock=time(9, 17), volume=10, close=0.05),        # tick floor: backtest yes, IV no
        bar(clock=time(15, 30), volume=10, close=101.0),      # outside the regular window
    ])
    f = flags(t)
    assert f["has_volume"].tolist() == [True, False, True, True]
    assert f["stale_suspect"].tolist() == [False, True, False, False]
    assert f["in_regular_window"].tolist() == [True, True, True, False]
    assert f["backtest_candidate"].tolist() == [True, False, True, False]
    assert f["iv_candidate"].tolist() == [True, False, False, False]
    assert add_flags(t).num_columns == t.num_columns + len(f)


def test_quality_flags_source_spot_deviation_and_missing_spot():
    t = _to_table([bar(), bar(clock=time(9, 16))])
    t = t.set_column(t.schema.get_field_index("meta_source_spot"), "meta_source_spot",
                     pa.array([23001.0, 23001.0 * 1.2]))
    t = t.set_column(t.schema.get_field_index("spot"), "spot", pa.array([23001.0, None]))
    f = flags(t)
    assert f["spot_valid"].tolist() == [True, False]
    assert not f["backtest_candidate"][1]
    t2 = _to_table([bar(), bar(clock=time(9, 16))])
    t2 = t2.set_column(t2.schema.get_field_index("meta_source_spot"), "meta_source_spot",
                       pa.array([23001.0, 23001.0 * 1.01]))
    assert flags(t2)["source_spot_deviates"].tolist() == [False, True]


def test_invalid_ohlc_is_flagged_not_dropped():
    t = _to_table([bar()])
    t = t.set_column(t.schema.get_field_index("high"), "high", pa.array([1.0]))
    f = flags(t)
    assert f["invalid_ohlc"].tolist() == [True] and not f["valid_price"][0]
    assert np.count_nonzero(f["iv_candidate"]) == 0


def test_wrapped_32bit_volume_is_flagged_not_edited():
    t = _to_table([bar(volume=4_327_390_146), bar(clock=time(9, 16), volume=32_422_850)])
    f = flags(t)
    assert f["volume_overflow_suspect"].tolist() == [True, False]
    assert t.column("volume").to_pylist()[0] == 4_327_390_146      # untouched
    assert f["iv_candidate"].tolist() == [True, True]              # price unaffected


def test_iv_and_backtest_eligibility_never_depend_on_the_retrospective_expiry():
    """contract_expiry is identity only: moving it must not change any pricing-side flag."""
    t = _to_table([bar(), bar(clock=time(9, 16), volume=0), bar(clock=time(9, 17), close=0.05)])
    later = t.set_column(t.schema.get_field_index("contract_expiry"), "contract_expiry",
                         pa.array([D(2025, 12, 30)] * 3, pa.date32()))
    a, b = flags(t), flags(later)
    for name in ("iv_candidate", "backtest_candidate", "stale_suspect", "valid_price"):
        assert a[name].tolist() == b[name].tolist(), name
