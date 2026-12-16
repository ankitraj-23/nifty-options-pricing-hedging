"""Historical IV partitions vs the canonical stores (skipped without the local data)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from data.canonical_store import list_partitions, partition_trade_date
from data.quality import flags
from iv.build import FINAL_STATUS, READ_COLUMNS, Config, process_table
from iv.query import contract_iv_history
from iv.rates import TbillCurve
from pricing.conventions import BAR_LENGTH

ROOT = Path(__file__).resolve().parents[1] / "data"
DERIVED = ROOT / "derived" / "iv"
PROCESSED = ROOT / "processed"


def _manifest(source):
    path = DERIVED / source / "_manifest.json"
    if not path.exists():
        pytest.skip(f"local IV build {path} not present (run python -m iv.build)")
    m = json.loads(path.read_text())
    if not m.get("complete_source"):
        pytest.skip(f"{path} describes a partial (--limit) build")
    return m


def test_manifests_reconcile_to_phase2b_counts():
    m = {s: _manifest(s) for s in ("senthil", "rahul")}
    assert m["senthil"]["iv_candidates"] == 27_143_097
    assert m["rahul"]["iv_candidates"] == 13_348_810
    for s in m:
        assert m[s]["reconciles"]
        assert sum(m[s]["final_status"].values()) == m[s]["iv_candidates"] == m[s]["output_rows"]
        assert m[s]["final_status"]["missing_rate"] == 0
    zero = sum(m[s]["final_status"]["zero_maturity"] for s in m)
    total = sum(m[s]["iv_candidates"] for s in m)
    assert zero == 4_320 and total - zero == 40_487_587


@pytest.mark.parametrize("source,day", [("senthil", "2024-06-04"), ("rahul", "2025-09-30")])
def test_partition_links_to_canonical_rows_and_is_reproducible(source, day):
    _manifest(source)
    canon_path = PROCESSED / source / f"trade_date={day}" / "part-00000.parquet"
    iv_path = DERIVED / source / f"trade_date={day}" / "part-00000.parquet"
    if not canon_path.exists() or not iv_path.exists():
        pytest.skip("partition not present")
    canon = pq.read_table(canon_path, columns=READ_COLUMNS)
    stored = pq.read_table(iv_path)
    cand = canon.filter(pa.array(flags(canon)["iv_candidate"]))
    assert stored.num_rows == cand.num_rows
    keys = ["timestamp_utc", "contract_expiry", "strike", "option_type", "close"]
    for c in keys:                                                # same rows, same order
        assert stored[c].combine_chunks().equals(cand[c].combine_chunks()), c
    ts = stored["timestamp_utc"].to_numpy().astype("datetime64[us]")
    avail = stored["available_at_utc"].to_numpy().astype("datetime64[us]")
    assert np.all(avail - ts == np.timedelta64(BAR_LENGTH))
    again, _ = process_table(canon, date.fromisoformat(day), TbillCurve(), Config())
    assert again.schema.equals(stored.schema)
    for c in stored.column_names:                                 # bit-for-bit, NaN == NaN
        a = again[c].to_numpy(zero_copy_only=False)
        b = stored[c].to_numpy(zero_copy_only=False)
        if a.dtype.kind == "f":
            assert np.array_equal(a, b, equal_nan=True), c
        else:
            assert again[c].combine_chunks().equals(stored[c].combine_chunks()), c


def test_reliable_rows_are_consistent():
    _manifest("rahul")
    p = list_partitions(DERIVED / "rahul")[120]
    t = pq.read_table(p / "part-00000.parquet")
    rel = t["status"].to_numpy() == FINAL_STATUS["reliable"]
    iv = t["iv"].to_numpy()[rel]
    assert np.all(np.isfinite(iv)) and np.all(iv > 0)
    width = (t["iv_hi_halftick"].to_numpy() - t["iv_lo_halftick"].to_numpy())[rel]
    assert np.all(width <= 0.01 + 1e-6)
    assert np.all(t["iv_fwd_uncertainty"].to_numpy()[rel] <= 0.01 + 1e-6)
    assert np.all(t["T"].to_numpy()[rel] > 0)
    other = ~rel & ~np.isin(t["status"].to_numpy(), [FINAL_STATUS["poorly_identified"],
                                                    FINAL_STATUS["forward_sensitive"]])
    assert np.all(np.isnan(t["iv"].to_numpy()[other & (t["solver_status"].to_numpy() != 0)]))
    assert partition_trade_date(p) == t["trade_date"][0].as_py()


def test_contract_query():
    _manifest("rahul")
    t = contract_iv_history("rahul", date(2025, 9, 30), 24800, "CE", start=date(2025, 9, 22),
                            end=date(2025, 9, 30))
    assert t.num_rows == 2506                                     # = iv_candidate minutes (Phase 2b)
    assert pc.all(pc.equal(t["contract_expiry"], pa.scalar(date(2025, 9, 30)))).as_py()
    ts = t["timestamp_utc"].to_numpy()
    assert np.all(np.diff(ts.astype("datetime64[us]").astype(np.int64)) > 0)
