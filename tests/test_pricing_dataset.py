"""Pricing engine on real canonical-store partitions (skipped without the local stores).

Volatility, rate and dividend yield are illustrative constants: the test checks that
the engine and the dataset fit together (maturity semantics, units, shapes), not that
any model prices the market.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from data.quality import flags
from pricing.black_scholes import price
from pricing.conventions import bars_time_to_expiry, time_to_expiry
from pricing.greeks import GREEK_NAMES, greeks
from pricing.validation import within_bounds

ROOT = Path(__file__).resolve().parents[1] / "data" / "processed"
SIGMA, R, Q = 0.15, 0.065, 0.012  # illustrative only


def _partition(source: str, day: str):
    path = ROOT / source / f"trade_date={day}" / "part-00000.parquet"
    if not path.exists():
        pytest.skip(f"local canonical store partition {path} not present")
    return pq.read_table(path)


def test_senthil_realigned_contract_is_priced_to_point_in_time_expiry():
    t = _partition("senthil", "2024-11-08")
    sel = flags(t)["iv_candidate"]
    t = t.filter(sel)
    T = bars_time_to_expiry(t)
    expiry = t.column("expiry_date").to_numpy(zero_copy_only=False)
    contract = t.column("contract_expiry").to_numpy(zero_copy_only=False)
    realigned = expiry != contract
    assert realigned.any(), "expected Senthil Dec-2025 quarterly rows on 2024-11-08"
    i = int(np.flatnonzero(realigned)[0])
    assert str(expiry[i]) == "2025-12-24" and str(contract[i]) == "2025-12-30"
    label = t.column("timestamp_utc")[i].as_py()
    assert label.tzinfo is not None
    expected = time_to_expiry(label + timedelta(minutes=1), date(2025, 12, 24))
    assert T[i] == pytest.approx(expected, rel=1e-15)

    S = t.column("spot").to_numpy(zero_copy_only=False)
    K = t.column("strike").to_numpy(zero_copy_only=False)
    kind = t.column("option_type").to_numpy(zero_copy_only=False)
    g = greeks(S, K, T, R, Q, SIGMA, kind)
    assert np.all(T > 0)
    for name in ("price", *GREEK_NAMES):
        assert np.all(np.isfinite(g[name])), name
    assert np.all(within_bounds(g["price"], S, K, T, R, Q, kind, 1e-9 * (S + K)))
    # Vectorised result equals the scalar path for the realigned row.
    assert g["price"][i] == price(float(S[i]), float(K[i]), float(T[i]), R, Q, SIGMA, str(kind[i]))


def test_rahul_expiry_day_bars_and_after_expiry_rows():
    t = _partition("rahul", "2025-01-02")
    f = flags(t)
    # The extra 15:30 bar on this expiry day completes after 15:30 IST: refused, not priced.
    with pytest.raises(ValueError, match="after expiry"):
        bars_time_to_expiry(t)
    cand = t.filter(f["iv_candidate"])
    T = bars_time_to_expiry(cand)
    assert np.all(T >= 0)
    zero = T == 0
    assert zero.any()
    labels = cand.column("timestamp_utc").to_numpy(zero_copy_only=False)[zero]
    # Only the 15:29 IST (09:59 UTC) bar of the expiry date reaches T = 0.
    assert set(str(x)[11:16] for x in labels) == {"09:59"}
    expiry = cand.column("expiry_date").to_numpy(zero_copy_only=False)[zero]
    assert set(str(x) for x in expiry) == {"2025-01-02"}

    S = cand.column("spot").to_numpy(zero_copy_only=False)
    K = cand.column("strike").to_numpy(zero_copy_only=False)
    is_call = cand.column("option_type").to_numpy(zero_copy_only=False) == "CE"
    g = greeks(S, K, T, R, Q, SIGMA, is_call)
    intrinsic = np.where(is_call, np.maximum(S - K, 0), np.maximum(K - S, 0))
    np.testing.assert_array_equal(g["price"][zero], intrinsic[zero])
    nan = np.isnan(g["delta"])
    assert np.all(zero[nan] & (S[nan] == K[nan]))  # NaN only at expiry exactly at the strike
