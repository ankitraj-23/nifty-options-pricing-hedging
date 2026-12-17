"""Black-Scholes synthetic market: the engine's discrete hedging behaves as the model predicts.

Model assumptions only (constant sigma, exact prices and IVs, zero costs); this is a check of the
engine, not a historical finding.
"""

from __future__ import annotations

import math

import numpy as np

from hedging.synthetic import simulate_paths


def test_intraday_hedging_error_falls_with_frequency_and_is_unbiased():
    sim = simulate_paths(120, 1, seed=7)
    sd = {s: v.std(ddof=1) for s, v in sim["pnl"].items()}
    assert sd["unhedged"] > sd["static"] > sd["60min"] > sd["30min"] > sd["15min"]
    # roughly 1/sqrt(rebalances): 15 vs 60 minutes has ~4x the trades
    assert 0.3 < sd["15min"] / sd["60min"] < 0.8
    x = sim["pnl"]["15min"]
    assert abs(x.mean()) < 4 * x.std(ddof=1) / math.sqrt(x.size)
    assert sim["trades"]["static"] == 2 and sim["trades"]["unhedged"] == 0


def test_multi_day_hedges_keep_an_overnight_floor():
    sim = simulate_paths(60, 3, seed=11)
    sd = {s: v.std(ddof=1) for s, v in sim["pnl"].items()}
    assert sd["daily"] < sd["static"]
    # intraday rebalancing cannot hedge the overnight gap: 15-min is not ~2x better than 60-min
    assert sd["15min"] / sd["60min"] > 0.8


def test_implied_carry_scenario_removes_dividend_mismatch():
    with_carry = simulate_paths(60, 1, q=0.08, scenario="implied_carry", seed=3)["pnl"]["static"]
    no_div = simulate_paths(60, 1, q=0.08, scenario="baseline", seed=3)["pnl"]["static"]
    # same paths: the baseline hedge (short index, no dividend paid) gains the carry the model prices
    assert np.all(no_div - with_carry > 0)
