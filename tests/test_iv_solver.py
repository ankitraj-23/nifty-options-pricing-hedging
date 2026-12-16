"""Implied-volatility solver: round trips, fallbacks, bounds, invalid inputs (synthetic only)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from iv.solver import (IV_NUMERIC_RESOLUTION, SIGMA_MAX, SIGMA_MIN, STATUS, bounds, implied_vol,
                       implied_vol_scalar, initial_guess)
from pricing.black_scholes import price as bsm_price
from pricing.greeks import vega as bsm_vega

S = 24000.0


def _grid():
    rows = list(itertools.product((1 / 365 / 6.25, 1 / 365, 7 / 365, 30 / 365, 1.0),
                                  (0.05, 0.12, 0.3, 1.0), (-0.01, 0.065), (0.0, 0.012),
                                  (-2.0, -1.0, 0.0, 1.0, 2.0), (True, False)))
    T, sig, r, q, z, call = (np.array(c) for c in zip(*rows))
    F = S * np.exp((r - q) * T)
    K = F * np.exp(z * sig * np.sqrt(T))
    D = np.exp(-r * T)
    p = bsm_price(S, K, T, r, q, sig, np.where(call, "CE", "PE"))
    return T, sig, r, q, call, F, K, D, p


def test_iv_price_iv_round_trip_calls_and_puts():
    T, sig, r, q, call, F, K, D, p = _grid()
    out = implied_vol(p, F, K, T, D, call)
    ok = out["status"] == STATUS["converged"]
    assert ok.all(), np.unique(out["status"], return_counts=True)
    assert np.max(np.abs(out["iv"] - sig)) < 1e-9
    assert np.all(out["iv"] > 0)


def test_price_iv_price_round_trip_residual():
    T, sig, r, q, call, F, K, D, p = _grid()
    out = implied_vol(p, F, K, T, D, call)
    back = bsm_price(S, K, T, r, q, out["iv"], np.where(call, "CE", "PE"))
    assert np.max(np.abs(back - p) / p) < 1e-9
    assert np.max(np.abs(out["residual"]) / p) < 1e-9


def test_vega_at_solution_is_phase3_vega():
    T, sig, r, q, call, F, K, D, p = _grid()
    out = implied_vol(p, F, K, T, D, call)
    v = bsm_vega(S, K, T, r, q, sig)
    np.testing.assert_allclose(out["vega"], v, rtol=1e-7)


def test_negative_rates_and_dividends_supported():
    T, r, q, sig = 0.5, -0.01, 0.04, 0.2
    F, D = S * math.exp((r - q) * T), math.exp(-r * T)
    for kind in ("CE", "PE"):
        p = bsm_price(S, 23000.0, T, r, q, sig, kind)
        res = implied_vol_scalar(p, F, 23000.0, T, D, kind)
        assert res["status"] == STATUS["converged"]
        assert abs(res["iv"] - sig) < 1e-10


def test_newton_converges_quickly_near_the_money():
    T = 7 / 365
    F, D = S, math.exp(-0.065 * T)
    K = np.linspace(23500, 24500, 21)
    p = bsm_price(F, K, T, 0.065, 0.065, 0.13, "CE")
    out = implied_vol(p, F, K, T, D, "CE")
    assert np.all(out["method"] == 1)
    assert out["iterations"].max() <= 8


def test_brent_fallback_when_newton_cannot_step():
    # Start at sigma0 = SIGMA_MIN for a deep OTM call: vega underflows to 0, so Newton hands over.
    T, F, D, K = 30 / 365, S, 1.0, S * 1.3
    p = bsm_price(F, K, T, 0.0, 0.0, 0.4, "CE")
    out = implied_vol(p, F, K, T, D, "CE", sigma0=SIGMA_MIN)
    assert out["status"] == STATUS["converged"] and out["method"] == 2
    assert abs(out["iv"] - 0.4) < 1e-9


def test_brent_only_agrees_with_newton():
    T, sig, r, q, call, F, K, D, p = _grid()
    a = implied_vol(p, F, K, T, D, call)
    b = implied_vol(p, F, K, T, D, call, use_newton=False)
    assert np.all(b["method"][b["status"] == 0] == 2)
    np.testing.assert_allclose(a["iv"], b["iv"], atol=1e-9)


@pytest.mark.parametrize("kind,K", [("CE", 23000.0), ("PE", 25000.0)])
def test_bounds_are_explicit_statuses(kind, K):
    T, D = 7 / 365, math.exp(-0.065 * 7 / 365)
    lo, up = bounds(S, K, D, kind == "CE")
    assert implied_vol_scalar(lo, S, K, T, D, kind)["status"] == STATUS["below_lower_bound"]
    assert implied_vol_scalar(lo - 0.05, S, K, T, D, kind)["status"] == STATUS["below_lower_bound"]
    assert implied_vol_scalar(up, S, K, T, D, kind)["status"] == STATUS["above_upper_bound"]
    assert implied_vol_scalar(up + 1, S, K, T, D, kind)["status"] == STATUS["above_upper_bound"]
    res = implied_vol_scalar(lo - 0.05, S, K, T, D, kind)
    assert math.isnan(res["iv"]) and res["method"] == 0     # never clipped to a value


@pytest.mark.parametrize("args", [
    (np.nan, S, S, 0.1, 1.0), (np.inf, S, S, 0.1, 1.0), (0.0, S, S, 0.1, 1.0), (-1.0, S, S, 0.1, 1.0),
    (10.0, np.nan, S, 0.1, 1.0), (10.0, S, 0.0, 0.1, 1.0), (10.0, S, S, 0.0, 1.0),
    (10.0, S, S, -0.1, 1.0), (10.0, S, S, 0.1, 0.0), (10.0, S, S, np.nan, 1.0),
])
def test_invalid_inputs_rejected(args):
    res = implied_vol_scalar(*args, "CE")
    assert res["status"] == STATUS["invalid_input"] and math.isnan(res["iv"])


def test_outside_bracket_reported_not_clipped():
    T = 1 / (365 * 1440)                              # one minute
    above = implied_vol_scalar(0.05, S, S * 1.05, T, 1.0, "CE")
    below = implied_vol_scalar(1e-6, S, S, 30 / 365, 1.0, "CE")
    assert above["status"] == STATUS["above_bracket"] and math.isnan(above["iv"])
    assert below["status"] == STATUS["below_bracket"] and math.isnan(below["iv"])


def test_tiny_vega_deep_itm_is_flagged():
    T, D = 7 / 365, math.exp(-0.065 * 7 / 365)
    K = S - 5000
    res = implied_vol_scalar(D * (S - K) + 1e-9, S, K, T, D, "CE")
    assert res["status"] == STATUS["vega_too_small"] and math.isnan(res["iv"])
    assert res["resolution"] > IV_NUMERIC_RESOLUTION


def test_scalar_matches_vector():
    T, sig, r, q, call, F, K, D, p = _grid()
    vec = implied_vol(p, F, K, T, D, call)
    for i in range(0, p.size, 37):
        s = implied_vol_scalar(p[i], F[i], K[i], T[i], D[i], "CE" if call[i] else "PE")
        assert s["status"] == vec["status"][i]
        assert s["iv"] == pytest.approx(vec["iv"][i], abs=0, rel=0) or (
            math.isnan(s["iv"]) and math.isnan(vec["iv"][i]))


def test_total_standard_deviation_invariance():
    T, sig, r, q, call, F, K, D, p = _grid()
    a = implied_vol(p, F, K, T, D, call)
    b = implied_vol(p, F, K, 4 * T, D, call)
    ok = (a["status"] == 0) & (b["status"] == 0)
    np.testing.assert_allclose(a["iv"][ok] * np.sqrt(T[ok]), b["iv"][ok] * np.sqrt(4 * T[ok]),
                               atol=1e-10)


def test_initial_guess_is_manaster_koehler_point():
    g = initial_guess(np.array([100.0, 100.0]), np.array([120.0, 100.0]), np.array([0.5, 0.5]))
    assert g[0] == pytest.approx(math.sqrt(2 * abs(math.log(100 / 120)) / 0.5))
    assert g[1] == 0.01                                   # ATM: floored
    assert np.all(g <= SIGMA_MAX)


def test_high_precision_reference():
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50
    cases = [(24000.0, 24500.0, 7 / 365, 0.998, True, 0.14), (24000.0, 22000.0, 30 / 365, 0.995, False, 0.22),
             (100.0, 100.0, 1.0, 0.95, True, 0.25), (24000.0, 24100.0, 1 / 365, 1.0, False, 0.6)]
    for F, K, T, D, call, sig in cases:
        def black(s, F=F, K=K, T=T, D=D, call=call):
            v = s * mp.sqrt(T)
            d1 = mp.log(mp.mpf(F) / K) / v + v / 2
            d2 = d1 - v
            return D * (F * mp.ncdf(d1) - K * mp.ncdf(d2)) if call else D * (K * mp.ncdf(-d2) - F * mp.ncdf(-d1))
        p = float(black(mp.mpf(sig)))
        ref = mp.findroot(lambda s: black(s) - mp.mpf(p), mp.mpf(sig) * 1.1)
        res = implied_vol_scalar(p, F, K, T, D, "CE" if call else "PE")
        assert res["status"] == STATUS["converged"]
        assert abs(res["iv"] - float(ref)) < 1e-10
