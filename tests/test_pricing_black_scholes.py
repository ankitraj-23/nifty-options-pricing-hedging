"""Black-Scholes-Merton prices: independent references, no-arbitrage relations, limits, inputs.

Independent references (not the implementation's own formula):
* published values from QuantLib's European option test suite (pinned commit; values cited
  there to Haug 1998), transcribed mechanically into :mod:`pricing.references`;
* the task benchmark (S=K=100, T=1, r=5%, q=0, sigma=20%);
* adaptive quadrature of the discounted payoff against the lognormal density
  (:func:`pricing.validation.quadrature_price`), which uses no d1/d2 or normal CDF.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

from pricing import references as ref
from pricing.black_scholes import (
    call_mask,
    call_price,
    d1_d2,
    forward,
    intrinsic_value,
    price,
    put_price,
)
from pricing.validation import parity_residual, price_bounds, quadrature_price, within_bounds

#: Values are published to 4 decimals: a correct price is within half a unit of the last digit.
HALF_UNIT = 0.5 * 10.0 ** -ref.PUBLISHED_DECIMALS + 1e-12
#: Source lines whose published 1.8734 is not the correctly rounded value (1.87334457 -> 1.8733),
#: established by quadrature below; they are held to QuantLib's own tolerance of 1e-4.
ROUNDING_EXCEPTIONS = {307, 325}

GRID = list(itertools.product(
    [22_000.0],                                  # NIFTY-scale index level
    [0.7, 0.9, 0.97, 1.0, 1.03, 1.1, 1.4],       # K/S
    [1 / 365, 7 / 365, 30 / 365, 0.5, 2.0],      # T, years
    [(0.0, 0.0), (0.065, 0.012), (0.10, 0.05), (-0.01, 0.03), (0.02, 0.08)],  # (r, q)
    [0.05, 0.15, 0.40, 1.0],                     # sigma
))


@pytest.mark.parametrize("line,kind,K,S,q,r,T,sigma,value", ref.HAUG_VALUES)
def test_published_quantlib_haug_values(line, kind, K, S, q, r, T, sigma, value):
    got = price(S, K, T, r, q, sigma, kind)
    if line in ROUNDING_EXCEPTIONS:
        quad = quadrature_price(S, K, T, r, q, sigma, kind)
        assert abs(got - quad) < 1e-10           # the implementation agrees with quadrature
        assert round(quad, 4) == 1.8733 and value == 1.8734  # the table is one unit high
        assert abs(got - value) <= 1e-4          # QuantLib's own tolerance
    else:
        assert abs(got - value) <= HALF_UNIT, (line, got, value)


def test_published_source_is_pinned():
    assert ref.QUANTLIB_SOURCE["commit"] == "0bfbd2d3e33b8ea4f7ad7eec5d1543c88fe80630"
    assert len(ref.HAUG_VALUES) == 43 and len(ref.HAUG_GREEKS) == 11


def test_task_benchmark_to_1e_9():
    assert call_price(100, 100, 1, 0.05, 0, 0.2) == pytest.approx(10.4505835722, abs=1e-9)
    assert put_price(100, 100, 1, 0.05, 0, 0.2) == pytest.approx(5.5735260223, abs=1e-9)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_matches_independent_quadrature(kind):
    worst = 0.0
    for S, m, T, (r, q), sigma in GRID[::3]:
        K = m * S
        ref = quadrature_price(S, K, T, r, q, sigma, kind)
        got = price(S, K, T, r, q, sigma, kind)
        err = abs(got - ref)
        # 1e-9 relative, or 1e-9 index points for prices near zero.
        assert err <= 1e-9 * max(ref, 1.0), (S, K, T, r, q, sigma, kind, got, ref)
        worst = max(worst, err)
    assert worst < 1e-6


def _grid_arrays():
    S, m, T, rq, sigma = (np.array(v) for v in zip(*GRID))
    return S, m * S, T, rq[:, 0], rq[:, 1], sigma


def test_put_call_parity_and_bounds_on_grid():
    S, K, T, r, q, sigma = _grid_arrays()
    c = price(S, K, T, r, q, sigma, "call")
    p = price(S, K, T, r, q, sigma, "put")
    assert np.all(np.abs(parity_residual(c, p, S, K, T, r, q)) <= 1e-10 * (S + K))
    tol = 1e-11 * (S + K)
    assert np.all(within_bounds(c, S, K, T, r, q, "call", tol))
    assert np.all(within_bounds(p, S, K, T, r, q, "put", tol))


def test_call_put_symmetry():
    """C(S, K, T, r, q, sigma) = P(K, S, T, q, r, sigma) (McDonald-Schroder / Bjerksund-Stensland)."""
    S, K, T, r, q, sigma = _grid_arrays()
    c = price(S, K, T, r, q, sigma, "call")
    p_sym = price(K, S, T, q, r, sigma, "put")
    np.testing.assert_allclose(c, p_sym, rtol=1e-10, atol=1e-9)


def test_homogeneity_of_degree_one():
    S, K, T, r, q, sigma = _grid_arrays()
    for kind in ("call", "put"):
        np.testing.assert_allclose(price(3.5 * S, 3.5 * K, T, r, q, sigma, kind),
                                   3.5 * price(S, K, T, r, q, sigma, kind), rtol=1e-11, atol=1e-9)


def test_monotonicity_and_convexity():
    S, T, r, q = 22_000.0, 30 / 365, 0.065, 0.012
    strikes = np.linspace(18_000, 26_000, 401)
    spots = np.linspace(18_000, 26_000, 401)
    for sigma in (0.08, 0.2, 0.6):
        c_k = price(S, strikes, T, r, q, sigma, "call")
        p_k = price(S, strikes, T, r, q, sigma, "put")
        assert np.all(np.diff(c_k) <= 1e-9) and np.all(np.diff(p_k) >= -1e-9)
        # Butterfly (convexity in strike) is non-negative.
        assert np.all(c_k[:-2] - 2 * c_k[1:-1] + c_k[2:] >= -1e-8)
        c_s = price(spots, 22_000, T, r, q, sigma, "call")
        p_s = price(spots, 22_000, T, r, q, sigma, "put")
        assert np.all(np.diff(c_s) >= -1e-9) and np.all(np.diff(p_s) <= 1e-9)
        assert np.all(c_s[:-2] - 2 * c_s[1:-1] + c_s[2:] >= -1e-8)
        assert np.all(p_s[:-2] - 2 * p_s[1:-1] + p_s[2:] >= -1e-8)
    vols = np.linspace(0.01, 1.5, 300)
    for kind in ("call", "put"):
        v = price(S, 23_000, T, r, q, vols, kind)
        # Non-decreasing; strictly increasing once vega exceeds float resolution (it
        # underflows for the in-the-money option at sigma ~ 0.01).
        assert np.all(np.diff(v) >= 0) and np.all(np.diff(v[vols > 0.05]) > 0)


def test_dividend_yield_treatment():
    S, K, T, r, sigma = 22_000.0, 22_000.0, 0.5, 0.065, 0.15
    qs = np.linspace(0.0, 0.1, 21)
    assert np.all(np.diff(price(S, K, T, r, qs, sigma, "call")) < 0)
    assert np.all(np.diff(price(S, K, T, r, qs, sigma, "put")) > 0)
    # q only enters through the forward: the price equals one on a non-paying index at S e^{-qT}.
    q = 0.03
    assert price(S, K, T, r, q, sigma, "call") == pytest.approx(
        price(S * np.exp(-q * T), K, T, r, 0.0, sigma, "call"), rel=1e-13)
    assert forward(S, T, r, q) == pytest.approx(S * np.exp((r - q) * T), rel=1e-15)


def test_zero_maturity_is_intrinsic():
    S = np.array([21_000.0, 22_000.0, 23_000.0])
    for kind in ("call", "put"):
        np.testing.assert_array_equal(price(S, 22_000, 0.0, 0.065, 0.012, 0.15, kind),
                                      intrinsic_value(S, 22_000, kind))
    assert intrinsic_value(23_000, 22_000, "CE") == 1000.0
    assert intrinsic_value(23_000, 22_000, "PE") == 0.0


def test_zero_volatility_is_discounted_forward_payoff_and_continuous():
    S, T, r, q = 22_000.0, 0.25, 0.065, 0.012
    for K in (20_000.0, 22_000.0, 22_300.0, 25_000.0):
        fwd_call = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
        fwd_put = max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)
        assert price(S, K, T, r, q, 0.0, "call") == pytest.approx(fwd_call, abs=1e-9)
        assert price(S, K, T, r, q, 0.0, "put") == pytest.approx(fwd_put, abs=1e-9)
        # The sigma -> 0+ limit agrees.
        assert price(S, K, T, r, q, 1e-9, "call") == pytest.approx(fwd_call, abs=1e-4)
    # T -> 0+ approaches intrinsic.
    assert price(22_100, 22_000, 1e-12, 0.065, 0.0, 0.2, "call") == pytest.approx(100.0, abs=1e-6)


def test_extreme_moneyness_is_finite_and_bounded():
    S = 22_000.0
    K = S * np.array([1e-4, 1e-2, 0.5, 2.0, 1e2, 1e4])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for kind in ("call", "put"):
            for T in (1e-6, 1 / 365, 5.0):
                v = price(S, K, T, 0.065, 0.012, 0.3, kind)
                assert np.all(np.isfinite(v))
                assert np.all(within_bounds(v, S, K, T, 0.065, 0.012, kind, 1e-10 * (S + K)))


def test_bounds_function():
    lo, hi = price_bounds(100.0, 90.0, 1.0, 0.05, 0.02, "call")
    assert lo == pytest.approx(100 * np.exp(-0.02) - 90 * np.exp(-0.05))
    assert hi == pytest.approx(100 * np.exp(-0.02))
    lo, hi = price_bounds(100.0, 90.0, 1.0, 0.05, 0.02, "put")
    assert lo == 0.0 and hi == pytest.approx(90 * np.exp(-0.05))


@pytest.mark.parametrize("bad", [
    {"S": 0.0}, {"S": -1.0}, {"K": 0.0}, {"T": -1e-9}, {"sigma": -0.01},
    {"S": np.nan}, {"r": np.inf}, {"q": np.nan}, {"sigma": np.inf},
])
def test_invalid_inputs_raise(bad):
    args = {"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "q": 0.0, "sigma": 0.2} | bad
    with pytest.raises(ValueError):
        price(option_type="call", **args)


def test_invalid_entry_inside_an_array_raises_with_count():
    with pytest.raises(ValueError, match="1 invalid"):
        price(100.0, [90.0, -5.0, 110.0], 1.0, 0.05, 0.0, 0.2, "call")


def test_option_type_parsing():
    np.testing.assert_array_equal(call_mask(["CE", "PE", "call", "Put", "c", "P"]),
                                  [True, False, True, False, True, False])
    np.testing.assert_array_equal(call_mask(np.array([True, False])), [True, False])
    for bad in ("american", ["CE", "XX"], 1):
        with pytest.raises(ValueError):
            call_mask(bad)


def test_scalar_and_vectorised_consistency():
    S, K, T, r, q, sigma = _grid_arrays()
    kinds = np.where(np.arange(len(S)) % 2 == 0, "CE", "PE")
    vec = price(S, K, T, r, q, sigma, kinds)
    assert isinstance(price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, "call"), float)
    for i in range(0, len(S), 37):
        assert vec[i] == price(float(S[i]), float(K[i]), float(T[i]), float(r[i]), float(q[i]),
                               float(sigma[i]), str(kinds[i]))
    # Broadcasting: a strike vector against scalar inputs.
    assert price(100.0, np.array([90.0, 100.0]), 1.0, 0.05, 0.0, 0.2, "call").shape == (2,)


def test_d1_d2_definition_and_degenerate_error():
    d1, d2 = d1_d2(100.0, 100.0, 1.0, 0.05, 0.0, 0.2)
    assert d1 == pytest.approx((0.05 + 0.02) / 0.2)
    assert d1 - d2 == pytest.approx(0.2)
    with pytest.raises(ValueError):
        d1_d2(100.0, 100.0, 0.0, 0.05, 0.0, 0.2)
    with pytest.raises(ValueError):
        d1_d2(100.0, 100.0, 1.0, 0.05, 0.0, 0.0)
