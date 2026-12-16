"""CRR binomial tree: parameters, independent closed-form sum, convergence, invalid inputs."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import binom

from pricing.binomial import crr_parameters, crr_price
from pricing.black_scholes import price


def _binomial_sum(S, K, T, r, q, sigma, kind, n):
    """Independent check: e^{-rT} sum_j C(n,j) p^j (1-p)^{n-j} payoff(S u^j d^{n-j})."""
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    p = (math.exp((r - q) * dt) - 1 / u) / (u - 1 / u)
    j = np.arange(n + 1)
    s_t = S * u ** (2.0 * j - n)
    payoff = np.maximum(s_t - K, 0) if kind == "call" else np.maximum(K - s_t, 0)
    return math.exp(-r * T) * float(binom.pmf(j, n, p) @ payoff)


def test_parameters_are_risk_neutral():
    t = crr_parameters(30 / 365, 0.065, 0.012, 0.15, 200)
    assert t["u"] * t["d"] == pytest.approx(1.0, rel=1e-15)
    assert 0 < t["p"] < 1
    growth = t["p"] * t["u"] + (1 - t["p"]) * t["d"]
    assert growth == pytest.approx(math.exp((0.065 - 0.012) * t["dt"]), rel=1e-14)


@pytest.mark.parametrize("n", [1, 2, 3, 10, 51, 200])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_backward_induction_equals_binomial_sum(n, kind):
    for K in (21_000.0, 24_000.0, 26_500.0):
        args = (24_000.0, K, 30 / 365, 0.065, 0.012, 0.15, kind)
        assert crr_price(*args, n) == pytest.approx(_binomial_sum(*args, n), rel=1e-11, abs=1e-9)


def test_discrete_put_call_parity_holds_in_the_tree():
    S, K, T, r, q, sigma = 24_000.0, 24_300.0, 0.25, 0.065, 0.012, 0.2
    for n in (7, 100, 1001):
        c = crr_price(S, K, T, r, q, sigma, "call", n)
        p = crr_price(S, K, T, r, q, sigma, "put", n)
        assert c - p == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-8)


def test_converges_to_black_scholes_at_order_one_over_n():
    for K in (90.0, 100.0, 110.0):
        for kind in ("call", "put"):
            bs = price(100.0, K, 1.0, 0.05, 0.02, 0.2, kind)
            errs = {n: abs(crr_price(100.0, K, 1.0, 0.05, 0.02, 0.2, kind, n) - bs)
                    for n in (50, 200, 1000, 2000)}
            assert errs[2000] < 5e-3
            # O(1/N): N * error stays bounded (not assumed monotone in N).
            assert max(n * e for n, e in errs.items()) < 10.0
            assert errs[2000] < errs[50]


def test_odd_even_oscillation_at_the_money():
    """With S = K the strike is a node for even N but not odd N: errors alternate in sign."""
    bs = price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, "call")
    errs = [crr_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, "call", n) - bs for n in range(100, 110)]
    signs = np.sign(errs)
    assert np.all(signs[::2] == signs[0]) and np.all(signs[1::2] == -signs[0])


def test_zero_maturity_and_invalid_inputs():
    assert crr_price(105.0, 100.0, 0.0, 0.05, 0.0, 0.2, "call", 10) == 5.0
    with pytest.raises(ValueError, match="positive integer"):
        crr_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, "call", 0)
    with pytest.raises(ValueError, match="positive integer"):
        crr_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, "call", 10.0)
    with pytest.raises(ValueError, match="sigma > 0"):
        crr_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.0, "call", 10)
    with pytest.raises(ValueError, match="outside"):  # |r - q| sqrt(dt) > sigma
        crr_price(100.0, 100.0, 1.0, 0.30, 0.0, 0.05, "call", 2)
    with pytest.raises(ValueError):
        crr_price(-1.0, 100.0, 1.0, 0.05, 0.0, 0.2, "call", 10)
    with pytest.raises(ValueError, match="scalar"):
        crr_price(np.array([100.0, 101.0]), 100.0, 1.0, 0.05, 0.0, 0.2, "call", 10)
