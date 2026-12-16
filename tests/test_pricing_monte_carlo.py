"""Monte Carlo: reproducibility, standard errors, control-variate expectation, statistics.

Every stochastic assertion uses fixed seeds, so it is deterministic (never flaky); the
thresholds are nevertheless set where a correct estimator passes with overwhelming
probability for *any* seed (4 standard errors; coverage within binomial limits).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pricing.black_scholes import price
from pricing.monte_carlo import METHODS, Z_95, mc_price

ARGS = (24_000.0, 24_000.0, 30 / 365, 0.065, 0.012, 0.15)


def test_reproducible_and_seed_dependent():
    a = mc_price(*ARGS, "call", 20_000, method="standard", seed=7)
    b = mc_price(*ARGS, "call", 20_000, method="standard", seed=7)
    c = mc_price(*ARGS, "call", 20_000, method="standard", seed=8)
    assert a.price == b.price and a.std_error == b.std_error
    assert a.price != c.price


@pytest.mark.parametrize("method", METHODS)
def test_batch_size_does_not_change_the_estimate(method):
    big = mc_price(*ARGS, "put", 100_000, method=method, seed=3, batch_size=1_000_000)
    small = mc_price(*ARGS, "put", 100_000, method=method, seed=3, batch_size=4_096)
    assert small.price == pytest.approx(big.price, rel=1e-12)
    assert small.std_error == pytest.approx(big.std_error, rel=1e-9)


def _draws(seed, m):
    return np.random.default_rng(seed).standard_normal(m)


def _payoffs(z, kind="call"):
    S, K, T, r, q, sigma = ARGS
    s_t = S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * math.sqrt(T) * z)
    y = np.maximum(s_t - K, 0) if kind == "call" else np.maximum(K - s_t, 0)
    return math.exp(-r * T) * y, math.exp(-r * T) * s_t


def test_standard_error_formulas_reproduced_independently():
    n = 50_000
    res = mc_price(*ARGS, "call", n, method="standard", seed=11)
    y, _ = _payoffs(_draws(11, n))
    assert res.price == pytest.approx(y.mean(), rel=1e-12)
    assert res.std_error == pytest.approx(y.std(ddof=1) / math.sqrt(n), rel=1e-9)
    assert res.ci_high - res.ci_low == pytest.approx(2 * Z_95 * res.std_error)

    # Antithetic: the pair average is the independent unit; n/2 of them.
    res = mc_price(*ARGS, "call", n, method="antithetic", seed=11)
    z = _draws(11, n // 2)
    pair = 0.5 * (_payoffs(z)[0] + _payoffs(-z)[0])
    assert res.n_independent == n // 2
    assert res.price == pytest.approx(pair.mean(), rel=1e-12)
    assert res.std_error == pytest.approx(pair.std(ddof=1) / math.sqrt(n // 2), rel=1e-9)

    # Control variate: regression-adjusted mean with b = Cov(Y, X) / Var(X).
    res = mc_price(*ARGS, "call", n, method="control_variate", seed=11)
    y, x = _payoffs(_draws(11, n))
    b = np.cov(y, x)[0, 1] / x.var(ddof=1)
    S, _, T, _, q, _ = ARGS
    est = y.mean() - b * (x.mean() - S * math.exp(-q * T))
    resid = y - y.mean() - b * (x - x.mean())
    assert res.beta == pytest.approx(b, rel=1e-9)
    assert res.price == pytest.approx(est, rel=1e-12)
    assert res.std_error == pytest.approx(math.sqrt((resid @ resid) / (n - 2) / n), rel=1e-9)


def test_control_variate_uses_the_dividend_adjusted_expectation():
    """For K -> 0 the call payoff is linear in the control, so the CV estimate is exact.

    It then equals E[X] - K e^{-rT} with E[X] = S e^{-qT}; a wrong expectation (e.g. S,
    ignoring q) would show up as an error of S (1 - e^{-qT}) ~ 23 index points.
    """
    S, T, r, q, sigma = 24_000.0, 0.5, 0.065, 0.04, 0.2
    K = 1e-6
    res = mc_price(S, K, T, r, q, sigma, "call", 10_000, method="control_variate", seed=1)
    assert res.price == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), rel=1e-12)
    # Only float cancellation in S_yy - b S_xy remains (~1e-11 relative).
    assert res.std_error < 1e-9 * S


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("moneyness", [0.95, 1.0, 1.05])
def test_estimates_within_four_standard_errors(method, kind, moneyness):
    S, _, T, r, q, sigma = ARGS
    K = moneyness * S
    bs = price(S, K, T, r, q, sigma, kind)
    res = mc_price(S, K, T, r, q, sigma, kind, 200_000, method=method, seed=2024)
    assert abs(res.price - bs) <= 4 * res.std_error, (res, bs)


@pytest.mark.parametrize("method", METHODS)
def test_confidence_interval_coverage(method):
    """200 independent seeds: coverage of the nominal 95% CI lies in [0.89, 0.995].

    The binomial(200, 0.95) standard deviation is 1.5 pp, so the interval is about
    -4 / +3 standard deviations.
    """
    bs = price(*ARGS, "call")
    seeds = np.random.SeedSequence(20261216).generate_state(200)
    results = [mc_price(*ARGS, "call", 4_000, method=method, seed=int(s)) for s in seeds]
    hits = [res.ci_low <= bs <= res.ci_high for res in results]
    assert 0.89 <= np.mean(hits) <= 0.995


def test_variance_reduction_at_the_money():
    n = 200_000
    se = {m: mc_price(*ARGS, "call", n, method=m, seed=5).std_error for m in METHODS}
    assert se["antithetic"] < se["standard"]
    assert se["control_variate"] < 0.6 * se["standard"]


@pytest.mark.parametrize("kwargs,match", [
    ({"method": "quasi"}, "method"),
    ({"method": "antithetic", "n_samples": 1001}, "even"),
    ({"n_samples": 2}, "n_samples"),
    ({"seed": -1}, "seed"),
    ({"seed": True}, "seed"),
    ({"T": 0.0}, "T > 0"),
    ({"sigma": 0.0}, "sigma > 0"),
    ({"S": -5.0}, "S"),
])
def test_invalid_inputs(kwargs, match):
    base = {"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "q": 0.0, "sigma": 0.2,
            "option_type": "call", "n_samples": 1000, "method": "standard", "seed": 1}
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        mc_price(**base)


def test_exact_control_beta_matches_large_sample_estimate_and_put_relation():
    from pricing.monte_carlo import gbm_optimal_control_beta

    for m in (0.95, 1.0, 1.05):
        S, _, T, r, q, sigma = ARGS
        b_call = gbm_optimal_control_beta(S, m * S, T, r, q, sigma, "call")
        b_put = gbm_optimal_control_beta(S, m * S, T, r, q, sigma, "put")
        assert b_put == pytest.approx(b_call - 1.0, abs=1e-15)
        est = mc_price(S, m * S, T, r, q, sigma, "call", 2_000_000, method="control_variate", seed=9)
        # The in-sample coefficient's sampling error is O(n^-1/2); 2e6 draws give ~1e-3.
        assert est.beta == pytest.approx(b_call, abs=3e-3)


def test_pilot_control_variate_reproduced_independently():
    n, pilot = 50_000, 5_000
    res = mc_price(*ARGS, "call", n, method="control_variate", seed=11, pilot_samples=pilot)
    z = _draws(11, n)
    y_p, x_p = _payoffs(z[:pilot])
    b = np.cov(y_p, x_p)[0, 1] / x_p.var(ddof=1)
    y, x = _payoffs(z[pilot:])
    S, _, T, _, q, _ = ARGS
    u = y - b * (x - S * math.exp(-q * T))
    assert res.n_samples == n and res.n_independent == n - pilot   # pilot is inside the budget
    assert res.beta == pytest.approx(b, rel=1e-9)
    assert res.price == pytest.approx(u.mean(), rel=1e-12)
    assert res.std_error == pytest.approx(u.std(ddof=1) / math.sqrt(n - pilot), rel=1e-9)


def test_fixed_beta_control_variate_reproduced_and_unbiased():
    from pricing.monte_carlo import gbm_optimal_control_beta

    b = gbm_optimal_control_beta(*ARGS, "call")
    n = 40_000
    res = mc_price(*ARGS, "call", n, method="control_variate", seed=12, control_beta=b)
    y, x = _payoffs(_draws(12, n))
    S, _, T, _, q, _ = ARGS
    u = y - b * (x - S * math.exp(-q * T))
    assert res.price == pytest.approx(u.mean(), rel=1e-12)
    assert res.std_error == pytest.approx(u.std(ddof=1) / math.sqrt(n), rel=1e-9)
    for kind in ("call", "put"):
        bk = gbm_optimal_control_beta(*ARGS, kind)
        r = mc_price(*ARGS, kind, 200_000, method="control_variate", seed=2025, control_beta=bk)
        assert abs(r.price - price(*ARGS, kind)) <= 4 * r.std_error


@pytest.mark.parametrize("kwargs,match", [
    ({"method": "standard", "pilot_samples": 100}, "control_variate"),
    ({"method": "control_variate", "pilot_samples": 100, "control_beta": 0.5}, "either"),
    ({"method": "control_variate", "pilot_samples": 999}, "at least 3"),
    ({"method": "control_variate", "control_beta": float("nan")}, "finite"),
])
def test_control_variate_option_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        mc_price(*ARGS, "call", 1000, seed=1, **kwargs)
