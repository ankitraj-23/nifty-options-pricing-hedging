"""Statistics helpers of hedging.stats: exact break-even, clustered bootstrap weights, moments."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hedging.stats import break_even, bootstrap_weights, describe, wstats


def brute(g_a, n_a, g_b, n_b, crit):
    k = np.linspace(0, 50, 500_001)
    if crit == "rmse":
        fa = np.mean(g_a ** 2) - 2 * k * np.mean(g_a * n_a) + k ** 2 * np.mean(n_a ** 2)
        fb = np.mean(g_b ** 2) - 2 * k * np.mean(g_b * n_b) + k ** 2 * np.mean(n_b ** 2)
    else:
        fa = np.var(g_a) - 2 * k * np.cov(g_a, n_a, bias=True)[0, 1] + k ** 2 * np.var(n_a)
        fb = np.var(g_b) - 2 * k * np.cov(g_b, n_b, bias=True)[0, 1] + k ** 2 * np.var(n_b)
    cross = np.flatnonzero(fa - fb > 0)
    return k[cross[0]] if cross.size else None


@pytest.mark.parametrize("crit", ["rmse", "sd"])
@pytest.mark.parametrize("seed", range(5))
def test_break_even_matches_brute_force(crit, seed):
    rng = np.random.default_rng(seed)
    g_b = rng.normal(0, 30, 400)
    g_a = 0.6 * g_b + rng.normal(0, 5, 400)            # finer: less dispersed gross P&L
    n_b = 1e-4 * rng.uniform(20_000, 30_000, 400)       # cost per bp, points
    n_a = n_b * rng.uniform(2.0, 3.0, 400)               # finer trades more
    be = break_even(g_a, n_a, g_b, n_b, crit)["break_even_bp"]
    ref = brute(g_a, n_a, g_b, n_b, crit)
    assert be is not None and ref is not None
    assert be == pytest.approx(ref, abs=2e-4)


def test_break_even_when_finer_not_better():
    g = np.array([1.0, -1.0, 2.0])
    assert break_even(2 * g, g, g, g, "rmse")["break_even_bp"] is None


def test_bootstrap_weights_keep_dates_together():
    dates = np.repeat(np.arange(20), 3)                  # 3 paths per entry date
    W = bootstrap_weights(dates, block=5, reps=50, seed=1)
    assert W.shape == (50, 60)
    assert np.all(W[:, 0::3] == W[:, 1::3]) and np.all(W[:, 1::3] == W[:, 2::3])
    assert np.allclose(W[:, ::3].sum(axis=1), 20)       # 20 dates drawn per replicate
    assert bootstrap_weights(np.arange(6), block=5) is None


def test_weighted_moments_equal_numpy_for_unit_weights():
    x = np.random.default_rng(2).normal(size=50)
    m, v, m2 = wstats(np.ones((1, 50)), x)
    assert m[0] == pytest.approx(x.mean()) and v[0] == pytest.approx(x.var(ddof=1))
    assert m2[0] == pytest.approx(np.mean(x * x))


def test_describe_tail_and_rmse():
    x = np.arange(-100, 100, dtype=float)
    d = describe(x)
    assert d["n"] == 200 and d["es5"] == pytest.approx(np.mean(np.arange(-100, -90)))
    assert d["rmse"] == pytest.approx(math.sqrt(np.mean(x * x)), rel=1e-5)
    assert "es5" not in describe(x[:150])
