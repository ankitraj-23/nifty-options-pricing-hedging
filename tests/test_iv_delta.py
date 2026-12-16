"""Forward vs spot delta conventions (mandatory before Phase 5)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.special import ndtr

from iv.delta import implied_dividend_yield, spot_delta, spot_delta_additive_basis
from pricing.black_scholes import price
from pricing.greeks import delta as bsm_delta

CASES = list(itertools.product((24000.0, 100.0), (1 / 365, 7 / 365, 45 / 365, 1.0),
                               ((0.065, 0.012), (0.065, 0.10), (-0.01, 0.0), (0.05, -0.03)),
                               (-1.5, 0.0, 1.2), ("CE", "PE")))


def _setup(S, T, rq, z, kind, sigma=0.22):
    r, q = rq
    F, D = S * np.exp((r - q) * T), np.exp(-r * T)
    K = F * np.exp(z * sigma * np.sqrt(T))
    v = sigma * np.sqrt(T)
    d1 = np.log(F / K) / v + 0.5 * v
    dfwd = ndtr(d1) if kind == "CE" else ndtr(d1) - 1.0     # as stored in iv.build: undiscounted
    return r, q, F, D, K, sigma, dfwd


@pytest.mark.parametrize("S,T,rq,z,kind", CASES)
def test_spot_delta_equals_phase3_bsm_delta(S, T, rq, z, kind):
    r, q, F, D, K, sigma, dfwd = _setup(S, T, rq, z, kind)
    assert spot_delta(dfwd, F, S, D) == pytest.approx(bsm_delta(S, K, T, r, q, sigma, kind), abs=1e-13)


@pytest.mark.parametrize("S,T,rq,z,kind", CASES[::3])
def test_spot_delta_matches_finite_difference_with_fixed_carry(S, T, rq, z, kind):
    # Spot bumped with r, q (hence F/S) fixed: F moves proportionally with S, D is fixed.
    r, q, F, D, K, sigma, dfwd = _setup(S, T, rq, z, kind)
    h = 1e-4 * S * sigma * np.sqrt(T)
    fd = (price(S + h, K, T, r, q, sigma, kind) - price(S - h, K, T, r, q, sigma, kind)) / (2 * h)
    assert spot_delta(dfwd, F, S, D) == pytest.approx(fd, abs=2e-8)


@pytest.mark.parametrize("S,T,rq,z,kind", CASES[::3])
def test_delta_fwd_is_undiscounted_forward_derivative(S, T, rq, z, kind):
    # dV/dF with D fixed equals D * delta_fwd, so delta_fwd itself carries no discount factor.
    r, q, F, D, K, sigma, dfwd = _setup(S, T, rq, z, kind)
    rr = -np.log(D) / T
    h = 1e-4 * F * sigma * np.sqrt(T)
    fd = (price(F + h, K, T, rr, rr, sigma, kind) - price(F - h, K, T, rr, rr, sigma, kind)) / (2 * h)
    assert D * dfwd == pytest.approx(fd, abs=2e-8)


def test_double_or_missing_discount_would_be_detected():
    errs_double, errs_missing = [], []
    for S, T, rq, z, kind in CASES:
        r, q, F, D, K, sigma, dfwd = _setup(S, T, rq, z, kind)
        ref = bsm_delta(S, K, T, r, q, sigma, kind)
        errs_double.append(abs(D * D * F / S * dfwd - ref))
        errs_missing.append(abs(F / S * dfwd - ref))
    assert max(errs_double) > 1e-3 and max(errs_missing) > 1e-3


def test_additive_basis_alternative_differs_by_F_over_S():
    S, F, D, d = 24000.0, 24240.0, 0.99, 0.6
    assert spot_delta(d, F, S, D) / spot_delta_additive_basis(d, D) == pytest.approx(F / S)


def test_implied_dividend_yield_identity():
    S, T, r, q = 24000.0, 30 / 365, 0.065, 0.012
    F = S * np.exp((r - q) * T)
    assert implied_dividend_yield(F, S, T, r) == pytest.approx(q, abs=1e-14)
