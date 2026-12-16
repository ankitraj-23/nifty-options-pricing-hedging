"""Analytical Greeks versus finite differences, the BSM PDE, parity relations and limits."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from pricing.black_scholes import price
from pricing.greeks import (
    GREEK_NAMES,
    delta,
    gamma,
    greeks,
    rho,
    rho_per_rate_point,
    theta,
    theta_per_calendar_day,
    vega,
    vega_per_vol_point,
)
from pricing import references as ref
from pricing.validation import DEFAULT_BUMPS, finite_difference_greeks

S0 = 24_000.0
CASES = list(itertools.product(
    [0.8, 0.95, 1.0, 1.05, 1.2],                     # K/S: deep ITM/OTM, near, at the money
    [1 / 365, 7 / 365, 30 / 365, 1.0, 2.0],          # short and long maturities
    [0.05, 0.2, 0.6],                                # volatility levels
    [(0.0, 0.0), (0.065, 0.012), (0.10, 0.05), (-0.01, 0.02)],  # rates and dividend yields
    ["call", "put"],
))


def _bump(name: str, T: float, sigma: float) -> float:
    b = DEFAULT_BUMPS[name]
    return {"delta": b * S0 * sigma * math.sqrt(T), "gamma": b * S0 * sigma * math.sqrt(T),
            "vega": b * sigma, "theta": b * T, "rho": b * sigma / math.sqrt(T)}[name]


def test_analytical_greeks_match_central_differences():
    """|analytic - FD| <= 1e-6 |analytic| + rounding bound 1e-14 (S + K) / h^p.

    The rounding term bounds float error of the price (absolute ~eps (S + K)) divided
    by the bump (p = 2 for gamma).  The test fails on any formula error of relative
    size above ~1e-6, e.g. a missing e^{-qT} or a sign error.
    """
    worst = {g: 0.0 for g in GREEK_NAMES}
    for m, T, sigma, (r, q), kind in CASES:
        K = m * S0
        a = greeks(S0, K, T, r, q, sigma, kind)
        fd = finite_difference_greeks(S0, K, T, r, q, sigma, kind)
        for g in GREEK_NAMES:
            h = _bump(g, T, sigma)
            rounding = 1e-14 * (S0 + K) / (h * h if g == "gamma" else h)
            ratio = abs(a[g] - fd[g]) / (1e-6 * abs(a[g]) + rounding)
            worst[g] = max(worst[g], ratio)
    assert all(v <= 1.0 for v in worst.values()), worst


def test_black_scholes_pde_holds():
    """theta + (r - q) S delta + 0.5 sigma^2 S^2 gamma - r V = 0 for every contract."""
    for m, T, sigma, (r, q), kind in CASES:
        g = greeks(S0, m * S0, T, r, q, sigma, kind)
        resid = (g["theta"] + (r - q) * S0 * g["delta"] + 0.5 * sigma**2 * S0**2 * g["gamma"]
                 - r * g["price"])
        scale = abs(g["theta"]) + abs(r * g["price"]) + abs((r - q) * S0 * g["delta"]) + 1e-12
        assert abs(resid) <= 1e-9 * scale + 1e-9, (m, T, sigma, r, q, kind, resid)


def test_call_put_greek_relations_from_parity():
    for m, T, sigma, (r, q), _ in CASES[::2]:
        K = m * S0
        c = greeks(S0, K, T, r, q, sigma, "call")
        p = greeks(S0, K, T, r, q, sigma, "put")
        assert c["delta"] - p["delta"] == pytest.approx(math.exp(-q * T), abs=1e-12)
        assert c["gamma"] == p["gamma"] and c["vega"] == p["vega"]
        assert c["theta"] - p["theta"] == pytest.approx(
            q * S0 * math.exp(-q * T) - r * K * math.exp(-r * T), abs=1e-8 * S0)
        assert c["rho"] - p["rho"] == pytest.approx(K * T * math.exp(-r * T), rel=1e-12, abs=1e-9)


@pytest.mark.parametrize("line,what,kind,K,S,q,r,T,sigma,value", ref.HAUG_GREEKS)
def test_published_quantlib_haug_greeks(line, what, kind, K, S, q, r, T, sigma, value):
    """QuantLib/Haug Greek values (pinned source), each within half a unit of its 4th decimal."""
    g = greeks(S, K, T, r, q, sigma, kind)
    if what == "elasticity":
        got = g["delta"] * S / g["price"]
    elif what == "theta_per_day":
        got = theta_per_calendar_day(g["theta"])
    elif what == "dividend_rho":  # dV/dq is not an implemented Greek: central difference of the price
        h = 1e-6
        got = (price(S, K, T, r, q + h, sigma, kind) - price(S, K, T, r, q - h, sigma, kind)) / (2 * h)
    else:
        got = g[what]
    assert abs(got - value) <= 0.5e-4 + 1e-12, (line, what, got, value)


def test_vega_full_precision_reference():
    v = ref.VEGA_FULL_PRECISION
    got = vega(v["S"], v["K"], v["T"], v["r"], v["q"], v["sigma"])
    assert got == pytest.approx(v["vega"], rel=1e-14)


def test_greeks_match_50_digit_reference():
    """Analytical float64 Greeks versus mpmath derivatives of the 50-digit price.

    Includes the finite-difference worst cases (deep ITM 1-day call gamma, 20% OTM 1-day put
    theta, deep ITM 1-year low-vol vega): the analytical values are accurate there; the
    finite differences are not (rounding), so FD tolerances are not the limit of accuracy.
    """
    pytest.importorskip("mpmath")
    from pricing.experiments import mp_reference

    cases = [(0.95, 1 / 365, 0.2, 0.10, 0.05, "call"), (1.2, 1 / 365, 0.6, 0.0, 0.0, "put"),
             (0.8, 1.0, 0.05, 0.065, 0.012, "call"), (1.0, 30 / 365, 0.15, 0.065, 0.012, "put"),
             (1.05, 7 / 365, 0.2, -0.01, 0.02, "call")]
    for m, T, sigma, r, q, kind in cases:
        a = greeks(S0, m * S0, T, r, q, sigma, kind)
        mp = mp_reference(S0, m * S0, T, r, q, sigma, kind)
        for name in ("price", *GREEK_NAMES):
            assert a[name] == pytest.approx(mp[name], rel=1e-12, abs=1e-300), (m, T, kind, name)


def test_unit_conversions():
    v = vega(24_000, 24_000, 30 / 365, 0.065, 0.012, 0.15)
    assert vega_per_vol_point(v) == pytest.approx(v / 100)
    # Per-vol-point vega approximates the price change for a 1 vol-point move.
    dv = price(24_000, 24_000, 30 / 365, 0.065, 0.012, 0.16, "call") - price(
        24_000, 24_000, 30 / 365, 0.065, 0.012, 0.15, "call")
    assert vega_per_vol_point(v) == pytest.approx(dv, rel=1e-3)
    th = theta(24_000, 24_000, 30 / 365, 0.065, 0.012, 0.15, "call")
    assert theta_per_calendar_day(th) == pytest.approx(th / 365)
    one_day = price(24_000, 24_000, 29 / 365, 0.065, 0.012, 0.15, "call") - price(
        24_000, 24_000, 30 / 365, 0.065, 0.012, 0.15, "call")
    assert theta_per_calendar_day(th) == pytest.approx(one_day, rel=2e-2)
    rh = rho(24_000, 24_000, 30 / 365, 0.065, 0.012, 0.15, "call")
    assert rho_per_rate_point(rh) == pytest.approx(rh / 100)
    assert th < 0  # a long ATM option loses value as calendar time passes


def test_expiry_greeks_are_limits_and_nan_at_the_kink():
    S = np.array([23_000.0, 24_000.0, 25_000.0])
    for kind, itm_delta in (("call", [0.0, np.nan, 1.0]), ("put", [-1.0, np.nan, 0.0])):
        g = greeks(S, 24_000.0, 0.0, 0.065, 0.012, 0.15, kind)
        np.testing.assert_array_equal(g["delta"], itm_delta)
        np.testing.assert_array_equal(g["gamma"], [0.0, np.nan, 0.0])
        np.testing.assert_array_equal(g["vega"], [0.0, np.nan, 0.0])
        assert np.isnan(g["theta"][1]) and np.isnan(g["rho"][1])
        assert np.all(np.isfinite(np.delete(g["theta"], 1)))


def test_zero_volatility_greeks_match_small_volatility_limit():
    T, r, q = 0.25, 0.065, 0.012
    for K in (20_000.0, 26_000.0):  # forward far from strike
        for kind in ("call", "put"):
            g0 = greeks(S0, K, T, r, q, 0.0, kind)
            gs = greeks(S0, K, T, r, q, 1e-4, kind)
            for name in GREEK_NAMES:
                assert g0[name] == pytest.approx(gs[name], abs=1e-9 * S0), (K, kind, name)
    # At the forward (exactly representable with r = q = 0) zero-volatility Greeks are undefined.
    for kind in ("call", "put"):
        g = greeks(S0, S0, T, 0.0, 0.0, 0.0, kind)
        assert all(np.isnan(g[n]) for n in GREEK_NAMES)
        assert g["price"] == 0.0


def test_scalar_vector_consistency_and_shapes():
    m, T, sigma, rq, kind = (np.array(v) for v in zip(*CASES))
    vec = greeks(S0, m * S0, T, rq[:, 0], rq[:, 1], sigma, kind)
    for i in range(0, len(CASES), 41):
        one = greeks(S0, float(m[i] * S0), float(T[i]), float(rq[i, 0]), float(rq[i, 1]),
                     float(sigma[i]), str(kind[i]))
        for name, value in one.items():
            assert isinstance(value, float)
            assert vec[name][i] == value
    assert greeks(S0, S0, 0.1, 0.05, 0.0, 0.2, "call", ("price",))["price"] == price(
        S0, S0, 0.1, 0.05, 0.0, 0.2, "call")
    with pytest.raises(ValueError):
        greeks(S0, S0, 0.1, 0.05, 0.0, 0.2, "call", ("vanna",))


def test_delta_and_gamma_bounds():
    m, T, sigma, rq, kind = (np.array(v) for v in zip(*CASES))
    g = greeks(S0, m * S0, T, rq[:, 0], rq[:, 1], sigma, kind)
    disc_q = np.exp(-rq[:, 1] * T)
    is_call = kind == "call"
    assert np.all((g["delta"][is_call] >= 0) & (g["delta"][is_call] <= disc_q[is_call] + 1e-15))
    assert np.all((g["delta"][~is_call] <= 0) & (g["delta"][~is_call] >= -disc_q[~is_call] - 1e-15))
    assert np.all(g["gamma"] >= 0) and np.all(g["vega"] >= 0)


def test_single_greek_wrappers_equal_the_combined_function():
    args = (S0, 0.97 * S0, 14 / 365, 0.065, 0.012, 0.18)
    for kind in ("call", "put"):
        g = greeks(*args, kind)
        assert delta(*args, kind) == g["delta"] and theta(*args, kind) == g["theta"]
        assert rho(*args, kind) == g["rho"]
        assert gamma(*args, kind) == g["gamma"] and vega(*args, kind) == g["vega"]
