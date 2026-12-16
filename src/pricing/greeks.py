"""Analytical Black-Scholes-Merton Greeks with a continuous dividend yield.

Formulas (``w = +1`` call, ``-1`` put; ``n`` = normal density, ``N`` = CDF)
-------------------------------------------------------------------------
::

    delta = dV/dS        = w e^{-qT} N(w d1)
    gamma = d2V/dS2      = e^{-qT} n(d1) / (S sigma sqrt(T))          (same for calls and puts)
    vega  = dV/dsigma    = S e^{-qT} n(d1) sqrt(T)                    (same for calls and puts)
    theta = dV/dt = -dV/dT
          = -S e^{-qT} n(d1) sigma / (2 sqrt(T)) - w r K e^{-rT} N(w d2) + w q S e^{-qT} N(w d1)
    rho   = dV/dr        = w K T e^{-rT} N(w d2)                       (q held fixed)

Units returned (internal units; convert only with the helpers below)
--------------------------------------------------------------------
* delta: index points of option value per index point of ``S`` (dimensionless).
* gamma: per index point.
* vega: index points per **1.00** change in ``sigma`` (i.e. per 100 vol points).
  :func:`vega_per_vol_point` divides by 100 (per 1 vol point, 15% -> 16%).
* theta: index points per **year** of calendar time.  Sign convention: theta
  is the change in value as calendar time ``t`` advances (so ``T`` shrinks);
  a long option usually has negative theta.  :func:`theta_per_calendar_day`
  divides by 365 (ACT/365F, consistent with ``T``).  That is the
  instantaneous rate scaled to one day, not the finite one-day change
  ``V(T - 1/365) - V(T)``, which differs for very short-dated options.
* rho: index points per **1.00** change in ``r`` (per 10,000 bp).
  :func:`rho_per_rate_point` divides by 100 (per 1 percentage point).

Degenerate inputs (``T = 0`` or ``sigma = 0``)
----------------------------------------------
The value is then ``max(x, 0)`` with ``x = w (S e^{-qT} - K e^{-rT})``: a kinked
function of ``S``.  Away from the kink (``x != 0``) every Greek is the exact
derivative of that deterministic value, which is also the ``T -> 0+`` /
``sigma -> 0+`` limit of the formulas above: ``gamma = vega = 0``,
``delta = w e^{-qT}`` in the money and 0 out of it, and theta/rho of the
discounted forward payoff.  **At the kink** (forward equal to strike, e.g.
``S == K`` at expiry) delta is a jump, gamma a Dirac mass and vega/theta
one-sided, so every Greek is ``NaN`` there rather than a misleading number.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from .black_scholes import _price, _ret, norm_pdf, prepare
from .conventions import DAYS_PER_YEAR

GREEK_NAMES = ("delta", "gamma", "vega", "theta", "rho")


def greeks(S, K, T, r, q, sigma, option_type, which=("price", *GREEK_NAMES)) -> dict:
    """Price and/or Greeks in one pass (shared ``d1``, ``d2``, discount factors).

    Returns a dict keyed by the names in ``which`` (``"price"`` and any of
    :data:`GREEK_NAMES`), each a float or an array in internal units.
    """
    unknown = set(which) - {"price", *GREEK_NAMES}
    if unknown:
        raise ValueError(f"unknown output(s) {sorted(unknown)}")
    S, K, T, r, q, sigma, is_call, scalar = prepare(S, K, T, r, q, sigma, option_type)
    w = np.where(is_call, 1.0, -1.0)
    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    sqrt_t = np.sqrt(T)
    degenerate = (T == 0) | (sigma == 0)
    any_degenerate = bool(degenerate.any())
    if any_degenerate:  # finite placeholders; those entries are replaced at the end
        sigma_c = np.where(degenerate, 1.0, sigma)
        sqrt_t_c = np.where(degenerate, 1.0, sqrt_t)
    else:
        sigma_c, sqrt_t_c = sigma, sqrt_t
    vol = sigma_c * sqrt_t_c
    d1 = (np.log(S / K) + (r - q) * T) / vol + 0.5 * vol
    d2 = d1 - vol
    pdf_d1 = norm_pdf(d1)
    s_disc_q = S * disc_q
    k_disc_r = K * disc_r

    out: dict = {}
    for name in which:
        if name == "price":
            value = _price(S, K, T, r, q, sigma, is_call)
        elif name == "delta":
            value = w * disc_q * ndtr(w * d1)
        elif name == "gamma":
            value = disc_q * pdf_d1 / (S * vol)
        elif name == "vega":
            value = s_disc_q * pdf_d1 * sqrt_t_c
        elif name == "theta":
            value = (-s_disc_q * pdf_d1 * sigma_c / (2.0 * sqrt_t_c)
                     - w * r * k_disc_r * ndtr(w * d2) + w * q * s_disc_q * ndtr(w * d1))
        else:  # rho
            value = w * k_disc_r * T * ndtr(w * d2)
        if any_degenerate and name != "price":
            value = np.where(degenerate, _degenerate(name, w, s_disc_q, k_disc_r, disc_q, T, r, q),
                             value)
        out[name] = _ret(value, scalar)
    return out


def _degenerate(name, w, s_disc_q, k_disc_r, disc_q, T, r, q):
    """Greeks of the deterministic value ``max(x, 0)``, NaN at the kink ``x == 0``."""
    x = w * (s_disc_q - k_disc_r)
    itm = (x > 0).astype(np.float64)
    if name == "delta":
        value = w * disc_q * itm
    elif name in ("gamma", "vega"):
        value = np.zeros_like(x)
    elif name == "theta":
        value = itm * w * (q * s_disc_q - r * k_disc_r)
    else:  # rho
        value = itm * w * k_disc_r * T
    return np.where(x == 0, np.nan, value)


def delta(S, K, T, r, q, sigma, option_type):
    """dV/dS."""
    return greeks(S, K, T, r, q, sigma, option_type, ("delta",))["delta"]


def gamma(S, K, T, r, q, sigma, option_type="call"):
    """d2V/dS2 (identical for calls and puts)."""
    return greeks(S, K, T, r, q, sigma, option_type, ("gamma",))["gamma"]


def vega(S, K, T, r, q, sigma, option_type="call"):
    """dV/dsigma per 1.00 of volatility (identical for calls and puts)."""
    return greeks(S, K, T, r, q, sigma, option_type, ("vega",))["vega"]


def theta(S, K, T, r, q, sigma, option_type):
    """dV/dt per year of calendar time (= -dV/dT)."""
    return greeks(S, K, T, r, q, sigma, option_type, ("theta",))["theta"]


def rho(S, K, T, r, q, sigma, option_type):
    """dV/dr per 1.00 of the continuously compounded rate."""
    return greeks(S, K, T, r, q, sigma, option_type, ("rho",))["rho"]


def vega_per_vol_point(vega_per_unit):
    """Vega per one volatility point (sigma 0.15 -> 0.16)."""
    return np.divide(vega_per_unit, 100.0)


def theta_per_calendar_day(theta_per_year):
    """Theta per calendar day (ACT/365F)."""
    return np.divide(theta_per_year, DAYS_PER_YEAR)


def rho_per_rate_point(rho_per_unit):
    """Rho per one percentage point of the rate (r 0.065 -> 0.075)."""
    return np.divide(rho_per_unit, 100.0)
