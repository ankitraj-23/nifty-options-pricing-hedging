"""Model-free no-arbitrage checks and an independent numerical reference price.

European no-arbitrage bounds (any model; ``S, K, T, r, q`` as in conventions)
----------------------------------------------------------------------------
::

    max(S e^{-qT} - K e^{-rT}, 0) <= call <= S e^{-qT}
    max(K e^{-rT} - S e^{-qT}, 0) <= put  <= K e^{-rT}

Put-call parity: ``call - put = S e^{-qT} - K e^{-rT}``.

A market price outside the bounds admits a static arbitrage (before costs) and
has no Black-Scholes implied volatility: the BSM price spans exactly the open
interval between the bounds as ``sigma`` runs over ``(0, inf)``.  The future
IV solver uses :func:`price_bounds` to reject such quotes before solving.

:func:`quadrature_price` integrates the discounted payoff against the
risk-neutral lognormal density with adaptive quadrature.  It uses neither
``d1``/``d2`` nor the normal CDF, so it is an independent check of the
closed form under the same model assumptions.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate

from .black_scholes import _ret, prepare


def price_bounds(S, K, T, r, q, option_type):
    """``(lower, upper)`` model-free bounds on a European option price."""
    S, K, T, r, q, _, is_call, scalar = prepare(S, K, T, r, q, 0.0, option_type)
    s_disc = S * np.exp(-q * T)
    k_disc = K * np.exp(-r * T)
    lower = np.maximum(np.where(is_call, s_disc - k_disc, k_disc - s_disc), 0.0)
    upper = np.where(is_call, s_disc, k_disc)
    return _ret(lower, scalar), _ret(upper, scalar)


def within_bounds(option_price, S, K, T, r, q, option_type, tol=0.0):
    """True where ``lower - tol <= price <= upper + tol``."""
    lower, upper = price_bounds(S, K, T, r, q, option_type)
    p = np.asarray(option_price, dtype=np.float64)
    ok = (p >= np.subtract(lower, tol)) & (p <= np.add(upper, tol))
    return bool(ok) if np.ndim(ok) == 0 else ok


def parity_residual(call, put, S, K, T, r, q):
    """``call - put - (S e^{-qT} - K e^{-rT})``: zero under put-call parity."""
    S, K, T, r, q, _, _, scalar = prepare(S, K, T, r, q, 0.0)
    resid = np.asarray(call) - np.asarray(put) - (S * np.exp(-q * T) - K * np.exp(-r * T))
    return _ret(resid, scalar)


def quadrature_price(S: float, K: float, T: float, r: float, q: float, sigma: float,
                     option_type: str) -> float:
    """Scalar reference price: ``e^{-rT} int payoff(S_T(z)) phi(z) dz``.

    ``S_T(z) = S exp((r - q - sigma^2/2) T + sigma sqrt(T) z)`` and ``phi`` is
    the standard normal density written out explicitly.  The integral is split
    at the exercise boundary ``z*`` (payoff kink) and truncated 40 standard
    deviations away, where the density is below 1e-340.
    """
    if not (T > 0 and sigma > 0):
        raise ValueError("quadrature_price needs T > 0 and sigma > 0")
    is_call = option_type.lower() in ("call", "c", "ce")
    vol = sigma * math.sqrt(T)
    drift = (r - q - 0.5 * sigma * sigma) * T

    def integrand(z: float) -> float:
        s_t = S * math.exp(drift + vol * z)
        payoff = s_t - K if is_call else K - s_t
        return payoff * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    z_star = (math.log(K / S) - drift) / vol
    lo, hi = (z_star, max(z_star, 0.0) + 40.0) if is_call else (min(z_star, 0.0) - 40.0, z_star)
    if lo >= hi:
        return 0.0
    # Sub-intervals around the bulk of the density help the adaptive rule.
    edges = sorted({lo, hi, *[x for x in (-8.0, -2.0, 0.0, 2.0, 8.0) if lo < x < hi]})
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        val, _ = integrate.quad(integrand, a, b, epsabs=0.0, epsrel=1e-13, limit=500)
        total += val
    return math.exp(-r * T) * total


#: Default relative bump sizes ``b`` of :func:`finite_difference_greeks`, chosen
#: by the perturbation-size study in :mod:`pricing.experiments`.
DEFAULT_BUMPS = {"delta": 1e-4, "gamma": 1e-3, "vega": 1e-4, "theta": 1e-4, "rho": 1e-4}


def finite_difference_greeks(S: float, K: float, T: float, r: float, q: float, sigma: float,
                             option_type: str, bumps: dict | None = None) -> dict:
    """Central finite-difference Greeks of the BSM price (scalar inputs, T, sigma > 0).

    Bumps scale with each input's natural scale so one relative size ``b``
    suits short and long maturities alike:

    * delta, gamma: ``h = b S sigma sqrt(T)`` (one standard deviation of S_T is
      the scale over which the price curves);
      delta = (V(S+h) - V(S-h)) / 2h, gamma = (V(S+h) - 2V(S) + V(S-h)) / h^2
    * vega: ``h = b sigma``;  (V(sigma+h) - V(sigma-h)) / 2h
    * theta: ``h = b T`` (keeps T - h > 0);  -(V(T+h) - V(T-h)) / 2h
    * rho: ``h = b sigma / sqrt(T)`` (r moves d1 by one unit over sigma/sqrt(T));
      (V(r+h) - V(r-h)) / 2h

    Truncation error is O(h^2); rounding error O(eps V / h) (O(eps V / h^2) for
    gamma), hence the perturbation study.
    """
    from .black_scholes import price

    if not (T > 0 and sigma > 0):
        raise ValueError("finite differences need T > 0 and sigma > 0")
    b = {**DEFAULT_BUMPS, **(bumps or {})}

    def v(s=S, t=T, rr=r, vol=sigma):
        return price(s, K, t, rr, q, vol, option_type)

    out = {}
    h = b["delta"] * S * sigma * math.sqrt(T)
    out["delta"] = (v(s=S + h) - v(s=S - h)) / (2 * h)
    h = b["gamma"] * S * sigma * math.sqrt(T)
    out["gamma"] = (v(s=S + h) - 2 * v() + v(s=S - h)) / (h * h)
    h = b["vega"] * sigma
    out["vega"] = (v(vol=sigma + h) - v(vol=sigma - h)) / (2 * h)
    h = b["theta"] * T
    out["theta"] = -(v(t=T + h) - v(t=T - h)) / (2 * h)
    h = b["rho"] * sigma / math.sqrt(T)
    out["rho"] = (v(rr=r + h) - v(rr=r - h)) / (2 * h)
    return out
