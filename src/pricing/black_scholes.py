"""Black-Scholes-Merton prices of European options on a dividend-paying index.

Equations (conventions in :mod:`pricing.conventions`)
-----------------------------------------------------
::

    d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T)),   d2 = d1 - sigma sqrt(T)
    call = S e^{-qT} N(d1)  - K e^{-rT} N(d2)
    put  = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)

``N`` is the standard normal CDF (``scipy.special.ndtr``, accurate in both
tails) and ``n`` its density.  With ``w = +1`` for a call and ``-1`` for a put
both prices are ``w [S e^{-qT} N(w d1) - K e^{-rT} N(w d2)]``.  Each price is
evaluated with its own tail probabilities rather than through put-call parity,
so a deep out-of-the-money price is not the small difference of two large
numbers.

Degenerate inputs (``T = 0`` or ``sigma = 0``) have no ``d1``; their exact
limit is the discounted payoff on the forward,
``max(w (S e^{-qT} - K e^{-rT}), 0)``, which at ``T = 0`` is the intrinsic
value.  Inputs are validated, never clipped: ``S, K > 0``; ``T, sigma >= 0``;
everything finite.  Any value violating that raises ``ValueError``.

Every function accepts scalars or NumPy-broadcastable arrays and returns a
``float`` when all inputs are scalars.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
CALL_LABELS = ("call", "c", "ce")
PUT_LABELS = ("put", "p", "pe")


def norm_cdf(x):
    """Standard normal CDF."""
    return ndtr(x)


def norm_pdf(x):
    """Standard normal density."""
    return np.exp(-0.5 * np.square(x)) * _INV_SQRT_2PI


def call_mask(option_type) -> np.ndarray:
    """Boolean array, True for calls.

    Accepts ``"call"``/``"put"`` (also ``"C"``/``"P"`` and NSE's ``"CE"``/``"PE"``,
    any case), an array of those labels, or a boolean array (True = call).
    """
    arr = np.asarray(option_type)
    if arr.dtype == bool:
        return arr
    if arr.dtype.kind not in "UO":
        raise ValueError(f"option_type must be labels or a boolean array, got dtype {arr.dtype}")
    labels = np.char.lower(arr.astype(str))
    is_call = np.isin(labels, CALL_LABELS)
    unknown = ~is_call & ~np.isin(labels, PUT_LABELS)
    if unknown.any():
        raise ValueError(f"unknown option_type {labels[unknown].flat[0]!r}; "
                         f"use one of {CALL_LABELS + PUT_LABELS}")
    return is_call


def _fail_if(bad: np.ndarray, name: str, values: np.ndarray, rule: str) -> None:
    if bad.any():
        first = values[bad].flat[0]
        raise ValueError(f"{name} must be {rule}: {int(bad.sum())} invalid value(s), first {first!r}")


def prepare(S, K, T, r, q, sigma, option_type=None):
    """Validate and broadcast inputs.

    Returns ``(S, K, T, r, q, sigma, is_call, scalar)`` as float64 arrays of one
    shape (``is_call`` is None when ``option_type`` is None); ``scalar`` is True
    when every input was a scalar.
    """
    raw = {"S": S, "K": K, "T": T, "r": r, "q": q, "sigma": sigma}
    scalar = all(np.ndim(v) == 0 for v in raw.values()) and np.ndim(option_type) == 0
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}
    for name, x in arrays.items():
        _fail_if(~np.isfinite(x), name, x, "finite")
    _fail_if(arrays["S"] <= 0, "S", arrays["S"], "> 0")
    _fail_if(arrays["K"] <= 0, "K", arrays["K"], "> 0")
    _fail_if(arrays["T"] < 0, "T", arrays["T"], ">= 0 (valuation after expiry)")
    _fail_if(arrays["sigma"] < 0, "sigma", arrays["sigma"], ">= 0")
    is_call = None if option_type is None else call_mask(option_type)
    shapes = [x.shape for x in arrays.values()] + ([] if is_call is None else [is_call.shape])
    shape = np.broadcast_shapes(*shapes)
    out = [np.broadcast_to(x, shape) for x in arrays.values()]
    if is_call is not None:
        is_call = np.broadcast_to(is_call, shape)
    return (*out, is_call, scalar)


def _ret(x, scalar: bool):
    return float(x) if scalar else x


def forward(S, T, r, q):
    """Risk-neutral forward ``F = S exp((r - q) T)``."""
    S, _, T, r, q, _, _, scalar = prepare(S, 1.0, T, r, q, 0.0)
    return _ret(S * np.exp((r - q) * T), scalar)


def d1_d2(S, K, T, r, q, sigma):
    """``(d1, d2)``; defined only for ``T > 0`` and ``sigma > 0``."""
    S, K, T, r, q, sigma, _, scalar = prepare(S, K, T, r, q, sigma)
    _fail_if((T == 0) | (sigma == 0), "T*sigma", T * sigma, "> 0 for d1/d2 to exist")
    vol = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / vol + 0.5 * vol
    d2 = d1 - vol
    return _ret(d1, scalar), _ret(d2, scalar)


def intrinsic_value(S, K, option_type):
    """Payoff at expiry: ``max(S - K, 0)`` (call) or ``max(K - S, 0)`` (put)."""
    S, K, _, _, _, _, is_call, scalar = prepare(S, K, 0.0, 0.0, 0.0, 0.0, option_type)
    w = np.where(is_call, 1.0, -1.0)
    return _ret(np.maximum(w * (S - K), 0.0), scalar)


def _price(S, K, T, r, q, sigma, is_call):
    """Core pricing on validated, broadcast arrays."""
    w = np.where(is_call, 1.0, -1.0)
    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    degenerate = (T == 0) | (sigma == 0)
    vol = sigma * np.sqrt(T)
    vol = np.where(degenerate, 1.0, vol)  # placeholder; degenerate entries replaced below
    d1 = (np.log(S / K) + (r - q) * T) / vol + 0.5 * vol
    d2 = d1 - vol
    value = w * (S * disc_q * ndtr(w * d1) - K * disc_r * ndtr(w * d2))
    if degenerate.any():
        limit = np.maximum(w * (S * disc_q - K * disc_r), 0.0)
        value = np.where(degenerate, limit, value)
    return value


def price(S, K, T, r, q, sigma, option_type):
    """BSM price (index points per unit) of a European call or put."""
    S, K, T, r, q, sigma, is_call, scalar = prepare(S, K, T, r, q, sigma, option_type)
    return _ret(_price(S, K, T, r, q, sigma, is_call), scalar)


def call_price(S, K, T, r, q, sigma):
    """BSM European call price."""
    return price(S, K, T, r, q, sigma, "call")


def put_price(S, K, T, r, q, sigma):
    """BSM European put price."""
    return price(S, K, T, r, q, sigma, "put")
