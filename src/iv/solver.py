"""Vectorised European implied-volatility solver on the discounted-forward formulation.

Model
-----
With forward ``F``, discount factor ``D = exp(-r T)`` and ``w = +1`` (call) /
``-1`` (put), the European price under lognormal dynamics is Black (1976)::

    V(sigma) = D * w * [F N(w d1) - K N(w d2)],   d1 = ln(F/K)/(sigma sqrt T) + sigma sqrt(T)/2

This is the Phase-3 BSM price with ``S = F`` and ``q = r`` (then
``S e^{-qT} = F D`` and the BSM forward is ``F``), so the solver calls the
validated :func:`pricing.greeks.greeks` with ``r = q = -ln(D)/T`` for price and
vega -- no pricing formula is re-implemented here.  Working on ``F`` and ``D``
means a market-implied forward is used directly; no dividend yield has to be
annualised from it (which is unstable as ``T -> 0``).

Total standard deviation.  ``V`` depends on ``sigma`` and ``T`` only through
``v = sigma sqrt(T)``.  Newton's method is invariant under the linear change
of variable ``sigma -> v`` (same iterates up to rounding), so a separate
``v``-space solver was not adopted; the invariance is tested instead.  The
near-expiry difficulty is identifiability (tiny vega per price tick), not
the iteration, and is measured from half-tick IV intervals (:mod:`iv.build`).

Algorithm
---------
1. **Input validation** (explicit status, nothing clipped): finite inputs,
   ``price > 0``, ``F, K > 0``, ``T > 0``, ``D > 0``.
2. **Model-free bounds**: ``D max(w(F-K), 0) < V < D F`` (call) or ``D K``
   (put).  ``price <= lower`` or ``price >= upper`` has no implied volatility.
3. **Bracket** ``[SIGMA_MIN, SIGMA_MAX]``: a price below ``V(SIGMA_MIN)`` or above
   ``V(SIGMA_MAX)`` is reported as outside the bracket, never clipped.
4. **Safeguarded Newton-Raphson** with analytical vega from the Manaster-Koehler
   start ``sigma0 = sqrt(2 |ln(F/K)| / T)`` (the inflection point of ``V`` in
   ``sigma``, from which Newton converges monotonically in exact arithmetic),
   floored at ``SIGMA0_FLOOR``.  A bracket ``[lo, hi]`` is maintained from the
   sign of the residual (``V`` is strictly increasing).  An element leaves
   Newton for Brent if vega is not positive, a step is non-finite or would
   leave the bracket (this also prevents negative volatility), the absolute
   residual stops decreasing (rounding-noise stagnation), or
   ``NEWTON_MAX_ITER`` is reached.
5. **Brent's method** (:func:`scipy.optimize.brentq`) on the element's
   Newton-maintained bracket, which is guaranteed to contain the root.

Float64 price noise and convergence
-----------------------------------
The two terms of the formula have magnitudes ``D F N(w d1)`` and
``D K N(w d2)``; an in-the-money price is their difference, so its float64
evaluation error is about ``eps`` times the larger term, while an
out-of-the-money price (both terms in the tail) is accurate to ``eps`` relative.
``noise = PRICE_NOISE_ULPS * eps * max(terms)`` models that floor.  Both
criteria are required for convergence:

* pricing residual ``|V(sigma) - price| <= PRICE_RTOL * price + noise``, and
* volatility: Newton step ``|delta sigma| <= max(SIGMA_TOL, 2 noise / vega)``
  (Brent: final bracket width ``<= BRENT_XTOL + 4 eps sigma``),

i.e. convergence to the best resolution float64 allows.  A root is then checked
for **numerical identifiability**: ``noise / vega > IV_NUMERIC_RESOLUTION`` means
the price does not determine sigma at float64 precision (deep in-the-money or
very short options whose time value is below the price's rounding); the status
is ``vega_too_small`` with ``iv`` NaN.

Statuses (``STATUS``) are mutually exclusive; ``method`` is 1 (Newton) or 2
(Brent) for every root found (including ``vega_too_small``) and 0 otherwise.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from pricing.black_scholes import call_mask
from pricing.greeks import greeks

SIGMA_MIN = 1e-4          # 0.01 vol points
SIGMA_MAX = 10.0          # 1000 vol points
SIGMA0_FLOOR = 0.01
NEWTON_MAX_ITER = 50
BRENT_MAX_ITER = 200
PRICE_RTOL = 1e-10
PRICE_NOISE_ULPS = 64.0
SIGMA_TOL = 1e-10         # absolute, decimal volatility
BRENT_XTOL = 1e-13
#: Largest volatility uncertainty float64 price noise may cause before a root
#: is declared numerically unidentified (``noise / vega``).
IV_NUMERIC_RESOLUTION = 1e-6
_EPS = float(np.finfo(np.float64).eps)

STATUS = {
    "converged": 0,
    "invalid_input": 1,
    "below_lower_bound": 2,
    "above_upper_bound": 3,
    "below_bracket": 4,
    "above_bracket": 5,
    "not_converged": 6,
    "vega_too_small": 7,
}
STATUS_NAMES = {v: k for k, v in STATUS.items()}
METHOD_NAMES = {0: "none", 1: "newton", 2: "brent"}


def _price_vega(F, K, T, D, sigma, is_call):
    """Black-76 price and vega via the Phase-3 BSM engine (S = F, q = r)."""
    r = -np.log(D) / T
    g = greeks(F, K, T, r, r, sigma, is_call, which=("price", "vega"))
    return np.asarray(g["price"], dtype=np.float64), np.asarray(g["vega"], dtype=np.float64)


def price_noise(F, K, T, D, sigma, is_call):
    """Float64 evaluation-noise model of the price (see module docstring)."""
    v = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(F / K) / v + 0.5 * v
    w = np.where(is_call, 1.0, -1.0)
    terms = np.maximum(F * ndtr(w * d1), K * ndtr(w * (d1 - v)))
    return PRICE_NOISE_ULPS * _EPS * D * terms


def bounds(F, K, D, is_call):
    """Model-free ``(lower, upper)`` bounds of a European price on forward ``F``."""
    lower = D * np.maximum(np.where(is_call, F - K, K - F), 0.0)
    upper = D * np.where(is_call, F, K)
    return lower, upper


def initial_guess(F, K, T):
    """Manaster-Koehler inflection point ``sqrt(2|ln F/K|/T)``, floored and capped."""
    mk = np.sqrt(2.0 * np.abs(np.log(F / K)) / T)
    return np.clip(mk, SIGMA0_FLOOR, SIGMA_MAX * 0.5)


def _brent(target, F, K, T, D, call, lo, hi):
    """Brent on ``[lo, hi]``; returns ``(root or None, function calls)``."""
    calls = [0]

    def fn(s):
        calls[0] += 1
        return float(_price_vega(F, K, T, D, s, call)[0]) - target

    fa, fb = fn(lo), fn(hi)
    if fa == 0 or fb == 0:
        return (lo if fa == 0 else hi), calls[0]
    if fa > 0 or fb < 0:                           # not a bracket: cannot happen if valid
        return None, calls[0]
    try:
        root = brentq(fn, lo, hi, xtol=BRENT_XTOL, rtol=4 * _EPS, maxiter=BRENT_MAX_ITER)
    except RuntimeError:
        return None, calls[0]
    return root, calls[0]


def implied_vol(price, F, K, T, D, option_type, *, sigma0=None, use_newton=True) -> dict:
    """Implied volatility of European prices on a forward (vectorised).

    Arguments broadcast together.  ``option_type``: labels (``CE``/``PE``,
    ``call``/``put``) or a boolean array (True = call).  ``sigma0`` overrides
    the initial guess (it is clipped into the bracket).  ``use_newton=False``
    sends every solvable element straight to Brent (validation only).

    Returns a dict of arrays: ``iv`` (NaN unless converged), ``status``
    (int8, :data:`STATUS`), ``method`` (int8, :data:`METHOD_NAMES`),
    ``iterations`` (Newton steps, plus Brent function calls if used),
    ``residual`` (model - market price at the root), ``vega`` (at the root, per
    1.00 vol), ``resolution`` (float64 noise / vega: the volatility resolution
    of the root), ``lower``/``upper`` (the bounds).
    """
    is_call = call_mask(option_type)
    arrays = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in (price, F, K, T, D)),
                                 is_call)
    price, F, K, T, D = (np.array(a, dtype=np.float64).ravel() for a in arrays[:5])
    is_call = np.array(arrays[5], dtype=bool).ravel()
    shape = arrays[0].shape
    n = price.size

    iv = np.full(n, np.nan)
    status = np.full(n, STATUS["converged"], dtype=np.int8)
    method = np.zeros(n, dtype=np.int8)
    iters = np.zeros(n, dtype=np.int16)
    residual = np.full(n, np.nan)
    vega = np.full(n, np.nan)
    resolution = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    upper = np.full(n, np.nan)

    finite = np.isfinite(price) & np.isfinite(F) & np.isfinite(K) & np.isfinite(T) & np.isfinite(D)
    valid = finite & (price > 0) & (F > 0) & (K > 0) & (T > 0) & (D > 0)
    status[~valid] = STATUS["invalid_input"]
    idx = np.flatnonzero(valid)
    if idx.size:
        lo_b, up_b = bounds(F[idx], K[idx], D[idx], is_call[idx])
        lower[idx], upper[idx] = lo_b, up_b
        status[idx[price[idx] <= lo_b]] = STATUS["below_lower_bound"]
        status[idx[price[idx] >= up_b]] = STATUS["above_upper_bound"]
        idx = idx[(price[idx] > lo_b) & (price[idx] < up_b)]
    if idx.size:
        v_min, _ = _price_vega(F[idx], K[idx], T[idx], D[idx], SIGMA_MIN, is_call[idx])
        v_max, _ = _price_vega(F[idx], K[idx], T[idx], D[idx], SIGMA_MAX, is_call[idx])
        below = price[idx] < v_min
        above = price[idx] > v_max
        status[idx[below]] = STATUS["below_bracket"]
        status[idx[above]] = STATUS["above_bracket"]
        idx = idx[~below & ~above]

    if idx.size:
        lo = np.full(idx.size, SIGMA_MIN)
        hi = np.full(idx.size, SIGMA_MAX)
        guess = initial_guess(F[idx], K[idx], T[idx])
        if sigma0 is None:
            sig = guess
        else:
            s0 = np.broadcast_to(np.asarray(sigma0, float), shape).ravel()[idx]
            sig = np.where(np.isfinite(s0), np.clip(s0, SIGMA_MIN, SIGMA_MAX), guess)
        active = np.full(idx.size, bool(use_newton))
        done = np.zeros(idx.size, dtype=bool)
        n_iter = np.zeros(idx.size, dtype=np.int16)
        res = np.full(idx.size, np.nan)
        veg = np.full(idx.size, np.nan)
        prev_abs_f = np.full(idx.size, np.inf)
        for _ in range(NEWTON_MAX_ITER):
            a = np.flatnonzero(active)
            if a.size == 0:
                break
            j = idx[a]
            p, vg = _price_vega(F[j], K[j], T[j], D[j], sig[a], is_call[j])
            noise = price_noise(F[j], K[j], T[j], D[j], sig[a], is_call[j])
            f = p - price[j]
            res[a], veg[a] = f, vg
            # Maintain the bracket from the sign of the residual (V increasing in sigma).
            lo[a] = np.where(f < 0, np.maximum(lo[a], sig[a]), lo[a])
            hi[a] = np.where(f > 0, np.minimum(hi[a], sig[a]), hi[a])
            ok_vega = vg > 0
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                step = f / vg
                step_tol = np.maximum(SIGMA_TOL, 2.0 * noise / vg)
            conv = ok_vega & (np.abs(f) <= PRICE_RTOL * price[j] + noise) & (np.abs(step) <= step_tol)
            finished = conv | (f == 0)
            done[a[finished]] = True
            active[a[finished]] = False
            rest = ~finished
            new = sig[a] - step
            n_iter[a[rest]] += 1
            # Stagnation: in exact arithmetic |f| falls monotonically from the
            # Manaster-Koehler start; a non-decreasing |f| means rounding noise.
            stalled = np.abs(f) >= prev_abs_f[a]
            prev_abs_f[a] = np.abs(f)
            bad = rest & (~ok_vega | ~np.isfinite(new) | (new <= lo[a]) | (new >= hi[a]) | stalled)
            active[a[bad]] = False                     # hand over to Brent
            good = rest & ~bad
            sig[a[good]] = new[good]
        # Elements still active hit the iteration limit; they go to Brent too.
        sel = idx[done]
        iv[sel], method[sel], iters[sel] = sig[done], 1, n_iter[done]
        residual[sel], vega[sel] = res[done], veg[done]

        for pos in np.flatnonzero(~done):
            i = int(idx[pos])
            root, calls = _brent(price[i], F[i], K[i], T[i], D[i], bool(is_call[i]),
                                 float(lo[pos]), float(hi[pos]))
            iters[i] = min(int(n_iter[pos]) + calls, np.iinfo(np.int16).max)
            if root is None:
                status[i] = STATUS["not_converged"]
                continue
            p, vg = _price_vega(F[i], K[i], T[i], D[i], root, bool(is_call[i]))
            f = float(p) - price[i]
            residual[i] = f
            tol = PRICE_RTOL * price[i] + float(price_noise(F[i], K[i], T[i], D[i], root,
                                                            bool(is_call[i])))
            if abs(f) <= tol:
                iv[i], method[i], vega[i] = root, 2, float(vg)
            else:
                status[i] = STATUS["not_converged"]

    # Numerical identifiability of every root.
    solved = np.flatnonzero(status == STATUS["converged"])
    if solved.size:
        noise = price_noise(F[solved], K[solved], T[solved], D[solved], iv[solved], is_call[solved])
        with np.errstate(divide="ignore"):
            resolution[solved] = noise / vega[solved]
        flat = ~(resolution[solved] <= IV_NUMERIC_RESOLUTION)
        status[solved[flat]] = STATUS["vega_too_small"]
        iv[solved[flat]] = np.nan

    out = {"iv": iv, "status": status, "method": method, "iterations": iters,
           "residual": residual, "vega": vega, "resolution": resolution, "lower": lower,
           "upper": upper}
    if shape == ():
        return {k: v[0].item() for k, v in out.items()}
    return {k: v.reshape(shape) for k, v in out.items()}


def implied_vol_scalar(price: float, F: float, K: float, T: float, D: float,
                       option_type: str) -> dict:
    """Scalar convenience wrapper (same algorithm, same statuses)."""
    return implied_vol(float(price), float(F), float(K), float(T), float(D), option_type)


def status_name(code: int) -> str:
    return STATUS_NAMES[int(code)]
