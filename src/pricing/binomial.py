"""Cox-Ross-Rubinstein (1979) binomial tree for European options with dividend yield.

Tree (``N`` steps, conventions in :mod:`pricing.conventions`)
-------------------------------------------------------------
::

    dt = T / N,   u = exp(sigma sqrt(dt)),   d = 1/u
    p  = (exp((r - q) dt) - d) / (u - d)          risk-neutral up probability
    S_{N,j} = S u^j d^{N-j} = S exp((2j - N) sigma sqrt(dt)),   j = 0..N
    V_{N,j} = payoff(S_{N,j})
    V_{n,j} = exp(-r dt) [p V_{n+1,j+1} + (1 - p) V_{n+1,j}]      n = N-1 .. 0

``p`` makes the one-step expected index growth equal ``exp((r - q) dt)``, so
the tree is a discrete risk-neutral model only if ``0 < p < 1``, i.e.
``d < exp((r - q) dt) < u``; this fails when ``|r - q| sqrt(dt)`` is large
relative to ``sigma`` (too few steps or very low volatility) and is then an
error, never clipped.  Backward induction overwrites one array of ``N + 1``
values in place: O(N) memory, O(N^2) time.  No early exercise (European
only); American pricing is out of scope.

CRR converges to Black-Scholes at rate O(1/N) but not monotonically: the
error oscillates with the position of the strike relative to the terminal
nodes (odd/even ``N`` in particular), which the convergence study measures.
"""

from __future__ import annotations

import math
import numbers

import numpy as np

from .black_scholes import intrinsic_value, prepare


def crr_parameters(T: float, r: float, q: float, sigma: float, steps: int) -> dict:
    """``dt, u, d, p, discount`` of a CRR tree; raises if ``p`` is not in (0, 1)."""
    if isinstance(steps, bool) or not isinstance(steps, numbers.Integral) or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    if not (T > 0 and sigma > 0):
        raise ValueError("a CRR tree needs T > 0 and sigma > 0 (use the BSM limit otherwise)")
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(
            f"risk-neutral probability p={p:.6g} outside (0, 1): need d < exp((r-q)dt) < u; "
            f"increase steps (|r-q| sqrt(dt) = {abs(r - q) * math.sqrt(dt):.3g} vs sigma = {sigma})")
    return {"dt": dt, "u": u, "d": d, "p": p, "discount": math.exp(-r * dt)}


def crr_price(S: float, K: float, T: float, r: float, q: float, sigma: float,
              option_type: str, steps: int) -> float:
    """European option price from an ``steps``-step CRR tree (scalar inputs)."""
    values = (S, K, T, r, q, sigma)
    if any(np.ndim(v) != 0 for v in values) or np.ndim(option_type) != 0:
        raise ValueError("crr_price takes scalar inputs")
    S, K, T, r, q, sigma, is_call, _ = prepare(S, K, T, r, q, sigma, option_type)
    S, K, T, r, q, sigma = (float(v) for v in (S, K, T, r, q, sigma))
    if T == 0:
        return intrinsic_value(S, K, option_type)
    tree = crr_parameters(T, r, q, sigma, steps)
    p, disc = tree["p"], tree["discount"]
    j = np.arange(steps + 1, dtype=np.float64)
    terminal = S * np.exp((2.0 * j - steps) * (sigma * math.sqrt(tree["dt"])))
    v = np.maximum(terminal - K, 0.0) if bool(is_call) else np.maximum(K - terminal, 0.0)
    pu, pd = disc * p, disc * (1.0 - p)
    for n in range(steps, 0, -1):  # after this step v[:n] holds the n nodes of time n-1
        v[:n] = pd * v[:n] + pu * v[1:n + 1]
    return float(v[0])
