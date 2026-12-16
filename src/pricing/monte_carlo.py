"""Risk-neutral Monte Carlo prices of European options (exact GBM terminal draws).

A European payoff depends only on ``S_T``, and under GBM ``S_T`` is sampled
exactly -- no time stepping, no discretisation bias::

    S_T = S exp((r - q - sigma^2/2) T + sigma sqrt(T) Z),   Z ~ N(0, 1)
    Y   = exp(-rT) payoff(S_T),   price = E[Y]

Estimators (``n`` = ``n_samples`` = number of payoff evaluations)
------------------------------------------------------------------
``standard``         mean of ``n`` i.i.d. ``Y``; SE = s_Y / sqrt(n).
``antithetic``       ``n/2`` i.i.d. pairs ``(Z, -Z)``; the independent sampling
                     unit is the pair average ``(Y(Z) + Y(-Z))/2``, so
                     SE = s_pair / sqrt(n/2).  Treating the ``n`` correlated
                     values as independent would misstate the SE.
``control_variate``  control ``X = exp(-rT) S_T`` whose expectation is known
                     exactly under a continuous dividend yield,
                     ``E[X] = S e^{-qT}`` (the discounted forward).  Estimate
                     ``Ybar - b (Xbar - S e^{-qT})`` with the variance-optimal
                     ``b = Cov(Y, X) / Var(X)``.  Three ways to obtain ``b``:

                     * default: estimated from the same sample (regression
                       estimator).  Correlation between ``b`` and ``Xbar``
                       makes it biased, O(1/n); SE = sqrt(residual variance
                       / n) with residual variance (S_yy - b S_xy) / (n - 2).
                     * ``pilot_samples = m``: ``b`` from the first ``m`` draws,
                       discarded afterwards; the estimate uses the remaining
                       ``n - m`` draws (total budget stays ``n``).  ``b`` is
                       independent of the main sample, so the estimator is
                       unbiased and its SE is the plain sample SE of
                       ``Y - b (X - E[X])``.
                     * ``control_beta = b``: a fixed, known coefficient (e.g.
                       :func:`gbm_optimal_control_beta`); unbiased likewise.

                     The pricing experiments measure the in-sample bias
                     against both unbiased variants.  Calls are increasing and puts
                     decreasing in ``S_T``, so ``|corr(Y, X)|`` is large for
                     in-the-money options and small for far out-of-the-money
                     ones, where the payoff is mostly zero.

95% confidence interval: estimate +/- 1.959964 SE (normal approximation; it
fails when almost no sample finishes in the money -- see ``n_in_the_money``).

Memory: samples are drawn in batches of ``batch_size`` normals and reduced to
mergeable centred moments (Chan et al. parallel update), so memory is O(batch)
whatever ``n`` is.  With a fixed seed the stream of normals, and hence the
estimate, does not depend on ``batch_size`` (up to float summation order).
Reproducibility: ``numpy.random.default_rng(seed)`` (PCG64).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import ndtr

from .black_scholes import prepare

METHODS = ("standard", "antithetic", "control_variate")
Z_95 = 1.959963984540054


@dataclass(frozen=True)
class MCResult:
    method: str
    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_samples: int        # payoff evaluations (terminal prices simulated)
    n_independent: int    # i.i.d. units behind the standard error
    n_in_the_money: int   # payoff evaluations with a positive payoff
    seed: int
    runtime_s: float
    beta: float | None = None  # control-variate coefficient

    def as_dict(self) -> dict:
        return asdict(self)


def _moments(y: np.ndarray, x: np.ndarray | None) -> tuple:
    """``(n, mean_y, mean_x, S_yy, S_xx, S_xy)`` with centred sums of products."""
    my = float(y.mean())
    dy = y - my
    if x is None:
        return (len(y), my, 0.0, float(dy @ dy), 0.0, 0.0)
    mx = float(x.mean())
    dx = x - mx
    return (len(y), my, mx, float(dy @ dy), float(dx @ dx), float(dy @ dx))


def _merge(a: tuple, b: tuple) -> tuple:
    na, mya, mxa, syya, sxxa, sxya = a
    nb, myb, mxb, syyb, sxxb, sxyb = b
    n = na + nb
    ey, ex = myb - mya, mxb - mxa
    f = na * nb / n
    return (n, mya + ey * nb / n, mxa + ex * nb / n,
            syya + syyb + ey * ey * f, sxxa + sxxb + ex * ex * f, sxya + sxyb + ey * ex * f)


def gbm_optimal_control_beta(S: float, K: float, T: float, r: float, q: float, sigma: float,
                             option_type: str) -> float:
    """Variance-optimal coefficient ``Cov(Y, X) / Var(X)`` under GBM, in closed form.

    With ``F = S e^{(r-q)T}``, ``Y = e^{-rT} payoff`` and ``X = e^{-rT} S_T`` the
    discount factors cancel: ``b = Cov(payoff, S_T) / Var(S_T)``.  For a call,
    ``E[S_T 1{S_T > K}] = F N(d1)`` and ``E[S_T^2 1{S_T > K}] = F^2 e^{sigma^2 T}
    N(d1 + sigma sqrt T)``, so ``Cov = F^2 e^{sigma^2 T} N(d1 + sigma sqrt T) -
    K F N(d1) - F (F N(d1) - K N(d2))`` and ``Var(S_T) = F^2 (e^{sigma^2 T} - 1)``.
    A put payoff is the call payoff minus ``S_T - K``, so ``b_put = b_call - 1``.
    It needs the model's own distribution, so it is a theoretical benchmark for
    the estimated coefficients, not a practical pricing device.
    """
    S, K, T, r, q, sigma, is_call, _ = prepare(S, K, T, r, q, sigma, option_type)
    S, K, T, r, q, sigma = (float(v) for v in (S, K, T, r, q, sigma))
    if not (T > 0 and sigma > 0):
        raise ValueError("needs T > 0 and sigma > 0")
    vol = sigma * math.sqrt(T)
    F = S * math.exp((r - q) * T)
    d1 = (math.log(F / K)) / vol + 0.5 * vol
    d2 = d1 - vol
    growth = math.exp(sigma * sigma * T)
    cov = F * F * growth * ndtr(d1 + vol) - K * F * ndtr(d1) - F * (F * ndtr(d1) - K * ndtr(d2))
    beta_call = float(cov / (F * F * (growth - 1.0)))
    return beta_call if bool(is_call) else beta_call - 1.0


def mc_price(S: float, K: float, T: float, r: float, q: float, sigma: float, option_type: str,
             n_samples: int, *, method: str = "standard", seed: int,
             batch_size: int = 1_000_000, pilot_samples: int = 0,
             control_beta: float | None = None) -> MCResult:
    """Monte Carlo price with standard error and 95% CI (scalar contract inputs).

    ``pilot_samples`` and ``control_beta`` apply to ``method="control_variate"``
    only (see the module docstring); ``n_samples`` always counts every payoff
    evaluation, pilot included.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if any(np.ndim(v) != 0 for v in (S, K, T, r, q, sigma, option_type)):
        raise ValueError("mc_price takes scalar contract inputs")
    S, K, T, r, q, sigma, is_call, _ = prepare(S, K, T, r, q, sigma, option_type)
    S, K, T, r, q, sigma, is_call = (float(S), float(K), float(T), float(r), float(q),
                                     float(sigma), bool(is_call))
    if not (T > 0 and sigma > 0):
        raise ValueError("Monte Carlo needs T > 0 and sigma > 0 (the price is deterministic otherwise)")
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 3:
        raise ValueError(f"n_samples must be an integer >= 3, got {n_samples!r}")
    if method == "antithetic" and n_samples % 2:
        raise ValueError("antithetic sampling needs an even n_samples (pairs)")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if batch_size < 2:
        raise ValueError("batch_size must be >= 2")
    if (pilot_samples or control_beta is not None) and method != "control_variate":
        raise ValueError("pilot_samples / control_beta apply to method='control_variate' only")
    if pilot_samples and control_beta is not None:
        raise ValueError("give either pilot_samples or control_beta, not both")
    if isinstance(pilot_samples, bool) or not isinstance(pilot_samples, int) or pilot_samples < 0:
        raise ValueError(f"pilot_samples must be a non-negative integer, got {pilot_samples!r}")
    if pilot_samples and not 3 <= pilot_samples <= n_samples - 3:
        raise ValueError("pilot_samples must leave at least 3 draws on each side")
    if control_beta is not None and not math.isfinite(control_beta):
        raise ValueError("control_beta must be finite")

    start = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    drift = (r - q - 0.5 * sigma * sigma) * T
    vol = sigma * math.sqrt(T)
    disc = math.exp(-r * T)
    sign = 1.0 if is_call else -1.0

    def discounted_payoff(z: np.ndarray, s_t_out: list | None = None) -> np.ndarray:
        s_t = S * np.exp(drift + vol * z)
        if s_t_out is not None:
            s_t_out.append(s_t)
        y = sign * (s_t - K)
        np.maximum(y, 0.0, out=y)
        y *= disc
        return y

    known_mean = S * math.exp(-q * T)

    def accumulate(count: int, unit) -> tuple[tuple, int]:
        """Draw ``count`` normals in batches; reduce ``unit(z) -> (y, x, itm)`` to moments."""
        acc, itm, done = None, 0, 0
        while done < count:
            m = min(batch_size, count - done)
            y, x, k = unit(rng.standard_normal(m))
            part = _moments(y, x)
            acc = part if acc is None else _merge(acc, part)
            itm += k
            done += m
        return acc, itm

    def standard(z):
        y = discounted_payoff(z)
        return y, None, int(np.count_nonzero(y))

    def antithetic(z):
        y_up, y_dn = discounted_payoff(z), discounted_payoff(-z)
        k = int(np.count_nonzero(y_up)) + int(np.count_nonzero(y_dn))
        return 0.5 * (y_up + y_dn), None, k

    def with_control(z):
        s_t: list = []
        y = discounted_payoff(z, s_t)
        return y, disc * s_t[0], int(np.count_nonzero(y))

    beta = None
    if method == "standard":
        (n, mean_y, _, s_yy, _, _), itm = accumulate(n_samples, standard)
        estimate, variance = mean_y, s_yy / (n - 1)
    elif method == "antithetic":
        (n, mean_y, _, s_yy, _, _), itm = accumulate(n_samples // 2, antithetic)
        estimate, variance = mean_y, s_yy / (n - 1)
    elif pilot_samples == 0 and control_beta is None:  # in-sample regression estimator
        (n, mean_y, mean_x, s_yy, s_xx, s_xy), itm = accumulate(n_samples, with_control)
        beta = s_xy / s_xx if s_xx > 0 else 0.0
        estimate = mean_y - beta * (mean_x - known_mean)
        variance = max(s_yy - beta * s_xy, 0.0) / (n - 2)
    else:  # coefficient independent of the main sample: plain MC on Y - b (X - E[X])
        itm = 0
        if pilot_samples:
            (_, _, _, _, p_xx, p_xy), itm = accumulate(pilot_samples, with_control)
            beta = p_xy / p_xx if p_xx > 0 else 0.0
        else:
            beta = float(control_beta)

        def adjusted(z):
            y, x, k = with_control(z)
            return y - beta * (x - known_mean), None, k

        (n, estimate, _, s_uu, _, _), itm_main = accumulate(n_samples - pilot_samples, adjusted)
        itm += itm_main
        variance = s_uu / (n - 1)
    se = math.sqrt(variance / n)
    return MCResult(method=method, price=estimate, std_error=se,
                    ci_low=estimate - Z_95 * se, ci_high=estimate + Z_95 * se,
                    n_samples=n_samples, n_independent=n, n_in_the_money=itm, seed=int(seed),
                    runtime_s=time.perf_counter() - start, beta=beta)
