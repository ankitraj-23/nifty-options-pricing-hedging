"""Discounted-gains P&L identity, written independently of :mod:`hedging.ledger` (review audit).

Accounting identity (derived independently of :mod:`hedging.ledger`)
--------------------------------------------------------------------
Let ``beta(t) = exp(int_0^t r)`` be the cash account (piecewise-constant rate ``r_i`` on
``[t_i, t_{i+1})``) and ``D_i = 1 / beta(t_i)``.  A self-financing strategy with zero initial
wealth holds ``h_i`` index units on ``[t_i, t_{i+1})`` plus one long option.  Trades at ``t_i``
exchange cash and index at the same price, so they do not change discounted wealth except for the
cost ``c_i = k |h_i - h_{i-1}| S_i``.  Between trades the cash account is constant in discounted
terms, so the discounted wealth changes only through the discounted index position, the carry
paid on it and the option's own cash flows::

    PV = D_n P_exit - P_entry
         + sum_{i<n} h_i (D_{i+1} S_{i+1} - D_i S_i)          discounted underlying gains
         + sum_{i<n} D_{i+1} h_i q_i S_i (t_{i+1} - t_i)       carry received at t_{i+1}
         - sum_{i<=n} D_i c_i                                    each cost discounted from its date

and ``PV = D_n x terminal cash``.  This is a different formula from the ledger's growth-factor
decomposition (no cash recursion, no growth factors, no cost aggregation).  Note that
``sum D_i c_i != D_n sum c_i``: a cost paid before the exit forgoes interest (financed at r).
"""

from __future__ import annotations

import math

import numpy as np


def discounted_gains_pv(times, spot, hedge, option_entry, option_exit, rates, carry_q=None,
                        cost_bp: float = 0.0) -> dict[str, float]:
    """Present value at the first event of the self-financing P&L (see module docstring)."""
    t = [float(x) for x in times]
    s = [float(x) for x in spot]
    h = [float(x) for x in hedge]
    n = len(t) - 1
    r = [float(x) for x in (rates if np.ndim(rates) else [rates] * n)]
    q = [0.0] * n if carry_q is None else [float(x) for x in carry_q]
    D = [1.0]
    for i in range(n):
        D.append(D[-1] * math.exp(-r[i] * (t[i + 1] - t[i])))
    gains = sum(h[i] * (D[i + 1] * s[i + 1] - D[i] * s[i]) for i in range(n))
    carry = sum(D[i + 1] * h[i] * q[i] * s[i] * (t[i + 1] - t[i]) for i in range(n))
    prev, costs, costs_undisc = 0.0, 0.0, 0.0
    for i in range(n + 1):
        c = abs(h[i] - prev) * s[i] * cost_bp * 1e-4
        costs += D[i] * c
        costs_undisc += c
        prev = h[i]
    option = D[n] * option_exit - option_entry
    return {"pv": option + gains + carry - costs, "option_pv": option, "gains_pv": gains,
            "carry_pv": carry, "cost_pv": costs, "cost_undiscounted_sum": costs_undisc,
            "cost_discounted_from_exit": costs_undisc * D[n], "D_n": D[n]}
