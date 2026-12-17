"""Self-financing cash/position ledger of one hedged option position (pure functions).

Units: index points per option unit (one long option per unit of the index).  Time in years
(ACT/365F).  Events are the **execution** instants of one path and strategy:

    event 0        option bought at ``option_entry``, hedge set to ``hedge[0]``
    events 1..n-1  hedge rebalanced to ``hedge[i]`` at ``spot[i]``
    event n        option sold at ``option_exit``, hedge liquidated (``hedge[n]`` must be 0)

Cash (zero initial wealth; the premium and every hedge trade are financed)::

    C_0 = -P_entry - dh_0 S_0 - cost_0
    C_i = C_{i-1} exp(r_{i-1} (t_i - t_{i-1})) + carry_i - dh_i S_i - cost_i      (i >= 1)
    C_n += P_exit
    dh_i = hedge[i] - hedge[i-1]  (hedge[-1] = 0),  cost_i = |dh_i| S_i bp / 10^4
    carry_i = hedge[i-1] q_{i-1} S_{i-1} (t_i - t_{i-1})   (implied-carry scenario; else 0)

Terminal P&L = C_n (all positions closed).  Exact decomposition with growth factors
``G_i = exp(sum_{j>=i} r_j dt_j)`` (event i to exit)::

    option    = P_exit - P_entry
    hedge     = -sum_i dh_i S_i              = sum_i hedge[i] (S_{i+1} - S_i)
    carry     = sum_i carry_i
    financing = sum_i cf_i (G_i - 1) over the non-cost cash flows cf_i
    cost_fv   = sum_i cost_i G_i             (costs carried to the exit, incl. forgone interest)
    net       = option + hedge + carry + financing - cost_fv = C_n
    gross     = net at zero cost

Because cash is linear in the cost rate, ``net(bp) = gross - bp/10^4 * turnover_fv`` with
``turnover_fv = sum_i |dh_i| S_i G_i``: one zero-cost run gives every cost scenario exactly
(verified against explicit runs in the tests).  Discounted values multiply by
``1 / G_0 = exp(-sum r_j dt_j)``.

:func:`reference_ledger` is an independent event loop (no growth factors) used by the tests to
cross-check :func:`run_ledger`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

BP = 1e-4


def _validate(times, spot, hedge, rates, carry_q):
    t = np.asarray(times, float)
    s = np.asarray(spot, float)
    h = np.asarray(hedge, float)
    n = t.size - 1
    if n < 1 or s.size != t.size or h.size != t.size:
        raise ValueError("need >= 2 events and equal-length times/spot/hedge")
    if np.any(np.diff(t) < 0):
        raise ValueError("event times must be non-decreasing")
    if not np.all(np.isfinite(s)) or np.any(s <= 0) or not np.all(np.isfinite(h)):
        raise ValueError("spot must be positive and finite, hedge finite")
    if h[-1] != 0.0:
        raise ValueError("the hedge must be liquidated at the last event")
    r = np.broadcast_to(np.asarray(rates, float), (n,)).copy()
    q = np.zeros(n) if carry_q is None else np.broadcast_to(np.asarray(carry_q, float), (n,)).copy()
    return t, s, h, r, q


def run_ledger(times, spot, hedge, option_entry: float, option_exit: float, rates,
               carry_q=None, cost_bp: float = 0.0) -> dict[str, Any]:
    """Vectorised ledger; returns the decomposition (see module docstring)."""
    t, s, h, r, q = _validate(times, spot, hedge, rates, carry_q)
    dt = np.diff(t)
    dh = np.diff(np.r_[0.0, h])
    # growth from event i to the exit: G_i = exp(sum_{j>=i} r_j dt_j)
    acc = np.r_[np.cumsum((r * dt)[::-1])[::-1], 0.0]
    G = np.exp(acc)
    trade_cf = -dh * s
    carry = np.r_[0.0, h[:-1] * q * s[:-1] * dt]
    cost = np.abs(dh) * s * cost_bp * BP
    option_cf = np.zeros_like(s)
    option_cf[0] -= option_entry
    option_cf[-1] += option_exit
    noncost = option_cf + trade_cf + carry
    financing = float(np.sum(noncost * (G - 1.0)))
    cost_fv = float(np.sum(cost * G))
    option = float(option_exit - option_entry)
    hedge_pnl = float(np.sum(trade_cf))
    carry_pnl = float(np.sum(carry))
    gross = option + hedge_pnl + carry_pnl + financing
    net = gross - cost_fv
    df = float(np.exp(-acc[0]))
    return {
        "option": option, "hedge": hedge_pnl, "carry": carry_pnl, "financing": financing,
        "cost_raw": float(np.sum(cost)), "cost_fv": cost_fv, "gross": gross, "net": net,
        "discount": df, "gross_pv": gross * df, "net_pv": net * df,
        "turnover_units": float(np.sum(np.abs(dh))),
        "turnover_notional": float(np.sum(np.abs(dh) * s)),
        "turnover_fv": float(np.sum(np.abs(dh) * s * G)),
        "n_trades": int(np.count_nonzero(dh)),
        "hedge_price_pnl": float(np.sum(h[:-1] * np.diff(s))),
    }


def reference_ledger(times, spot, hedge, option_entry: float, option_exit: float, rates,
                     carry_q=None, cost_bp: float = 0.0) -> dict[str, Any]:
    """Plain event loop with explicit accrual; returns terminal cash and the event table."""
    t, s, h, r, q = _validate(times, spot, hedge, rates, carry_q)
    rows = []
    cash, prev_h = 0.0, 0.0
    for i in range(t.size):
        interest = carry = 0.0
        if i > 0:
            grown = cash * np.exp(r[i - 1] * (t[i] - t[i - 1]))
            interest = grown - cash
            carry = prev_h * q[i - 1] * s[i - 1] * (t[i] - t[i - 1])
            cash = grown + carry
        opt = -option_entry if i == 0 else (option_exit if i == t.size - 1 else 0.0)
        dh = h[i] - prev_h
        trade = -dh * s[i]
        cost = abs(dh) * s[i] * cost_bp * BP
        cash += opt + trade - cost
        rows.append({"i": i, "t": t[i], "spot": s[i], "hedge_before": prev_h, "hedge_after": h[i],
                     "dh": dh, "option_cf": opt, "trade_cf": trade, "cost": cost,
                     "interest": interest, "carry": carry, "cash": cash})
        prev_h = h[i]
    return {"terminal": cash, "events": rows}
