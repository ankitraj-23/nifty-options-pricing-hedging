"""Explicit P&L decomposition of hedged paths (Phase 5A review; post-hoc diagnostics, development only).

Mark points are the path's 15-minute decision instants (entry decision ... exit decision).  At
each mark j the option is valued with the frozen IV information (the row ``select_iv_row``
returns; if none, the previous mark's sigma, flagged) at the decision-bar spot ``S_j`` and the
decision instant's maturity: ``V_j`` = BSM(S_j, K, T_j, r, q, sigma) with the row's rate and
carry.  The **exact** identity (undiscounted, terminal; financing as in the ledger)::

    gross = (V_0 - P_entry)                                  entry: model mark vs fill
          + sum_seg [ (V_{j+1} - V_j) + hedge P&L on (t_j, t_{j+1}] ]
          + (P_exit - V_last) + h_last (S_exit - S_last)     exit: fill vs model mark
          + financing

and per segment ``V_{j+1} - V_j = Delta_j dS + 1/2 Gamma_j dS^2 + vega_j dsigma + theta_j dt + resid``
(Greeks at mark j), so the hedged segment P&L is

    gamma (1/2 Gamma dS^2) + theta + vega + resid + delta mismatch (hedge P&L + Delta_j dS).

The hedge P&L uses the strategy's executed positions and execution spots, so the sum is exact.
For two strategies on one path the option terms are identical: their P&L difference is the
difference of the delta-mismatch terms (+ financing), attributed segment by segment.  Segments
are classified as intraday or overnight (15:15 -> next session's 09:15) and, for the Budget
diagnostic, as the 2026-02-01 session, the two following overnight gaps, other overnight and
other intraday.  Variance attribution of D = X_a - X_b: ``Var(X_a) - Var(X_b) = sum_c
[2 Cov(X_b, D_c) + Cov(D, D_c)]`` (exact, additive over categories).

Run::

    PYTHONPATH=src python -m hedging.decompose
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from datetime import date

import numpy as np
import pyarrow.parquet as pq

from data.hedging_feasibility import GRIDS
from pricing.greeks import greeks

from . import engine
from .experiment import OUT
from .inspect_path import engine_path
from .market import EPOCH, Market

BUDGET_DAY = date(2026, 2, 1)
POST_BUDGET_GAPS = (date(2026, 2, 2), date(2026, 2, 3))     # overnight segments ending on these days
COMPONENTS = ("entry", "exit", "gamma", "theta", "vega", "resid", "mismatch", "financing")


def _marks(market: Market, rec: dict):
    p = rec["path"]
    key = (int(p["contract_expiry"]), float(p["strike"]), p["option_type"] == "CE")
    pit = int(p["pit_expiry"])
    cal = market.calendar
    i0 = cal.index(p["entry_date"])
    i1 = cal.index(p["exit_date"])
    kx = p["exit_exec_bar"]
    gx = max(g for g in GRIDS["15min"] if g < kx)
    marks, sigma, rate, carry = [], None, None, None
    for d in cal[i0:i1 + 1]:
        dd = market.get(d)
        if dd is None:
            continue
        for g in engine.session_points(GRIDS["15min"], dd.session):
            if (d == p["entry_date"] and g < p["entry_bar_decision"]) or (d == p["exit_date"] and g > gx):
                continue
            S = dd.spot[g]
            if not np.isfinite(S):
                continue
            row = engine.select_iv_row(dd, key, g)
            fresh = row is not None
            if fresh:
                sigma = row.iv
                rate = -math.log(row.D) / row.T
                carry = rate - math.log(row.F / row.S) / row.T
            if sigma is None:
                continue
            T = (engine.expiry_minutes(pit) - engine.bar_end_minutes(d, g)) / engine.MIN_PER_YEAR
            gr = greeks(float(S), key[1], T, rate, carry, sigma, "call" if key[2] else "put",
                        ("price", "delta", "gamma", "vega", "theta"))
            marks.append({"day": d, "g": g, "t": engine.bar_end_minutes(d, g), "S": float(S), "sigma": sigma,
                          "fresh": fresh, **{k: float(v) for k, v in gr.items()}})
    return marks


def _segment_category(a, b) -> str:
    if a["day"] == b["day"]:
        return "budget_session_intraday" if a["day"] == BUDGET_DAY else "other_intraday"
    return "post_budget_overnight" if b["day"] in POST_BUDGET_GAPS else "other_overnight"


def decompose_path(market: Market, rec: dict, strategies=("30min", "15min")) -> dict:
    p = rec["path"]
    marks = _marks(market, rec)
    out = {}
    if len(marks) < 2:
        return out
    for s in strategies:
        res = rec["results"][s]["baseline"]
        ev = res["events"]
        comp = defaultdict(float)
        bycat = defaultdict(lambda: defaultdict(float))
        # timeline: marks (spot S_j) and executions (exec spot); position changes at executions
        ev_t, ev_s, ev_h = ev["mins"], ev["spot"], ev["hedge"]
        pos, last_t, last_s, k = 0.0, marks[0]["t"], marks[0]["S"], 0

        def hedge_until(t_end, s_end):
            nonlocal pos, last_t, last_s, k
            pnl = 0.0
            while k < len(ev_t) - 1 and ev_t[k] <= t_end:     # executions before the exit event
                pnl += pos * (ev_s[k] - last_s)
                pos, last_s, last_t = ev_h[k], ev_s[k], ev_t[k]
                k += 1
            pnl += pos * (s_end - last_s)
            last_s, last_t = s_end, t_end
            return pnl

        comp["entry"] = marks[0]["price"] - p["P0"]
        for a, b in zip(marks[:-1], marks[1:]):
            dS = b["S"] - a["S"]
            dV = b["price"] - a["price"]
            hp = hedge_until(b["t"], b["S"])
            dt = (b["t"] - a["t"]) / engine.MIN_PER_YEAR
            parts = {"gamma": 0.5 * a["gamma"] * dS * dS, "theta": a["theta"] * dt,
                     "vega": a["vega"] * (b["sigma"] - a["sigma"])}
            parts["resid"] = dV - a["delta"] * dS - sum(parts.values())
            parts["mismatch"] = hp + a["delta"] * dS
            cat = _segment_category(a, b)
            for c, v in parts.items():
                comp[c] += v
                bycat[cat][c] += v
        # exit: remaining executions (none before the exit event) and the exit fill
        last = marks[-1]
        tail = hedge_until(ev_t[-1] - 1, ev_s[-1]) if k < len(ev_t) - 1 else pos * (ev_s[-1] - last_s)
        comp["exit"] = (p["P1"] - last["price"]) + tail
        comp["financing"] = res["financing"] + res["carry"]
        total = sum(comp.values())
        out[s] = {"components": dict(comp), "by_category": {c: dict(v) for c, v in bycat.items()},
                  "gross": res["gross"], "discount": res["discount"], "identity_error": total - res["gross"]}
    out["n_marks"] = len(marks)
    out["stale_marks"] = sum(1 for m in marks if not m["fresh"])
    out["max_abs_move_segment"] = max(abs(b["S"] - a["S"]) for a, b in zip(marks[:-1], marks[1:]))
    return out


def _attrib(xa, xb, D_by):
    """Exact additive attribution of Var(xa) - Var(xb) over categories of D = xa - xb."""
    D = xa - xb
    cov = lambda x, y: float(np.cov(x, y, ddof=1)[0, 1])
    return {c: 2 * cov(xb, d) + cov(D, d) for c, d in D_by.items()}


def run_cell(source: str, horizon: int, otype: str, limit: int | None = None) -> dict:
    t0 = time.perf_counter()
    paths = pq.read_table(OUT / source / "paths.parquet").to_pylist()
    comp = sorted([p for p in paths if p["horizon"] == horizon and p["exit_rule"] == "baseline"
                   and p["option_type"] == otype and p["moneyness"] == "ATM" and p["outcome"] == "completed"],
                  key=lambda p: (p["entry_date"], p["rank"]))[:limit]
    m = Market(source, cache_days=12)
    recs = []
    for p in comp:
        rec = engine_path(source, p["entry_date"], p["rank"], otype, "ATM", horizon, market=m)
        d = decompose_path(m, rec)
        if d:
            d["entry_date"] = p["entry_date"]
            d["spans_budget"] = p["entry_date"] <= BUDGET_DAY <= p["exit_date"]
            recs.append(d)
    n = len(recs)
    out = {"source": source, "horizon": horizon, "option_type": otype, "moneyness": "ATM", "n": n,
           "max_abs_identity_error": max(abs(r[s]["identity_error"]) for r in recs for s in ("30min", "15min")),
           "stale_mark_share": float(np.mean([r["stale_marks"] / r["n_marks"] for r in recs]))}
    for s in ("30min", "15min"):
        X = np.array([r[s]["gross"] * r[s]["discount"] for r in recs])
        C = {c: np.array([r[s]["components"].get(c, 0.0) * r[s]["discount"] for r in recs]) for c in COMPONENTS}
        out[s] = {"sd_gross": float(np.std(X, ddof=1)),
                  "variance_share": {c: float(np.cov(X, v, ddof=1)[0, 1] / np.var(X, ddof=1)) for c, v in C.items()},
                  "component_sd": {c: float(np.std(v, ddof=1)) for c, v in C.items()},
                  "component_mean": {c: float(np.mean(v)) for c, v in C.items()}}
        cats = sorted({c for r in recs for c in r[s]["by_category"]})
        out[s]["overnight_vs_intraday_variance_share"] = {}
        for grp, members in (("overnight", [c for c in cats if "overnight" in c]),
                             ("intraday", [c for c in cats if "intraday" in c])):
            tot = np.array([sum(sum(r[s]["by_category"].get(c, {}).values()) for c in members) * r[s]["discount"]
                            for r in recs])
            out[s]["overnight_vs_intraday_variance_share"][grp] = float(np.cov(X, tot, ddof=1)[0, 1] / np.var(X, ddof=1))
        res_all = [abs(r[s]["by_category"].get(c, {}).get("resid", 0.0)) for r in recs for c in cats]
        out[s]["resid_by_category_mean_abs"] = {
            c: float(np.mean([abs(r[s]["by_category"].get(c, {}).get("resid", 0.0)) for r in recs
                              if c in r[s]["by_category"]])) for c in cats}
        out[s]["gamma_by_category_mean_abs"] = {
            c: float(np.mean([abs(r[s]["by_category"].get(c, {}).get("gamma", 0.0)) for r in recs
                              if c in r[s]["by_category"]])) for c in cats}
    # difference 15 - 30: attribution by category of the mismatch difference (+ financing)
    xa = np.array([r["15min"]["gross"] * r["15min"]["discount"] for r in recs])
    xb = np.array([r["30min"]["gross"] * r["30min"]["discount"] for r in recs])
    cats = sorted({c for r in recs for s in ("15min", "30min") for c in r[s]["by_category"]})
    D_by = {}
    for c in cats:
        D_by[c] = np.array([sum(r["15min"]["by_category"].get(c, {}).values()) * r["15min"]["discount"]
                            - sum(r["30min"]["by_category"].get(c, {}).values()) * r["30min"]["discount"] for r in recs])
    for c in ("entry", "exit", "financing"):
        D_by[c] = np.array([r["15min"]["components"][c] * r["15min"]["discount"]
                            - r["30min"]["components"][c] * r["30min"]["discount"] for r in recs])
    attr = _attrib(xa, xb, D_by)
    out["var15_minus_var30"] = float(np.var(xa, ddof=1) - np.var(xb, ddof=1))
    out["attribution_var15_minus_var30"] = attr
    out["attribution_check"] = float(sum(attr.values()) - out["var15_minus_var30"])
    span = np.array([r["spans_budget"] for r in recs])
    out["paths_spanning_budget"] = int(span.sum())
    # the same attribution with every category split by path type (Budget-spanning or not)
    split = {}
    for c, d in D_by.items():
        split[f"budget_paths:{c}"] = np.where(span, d, 0.0)
        split[f"other_paths:{c}"] = np.where(span, 0.0, d)
    attr_split = _attrib(xa, xb, split)
    out["attribution_by_path_type"] = {
        "budget_spanning_paths": float(sum(v for k, v in attr_split.items() if k.startswith("budget_paths:"))),
        "other_paths": float(sum(v for k, v in attr_split.items() if k.startswith("other_paths:"))),
        "detail": {k: float(v) for k, v in attr_split.items() if abs(v) > 1e-9}}
    if span.any():
        out["sd_without_budget_paths"] = {"15min": float(np.std(xa[~span], ddof=1)),
                                          "30min": float(np.std(xb[~span], ddof=1))}
        out["mean_D_budget_paths"] = {c: float(D_by[c][span].mean()) for c in D_by}
        out["budget_paths_D_total"] = [round(float(v), 2) for v in (xa - xb)[span]]
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def run() -> dict:
    cells = [("rahul", 5, "CE"), ("rahul", 5, "PE"), ("senthil", 5, "CE"), ("senthil", 5, "PE"),
             ("rahul", 1, "CE"), ("senthil", 1, "CE")]
    return {"definition": __doc__.split("\n\n")[1].strip(), "label": "post hoc diagnostic",
            "cells": [run_cell(*c) for c in cells]}


def main() -> int:
    from .review import merge
    res = run()
    merge("decomposition", res)
    for c in res["cells"]:
        print(c["source"], c["horizon"], c["option_type"], c["n"], round(c["var15_minus_var30"], 1),
              {k: round(v, 1) for k, v in c["attribution_var15_minus_var30"].items()}, c["seconds"])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
