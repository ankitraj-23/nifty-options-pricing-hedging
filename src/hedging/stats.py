"""Aggregate hedging statistics on the development results (definitions: protocol §6.7-6.8).

Run (after :mod:`hedging.experiment`)::

    PYTHONPATH=src python -m hedging.stats          # writes reports/hedging_development.json

All P&L figures are discounted terminal P&L per option unit in index points.  Net P&L at a
hedge cost of ``bp`` basis points (one way, on the index hedge's traded notional, every trade
including the initial hedge and the final unwind) is exact: ``(gross - bp 1e-4 turnover_fv) x
discount``, where ``turnover_fv`` carries each cost to the exit with the cash account's interest.
Break-even costs are the exact sign changes of a quadratic (RMSE, SD) or linear (mean) function of
the cost; they are validated against a dense-grid recomputation (``break_even_grid_check``).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from . import engine, inference
from .jsonio import CONVENTIONS, write_json
from .experiment import OUT, config
from .guard import HOLDOUT_START, assert_development

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_JSON = REPO_ROOT / "reports/hedging_development.json"
COSTS_BP = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
OPTION_COSTS = (0.0025, 0.01)
SEED = 20261217
REPS = 2000
ES_MIN_N = 200
SMALL_N = 100
PREMIUM_FLOOR = 0.001
HEDGED = ("static", "daily", "60min", "30min", "15min")
PAIRS = (("15min", "30min"), ("30min", "60min"), ("60min", "daily"), ("daily", "static"),
         ("15min", "static"), ("60min", "static"))
BE_BOOT_PAIRS = (("15min", "30min"), ("30min", "60min"), ("60min", "static"), ("60min", "daily"))
DTE_BUCKETS = (("0", 0, 0), ("1-2", 1, 2), ("3-6", 3, 6), ("7-13", 7, 13), ("14+", 14, 10_000))


def r6(x):
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return float(f"{x:.6g}")


def load(source: str, root: Path = OUT, allow_holdout: bool = False):
    paths = pq.read_table(root / source / "paths.parquet").to_pylist()
    res = pq.read_table(root / source / "results.parquet")
    assert_development([p["entry_date"] for p in paths] + [p["exit_date"] for p in paths if p.get("exit_date")],
                       allow_holdout=allow_holdout)
    return paths, res


def result_index(res) -> dict:
    """(entry_id, horizon, exit_rule, strategy, scenario) -> row index; plus column arrays."""
    cols = {c: res.column(c).to_numpy(zero_copy_only=False) for c in res.column_names}
    keys = list(zip(cols["entry_id"], cols["horizon"], cols["exit_rule"], cols["strategy"], cols["scenario"]))
    return {k: i for i, k in enumerate(keys)}, cols


# ----------------------------------------------------------------------------- metrics
def describe(x: np.ndarray) -> dict:
    n = x.size
    out = {"n": n, "mean": r6(x.mean()), "median": r6(np.median(x)), "sd": r6(x.std(ddof=1)) if n > 1 else None,
           "rmse": r6(math.sqrt(np.mean(x * x))), "mae": r6(np.mean(np.abs(x))),
           "p5": r6(np.percentile(x, 5)), "p95": r6(np.percentile(x, 95))}
    if n >= ES_MIN_N:
        k = max(1, int(math.floor(0.05 * n)))
        out["es5"] = r6(np.sort(x)[:k].mean())
    return out


CRITERIA = ("rmse", "sd", "mean")


def loss_coefficients(g_a, a_a, g_b, a_b, criterion: str) -> tuple[float, float, float]:
    """f(c) = loss_a(c) - loss_b(c) = A c^2 + B c + C for one-way hedge cost c (bp).

    Each path's discounted P&L is exactly linear in c: ``x(c) = g - c a`` with ``a`` the
    discounted, financed cost exposure per bp (``1e-4 turnover_fv x discount``: interest on costs
    paid before the exit is included).  Loss = mean square (``rmse``; MSE and RMSE cross at the
    same c because sqrt is monotone), variance (``sd``, likewise) or minus the mean (``mean``;
    higher mean is better).  f < 0: strategy a is better at cost c.
    """
    if criterion == "rmse":
        return (float(np.mean(a_a ** 2) - np.mean(a_b ** 2)),
                float(-2 * (np.mean(g_a * a_a) - np.mean(g_b * a_b))),
                float(np.mean(g_a ** 2) - np.mean(g_b ** 2)))
    if criterion == "sd":
        cov = lambda x, y: float(np.mean((x - x.mean()) * (y - y.mean())))
        return (cov(a_a, a_a) - cov(a_b, a_b), -2 * (cov(g_a, a_a) - cov(g_b, a_b)),
                cov(g_a, g_a) - cov(g_b, g_b))
    if criterion == "mean":
        return 0.0, float(np.mean(a_a) - np.mean(a_b)), float(np.mean(g_b) - np.mean(g_a))
    raise ValueError(criterion)


def quadratic_crossings(A: float, B: float, C: float, rel_tol: float = 1e-12) -> dict:
    """Sign structure of f(c) = A c^2 + B c + C on c >= 0 (exact roots; no forced crossing).

    Returns the non-negative roots where f changes sign, the intervals between them with the
    better strategy on each (``a`` if f < 0, ``b`` if f > 0, ``tie`` if f == 0 identically), and
    ``break_even_bp``: the smallest cost at which a stops being better (None if a is not better
    just above zero or is better at every cost).
    """
    scale = max(abs(A), abs(B), abs(C), 1e-300)
    if abs(A) <= rel_tol * scale:
        A = 0.0
    if A == 0.0 and abs(B) <= rel_tol * scale:
        B = 0.0
    if A == 0.0 and B == 0.0:
        kind, roots = ("degenerate_identical" if C == 0 else "constant"), []
    elif A == 0.0:
        kind, roots = "linear", [-C / B]
    else:
        disc = B * B - 4 * A * C
        if disc < 0:
            kind, roots = "quadratic_no_real_root", []
        else:
            q = -0.5 * (B + math.copysign(math.sqrt(disc), B if B != 0 else 1.0))
            roots = sorted({q / A, C / q} if q != 0 else {0.0})
            kind = "quadratic"
    f = lambda c: (A * c + B) * c + C
    pos = sorted(r for r in roots if r > 0 and math.isfinite(r))
    edges = [0.0] + pos + [math.inf]
    intervals, crossings = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mid = (lo + hi) / 2 if math.isfinite(hi) else (lo + 1.0) * 2
        v = f(mid)
        better = "tie" if v == 0 else ("a" if v < 0 else "b")
        if intervals and intervals[-1]["better"] == better:
            intervals[-1]["to_bp"] = hi            # touching (double) root: no crossing
        else:
            if intervals:
                crossings.append(lo)
            intervals.append({"from_bp": lo, "to_bp": hi, "better": better})
    first = intervals[0]["better"]
    be = crossings[0] if first == "a" and crossings else None
    note = ("a better at every cost >= 0" if first == "a" and not crossings else
            "a not better at zero cost" if first != "a" else "a better below break_even_bp")
    return {"A": A, "B": B, "C": C, "kind": kind, "f0": C, "crossings_bp": crossings,
            "intervals": [{k: (r6(v) if isinstance(v, float) and math.isfinite(v) else v)
                           for k, v in iv.items()} for iv in intervals],
            "break_even_bp": be, "note": note}


def cost_crossings(g_a, a_a, g_b, a_b, criterion: str) -> dict:
    out = quadratic_crossings(*loss_coefficients(g_a, a_a, g_b, a_b, criterion))
    out["break_even_bp"] = r6(out["break_even_bp"])
    out["crossings_bp"] = [r6(c) for c in out["crossings_bp"]]
    for k in ("A", "B", "C", "f0"):
        out[k] = r6(out[k])
    # strict JSON: an unbounded interval end is null + flag (jsonio.CONVENTIONS), never Infinity
    out["intervals"] = [{"from_bp": iv["from_bp"],
                         "to_bp": iv["to_bp"] if math.isfinite(iv["to_bp"]) else None,
                         "to_unbounded": not math.isfinite(iv["to_bp"]), "better": iv["better"]}
                        for iv in out["intervals"]]
    return out


def grid_crossings(g_a, a_a, g_b, a_b, criterion: str, grid) -> list[float]:
    """Direct recomputation (no coefficients): sign changes of loss_a - loss_b on a cost grid."""
    grid = np.asarray(grid, float)
    xa = g_a[None, :] - grid[:, None] * a_a[None, :]
    xb = g_b[None, :] - grid[:, None] * a_b[None, :]
    if criterion == "rmse":
        d = np.sqrt(np.mean(xa * xa, 1)) - np.sqrt(np.mean(xb * xb, 1))
    elif criterion == "sd":
        d = np.std(xa, 1) - np.std(xb, 1)
    else:
        d = xb.mean(1) - xa.mean(1)
    s = np.sign(d)
    nz = np.flatnonzero(s != 0)
    return [float(grid[j]) for i, j in zip(nz[:-1], nz[1:]) if s[i] != s[j]]


def break_even(g_a, n_a, g_b, n_b, criterion: str) -> dict:
    """Smallest cost (bp) at which the finer strategy a stops beating the coarser b (exact roots)."""
    res = cost_crossings(g_a, n_a, g_b, n_b, criterion)
    if res["intervals"][0]["better"] != "a":
        res["note"] = "finer frequency not better at zero cost"
    elif res["break_even_bp"] is None:
        res["note"] = "finer frequency better at every cost"
    return res


def bootstrap_break_even(W, g_a, a_a, g_b, a_b, criterion: str) -> dict:
    """Replicate break-even costs of a vs b on [0, inf]: 0 = a not better at zero cost,
    inf = a better at every cost; percentile interval over all replicates."""
    s0 = W.sum(1)
    m = lambda x: (W @ x) / s0
    if criterion == "rmse":
        A = m(a_a ** 2) - m(a_b ** 2)
        B = -2 * (m(g_a * a_a) - m(g_b * a_b))
        C = m(g_a ** 2) - m(g_b ** 2)
    elif criterion == "sd":
        cv = lambda x, y: m(x * y) - m(x) * m(y)
        A = cv(a_a, a_a) - cv(a_b, a_b)
        B = -2 * (cv(g_a, a_a) - cv(g_b, a_b))
        C = cv(g_a, g_a) - cv(g_b, g_b)
    else:
        A = np.zeros_like(s0)
        B = m(a_a) - m(a_b)
        C = m(g_b) - m(g_a)
    be = np.empty(s0.size)
    kinds = Counter()
    for i in range(s0.size):
        r = quadratic_crossings(float(A[i]), float(B[i]), float(C[i]))
        if r["intervals"][0]["better"] != "a":
            be[i] = 0.0
            kinds["not_better_at_zero"] += 1
        elif r["break_even_bp"] is None:
            be[i] = math.inf
            kinds["better_at_every_cost"] += 1
        else:
            be[i] = r["break_even_bp"]
            kinds["two_crossings" if len(r["crossings_bp"]) > 1 else "one_crossing"] += 1
    fin = be[np.isfinite(be) & (be > 0)]
    pct = lambda q: float(np.percentile(be, q))
    lo, hi = pct(2.5), pct(97.5)
    med = pct(50)
    return {"reps": int(s0.size), "ci95": [r6(lo) if math.isfinite(lo) else None,
                                           r6(hi) if math.isfinite(hi) else None],
            "ci95_upper_unbounded": not math.isfinite(hi),
            "median": r6(med) if math.isfinite(med) else None, "median_unbounded": not math.isfinite(med),
            "share_not_better_at_zero": r6(kinds["not_better_at_zero"] / s0.size),
            "share_better_at_every_cost": r6(kinds["better_at_every_cost"] / s0.size),
            "share_two_crossings": r6(kinds["two_crossings"] / s0.size),
            "iqr_finite": [r6(np.percentile(fin, 25)), r6(np.percentile(fin, 75))] if fin.size else None,
            "poorly_identified": bool(lo == 0.0 or not math.isfinite(hi) or
                                      (math.isfinite(hi) and lo > 0 and hi / lo > 3))}


# ----------------------------------------------------------------------------- bootstrap
def bootstrap_weights(dates: np.ndarray, block: int, reps: int = REPS, seed: int = SEED):
    """Replicate weights (reps x paths): moving blocks of consecutive distinct entry dates."""
    uniq, inv = np.unique(dates, return_inverse=True)
    nd = uniq.size
    if nd < 2 * block:
        return None
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(nd / block))
    starts = rng.integers(0, nd - block + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :nd]
    counts = np.zeros((reps, nd))
    np.add.at(counts, (np.repeat(np.arange(reps), idx.shape[1]), idx.ravel()), 1.0)
    return counts[:, inv]


def wstats(W, x):
    s0 = W.sum(axis=1)
    m = (W @ x) / s0
    m2 = (W @ (x * x)) / s0
    return m, np.maximum(m2 - m * m, 0.0) * s0 / (s0 - 1), m2


def ci(v):
    v = v[np.isfinite(v)]
    return [r6(np.percentile(v, 2.5)), r6(np.percentile(v, 97.5))] if v.size else None


def bootstrap_cell(W, gross, turn, costs=COSTS_BP) -> dict:
    out = {"he_gross": {}, "d_sd_gross": {}, "d_rmse_net": {}, "d_cost_per_bp": {}}
    mom = {s: wstats(W, gross[s]) for s in engine.STRATEGIES}
    vu = mom["unhedged"][1]
    for s in HEDGED:
        out["he_gross"][s] = ci(1 - mom[s][1] / vu)
    for a, b in PAIRS:
        out["d_sd_gross"][f"{a}-{b}"] = ci(np.sqrt(mom[a][1]) - np.sqrt(mom[b][1]))
        out["d_cost_per_bp"][f"{a}-{b}"] = ci(1e-4 * ((W @ turn[a]) - (W @ turn[b])) / W.sum(axis=1))
        out["d_rmse_net"][f"{a}-{b}"] = {}
        for bp in costs:
            ra = np.sqrt(wstats(W, gross[a] - bp * 1e-4 * turn[a])[2])
            rb = np.sqrt(wstats(W, gross[b] - bp * 1e-4 * turn[b])[2])
            out["d_rmse_net"][f"{a}-{b}"][str(bp)] = ci(ra - rb)
    return out


# ----------------------------------------------------------------------------- cells
def cell_arrays(rows, idx, cols, horizon, rule, scenario="baseline"):
    gross, turn, extra = {}, {}, {}
    for s in engine.STRATEGIES:
        ii = np.array([idx[(p["entry_id"], horizon, rule, s, scenario)] for p in rows], dtype=np.int64)
        disc = cols["discount"][ii]
        gross[s] = cols["gross"][ii] * disc
        turn[s] = cols["turnover_fv"][ii] * disc
        extra[s] = {f: cols[f][ii] for f in ("n_trades", "scheduled", "missed", "turnover_units",
                                               "turnover_notional", "option", "hedge", "financing", "carry",
                                               *(f"missed_{r}" for r in engine.MISS_REASONS))}
        extra[s]["discount"] = disc
    return gross, turn, extra


def strategy_table(gross, turn, extra, costs=COSTS_BP, base=None) -> dict:
    out = {}
    var_u = {bp: np.var(gross["unhedged"], ddof=1) for bp in costs}
    for s in engine.STRATEGIES:
        e = extra[s]
        row = {"mean_trades": r6(e["n_trades"].mean()), "mean_scheduled": r6(e["scheduled"].mean()),
               "mean_missed": r6(e["missed"].mean()),
               "missed_rate": r6(e["missed"].sum() / e["scheduled"].sum()) if e["scheduled"].sum() else None,
               "missed_by_reason": {r: int(e[f"missed_{r}"].sum()) for r in engine.MISS_REASONS},
               "mean_turnover_units": r6(e["turnover_units"].mean()),
               "mean_turnover_notional": r6(e["turnover_notional"].mean()),
               "decomposition_mean": {c: r6((e[c] * e["discount"]).mean()) for c in ("option", "hedge", "financing", "carry")},
               "by_cost": {}}
        for bp in costs:
            x = gross[s] - bp * 1e-4 * turn[s]
            d = describe(x)
            d["he"] = r6(1 - np.var(x, ddof=1) / var_u[bp]) if x.size > 1 else None
            d["mean_cost"] = r6((bp * 1e-4 * turn[s]).mean())
            row["by_cost"][str(bp)] = d
        out[s] = row
    return out


def cell_stats(rows_all, idx, cols, source, horizon, rule, otype, mny) -> dict:
    sel = [p for p in rows_all if p["horizon"] == horizon and p["exit_rule"] == rule
           and p["option_type"] == otype and p["moneyness"] == mny]
    outcome = Counter(p["outcome"] for p in sel)
    reasons = Counter((p["outcome"], p["reason"]) for p in sel)
    initiated = [p for p in sel if p["outcome"] in ("completed", "broken")]
    comp = [p for p in initiated if p["outcome"] == "completed"]
    brk = [p for p in initiated if p["outcome"] == "broken"]

    def move(ps):
        v = np.array([p["abs_log_move_planned"] for p in ps], float)
        v = v[np.isfinite(v)]
        return {"n": int(v.size), "median": r6(np.median(v)) if v.size else None,
                "p90": r6(np.percentile(v, 90)) if v.size else None}

    out = {"source": source, "horizon": horizon, "exit_rule": rule, "option_type": otype, "moneyness": mny,
           "attrition": {
               "starts": len(sel),
               "no_entry": outcome["no_entry"],
               "eligible": len(sel) - outcome["no_entry"],
               "excluded_holdout_crossing": outcome["excluded_holdout_crossing"],
               "excluded_sample_end": outcome["excluded_sample_end"],
               "eligible_not_initiated": outcome["eligible_not_initiated"],
               "initiated": len(initiated), "completed": len(comp), "broken": len(brk),
               "completion_rate": r6(len(comp) / len(initiated)) if initiated else None,
               "with_missed_rebalance": sum(1 for p in comp if not p["clean"]),
               "clean_matched": sum(1 for p in comp if p["clean"]),
               "truncated_by_expiry": sum(1 for p in comp if p["truncated_by_expiry"]),
               "early_exit": sum(1 for p in comp if p.get("early_exit")),
               "reasons": {f"{a}:{b}": c for (a, b), c in sorted(reasons.items())}},
           "abs_log_move": {"completed": move(comp), "broken": move(brk)},
           "small_sample": len(comp) < SMALL_N}
    if len(comp) < 3:
        return out
    gross, turn, extra = cell_arrays(comp, idx, cols, horizon, rule)
    out["strategies"] = strategy_table(gross, turn, extra)
    out["daily_identical_to_static"] = bool(extra["daily"]["scheduled"].sum() == 0)
    out["break_even"] = {f"{a}-{b}": {c: break_even(gross[a], 1e-4 * turn[a], gross[b], 1e-4 * turn[b], c)
                                      for c in CRITERIA} for a, b in PAIRS}
    out["break_even_grid_check"] = grid_check(gross, turn, out["break_even"])
    S0 = np.array([p["S0"] for p in comp])
    P0 = np.array([p["P0"] for p in comp])
    P1 = np.array([p["P1"] for p in comp])
    norm = {"sd_bp_of_spot_gross": {s: r6(np.std(gross[s] / S0 * 1e4, ddof=1)) for s in engine.STRATEGIES}}
    keep = P0 >= PREMIUM_FLOOR * S0
    norm["premium_normalised_n"] = int(keep.sum())
    if keep.sum() > 2:
        norm["sd_per_premium_gross"] = {s: r6(np.std(gross[s][keep] / P0[keep], ddof=1)) for s in engine.STRATEGIES}
    out["normalised"] = norm
    out["premium"] = {"median_P0": r6(np.median(P0)), "median_S0": r6(np.median(S0)),
                      "median_dte": r6(np.median([p["dte_days"] for p in comp]))}
    disc = extra["unhedged"]["discount"]
    out["option_cost_sensitivity"] = {
        str(c): {s: {str(bp): {"mean": r6(x.mean()), "rmse": r6(math.sqrt(np.mean(x * x))), "sd": r6(x.std(ddof=1))}
                     for bp in (0.0, 2.0) for x in [gross[s] - bp * 1e-4 * turn[s] - c * (P0 + P1 * disc)]}
                 for s in engine.STRATEGIES} for c in OPTION_COSTS}
    clean = np.array([p["clean"] for p in comp])
    if clean.sum() > 2:
        out["clean_sample"] = {"n": int(clean.sum()), **{s: {
            "sd_gross": r6(np.std(gross[s][clean], ddof=1)),
            "rmse_net_2bp": r6(math.sqrt(np.mean((gross[s][clean] - 2e-4 * turn[s][clean]) ** 2)))}
            for s in engine.STRATEGIES}}
    if rule == "baseline":
        out["scenarios"] = {}
        for sc in engine.SCENARIOS[1:]:
            g2, t2, _ = cell_arrays(comp, idx, cols, horizon, rule, sc)
            vu = np.var(g2["unhedged"], ddof=1)
            out["scenarios"][sc] = {s: {"mean_gross": r6(g2[s].mean()), "sd_gross": r6(np.std(g2[s], ddof=1)),
                                        "he_gross": r6(1 - np.var(g2[s], ddof=1) / vu),
                                        "rmse_net_2bp": r6(math.sqrt(np.mean((g2[s] - 2e-4 * t2[s]) ** 2)))}
                                    for s in engine.STRATEGIES}
        dates = np.array([p["entry_date"].toordinal() for p in comp])
        block = max(5, 2 * horizon)
        W = bootstrap_weights(dates, block)
        if W is not None:
            out["bootstrap"] = {"block_days": block, "reps": REPS, "seed": SEED, "n_dates": int(np.unique(dates).size),
                                **bootstrap_cell(W, gross, turn)}
            if mny == "ATM":
                out["bootstrap"]["break_even"] = {
                    f"{a}-{b}": {c: bootstrap_break_even(W, gross[a], 1e-4 * turn[a], gross[b], 1e-4 * turn[b], c)
                                 for c in CRITERIA} for a, b in BE_BOOT_PAIRS}
        out["subgroups"] = subgroups(comp, gross, turn)
        out["survivorship"] = survivorship(initiated, comp, gross)
    return out


GRID_BP = (0.0, 30.0, 0.05)


def grid_check(gross, turn, be: dict) -> dict:
    """Dense-grid validation: every analytic sign change in (0, 30) bp has a grid sign change within
    one grid step, and vice versa (direct recomputation of RMSE / SD / mean on the grid)."""
    lo, hi, step = GRID_BP
    grid = np.arange(lo, hi + step / 2, step)
    n, worst, ok = 0, 0.0, True
    for pair, by in be.items():
        a, b = pair.split("-")
        for c, res in by.items():
            ana = [x for x in res["crossings_bp"] if x is not None and x < hi - step]
            num = [x for x in grid_crossings(gross[a], 1e-4 * turn[a], gross[b], 1e-4 * turn[b], c, grid)
                   if x < hi - step]
            n += 1
            if len(ana) != len(num):
                ok = False
                continue
            for x, y in zip(ana, num):
                worst = max(worst, abs(x - y))
                ok &= abs(x - y) <= step + 1e-9
    return {"grid_bp": list(GRID_BP), "comparisons": n, "all_match": bool(ok), "max_abs_dev_bp": r6(worst)}


def _sub(mask, gross, turn):
    n = int(mask.sum())
    d = {"n": n, "small_sample": n < SMALL_N}
    if n < 3:
        return d
    vu = np.var(gross["unhedged"][mask], ddof=1)
    for s in engine.STRATEGIES:
        x = gross[s][mask]
        xn = x - 2e-4 * turn[s][mask]
        d[s] = {"sd_gross": r6(np.std(x, ddof=1)), "he_gross": r6(1 - np.var(x, ddof=1) / vu),
                "mean_gross": r6(x.mean()), "rmse_net_2bp": r6(math.sqrt(np.mean(xn * xn)))}
    return d


def subgroups(comp, gross, turn) -> dict:
    reg = np.array([p.get("regime") or "unclassified" for p in comp])
    dte = np.array([p["dte_days"] for p in comp])
    out = {"regime": {r: _sub(reg == r, gross, turn) for r in ("low", "mid", "high", "unclassified")},
           "dte": {name: _sub((dte >= lo) & (dte <= hi), gross, turn) for name, lo, hi in DTE_BUCKETS},
           "rank": {str(r): _sub(np.array([p["rank"] == r for p in comp]), gross, turn) for r in engine.RANKS}}
    out["expiry_day_entry"] = _sub(dte == 0, gross, turn)
    out["non_expiry_entry"] = _sub(dte > 0, gross, turn)
    return out


def survivorship(initiated, comp, gross) -> dict:
    mv_all = np.array([p["abs_log_move_planned"] for p in initiated], float)
    ok = np.isfinite(mv_all)
    if ok.sum() < 30:
        return {"note": "too few initiated paths with a planned-exit spot"}
    edges = np.percentile(mv_all[ok], [100 / 3, 200 / 3])
    terc = lambda v: 0 if v <= edges[0] else (1 if v <= edges[1] else 2)
    rates, out = [], {"move_tercile_edges": [r6(e) for e in edges], "terciles": []}
    mv_c = np.array([p["abs_log_move_planned"] for p in comp], float)
    tc = np.array([terc(v) if np.isfinite(v) else -1 for v in mv_c])
    for t in range(3):
        n_init = int(sum(1 for v in mv_all[ok] if terc(v) == t))
        n_comp = int((tc == t).sum())
        rate = n_comp / n_init if n_init else float("nan")
        rates.append(rate)
        m = tc == t
        row = {"tercile": t, "initiated": n_init, "completed": n_comp, "completion_rate": r6(rate)}
        if m.sum() > 2:
            vu = np.var(gross["unhedged"][m], ddof=1)
            row["he_gross"] = {s: r6(1 - np.var(gross[s][m], ddof=1) / vu) for s in HEDGED}
            row["sd_gross"] = {s: r6(np.std(gross[s][m], ddof=1)) for s in engine.STRATEGIES}
        out["terciles"].append(row)
    w = np.array([1.0 / rates[t] if t >= 0 and rates[t] > 0 else 0.0 for t in tc])
    if w.sum() > 0:
        def wvar(x):
            m = np.sum(w * x) / w.sum()
            return np.sum(w * (x - m) ** 2) / w.sum()
        vu = wvar(gross["unhedged"])
        out["reweighted"] = {s: {"sd_gross": r6(math.sqrt(wvar(gross[s]))),
                                 "he_gross": r6(1 - wvar(gross[s]) / vu)} for s in engine.STRATEGIES}
        out["unweighted_he_gross"] = {s: r6(1 - np.var(gross[s]) / np.var(gross["unhedged"])) for s in HEDGED}
    return out


def run(root: Path = OUT, sources=("rahul", "senthil"), *, allow_holdout: bool = False,
        multiplicity: bool = True) -> dict:
    t0 = time.perf_counter()
    out = {"generated_by": "python -m hedging.stats", "config": config(), "costs_bp": COSTS_BP,
           "cost_units": "basis points, one way, of the index hedge's traded notional |dh| S on every "
                         "hedge trade (initial hedge, rebalances, final unwind); financed to the exit",
           "option_costs_per_side": OPTION_COSTS, "holdout_start": HOLDOUT_START.isoformat(),
           "holdout_evaluated": False, "json_conventions": CONVENTIONS, "sources": {}}
    inf_cells = {}
    for source in sources:
        paths, res = load(source, root, allow_holdout)
        idx, cols = result_index(res)
        run_meta = json.loads((root / source / "run.json").read_text())
        cells = []
        for h in engine.HORIZONS:
            for rule in ("baseline", "E2"):
                for otype in ("CE", "PE"):
                    for mny in engine.MONEYNESS:
                        cells.append(cell_stats(paths, idx, cols, source, h, rule, otype, mny))
        dev_dates = sorted({p["entry_date"] for p in paths})
        out["sources"][source] = {"run": run_meta, "cells": cells, "entry_dates": [dev_dates[0].isoformat(),
                                  dev_dates[-1].isoformat()], "n_entry_dates": len(dev_dates),
                                  "max_exit_date": max(p["exit_date"] for p in paths if p.get("exit_date")).isoformat()}
        if multiplicity:
            inf_cells[source] = inference.cells_for(paths, idx, cols, source, sys.modules[__name__])
    if multiplicity:
        out["multiplicity"] = inference.analyse(inf_cells)
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=OUT)
    ap.add_argument("--out", type=Path, default=REPORT_JSON)
    a = ap.parse_args(argv)
    res = run(a.root)
    write_json(a.out, res)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB) in {res['seconds']} s")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
