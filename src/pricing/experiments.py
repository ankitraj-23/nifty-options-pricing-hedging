"""Numerical validation experiments for the pricing models.

Usage::

    PYTHONPATH=src python -m pricing.experiments            # everything (~5-10 min)
    PYTHONPATH=src python -m pricing.experiments --skip-dataset --replications 50

Writes ``reports/pricing_model_validation.json``; :mod:`pricing.report` turns it
into figures and the markdown report.  Every number in the report comes from
this file's executed output.

Synthetic setting (labelled; NOT historical estimates)
------------------------------------------------------
``S = 24,000`` index points (NIFTY scale), ``r = 6.5%``, ``q = 1.2%``
(continuous, annual).  These are round illustrative values chosen to be of the
right order for NIFTY; no historical rate, dividend yield or volatility is
estimated or implied here.

Black-Scholes is the analytical reference *under the shared model
assumptions*: agreement of the tree or Monte Carlo with it measures numerical
approximation error only, not how well any model prices real markets.

Benchmark grid (Part 8): K/S {0.90, 0.95, 1.00, 1.05, 1.10} x {1, 7, 14, 30, 90}
calendar days x sigma {10, 15, 20, 30, 40}% x {call, put} = 250 contracts.
Convergence subset (expensive replications): K/S all five x {7, 30, 90} days x
sigma 15% x {call, put} = 30 contracts.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import platform
import subprocess
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from .binomial import crr_price
from .black_scholes import price
from .conventions import DAYS_PER_YEAR, NIFTY_TICK, SECONDS_PER_YEAR
from .greeks import GREEK_NAMES, greeks, theta_per_calendar_day
from .monte_carlo import METHODS, mc_price
from .validation import (
    DEFAULT_BUMPS,
    finite_difference_greeks,
    parity_residual,
    quadrature_price,
    within_bounds,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "pricing_model_validation.json"

SYNTHETIC = {"S": 24_000.0, "r": 0.065, "q": 0.012,
             "label": "synthetic illustrative inputs; not historical estimates"}
MONEYNESS = [0.90, 0.95, 1.00, 1.05, 1.10]
DAYS = [1, 7, 14, 30, 90]
SIGMAS = [0.10, 0.15, 0.20, 0.30, 0.40]
TYPES = ["call", "put"]
SUBSET_DAYS = [7, 30, 90]
SUBSET_SIGMA = 0.15
BINOMIAL_STEPS = [10, 25, 50, 100, 200, 500, 1000, 2000]
MC_SIZES = [1_000, 10_000, 100_000, 1_000_000]
BASE_SEED = 20_261_216

# Relative errors are reported only where |Greek| reaches these floors (internal
# units); below them the Greek is numerically zero for a NIFTY-scale contract and
# a relative error is meaningless.  Absolute errors are reported for every case.
GREEK_FLOORS = {"delta": 1e-6, "gamma": 1e-9, "vega": 1e-4, "theta": 1e-3, "rho": 1e-4}
ILLUSTRATIVE_DATASET_INPUTS = {
    "sigma": 0.15, "r": 0.065, "q": 0.012,
    "label": "illustrative constants for an engine-compatibility check; not estimates, "
             "not calibrated, not used to judge market pricing accuracy"}


def _q(values, qs=(0.5, 0.9, 0.99, 1.0)) -> dict:
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return {}
    return {f"p{int(round(100 * x)):02d}": float(np.quantile(a, x)) for x in qs}


def grid_contracts() -> list[dict]:
    S = SYNTHETIC["S"]
    return [{"S": S, "K": m * S, "moneyness": m, "days": d, "T": d / DAYS_PER_YEAR,
             "r": SYNTHETIC["r"], "q": SYNTHETIC["q"], "sigma": s, "type": k}
            for m, d, s, k in itertools.product(MONEYNESS, DAYS, SIGMAS, TYPES)]


def subset_contracts() -> list[dict]:
    return [c for c in grid_contracts() if c["days"] in SUBSET_DAYS and c["sigma"] == SUBSET_SIGMA]


def _args(c: dict) -> tuple:
    return (c["S"], c["K"], c["T"], c["r"], c["q"], c["sigma"], c["type"])


def _label(c: dict) -> str:
    return f"{c['type']} K/S={c['moneyness']:.2f} {c['days']}d sigma={c['sigma']:.2f}"


def _timed(fn, repeats: int = 3) -> tuple[object, float]:
    best, out = math.inf, None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


# ------------------------------------------------------------------ benchmarks

def _published_tolerance(decimals: int) -> float:
    """Half a unit in the last published decimal (+ float slack): the rounding bound."""
    return 0.5 * 10.0 ** -decimals + 1e-12


def benchmarks() -> dict:
    """Implementation versus traceable published values (QuantLib/Haug) and quadrature."""
    from . import references as ref

    tol = _published_tolerance(ref.PUBLISHED_DECIMALS)
    rows = []
    for line, kind, K, S, q, r, T, sigma, value in ref.HAUG_VALUES:
        got = price(S, K, T, r, q, sigma, kind)
        quad = quadrature_price(S, K, T, r, q, sigma, kind)
        rows.append({"source_line": line, "quantity": "price", "type": kind, "S": S, "K": K, "q": q,
                     "r": r, "T": T, "sigma": sigma, "published": value, "computed": got,
                     "quadrature": quad, "abs_diff": abs(got - value),
                     "within_half_unit": abs(got - value) <= tol,
                     "within_quantlib_tolerance_1e-4": abs(got - value) <= 1e-4})
    for line, what, kind, K, S, q, r, T, sigma, value in ref.HAUG_GREEKS:
        g = greeks(S, K, T, r, q, sigma, kind)
        if what == "elasticity":
            got = g["delta"] * S / g["price"]
        elif what == "theta_per_day":
            got = theta_per_calendar_day(g["theta"])
        elif what == "dividend_rho":  # not an implemented Greek: dV/dq of our price, central FD
            h = 1e-6
            got = (price(S, K, T, r, q + h, sigma, kind) - price(S, K, T, r, q - h, sigma, kind)) / (2 * h)
        else:
            got = g[what]
        rows.append({"source_line": line, "quantity": what, "type": kind, "S": S, "K": K, "q": q,
                     "r": r, "T": T, "sigma": sigma, "published": value, "computed": got,
                     "abs_diff": float(abs(got - value)), "within_half_unit": bool(abs(got - value) <= tol),
                     "within_quantlib_tolerance_1e-4": bool(abs(got - value) <= 1e-4),
                     "derived": what in ("elasticity", "theta_per_day", "dividend_rho")})
    # Rows outside the rounding bound: is the published value or the implementation off?
    exceptions = []
    for row in rows:
        if not row["within_half_unit"]:
            ref_value = row.get("quadrature")
            correctly_rounded = round(ref_value, ref.PUBLISHED_DECIMALS) if ref_value is not None else None
            exceptions.append({**row, "quadrature_correctly_rounded": correctly_rounded,
                               "implementation_matches_quadrature":
                                   ref_value is not None and abs(row["computed"] - ref_value) < 1e-10})
    task = []
    for kind, K, S, q, r, T, sigma, value in ref.TASK_BENCHMARK:
        got = price(S, K, T, r, q, sigma, kind)
        task.append({"type": kind, "S": S, "K": K, "q": q, "r": r, "T": T, "sigma": sigma,
                     "expected": value, "computed": got, "abs_diff": abs(got - value),
                     "quadrature": quadrature_price(S, K, T, r, q, sigma, kind)})
    v = ref.VEGA_FULL_PRECISION
    vega_got = greeks(v["S"], v["K"], v["T"], v["r"], v["q"], v["sigma"], v["type"], ("vega",))["vega"]
    # The earlier, unsupported recollection of this example (kept to explain the discrepancy).
    recalled = greeks(55.0, 60.0, 0.75, 0.105, 0.105 - 0.0695, 0.30, "call", ("vega",))["vega"]
    quad = []
    for c in grid_contracts():
        bs = price(*_args(c))
        quad.append((abs(bs - quadrature_price(*_args(c))), bs))
    errs = np.array([e for e, _ in quad])
    prices = np.array([b for _, b in quad])
    big = prices >= NIFTY_TICK
    return {
        "source": ref.QUANTLIB_SOURCE, "tolerance_half_unit": tol, "published": rows,
        "published_summary": {
            "values": sum(1 for r_ in rows if r_["quantity"] == "price"),
            "greeks": sum(1 for r_ in rows if r_["quantity"] != "price"),
            "within_half_unit": int(sum(bool(r_["within_half_unit"]) for r_ in rows)),
            "within_quantlib_tolerance_1e-4": int(sum(bool(r_["within_quantlib_tolerance_1e-4"])
                                                      for r_ in rows)),
            "max_abs_diff": max(r_["abs_diff"] for r_ in rows)},
        "exceptions": exceptions, "task_benchmark": task,
        "vega_investigation": {
            "quantlib_line": 420, "inputs": {k: v[k] for k in ("S", "K", "q", "r", "T", "sigma")},
            "full_precision_reference": v["vega"], "computed": vega_got,
            "abs_diff_full_precision": abs(vega_got - v["vega"]), "published_rounded": 18.9358,
            "recalled_inputs": {"S": 55.0, "K": 60.0, "r": 0.105, "q": 0.0355, "T": 0.75,
                                "sigma": 0.30, "note": "cost of carry b = 0.0695 => q = r - b"},
            "computed_with_recalled_inputs": recalled},
        "quadrature_grid": {
            "contracts": len(quad), "max_abs_diff_points": float(errs.max()),
            "median_abs_diff_points": float(np.median(errs)),
            "max_rel_diff_price_ge_tick": float((errs[big] / prices[big]).max()),
            "contracts_price_ge_tick": int(big.sum())},
    }


def relations() -> dict:
    """No-arbitrage relations and the BSM PDE on the benchmark grid (vectorised)."""
    g = grid_contracts()
    S, K, T, r, q, sig = (np.array([c[k] for c in g]) for k in ("S", "K", "T", "r", "q", "sigma"))
    kinds = np.array([c["type"] for c in g])
    call = price(S, K, T, r, q, sig, "call")
    put = price(S, K, T, r, q, sig, "put")
    v = greeks(S, K, T, r, q, sig, kinds)
    pde = v["theta"] + (r - q) * S * v["delta"] + 0.5 * sig**2 * S**2 * v["gamma"] - r * v["price"]
    return {
        "contracts": len(g),
        "parity_max_abs_residual_points": float(np.abs(parity_residual(call, put, S, K, T, r, q)).max()),
        "bound_violations_call": int((~within_bounds(call, S, K, T, r, q, "call")).sum()),
        "bound_violations_put": int((~within_bounds(put, S, K, T, r, q, "put")).sum()),
        "symmetry_max_abs_diff_points": float(np.abs(call - price(K, S, T, q, r, sig, "put")).max()),
        "pde_max_abs_residual_points_per_year": float(np.abs(pde).max()),
        "min_price": float(min(call.min(), put.min())),
    }


# ------------------------------------------------------------------ Greeks

def fd_cases() -> list[tuple]:
    return list(itertools.product(
        [0.8, 0.95, 1.0, 1.05, 1.2], [1 / 365, 7 / 365, 30 / 365, 1.0, 2.0], [0.05, 0.2, 0.6],
        [(0.0, 0.0), (0.065, 0.012), (0.10, 0.05), (-0.01, 0.02)], ["call", "put"]))


def greek_validation() -> dict:
    S = SYNTHETIC["S"]
    cases = fd_cases()
    analytic = [greeks(S, m * S, T, r, q, s, k) for m, T, s, (r, q), k in cases]
    summary = {}
    for g in GREEK_NAMES:
        abs_err, rel_err, worst = [], [], None
        for (m, T, s, (r, q), k), a in zip(cases, analytic):
            fd = finite_difference_greeks(S, m * S, T, r, q, s, k)[g]
            e = abs(a[g] - fd)
            abs_err.append(e)
            if abs(a[g]) >= GREEK_FLOORS[g]:
                rel = e / abs(a[g])
                rel_err.append(rel)
                if worst is None or rel > worst["rel_err"]:
                    worst = {"K_over_S": m, "T_years": T, "sigma": s, "r": r, "q": q, "type": k,
                             "analytic": a[g], "finite_difference": fd, "rel_err": rel,
                             "option_price": a["price"]}
        summary[g] = {"cases": len(cases), "cases_above_floor": len(rel_err),
                      "floor": GREEK_FLOORS[g], "bump_b": DEFAULT_BUMPS[g],
                      "abs_err": _q(abs_err), "rel_err": _q(rel_err), "worst_relative": worst}

    # Perturbation-size study: median and 95th-percentile relative error vs b.
    bumps = [float(b) for b in np.logspace(-1, -8, 15)]
    study = {g: {"median": [], "p95": [], "max": []} for g in GREEK_NAMES}
    for b in bumps:
        rel = {g: [] for g in GREEK_NAMES}
        for (m, T, s, (r, q), k), a in zip(cases, analytic):
            fd = finite_difference_greeks(S, m * S, T, r, q, s, k, {g: b for g in GREEK_NAMES})
            for g in GREEK_NAMES:
                if abs(a[g]) >= GREEK_FLOORS[g]:
                    rel[g].append(abs(a[g] - fd[g]) / abs(a[g]))
        for g in GREEK_NAMES:
            study[g]["median"].append(float(np.median(rel[g])))
            study[g]["p95"].append(float(np.quantile(rel[g], 0.95)))
            study[g]["max"].append(float(np.max(rel[g])))
    best = {g: bumps[int(np.argmin(study[g]["median"]))] for g in GREEK_NAMES}

    # PDE residual over the FD cases (an identity linking four outputs).
    pde = []
    for (m, T, s, (r, q), k), a in zip(cases, analytic):
        res = a["theta"] + (r - q) * S * a["delta"] + 0.5 * s * s * S * S * a["gamma"] - r * a["price"]
        pde.append(abs(res))

    # Theta per calendar day versus the realised one-day change of an ATM call.
    theta_day = []
    for days in (1, 2, 7, 30, 90):
        T = days / DAYS_PER_YEAR
        args = (S, S, T, SYNTHETIC["r"], SYNTHETIC["q"], 0.15, "call")
        th = theta_per_calendar_day(greeks(*args, ("theta",))["theta"])
        later = price(S, S, (days - 1) / DAYS_PER_YEAR, SYNTHETIC["r"], SYNTHETIC["q"], 0.15, "call")
        theta_day.append({"days": days, "theta_per_day": float(th),
                          "one_day_change": float(later - price(*args))})
    return {"cases": len(cases), "S": S, "summary": summary,
            "perturbation_study": {"b": bumps, "relative_error": study, "best_median_b": best},
            "pde_max_abs_residual": float(max(pde)), "theta_day_vs_one_day_change": theta_day}


# ------------------------------------------------------------------ binomial

def binomial_study() -> dict:
    subset = subset_contracts()
    per_contract = []
    for c in subset:
        bs = price(*_args(c))
        rows = []
        for n in BINOMIAL_STEPS:
            for steps in (n, n + 1):
                v, secs = _timed(lambda: crr_price(*_args(c), steps), repeats=3 if steps <= 500 else 1)
                rows.append({"steps": steps, "price": v, "error": v - bs, "runtime_s": secs})
        per_contract.append({"contract": _label(c), "moneyness": c["moneyness"], "days": c["days"],
                             "type": c["type"], "bs": bs, "rows": rows})

    by_steps = {}
    for n in BINOMIAL_STEPS:
        for steps in (n, n + 1):
            errs = np.array([abs(r["error"]) for pc in per_contract for r in pc["rows"]
                             if r["steps"] == steps])
            times = [r["runtime_s"] for pc in per_contract for r in pc["rows"] if r["steps"] == steps]
            by_steps[steps] = {"max_abs_err": float(errs.max()), "median_abs_err": float(np.median(errs)),
                               "rmse": float(np.sqrt(np.mean(errs**2))),
                               "max_n_times_abs_err": float((steps * errs).max()),
                               "median_runtime_s": float(np.median(times))}
    # Non-monotone convergence: how often |error| grows when N grows along the step list.
    increases = total = 0
    for pc in per_contract:
        e = [abs(r["error"]) for r in pc["rows"] if r["steps"] in BINOMIAL_STEPS]
        increases += sum(b > a for a, b in zip(e, e[1:]))
        total += len(e) - 1
    # Odd/even: error signs of consecutive N in a dense sweep for three 30-day calls.
    dense = []
    for m in (0.95, 1.00, 1.05):
        c = next(x for x in subset if x["moneyness"] == m and x["days"] == 30 and x["type"] == "call")
        bs = price(*_args(c))
        steps = list(range(10, 401))
        errs = [crr_price(*_args(c), n) - bs for n in steps]
        flips = sum(np.sign(a) != np.sign(b) for a, b in zip(errs, errs[1:]))
        dense.append({"contract": _label(c), "moneyness": m, "steps": steps, "error": errs,
                      "sign_changes": int(flips), "pairs": len(errs) - 1})
    # Full 250-contract grid at three tree sizes.
    grid = []
    for steps in (100, 500, 2000):
        errs, labels = [], []
        for c in grid_contracts():
            errs.append(crr_price(*_args(c), steps) - price(*_args(c)))
            labels.append(c)
        a = np.abs(errs)
        by_days = {d: float(np.sqrt(np.mean([e**2 for e, c in zip(a, labels) if c["days"] == d])))
                   for d in DAYS}
        by_m = {m: float(np.sqrt(np.mean([e**2 for e, c in zip(a, labels) if c["moneyness"] == m])))
                for m in MONEYNESS}
        worst = labels[int(np.argmax(a))]
        grid.append({"steps": steps, "rmse": float(np.sqrt(np.mean(a**2))), "max_abs_err": float(a.max()),
                     "max_abs_err_ticks": float(a.max() / NIFTY_TICK), "worst_contract": _label(worst),
                     "rmse_by_days": by_days, "rmse_by_moneyness": by_m})
    return {"subset_contracts": len(subset), "per_contract": per_contract, "by_steps": by_steps,
            "abs_error_increases_along_step_list": {"increases": increases, "comparisons": total},
            "dense_sweep": dense, "grid": grid}


# ------------------------------------------------------------------ Monte Carlo

def _mc_task(task: tuple) -> dict:
    c, method, seeds = task
    bs = price(*_args(c))
    out = {}
    for n, size_seeds in zip(MC_SIZES, seeds):
        res = [mc_price(*_args(c), n, method=method, seed=int(s)) for s in size_seeds]
        est = np.array([x.price for x in res])
        se = np.array([x.std_error for x in res])
        err = est - bs
        # Degenerate run: no path in the money, or (control variate) every path in the
        # money, so the payoff is constant / exactly linear in the control on the sample.
        degenerate = np.array([x.n_in_the_money == 0 or (method == "control_variate"
                                                         and x.n_in_the_money == x.n_samples)
                               for x in res])
        covered = np.array([x.ci_low <= bs <= x.ci_high for x in res])
        out[n] = {"bias": float(err.mean()), "rmse": float(np.sqrt(np.mean(err**2))),
                  "estimate_sd": float(est.std(ddof=1)), "mean_se": float(se.mean()),
                  "coverage": float(covered.mean()),
                  "degenerate_runs": int(degenerate.sum()),
                  "covered_nondegenerate": int((covered & ~degenerate).sum()),
                  "zero_se_runs": int(np.sum(se == 0)),
                  "all_paths_itm_runs": int(sum(x.n_in_the_money == x.n_samples for x in res)),
                  "all_paths_otm_runs": int(sum(x.n_in_the_money == 0 for x in res)),
                  "mean_itm_fraction": float(np.mean([x.n_in_the_money / x.n_samples for x in res])),
                  "mean_runtime_s": float(np.mean([x.runtime_s for x in res]))}
    return {"contract": _label(c), "moneyness": c["moneyness"], "days": c["days"], "type": c["type"],
            "method": method, "bs": bs, "by_n": out}


def mc_study(replications: int, workers: int) -> dict:
    subset = subset_contracts()
    tasks = []
    for i, c in enumerate(subset):
        # Common random numbers: the same seeds for the three methods of a contract.
        seeds = [np.random.SeedSequence([BASE_SEED, i, j]).generate_state(replications)
                 for j in range(len(MC_SIZES))]
        tasks += [(c, m, seeds) for m in METHODS]
    # Serial timing for efficiency comparisons, taken before the worker pool exists:
    # methods and sizes interleaved, best of 7 rounds, so drift in machine load or
    # clock frequency hits every method alike.
    c_atm = next(c for c in subset if c["moneyness"] == 1.0 and c["days"] == 30 and c["type"] == "call")
    timing = {m: {n: math.inf for n in MC_SIZES} for m in METHODS}
    for _ in range(7):
        for n in MC_SIZES:
            for m in METHODS:
                _, secs = _timed(lambda: mc_price(*_args(c_atm), n, method=m, seed=1), repeats=1)
                timing[m][n] = min(timing[m][n], secs)

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_mc_task, tasks))
    wall = time.perf_counter() - t0


    def pick(m, method):
        return [r for r in results if r["method"] == method and r["moneyness"] == m]

    pooled = {}
    for method in METHODS:
        pooled[method] = {}
        for n in MC_SIZES:
            rs = [r["by_n"][n] for r in results if r["method"] == method]
            near = [r["by_n"][n] for r in results if r["method"] == method and 0.95 <= r["moneyness"] <= 1.05]
            nondeg = sum(replications - x["degenerate_runs"] for x in rs)
            pooled[method][n] = {
                "coverage_all": float(np.mean([x["coverage"] for x in rs])),
                "degenerate_runs": int(sum(x["degenerate_runs"] for x in rs)),
                "coverage_nondegenerate_runs": (float(sum(x["covered_nondegenerate"] for x in rs) / nondeg)
                                                if nondeg else None),
                "coverage_K_over_S_0.95_to_1.05": float(np.mean([x["coverage"] for x in near])),
                "min_coverage": float(min(x["coverage"] for x in rs)),
                "zero_se_runs": int(sum(x["zero_se_runs"] for x in rs)),
                "max_abs_bias_over_rmse": float(max(abs(x["bias"]) / x["rmse"] for x in rs if x["rmse"] > 0)),
            }
    # Convergence slope of log RMSE on log n, per contract and method, fitted only where
    # no run at any n was degenerate (rare-event contracts are listed separately).
    slopes = {m: [] for m in METHODS}
    slope_excluded = []
    for r in results:
        rm = [r["by_n"][n]["rmse"] for n in MC_SIZES]
        slope = float(np.polyfit(np.log10(MC_SIZES), np.log10(rm), 1)[0]) if min(rm) > 0 else None
        if all(r["by_n"][n]["degenerate_runs"] == 0 for n in MC_SIZES) and slope is not None:
            slopes[r["method"]].append(slope)
        else:
            slope_excluded.append({"contract": r["contract"], "method": r["method"], "bs": r["bs"],
                                   "slope": slope,
                                   "degenerate_runs_by_n": [r["by_n"][n]["degenerate_runs"]
                                                            for n in MC_SIZES]})
    # Variance reduction per contract at n = 100,000 (ratio of empirical estimate variances).
    vrf = []
    for c in subset:
        sel = {r["method"]: r["by_n"][100_000] for r in results if r["contract"] == _label(c)}
        base = sel["standard"]["estimate_sd"] ** 2
        row = {"contract": _label(c), "moneyness": c["moneyness"], "days": c["days"], "type": c["type"]}
        for m in ("antithetic", "control_variate"):
            var = sel[m]["estimate_sd"] ** 2
            row[f"vrf_{m}"] = float(base / var) if var > 0 else None
            t_ratio = timing[m][100_000] / timing["standard"][100_000]
            row[f"efficiency_{m}"] = float(base / (var * t_ratio)) if var > 0 else None
        vrf.append(row)
    return {"replications": replications, "sizes": MC_SIZES, "workers": workers,
            "wall_seconds": wall, "base_seed": BASE_SEED,
            "seed_scheme": "SeedSequence([base_seed, contract_index, size_index]).generate_state(R); "
                           "same seeds for the three methods (common random numbers)",
            "results": results, "pooled": pooled,
            "rmse_slope": {m: _q(s, (0.0, 0.5, 1.0)) | {"contracts": len(s)} for m, s in slopes.items()},
            "rmse_slope_excluded": slope_excluded,
            "variance_reduction_n100k": vrf,
            "serial_timing_atm_30d_call_s": timing}


def mc_grid() -> dict:
    """One seeded run per contract and method on the full 250-contract grid."""
    rows = []
    for i, c in enumerate(grid_contracts()):
        bs = price(*_args(c))
        for method in METHODS:
            res = mc_price(*_args(c), 100_000, method=method, seed=BASE_SEED + i)
            rows.append({"i": i, "method": method, "moneyness": c["moneyness"], "days": c["days"],
                         "bs": bs, "est": res.price, "se": res.std_error, "runtime": res.runtime_s,
                         "itm": res.n_in_the_money, "n": res.n_samples})
    out = {}
    for method in METHODS:
        r = [x for x in rows if x["method"] == method]
        # Degenerate runs: every path finished out of (or, for the control variate,
        # in) the money, so the payoff was constant (or linear in the control) on the
        # sample and the SE cannot see the unsampled region.
        degenerate = [x for x in r if x["itm"] == 0 or (method == "control_variate" and x["itm"] == x["n"])]
        regular = [x for x in r if x not in degenerate]
        z = np.array([(x["est"] - x["bs"]) / x["se"] for x in regular])
        err = np.array([abs(x["est"] - x["bs"]) for x in r])
        out[method] = {"contracts": len(r), "zero_se": sum(x["se"] == 0 for x in r),
                       "degenerate_all_otm": sum(x["itm"] == 0 for x in degenerate),
                       "degenerate_all_itm_linear": sum(x["itm"] == x["n"] for x in degenerate),
                       "degenerate_max_abs_err_points": float(max(
                           (abs(x["est"] - x["bs"]) for x in degenerate), default=0.0)),
                       "degenerate_max_bs_price_all_otm": float(max(
                           (x["bs"] for x in degenerate if x["itm"] == 0), default=0.0)),
                       "coverage_95": float(np.mean(np.abs(z) <= 1.959964)),
                       "coverage_contracts": len(regular),
                       "abs_z": _q(np.abs(z), (0.5, 0.95, 1.0)),
                       "abs_err_points": _q(err, (0.5, 0.9, 1.0)),
                       "abs_err_ticks_max": float(err.max() / NIFTY_TICK),
                       "rmse_points": float(np.sqrt(np.mean(err**2))),
                       "mean_runtime_s": float(np.mean([x["runtime"] for x in r]))}
    return {"n_samples": 100_000, "methods": out,
            "degenerate_note": ("coverage excludes degenerate runs: no path in the money, or (control "
                                "variate) every path in the money so the payoff is exactly linear in "
                                "the control and the residual variance is zero")}


# ------------------------------------------------------------------ performance

def throughput(n: int = 1_000_000, repeats: int = 5) -> dict:
    rng = np.random.default_rng(BASE_SEED)
    S = rng.uniform(21_000, 26_000, n)
    K = S * rng.uniform(0.8, 1.2, n)
    T = rng.uniform(1, 90, n) / DAYS_PER_YEAR
    sigma = rng.uniform(0.08, 0.6, n)
    r = np.full(n, SYNTHETIC["r"])
    q = np.full(n, SYNTHETIC["q"])
    is_call = rng.random(n) < 0.5
    input_bytes = sum(a.nbytes for a in (S, K, T, sigma, r, q, is_call))

    def run_price():
        return price(S, K, T, r, q, sigma, is_call)

    def run_all():
        return greeks(S, K, T, r, q, sigma, is_call)

    def mem(fn):
        tracemalloc.start()
        tracemalloc.reset_peak()
        out = fn()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del out
        return peak

    out = {"n": n, "input_bytes": input_bytes, "repeats": repeats,
           "method": "time.perf_counter, best of `repeats` calls on one in-memory float64 batch, "
                     "single process, inputs pre-generated; peak = tracemalloc peak of one call "
                     "(NumPy allocations); excludes I/O, flags and maturity computation"}
    for name, fn in (("price", run_price), ("price_and_5_greeks", run_all)):
        _, best = _timed(fn, repeats)
        peak = mem(fn)
        out[name] = {"best_seconds": best, "per_second": n / best, "peak_traced_bytes": peak,
                     "peak_bytes_per_option": peak / n,
                     "extrapolated_seconds_40_5M": best * 40_491_907 / n}
    return out


# ------------------------------------------------------------------ dataset

DATASET_COLUMNS = ["timestamp_utc", "trade_date", "expiry_date", "contract_expiry", "strike",
                   "option_type", "open", "high", "low", "close", "volume", "spot",
                   "meta_source_spot"]


def dataset_integration(sources=("senthil", "rahul")) -> dict:
    """Run the engine over every iv_candidate row of the canonical stores.

    Valuation instant = bar label + 1 minute; maturity to the point-in-time
    ``expiry_date`` at 15:30 IST; ``contract_expiry`` is read only to count the
    rows where it differs (and is never used for maturity).  Volatility, rate and
    dividend yield are illustrative constants (see ``ILLUSTRATIVE_DATASET_INPUTS``).
    """
    from data.canonical_store import list_partitions, partition_trade_date
    from data.quality import flags
    import pyarrow.parquet as pq

    from .conventions import seconds_to_expiry_utc

    inp = ILLUSTRATIVE_DATASET_INPUTS
    out = {"inputs": inp, "sources": {}}
    for source in sources:
        root = ROOT / "data" / "processed" / source
        if not (root / "_manifest.json").exists():
            out["sources"][source] = {"skipped": f"store {root} not found"}
            continue
        stats = {"partitions": 0, "rows": 0, "iv_candidates": 0, "rows_after_expiry_instant": 0,
                 "rows_after_expiry_in_regular_window": 0, "iv_candidates_T_zero": 0,
                 "realigned_rows_priced_to_expiry_date": 0, "nan_greeks": {g: 0 for g in GREEK_NAMES},
                 "nan_greeks_off_strike": 0, "price_bound_violations": 0, "pricing_seconds": 0.0,
                 "read_seconds": 0.0, "max_T_days": 0.0, "min_T_positive_minutes": math.inf,
                 "expiry_days": 0, "latest_label_on_expiry_day_ist": None, "examples": {}}
        latest = None
        wall0 = time.perf_counter()
        for part in list_partitions(root):
            t0 = time.perf_counter()
            table = pq.read_table(part / "part-00000.parquet", columns=DATASET_COLUMNS)
            stats["read_seconds"] += time.perf_counter() - t0
            stats["partitions"] += 1
            stats["rows"] += table.num_rows
            f = flags(table)
            labels = table.column("timestamp_utc").combine_chunks().to_numpy(zero_copy_only=False)
            valuation = labels.astype("datetime64[us]") + np.timedelta64(1, "m")
            expiry = table.column("expiry_date").combine_chunks().to_numpy(zero_copy_only=False)
            secs = seconds_to_expiry_utc(valuation, expiry)
            late = secs < 0
            stats["rows_after_expiry_instant"] += int(late.sum())
            stats["rows_after_expiry_in_regular_window"] += int((late & f["in_regular_window"]).sum())
            day = partition_trade_date(part)
            if (expiry.astype("datetime64[D]") == np.datetime64(day)).any():
                stats["expiry_days"] += 1
                on_exp = expiry.astype("datetime64[D]") == np.datetime64(day)
                # IST = UTC+05:30 (no DST since 1945).
                last = labels[on_exp].max().astype("datetime64[m]") + np.timedelta64(330, "m")
                clock = str(last)[11:16]
                latest = clock if latest is None or clock > latest else latest
            sel = f["iv_candidate"]
            n = int(sel.sum())
            if n == 0:
                continue
            T = secs[sel] / SECONDS_PER_YEAR
            if (T < 0).any():
                raise AssertionError(f"{source} {day}: iv_candidate after expiry")
            S = table.column("spot").combine_chunks().to_numpy(zero_copy_only=False)[sel]
            K = table.column("strike").combine_chunks().to_numpy(zero_copy_only=False)[sel]
            kind = table.column("option_type").combine_chunks().to_numpy(zero_copy_only=False)[sel]
            ce = table.column("contract_expiry").combine_chunks().to_numpy(zero_copy_only=False)[sel]
            is_call = kind == "CE"
            t0 = time.perf_counter()
            g = greeks(S, K, T, inp["r"], inp["q"], inp["sigma"], is_call)
            stats["pricing_seconds"] += time.perf_counter() - t0
            stats["iv_candidates"] += n
            stats["iv_candidates_T_zero"] += int((T == 0).sum())
            stats["realigned_rows_priced_to_expiry_date"] += int((ce != expiry[sel]).sum())
            stats["max_T_days"] = max(stats["max_T_days"], float(T.max() * DAYS_PER_YEAR))
            if (T > 0).any():
                stats["min_T_positive_minutes"] = min(stats["min_T_positive_minutes"],
                                                      float(T[T > 0].min() * SECONDS_PER_YEAR / 60))
            for name in GREEK_NAMES:
                stats["nan_greeks"][name] += int(np.isnan(g[name]).sum())
            any_nan = np.zeros(n, dtype=bool)
            for name in GREEK_NAMES:
                any_nan |= np.isnan(g[name])
            stats["nan_greeks_off_strike"] += int((any_nan & ~((T == 0) & (S == K))).sum())
            stats["price_bound_violations"] += int(
                (~within_bounds(g["price"], S, K, T, inp["r"], inp["q"], is_call, 1e-9 * (S + K))).sum())
            # One documented example per category (first occurrence in date order).
            categories = {
                "near_atm": np.abs(K / S - 1) < 0.005,
                "realigned_contract": ce != expiry[sel],
                "expiry_day_last_bar_T_zero": T == 0,
            }
            for cat, mask in categories.items():
                if cat in stats["examples"] or not mask.any():
                    continue
                i = int(np.flatnonzero(mask)[0])
                idx = int(np.flatnonzero(sel)[i])
                stats["examples"][cat] = {
                    "trade_date": str(day), "bar_label_utc": str(labels[idx]),
                    "valuation_utc": str(valuation[idx]), "expiry_date": str(expiry[idx]),
                    "contract_expiry": str(ce[i]), "T_days": float(T[i] * DAYS_PER_YEAR),
                    "spot": float(S[i]), "strike": float(K[i]), "option_type": str(kind[i]),
                    "market_close": float(table.column("close")[idx].as_py()),
                    "model_price_illustrative": float(g["price"][i]),
                    "delta": float(g["delta"][i]), "gamma": float(g["gamma"][i]),
                    "vega_per_vol_point": float(g["vega"][i] / 100),
                    "theta_per_day": float(g["theta"][i] / DAYS_PER_YEAR),
                    "rho_per_rate_point": float(g["rho"][i] / 100)}
        stats["latest_label_on_expiry_day_ist"] = latest
        stats["wall_seconds"] = time.perf_counter() - wall0
        stats["pricing_throughput_per_second"] = (stats["iv_candidates"] / stats["pricing_seconds"]
                                                  if stats["pricing_seconds"] else None)
        if stats["min_T_positive_minutes"] is math.inf:
            stats["min_T_positive_minutes"] = None
        out["sources"][source] = stats
    return out


# ------------------------------------------------------------------ review (high precision)

def _mp():
    import mpmath

    mpmath.mp.dps = 50
    return mpmath


def _mp_price(mp, S, K, T, r, q, sigma, is_call: bool):
    """BSM price in 50-digit arithmetic (inputs are the exact binary floats)."""
    v = sigma * mp.sqrt(T)
    d1 = (mp.log(S / K) + (r - q) * T) / v + v / 2
    d2 = d1 - v
    if is_call:
        return S * mp.exp(-q * T) * mp.ncdf(d1) - K * mp.exp(-r * T) * mp.ncdf(d2)
    return K * mp.exp(-r * T) * mp.ncdf(-d2) - S * mp.exp(-q * T) * mp.ncdf(-d1)


def mp_reference(S, K, T, r, q, sigma, kind: str) -> dict:
    """Price and Greeks as numerical derivatives of the 50-digit price (``mpmath.diff``).

    Independent of the float64 Greek formulas: only the price formula is shared,
    and it is checked separately against quadrature and published values.
    """
    mp = _mp()
    S, K, T, r, q, sigma = (mp.mpf(float(x)) for x in (S, K, T, r, q, sigma))
    call = kind.lower() in ("call", "c", "ce")

    def P(s=S, t=T, rr=r, v=sigma):
        return _mp_price(mp, s, K, t, rr, q, v, call)

    return {"price": float(P()), "delta": float(mp.diff(lambda x: P(s=x), S)),
            "gamma": float(mp.diff(lambda x: P(s=x), S, 2)),
            "vega": float(mp.diff(lambda x: P(v=x), sigma)),
            "theta": float(-mp.diff(lambda x: P(t=x), T)),
            "rho": float(mp.diff(lambda x: P(rr=x), r))}


def _fd_bump(name: str, S: float, T: float, sigma: float) -> float:
    b = DEFAULT_BUMPS[name]
    return {"delta": b * S * sigma * math.sqrt(T), "gamma": b * S * sigma * math.sqrt(T),
            "vega": b * sigma, "theta": b * T, "rho": b * sigma / math.sqrt(T)}[name]


def greek_review() -> dict:
    """Analytical Greeks and finite differences against a 50-digit reference (600 contracts)."""
    S = SYNTHETIC["S"]
    eps = float(np.finfo(float).eps)
    stats = {g: {"analytic_rel": [], "analytic_abs": [], "fd_rel": [], "worst_fd": None}
             for g in ("price", *GREEK_NAMES)}
    for m, T, s, (r, q), k in fd_cases():
        K = m * S
        a = greeks(S, K, T, r, q, s, k)
        ref = mp_reference(S, K, T, r, q, s, k)
        fd = finite_difference_greeks(S, K, T, r, q, s, k)
        for g in ("price", *GREEK_NAMES):
            err = abs(a[g] - ref[g])
            stats[g]["analytic_abs"].append(err)
            floor = GREEK_FLOORS.get(g, 1e-12)
            if abs(ref[g]) < floor:
                continue
            stats[g]["analytic_rel"].append(err / abs(ref[g]))
            if g == "price":
                continue
            rel_fd = abs(fd[g] - a[g]) / abs(a[g])
            stats[g]["fd_rel"].append(abs(fd[g] - ref[g]) / abs(ref[g]))
            w = stats[g]["worst_fd"]
            if w is None or rel_fd > w["rel_err_analytic_vs_fd"]:
                h = _fd_bump(g, S, T, s)
                stats[g]["worst_fd"] = {
                    "K_over_S": m, "T_years": T, "sigma": s, "r": r, "q": q, "type": k,
                    "option_price": a["price"], "analytic": a[g], "finite_difference": fd[g],
                    "reference_50_digits": ref[g], "abs_err_analytic_vs_fd": abs(fd[g] - a[g]),
                    "rel_err_analytic_vs_fd": rel_fd, "bump_b": DEFAULT_BUMPS[g], "bump_h": h,
                    "rounding_bound_rel": eps * (S + K) / (h * h if g == "gamma" else h) / abs(a[g]),
                    "analytic_rel_err_vs_reference": abs(a[g] - ref[g]) / abs(ref[g]),
                    "fd_rel_err_vs_reference": abs(fd[g] - ref[g]) / abs(ref[g])}
    summary = {}
    for g, st in stats.items():
        summary[g] = {"cases_above_floor": len(st["analytic_rel"]),
                      "analytic_vs_reference_rel": _q(st["analytic_rel"], (0.5, 0.99, 1.0)),
                      "analytic_vs_reference_abs_max": float(max(st["analytic_abs"])),
                      "fd_vs_reference_rel": _q(st["fd_rel"], (0.5, 0.99, 1.0)),
                      "worst_fd_case": st["worst_fd"]}

    # Limits: T -> 0 and sigma -> 0, off and on the payoff kink.
    r, q = SYNTHETIC["r"], SYNTHETIC["q"]
    limits = []
    for label, K, rr, qq in (("ITM call, K = 0.995 S", 0.995 * S, r, q),
                             ("call, K = S (kink at T = 0)", S, r, q)):
        for T in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 0.0):
            g = greeks(S, K, T, rr, qq, 0.15, "call")
            limits.append({"case": label, "T_years": T, "sigma": 0.15,
                           **{n: g[n] for n in ("price", "delta", "gamma", "vega", "theta")}})
    for label, K, rr, qq in (("call, K = S, r = 6.5%, q = 1.2% (forward above K)", S, r, q),
                             ("call, K = S, r = q = 0 (forward = K, kink)", S, 0.0, 0.0)):
        for sig in (1e-1, 1e-3, 1e-5, 1e-7, 0.0):
            g = greeks(S, K, 30 / DAYS_PER_YEAR, rr, qq, sig, "call")
            limits.append({"case": label, "T_years": 30 / DAYS_PER_YEAR, "sigma": sig,
                           **{n: g[n] for n in ("price", "delta", "gamma", "vega", "theta")}})
    return {"cases": len(fd_cases()), "reference": "mpmath 50 digits; Greeks = mpmath.diff of the price",
            "summary": summary, "limits": limits,
            "units": {"delta": "index points of premium per index point of S (dimensionless)",
                      "gamma": "change in delta per index point of S (1 / index point)",
                      "vega": "index points per 1.00 of sigma; /100 per vol point",
                      "theta": "index points per year of calendar time; /365 per calendar day",
                      "rho": "index points per 1.00 of r; /100 per percentage point"}}


def price_precision() -> dict:
    """Float64 price and vega against the 50-digit reference over wide moneyness and maturities."""
    S = SYNTHETIC["S"]
    minute = 1 / (DAYS_PER_YEAR * 24 * 60)
    rows = []
    for m in np.geomspace(0.5, 2.0, 31):
        for T in (minute, 60 * minute, 1 / DAYS_PER_YEAR, 7 / DAYS_PER_YEAR, 90 / DAYS_PER_YEAR, 2.0):
            for s in (0.05, 0.15, 0.6):
                for k in ("call", "put"):
                    a = greeks(S, m * S, T, SYNTHETIC["r"], SYNTHETIC["q"], s, k, ("price", "vega"))
                    ref = mp_reference(S, m * S, T, SYNTHETIC["r"], SYNTHETIC["q"], s, k)
                    rows.append((ref["price"], abs(a["price"] - ref["price"]), ref["vega"],
                                 abs(a["vega"] - ref["vega"])))
    buckets = {">= 1 tick": lambda p: p >= NIFTY_TICK, "1e-8 .. 1 tick": lambda p: 1e-8 <= p < NIFTY_TICK,
               "1e-30 .. 1e-8": lambda p: 1e-30 <= p < 1e-8}
    out = {}
    for name, rule in buckets.items():
        sel = [x for x in rows if rule(x[0])]
        out[name] = {"cases": len(sel),
                     "max_rel_err_price": float(max((e / p for p, e, _, _ in sel), default=0.0)),
                     "max_abs_err_price": float(max((e for _, e, _, _ in sel), default=0.0))}
    vega_sel = [x for x in rows if x[2] >= 1e-6]
    return {"cases": len(rows), "by_price": out,
            "vega_cases_ge_1e-6": len(vega_sel),
            "vega_max_rel_err": float(max(e / v for _, _, v, e in vega_sel)),
            "below_1e-30": sum(1 for x in rows if x[0] < 1e-30)}


# ------------------------------------------------------------------ control-variate bias

CV_BIAS_REPLICATIONS = {100: 200_000, 1_000: 100_000, 10_000: 20_000, 100_000: 5_000}
CV_VARIANTS = ("standard", "cv_in_sample", "cv_pilot_10pct", "cv_exact_beta")


def cv_bias_contracts() -> list[dict]:
    return [c for c in subset_contracts()
            if c["days"] == 30 and c["type"] == "call" and c["moneyness"] in (0.95, 1.00, 1.05)]


def _cv_bias_task(task: tuple) -> dict:
    from .monte_carlo import gbm_optimal_control_beta

    c, n, seeds = task
    b_exact = gbm_optimal_control_beta(*_args(c))
    variants = [{"method": "standard"}, {"method": "control_variate"},
                {"method": "control_variate", "pilot_samples": n // 10},
                {"method": "control_variate", "control_beta": b_exact}]
    est = np.empty((len(seeds), len(variants)))
    se = np.empty_like(est)
    secs = np.zeros(len(variants))
    for i, seed in enumerate(seeds):
        for j, kw in enumerate(variants):
            res = mc_price(*_args(c), n, seed=int(seed), **kw)
            est[i, j], se[i, j] = res.price, res.std_error
            secs[j] += res.runtime_s
    return {"est": est, "se": se, "secs": secs}


def cv_bias(workers: int) -> dict:
    """Bias of the in-sample control variate versus pilot and exact-coefficient variants.

    Same seed for the four estimators of a replication (paired comparison); every
    estimator uses exactly n payoff evaluations (the pilot's n/10 are part of n).
    """
    from .monte_carlo import gbm_optimal_control_beta

    tasks, keys = [], []
    for ci, c in enumerate(cv_bias_contracts()):
        for ni, (n, reps) in enumerate(CV_BIAS_REPLICATIONS.items()):
            seeds = np.random.SeedSequence([BASE_SEED, 7, ci, ni]).generate_state(reps)
            for chunk in np.array_split(seeds, max(1, reps // 5_000)):
                tasks.append((c, n, chunk))
                keys.append((ci, n))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_cv_bias_task, tasks))
    wall = time.perf_counter() - t0
    results = []
    for ci, c in enumerate(cv_bias_contracts()):
        bs = price(*_args(c))
        for n, reps in CV_BIAS_REPLICATIONS.items():
            sel = [p for p, k in zip(parts, keys) if k == (ci, n)]
            est = np.vstack([p["est"] for p in sel])
            se = np.vstack([p["se"] for p in sel])
            secs = sum(p["secs"] for p in sel)
            err = est - bs
            row = {"contract": _label(c), "moneyness": c["moneyness"], "n": n, "replications": reps,
                   "bs": bs, "exact_beta": gbm_optimal_control_beta(*_args(c)), "variants": {}}
            for j, name in enumerate(CV_VARIANTS):
                e = err[:, j]
                sd = float(e.std(ddof=1))
                row["variants"][name] = {
                    "mean_error": float(e.mean()), "mean_error_se": sd / math.sqrt(reps),
                    "t_stat": float(e.mean() / (sd / math.sqrt(reps))) if sd > 0 else None,
                    "variance": sd * sd, "rmse": float(np.sqrt(np.mean(e * e))),
                    "bias_over_sd": float(e.mean() / sd) if sd > 0 else None,
                    "mean_reported_se_over_sd": float(se[:, j].mean() / sd) if sd > 0 else None,
                    "coverage_95": float(np.mean(np.abs(e) <= 1.959963984540054 * se[:, j])),
                    "mean_runtime_s": float(secs[j] / reps)}
            for j, name in ((1, "cv_in_sample"), (2, "cv_pilot_10pct")):
                d = est[:, j] - est[:, 3]  # paired with the unbiased exact-coefficient estimator
                row[f"paired_{name}_minus_exact"] = {
                    "mean": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(reps)),
                    "t_stat": float(d.mean() / (d.std(ddof=1) / math.sqrt(reps)))}
            results.append(row)
    return {"contracts": [_label(c) for c in cv_bias_contracts()],
            "replications": {str(k): v for k, v in CV_BIAS_REPLICATIONS.items()},
            "variants": {"standard": "plain Monte Carlo, n draws",
                         "cv_in_sample": "control variate, b estimated on the same n draws",
                         "cv_pilot_10pct": "b from the first n/10 draws, estimate from the other 9n/10",
                         "cv_exact_beta": "b = closed-form GBM optimum (theoretical benchmark)"},
            "seed_scheme": "SeedSequence([base_seed, 7, contract, size]); same seed for all four variants",
            "workers": workers, "wall_seconds": wall, "results": results,
            "note": "puts are not run separately: for the same draws and coefficient rule the put "
                    "control-variate estimate equals the call's minus the known forward value"}


# ------------------------------------------------------------------ coverage from stored MC runs

def _wilson(x: int, n: int, z: float = 1.959963984540054) -> list:
    if n == 0:
        return [None, None]
    p = x / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [centre - half, centre + half]


def itm_probability(c: dict) -> float:
    """Risk-neutral probability that the option finishes in the money, N(w d2)."""
    from .black_scholes import d1_d2
    from scipy.special import ndtr

    _, d2 = d1_d2(c["S"], c["K"], c["T"], c["r"], c["q"], c["sigma"])
    return float(ndtr(d2 if c["type"] == "call" else -d2))


def coverage_analysis(mc: dict) -> dict:
    """CI coverage from the stored replication results (no new simulation)."""
    R = mc["replications"]
    contracts = {_label(c): c for c in subset_contracts()}
    p_itm = {k: itm_probability(c) for k, c in contracts.items()}
    table, buckets = [], {}
    edges = [0, 10, 100, 1_000, math.inf]
    for method in METHODS:
        rows = [r for r in mc["results"] if r["method"] == method]
        for n in mc["sizes"]:
            cells = [r["by_n"][str(n)] for r in rows]
            total = R * len(cells)
            deg = sum(x["degenerate_runs"] for x in cells)
            cov_nd = sum(x["covered_nondegenerate"] for x in cells)
            covered_all = sum(round(x["coverage"] * R) for x in cells)
            calib = [x["mean_se"] / x["estimate_sd"] for x in cells
                     if x["degenerate_runs"] == 0 and x["estimate_sd"] > 0]
            table.append({
                "method": method, "n": n, "runs": total, "degenerate_runs": deg,
                "degenerate_fraction": deg / total, "zero_se_runs": sum(x["zero_se_runs"] for x in cells),
                "conditional_coverage": cov_nd / (total - deg),
                "conditional_coverage_wilson95": _wilson(cov_nd, total - deg),
                "valid_and_covering_fraction": cov_nd / total,
                "valid_and_covering_wilson95": _wilson(cov_nd, total),
                "unconditional_coverage": covered_all / total,
                "se_calibration_median_mean_se_over_sd": float(np.median(calib)),
                "se_calibration_range": [float(min(calib)), float(max(calib))],
                "se_calibration_contracts": len(calib)})
            for r, x in zip(rows, cells):
                p = p_itm[r["contract"]]
                expected = n * (min(p, 1 - p) if method == "control_variate" else p)
                b = next(i for i in range(4) if edges[i] <= expected < edges[i + 1])
                key = f"{method}|{edges[b]}-{edges[b + 1]}"
                acc = buckets.setdefault(key, [0, 0])
                acc[0] += x["covered_nondegenerate"]
                acc[1] += R - x["degenerate_runs"]
    by_bucket = [{"method": k.split("|")[0], "expected_paths_in_region": k.split("|")[1],
                  "valid_runs": v[1], "conditional_coverage": v[0] / v[1] if v[1] else None,
                  "wilson95": _wilson(*v)} for k, v in buckets.items()]
    excluded = []
    for x in mc.get("rmse_slope_excluded", []):
        p = p_itm[x["contract"]]
        m = min(p, 1 - p) if x["method"] == "control_variate" else p
        excluded.append({**x, "p_region": m, "expected_paths_in_region_by_n":
                         [n * m for n in mc["sizes"]]})
    return {"runs_per_method_and_n": R * len(contracts), "table": table, "by_expected_paths": by_bucket,
            "slope_excluded": excluded,
            "region_definition": "standard/antithetic: paths finishing in the money (n N(w d2)); "
                                 "control variate: paths on the minority side of the strike "
                                 "(n min(p, 1 - p)), where the payoff is not linear in the control",
            "dependence": "runs within one method and n use distinct seeds (independent, not "
                          "identically distributed across contracts: Wilson intervals are then "
                          "conservative); the three methods share seeds (common random numbers), "
                          "so method-level coverages are not independent of each other"}


# ------------------------------------------------------------------ maturity census

def maturity_census(sources=("senthil", "rahul")) -> dict:
    """Independent recount of iv_candidate maturities in both stores."""
    import pyarrow.parquet as pq

    from data.canonical_store import list_partitions
    from data.quality import flags, ist_minute_of_day

    from .conventions import seconds_to_expiry_utc

    out = {}
    for source in sources:
        root = ROOT / "data" / "processed" / source
        if not (root / "_manifest.json").exists():
            out[source] = {"skipped": f"store {root} not found"}
            continue
        c = {"iv_candidates": 0, "T_negative": 0, "T_zero": 0, "T_positive": 0,
             "expiry_day_1529_bars": 0, "T_zero_not_expiry_day_1529": 0, "expiry_day_1529_not_T_zero": 0}
        for part in list_partitions(root):
            t = pq.read_table(part / "part-00000.parquet", columns=DATASET_COLUMNS)
            sel = flags(t)["iv_candidate"]
            labels = t.column("timestamp_utc").combine_chunks().to_numpy(zero_copy_only=False)
            expiry = t.column("expiry_date").combine_chunks().to_numpy(zero_copy_only=False)
            secs = seconds_to_expiry_utc(labels.astype("datetime64[us]") + np.timedelta64(1, "m"), expiry)
            trade = t.column("trade_date").combine_chunks().to_numpy(zero_copy_only=False)
            # Independent rule, no time arithmetic: the 15:29 IST bar of the expiry date.
            last_bar = (trade.astype("datetime64[D]") == expiry.astype("datetime64[D]")) & (
                ist_minute_of_day(t) == 15 * 60 + 29)
            zero = secs == 0
            c["iv_candidates"] += int(sel.sum())
            c["T_negative"] += int((sel & (secs < 0)).sum())
            c["T_zero"] += int((sel & zero).sum())
            c["T_positive"] += int((sel & (secs > 0)).sum())
            c["expiry_day_1529_bars"] += int((sel & last_bar).sum())
            c["T_zero_not_expiry_day_1529"] += int((sel & zero & ~last_bar).sum())
            c["expiry_day_1529_not_T_zero"] += int((sel & last_bar & ~zero).sum())
        out[source] = c
    tot = {k: sum(v[k] for v in out.values() if "skipped" not in v)
           for k in ("iv_candidates", "T_negative", "T_zero", "T_positive")}
    return {"sources": out, "total": tot,
            "reconciles": tot["iv_candidates"] == tot["T_negative"] + tot["T_zero"] + tot["T_positive"]}


# ------------------------------------------------------------------ reproducibility

_TIMING_KEYS = ("runtime", "seconds", "timing", "per_second", "wall")


def _numeric_diff(a, b, path="") -> list:
    """(path, abs diff, rel diff) for every numeric leaf present in both, timing keys skipped."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a.keys() & b.keys():
            if any(t in str(k) for t in _TIMING_KEYS):
                continue
            out += _numeric_diff(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += _numeric_diff(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        d = abs(float(a) - float(b))
        out.append((path, d, d / abs(float(b)) if b else (0.0 if d == 0 else math.inf)))
    return out


def reproducibility(previous: dict) -> dict:
    """Re-run the seeded/deterministic sections and compare with the stored JSON."""
    out = {}
    for name, fn in (("relations", relations), ("greeks", greek_validation),
                     ("binomial", binomial_study), ("mc_grid", mc_grid)):
        if name not in previous:
            continue
        fresh = json.loads(json.dumps(fn(), default=_json_default))
        diffs = _numeric_diff(fresh, previous[name])
        out[name] = {"numeric_leaves_compared": len(diffs),
                     "identical": sum(1 for _, d, _ in diffs if d == 0),
                     "max_abs_diff": max((d for _, d, _ in diffs), default=0.0),
                     "max_rel_diff": max((r for _, _, r in diffs), default=0.0)}
    return {"compared_with": previous.get("environment", {}).get("generated_utc"), "sections": out,
            "excluded_keys": list(_TIMING_KEYS)}


# ------------------------------------------------------------------ main

def _environment() -> dict:
    import scipy

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
                                capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    import pyarrow

    def first(path: str, key: str) -> str | None:
        try:
            for line in Path(path).read_text().splitlines():
                if line.startswith(key):
                    return line.split(":", 1)[1].strip()
        except OSError:
            return None
        return None

    try:
        import mpmath
        mp_version = mpmath.__version__
    except ImportError:
        mp_version = None
    return {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_head": commit, "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "pyarrow": pyarrow.__version__, "mpmath": mp_version,
            "platform": platform.platform(), "cpus": os.cpu_count(),
            "cpu_model": first("/proc/cpuinfo", "model name"),
            "memory_total": first("/proc/meminfo", "MemTotal")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the pricing validation experiments.")
    parser.add_argument("--replications", type=int, default=200)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--skip-dataset", action="store_true")
    parser.add_argument("--only", help="comma-separated sections to (re)run and merge into --out")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    sections = {
        "benchmarks": benchmarks, "relations": relations, "greeks": greek_validation,
        "binomial": binomial_study, "mc_grid": mc_grid,
        "monte_carlo": lambda: mc_study(args.replications, args.workers),
        "throughput": throughput, "dataset": dataset_integration,
        "greek_review": greek_review, "price_precision": price_precision,
        "cv_bias": lambda: cv_bias(args.workers),
        "coverage": lambda: coverage_analysis(result["monte_carlo"]),
        "maturity_census": maturity_census,
        "reproducibility": lambda: reproducibility(previous),
    }
    if args.only:
        previous = json.loads(args.out.read_text())
        result = json.loads(args.out.read_text())
        names = [x.strip() for x in args.only.split(",")]
        unknown = set(names) - sections.keys()
        if unknown:
            parser.error(f"unknown sections {sorted(unknown)}")
    else:
        previous = {}
        result = {"synthetic_inputs": SYNTHETIC,
                  "grid": {"moneyness": MONEYNESS, "days": DAYS, "sigmas": SIGMAS, "types": TYPES,
                           "contracts": len(grid_contracts())},
                  "subset": {"days": SUBSET_DAYS, "sigma": SUBSET_SIGMA, "moneyness": MONEYNESS,
                             "contracts": len(subset_contracts())},
                  "timings_s": {}}
        names = [n for n in sections if n != "reproducibility"]
        if args.skip_dataset:
            names = [n for n in names if n not in ("dataset", "maturity_census")]
    result.setdefault("section_runs", {})
    for name in names:
        t0 = time.perf_counter()
        print(f"[{datetime.now():%H:%M:%S}] {name} ...", flush=True)
        result[name] = sections[name]()
        result["timings_s"][name] = round(time.perf_counter() - t0, 2)
        result["section_runs"][name] = _environment()
        print(f"[{datetime.now():%H:%M:%S}] {name} done in {result['timings_s'][name]} s", flush=True)
    if not args.only:
        result["environment"] = _environment()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=1, default=_json_default) + "\n")
    tmp.replace(args.out)
    print(f"wrote {args.out}")
    return 0


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, date):
        return x.isoformat()
    raise TypeError(type(x))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
