"""Figures and markdown report from ``reports/pricing_model_validation.json``.

Usage::

    PYTHONPATH=src python -m pricing.report

Writes ``reports/pricing_model_validation.md`` and ``reports/figures/pricing/*.png``.
Every number in the report is read from the JSON written by
:mod:`pricing.experiments`; figures 1-5 are curves of the model itself under the
labelled synthetic inputs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .black_scholes import intrinsic_value, price  # noqa: E402
from .conventions import DAYS_PER_YEAR, NIFTY_TICK  # noqa: E402
from .greeks import GREEK_NAMES, greeks  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = ROOT / "reports" / "pricing_model_validation.json"
MD_PATH = ROOT / "reports" / "pricing_model_validation.md"
FIG_DIR = ROOT / "reports" / "figures" / "pricing"

# Validated categorical slots (light surface), assigned in fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
MARKERS = ["o", "s", "^", "D", "v"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 110, "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "legend.fontsize": 8, "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.6, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
        "figure.constrained_layout.use": True})


def _save(fig, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    return f"figures/pricing/{name}"


# ------------------------------------------------------------------ figures

def fig_model_curves(syn: dict) -> dict[str, str]:
    S0, r, q, sig = syn["S"], syn["r"], syn["q"], 0.15
    K = S0
    spots = np.linspace(0.85 * S0, 1.15 * S0, 601)
    out = {}

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    for ax, kind in zip(axes, ("call", "put")):
        ax.plot(spots, intrinsic_value(spots, K, kind), color=REF, lw=1.0, label="payoff at expiry")
        for i, d in enumerate((7, 30, 90)):
            ax.plot(spots, price(spots, K, d / DAYS_PER_YEAR, r, q, sig, kind), color=SERIES[i],
                    ls=STYLES[i], label=f"{d} days")
        ax.set_title(f"European {kind}, K = {K:,.0f}")
        ax.set_xlabel("Index level S (points)")
    axes[0].set_ylabel("Premium (index points)")
    axes[1].legend(loc="upper right")
    fig.suptitle(f"BSM price vs underlying (sigma = {sig:.0%}, r = {r:.1%}, q = {q:.1%}; synthetic)",
                 fontsize=10)
    out["prices"] = _save(fig, "fig01_prices_vs_spot.png")

    days = (1, 7, 30, 90)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=False)
    for ax, kind in zip(axes, ("call", "put")):
        for i, d in enumerate(days):
            ax.plot(spots, greeks(spots, K, d / DAYS_PER_YEAR, r, q, sig, kind, ("delta",))["delta"],
                    color=SERIES[i], ls=STYLES[i], label=f"{d} d")
        ax.set_title(f"{kind.capitalize()} delta")
        ax.set_xlabel("Index level S (points)")
    axes[0].set_ylabel("Delta (per index point)")
    axes[0].legend(title="time to expiry", loc="upper left")
    out["delta"] = _save(fig, "fig02_delta_vs_spot.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    for i, d in enumerate(days):
        ax.plot(spots, greeks(spots, K, d / DAYS_PER_YEAR, r, q, sig, "call", ("gamma",))["gamma"],
                color=SERIES[i], ls=STYLES[i], label=f"{d} d")
    ax.set_title(f"Gamma vs underlying (calls = puts), K = {K:,.0f}, sigma = {sig:.0%}")
    ax.set_xlabel("Index level S (points)")
    ax.set_ylabel("Gamma (per index point)")
    ax.legend(title="time to expiry")
    out["gamma"] = _save(fig, "fig03_gamma_vs_spot.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    for i, d in enumerate((7, 30, 90)):
        v = greeks(spots, K, d / DAYS_PER_YEAR, r, q, sig, "call", ("vega",))["vega"] / 100
        ax.plot(spots, v, color=SERIES[i], ls=STYLES[i], label=f"{d} d")
    ax.set_title("Vega vs underlying (calls = puts)")
    ax.set_xlabel("Index level S (points)")
    ax.set_ylabel("Vega (index points per vol point)")
    ax.legend(title="time to expiry")
    out["vega"] = _save(fig, "fig04_vega_vs_spot.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    d = np.geomspace(0.25, 90, 300)
    for i, (m, lab) in enumerate(((1.0, "ATM  K/S = 1.00"), (1.03, "OTM call  K/S = 1.03"),
                                  (0.97, "ITM call  K/S = 0.97"))):
        th = greeks(S0, m * S0, d / DAYS_PER_YEAR, r, q, sig, "call", ("theta",))["theta"]
        ax.plot(d, th / DAYS_PER_YEAR, color=SERIES[i], ls=STYLES[i], label=lab)
    ax.set_xscale("log")
    ax.set_title("Call theta per calendar day vs time to expiry (sigma = 15%)")
    ax.set_xlabel("Calendar days to expiry (log scale)")
    ax.set_ylabel("Theta (index points per day)")
    ax.legend(loc="lower right")
    out["theta"] = _save(fig, "fig05_theta_vs_expiry.png")
    return out


def fig_binomial(b: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.3))
    ax = axes[0]
    sweep = next(x for x in b["dense_sweep"] if x["moneyness"] == 1.0)
    n = np.array(sweep["steps"])
    e = np.array(sweep["error"])
    for i, (mask, lab) in enumerate(((n % 2 == 0, "even N"), (n % 2 == 1, "odd N"))):
        ax.plot(n[mask], e[mask], ls="none", marker=MARKERS[i], ms=2.5, color=SERIES[i], label=lab)
    ax.axhline(0, color=REF, lw=0.8)
    ax.set_title("CRR error, ATM 30-day call")
    ax.set_xlabel("Steps N")
    ax.set_ylabel("CRR - BSM (index points)")
    ax.legend()
    ax = axes[1]
    steps = sorted(int(k) for k in b["by_steps"])
    even = [s for s in steps if s in {10, 25, 50, 100, 200, 500, 1000, 2000}]
    for i, (key, lab) in enumerate((("max_abs_err", "max |error|"), ("median_abs_err", "median |error|"),
                                    ("rmse", "RMSE"))):
        ax.plot(even, [b["by_steps"][str(s)][key] for s in even], marker=MARKERS[i], ms=4,
                color=SERIES[i], ls=STYLES[i], label=lab)
    ref = 2.5 * b["by_steps"][str(even[0])]["max_abs_err"] * even[0] / np.array(even, dtype=float)
    ax.plot(even, ref, color=REF, lw=0.9, label="slope -1 reference (offset)")
    ax.axhline(NIFTY_TICK, color=REF, lw=0.6)
    ax.text(even[0], NIFTY_TICK * 1.15, "1 tick (0.05)", color=TEXT2, fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("30 subset contracts (sigma 15%)")
    ax.set_xlabel("Steps N (log)")
    ax.set_ylabel("|CRR - BSM| (index points, log)")
    ax.legend(fontsize=7)
    return _save(fig, "fig06_binomial_convergence.png")


def _mc_row(mc: dict, label_prefix: str, moneyness: float, days: int, method: str) -> dict:
    return next(r for r in mc["results"] if r["type"] == label_prefix and r["moneyness"] == moneyness
                and r["days"] == days and r["method"] == method)


def fig_mc_rmse(mc: dict) -> str:
    sizes = mc["sizes"]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.3), sharey=False)
    for ax, m in zip(axes, (1.0, 1.05)):
        for i, method in enumerate(("standard", "antithetic", "control_variate")):
            row = _mc_row(mc, "call", m, 30, method)
            ax.plot(sizes, [row["by_n"][str(n)]["rmse"] for n in sizes], marker=MARKERS[i], ms=4,
                    color=SERIES[i], ls=STYLES[i], label=method.replace("_", " "))
        base = _mc_row(mc, "call", m, 30, "standard")["by_n"][str(sizes[0])]["rmse"]
        ax.plot(sizes, base * np.sqrt(sizes[0] / np.array(sizes, dtype=float)), color=REF, lw=0.9,
                label="n^(-1/2) reference")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"30-day call, K/S = {m:.2f}")
        ax.set_xlabel("Payoff evaluations n (log)")
    axes[0].set_ylabel(f"RMSE over {mc['replications']} seeds (points, log)")
    axes[0].legend(fontsize=7)
    return _save(fig, "fig07_mc_rmse.png")


def fig_variance_reduction(mc: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.3), sharey=True)
    for ax, kind in zip(axes, ("call", "put")):
        for i, method in enumerate(("antithetic", "control_variate")):
            for j, days in enumerate((7, 30, 90)):
                rows = [r for r in mc["variance_reduction_n100k"] if r["type"] == kind and r["days"] == days]
                rows.sort(key=lambda r: r["moneyness"])
                xs = [r["moneyness"] for r in rows if r[f"vrf_{method}"]]
                ys = [r[f"vrf_{method}"] for r in rows if r[f"vrf_{method}"]]
                ax.plot(xs, ys, color=SERIES[i], marker=MARKERS[j], ms=4, ls=STYLES[i], lw=1.0,
                        alpha=1.0 if days == 30 else 0.55,
                        label=f"{method.replace('_', ' ')}, {days} d")
        ax.axhline(1, color=REF, lw=0.8)
        ax.set_yscale("log")
        ax.set_title(f"{kind.capitalize()}s")
        ax.set_xlabel("Moneyness K/S")
    axes[0].set_ylabel("Variance reduction factor (log)\nVar(standard) / Var(method)")
    axes[1].legend(fontsize=6.5, ncol=1, loc="upper right")
    fig.suptitle("Variance reduction at n = 100,000 (equal payoff evaluations; 200 seeds)",
                 fontsize=10)
    return _save(fig, "fig08_variance_reduction.png")


def fig_accuracy_runtime(b: dict, mc: dict) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    pc = next(x for x in b["per_contract"] if x["moneyness"] == 1.0 and x["days"] == 30
              and x["type"] == "call")
    rows = [r for r in pc["rows"] if r["steps"] in {10, 25, 50, 100, 200, 500, 1000, 2000}]
    ax.plot([r["runtime_s"] for r in rows], [abs(r["error"]) for r in rows], marker=MARKERS[0],
            ms=4, color=SERIES[0], label="CRR tree (|error|), N = 10..2000")
    timing = mc["serial_timing_atm_30d_call_s"]
    for i, method in enumerate(("standard", "antithetic", "control_variate"), start=1):
        row = _mc_row(mc, "call", 1.0, 30, method)
        ax.plot([timing[method][str(n)] for n in mc["sizes"]],
                [row["by_n"][str(n)]["rmse"] for n in mc["sizes"]], marker=MARKERS[i], ms=4,
                color=SERIES[i], ls=STYLES[i], label=f"MC {method.replace('_', ' ')} (RMSE), n = 1e3..1e6")
    ax.axhline(NIFTY_TICK, color=REF, lw=0.8)
    ax.text(1.2e-4, NIFTY_TICK * 1.15, "1 tick (0.05 points)",
            color=TEXT2, fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Runtime per price (seconds, log; single process)")
    ax.set_ylabel("Error vs BSM (index points, log)")
    ax.set_title("Accuracy vs runtime, ATM 30-day call")
    ax.legend(fontsize=7)
    return _save(fig, "fig09_accuracy_vs_runtime.png")


def fig_fd_study(g: dict) -> str:
    study = g["perturbation_study"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, name in enumerate(GREEK_NAMES):
        ax.plot(study["b"], study["relative_error"][name]["median"], marker=MARKERS[i], ms=3.5,
                color=SERIES[i], ls=STYLES[i], label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Relative bump size b (log; smaller to the right)")
    ax.set_ylabel("Median relative error vs analytical (log)")
    ax.set_title(f"Finite-difference error vs bump size ({g['cases']} contracts)")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, "fig10_fd_bump_study.png")


# ------------------------------------------------------------------ markdown

def _f(x, digits=4) -> str:
    """Compact number: integers with separators, floats with ``digits`` significant digits."""
    if x is None:
        return "n/a"
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return f"{x:,}"
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if x == 0:
        return "0"
    if abs(x) >= 1e6 or abs(x) < 1e-3:
        return f"{x:.{digits - 1}e}"
    return f"{x:,.{digits}g}" if abs(x) < 1000 else f"{x:,.1f}"


def _pct(x) -> str:
    return f"{100 * x:.1f}%"


def _table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def fig_coverage(cov: dict) -> str:
    """Conditional 95% CI coverage versus expected number of paths in the payoff's active region."""
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    order = ["0-10", "10-100", "100-1000", "1000-inf"]
    for i, method in enumerate(METHOD_ORDER):
        rows = {r["expected_paths_in_region"]: r for r in cov["by_expected_paths"] if r["method"] == method}
        xs, ys, lo, hi = [], [], [], []
        for j, key in enumerate(order):
            r = rows.get(key)
            if r and r["valid_runs"]:
                xs.append(j + (i - 1) * 0.12)
                ys.append(r["conditional_coverage"])
                lo.append(r["conditional_coverage"] - r["wilson95"][0])
                hi.append(r["wilson95"][1] - r["conditional_coverage"])
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=MARKERS[i], ms=4, color=SERIES[i], capsize=2, lw=1.0,
                    label=method.replace("_", " "))
    ax.axhline(0.95, color=REF, lw=0.8)
    ax.text(-0.35, 0.952, "nominal 95%", color=TEXT2, fontsize=7, ha="left", va="bottom")
    ax.set_xticks(range(4), ["< 10", "10 - 100", "100 - 1,000", ">= 1,000"])
    ax.set_xlabel("Expected paths in the region that drives the payoff's variance")
    ax.set_ylabel("Coverage of valid 95% CIs")
    ax.set_title("Monte Carlo CI coverage vs expected informative paths (Wilson 95% bars)")
    ax.legend(fontsize=7, loc="lower right")
    return _save(fig, "fig11_mc_coverage_by_expected_paths.png")


METHOD_ORDER = ("standard", "antithetic", "control_variate")


def _cell(row: dict, value_key: str, interval_key: str) -> str:
    lo, hi = row[interval_key]
    return f"{_pct(row[value_key])} [{_pct(lo)}, {_pct(hi)}]"


def build_markdown(d: dict, figs: dict) -> str:
    env, syn = d["environment"], d["synthetic_inputs"]
    bm, rel, g, b, mc, mg, tp = (d[k] for k in ("benchmarks", "relations", "greeks", "binomial",
                                                "monte_carlo", "mc_grid", "throughput"))
    gr, pp, cov, cvb, cen, rep = (d[k] for k in ("greek_review", "price_precision", "coverage",
                                                 "cv_bias", "maturity_census", "reproducibility"))
    runs = d.get("section_runs", {})
    L: list[str] = []
    w = L.append
    w("# Phase 3 - European option pricing models: numerical validation")
    w("")
    w(f"Generated by `python -m pricing.report` from `reports/pricing_model_validation.json`. The "
      f"full experiment run (`python -m pricing.experiments`) finished at {env['generated_utc']} on git "
      f"HEAD `{env['git_head']}`; the review sections (published benchmarks, high-precision Greek "
      "review, price precision, CI coverage analysis, control-variate bias, maturity census, "
      "reproducibility, dataset rescan, throughput) were added with `--only` at " +
      ", ".join(sorted({v['generated_utc'] for v in runs.values()})) + ". Every number below is "
      "read from that file.")
    w("")
    hw = max((v for v in runs.values() if v.get("cpu_model")), key=lambda v: v["generated_utc"], default=env)
    w(f"Machine (all runs): {hw.get('cpu_model') or 'not recorded'}, {hw['cpus']} logical CPUs, "
      f"{hw.get('memory_total') or 'not recorded'} RAM; {hw['platform']}; Python {hw['python']}, NumPy "
      f"{hw['numpy']}, SciPy {hw['scipy']}" + (f", pyarrow {hw['pyarrow']}" if hw.get("pyarrow") else "")
      + (f", mpmath {hw['mpmath']}" if hw.get("mpmath") else "") + ".")
    w("")
    w("## 1. Objective and scope")
    w("")
    w("Implement and validate three European option pricing methods - the Black-Scholes-Merton "
      "(BSM) closed form with analytical Greeks, the Cox-Ross-Rubinstein (CRR) binomial tree and "
      "risk-neutral Monte Carlo (MC) - as the engine for the later implied-volatility (IV) and "
      "delta-hedging phases on NIFTY options. **Scope is numerical correctness.** BSM is the "
      "analytical reference *under the shared model assumptions* (GBM, constant r, q and sigma); "
      "the tree and MC agreeing with it measures numerical approximation error only and says "
      "nothing about how well any of these models prices real NIFTY options. No IV solver, "
      "volatility surface or hedging is implemented here.")
    w("")
    w("## 2. Mathematical conventions")
    w("")
    w("* `S` index level, `K` strike (index points); `T` years to expiry; `r` continuously "
      "compounded risk-free rate; `q` continuous dividend yield; `sigma` annualised volatility. "
      "Rates and volatility are decimals internally.")
    w("* Risk-neutral dynamics `dS = (r - q) S dt + sigma S dW`; forward `F = S e^{(r-q)T}`; value "
      "= `e^{-rT} E[payoff(S_T)]`. Call payoff `max(S_T - K, 0)`, put `max(K - S_T, 0)` (NSE `CE`/`PE`, "
      "European).")
    w("* **Units.** All models return the premium per unit of the index in index points. Contract "
      "value = premium x lot size (rupees); the lot size is an input, never hard-coded.")
    w("* **Time to expiry.** ACT/365F calendar time measured in seconds between timezone-aware "
      "instants. The expiry instant is the observation's point-in-time `expiry_date` at 15:30 "
      "IST by default - a modelling convention (end of the continuous session), configurable per "
      "call and overridable per exceptional expiry date. The retrospective `contract_expiry` is "
      "never used for maturity. A minute bar labelled `t` is valued at `t + 1 minute`, when its close "
      "is known.")
    w("* **Degenerate inputs.** `T = 0`: intrinsic value. `sigma = 0, T > 0`: the discounted payoff on "
      "the forward, `max(w(S e^{-qT} - K e^{-rT}), 0)` (`w = +1` call, `-1` put). `T < 0`, `S <= 0`, "
      "`K <= 0`, `sigma < 0` or non-finite inputs raise `ValueError`; nothing is clipped.")
    w("")
    w("## 3. Model equations and units")
    w("")
    w("```")
    w("d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt T),  d2 = d1 - sigma sqrt T")
    w("call = S e^{-qT} N(d1) - K e^{-rT} N(d2);   put = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)")
    w("delta = w e^{-qT} N(w d1)                gamma = e^{-qT} n(d1) / (S sigma sqrt T)")
    w("vega  = S e^{-qT} n(d1) sqrt T            rho   = w K T e^{-rT} N(w d2)")
    w("theta = -S e^{-qT} n(d1) sigma / (2 sqrt T) - w r K e^{-rT} N(w d2) + w q S e^{-qT} N(w d1)")
    w("CRR:  u = e^{sigma sqrt dt}, d = 1/u, p = (e^{(r-q)dt} - d)/(u - d), V_n = e^{-r dt}[p V_up + (1-p) V_dn]")
    w("MC:   S_T = S exp((r - q - sigma^2/2) T + sigma sqrt(T) Z), price = mean(e^{-rT} payoff(S_T))")
    w("```")
    w("")
    L += _table(["Greek", "definition", "unit returned", "conversion helper"], [
        ["delta", "dV/dS", gr["units"]["delta"], "-"],
        ["gamma", "d2V/dS2", gr["units"]["gamma"], "-"],
        ["vega", "dV/dsigma", "index points per 1.00 of sigma", "`vega_per_vol_point` (/100)"],
        ["theta", "dV/dt = -dV/dT", "index points per year of calendar time (value change as time passes)",
         "`theta_per_calendar_day` (/365)"],
        ["rho", "dV/dr (q fixed)", "index points per 1.00 of r", "`rho_per_rate_point` (/100)"]])
    w("")
    w("For a position, multiply by the lot size and the number of contracts. At degenerate points "
      "(`T = 0` or `sigma = 0`) the Greeks are the exact derivatives of the deterministic value away "
      "from the payoff kink and `NaN` at the kink (forward = strike, e.g. `S == K` at expiry).")
    w("")
    w("Monte Carlo estimators: **standard** (i.i.d. payoffs); **antithetic** (pairs `Z, -Z`; the "
      "pair average is the independent unit, SE uses `n/2` pairs); **control variate** with "
      "`X = e^{-rT} S_T`, whose expectation `S e^{-qT}` is known exactly under a continuous "
      "dividend yield. The coefficient `b = Cov(Y, X)/Var(X)` is estimated in-sample by default "
      "(SE from the regression residual variance); `pilot_samples` estimates it on an independent "
      "pilot inside the same budget and `control_beta` fixes it (section 5.7). 95% CI = estimate "
      "+/- 1.96 SE. Batches are reduced to mergeable centred moments, so memory is O(batch).")
    w("")
    w("## 4. Validation methodology")
    w("")
    w("Independent references, chosen so tests do not re-derive the implementation's own formula: "
      "(i) published values from QuantLib's European option test suite at a pinned commit (cited "
      "there to Haug 1998); (ii) the task benchmark; (iii) adaptive quadrature of the discounted "
      "payoff against the lognormal density (no `d1`/`d2`, no normal CDF); (iv) a 50-digit "
      "(mpmath) evaluation of the price whose numerical derivatives give reference Greeks "
      "independent of the float64 Greek formulas; (v) central finite differences; (vi) identities: "
      "put-call parity, the call-put symmetry `C(S,K,r,q) = P(K,S,q,r)`, the BSM PDE; (vii) for the "
      "tree, the closed-form binomial sum; (viii) for MC, exact re-computation of each SE from the "
      "same random stream and statistical tests with fixed seeds. The automated suite is "
      "`tests/test_pricing_*.py`.")
    w("")
    w(f"Synthetic setting for experiments: **S = {syn['S']:,.0f}, r = {syn['r']:.1%}, "
      f"q = {syn['q']:.1%}** ({syn['label']}). Benchmark grid: K/S {d['grid']['moneyness']} x "
      f"{d['grid']['days']} calendar days x sigma {d['grid']['sigmas']} x call/put = "
      f"{d['grid']['contracts']} contracts. Convergence subset (expensive replications): all five "
      f"K/S x {d['subset']['days']} days x sigma {d['subset']['sigma']:.0%} x call/put = "
      f"{d['subset']['contracts']} contracts.")
    w("")
    w("## 5. Results")
    w("")
    _benchmark_section(bm, rel, L)
    _greek_section(g, gr, figs, L)
    _binomial_section(b, figs, L)
    _mc_section(mc, cov, figs, L)
    _coverage_section(mc, cov, figs, L)
    _variance_reduction_section(mc, figs, L)
    _cv_bias_section(cvb, L)
    _grid_section(mg, figs, L)
    _performance_section(d, L)
    if "dataset" in d:
        _dataset_section(d["dataset"], cen, L)
    _reproducibility_section(rep, L)
    _phase4_section(d, L)
    _closing_sections(d, figs, L)
    return "\n".join(L) + "\n"


def _benchmark_section(bm: dict, rel: dict, L: list[str]) -> None:
    w = L.append
    src, sm = bm["source"], bm["published_summary"]
    w("### 5.1 Published benchmarks and analytical identities")
    w("")
    w(f"Source: QuantLib `test-suite/europeanoption.cpp` at commit `{src['commit']}` "
      f"([link]({src['url']})), file SHA-256 `{src['sha256']}`; value table lines "
      f"{src['value_lines']}, Greek table lines {src['greek_lines']}; QuantLib cites "
      f"{src['cited_original']} (not checked against the book). Rows were extracted mechanically into "
      "`src/pricing/references.py`. QuantLib maps `t` to round(360 t) days on Actual/360, which "
      "reproduces every tabulated `t` exactly, so `T = t`.")
    w("")
    w(f"Tolerance: values are published to 4 decimals, so a correct implementation lies within half "
      f"a unit of the last digit, {bm['tolerance_half_unit']:.1e}. Result: **{sm['within_half_unit']} of "
      f"{sm['values'] + sm['greeks']}** published values ({sm['values']} prices, {sm['greeks']} Greek "
      f"values) within that bound, {sm['within_quantlib_tolerance_1e-4']} within QuantLib's own "
      f"tolerance of 1e-4; largest difference {_f(sm['max_abs_diff'])}.")
    w("")
    if bm["exceptions"]:
        w("Rows outside the half-unit bound, checked against independent quadrature:")
        w("")
        L += _table(["line", "type", "inputs (S, K, q, r, T, sigma)", "published", "computed",
                     "quadrature", "quadrature rounded to 4 d.p.", "implementation = quadrature"],
                    [[e["source_line"], e["type"], f"{e['S']}, {e['K']}, {e['q']}, {e['r']}, {e['T']}, {e['sigma']}",
                      e["published"], f"{e['computed']:.10f}", f"{e['quadrature']:.10f}",
                      e["quadrature_correctly_rounded"], "yes" if e["implementation_matches_quadrature"] else "**no**"]
                     for e in bm["exceptions"]])
        w("")
        w("The independent quadrature rounds to a different 4th decimal than the published value, so "
          "the published entry is one unit high in its last digit; these rows are tested at "
          "QuantLib's tolerance with the quadrature check alongside, not discarded.")
        w("")
    w("Greek values (all rows of the source table):")
    w("")
    L += _table(["line", "quantity", "type", "inputs (S, K, q, r, T, sigma)", "published", "computed",
                 "abs diff", "within half unit"],
                [[r_["source_line"], r_["quantity"] + (" (derived)" if r_.get("derived") else ""), r_["type"],
                  f"{r_['S']}, {r_['K']}, {r_['q']}, {r_['r']}, {r_['T']:.6g}, {r_['sigma']}",
                  r_["published"], f"{r_['computed']:.8f}", _f(r_["abs_diff"]),
                  "yes" if r_["within_half_unit"] else "**no**"]
                 for r_ in bm["published"] if r_["quantity"] != "price"])
    w("")
    w("Derived rows: elasticity = delta S / V and theta per day = theta / 365 from the implemented "
      "Greeks; dividend rho (dV/dq) is not an implemented Greek and is a central difference of the "
      "price in q.")
    w("")
    w("<details><summary>All " + str(sm["values"]) + " published price values</summary>")
    w("")
    L += _table(["line", "type", "S", "K", "q", "r", "T", "sigma", "published", "computed", "abs diff"],
                [[r_["source_line"], r_["type"], r_["S"], r_["K"], r_["q"], r_["r"], r_["T"], r_["sigma"],
                  r_["published"], f"{r_['computed']:.8f}", _f(r_["abs_diff"])]
                 for r_ in bm["published"] if r_["quantity"] == "price"])
    w("")
    w("</details>")
    w("")
    vi = bm["vega_investigation"]
    w(f"**Vega example.** QuantLib line {vi['quantlib_line']} (S = {vi['inputs']['S']}, K = "
      f"{vi['inputs']['K']}, q = {vi['inputs']['q']}, r = {vi['inputs']['r']}, T = {vi['inputs']['T']}, "
      f"sigma = {vi['inputs']['sigma']}): computed vega {vi['computed']!r} per unit volatility versus the "
      f"full-precision reference {vi['full_precision_reference']!r} (difference "
      f"{_f(vi['abs_diff_full_precision'])}; published rounded value {vi['published_rounded']}). An "
      "earlier version of this report discarded a vega example recalled from memory with r = 0.105 "
      "and cost of carry b = 0.0695 (q = 0.0355): those inputs give "
      f"{vi['computed_with_recalled_inputs']:.4f}. The discrepancy was caused by incorrectly recalled "
      "input parameters, not by units, conventions or the implementation; the traceable example uses "
      "the same inputs as the gamma example (r = 0.10, q = 0). All unverifiable textbook "
      "attributions of the earlier version (Hull examples) were removed.")
    w("")
    tb = bm["task_benchmark"]
    w("Task benchmark (given in the brief, not a published source): " + "; ".join(
        f"{t['type']} expected {t['expected']}, computed {t['computed']:.12f} (diff {_f(t['abs_diff'])}), "
        f"quadrature {t['quadrature']:.12f}" for t in tb) + ".")
    w("")
    qg = bm["quadrature_grid"]
    w(f"Quadrature cross-check on all {qg['contracts']} grid contracts: max |BSM - quadrature| = "
      f"{_f(qg['max_abs_diff_points'])} points (median {_f(qg['median_abs_diff_points'])}); max relative "
      f"difference over the {qg['contracts_price_ge_tick']} contracts worth at least one tick = "
      f"{_f(qg['max_rel_diff_price_ge_tick'])}.")
    w("")
    w(f"No-arbitrage identities on the grid ({rel['contracts']} contracts): max put-call parity residual "
      f"{_f(rel['parity_max_abs_residual_points'])} points; bound violations: calls "
      f"{rel['bound_violations_call']}, puts {rel['bound_violations_put']}; max call-put symmetry "
      f"difference {_f(rel['symmetry_max_abs_diff_points'])} points; max BSM-PDE residual "
      f"{_f(rel['pde_max_abs_residual_points_per_year'])} points/year; smallest grid price "
      f"{_f(rel['min_price'])} points (deep OTM, 1 day).")
    w("")


def _greek_section(g: dict, gr: dict, figs: dict, L: list[str]) -> None:
    w = L.append
    w("### 5.2 Greek accuracy")
    w("")
    w(f"{g['cases']} contracts at S = {g['S']:,.0f}: K/S {{0.8, 0.95, 1, 1.05, 1.2}} x T {{1, 7, 30 days, "
      "1, 2 years} x sigma {5%, 20%, 60%} x (r, q) in {(0, 0), (6.5%, 1.2%), (10%, 5%), (-1%, 2%)} x "
      "call/put. Relative errors are computed only where |reference| reaches a materiality floor "
      "(below it the Greek is numerically zero for a NIFTY-scale contract); absolute errors cover "
      f"every case. Reference: {gr['reference']}.")
    w("")
    rows = []
    for name in ("price", *GREEK_NAMES):
        x = gr["summary"][name]
        a = x["analytic_vs_reference_rel"]
        fd = x["fd_vs_reference_rel"]
        rows.append([name, x["cases_above_floor"], _f(a["p50"]), _f(a["p99"]), _f(a["p100"]),
                     _f(x["analytic_vs_reference_abs_max"]), _f(fd.get("p50")), _f(fd.get("p100"))])
    L += _table(["quantity", "cases >= floor", "analytic: median rel err", "p99", "max",
                 "analytic: max abs err", "central FD: median rel err", "FD: max"], rows)
    worst_analytic = max(gr["summary"][n]["analytic_vs_reference_rel"]["p100"] for n in GREEK_NAMES)
    w("")
    w(f"Largest relative error of any analytical Greek against the 50-digit reference: "
      f"**{_f(worst_analytic)}**. " + (
          "No numerically meaningful discrepancy remains: the analytical Greeks are accurate to a few "
          "units of float64 rounding everywhere on the grid, and the larger finite-difference errors "
          "reported earlier are errors of the finite differences." if worst_analytic < 1e-12 else
          "Some analytical Greek errors exceed 1e-12 and need investigation."))
    w("")
    w("Worst finite-difference case per Greek (largest |analytic - FD| / |analytic|):")
    w("")
    rows = []
    for name in GREEK_NAMES:
        x = gr["summary"][name]["worst_fd_case"]
        rows.append([name, f"{x['type']} K/S={x['K_over_S']}, T={x['T_years'] * 365:.0f} d, sigma={x['sigma']}, "
                           f"r={x['r']}, q={x['q']}", _f(x["option_price"], 6), _f(x["analytic"], 8),
                     _f(x["finite_difference"], 8), _f(x["reference_50_digits"], 8),
                     _f(x["abs_err_analytic_vs_fd"]), _f(x["rel_err_analytic_vs_fd"]),
                     f"b={x['bump_b']:g}, h={_f(x['bump_h'])}", _f(x["rounding_bound_rel"]),
                     _f(x["analytic_rel_err_vs_reference"]), _f(x["fd_rel_err_vs_reference"])])
    L += _table(["Greek", "contract", "option value", "analytical", "central FD", "50-digit reference",
                 "abs err (analytic - FD)", "rel err", "bump", "FD rounding bound (rel)",
                 "analytic vs reference", "FD vs reference"], rows)
    w("")
    w("The rounding bound is `eps (S + K) / h` (`/ h^2` for gamma), the float64 error of the price "
      "difference divided by the bump, relative to the Greek. In each worst case the Greek is small "
      "relative to the option value, the bound is of the order of the observed FD error, and the "
      "analytical value agrees with the 50-digit reference: the discrepancy is entirely FD rounding.")
    w("")
    rows = []
    for name in GREEK_NAMES:
        s_ = g["summary"][name]
        rows.append([name, f"{s_['bump_b']:g}", f"{s_['floor']:g}", f"{s_['cases_above_floor']} / {s_['cases']}",
                     _f(s_["rel_err"]["p50"]), _f(s_["rel_err"]["p99"]), _f(s_["rel_err"]["p100"]),
                     _f(s_["abs_err"]["p100"])])
    w("Analytical versus central finite differences (the original check), bumps scaled to each "
      "input (`h = b S sigma sqrt T` for delta/gamma, `b sigma` vega, `b T` theta, `b sigma / sqrt T` rho):")
    w("")
    L += _table(["Greek", "b", "floor", "cases >= floor", "median rel err", "p99", "max", "max abs err"], rows)
    w("")
    best = g["perturbation_study"]["best_median_b"]
    w(f"Perturbation study ({len(g['perturbation_study']['b'])} bump sizes, 1e-1 to 1e-8): error falls as "
      "O(b^2) until rounding (O(eps/b); O(eps/b^2) for gamma) dominates. Bump with the lowest median "
      "error: " + ", ".join(f"{k} {v:.1e}" for k, v in best.items()) + ". The automated test bounds "
      "|analytic - FD| by `1e-6 |analytic| + 1e-14 (S + K) / h^p`, i.e. by truncation plus the "
      "rounding bound, not by an empirically tuned constant.")
    w("")
    w(f"![Finite-difference bump study]({figs['fd']})")
    w("")
    w("Behaviour near expiry, at zero volatility and at the payoff kink (S = 24,000, sigma = 15% "
      "unless stated):")
    w("")
    L += _table(["case", "T (years)", "sigma", "price", "delta", "gamma", "vega", "theta (per year)"],
                [[x["case"], f"{x['T_years']:.3g}", f"{x['sigma']:g}", _f(x["price"], 6), _f(x["delta"], 6),
                  _f(x["gamma"]), _f(x["vega"]), _f(x["theta"])] for x in gr["limits"]])
    w("")
    w("Away from the kink the Greeks converge smoothly to the deterministic limits (delta -> e^{-qT}, "
      "gamma and vega -> 0). At the kink gamma grows like 1/sqrt(T) (or 1/sigma) and is `NaN` at T = 0 "
      "(or sigma = 0) instead of a misleading finite number. Near expiry at the money, finite inputs "
      "therefore produce very large but correct gamma and theta values.")
    w("")
    w("Theta per calendar day (`theta / 365`) is an instantaneous rate; the realised one-day change "
      "of an ATM call (sigma 15%) differs materially at the shortest maturities:")
    w("")
    L += _table(["days to expiry", "theta / 365 (points)", "V(T - 1 day) - V(T) (points)"],
                [[x["days"], f"{x['theta_per_day']:.3f}", f"{x['one_day_change']:.3f}"]
                 for x in g["theta_day_vs_one_day_change"]])
    w("")


def _binomial_section(b: dict, figs: dict, L: list[str]) -> None:
    w = L.append
    w("### 5.3 Binomial (CRR) convergence")
    w("")
    rows = []
    for n in (10, 25, 50, 100, 200, 500, 1000, 2000):
        e, o = b["by_steps"][str(n)], b["by_steps"][str(n + 1)]
        rows.append([n, _f(e["rmse"]), _f(o["rmse"]), _f(e["max_abs_err"]), _f(o["max_abs_err"]),
                     _f(max(e["max_n_times_abs_err"], o["max_n_times_abs_err"])),
                     _f(e["median_runtime_s"])])
    L += _table(["N", "RMSE (N)", "RMSE (N+1)", "max abs err (N)", "max abs err (N+1)",
                 "max N x abs err", "median runtime (s)"], rows)
    inc = b["abs_error_increases_along_step_list"]
    w("")
    w(f"Errors in index points over the {b['subset_contracts']} subset contracts. `N x |error|` stays "
      "bounded, consistent with O(1/N) convergence. Convergence is **not monotone**: along the step "
      f"list, |error| increased in {inc['increases']} of {inc['comparisons']} consecutive comparisons. "
      "Dense sweep N = 10..400 (30-day calls), sign changes between consecutive N: " +
      "; ".join(f"K/S {x['moneyness']:.2f}: {x['sign_changes']} of {x['pairs']}" for x in b["dense_sweep"]) +
      ". At the money the strike is a terminal node only for even N, so the error alternates sign "
      "with N's parity.")
    w("")
    rows = [[x["steps"], _f(x["rmse"]), _f(x["max_abs_err"]), f"{x['max_abs_err_ticks']:.1f}",
             x["worst_contract"], ", ".join(f"{k}d {_f(v)}" for k, v in x["rmse_by_days"].items())]
            for x in b["grid"]]
    L += _table(["N (full 250-contract grid)", "RMSE (points)", "max abs err", "max err (ticks)",
                 "worst contract", "RMSE by maturity"], rows)
    w("")
    w(f"![Binomial convergence]({figs['binomial']})")
    w("")


def _mc_section(mc: dict, cov: dict, figs: dict, L: list[str]) -> None:
    w = L.append
    w("### 5.4 Monte Carlo convergence")
    w("")
    w(f"{mc['replications']} independent seeds per contract, method and sample size ({mc['seed_scheme']}; "
      f"base seed {mc['base_seed']}; {mc['workers']} worker processes, {mc['wall_seconds']:.0f} s wall). "
      "Equal budget = equal number of payoff evaluations `n` (antithetic uses n/2 normal draws).")
    w("")
    rows = []
    for method in METHOD_ORDER:
        for n in mc["sizes"]:
            atm = _mc_row(mc, "call", 1.0, 30, method)["by_n"][str(n)]
            rows.append([method, f"{n:,}", _f(atm["rmse"]), _f(atm["mean_se"]), _f(atm["bias"]),
                         _pct(atm["coverage"])])
    L += _table(["method", "n", "ATM 30d call RMSE (points)", "mean reported SE", "mean error",
                 "CI coverage (200 runs)"], rows)
    w("")
    sl = mc["rmse_slope"]
    w("Fitted slope of log RMSE on log n (expected -0.5), min / median / max: " +
      "; ".join(f"{m.replace('_', ' ')} {sl[m]['p00']:.3f} / {sl[m]['p50']:.3f} / {sl[m]['p100']:.3f} "
                f"({sl[m]['contracts']} contracts)" for m in sl) + ".")
    w("")
    w("**Exclusion rule for the slope fit (fixed before fitting):** a contract-method pair is excluded "
      "when any of its runs at any n is degenerate - no path finished in the money, or (control "
      "variate) every path did. Such runs contain no draw from the region that determines the price, "
      "so the RMSE at those n reflects whether that region was sampled at all. The excluded pairs, "
      "with the expected number of paths in that region (`n p`; `p = N(w d2)`, or `min(p, 1 - p)` for "
      "the control variate):")
    w("")
    L += _table(["contract", "method", "BSM price (points)", "p", "expected paths at n = 1e3 / 1e4 / 1e5 / 1e6",
                 "degenerate runs by n (of 200)", "fitted slope"],
                [[x["contract"], x["method"], _f(x["bs"]), _f(x["p_region"]),
                  " / ".join(_f(v, 3) for v in x["expected_paths_in_region_by_n"]),
                  str(x["degenerate_runs_by_n"]), _f(x["slope"])] for x in cov["slope_excluded"]])
    w("")
    w("These contracts do not contradict the n^(-1/2) law: the CLT rate is asymptotic and applies once "
      "the expected number of informative paths is large; for the rare-event contracts it is below "
      "one even at n = 1e6, so the sample sizes used are pre-asymptotic for them. Contracts with a "
      "few degenerate runs at n = 1,000 only are excluded by the same rule.")
    w("")
    w(f"![Monte Carlo RMSE]({figs['mc_rmse']})")
    w("")


def _coverage_section(mc: dict, cov: dict, figs: dict, L: list[str]) -> None:
    w = L.append
    w("### 5.5 Confidence-interval coverage")
    w("")
    w(f"Each (method, n) cell has **{cov['runs_per_method_and_n']:,} independent runs** (30 contracts "
      f"x {mc['replications']} seeds). A run is *degenerate* when no path finished in the money or, "
      "for the control variate, every path did: the payoff is then constant or exactly linear in the "
      "control on the sample, the reported SE is zero or ~0 and the CI says nothing. Conditional "
      "coverage = covering CIs / non-degenerate runs; valid-and-covering = covering non-degenerate "
      "CIs / all runs. Wilson 95% intervals in brackets. SE calibration = mean reported SE / "
      "empirical SD of the 200 estimates, median over contracts without degenerate runs.")
    w("")
    rows = []
    for x in cov["table"]:
        rows.append([x["method"], f"{x['n']:,}", f"{x['runs']:,}",
                     f"{x['degenerate_runs']:,} ({_pct(x['degenerate_fraction'])})", f"{x['zero_se_runs']:,}",
                     _cell(x, "conditional_coverage", "conditional_coverage_wilson95"),
                     _cell(x, "valid_and_covering_fraction", "valid_and_covering_wilson95"),
                     _pct(x["unconditional_coverage"]),
                     f"{x['se_calibration_median_mean_se_over_sd']:.3f} "
                     f"[{x['se_calibration_range'][0]:.2f}, {x['se_calibration_range'][1]:.2f}]"])
    L += _table(["method", "n", "runs", "degenerate", "zero-SE runs", "conditional coverage",
                 "valid and covering", "all runs covering", "SE calibration (median [range])"], rows)
    w("")
    w(f"Dependence: {cov['dependence']}.")
    w("")
    rows = [[x["method"], x["expected_paths_in_region"], f"{x['valid_runs']:,}",
             _pct(x["conditional_coverage"]) if x["conditional_coverage"] is not None else "n/a",
             f"[{_pct(x['wilson95'][0])}, {_pct(x['wilson95'][1])}]" if x["wilson95"][0] is not None else "n/a"]
            for x in sorted(cov["by_expected_paths"], key=lambda r: (METHOD_ORDER.index(r["method"]),
                                                                    float(r["expected_paths_in_region"].split("-")[0])))]
    L += _table(["method", "expected paths in active region", "valid runs", "conditional coverage",
                 "Wilson 95%"], rows)
    w("")
    w(f"Active region: {cov['region_definition']}. The normal approximation behind the CI is "
      "unreliable when few paths fall in that region: the payoff distribution is then a point mass "
      "plus a sparse, right-skewed tail, whose sample mean and sample SD are positively correlated "
      "(runs that miss the tail have both a low estimate and a small SE), so the CI misses more often "
      "than nominal. " + _bucket_summary(cov) + " Antithetic SEs use the n/2 pair averages as the independent units (verified by "
      "`test_standard_error_formulas_reproduced_independently`); their calibration ratio above is the "
      "empirical confirmation.")
    w("")
    w(f"![Coverage by expected paths]({figs['coverage']})")
    w("")


def _bucket_summary(cov: dict) -> str:
    rows = cov["by_expected_paths"]
    big = [r for r in rows if r["expected_paths_in_region"] == "1000-inf"]
    small = [r for r in rows if r["expected_paths_in_region"] in ("0-10", "10-100") and r["valid_runs"]]
    ok = [r["method"] for r in big if r["wilson95"][0] <= 0.95 <= r["wilson95"][1]]
    return (f"With >= 1,000 expected paths in the region, the Wilson interval contains 95% for "
            f"{len(ok)} of {len(big)} methods ({', '.join(m.replace('_', ' ') for m in ok)}); with fewer than "
            f"100, conditional coverage is {_pct(min(r['conditional_coverage'] for r in small))} - "
            f"{_pct(max(r['conditional_coverage'] for r in small))}. Below 95% at n = 1,000 (pooled) is "
            "therefore a property of the rare-event and near-degenerate contracts in the subset, not of "
            "the SE formulas.")


def _variance_reduction_section(mc: dict, figs: dict, L: list[str]) -> None:
    from scipy.stats import f as f_dist

    w = L.append
    w("### 5.6 Variance reduction")
    w("")
    rows = [[r["contract"], _f(r["vrf_antithetic"]), _f(r["vrf_control_variate"]),
             _f(r["efficiency_antithetic"]), _f(r["efficiency_control_variate"])]
            for r in sorted(mc["variance_reduction_n100k"], key=lambda r: (r["type"], r["days"], r["moneyness"]))]
    L += _table(["contract (sigma 15%)", "VRF antithetic", "VRF control variate",
                 "efficiency antithetic", "efficiency control variate"], rows)
    vr = mc["variance_reduction_n100k"]
    cv_better = sum(1 for r in vr if r["vrf_control_variate"] and r["vrf_antithetic"]
                    and r["vrf_control_variate"] > r["vrf_antithetic"])
    otm = [r for r in vr if (r["type"] == "call") == (r["moneyness"] > 1)]
    itm = [r for r in vr if (r["type"] == "call") == (r["moneyness"] < 1)]
    med = {(grp, m): float(np.median([r[f"vrf_{m}"] for r in rows_ if r[f"vrf_{m}"]]))
           for grp, rows_ in (("otm", otm), ("itm", itm)) for m in ("antithetic", "control_variate")}
    dof = mc["replications"] - 1
    band = (f_dist.ppf(0.025, dof, dof), f_dist.ppf(0.975, dof, dof))
    vals = [r[f"vrf_{m}"] for r in vr for m in ("antithetic", "control_variate") if r[f"vrf_{m}"]]
    t = mc["serial_timing_atm_30d_call_s"]
    w("")
    w("VRF = Var(standard estimate) / Var(method estimate) across the 200 seeds at n = 100,000 (equal "
      "payoff evaluations); efficiency = VRF / runtime ratio, using serial timings of the ATM 30-day "
      "call (best of 7 interleaved rounds before the worker pool starts; n = 100,000: " +
      ", ".join(f"{m.replace('_', ' ')} {t[m]['100000'] * 1e3:.2f} ms" for m in METHOD_ORDER) + "). "
      f"The control variate beats antithetic sampling on {cv_better} of {len(vr)} contracts. Median "
      f"VRF over the {len(otm)} out-of-the-money contracts: antithetic {_f(med[('otm', 'antithetic')])}, "
      f"control variate {_f(med[('otm', 'control_variate')])}; over the {len(itm)} in-the-money "
      f"contracts: {_f(med[('itm', 'antithetic')])} and {_f(med[('itm', 'control_variate')])}. With "
      f"{mc['replications']} seeds a ratio within [{band[0]:.2f}, {band[1]:.2f}] is not distinguishable "
      f"from 1 (F({dof}, {dof}), independence approximation; the methods share seeds, which makes "
      f"this conservative): {sum(band[0] <= v <= band[1] for v in vals)} of {len(vals)} VRFs fall "
      f"inside, {sum(v < band[0] for v in vals)} significantly below 1. An out-of-the-money payoff is "
      "zero on most paths, hence weakly correlated with S_T and with its antithetic partner. The "
      "largest in-the-money factors come from contracts where almost every path finishes in the "
      "money (payoff nearly linear in the control) and coincide with degenerate runs (section 5.5).")
    w("")
    w(f"![Variance reduction]({figs['vr']})")
    w("")


def _cv_bias_section(cvb: dict, L: list[str]) -> None:
    w = L.append
    w("### 5.7 Control-variate coefficient: in-sample versus pilot versus exact")
    w("")
    w("Four estimators per replication, same seed (paired): " +
      "; ".join(f"`{k}` = {v}" for k, v in cvb["variants"].items()) + f". Contracts: "
      f"{', '.join(cvb['contracts'])}. Replications per n: " +
      ", ".join(f"n = {int(k):,}: {v:,}" for k, v in cvb["replications"].items()) +
      f" ({cvb['seed_scheme']}; {cvb['workers']} workers, {cvb['wall_seconds']:.0f} s wall). "
      f"Note: {cvb['note']}.")
    w("")
    rows = []
    for r in cvb["results"]:
        for name in ("standard", "cv_in_sample", "cv_pilot_10pct", "cv_exact_beta"):
            v = r["variants"][name]
            rows.append([r["contract"] if name == "standard" else "", f"{r['n']:,}" if name == "standard" else "",
                         name, f"{v['mean_error']:+.4g} +/- {v['mean_error_se']:.2g}",
                         f"{v['t_stat']:+.1f}" if v["t_stat"] is not None else "n/a", _f(v["variance"]),
                         _f(v["rmse"]), f"{v['bias_over_sd']:+.4f}" if v["bias_over_sd"] is not None else "n/a",
                         f"{v['mean_reported_se_over_sd']:.3f}", _pct(v["coverage_95"]),
                         f"{v['mean_runtime_s'] * 1e6:.0f}"])
    L += _table(["contract", "n", "estimator", "mean error +/- SE (points)", "t", "variance",
                 "RMSE", "bias / SD", "reported SE / SD", "CI coverage", "mean runtime (us)"], rows)
    w("")
    rows = []
    for r in cvb["results"]:
        a, p = r["paired_cv_in_sample_minus_exact"], r["paired_cv_pilot_10pct_minus_exact"]
        sd = math.sqrt(r["variants"]["cv_exact_beta"]["variance"])
        rows.append([r["contract"], f"{r['n']:,}", f"{a['mean']:+.3g} +/- {a['se']:.2g}", f"{a['t_stat']:+.1f}",
                     f"{a['mean'] / sd:+.4f}", f"{p['mean']:+.3g} +/- {p['se']:.2g}", f"{p['t_stat']:+.1f}",
                     _f(r["variants"]["cv_in_sample"]["rmse"] / r["variants"]["cv_exact_beta"]["rmse"]),
                     _f(r["variants"]["cv_pilot_10pct"]["rmse"] / r["variants"]["cv_exact_beta"]["rmse"])])
    L += _table(["contract", "n", "in-sample - exact (paired mean +/- SE)", "t", "as fraction of one-run SD",
                 "pilot - exact", "t", "RMSE in-sample / exact", "RMSE pilot / exact"], rows)
    signif = [r for r in cvb["results"] if abs(r["paired_cv_in_sample_minus_exact"]["t_stat"]) > 3]
    signs = {np.sign(r["paired_cv_in_sample_minus_exact"]["mean"]) for r in cvb["results"]}
    per_n = {}
    for r in cvb["results"]:
        sd = math.sqrt(r["variants"]["cv_exact_beta"]["variance"])
        frac = abs(r["paired_cv_in_sample_minus_exact"]["mean"]) / sd
        x = per_n.setdefault(r["n"], {"frac": [], "rmse_ins": [], "rmse_pilot": [], "cov_ins": [], "cov_pil": []})
        x["frac"].append(frac)
        x["rmse_ins"].append(r["variants"]["cv_in_sample"]["rmse"] / r["variants"]["cv_exact_beta"]["rmse"])
        x["rmse_pilot"].append(r["variants"]["cv_pilot_10pct"]["rmse"] / r["variants"]["cv_exact_beta"]["rmse"])
        x["cov_ins"].append(r["variants"]["cv_in_sample"]["coverage_95"])
        x["cov_pil"].append(r["variants"]["cv_pilot_10pct"]["coverage_95"])
    ns = sorted(per_n)
    # Rate of decay of |bias| with n, fitted per contract.
    slopes = []
    for c in cvb["contracts"]:
        rs = sorted((r for r in cvb["results"] if r["contract"] == c), key=lambda r: r["n"])
        y = [math.log10(abs(r["paired_cv_in_sample_minus_exact"]["mean"])) for r in rs]
        slopes.append(float(np.polyfit([math.log10(r["n"]) for r in rs], y, 1)[0]))
    w("")
    w(f"**Result.** The paired difference isolates the in-sample bias, because the exact-coefficient "
      f"estimator is unbiased (its own mean error is within "
      f"{max(abs(r['variants']['cv_exact_beta']['t_stat']) for r in cvb['results']):.1f} SE of zero in every "
      f"cell). The in-sample bias is statistically detectable (|t| > 3) in {len(signif)} of "
      f"{len(cvb['results'])} cells, " + ("always of the same sign" if len(signs) == 1 else "of mixed sign") +
      f", and decays like n^({min(slopes):.2f} .. {max(slopes):.2f}) - the O(1/n) rate of the regression "
      "estimator. Its size relative to simulation noise, worst contract per n:")
    w("")
    L += _table(["n", "max |bias| / SD of one run", "bias share of MSE", "RMSE in-sample / exact",
                 "RMSE pilot / exact", "CI coverage in-sample", "CI coverage pilot"],
                [[f"{n:,}", f"{max(per_n[n]['frac']):.4f}", f"{max(per_n[n]['frac']) ** 2:.1e}",
                  f"{min(per_n[n]['rmse_ins']):.4f} .. {max(per_n[n]['rmse_ins']):.4f}",
                  f"{min(per_n[n]['rmse_pilot']):.3f} .. {max(per_n[n]['rmse_pilot']):.3f}",
                  f"{_pct(min(per_n[n]['cov_ins']))} .. {_pct(max(per_n[n]['cov_ins']))}",
                  f"{_pct(min(per_n[n]['cov_pil']))} .. {_pct(max(per_n[n]['cov_pil']))}"] for n in ns])
    w("")
    small = [n for n in ns if max(per_n[n]["frac"]) >= 0.05]
    large = [n for n in ns if max(per_n[n]["frac"]) < 0.05]
    w("**Interpretation.** " + (
        f"At n >= {min(large):,} the bias is below 5% of one run's standard deviation and changes the "
        f"RMSE by at most {100 * (max(max(per_n[n]['rmse_ins']) for n in large) - 1):.2f}%: immaterial for a "
        "single estimate. " if large else "") + (
        f"At n = {', '.join(f'{n:,}' for n in small)} it reaches {max(max(per_n[n]['frac']) for n in small):.0%} "
        "of one SD - small for one estimate but systematic, so it does not average out when many small-n "
        "estimates are pooled. " if small else "") +
      "The pilot variant is unbiased but pays for its smaller main sample and noisier coefficient with a "
      "higher RMSE at every n (table above). Decision: the in-sample estimator stays the default (lowest "
      "RMSE at the sample sizes used, n >= 1,000, where its bias is below 5% of SD); `pilot_samples` is "
      "available where unbiasedness matters, e.g. averaging many small-n runs. Runtimes in the first "
      "table were measured inside a loaded 12-process pool and are only comparable with each other.")
    w("")


def _grid_section(mg: dict, figs: dict, L: list[str]) -> None:
    w = L.append
    w("### 5.8 All three Monte Carlo methods on the 250-contract grid")
    w("")
    rows = []
    for method, x in mg["methods"].items():
        rows.append([method, _pct(x["coverage_95"]), x["coverage_contracts"], x["degenerate_all_otm"],
                     x["degenerate_all_itm_linear"], _f(x["degenerate_max_abs_err_points"]),
                     _f(x["rmse_points"]), _f(x["abs_err_points"]["p100"]),
                     f"{x['abs_err_ticks_max']:.0f}", _f(x["mean_runtime_s"])])
    L += _table(["MC method, n = 100,000, one seed per contract", "95% CI coverage (non-degenerate)",
                 "contracts in coverage", "degenerate: no path ITM", "degenerate: all paths ITM (CV)",
                 "max abs err, degenerate (points)", "RMSE (points)", "max abs err (points)",
                 "max err (ticks)", "mean runtime (s)"], rows)
    w("")
    w(f"{mg['degenerate_note']}.")
    w("")
    w(f"![Accuracy versus runtime]({figs['acc']})")
    w("")


def _performance_section(d: dict, L: list[str]) -> None:
    w = L.append
    tp, ds = d["throughput"], d.get("dataset", {}).get("sources", {})
    w("### 5.9 Performance: what was measured and what was not")
    w("")
    w(f"Hardware and software as listed at the top. Methodology ({tp['method']}). Batch = "
      f"{tp['n']:,} random contracts (K/S 0.8-1.2, 1-90 days, sigma 8-60%, calls and puts); inputs "
      f"{tp['input_bytes'] / 1e6:.0f} MB.")
    w("")
    rows = [["measured: vectorised BSM price", f"{tp['price']['best_seconds']:.3f} s per 1 M",
             f"{tp['price']['per_second'] / 1e6:.1f} M options/s", f"{tp['price']['peak_bytes_per_option']:.0f} B/option"],
            ["measured: vectorised price + 5 Greeks (`greeks()`)", f"{tp['price_and_5_greeks']['best_seconds']:.3f} s per 1 M",
             f"{tp['price_and_5_greeks']['per_second'] / 1e6:.1f} M options/s",
             f"{tp['price_and_5_greeks']['peak_bytes_per_option']:.0f} B/option"]]
    for src, v in ds.items():
        if "skipped" in v:
            continue
        rows.append([f"measured end to end: {src} store, all partitions (read, quality flags, maturity, "
                     "price + 5 Greeks)", f"{v['wall_seconds']:.1f} s wall for {v['iv_candidates']:,} priced rows "
                     f"of {v['rows']:,} read", f"pricing part {v['pricing_seconds']:.2f} s "
                     f"({v['pricing_throughput_per_second'] / 1e6:.1f} M rows/s); Parquet read "
                     f"{v['read_seconds']:.2f} s", "one partition at a time"])
    rows.append(["extrapolated (not measured): price + 5 Greeks for 40.5 M rows from the 1 M batch rate",
                 f"{tp['price_and_5_greeks']['extrapolated_seconds_40_5M']:.1f} s", "linear scaling assumed", "-"])
    rows.append(["implied-volatility solving", "**not implemented** (Phase 4)", "no benchmark exists", "-"])
    L += _table(["quantity", "time", "rate / note", "memory"], rows)
    w("")
    w("The extrapolated figure is a pricing-only lower bound for one evaluation per row; an IV solver "
      "needs several price and vega evaluations per row plus bracketing and failure handling, so no "
      "IV runtime is claimed. Monte Carlo replications ran in a process pool (worker counts in 5.4 "
      "and 5.7); all other timings are single-process. Timings vary with machine load.")
    w("")


def _dataset_section(ds: dict, cen: dict, L: list[str]) -> None:
    w = L.append
    inp = ds["inputs"]
    w("### 5.10 Integration with the canonical NIFTY stores")
    w("")
    w(f"Every `iv_candidate` row of both stores was read partition by partition, given a valuation "
      f"instant (bar label + 1 minute) and a maturity to its point-in-time `expiry_date` at 15:30 IST, "
      f"and priced with all five Greeks using **illustrative constants sigma = {inp['sigma']:.0%}, "
      f"r = {inp['r']:.1%}, q = {inp['q']:.1%}** ({inp['label']}). Vendor IV is not read. Market "
      "closes are shown only to demonstrate extraction; they are not compared with the model.")
    w("")
    rows = []
    keys = [("partitions", "partitions read"), ("rows", "canonical rows"),
            ("iv_candidates", "iv_candidate rows priced"),
            ("iv_candidates_T_zero", "iv_candidates with T = 0 (expiry-day 15:29 bar)"),
            ("realigned_rows_priced_to_expiry_date", "realigned rows priced to point-in-time expiry"),
            ("rows_after_expiry_instant", "canonical rows valued after the expiry instant"),
            ("rows_after_expiry_in_regular_window", "... of which inside the regular window"),
            ("expiry_days", "expiry days in store"),
            ("latest_label_on_expiry_day_ist", "latest bar label on an expiry day (IST)"),
            ("min_T_positive_minutes", "smallest positive T (minutes)"),
            ("max_T_days", "largest T (days)"),
            ("nan_greeks_off_strike", "NaN Greeks other than T = 0 and S = K"),
            ("price_bound_violations", "model prices outside no-arbitrage bounds")]
    srcs = [s for s in ds["sources"] if "skipped" not in ds["sources"][s]]
    for k, lab in keys:
        rows.append([lab] + [_f(ds["sources"][s][k]) if not isinstance(ds["sources"][s][k], str)
                             else ds["sources"][s][k] for s in srcs])
    rows.append(["NaN Greeks (delta/gamma/vega/theta/rho)"] +
                ["/".join(str(ds["sources"][s]["nan_greeks"][g]) for g in GREEK_NAMES) for s in srcs])
    L += _table(["measure"] + srcs, rows)
    w("")
    tot = cen["total"]
    w("**Maturity census (independent recount).** For every `iv_candidate` the signed time to expiry "
      "was recomputed and, separately, the expiry-day 15:29 IST bar was identified from `trade_date`, "
      "`expiry_date` and the IST minute alone (no time arithmetic):")
    w("")
    rows = [[s, f"{v['iv_candidates']:,}", f"{v['T_negative']:,}", f"{v['T_zero']:,}", f"{v['T_positive']:,}",
             f"{v['expiry_day_1529_bars']:,}", f"{v['T_zero_not_expiry_day_1529']:,}",
             f"{v['expiry_day_1529_not_T_zero']:,}"] for s, v in cen["sources"].items() if "skipped" not in v]
    rows.append(["total", f"{tot['iv_candidates']:,}", f"{tot['T_negative']:,}", f"{tot['T_zero']:,}",
                 f"{tot['T_positive']:,}", "", "", ""])
    L += _table(["store", "iv_candidates", "T < 0", "T = 0", "T > 0", "expiry-day 15:29 bars",
                 "T = 0 but not that bar", "that bar but T != 0"], rows)
    w("")
    w(f"Counts reconcile ({'yes' if cen['reconciles'] else '**no**'}): **{tot['T_positive']:,} "
      f"preliminary IV candidates have T > 0**; the {tot['T_zero']:,} with T = 0 are exactly the "
      "expiry-day 15:29 bars, and no candidate is valued after expiry.")
    w("")
    w("Examples (first occurrence in date order; model values use the illustrative inputs):")
    w("")
    rows = []
    for s in srcs:
        for cat, e in ds["sources"][s]["examples"].items():
            rows.append([s, cat, e["valuation_utc"][:16], e["expiry_date"], e["contract_expiry"],
                         f"{e['T_days']:.4f}", e["spot"], e["strike"], e["option_type"],
                         e["market_close"], f"{e['model_price_illustrative']:.2f}",
                         f"{e['delta']:.3f}", _f(e["gamma"]), f"{e['vega_per_vol_point']:.2f}",
                         f"{e['theta_per_day']:.2f}", f"{e['rho_per_rate_point']:.2f}"])
    L += _table(["source", "example", "valued at (UTC)", "expiry_date", "contract_expiry", "T (days)",
                 "spot", "strike", "type", "observed close", "model (illustr.)", "delta", "gamma",
                 "vega/vol pt", "theta/day", "rho/rate pt"], rows)
    w("")


def _reproducibility_section(rep: dict, L: list[str]) -> None:
    w = L.append
    w("### 5.11 Reproducibility")
    w("")
    w(f"The seeded and deterministic sections were re-run and compared leaf by leaf with the stored "
      f"results of the run finished at {rep['compared_with']} (timing fields excluded: "
      f"{', '.join(rep['excluded_keys'])}). The Monte Carlo code was refactored between the two runs "
      "(pilot and fixed-coefficient options added), so this also checks that the refactor left "
      "existing estimators unchanged.")
    w("")
    L += _table(["section", "numeric values compared", "bit-identical", "max abs diff", "max rel diff"],
                [[k, f"{v['numeric_leaves_compared']:,}", f"{v['identical']:,}", _f(v["max_abs_diff"]),
                  _f(v["max_rel_diff"])] for k, v in rep["sections"].items()])
    w("")


def _phase4_section(d: dict, L: list[str]) -> None:
    w = L.append
    pp, gr, cen = d["price_precision"], d["greek_review"], d["maturity_census"]
    srcs = [v for v in d.get("dataset", {}).get("sources", {}).values() if "skipped" not in v]
    priced = sum(v["iv_candidates"] for v in srcs)
    violations = sum(v["price_bound_violations"] for v in srcs)
    realigned = sum(v["realigned_rows_priced_to_expiry_date"] for v in srcs)
    w("## 6. Readiness of the pricing API for an IV solver (review; no solver implemented)")
    w("")
    rows = [["reusable no-arbitrage bounds", "`validation.price_bounds` / `within_bounds`, vectorised; "
             "a price outside them has no BSM IV", f"tests; {violations} violations among {priced:,} model prices"],
            ["vega units", "`greeks()['vega']` is per 1.00 of sigma, matching a solver working in decimal "
             "sigma; per-point conversion only via `vega_per_vol_point`", "QuantLib line 420: difference from "
             f"the full-precision vega {_f(d['benchmarks']['vega_investigation']['abs_diff_full_precision'])}"],
            ["vectorised pricing", "`price` and `greeks(..., which=('price', 'vega'))` broadcast arrays; "
             "one pass shares d1/d2", f"{d['throughput']['price']['per_second'] / 1e6:.1f} M prices/s measured"],
            ["deep ITM / OTM stability", "each price uses its own tail probabilities (no parity subtraction)",
             "; ".join(f"price {k}: max rel err {_f(v['max_rel_err_price'])} ({v['cases']} cases)"
                       for k, v in pp["by_price"].items()) +
             f"; vega >= 1e-6: max rel err {_f(pp['vega_max_rel_err'])} vs 50-digit reference"],
            ["behaviour close to expiry", "price converges to intrinsic; vega -> 0 away from the strike, so "
             "IV is ill-conditioned for short-dated deep ITM/OTM quotes; the solver must test vega and "
             "the distance to the bounds", "limits table in 5.2"],
            ["point-in-time maturity", "`bars_time_to_expiry` reads `expiry_date`, never "
             "`contract_expiry`; bar valued at label + 1 min", f"{realigned:,} realigned rows priced to the "
             "listed expiry; maturity census; dataset tests"],
            ["T <= 0", "T < 0 raises (prices) / refused (`time_to_expiry*`); T = 0 returns intrinsic and "
             "NaN Greeks at the kink; an IV is undefined at T = 0", f"{cen['total']['T_zero']:,} T = 0 "
             f"candidates to exclude, {cen['total']['T_negative']} with T < 0"]]
    L += _table(["requirement", "implementation", "evidence"], rows)
    w("")
    w(f"**Positive-maturity preliminary IV candidates: {cen['total']['T_positive']:,}** "
      f"(= {cen['total']['iv_candidates']:,} - {cen['total']['T_zero']:,} with T = 0 - "
      f"{cen['total']['T_negative']} with T < 0).")
    w("")


def _closing_sections(d: dict, figs: dict, L: list[str]) -> None:
    w = L.append
    b, mc, tp, bm = d["binomial"], d["monte_carlo"], d["throughput"], d["benchmarks"]
    acc = _mc_row(mc, "call", 1.0, 30, "control_variate")["by_n"]
    std = _mc_row(mc, "call", 1.0, 30, "standard")["by_n"]
    tree = next(x for x in b["per_contract"] if x["moneyness"] == 1.0 and x["days"] == 30
                and x["type"] == "call")
    t2000 = next(r for r in tree["rows"] if r["steps"] == 2000)
    w("## 7. Interpretation and computational trade-offs")
    w("")
    w(f"* The closed form agrees with the published values within their rounding (two published "
      f"entries are one unit high, shown by quadrature), with quadrature to "
      f"{_f(bm['quadrature_grid']['max_abs_diff_points'])} points on the grid, and its Greeks with a "
      "50-digit reference to float64 rounding. It is the engine for the IV and hedging phases; the "
      "tree and MC are validation tools here.")
    w(f"* CRR: ATM 30-day call error {_f(abs(t2000['error']))} points at N = 2000 in "
      f"{t2000['runtime_s'] * 1e3:.1f} ms; errors shrink as 1/N with parity-dependent oscillation, so "
      "two adjacent N (or a smoothed tree) are needed before quoting tree accuracy.")
    w(f"* MC: ATM 30-day call RMSE {_f(std['1000000']['rmse'])} (standard) and "
      f"{_f(acc['1000000']['rmse'])} (control variate) points at n = 1e6 "
      f"({std['1000000']['rmse'] / NIFTY_TICK:.0f} and {acc['1000000']['rmse'] / NIFTY_TICK:.0f} ticks), "
      "worse than the tree at N = 2000 at comparable runtime (figure 9). For European payoffs MC is the "
      "least efficient of the three methods.")
    w("* Variance reduction and CI reliability are contract dependent and must be judged across seeds; "
      "both degrade where few paths reach the region that determines the price.")
    w("")
    w("## 8. Limitations")
    w("")
    w("* All experiments use synthetic constant r, q and sigma; nothing here estimates NIFTY rates, "
      "dividend yields or volatilities, and nothing validates BSM against market prices.")
    w("* Calendar-time ACT/365F treats nights, weekends and holidays like trading hours; IVs computed "
      "with it are calendar-time volatilities.")
    w("* The 15:30 IST expiry instant is a convention, not NSE's settlement-price methodology; the "
      "last bar of an expiry day has T = 0 and therefore no IV.")
    w("* Published reference values come from QuantLib's test suite, which cites Haug (1998); the book "
      "itself was not consulted. The 50-digit reference shares the price formula with the "
      "implementation (it removes float64 rounding, not formula risk); formula risk is covered by "
      "the published values and quadrature.")
    w("* MC CIs use the normal approximation and are unreliable when few paths reach the active "
      "region; Wilson intervals treat runs as independent Bernoulli trials (conservative across "
      "heterogeneous contracts; method-level results share seeds).")
    w("* Runtimes are single-machine measurements and vary with load.")
    w("* American exercise, discrete dividends, stochastic volatility and transaction costs are out of scope.")
    w("")
    w("## 9. Implications for the IV and hedging phases")
    w("")
    w("* Use the vectorised BSM price and `greeks()` per trade-date partition; pass `T` from "
      "`conventions.bars_time_to_expiry` (bar end, point-in-time expiry).")
    w("* Exclude T = 0 bars and quotes outside `validation.price_bounds` before solving; guard against "
      "tiny vega (short-dated deep ITM/OTM); report rejection counts by moneyness and DTE.")
    w("* Rates and dividend yields need documented sources (or a parity-implied forward) before any "
      "historical IV is computed; the illustrative constants here must not be reused as estimates.")
    w("* Theta per calendar day from the formula is not the overnight P&L of a 1-2 day option; the "
      "hedging study should revalue rather than extrapolate theta.")
    w("")
    w("## 10. Reproduce")
    w("")
    w("```")
    w("PYTHONPATH=src .venv/bin/python -m pricing.experiments            # full run, ~10 min with 12 workers")
    w("PYTHONPATH=src .venv/bin/python -m pricing.experiments --only reproducibility,benchmarks,greek_review,\\")
    w("    price_precision,coverage,maturity_census,dataset,throughput,cv_bias   # review sections, merged")
    w("PYTHONPATH=src .venv/bin/python -m pricing.report                 # this file + reports/figures/pricing/")
    w(".venv/bin/python -m pytest")
    w("```")
    w("")
    w("Model curves:")
    w("")
    for key in ("prices", "delta", "gamma", "vega", "theta"):
        w(f"![{key}]({figs[key]})")
        w("")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Figures and markdown from the experiment JSON.")
    parser.add_argument("--json", type=Path, default=JSON_PATH)
    parser.add_argument("--out", type=Path, default=MD_PATH)
    args = parser.parse_args(argv)
    d = json.loads(args.json.read_text())
    _style()
    figs = fig_model_curves(d["synthetic_inputs"])
    figs["binomial"] = fig_binomial(d["binomial"])
    figs["mc_rmse"] = fig_mc_rmse(d["monte_carlo"])
    figs["vr"] = fig_variance_reduction(d["monte_carlo"])
    figs["acc"] = fig_accuracy_runtime(d["binomial"], d["monte_carlo"])
    figs["fd"] = fig_fd_study(d["greeks"])
    figs["coverage"] = fig_coverage(d["coverage"])
    args.out.write_text(build_markdown(d, figs))
    print(f"wrote {args.out} and {len(figs)} figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
