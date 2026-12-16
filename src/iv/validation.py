"""Synthetic validation of the implied-volatility solver (known volatility).

Run::

    PYTHONPATH=src python -m iv.validation      # -> reports/iv_solver_validation.json

All inputs are synthetic and labelled: NIFTY-scale spot 24,000 plus a 100
scale, rates -1% .. 10%, dividend yields 0 .. 4%, maturities from one minute
to two years, volatilities 1% .. 500%, log-moneyness to +/-8 standard
deviations.  Prices are generated with the Phase-3 BSM engine; the solver sees
only ``(price, F, K, T, D)``.

Sections
--------
* ``grid``: IV -> price -> IV over the full grid, classified by solver status;
  price residuals; Newton iterations; Brent use.
* ``brent_only``: the same grid solved by Brent alone (Newton disabled);
  agreement with the Newton results.
* ``reference``: a 50-digit mpmath reference (independent Black-76 formula
  and bisection) for a stratified subset.
* ``boundaries``: prices at / beyond the no-arbitrage bounds, zero maturity,
  invalid inputs, tiny vega, outside-bracket prices.
* ``scalar_vs_vector``: element-wise scalar calls vs one vectorised call.
* ``total_std_invariance``: the same normalised price at T and 4T.
* ``tick``: IV uncertainty from a +/- half-tick (0.025 point) price change on a
  NIFTY grid -- the market-resolution floor, compared with solver accuracy.
* ``performance``: vectorised throughput on 1,000,000 random contracts.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from pricing.black_scholes import price as bsm_price
from pricing.conventions import NIFTY_TICK

from .solver import (METHOD_NAMES, STATUS, STATUS_NAMES, bounds, implied_vol,
                     implied_vol_scalar, price_noise)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "reports/iv_solver_validation.json"
MINUTE = 1.0 / (365.0 * 1440.0)
T_GRID = (MINUTE, 15 * MINUTE, 60 * MINUTE, 1 / 365, 7 / 365, 30 / 365, 90 / 365, 1.0, 2.0)
SIGMA_GRID = (0.01, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00, 5.00)
R_GRID = (-0.01, 0.0, 0.065, 0.10)
Q_GRID = (0.0, 0.012, 0.04)
Z_GRID = (-8.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0)   # ln(K/F) / (sigma sqrt T)
S_GRID = (24000.0, 100.0)


def _q(x, qs=(0, 50, 90, 99, 100)) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {f"p{q:g}": float(np.percentile(x, q)) for q in qs}


def make_grid() -> dict:
    rows = list(itertools.product(S_GRID, T_GRID, SIGMA_GRID, R_GRID, Q_GRID, Z_GRID, (True, False)))
    S, T, sig, r, q, z, call = (np.array(c) for c in zip(*rows))
    F = S * np.exp((r - q) * T)
    K = F * np.exp(z * sig * np.sqrt(T))
    D = np.exp(-r * T)
    p = bsm_price(S, K, T, r, q, sig, np.where(call, "CE", "PE"))
    return {"S": S, "T": T, "sigma": sig, "r": r, "q": q, "z": z, "call": call, "F": F, "K": K,
            "D": D, "price": p}


def classify(g: dict, out: dict) -> dict:
    """Outcome classes: recovered, at-bound (price equals a bound in float64), vega-limited, other."""
    st = out["status"]
    lower, upper = bounds(g["F"], g["K"], g["D"], g["call"])
    # At a bound within float64 noise (64 ulps of the largest price term): no information.
    floor = 64 * np.finfo(float).eps * g["D"] * np.maximum(g["F"], g["K"])
    at_bound = (g["price"] - lower <= floor) | (upper - g["price"] <= floor) | (g["price"] <= 0)
    err = np.abs(out["iv"] - g["sigma"])
    conv = st == STATUS["converged"]
    res = {
        "cases": int(st.size),
        "status_counts": {STATUS_NAMES[c]: int((st == c).sum()) for c in np.unique(st)},
        "method_counts_converged": {METHOD_NAMES[m]: int(((out["method"] == m) & conv).sum())
                                    for m in (1, 2)},
        "price_within_float64_noise_of_or_beyond_bound": int(at_bound.sum()),
        "non_converged_not_explained": int((~conv & ~at_bound & (st != STATUS["vega_too_small"])).sum()),
        "abs_sigma_error_converged": _q(err[conv]),
        "rel_price_residual_converged": _q(np.abs(out["residual"][conv]) / g["price"][conv]),
        "abs_price_residual_converged": _q(np.abs(out["residual"][conv])),
        "newton_iterations": {
            "quantiles": _q(out["iterations"][conv & (out["method"] == 1)]),
            "histogram": np.bincount(out["iterations"][conv & (out["method"] == 1)].astype(int)).tolist(),
        },
        "converged_share_of_solvable": float(conv.sum() / max(1, (~at_bound).sum())),
    }
    vts = st == STATUS["vega_too_small"]
    if vts.any():
        # Is sigma really unidentified?  Volatility resolution = float64 price noise / vega at
        # the TRUE sigma, and the share of cases where a full 1-vol-point change of sigma moves
        # the price by less than that noise.
        args = (g["F"][vts], g["K"][vts], g["T"][vts], g["D"][vts])
        noise = price_noise(*args, g["sigma"][vts], g["call"][vts])
        kind = np.where(g["call"][vts], "CE", "PE")
        p_up = bsm_price(g["S"][vts], g["K"][vts], g["T"][vts], g["r"][vts], g["q"][vts],
                         g["sigma"][vts] + 0.01, kind)
        res["vega_too_small"] = {
            "cases": int(vts.sum()),
            "true_sigma_noise_over_vega": _q(noise / np.maximum(out["vega"][vts], 1e-300)),
            "price_change_for_plus_1_vol_point_over_noise": _q(np.abs(p_up - g["price"][vts]) / noise),
            "share_where_1_vol_point_is_below_noise": float(np.mean(np.abs(p_up - g["price"][vts]) <= noise)),
            "z_counts": {f"{z:g}": int((g["z"][vts] == z).sum()) for z in np.unique(g["z"][vts])},
        }
    # error by stratum (converged only)
    by = {}
    for name, key in (("T_years", "T"), ("sigma", "sigma"), ("z", "z")):
        by[name] = {f"{v:.6g}": {"n": int((conv & (g[key] == v)).sum()),
                                  "max_abs_sigma_error": float(np.max(err[conv & (g[key] == v)]))
                                  if (conv & (g[key] == v)).any() else None,
                                  "converged_share": float(np.mean(conv[g[key] == v]))}
                    for v in np.unique(g[key])}
    res["by_stratum"] = by
    return res


def mp_reference(g: dict, idx: np.ndarray, dps: int = 50) -> dict:
    """Independent 50-digit Black-76 price and bisection IV for a subset."""
    import mpmath as mp

    mp.mp.dps = dps

    def black(F, K, D, v, call):
        d1 = mp.log(F / K) / v + v / 2
        d2 = d1 - v
        ncdf = lambda x: mp.ncdf(x)  # noqa: E731
        return D * (F * ncdf(d1) - K * ncdf(d2)) if call else D * (K * ncdf(-d2) - F * ncdf(-d1))

    out = implied_vol(g["price"][idx], g["F"][idx], g["K"][idx], g["T"][idx], g["D"][idx],
                      g["call"][idx])
    errs, price_errs, solver_vs_ref = [], [], []
    for n, i in enumerate(idx):
        F, K, D, T = (mp.mpf(float(g[k][i])) for k in ("F", "K", "D", "T"))
        call = bool(g["call"][i])
        target = mp.mpf(float(g["price"][i]))       # the float64 market price, taken as exact
        sqT = mp.sqrt(T)
        lo, hi = mp.mpf("1e-6"), mp.mpf(20)
        for _ in range(200):                         # bisection: no derivative, no float64
            mid = (lo + hi) / 2
            if black(F, K, D, mid * sqT, call) < target:
                lo = mid
            else:
                hi = mid
        ref_iv = (lo + hi) / 2
        exact_price = black(F, K, D, mp.mpf(float(g["sigma"][i])) * sqT, call)
        price_errs.append(float(abs(exact_price - target) / exact_price))
        errs.append(float(abs(ref_iv - mp.mpf(float(g["sigma"][i])))))
        if out["status"][n] == STATUS["converged"]:
            solver_vs_ref.append(float(abs(mp.mpf(float(out["iv"][n])) - ref_iv)))
    return {"cases": int(idx.size), "dps": dps,
            "converged": int((out["status"] == STATUS["converged"]).sum()),
            "abs_solver_minus_reference_iv": _q(solver_vs_ref),
            "abs_reference_iv_minus_true_sigma": _q(errs),
            "rel_float64_input_price_error_vs_50digit": _q(price_errs),
            "note": "reference IV = 200 bisection steps of a 50-digit Black-76 price on the "
                    "float64 input price; differences from the true sigma measure the "
                    "information lost when the price is rounded to float64"}


def boundaries() -> dict:
    F, K, T, D = 24000.0, 24000.0, 7 / 365, float(np.exp(-0.065 * 7 / 365))
    lo_c, up_c = bounds(F, K - 500, D, True)
    lo_p, up_p = bounds(F, K + 500, D, False)
    cases = {
        "call_at_lower_bound": (lo_c, F, K - 500, T, D, "CE"),
        "call_below_lower_bound": (lo_c - 0.05, F, K - 500, T, D, "CE"),
        "call_at_upper_bound": (up_c, F, K - 500, T, D, "CE"),
        "call_above_upper_bound": (up_c + 1, F, K - 500, T, D, "CE"),
        "put_at_lower_bound": (lo_p, F, K + 500, T, D, "PE"),
        "put_above_upper_bound": (up_p + 1, F, K + 500, T, D, "PE"),
        "zero_maturity": (10.0, F, K, 0.0, 1.0, "CE"),
        "negative_maturity": (10.0, F, K, -1e-3, 1.0, "CE"),
        "nan_price": (np.nan, F, K, T, D, "CE"),
        "inf_price": (np.inf, F, K, T, D, "CE"),
        "zero_price": (0.0, F, K, T, D, "CE"),
        "negative_price": (-1.0, F, K, T, D, "CE"),
        "nan_forward": (10.0, np.nan, K, T, D, "CE"),
        "zero_strike": (10.0, F, 0.0, T, D, "CE"),
        "zero_discount": (10.0, F, K, T, 0.0, "CE"),
        "deep_otm_tick_price_1min": (0.05, F, K * 1.05, MINUTE, 1.0, "CE"),
        "atm_tiny_price_below_sigma_min": (1e-6, F, K, 30 / 365, D, "CE"),
        "deep_itm_time_value_1e-9": (D * 5000 + 1e-9, F, K - 5000, 7 / 365, D, "CE"),
    }
    out = {}
    for name, args in cases.items():
        res = implied_vol_scalar(*args)
        out[name] = {"status": STATUS_NAMES[res["status"]], "iv": res["iv"],
                     "method": METHOD_NAMES[res["method"]]}
    return out


def tick_study() -> dict:
    """Half-tick IV interval on a NIFTY grid (true sigma known)."""
    S, r, q = 24000.0, 0.065, 0.012
    h = NIFTY_TICK / 2
    rows = []
    for T in (1 / 365 / 6.25, 1 / 365, 2 / 365, 7 / 365, 30 / 365, 90 / 365):
        for sig in (0.10, 0.15, 0.25):
            for k in (-0.10, -0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05):
                F = S * np.exp((r - q) * T)
                K = F * np.exp(k)
                D = np.exp(-r * T)
                call = k >= 0                          # OTM side
                p = bsm_price(S, K, T, r, q, sig, "CE" if call else "PE")
                p_tick = max(round(p / NIFTY_TICK) * NIFTY_TICK, NIFTY_TICK)
                res = implied_vol(np.array([p_tick - h, p_tick, p_tick + h]), F, K, T, D, call)
                ivs = np.where(res["status"] == STATUS["converged"], res["iv"], np.nan)
                if res["status"][0] in (STATUS["below_lower_bound"], STATUS["below_bracket"]):
                    ivs[0] = 0.0
                vega = float(res["vega"][1]) if np.isfinite(res["vega"][1]) else float("nan")
                rows.append({"T_days": T * 365, "sigma": sig, "k": k, "model_price": float(p),
                             "tick_price": p_tick, "iv_at_tick_price": float(ivs[1]),
                             "rounding_iv_error": float(ivs[1] - sig),
                             "halftick_width": float(ivs[2] - ivs[0]),
                             "linear_halftick_width": 2 * h / vega if vega > 0 else None,
                             "vega": vega})
    return {"half_tick_points": h, "rows": rows,
            "note": "synthetic, labelled: S=24000, r=6.5%, q=1.2%; OTM side; prices rounded "
                    "to the 0.05 tick (floored at one tick)"}


def performance(n: int = 1_000_000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    T = rng.uniform(1 / 365, 60 / 365, n)
    sig = rng.uniform(0.08, 0.6, n)
    z = rng.normal(0, 1.2, n)
    F = 24000.0
    K = F * np.exp(z * sig * np.sqrt(T))
    D = np.exp(-0.065 * T)
    call = z >= 0
    p = bsm_price(F, K, T, 0.065, 0.065, sig, np.where(call, "CE", "PE"))
    t0 = time.perf_counter()
    out = implied_vol(p, F, K, T, D, call)
    secs = time.perf_counter() - t0
    conv = out["status"] == STATUS["converged"]
    return {"n": n, "seconds": round(secs, 3), "per_second": round(n / secs),
            "converged": int(conv.sum()), "brent": int(((out["method"] == 2) & conv).sum()),
            "max_abs_sigma_error": float(np.max(np.abs(out["iv"][conv] - sig[conv]))),
            "seed": seed, "note": "OTM-side contracts, 1-60 days, sigma 8-60%, z ~ N(0, 1.2)"}


def run() -> dict:
    started = time.perf_counter()
    g = make_grid()
    out = implied_vol(g["price"], g["F"], g["K"], g["T"], g["D"], g["call"])
    grid = classify(g, out)
    brent = implied_vol(g["price"], g["F"], g["K"], g["T"], g["D"], g["call"], use_newton=False)
    both = (out["status"] == STATUS["converged"]) & (brent["status"] == STATUS["converged"])
    brent_only = classify(g, brent)
    brent_only["max_abs_newton_minus_brent_iv"] = float(np.max(np.abs(out["iv"][both] - brent["iv"][both])))
    brent_only["status_agreement_share"] = float(np.mean(out["status"] == brent["status"]))

    rng = np.random.default_rng(2026)
    conv_idx = np.flatnonzero(out["status"] == STATUS["converged"])
    ref_idx = np.sort(rng.choice(conv_idx, 300, replace=False))
    reference = mp_reference(g, ref_idx)

    # scalar vs vector
    sub = np.sort(rng.choice(g["price"].size, 400, replace=False))
    vec = implied_vol(g["price"][sub], g["F"][sub], g["K"][sub], g["T"][sub], g["D"][sub], g["call"][sub])
    sc = [implied_vol_scalar(g["price"][i], g["F"][i], g["K"][i], g["T"][i], g["D"][i],
                             "CE" if g["call"][i] else "PE") for i in sub]
    sc_iv = np.array([s["iv"] for s in sc], float)
    sc_st = np.array([s["status"] for s in sc])
    same_nan = np.isnan(sc_iv) == np.isnan(vec["iv"])
    scalar_vs_vector = {"cases": int(sub.size), "status_identical": bool(np.all(sc_st == vec["status"])),
                        "nan_pattern_identical": bool(np.all(same_nan)),
                        "max_abs_iv_difference": float(np.nanmax(np.abs(sc_iv - vec["iv"])))}

    # total-std invariance: same normalised price, T and 4T
    sel = conv_idx[rng.choice(conv_idx.size, 2000, replace=False)]
    a = implied_vol(g["price"][sel], g["F"][sel], g["K"][sel], g["T"][sel], g["D"][sel], g["call"][sel])
    b = implied_vol(g["price"][sel], g["F"][sel], g["K"][sel], 4 * g["T"][sel], g["D"][sel], g["call"][sel])
    ok = (a["status"] == 0) & (b["status"] == 0)
    inv = {"cases": int(sel.size), "both_converged": int(ok.sum()),
           "max_abs_diff_sigma_sqrtT": float(np.max(np.abs(a["iv"][ok] * np.sqrt(g["T"][sel][ok])
                                                          - b["iv"][ok] * np.sqrt(4 * g["T"][sel][ok])))),
           "iterations_identical_share": float(np.mean(a["iterations"][ok] == b["iterations"][ok]))}

    payload = {
        "inputs_note": "synthetic, labelled; no market data",
        "grid_axes": {"S": S_GRID, "T_years": T_GRID, "sigma": SIGMA_GRID, "r": R_GRID, "q": Q_GRID,
                      "z": Z_GRID, "types": ["CE", "PE"]},
        "grid": grid,
        "brent_only": brent_only,
        "reference": reference,
        "boundaries": boundaries(),
        "scalar_vs_vector": scalar_vs_vector,
        "total_std_invariance": inv,
        "tick": tick_study(),
        "performance": performance(),
        "solver_constants": {k: v for k, v in __import__("iv.solver", fromlist=["x"]).__dict__.items()
                             if k.isupper() and isinstance(v, (int, float))},
    }
    payload["runtime_seconds"] = round(time.perf_counter() - started, 1)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args(argv)
    payload = run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1, default=float) + "\n")
    g = payload["grid"]
    print(f"grid {g['cases']} cases: {g['status_counts']}; unexplained failures "
          f"{g['non_converged_not_explained']}; max |sigma err| {g['abs_sigma_error_converged']['p100']:.2e}; "
          f"ref max |solver-ref| {payload['reference']['abs_solver_minus_reference_iv'].get('p100')}; "
          f"{payload['performance']['per_second']:,}/s; {payload['runtime_seconds']} s")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
