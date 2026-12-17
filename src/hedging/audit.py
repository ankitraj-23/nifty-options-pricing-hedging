"""Independent accounting and timing audit of the hedging engine (Phase 5A review, development only).

The P&L identity is documented in :mod:`hedging.identity`.

Run::

    PYTHONPATH=src python -m hedging.audit        # adds "audit" to reports/hedging_review.json
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from . import engine
from .experiment import OUT
from .inspect_path import engine_path
from .identity import discounted_gains_pv
from .ledger import run_ledger
from .market import Market

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = 20261217
AUDIT_BP = 5.0


# ----------------------------------------------------------------------------- sample
def stratified_sample(paths_by_source: dict[str, list[dict]], per_stratum: int, seed: int = SEED):
    """Completed paths: per (source, horizon, exit rule, option type) a seeded random draw, plus
    the first paths with a missed rebalance, expiry truncation, a delayed entry execution and an
    E2 early exit (each source x horizon) so every audited feature is represented."""
    rng = random.Random(seed)
    chosen: dict[str, dict] = {}
    for src, paths in paths_by_source.items():
        comp = [p for p in paths if p["outcome"] == "completed"]
        strata: dict[tuple, list] = {}
        for p in comp:
            strata.setdefault((p["horizon"], p["exit_rule"], p["option_type"]), []).append(p)
        for k, ps in sorted(strata.items()):
            for p in rng.sample(ps, min(per_stratum, len(ps))):
                chosen[(src, p["entry_id"], p["horizon"], p["exit_rule"])] = (src, p, "random")
        feats = {"missed_rebalance": lambda p: (p.get("n_missed_15") or 0) > 0,
                 "expiry_truncated": lambda p: p["truncated_by_expiry"],
                 "delayed_entry_execution": lambda p: p["entry_exec_bar"] - p["entry_bar_decision"] > 1,
                 "e2_early_exit": lambda p: bool(p.get("early_exit"))}
        for name, cond in feats.items():
            for h in engine.HORIZONS:
                ps = sorted((p for p in comp if p["horizon"] == h and cond(p)),
                            key=lambda p: (p["entry_date"], p["entry_id"]))
                for p in ps[:3]:
                    chosen.setdefault((src, p["entry_id"], p["horizon"], p["exit_rule"]), (src, p, name))
    return sorted(chosen.values(), key=lambda x: (x[0], x[1]["entry_date"], x[1]["entry_id"]))


# ----------------------------------------------------------------------------- audit
def _stored(source: str):
    t = pq.read_table(OUT / source / "results.parquet")
    cols = {c: t.column(c).to_numpy(zero_copy_only=False) for c in t.column_names}
    keys = zip(cols["entry_id"], cols["horizon"], cols["exit_rule"], cols["strategy"], cols["scenario"])
    return {k: i for i, k in enumerate(keys)}, cols


def audit(per_stratum: int = 25) -> dict[str, Any]:
    t0 = time.perf_counter()
    paths = {s: pq.read_table(OUT / s / "paths.parquet").to_pylist() for s in ("rahul", "senthil")}
    sample = stratified_sample(paths, per_stratum)
    stored = {s: _stored(s) for s in paths}
    markets = {s: Market(s) for s in paths}
    acc = {"n_ledgers": 0, "max_abs_diff_identity_vs_ledger": 0.0, "max_abs_diff_identity_vs_stored_gross": 0.0,
           "max_abs_diff_identity_vs_stored_net5": 0.0, "max_abs_diff_explicit_vs_linear_net5": 0.0,
           "features": Counter(), "cost_interest": {"n": 0, "max_abs_disc_minus_exit_disc": 0.0,
                                                     "mean_rel_excess_pct": []}}
    tim = {"decisions": 0, "violations": Counter(), "exec_lag": Counter(), "entry_lag": Counter(),
           "exit_lag": Counter(), "iv_source": Counter(), "iv_age": Counter(),
           "async_exposure_entry": [], "async_exposure_exit": [], "sign_violations": 0,
           "fallback_decisions": 0}
    rows = []
    for src, p, label in sample:
        m = markets[src]
        rec = engine_path(src, p["entry_date"], p["rank"], p["option_type"], p["moneyness"], p["horizon"],
                          p["exit_rule"], market=m)
        ep = rec["path"]
        assert ep["outcome"] == "completed" and ep["P1"] == p["P1"], (src, p["entry_id"])
        idx, cols = stored[src]
        worst = 0.0
        for s, by in rec["results"].items():
            for sc in by:
                ev = by[sc]["events"]          # the engine's own event arrays (keep_events=True)
                tt = (np.asarray(ev["mins"], float) - ev["mins"][0]) / engine.MIN_PER_YEAR
                for bp in (0.0, AUDIT_BP):
                    idn = discounted_gains_pv(tt, ev["spot"], ev["hedge"], p["P0"], p["P1"], ev["rates"],
                                              ev["q"], bp)
                    led = run_ledger(tt, ev["spot"], ev["hedge"], p["P0"], p["P1"], ev["rates"], ev["q"], bp)
                    d1 = abs(idn["pv"] - led["net_pv"])
                    acc["max_abs_diff_identity_vs_ledger"] = max(acc["max_abs_diff_identity_vs_ledger"], d1)
                    worst = max(worst, d1)
                    i = idx[(p["entry_id"], p["horizon"], p["exit_rule"], s, sc)]
                    g, disc, tfv = cols["gross"][i], cols["discount"][i], cols["turnover_fv"][i]
                    if bp == 0.0:
                        d2 = abs(idn["pv"] - g * disc)
                        acc["max_abs_diff_identity_vs_stored_gross"] = max(acc["max_abs_diff_identity_vs_stored_gross"], d2)
                    else:
                        d3 = abs(idn["pv"] - (g - bp * 1e-4 * tfv) * disc)
                        acc["max_abs_diff_identity_vs_stored_net5"] = max(acc["max_abs_diff_identity_vs_stored_net5"], d3)
                        d4 = abs(led["net_pv"] - (led["gross_pv"] - bp * 1e-4 * led["turnover_fv"] * led["discount"]))
                        acc["max_abs_diff_explicit_vs_linear_net5"] = max(acc["max_abs_diff_explicit_vs_linear_net5"], d4)
                        if idn["cost_pv"] > 0:
                            ci = acc["cost_interest"]
                            ci["n"] += 1
                            ci["max_abs_disc_minus_exit_disc"] = max(
                                ci["max_abs_disc_minus_exit_disc"], abs(idn["cost_pv"] - idn["cost_discounted_from_exit"]))
                            ci["mean_rel_excess_pct"].append(100 * (idn["cost_pv"] / idn["cost_discounted_from_exit"] - 1))
                    acc["n_ledgers"] += 1
                f = acc["features"]
                if min(ev["hedge"]) < 0:
                    f["negative_hedge_quantity"] += 1
                if max(ev["hedge"]) > 0:
                    f["positive_hedge_quantity"] += 1
                if any(x != 0 for x in ev["rates"]):
                    f["nonzero_financing"] += 1
                if ev["q"] is not None and any(abs(x) > 1e-6 for x in ev["q"]):
                    f["nonzero_carry"] += 1
                if rec["results"][s][sc]["missed"] > 0:
                    f["missed_rebalance"] += 1
                if ep["truncated_by_expiry"]:
                    f["expiry_shortened"] += 1
                if ep.get("early_exit"):
                    f["e2_early_exit"] += 1
                if ep["n_days"] > 1:
                    f["overnight_or_weekend_interest"] += 1
        rows.append({"source": src, "entry_id": p["entry_id"], "horizon": p["horizon"], "exit_rule": p["exit_rule"],
                     "label": label, "max_abs_diff": worst})
        _timing(tim, m, rec, p)
    ci = acc["cost_interest"]
    rel = np.array(ci.pop("mean_rel_excess_pct"))
    ci["mean_rel_excess_pct"] = float(rel.mean()) if rel.size else None
    ci["max_rel_excess_pct"] = float(rel.max()) if rel.size else None
    acc["features"] = dict(acc["features"])
    acc["labels"] = dict(Counter(r["label"] for r in rows))
    acc["n_paths"] = len(rows)
    acc["by_source"] = dict(Counter(r["source"] for r in rows))
    acc["by_horizon"] = {str(k): v for k, v in sorted(Counter(r["horizon"] for r in rows).items())}
    acc["by_exit_rule"] = dict(Counter(r["exit_rule"] for r in rows))
    for k in ("async_exposure_entry", "async_exposure_exit"):
        v = np.array(tim[k])
        tim[k] = {"n_paths": int(v.size), "n_delayed_beyond_first_bar": int(np.sum(v > 0)),
                  "mean_points": float(v.mean()) if v.size else None,
                  "p99_points": float(np.percentile(v, 99)) if v.size else None,
                  "max_points": float(v.max()) if v.size else None}
    dv = tim.pop("delta_variant_abs_diff", {})
    tim["delta_variant_abs_diff"] = {k: {"n": len(v), "mean": float(np.mean(v)), "p99": float(np.percentile(v, 99)),
                                         "max": float(np.max(v))} for k, v in dv.items() if v}
    for k in ("violations", "exec_lag", "entry_lag", "exit_lag", "iv_source", "iv_age"):
        tim[k] = {str(a): b for a, b in sorted(tim[k].items())}
    return {"accounting": acc, "timing": tim, "seconds": round(time.perf_counter() - t0, 1),
            "per_stratum": per_stratum, "seed": SEED, "cost_bp_checked": [0.0, AUDIT_BP]}


def _timing(tim, market: Market, rec: dict, p: dict) -> None:
    """Chronological checks on the engine's own event records (see the review report)."""
    ep = rec["path"]
    key = (int(ep["contract_expiry"]), float(ep["strike"]), ep["option_type"] == "CE")
    day0 = ep["entry_date"]
    dd0 = market.get(day0)
    e = rec["entry_decision"]
    g0, k0 = ep["entry_bar_decision"], ep["entry_exec_bar"]
    v = tim["violations"]
    tim["entry_lag"][k0 - g0] += 1
    if not (g0 < k0 <= g0 + engine.EXEC_WINDOW):
        v["entry_exec_outside_window"] += 1
    c0 = dd0.contracts[key]
    if not (c0.traded[k0] and np.isfinite(dd0.spot[k0])):
        v["entry_legs_not_on_one_traded_bar"] += 1
    if c0.close[k0] != ep["P0"] or dd0.spot[k0] != ep["S0"]:
        v["entry_prices_not_from_exec_bar"] += 1
    if not (0 <= e.iv_age <= engine.IV_MAX_AGE):
        v["entry_iv_age"] += 1
    sign = -1 if key[2] else 1          # hedge quantity: short index for calls, long for puts
    for d in [e] + rec["decisions"]:
        if d.status == "ok":
            tim["decisions"] += 1
            tim["iv_source"][d.iv_source] += 1
            tim["iv_age"][d.iv_age] += 1
            if not (0 <= d.iv_age <= engine.IV_MAX_AGE):
                v["iv_row_after_decision_or_too_old"] += 1
            if d is not e:
                tim["exec_lag"][d.exec_bar - d.g] += 1
                if not (d.g < d.exec_bar <= d.g + engine.EXEC_WINDOW):
                    v["rebalance_exec_outside_window"] += 1
            for var in ("primary", "updated", "additive", "updated_tt"):
                x = d.targets[var]
                if x * sign < -1e-12 or abs(x) > 1.05:
                    tim["sign_violations"] += 1
            dv = tim.setdefault("delta_variant_abs_diff", {"updated_tt_vs_updated": [], "updated_vs_primary": [],
                                                           "additive_vs_primary": [], "age0_updated_tt_vs_primary": []})
            dv["updated_tt_vs_updated"].append(abs(d.targets["updated_tt"] - d.targets["updated"]))
            dv["updated_vs_primary"].append(abs(d.targets["updated"] - d.targets["primary"]))
            dv["additive_vs_primary"].append(abs(d.targets["additive"] - d.targets["primary"]))
            if d.iv_age == 0:
                dv["age0_updated_tt_vs_primary"].append(abs(d.targets["updated_tt"] - d.targets["primary"]))
        elif d.status == "stale_iv_skip" and "fallback" in d.targets:
            tim["fallback_decisions"] += 1
            if d.iv_age <= engine.IV_MAX_AGE:
                v["fallback_row_not_stale"] += 1
    # exit: decision grid point and execution bar on the exit day
    exit_day = ep["exit_date"]
    ddx = market.get(exit_day)
    kx = ep["exit_exec_bar"]
    cands = [g for g in range(0, 361, 15) if g < kx <= g + engine.EXEC_WINDOW]
    gx = max(cands) if cands else None
    if gx is None:
        v["exit_exec_outside_window"] += 1
    else:
        tim["exit_lag"][kx - gx] += 1
    cx = ddx.contracts[key]
    if not (cx.traded[kx] and np.isfinite(ddx.spot[kx])) or cx.close[kx] != ep["P1"] or ddx.spot[kx] != ep["S1"]:
        v["exit_legs_not_on_one_traded_bar"] += 1
    # exposure had the hedge leg traded at the first bar after the decision while the option
    # waited for its first traded bar: |delta| x |S_k - S_{g+1}| (points per option unit)
    delta0 = abs(ep["entry_delta"])
    s_first = dd0.spot[g0 + 1]
    tim["async_exposure_entry"].append(delta0 * abs(ep["S0"] - s_first) if np.isfinite(s_first) else 0.0)
    if gx is not None:
        hedge_before_exit = _last_hedge(rec)
        s1 = ddx.spot[gx + 1]
        tim["async_exposure_exit"].append(abs(hedge_before_exit) * abs(ep["S1"] - s1) if np.isfinite(s1) else 0.0)


def _last_hedge(rec) -> float:
    ev = rec["results"]["15min"]["baseline"]["events"]
    return ev["hedge"][-2]


def main() -> int:
    res = audit()
    from .review import merge
    merge("audit", res)
    print(json.dumps({k: v for k, v in res.items()}, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
