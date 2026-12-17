"""Phase 5A methodological review analyses on the development results (development data only).

Everything here is computed from the stored development paths and ledgers
(``data/derived/hedging/<source>``); nothing reads a holdout date (``hedging.stats.load`` asserts
it).  All analyses are **additional development analysis** defined during the review, after the
Phase 5A results had been seen; none changes the frozen primary design.

Run::

    PYTHONPATH=src python -m hedging.review       # writes reports/hedging_review.json (sections)
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from . import engine, stats
from .experiment import OUT
from .market import official_calendar, official_trading_days

REPO_ROOT = Path(__file__).resolve().parents[2]
REVIEW_JSON = REPO_ROOT / "reports/hedging_review.json"
CONFIGS_PER_DAY = len(engine.RANKS) * 2 * len(engine.MONEYNESS) * len(engine.HORIZONS)   # 72
BUDGET_DAY = date(2026, 2, 1)
r6 = stats.r6


def _load(source):
    paths, res = stats.load(source)
    idx, cols = stats.result_index(res)
    return paths, idx, cols


# ----------------------------------------------------------------------------- 1. sample
def sample_reconciliation(source: str, paths: list[dict]) -> dict:
    """Potential configurations -> every exclusion category -> terminal outcomes (baseline rule)."""
    base = [p for p in paths if p["exit_rule"] == "baseline"]
    dev_days = official_trading_days(source)
    entry_days = sorted({p["entry_date"] for p in base})
    out: dict[str, Any] = {"official_development_days": len(dev_days),
                           "configurations_per_day": CONFIGS_PER_DAY,
                           "configuration_definition": "3 expiry ranks x CE/PE x ATM/OTM/ITM x 4 horizons",
                           "potential_configurations": len(dev_days) * CONFIGS_PER_DAY,
                           "path_rows": len(base)}
    oc = Counter(p["outcome"] for p in base)
    rs = Counter((p["outcome"], p["reason"]) for p in base)
    no_entry_days = defaultdict(Counter)
    for p in base:
        if p["outcome"] == "no_entry":
            no_entry_days[p["entry_date"].isoformat()][p["reason"]] += 1
    selected = len(base) - oc["no_entry"]
    boundary = oc["excluded_holdout_crossing"] + oc["excluded_sample_end"]
    comp = [p for p in base if p["outcome"] == "completed"]
    out["waterfall"] = [
        {"step": "potential configurations (official development days x 72)", "n": len(dev_days) * CONFIGS_PER_DAY},
        {"step": "no contract selected (no_entry)", "n": -oc["no_entry"],
         "by_reason": {r: c for (o, r), c in sorted(rs.items()) if o == "no_entry"}},
        {"step": "selected (contract known at entry)", "n": selected},
        {"step": "excluded at dataset boundary (holdout crossing / sample end)", "n": -boundary,
         "by_reason": {"excluded_holdout_crossing": oc["excluded_holdout_crossing"],
                       "excluded_sample_end": oc["excluded_sample_end"]}},
        {"step": "in-sample selected", "n": selected - boundary},
        {"step": "not initiated", "n": -oc["eligible_not_initiated"],
         "by_reason": {r: c for (o, r), c in sorted(rs.items()) if o == "eligible_not_initiated"}},
        {"step": "initiated", "n": oc["completed"] + oc["broken"]},
        {"step": "broken (no exit execution; no P&L)", "n": -oc["broken"],
         "by_reason": {r: c for (o, r), c in sorted(rs.items()) if o == "broken"}},
        {"step": "completed", "n": oc["completed"]},
        {"step": "  of which full planned horizon", "n": sum(1 for p in comp if not p["truncated_by_expiry"])},
        {"step": "  of which shortened by expiry (known at entry)", "n": sum(1 for p in comp if p["truncated_by_expiry"])},
        {"step": "  of which clean (no missed 15-min rebalance)", "n": sum(1 for p in comp if p["clean"])},
    ]
    out["identity_holds"] = (len(dev_days) * CONFIGS_PER_DAY == len(base) and
                             selected - boundary - oc["eligible_not_initiated"] == oc["completed"] + oc["broken"])
    out["no_entry_by_day"] = {d: dict(c) for d, c in sorted(no_entry_days.items())}
    out["entry_days_with_any_selection"] = len({p["entry_date"] for p in base if p["outcome"] != "no_entry"})
    # economically distinct positions and independent dates
    init = [p for p in base if p["outcome"] in ("completed", "broken")]
    contracts = {(p["entry_date"], p["contract_expiry"], p["strike"], p["option_type"]) for p in init}
    strikes = {(p["entry_date"], p["contract_expiry"], p["strike"]) for p in init}
    out["distinct"] = {
        "initiated_path_rows": len(init),
        "distinct_entry_positions (date x contract; horizons share one position)": len(contracts),
        "distinct_entry_strikes (date x expiry x strike; CE and PE at one strike are near-parity "
        "replicas once hedged)": len(strikes),
        "distinct_entry_dates": len({p["entry_date"] for p in init}),
        "note": "The 4 horizons of one entry share the same position and its first days; consecutive "
                "entries' multi-day windows overlap; strategies are evaluated on identical paths. None "
                "of these are independent observations; the bootstrap resamples blocks of entry dates.",
    }
    return out


def special_days(source: str) -> dict:
    """Official days without data or without an entry-bar spot (exceptional sessions)."""
    from .market import Market
    m = Market(source)
    missing = [d.isoformat() for d in m.trading_days if d not in m.data_days]
    nospot = []
    for d in m.trading_days:
        if d not in m.data_days:
            continue
        dd = m.get(d)
        pts = engine.session_points(engine.GRIDS["15min"], dd.session)
        if not pts or not np.isfinite(dd.spot[pts[0]]):
            fin = np.flatnonzero(np.isfinite(dd.spot))
            nospot.append({"date": d.isoformat(), "entry_bar": pts[0] if pts else None,
                           "first_bar_with_spot": int(fin[0]) if fin.size else None,
                           "bars_with_spot": int(fin.size)})
    return {"official_days_missing_from_data": missing, "days_without_entry_bar_spot": nospot,
            "muhurat_sessions": sorted(d.isoformat() for d in m.muhurat)}


# ----------------------------------------------------------------------------- 2. horizons
def holding_periods(paths: list[dict]) -> dict:
    out = {}
    base = [p for p in paths if p["exit_rule"] == "baseline"]
    for h in engine.HORIZONS:
        ps = [p for p in base if p["horizon"] == h]
        comp = [p for p in ps if p["outcome"] == "completed"]
        brk = [p for p in ps if p["outcome"] == "broken"]
        nd = Counter(p["n_days"] for p in comp)
        out[str(h)] = {
            "completed": len(comp),
            "completed_full_horizon": sum(1 for p in comp if not p["truncated_by_expiry"]),
            "completed_shortened_by_expiry": sum(1 for p in comp if p["truncated_by_expiry"]),
            "actual_trading_days_held_completed": {str(k): v for k, v in sorted(nd.items())},
            "broken": len(brk),
            "broken_full_horizon_planned": sum(1 for p in brk if not p["truncated_by_expiry"]),
            "broken_shortened_planned": sum(1 for p in brk if p["truncated_by_expiry"]),
            "excluded_at_boundary": sum(1 for p in ps if p["outcome"].startswith("excluded_")),
            "full_horizon_share_by_rank": {
                str(r): r6(np.mean([not p["truncated_by_expiry"] for p in comp if p["rank"] == r]))
                for r in engine.RANKS if any(p["rank"] == r for p in comp)},
        }
    return out


def _cell(paths, h, otype, mny, rule="baseline", cond=None):
    return [p for p in paths if p["horizon"] == h and p["exit_rule"] == rule and p["option_type"] == otype
            and p["moneyness"] == mny and p["outcome"] == "completed" and (cond is None or cond(p))]


def compare_subset(paths, idx, cols, h, otype, mny, cond, label) -> dict:
    """SD by strategy and paired bootstrap differences on a subset (same method as the frozen design)."""
    comp = _cell(paths, h, otype, mny, cond=cond)
    if len(comp) < 30:
        return {"label": label, "n": len(comp), "note": "fewer than 30 paths"}
    gross, turn, extra = stats.cell_arrays(comp, idx, cols, h, "baseline")
    dates = np.array([p["entry_date"].toordinal() for p in comp])
    W = stats.bootstrap_weights(dates, max(5, 2 * h))
    out = {"label": label, "n": len(comp), "n_dates": int(np.unique(dates).size),
           "sd_gross": {s: r6(np.std(gross[s], ddof=1)) for s in engine.STRATEGIES},
           "rmse_net_5bp": {s: r6(math.sqrt(np.mean((gross[s] - 5e-4 * turn[s]) ** 2))) for s in engine.STRATEGIES},
           "mean_gross": {s: r6(gross[s].mean()) for s in engine.STRATEGIES}}
    if W is not None:
        b = stats.bootstrap_cell(W, gross, turn, costs=(5.0,))
        out["d_sd_gross_ci"] = {k: b["d_sd_gross"][k] for k in ("15min-30min", "30min-60min", "60min-static")}
        out["he_15min_ci"] = b["he_gross"]["15min"]
    return out


def horizon_sensitivity(paths, idx, cols) -> dict:
    out = []
    for h in engine.HORIZONS:
        for otype in ("CE", "PE"):
            for mny in ("ATM",):
                row = {"horizon": h, "option_type": otype, "moneyness": mny,
                       "all_completed": compare_subset(paths, idx, cols, h, otype, mny, None, "all completed (frozen)"),
                       "full_horizon": compare_subset(paths, idx, cols, h, otype, mny,
                                                      lambda p: not p["truncated_by_expiry"], "full horizon only")}
                if h > 1:
                    row["shortened"] = compare_subset(paths, idx, cols, h, otype, mny,
                                                      lambda p: p["truncated_by_expiry"], "shortened by expiry only")
                out.append(row)
    return {"cells": out, "note": "full-horizon = the planned path reaches H trading days before the "
            "contract's expiry, which is known at entry (prospective). Sensitivity only; the frozen "
            "primary design keeps expiry-shortened paths."}


# ----------------------------------------------------------------------------- 3. survivorship
def _logit_fit(X, y, iters=50, ridge=1e-6):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        z = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-z))
        w = p * (1 - p)
        H = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * beta)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


PROSPECTIVE_VARS = ("dte_days", "rank", "option_type", "moneyness", "lagged_rv", "log_premium_over_spot",
                    "abs_log_moneyness_entry")


def _design(ps):
    rv = np.array([p.get("lagged_rv") if p.get("lagged_rv") is not None else np.nan for p in ps], float)
    med = np.nanmedian(rv) if np.isfinite(rv).any() else 0.0
    rv_missing = ~np.isfinite(rv)
    rv = np.where(rv_missing, med, rv)
    cols = [np.ones(len(ps)),
            np.log1p([p["dte_days"] for p in ps]),
            [p["rank"] == 2 for p in ps], [p["rank"] == 3 for p in ps],
            [p["option_type"] == "PE" for p in ps],
            [p["moneyness"] == "OTM" for p in ps], [p["moneyness"] == "ITM" for p in ps],
            rv, rv_missing,
            np.log([max(p["P0"], 0.05) / p["S0"] for p in ps]),
            np.abs([p["log_moneyness_entry"] for p in ps])]
    X = np.column_stack([np.asarray(c, float) for c in cols])
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0)
    sd[sd == 0] = 1
    X[:, 1:] = (X[:, 1:] - mu) / sd
    return X


def _weight_summary(w):
    w = np.asarray(w, float)
    return {"n": int(w.size), "ess": r6(w.sum() ** 2 / np.sum(w * w)), "min": r6(w.min()), "p50": r6(np.median(w)),
            "p99": r6(np.percentile(w, 99)), "max": r6(w.max()), "max_over_mean": r6(w.max() / w.mean())}


def _wsd(x, w):
    m = np.sum(w * x) / w.sum()
    return math.sqrt(np.sum(w * (x - m) ** 2) / w.sum())


def survivorship_review(paths, idx, cols, source) -> dict:
    out = {"variables": {
        "retrospective_move_tercile": "|ln(S at the planned exit decision / S at the entry decision)|: "
                                      "realised FUTURE move; not available at entry -> retrospective "
                                      "sensitivity only (assumes completion is at random within a tercile)",
        "prospective_logit": "completion probability from entry-time variables only: " + ", ".join(PROSPECTIVE_VARS)
                             + " (logistic regression per horizon, pooled over CE/PE and moneyness; feasible "
                             "prospectively, assumes missing-at-random given these variables)"},
        "horizons": {}}
    base = [p for p in paths if p["exit_rule"] == "baseline"]
    for h in engine.HORIZONS:
        init = [p for p in base if p["horizon"] == h and p["outcome"] in ("completed", "broken")]
        if len(init) < 50:
            continue
        y = np.array([p["outcome"] == "completed" for p in init], float)
        X = _design(init)
        beta = _logit_fit(X, y)
        phat = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        # in-sample discrimination: AUC of the prospective model
        order = np.argsort(phat)
        ranks = np.empty(len(phat))
        ranks[order] = np.arange(1, len(phat) + 1)
        n1, n0 = y.sum(), (1 - y).sum()
        auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n0 > 0 else None
        hres = {"initiated": len(init), "completed": int(y.sum()), "completion_rate": r6(y.mean()),
                "prospective_model": {"auc_in_sample": r6(auc), "min_p": r6(phat.min()),
                                      "share_p_below_0.5": r6(np.mean(phat < 0.5)),
                                      "share_p_below_0.2": r6(np.mean(phat < 0.2))},
                "cells": {}}
        pmap = {id(p): ph for p, ph in zip(init, phat)}
        mv = np.array([p["abs_log_move_planned"] for p in init], float)
        ok = np.isfinite(mv)
        edges = np.percentile(mv[ok], [100 / 3, 200 / 3]) if ok.sum() > 30 else None
        for otype in ("CE", "PE"):
            comp = _cell(base, h, otype, "ATM")
            cinit = [p for p in init if p["option_type"] == otype and p["moneyness"] == "ATM"]
            if len(comp) < 30:
                continue
            gross, turn, _ = stats.cell_arrays(comp, idx, cols, h, "baseline")
            w_pro = np.array([1 / pmap[id(p)] for p in comp])      # comp rows are the init dicts
            cell = {"n_completed": len(comp), "n_initiated": len(cinit),
                    "unweighted": {s: r6(np.std(gross[s], ddof=1)) for s in engine.STRATEGIES},
                    "prospective_ipw": {s: r6(_wsd(gross[s], w_pro)) for s in engine.STRATEGIES},
                    "prospective_weights": _weight_summary(w_pro)}
            if edges is not None:
                t_init = np.digitize([p["abs_log_move_planned"] for p in cinit if np.isfinite(p["abs_log_move_planned"])], edges)
                t_comp = np.array([np.digitize(p["abs_log_move_planned"], edges) if np.isfinite(p["abs_log_move_planned"])
                                   else -1 for p in comp])
                rates = [np.sum(t_comp == t) / max(1, np.sum(t_init == t)) for t in range(3)]
                w_ret = np.array([1 / rates[t] if t >= 0 and rates[t] > 0 else 0.0 for t in t_comp])
                cell["retrospective_move_tercile"] = {
                    "completion_by_tercile": [r6(x) for x in rates],
                    "weights": _weight_summary(w_ret[w_ret > 0]),
                    "sd": {s: r6(_wsd(gross[s], w_ret)) for s in engine.STRATEGIES},
                    "overlap_note": ("lowest tercile completion rate " + f"{min(rates):.2f}" +
                                     "; paths in that region are represented by fewer survivors")}
            hres["cells"][otype] = cell
        out["horizons"][str(h)] = hres
    out["unidentified"] = ("For a broken path the option did not trade in the exit window: its exit value "
                           "is not observed, so its hedged P&L is not identified. The hedge leg's P&L to the "
                           "exit decision is observable, but the option leg dominates. No weighting identifies "
                           "the missing P&L without assuming it is missing at random given the weighting "
                           "variables; if broken paths have systematically different hedged P&L (large moves "
                           "-> deep in/out of the money, larger gamma P&L), every completed-path statistic is "
                           "biased in an unknown direction.")
    return out


def survivorship_compare(paths, idx, cols) -> dict:
    """H5 and H1 ATM: completed (frozen), full horizon, E2 exits, by source (SD gross by strategy)."""
    out = {}
    for h in (1, 5):
        for otype in ("CE", "PE"):
            rows = {}
            for label, rule, cond in (("completed_frozen", "baseline", None),
                                      ("full_horizon", "baseline", lambda p: not p["truncated_by_expiry"]),
                                      ("E2_prospective_exit", "E2", None)):
                comp = _cell(paths, h, otype, "ATM", rule, cond)
                ps = [p for p in paths if p["horizon"] == h and p["exit_rule"] == rule and p["option_type"] == otype
                      and p["moneyness"] == "ATM" and p["outcome"] in ("completed", "broken")
                      and (cond is None or cond(p))]
                if len(comp) < 30:
                    rows[label] = {"n": len(comp)}
                    continue
                gross, _, _ = stats.cell_arrays(comp, idx, cols, h, rule)
                rows[label] = {"n": len(comp), "completion_rate": r6(len(comp) / len(ps)) if ps else None,
                               "sd_gross": {s: r6(np.std(gross[s], ddof=1)) for s in engine.STRATEGIES}}
            out[f"H{h}_{otype}"] = rows
    return out


# ----------------------------------------------------------------------------- 4. influence
def window_days(source: str):
    cal = official_calendar(source)
    pos = {d: i for i, d in enumerate(cal)}

    def days(p):
        return cal[pos[p["entry_date"]]:pos[p["exit_date"]] + 1]
    return days


def influence(paths, idx, cols, source, h, otype, a="15min", b="30min") -> dict:
    """Post-hoc leave-one-entry-date-out and leave-one-market-day-out on SD(a) - SD(b) (gross)."""
    comp = _cell(paths, h, otype, "ATM")
    gross, _, _ = stats.cell_arrays(comp, idx, cols, h, "baseline")
    xa, xb = gross[a], gross[b]
    full = float(np.std(xa, ddof=1) - np.std(xb, ddof=1))
    ent = np.array([p["entry_date"] for p in comp])
    days_of = window_days(source)
    win = [set(days_of(p)) for p in comp]

    def diff(mask):
        return float(np.std(xa[mask], ddof=1) - np.std(xb[mask], ddof=1))
    lode = {d: diff(ent != d) for d in sorted(set(ent))}
    all_days = sorted(set().union(*win))
    lomd = {d: diff(np.array([d not in w for w in win])) for d in all_days}

    def top(dct, k=5):
        items = sorted(dct.items(), key=lambda kv: abs(kv[1] - full), reverse=True)[:k]
        return [{"date": d.isoformat(), "diff_without": round(v, 3), "change": round(v - full, 3)} for d, v in items]
    span = [BUDGET_DAY in w for w in win]
    return {"source": source, "horizon": h, "option_type": otype, "comparison": f"SD({a}) - SD({b}) gross",
            "n": len(comp), "full_sample_diff": round(full, 3),
            "leave_one_entry_date_out": {"range": [round(min(lode.values()), 3), round(max(lode.values()), 3)],
                                         "most_influential": top(lode)},
            "leave_one_market_day_out": {"range": [round(min(lomd.values()), 3), round(max(lomd.values()), 3)],
                                         "most_influential": top(lomd)},
            "paths_spanning_budget_day": int(sum(span)),
            "diff_without_budget_day_paths": round(diff(~np.array(span)), 3) if any(span) else None,
            "label": "post hoc; the Budget session stays in every primary result"}


def ce_pe_dependence(paths, idx, cols) -> dict:
    """Correlation of hedged gross P&L between CE and PE of the same entry (date, rank, horizon)."""
    out = {}
    for src_paths, src in paths:
        for h in (1, 5):
            for mny in ("ATM",):
                ce = {(p["entry_date"], p["rank"]): p for p in _cell(src_paths, h, "CE", mny)}
                pe = {(p["entry_date"], p["rank"]): p for p in _cell(src_paths, h, "PE", mny)}
                common = sorted(set(ce) & set(pe))
                same_strike = [k for k in common if ce[k]["strike"] == pe[k]["strike"]]
                if len(same_strike) < 30:
                    continue
                gc, _, _ = stats.cell_arrays([ce[k] for k in same_strike], idx[src], cols[src], h, "baseline")
                gp, _, _ = stats.cell_arrays([pe[k] for k in same_strike], idx[src], cols[src], h, "baseline")
                out[f"{src}_H{h}_{mny}"] = {"n_matched_same_strike": len(same_strike),
                                            **{s: r6(np.corrcoef(gc[s], gp[s])[0, 1]) for s in ("unhedged", "60min", "15min")}}
    return out


# ----------------------------------------------------------------------------- run
def run() -> dict:
    t0 = time.perf_counter()
    loaded = {s: _load(s) for s in ("rahul", "senthil")}
    out = {"generated_by": "python -m hedging.review", "development_only": True, "sources": {}}
    for s, (paths, idx, cols) in loaded.items():
        out["sources"][s] = {
            "sample_reconciliation": sample_reconciliation(s, paths),
            "special_days": special_days(s),
            "holding_periods": holding_periods(paths),
            "horizon_sensitivity": horizon_sensitivity(paths, idx, cols),
            "survivorship": survivorship_review(paths, idx, cols, s),
            "survivorship_compare": survivorship_compare(paths, idx, cols),
        }
    out["influence"] = [influence(*loaded["rahul"], "rahul", h, o) for h in (2, 3, 5) for o in ("CE", "PE")]
    out["influence"] += [influence(*loaded["senthil"], "senthil", 5, o) for o in ("CE", "PE")]
    out["ce_pe_dependence"] = ce_pe_dependence([(loaded[s][0], s) for s in loaded],
                                               {s: loaded[s][1] for s in loaded}, {s: loaded[s][2] for s in loaded})
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def merge(section: str, payload) -> None:
    data = json.loads(REVIEW_JSON.read_text()) if REVIEW_JSON.exists() else {}
    data[section] = payload
    REVIEW_JSON.write_text(json.dumps(data, indent=1, default=str) + "\n")


def main() -> int:
    res = run()
    merge("review", res)
    print(f"review sections written to {REVIEW_JSON} in {res['seconds']} s")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
