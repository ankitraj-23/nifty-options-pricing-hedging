"""Independent reconciliation of selected and random development paths (before any aggregate).

Run::

    PYTHONPATH=src python -m hedging.reconcile        # writes reports/hedging_reconciliation.json

Selected paths (first by entry date, deterministic): a Rahul intraday ATM call and put, a Senthil
5-day ATM call that is not cut by expiry, a Senthil 5-day ATM path with a missed rebalance, a
Rahul 5-day ATM broken path, a Rahul expiry-shortened 5-day path, a Senthil path whose entry
execution waited more than one bar, and a Rahul 3-day path with a missed rebalance.  Plus a
seeded random sample of completed baseline paths from both sources (regular sessions only; the
independent code assumes 09:15-15:29).  Each completed path is compared for every strategy under
the baseline, zero-financing and implied-carry scenarios at 0 and 5 bp.  Each is recomputed by
:func:`hedging.inspect_path.independent` and compared with the engine.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pyarrow.parquet as pq

from data.dataset_profile import special_sessions

from .experiment import OUT
from .inspect_path import engine_path, reconcile
from .market import Market

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "reports/hedging_reconciliation.json"
SEED = 20261217
N_RANDOM = 120


def _first(paths, **cond):
    for p in sorted(paths, key=lambda p: (p["entry_date"], p["rank"], p["option_type"], p["moneyness"])):
        if all(f(p) if callable(f) else p.get(k) == f for k, f in cond.items()):
            return p
    return None


def run() -> dict:
    data = {s: pq.read_table(OUT / s / "paths.parquet").to_pylist() for s in ("rahul", "senthil")}
    markets = {s: Market(s) for s in data}
    muh = {s: set(special_sessions(markets[s].trading_days)["muhurat"]) for s in data}
    base = dict(exit_rule="baseline", moneyness="ATM")
    chosen = [
        ("intraday_call", "rahul", _first(data["rahul"], horizon=1, option_type="CE", outcome="completed", **base)),
        ("intraday_put", "rahul", _first(data["rahul"], horizon=1, option_type="PE", outcome="completed", **base)),
        ("multi_day_call", "senthil", _first(data["senthil"], horizon=5, option_type="CE", outcome="completed",
                                             truncated_by_expiry=False, **base)),
        ("missed_rebalance", "senthil", _first(data["senthil"], horizon=5, outcome="completed",
                                               n_missed_15=lambda p: (p.get("n_missed_15") or 0) > 0, **base)),
        ("broken", "rahul", _first(data["rahul"], horizon=5, outcome="broken", **base)),
        ("expiry_truncated", "rahul", _first(data["rahul"], horizon=5, outcome="completed",
                                             truncated_by_expiry=True, **base)),
        ("delayed_entry_execution", "senthil", _first(
            data["senthil"], horizon=2, outcome="completed",
            entry_exec_bar=lambda p: (p.get("entry_exec_bar") or 0) > (p.get("entry_bar_decision") or 0) + 1, **base)),
        ("missed_rebalance_rahul", "rahul", _first(data["rahul"], horizon=3, outcome="completed",
                                                    n_missed_15=lambda p: (p.get("n_missed_15") or 0) > 0, **base)),
    ]
    rng = random.Random(SEED)
    for s in data:
        pool = [p for p in data[s] if p["outcome"] == "completed" and p["exit_rule"] == "baseline"
                and not any(d.isoformat() in muh[s] for d in (p["entry_date"], p["exit_date"]))]
        for p in rng.sample(pool, N_RANDOM // 2):
            chosen.append(("random", s, p))
    out = []
    for label, s, p in chosen:
        rec = engine_path(s, p["entry_date"], p["rank"], p["option_type"], p["moneyness"], p["horizon"],
                          market=markets[s])
        rec["path"]["entry_id"] = p["entry_id"]
        r = reconcile(s, rec, markets[s])
        r["label"] = label
        ep = rec["path"]
        r.update(option_type=ep["option_type"], truncated=bool(ep.get("truncated_by_expiry")),
                 entry_lag=(ep.get("entry_exec_bar") or 0) - (ep.get("entry_bar_decision") or 0),
                 missed_15=rec["results"]["15min"]["baseline"]["missed"] if rec["results"] else 0)
        if label != "random" and rec["path"]["outcome"] == "completed":
            r["path_summary"] = {k: rec["path"][k] for k in ("entry_date", "exit_date", "horizon", "option_type",
                                 "moneyness", "dte_days", "n_days", "n_missed_15", "entry_iv_source")}
            r["decomposition_15min"] = {k: rec["results"]["15min"]["baseline"][k] for k in
                                        ("option", "hedge", "financing", "carry", "gross", "discount",
                                         "n_trades", "missed", "turnover_units")}
            r["missed_by_reason_15min"] = {k: v for k, v in rec["results"]["15min"]["baseline"].items()
                                           if k.startswith("missed_")}
        out.append(r)
    comp = [r for r in out if r["outcome_engine"] == "completed"]
    summary = {"seed": SEED, "n_paths": len(out), "n_completed": len(comp),
               "all_agree": all(r["agrees"] for r in out),
               "max_abs_diff_points": max(r["max_abs_diff"] for r in comp),
               "all_prices_match": all(r["price_match"] for r in comp),
               "all_trade_counts_match": all(r["trades_match"] for r in comp),
               "comparisons": sum(len(d["abs_diff_by_scenario_cost"]) for r in comp for d in r["strategies"].values()),
               "max_abs_diff_reference_ledger": max(d["abs_diff_reference_ledger"] for r in comp
                                                   for d in r["strategies"].values()),
               "features": {
                   "calls_negative_hedge": sum(1 for r in comp if r.get("option_type") == "CE"),
                   "puts_positive_hedge": sum(1 for r in comp if r.get("option_type") == "PE"),
                   "multi_day": sum(1 for r in comp if r["horizon"] > 1),
                   "with_missed_rebalance_15min": sum(1 for r in comp if r.get("missed_15", 0) > 0),
                   "expiry_shortened": sum(1 for r in comp if r.get("truncated")),
                   "delayed_entry_execution": sum(1 for r in comp if r.get("entry_lag", 1) > 1)}}
    res = {"summary": summary, "paths": out}
    OUT_JSON.write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


if __name__ == "__main__":  # pragma: no cover
    r = run()
    print(json.dumps(r["summary"], indent=1))
    for p in r["paths"][:5]:
        print(p["label"], p["outcome_engine"], p["agrees"], p.get("max_abs_diff"), p.get("path_summary"),
              p.get("decomposition_15min"), p.get("missed_by_reason_15min"))
