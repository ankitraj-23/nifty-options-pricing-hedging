"""Inspect one hedge path and reconcile it with an independent recomputation.

Run::

    PYTHONPATH=src python -m hedging.inspect_path rahul 2025-03-04 1 CE ATM --horizon 1 --strategy 15min

The engine result (``hedging.engine`` on ``hedging.market`` arrays) is compared with an
**independent** recomputation that shares no data-access or delta code with the engine:

* raw rows via ``data.query.contract_history`` (option, quality flags) and a direct pyarrow read
  of the IV partitions and of the canonical spot column;
* decisions in timezone-aware datetimes (decision instant = bar label + 1 minute; eligible IV rows
  ``available_at <= instant`` and age <= 15 minutes; OTM leg by the row's own forward);
* delta from the Phase-3 BSM function ``pricing.greeks.delta`` with ``r = -ln(D)/T`` and
  ``q = r - ln(F/S)/T`` (equal to ``D (F/S) N(d1)`` mathematically, different code);
* P&L from the discounted-gains identity :func:`hedging.identity.discounted_gains_pv` (a different
  formula from the engine's growth-factor ledger; no shared accounting code) with T-bill rates
  looked up by IST date, for the baseline, zero-financing and implied-carry scenarios at 0 and
  5 bp; the loop ledger :func:`hedging.ledger.reference_ledger` is also run for the baseline.

Regular (09:15-15:29) sessions are assumed by the independent path (special sessions are not
reconciled here).  Output: per-strategy terminal P&L, trades and turnover of both, and their
differences.
"""

from __future__ import annotations

import argparse
import math
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

from data.canonical_store import open_store
from data.hedging_feasibility import GRIDS
from data.query import contract_history
from data.timeutils import IST
from iv.build import FINAL_STATUS
from iv.rates import TbillCurve
from pricing.conventions import SECONDS_PER_YEAR
from pricing.greeks import delta as bsm_delta

from . import engine
from .guard import assert_development
from .identity import discounted_gains_pv
from .ledger import reference_ledger
from .market import EPOCH, Market

MINUTE = timedelta(minutes=1)


def engine_path(source: str, entry_date: date, rank: int, option_type: str, moneyness: str,
                horizon: int, exit_rule: str = "baseline", market: Market | None = None) -> dict:
    market = market or Market(source)
    i = market.trading_days.index(entry_date)
    recs = engine.simulate_entry(market, i, rank, option_type == "CE", moneyness, horizons=(horizon,),
                                 exit_rules=(exit_rule,), keep_events=True)
    return recs[0]


def _label(day: date, g: int) -> datetime:
    return datetime.combine(day, dtime(9, 15), tzinfo=IST) + timedelta(minutes=g)


def independent(source: str, path: dict, market: Market) -> dict[str, Any]:
    """Recompute a completed (or broken) engine path from raw rows (see module docstring)."""
    days = [d for d in market.trading_days if path["entry_date"] <= d <= path["planned_exit_date"]]
    assert_development(days)
    cexp = EPOCH + timedelta(days=int(path["contract_expiry"]))
    K, is_call = path["strike"], path["option_type"] == "CE"
    opt = contract_history(source, cexp, K, path["option_type"], start=days[0], end=days[-1])
    ok_price = ((pc.greater(opt["low"], 0)).to_numpy(zero_copy_only=False)
                & (opt["low"].to_numpy() <= np.minimum(opt["open"].to_numpy(), opt["close"].to_numpy()))
                & (np.maximum(opt["open"].to_numpy(), opt["close"].to_numpy()) <= opt["high"].to_numpy()))
    tradable = (ok_price & opt["has_volume"].to_numpy(zero_copy_only=False)
                & ~opt["stale_suspect"].to_numpy(zero_copy_only=False)
                & opt["spot_valid"].to_numpy(zero_copy_only=False))
    opt_close = {ts: c for ts, c, ok in zip(opt["timestamp_utc"].to_pylist(), opt["close"].to_pylist(), tradable) if ok}
    canon = open_store(market.processed)
    spot_t = canon.to_table(columns=["timestamp_utc", "spot", "low", "high", "open", "close"],
                            filter=ds.field("trade_date").isin(days))
    lo, hi, op, cl = (spot_t[c].to_numpy() for c in ("low", "high", "open", "close"))
    good = (lo > 0) & (lo <= np.minimum(op, cl)) & (np.maximum(op, cl) <= hi)
    sp = spot_t["spot"].fill_null(0.0).to_numpy()
    spot = {}
    for ts, s, g in zip(spot_t["timestamp_utc"].to_pylist(), sp, good & (sp > 0)):
        if g:
            spot[ts] = float(s)
    ivd = ds.dataset(market.derived, format="parquet")
    iv = ivd.to_table(columns=["available_at_utc", "option_type", "iv", "forward", "discount", "T", "spot"],
                      filter=(ds.field("contract_expiry") == cexp) & (ds.field("strike") == float(K))
                      & ds.field("trade_date").isin(days) & (ds.field("status") == FINAL_STATUS["reliable"]))
    rows = sorted(iv.to_pylist(), key=lambda r: r["available_at_utc"], reverse=True)
    curve = TbillCurve()
    expiry_instant = datetime.combine(EPOCH + timedelta(days=int(path["pit_expiry"])), dtime(15, 30), tzinfo=IST)

    def iv_row(t_dec):
        window = [r for r in rows if t_dec - timedelta(minutes=15) <= r["available_at_utc"] <= t_dec]
        for avail in sorted({r["available_at_utc"] for r in window}, reverse=True):
            at = [r for r in window if r["available_at_utc"] == avail]
            at.sort(key=lambda r: (r["option_type"] == "CE") != is_call)
            for r in at:
                if (K >= r["forward"]) if r["option_type"] == "CE" else (K < r["forward"]):
                    return r
        own = [r for r in window if (r["option_type"] == "CE") == is_call]
        return own[0] if own else None

    def hedge_at(r):
        T, F, D, S = r["T"], r["forward"], r["discount"], r["spot"]
        rr = -math.log(D) / T
        q = rr - math.log(F / S) / T
        return -float(bsm_delta(S, K, T, rr, q, r["iv"], "call" if is_call else "put")), q

    def execute(label, need_option):
        for k in range(1, engine.EXEC_WINDOW + 1):
            ts = label + k * MINUTE
            if ts.astimezone(IST).time() > dtime(15, 29):
                break
            if ts in spot and (not need_option or ts in opt_close):
                return ts
        return None

    def decide(day, g, need_option=False):
        label = _label(day, g)
        if label not in spot:
            return None
        r = iv_row(label + MINUTE)
        if r is None:
            return None
        ts = execute(label, need_option)
        return None if ts is None else (ts, hedge_at(r))

    d0 = path["entry_date"]
    entry = decide(d0, path["entry_bar_decision"], need_option=True)
    exit_day = days[-1]
    exit_ts = execute(_label(exit_day, engine.EXIT_GRID_POINT), True)
    out = {"entry_found": entry is not None, "exit_found": exit_ts is not None}
    if entry is None or exit_ts is None:
        return out
    P0, P1 = opt_close[entry[0]], opt_close[exit_ts]
    out.update(P0=P0, P1=P1, S0=spot[entry[0]], S1=spot[exit_ts])
    grid15 = []
    for off, day in enumerate(days):
        for g in GRIDS["15min"]:
            if (off == 0 and g <= path["entry_bar_decision"]) or (day == exit_day and g >= engine.EXIT_GRID_POINT):
                continue
            grid15.append((day, g, decide(day, g)))
    strategies = {}
    for s in engine.STRATEGIES:
        ev = [(entry[0], (0.0, 0.0) if s == "unhedged" else entry[1])]
        if s not in ("unhedged", "static"):
            grid = GRIDS["daily" if s == "daily" else s]
            ev += [(dec[0], dec[1]) for day, g, dec in grid15 if g in grid and dec is not None]
        ev.append((exit_ts, (0.0, 0.0)))
        t = [(e[0] - ev[0][0]).total_seconds() / SECONDS_PER_YEAR for e in ev]
        rates = [float(curve.on(e[0].astimezone(IST).date()).rate(0.0)) for e in ev[:-1]]
        spots, hedges = [spot[e[0]] for e in ev], [e[1][0] for e in ev]
        res = reference_ledger(t, spots, hedges, P0, P1, rates)
        dfac = math.exp(-sum(r * (b - a) for r, a, b in zip(rates, t[:-1], t[1:])))
        pv = {}
        for sc, rr, qq in (("baseline", rates, None), ("zero_financing", [0.0] * len(rates), None),
                           ("implied_carry", rates, [e[1][1] for e in ev[:-1]])):
            for bp in (0.0, 5.0):
                pv[f"{sc}@{bp:g}"] = discounted_gains_pv(t, spots, hedges, P0, P1, rr, qq, bp)["pv"]
        strategies[s] = {"net_pv": pv["baseline@0"], "pv": pv, "reference_ledger_pv": res["terminal"] * dfac,
                         "n_trades": sum(abs(e["dh"]) > 0 for e in res["events"]),
                         "turnover_units": sum(abs(e["dh"]) for e in res["events"]), "events": len(ev)}
    out["strategies"] = strategies
    return out


def reconcile(source: str, path_rec: dict, market: Market) -> dict[str, Any]:
    p = path_rec["path"]
    ind = independent(source, p, market)
    res = {"entry_id": p.get("entry_id"), "source": source, "horizon": p["horizon"],
           "outcome_engine": p["outcome"], "independent_entry_found": ind["entry_found"],
           "independent_exit_found": ind["exit_found"]}
    if p["outcome"] != "completed":
        res["agrees"] = not ind["exit_found"] or not ind["entry_found"]
        return res
    diffs = {}
    for s, r in ind["strategies"].items():
        e = path_rec["results"][s]["baseline"]
        sc_diff = {}
        for k, v in r["pv"].items():
            sc, bp = k.split("@")
            es = path_rec["results"][s][sc]
            sc_diff[k] = abs((es["gross"] - float(bp) * 1e-4 * es["turnover_fv"]) * es["discount"] - v)
        diffs[s] = {"engine_net_pv": e["net"] * e["discount"], "independent_net_pv": r["net_pv"],
                    "abs_diff": max(sc_diff.values()),
                    "abs_diff_by_scenario_cost": sc_diff,
                    "abs_diff_reference_ledger": abs(e["net"] * e["discount"] - r["reference_ledger_pv"]),
                    "engine_trades": e["n_trades"], "independent_trades": r["n_trades"],
                    "engine_turnover": e["turnover_units"], "independent_turnover": r["turnover_units"]}
    res.update(price_match=(ind["P0"] == p["P0"] and ind["P1"] == p["P1"]),
               strategies=diffs, max_abs_diff=max(d["abs_diff"] for d in diffs.values()),
               trades_match=all(d["engine_trades"] == d["independent_trades"] for d in diffs.values()))
    res["agrees"] = res["price_match"] and res["trades_match"] and res["max_abs_diff"] < 1e-6
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", choices=("rahul", "senthil"))
    ap.add_argument("entry_date", type=date.fromisoformat)
    ap.add_argument("rank", type=int)
    ap.add_argument("option_type", choices=("CE", "PE"))
    ap.add_argument("moneyness", choices=engine.MONEYNESS)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--exit-rule", default="baseline", choices=("baseline", "E2"))
    ap.add_argument("--strategy", default="15min", choices=engine.STRATEGIES)
    ap.add_argument("--scenario", default="baseline", choices=engine.SCENARIOS)
    a = ap.parse_args(argv)
    market = Market(a.source)
    rec = engine_path(a.source, a.entry_date, a.rank, a.option_type, a.moneyness, a.horizon,
                      a.exit_rule, market)
    p = rec["path"]
    print({k: v for k, v in p.items()})
    if p["outcome"] != "completed":
        print(reconcile(a.source, rec, market))
        return 0
    print("\n15-minute decisions (day offset, grid, status, exec bar, target hedge, IV source, age):")
    for d in rec["decisions"]:
        print(f"  {d.day_off} {d.g:3d} {d.status:20s} {d.exec_bar:4d} "
              f"{d.targets.get('primary', float('nan')):+.4f} {d.iv_source} {d.iv_age}")
    res = rec["results"][a.strategy][a.scenario]
    ev = res["events"]
    t = (np.asarray(ev["mins"], float) - ev["mins"][0]) / engine.MIN_PER_YEAR
    ledger = reference_ledger(t, ev["spot"], ev["hedge"], p["P0"], p["P1"], ev["rates"], ev["q"])
    print(f"\nledger ({a.strategy}, {a.scenario}); P0={p['P0']} P1={p['P1']}")
    print("   i  minutes  spot        hedge_after  dh        trade_cf     interest   cash")
    for e, m in zip(ledger["events"], ev["mins"]):
        print(f"  {e['i']:2d} {m - ev['mins'][0]:7d} {e['spot']:10.2f} {e['hedge_after']:+.5f} {e['dh']:+.5f} "
              f"{e['trade_cf']:+12.4f} {e['interest']:+.5f} {e['cash']:+.5f}")
    print({k: v for k, v in res.items() if k != "events"})
    print("\nindependent reconciliation:", reconcile(a.source, rec, market))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
