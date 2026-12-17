"""Chronological hedging simulation of one prospective entry (``reports/phase5_protocol.md`` §6).

Timeline of a decision at grid point g (bar g = 09:15 + g minutes IST, start-labelled)::

    bar g ends  -> decision instant: IV rows of bars g-15 .. g (available_at <= instant), spot of bar g
    bars g+1 .. g+5 -> execution at the close of the first bar with a valid spot
                       (option trades additionally need a traded, non-stale option bar)

The target hedge is fixed at the decision instant, before its execution price exists.
A decision without an eligible IV (``stale_iv_skip``), without a decision-bar spot
(``no_spot_at_decision``), without an execution bar (``no_execution``) or on an official day
missing from the data (``missing_session``) is a missed rebalance: the hedge is kept.

Delta (frozen rule, §3 / §6.4): IV row = OTM leg's latest reliable row at the held strike within
15 minutes (OTM by the row's own forward), else the held contract's own, else skip.  With the
row's sigma, F, D, T, S the **held** type's undiscounted forward delta is recomputed and converted
to ``D (F/S) delta_fwd``.  Variants: ``additive`` = ``D delta_fwd``; ``updated`` = the same IV with
spot and maturity moved to the decision instant (row carry and rate held fixed);
``updated_tt`` = ``updated`` with the row's total variance carried forward on the trading-time
clock of ``iv.review`` instead of the calendar clock (Phase 5A review, sensitivity of protocol §3).
Exploratory missing-IV sensitivity ``iv_fallback``: a decision without an eligible row within 15
minutes uses the latest same-day reliable row of any age with spot and maturity updated (the
``updated`` rule); the primary rule records it as ``stale_iv_skip`` and keeps the hedge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
from scipy.special import ndtr

from data.hedging_feasibility import GRIDS

from iv.review import trading_minutes_to_expiry

from .guard import assert_development, is_development
from .ledger import run_ledger
from .market import EPOCH, FIRST_MINUTE, SESSION_MINUTES, DayData, Key, Market

EXEC_WINDOW = 5
IV_MAX_AGE = 15
MONEYNESS_OFFSET = 0.01
E2_THRESHOLD = 0.015
RANKS = (1, 2, 3)
HORIZONS = (1, 2, 3, 5)
MONEYNESS = ("ATM", "OTM", "ITM")
EXIT_GRID_POINT = 360
STRATEGIES = ("unhedged", "static", "daily", "60min", "30min", "15min")
SCENARIOS = ("baseline", "delta_updated", "delta_additive", "zero_financing", "implied_carry",
             "delta_updated_trading_clock", "iv_fallback")
SCENARIO_VARIANT = {"baseline": "primary", "delta_updated": "updated", "delta_additive": "additive",
                    "zero_financing": "primary", "implied_carry": "primary",
                    "delta_updated_trading_clock": "updated_tt", "iv_fallback": "fallback"}
VARIANTS = ("primary", "additive", "updated", "updated_tt", "fallback")
MISS_REASONS = ("stale_iv_skip", "no_spot_at_decision", "no_execution", "missing_session")
MIN_PER_YEAR = 365.0 * 1440.0
IST_OFFSET_MIN = 330
EXPIRY_MINUTE_IST = 15 * 60 + 30


# ----------------------------------------------------------------------------- time
def bar_end_minutes(day: date, m: int) -> int:
    """UTC minutes since 1970 of the end of bar m (= its availability instant)."""
    return (day - EPOCH).days * 1440 + FIRST_MINUTE - IST_OFFSET_MIN + m + 1


def expiry_minutes(pit_days: int) -> int:
    """UTC minutes since 1970 of the expiry instant (15:30 IST on the point-in-time expiry date)."""
    return pit_days * 1440 + EXPIRY_MINUTE_IST - IST_OFFSET_MIN


def session_points(grid: tuple[int, ...], session: tuple[int, int]) -> list[int]:
    lo, hi = session
    return [g for g in grid if lo <= g <= hi]


# ----------------------------------------------------------------------------- delta
def forward_delta(sigma: float, F: float, K: float, T: float, is_call: bool) -> float:
    """Undiscounted Black forward delta N(d1) (call) / N(d1) - 1 (put)."""
    v = sigma * math.sqrt(T)
    nd1 = float(ndtr(math.log(F / K) / v + 0.5 * v))
    return nd1 if is_call else nd1 - 1.0


@dataclass(frozen=True)
class IVRow:
    bar: int
    leg_is_call: bool
    source: str          # otm_own | otm_opposite | own_fallback
    iv: float
    F: float
    D: float
    T: float
    S: float


def select_iv_row(dd: DayData, key: Key, g: int, max_age: int = IV_MAX_AGE) -> IVRow | None:
    """Frozen IV sourcing at decision bar g (rows of bars g-max_age .. g only)."""
    cexp, K, is_call = key
    own = dd.iv.get(key)
    opp = dd.iv.get((cexp, K, not is_call))
    lo = max(0, g - max_age)

    def row(leg, leg_is_call, j, src):
        return IVRow(j, leg_is_call, src, float(leg.iv[j]), float(leg.F[j]), float(leg.D[j]),
                     float(leg.T[j]), float(leg.S[j]))

    for j in range(g, lo - 1, -1):
        for leg, leg_is_call in ((own, is_call), (opp, not is_call)):
            if leg is None or not np.isfinite(leg.iv[j]):
                continue
            otm = K >= leg.F[j] if leg_is_call else K < leg.F[j]
            if otm:
                return row(leg, leg_is_call, j, "otm_own" if leg_is_call == is_call else "otm_opposite")
    if own is not None:
        for j in range(g, lo - 1, -1):
            if np.isfinite(own.iv[j]):
                return row(own, is_call, j, "own_fallback")
    return None


def hedge_deltas(r: IVRow, K: float, is_call: bool, S_now: float, T_now: float,
                 tt_ratio: float | None = None) -> dict[str, float]:
    """Spot deltas of the held option under the delta variants, and the implied carry q.

    ``tt_ratio`` = trading-time to expiry at the decision / at the row's instant.  On the
    trading clock sigma_tr^2 T_tr = sigma^2 T at the row's instant, so the total variance at the
    decision is ``sigma^2 T tt_ratio`` (calendar clock: ``sigma^2 T_now``).  Under the frozen rule
    (row's own instant) both clocks give the same total variance and therefore the same delta.
    """
    dfwd = forward_delta(r.iv, r.F, K, r.T, is_call)
    b = math.log(r.F / r.S) / r.T
    rate = -math.log(r.D) / r.T
    F2, D2 = S_now * math.exp(b * T_now), math.exp(-rate * T_now)
    dfwd2 = forward_delta(r.iv, F2, K, T_now, is_call)
    out = {"primary": r.D * r.F / r.S * dfwd, "additive": r.D * dfwd,
           "updated": D2 * F2 / S_now * dfwd2, "q": rate - b, "delta_fwd": dfwd}
    if tt_ratio is not None:
        # same d1 as forward_delta with sigma*sqrt(T) replaced by sqrt(total variance)
        v = math.sqrt(r.iv * r.iv * r.T * tt_ratio)
        nd1 = float(ndtr(math.log(F2 / K) / v + 0.5 * v))
        out["updated_tt"] = D2 * F2 / S_now * (nd1 if is_call else nd1 - 1.0)
    return out


_TM0: dict[tuple[date, int], float] = {}


def trading_time_ratio(day: date, pit: int, row_bar: int, g: int) -> float:
    """Trading-clock time to expiry at the end of bar g over that at the end of row bar (same day)."""
    k = (day, pit)
    if k not in _TM0:
        _TM0[k] = trading_minutes_to_expiry(day, EPOCH + timedelta(days=pit), FIRST_MINUTE)
    tm0 = _TM0[k]
    return (tm0 - g) / (tm0 - row_bar)


# ----------------------------------------------------------------------------- selection
def select_contract(dd: DayData, m0: int, rank: int, is_call: bool, moneyness: str):
    """Prospective selection at bar m0 (Phase-2b rule; moneyness extension of §6.3)."""
    if not np.isfinite(dd.spot[m0]):
        return None, "no_spot_at_entry"
    S = float(dd.spot[m0])
    live = [(k, c) for k, c in dd.contracts.items() if c.observed[m0]]
    expiries = sorted({c.pit for _, c in live})
    if len(expiries) < rank:
        return None, "no_expiry_of_rank"
    target_pit = expiries[rank - 1]
    cands = [k for k, c in live if k[2] == is_call and c.pit == target_pit]
    if moneyness == "ATM":
        target = S
    else:
        up = (moneyness == "OTM") == is_call          # OTM call / ITM put: strike above spot
        target = S * (1 + MONEYNESS_OFFSET) if up else S * (1 - MONEYNESS_OFFSET)
        cands = [k for k in cands if (k[1] > S if up else k[1] < S)]
    if not cands:
        return None, "no_contract" if moneyness == "ATM" else "no_strike_in_band"
    return min(cands, key=lambda k: (abs(k[1] - target), k[1])), "ok"


# ----------------------------------------------------------------------------- decisions
@dataclass
class Decision:
    day_off: int
    g: int
    status: str
    exec_bar: int = -1
    exec_spot: float = math.nan
    exec_min: int = 0
    targets: dict[str, float] = field(default_factory=dict)   # hedge quantities (= -delta)
    q: float = 0.0
    iv_source: str = ""
    iv_age: int = -1


def decide(dd: DayData | None, day: date, day_off: int, key: Key, pit: int, g: int,
           need_option: bool = False) -> Decision:
    if dd is None:
        return Decision(day_off, g, "missing_session")
    S_g = dd.spot[g]
    if not np.isfinite(S_g):
        return Decision(day_off, g, "no_spot_at_decision")
    T_now = (expiry_minutes(pit) - bar_end_minutes(day, g)) / MIN_PER_YEAR
    row = select_iv_row(dd, key, g)
    if row is None:
        # frozen rule: no rebalance.  Exploratory iv_fallback: latest same-day row of any age,
        # spot and maturity updated to the decision instant (only that scenario uses it).
        stale = select_iv_row(dd, key, g, max_age=g)
        k = execution_bar(dd, key, g, need_option) if stale is not None else None
        if stale is None or k is None:
            return Decision(day_off, g, "stale_iv_skip")
        d = hedge_deltas(stale, key[1], key[2], float(S_g), T_now)
        return Decision(day_off, g, "stale_iv_skip", k, float(dd.spot[k]), bar_end_minutes(day, k),
                        {"fallback": -d["updated"]}, d["q"], "stale_" + stale.source, g - stale.bar)
    k = execution_bar(dd, key, g, need_option)
    if k is None:
        return Decision(day_off, g, "no_execution")
    d = hedge_deltas(row, key[1], key[2], float(S_g), T_now,
                     trading_time_ratio(day, pit, row.bar, g))
    targets = {v: -d[v] for v in ("primary", "additive", "updated", "updated_tt")}
    targets["fallback"] = targets["primary"]
    return Decision(day_off, g, "ok", k, float(dd.spot[k]), bar_end_minutes(day, k),
                    targets, d["q"], row.source, g - row.bar)


def execution_bar(dd: DayData, key: Key, g: int, need_option: bool) -> int | None:
    hi = min(g + EXEC_WINDOW, dd.session[1], SESSION_MINUTES - 1)
    c = dd.contracts.get(key) if need_option else None
    for k in range(g + 1, hi + 1):
        if not np.isfinite(dd.spot[k]):
            continue
        if need_option and (c is None or not c.traded[k] or not np.isfinite(c.close[k])):
            continue
        return k
    return None


# ----------------------------------------------------------------------------- paths
def planned_days(calendar: list[date], start: int, horizon: int, contract_expiry: int) -> list[date]:
    """The next ``horizon`` official days from ``calendar[start]``, cut at the contract's expiry."""
    return [d for d in calendar[start:start + horizon] if (d - EPOCH).days <= contract_expiry]


BOUNDARY_REASON = {"excluded_sample_end": "sample_end", "excluded_holdout_crossing": "holdout"}


def boundary_exclusion(market, calendar: list[date], start: int, horizon: int, hdays: list[date],
                       contract_expiry: int) -> str | None:
    """Exclusion known at selection: the calendar ends before the planned exit (sample end) or a
    planned day lies in the holdout (development run).  None if the path is inside the sample."""
    raw = calendar[start:start + horizon]
    if len(raw) < horizon and (raw[-1] - EPOCH).days < contract_expiry:
        return "excluded_sample_end"
    if any(not allowed(market, d) for d in hdays):
        return "excluded_holdout_crossing"
    return None


def allowed(market, day: date) -> bool:
    """Development dates only, unless the market was built by the protected holdout command."""
    return getattr(market, "allow_holdout", False) or is_development(day)


def strategy_uses(strategy: str, g: int) -> bool:
    if strategy in ("unhedged", "static"):
        return False
    return g in GRIDS["daily" if strategy == "daily" else strategy]


def strategy_events(strategy: str, scenario: str, entry: Decision, rebal: list[Decision],
                    exit_min: int, exit_spot: float, rates_of_min) -> dict[str, Any]:
    """Event arrays of one strategy and scenario (events = executed decisions + exit)."""
    variant = SCENARIO_VARIANT[scenario]
    events = [entry] + [d for d in rebal if variant in d.targets and strategy_uses(strategy, d.g)
                        and (d.status == "ok" or variant == "fallback")]
    mins = [e.exec_min for e in events] + [exit_min]
    spot = [e.exec_spot for e in events] + [exit_spot]
    hedge = [0.0] * len(mins) if strategy == "unhedged" else [e.targets[variant] for e in events] + [0.0]
    rates = [0.0] * (len(mins) - 1) if scenario == "zero_financing" else [rates_of_min(m) for m in mins[:-1]]
    q = [e.q for e in events] if scenario == "implied_carry" else None
    return {"mins": mins, "spot": spot, "hedge": hedge, "rates": rates, "q": q}


def ledger_for(strategy: str, scenario: str, entry: Decision, rebal: list[Decision],
               exit_min: int, exit_spot: float, P0: float, P1: float, rates_of_min,
               keep_events: bool = False) -> dict[str, Any]:
    """Run the ledger of one strategy and scenario."""
    ev = strategy_events(strategy, scenario, entry, rebal, exit_min, exit_spot, rates_of_min)
    t = (np.asarray(ev["mins"], float) - ev["mins"][0]) / MIN_PER_YEAR
    res = run_ledger(t, ev["spot"], ev["hedge"], P0, P1, ev["rates"], ev["q"])
    if keep_events:
        res["events"] = ev
    return res


def simulate_entry(market: Market, start: int, rank: int, is_call: bool, moneyness: str,
                   horizons=HORIZONS, exit_rules=("baseline", "E2"),
                   keep_events: bool = False) -> list[dict[str, Any]]:
    """All horizon/exit-rule outcomes of one prospective entry.

    Returns one record per (horizon, exit rule) with keys ``path`` (metadata, outcome) and
    ``results`` (strategy -> scenario -> ledger dict; empty unless completed).
    """
    days = market.trading_days
    day0 = days[start]
    base = {"source": market.source, "entry_date": day0, "rank": rank,
            "option_type": "CE" if is_call else "PE", "moneyness": moneyness}
    out = []

    def fail(reason, outcome="no_entry", extra=None):
        for h in horizons:
            for rule in exit_rules:
                out.append({"path": {**base, **(extra or {}), "horizon": h, "exit_rule": rule,
                                     "outcome": outcome, "reason": reason}, "results": {}})
        return out

    dd0 = market.get(day0)
    if dd0 is None:
        return fail("missing_session")
    entry_points = session_points(GRIDS["15min"], dd0.session)
    if not entry_points:
        return fail("no_session_grid")
    m0 = entry_points[0]
    key, why = select_contract(dd0, m0, rank, is_call, moneyness)
    if key is None:
        return fail(why)
    pit = dd0.contracts[key].pit
    S0_dec = float(dd0.spot[m0])
    meta = {"strike": key[1], "contract_expiry": key[0], "pit_expiry": pit, "dte_days": pit - (day0 - EPOCH).days,
            "entry_bar_decision": m0, "spot_entry_decision": S0_dec,
            "log_moneyness_entry": math.log(key[1] / S0_dec)}
    hmax = max(horizons)
    calendar = getattr(market, "calendar", days)
    cstart = calendar.index(day0)
    pdays = planned_days(calendar, cstart, hmax, key[0])
    # dataset-boundary exclusions are known at selection (calendar + contract expiry), so they are
    # classified before initiation and never simulated (Phase 5A review: ordering made explicit)
    boundary = {h: boundary_exclusion(market, calendar, cstart, h, pdays[:h], key[0]) for h in horizons}
    entry = decide(dd0, day0, 0, key, pit, m0, need_option=True)
    if entry.status != "ok":
        reason = {"stale_iv_skip": "no_iv_at_entry", "no_execution": "no_entry_execution"}.get(
            entry.status, entry.status)
        for h in horizons:
            for rule in exit_rules:
                b = boundary[h]
                out.append({"path": {**base, **meta, "horizon": h, "exit_rule": rule,
                                     "outcome": b or "eligible_not_initiated",
                                     "reason": BOUNDARY_REASON[b] if b else reason}, "results": {}})
        return out
    P0 = float(dd0.contracts[key].close[entry.exec_bar])
    T0 = (expiry_minutes(pit) - entry.exec_min) / MIN_PER_YEAR
    meta.update({"entry_exec_bar": entry.exec_bar, "S0": entry.exec_spot, "P0": P0, "T_entry_years": T0,
                 "entry_iv_source": entry.iv_source, "entry_iv_age": entry.iv_age,
                 "entry_delta": -entry.targets["primary"]})

    # 15-minute decisions over the longest planned path (shared by every horizon and strategy).
    decisions: list[Decision] = []
    day_data: list[DayData | None] = []
    for off, d in enumerate(pdays):
        if not allowed(market, d):
            day_data.append(None)
            break
        dd = market.get(d)
        day_data.append(dd)
        sess = dd.session if dd is not None else (0, SESSION_MINUTES - 1)
        for g in session_points(GRIDS["15min"], sess):
            if off == 0 and g <= m0:
                continue
            decisions.append(decide(dd, d, off, key, pit, g))

    def rates_of_min(minute: int) -> float:
        day = date.fromordinal(EPOCH.toordinal() + (minute + IST_OFFSET_MIN) // 1440)
        return market.financing_rate(day)

    for h in horizons:
        hdays = pdays[:h]
        if boundary[h]:
            for rule in exit_rules:
                out.append({"path": {**base, **meta, "horizon": h, "exit_rule": rule,
                                     "outcome": boundary[h], "reason": BOUNDARY_REASON[boundary[h]]},
                            "results": {}})
            continue
        assert_development(hdays, allow_holdout=getattr(market, "allow_holdout", False))
        exit_off = len(hdays) - 1
        exit_dd = day_data[exit_off]
        exit_sess = exit_dd.session if exit_dd is not None else (0, SESSION_MINUTES - 1)
        g_exit = max(session_points(GRIDS["15min"], exit_sess))
        s_move = math.nan
        if exit_dd is not None and np.isfinite(exit_dd.spot[min(g_exit, EXIT_GRID_POINT)]):
            s_move = abs(math.log(exit_dd.spot[min(g_exit, EXIT_GRID_POINT)] / S0_dec))
        before_exit = [d for d in decisions if (d.day_off, d.g) < (exit_off, g_exit)]
        for rule in exit_rules:
            path = {**base, **meta, "horizon": h, "exit_rule": rule, "planned_exit_date": hdays[-1],
                    "n_days": len(hdays), "truncated_by_expiry": len(hdays) < h,
                    "abs_log_move_planned": s_move, "e2_triggered": False}
            rebal, exit_try = before_exit, [(exit_off, g_exit)]
            if rule == "E2":
                trig = next((i for i, d in enumerate(before_exit) if _e2_trigger(day_data, d, key[1])), None)
                if trig is not None:
                    rebal = before_exit[:trig]
                    exit_try = [(d.day_off, d.g) for d in before_exit[trig:]] + [(exit_off, g_exit)]
                    path["e2_triggered"] = True
            exit_bar = exit_min = None
            for off, g in exit_try:
                dd = day_data[off]
                if dd is None:
                    continue
                k = execution_bar(dd, key, g, need_option=True)
                if k is not None:
                    exit_bar, exit_off_used, exit_g = k, off, g
                    exit_min = bar_end_minutes(pdays[off], k)
                    break
            if exit_bar is None:
                path.update(outcome="broken", reason="missing_session_at_exit" if exit_dd is None and
                            len(exit_try) == 1 else "no_exit_execution")
                out.append({"path": path, "results": {}})
                continue
            dd = day_data[exit_off_used]
            P1, S1 = float(dd.contracts[key].close[exit_bar]), float(dd.spot[exit_bar])
            rebal_h = [d for d in rebal if (d.day_off, d.g) < (exit_off_used, exit_g)]
            miss = {s: {r: 0 for r in MISS_REASONS} for s in STRATEGIES}
            sched = {s: 0 for s in STRATEGIES}
            for d in rebal_h:
                for s in STRATEGIES:
                    if strategy_uses(s, d.g):
                        sched[s] += 1
                        if d.status != "ok":
                            miss[s][d.status] += 1
            path.update(outcome="completed", reason="ok", exit_date=pdays[exit_off_used],
                        exit_exec_bar=exit_bar, S1=S1, P1=P1, early_exit=(exit_off_used, exit_g) != (exit_off, g_exit),
                        n_missed_15=sum(miss["15min"].values()),
                        clean=sum(miss["15min"].values()) == 0)
            results = {}
            for s in STRATEGIES:
                results[s] = {}
                for sc in (SCENARIOS if rule == "baseline" else ("baseline",)):
                    res = ledger_for(s, sc, entry, rebal_h, exit_min, S1, P0, P1, rates_of_min,
                                     keep_events)
                    res["scheduled"] = sched[s]
                    res["missed"] = sum(miss[s].values())
                    res.update({f"missed_{r}": miss[s][r] for r in MISS_REASONS})
                    results[s][sc] = res
            rec = {"path": path, "results": results}
            if keep_events:
                rec["decisions"] = rebal_h
                rec["entry_decision"] = entry
            out.append(rec)
    return out


def _e2_trigger(day_data, d: Decision, K: float) -> bool:
    dd = day_data[d.day_off]
    if dd is None or not np.isfinite(dd.spot[d.g]):
        return False
    return abs(K / dd.spot[d.g] - 1.0) > E2_THRESHOLD
