"""Synthetic tests of the hedging engine: timing, IV sourcing, delta, paths and the holdout guard."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone

import numpy as np
import pytest

from data.hedging_feasibility import PathInputs, select_entry
from hedging import engine
from hedging.engine import (IV_MAX_AGE, decide, execution_bar, forward_delta, hedge_deltas,
                            select_contract, select_iv_row, simulate_entry)
from hedging.guard import HOLDOUT_START, HoldoutViolation, assert_development, development_days
from hedging.market import EPOCH, SESSION_MINUTES, Market, official_trading_days
from hedging.synthetic import SyntheticMarket, make_day, weekdays
from pricing.conventions import time_to_expiry
from pricing.greeks import delta as bsm_delta

MON = date(2025, 1, 6)
DAYS = weekdays(MON, 8)             # Mon 6 .. Wed 15 Jan 2025
EXPIRY = DAYS[3]                    # Thu 9 Jan
SIG, R = 0.15, 0.065


def flat_day(day, spot=24000.0, strikes=(23900.0, 24000.0, 24100.0), expiry=EXPIRY, **kw):
    s = np.full(SESSION_MINUTES, float(spot)) if np.isscalar(spot) else np.asarray(spot, float)
    return make_day(day, s, strikes, expiry, sigma=kw.pop("sigma", SIG), r=kw.pop("r", R),
                    q=kw.pop("q", 0.0), **kw)


def market(days=DAYS[:3], trading=DAYS, **kw):
    return SyntheticMarket([flat_day(d, **kw) for d in days], trading_days=list(trading))


def key(K=24000.0, call=True, expiry=EXPIRY):
    return ((expiry - EPOCH).days, K, call)


def completed(recs, horizon, rule="baseline"):
    rec = next(r for r in recs if r["path"]["horizon"] == horizon and r["path"]["exit_rule"] == rule)
    return rec


# ------------------------------------------------------------------ time and delta


def test_time_to_expiry_matches_pricing_convention():
    m = 100
    end = datetime(2025, 1, 6, 3, 45, tzinfo=timezone.utc).timestamp() / 60 + m + 1
    assert engine.bar_end_minutes(MON, m) == int(end)
    T = (engine.expiry_minutes((EXPIRY - EPOCH).days) - engine.bar_end_minutes(MON, m)) / engine.MIN_PER_YEAR
    valuation = datetime.fromtimestamp(end * 60, tz=timezone.utc)
    assert T == pytest.approx(time_to_expiry(valuation, EXPIRY), rel=1e-12)


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("K", [23000.0, 24000.0, 25000.0])
def test_spot_delta_equals_bsm_delta_and_signs(call, K):
    S, T, r, q, sig = 24000.0, 7 / 365, 0.065, -0.02, 0.14
    F, D = S * math.exp((r - q) * T), math.exp(-r * T)
    row = engine.IVRow(0, call, "otm_own", sig, F, D, T, S)
    d = hedge_deltas(row, K, call, S, T)
    assert d["primary"] == pytest.approx(float(bsm_delta(S, K, T, r, q, sig, "call" if call else "put")), abs=1e-12)
    assert d["updated"] == pytest.approx(d["primary"], abs=1e-12)        # same instant -> same delta
    assert d["additive"] == pytest.approx(D * d["delta_fwd"], abs=1e-15)
    assert d["q"] == pytest.approx(q, abs=1e-12)
    # long option: target hedge = -delta -> short index for a call, long index for a put
    assert (-d["primary"] < 0) if call else (-d["primary"] > 0)


def test_put_call_delta_parity_with_one_discount():
    S, T, r, sig, K = 24000.0, 10 / 365, 0.06, 0.13, 24100.0
    F, D = S * math.exp(r * T), math.exp(-r * T)
    row = engine.IVRow(0, True, "otm_own", sig, F, D, T, S)
    c = hedge_deltas(row, K, True, S, T)["primary"]
    p = hedge_deltas(row, K, False, S, T)["primary"]
    assert c - p == pytest.approx(D * F / S, abs=1e-14)      # = exp(-qT): discount applied once


# ------------------------------------------------------------------ IV sourcing


def test_opposite_otm_leg_iv_recomputes_held_delta():
    dd = flat_day(MON)
    k_call = key(23900.0, True)                          # ITM call (K < F): OTM leg is the put
    put = dd.iv[key(23900.0, False)]
    put.iv[:] = 0.20                                      # distinguish the legs' IVs
    row = select_iv_row(dd, k_call, 50)
    assert row.source == "otm_opposite" and not row.leg_is_call and row.iv == 0.20
    d = hedge_deltas(row, 23900.0, True, dd.spot[50], row.T)
    q = R - math.log(row.F / row.S) / row.T
    expect_call = float(bsm_delta(row.S, 23900.0, row.T, R, q, 0.20, "call"))
    expect_put = float(bsm_delta(row.S, 23900.0, row.T, R, q, 0.20, "put"))
    assert d["primary"] == pytest.approx(expect_call, abs=1e-12)
    assert abs(d["primary"] - expect_put) > 0.5          # never the opposite option's delta


def test_own_leg_when_otm_and_fallback_when_only_itm_own_row():
    dd = flat_day(MON)
    assert select_iv_row(dd, key(24100.0, True), 40).source == "otm_own"
    dd.iv[key(23900.0, False)].iv[:] = np.nan            # no put row: ITM call falls back to own
    assert select_iv_row(dd, key(23900.0, True), 40).source == "own_fallback"


def test_stale_iv_rejected_after_15_minutes():
    dd = flat_day(MON)
    k = key(24100.0, True)
    for leg in (dd.iv[k], dd.iv[key(24100.0, False)]):
        leg.iv[:] = np.nan
    dd.iv[k].iv[100] = SIG
    assert select_iv_row(dd, k, 100 + IV_MAX_AGE).bar == 100          # age 15: allowed
    assert select_iv_row(dd, k, 100 + IV_MAX_AGE + 1) is None          # age 16: rejected
    d = decide(dd, MON, 0, k, k[0], 100 + IV_MAX_AGE + 1)
    assert d.status == "stale_iv_skip"


def test_no_future_information_in_decisions():
    dd = flat_day(MON)
    k = key(24100.0, True)
    for leg in (dd.iv[k], dd.iv[key(24100.0, False)]):
        leg.iv[:] = np.nan
    dd.iv[k].iv[61] = 0.30                                # only a row *after* the decision bar
    assert select_iv_row(dd, k, 60) is None
    base = decide(flat_day(MON), MON, 0, k, k[0], 60)
    future = flat_day(MON)
    future.spot[61:] *= 1.05                              # change everything after bar 60
    for leg in future.iv.values():
        leg.iv[61:] = 0.5
    changed = decide(future, MON, 0, k, k[0], 60)
    assert changed.targets == base.targets                # target fixed before execution price
    assert changed.exec_bar == 61 and changed.exec_spot == pytest.approx(24000 * 1.05)


def test_execution_is_next_valid_bar_never_the_decision_bar():
    dd = flat_day(MON)
    k = key()
    dd.spot[61:63] = np.nan
    assert execution_bar(dd, k, 60, False) == 63
    dd.spot[61:66] = np.nan
    assert execution_bar(dd, k, 60, False) is None        # window g+1..g+5 exhausted
    assert decide(dd, MON, 0, k, k[0], 60).status == "no_execution"
    dd2 = flat_day(MON)
    dd2.contracts[k].traded[1:3] = False                  # option needs a traded bar to execute
    assert execution_bar(dd2, k, 0, True) == 3
    assert execution_bar(dd2, k, 0, False) == 1


def test_missing_session_decision():
    assert decide(None, MON, 1, key(), key()[0], 0).status == "missing_session"


# ------------------------------------------------------------------ selection


def test_atm_selection_matches_feasibility_rule():
    dd = flat_day(MON, spot=24040.0, strikes=(23900.0, 24000.0, 24100.0))
    later = flat_day(MON, strikes=(24000.0,), expiry=DAYS[4])
    dd.contracts.update(later.contracts)
    inp = PathInputs(trading_days=[MON])
    inp.spot_ok[MON] = np.isfinite(dd.spot)
    inp.spot_at[MON] = dd.spot
    for k, c in dd.contracts.items():
        inp.add(k, MON, c.observed, c.traded, c.pit)
    for rank in (1, 2):
        for call in (True, False):
            ours, _ = select_contract(dd, 0, rank, call, "ATM")
            assert ours == select_entry(inp, MON, rank, call, "observed")


def test_moneyness_selection_sides():
    dd = flat_day(MON, spot=24000.0, strikes=tuple(range(23500, 24550, 50)))
    assert select_contract(dd, 0, 1, True, "OTM")[0][1] == 24250.0     # 1% above for a call
    assert select_contract(dd, 0, 1, True, "ITM")[0][1] == 23750.0
    assert select_contract(dd, 0, 1, False, "OTM")[0][1] == 23750.0    # 1% below for a put
    assert select_contract(dd, 0, 1, False, "ITM")[0][1] == 24250.0
    narrow = flat_day(MON, strikes=(24000.0,))
    assert select_contract(narrow, 0, 1, True, "OTM") == (None, "no_strike_in_band")


# ------------------------------------------------------------------ paths and strategies


def test_completed_intraday_path_strategies_and_schedule_identity():
    recs = simulate_entry(market(), 0, 1, True, "ATM", horizons=(1, 2))
    rec = completed(recs, 1)
    assert rec["path"]["outcome"] == "completed"
    res = rec["results"]
    assert res["unhedged"]["baseline"]["turnover_units"] == 0.0
    assert res["static"]["baseline"]["n_trades"] == 2                  # establish + liquidate only
    assert res["daily"]["baseline"]["scheduled"] == 0                   # H=1: daily == static
    for f in ("net", "gross", "turnover_fv", "n_trades"):
        assert res["daily"]["baseline"][f] == res["static"]["baseline"][f]
    assert res["15min"]["baseline"]["scheduled"] == 23                 # bars 15..345
    assert res["60min"]["baseline"]["scheduled"] == 5                  # 60..300
    assert res["30min"]["baseline"]["scheduled"] == 11
    p = rec["path"]
    assert p["entry_exec_bar"] == 1 and p["exit_exec_bar"] == 361       # next bar after decisions
    two = completed(recs, 2)["results"]
    assert two["daily"]["baseline"]["scheduled"] == 1                   # day-0 15:15 only
    assert two["15min"]["baseline"]["scheduled"] == 24 + 24             # day 0: 15..360, day 1: 0..345


def test_flat_market_constant_vol_hedged_pnl_is_small_and_consistent():
    rec = completed(simulate_entry(market(), 0, 1, True, "ATM", horizons=(1,)), 1)
    for s in engine.STRATEGIES:
        for sc in engine.SCENARIOS:
            res = rec["results"][s][sc]
            parts = res["option"] + res["hedge"] + res["carry"] + res["financing"] - res["cost_fv"]
            assert parts == pytest.approx(res["net"], abs=1e-8)
    # constant spot: the hedge earns nothing; option P&L is pure time decay
    assert rec["results"]["15min"]["baseline"]["hedge"] == pytest.approx(0.0, abs=1e-8)


def test_missed_rebalance_keeps_hedge_and_is_recorded():
    m = market()
    dd = m.days[DAYS[0]]
    for leg in dd.iv.values():
        leg.iv[100:121] = np.nan                         # decision at bar 120 has no IV <= 15 min
    rec = completed(simulate_entry(m, 0, 1, True, "ATM", horizons=(1,)), 1)
    r15 = rec["results"]["15min"]["baseline"]
    assert r15["missed_stale_iv_skip"] == 1 and r15["missed"] == 1
    assert r15["n_trades"] <= r15["scheduled"] - 1 + 2
    assert rec["results"]["60min"]["baseline"]["missed_stale_iv_skip"] == 1    # 120 is on the 60 grid
    assert rec["results"]["daily"]["baseline"]["missed"] == 0
    assert rec["path"]["clean"] is False


def test_contract_disappearance_breaks_path_without_pnl():
    m = market()
    k = key()
    m.days[DAYS[0]].contracts[k].traded[361:] = False     # option never trades after the exit decision
    rec = completed(simulate_entry(m, 0, 1, True, "ATM", horizons=(1,)), 1)
    assert rec["path"]["outcome"] == "broken" and rec["path"]["reason"] == "no_exit_execution"
    assert rec["results"] == {}                           # no invented terminal price


def test_missing_exit_session_is_broken_and_missing_middle_session_is_missed():
    m = SyntheticMarket([flat_day(d) for d in (DAYS[0], DAYS[2])], trading_days=DAYS)   # Tue missing
    recs = simulate_entry(m, 0, 1, True, "ATM", horizons=(2, 3))
    two = completed(recs, 2)
    assert two["path"]["outcome"] == "broken" and two["path"]["reason"] == "missing_session_at_exit"
    three = completed(recs, 3)
    assert three["path"]["outcome"] == "completed"
    assert three["results"]["15min"]["baseline"]["missed_missing_session"] == 25
    assert three["results"]["daily"]["baseline"]["missed_missing_session"] == 1


def test_path_cut_at_expiry_and_no_trade_after_expiry():
    recs = simulate_entry(market(days=DAYS[2:6], trading=DAYS), 2, 1, True, "ATM", horizons=(5,))
    p = completed(recs, 5)["path"]
    assert p["truncated_by_expiry"] and p["exit_date"] == EXPIRY and p["n_days"] == 2


def test_no_iv_at_entry_and_no_entry_execution():
    m = market()
    for leg in m.days[DAYS[0]].iv.values():
        leg.iv[:1] = np.nan
    assert simulate_entry(m, 0, 1, True, "ATM", horizons=(1,))[0]["path"]["reason"] == "no_iv_at_entry"
    m2 = market()
    m2.days[DAYS[0]].contracts[key()].traded[1:6] = False
    assert simulate_entry(m2, 0, 1, True, "ATM", horizons=(1,))[0]["path"]["reason"] == "no_entry_execution"


def test_e2_prospective_exit_on_large_move():
    s = np.full(SESSION_MINUTES, 24000.0)
    s[200:] = 24500.0                                     # +2.1% from the strike at bar 200
    m = SyntheticMarket([flat_day(DAYS[0], spot=s)], trading_days=DAYS)
    recs = simulate_entry(m, 0, 1, True, "ATM", horizons=(1,))
    e2 = completed(recs, 1, "E2")
    assert e2["path"]["e2_triggered"] and e2["path"]["early_exit"]
    assert e2["path"]["exit_exec_bar"] == 211             # decision at grid 210, next bar
    assert not completed(recs, 1)["path"]["early_exit"]


def test_put_hedge_is_long_index():
    rec = completed(simulate_entry(market(), 0, 1, False, "ATM", horizons=(1,)), 1)
    assert rec["path"]["entry_delta"] < 0                 # put delta < 0 -> hedge quantity > 0


# ------------------------------------------------------------------ holdout protection


def test_guard_functions():
    assert_development([date(2026, 3, 31)])
    with pytest.raises(HoldoutViolation):
        assert_development([date(2026, 3, 31), HOLDOUT_START])
    assert development_days([HOLDOUT_START, date(2025, 1, 1)]) == [date(2025, 1, 1)]


def test_path_crossing_holdout_is_excluded_and_never_loaded():
    last_dev = [date(2026, 3, 26), date(2026, 3, 27), date(2026, 3, 30)]
    trading = last_dev + [date(2026, 3, 31), HOLDOUT_START, date(2026, 4, 2)]
    exp = date(2026, 4, 2)
    days = [flat_day(d, expiry=exp) for d in last_dev + [date(2026, 3, 31)]]

    class Spy(SyntheticMarket):
        requested: list = []

        def get(self, day):
            self.requested.append(day)
            assert_development(day)
            return super().get(day)

    m = Spy(days, trading_days=trading)
    recs = simulate_entry(m, 2, 1, True, "ATM", horizons=(1, 2, 3))
    out = {r["path"]["horizon"]: r["path"]["outcome"] for r in recs if r["path"]["exit_rule"] == "baseline"}
    assert out == {1: "completed", 2: "completed", 3: "excluded_holdout_crossing"}
    assert max(m.requested) < HOLDOUT_START


def test_market_refuses_holdout_dates(tmp_path):
    with pytest.raises(HoldoutViolation):
        Market("rahul", processed=tmp_path, derived=tmp_path,
               trading_days=[date(2026, 3, 31), HOLDOUT_START])
    m = Market("rahul", processed=tmp_path, derived=tmp_path, trading_days=[date(2026, 3, 31)])
    with pytest.raises(HoldoutViolation):
        m.get(HOLDOUT_START)


def test_official_development_days_stop_before_holdout():
    days = official_trading_days("rahul")
    assert days and max(days) < HOLDOUT_START and len(days) == 309
    assert len(official_trading_days("senthil")) == 249


def test_forward_delta_matches_closed_form():
    assert forward_delta(0.2, 100.0, 100.0, 1.0, True) == pytest.approx(0.5398278372770290, abs=1e-14)


def test_planning_uses_full_calendar_so_holdout_crossing_is_excluded_not_shortened():
    dev = [date(2026, 3, 26), date(2026, 3, 27), date(2026, 3, 30), date(2026, 3, 31)]
    cal = dev + [HOLDOUT_START, date(2026, 4, 2)]
    m = SyntheticMarket([flat_day(d, expiry=date(2026, 4, 9)) for d in dev], trading_days=dev, calendar=cal)
    recs = simulate_entry(m, 2, 1, True, "ATM", horizons=(1, 2, 3), exit_rules=("baseline",))
    out = {r["path"]["horizon"]: (r["path"]["outcome"], r["path"].get("n_days")) for r in recs}
    assert out[1] == ("completed", 1) and out[2] == ("completed", 2)
    assert out[3][0] == "excluded_holdout_crossing"        # not silently shortened to 2 days


def test_sample_end_excluded_but_expiry_truncation_kept():
    days = DAYS[:3]
    late = SyntheticMarket([flat_day(d, expiry=DAYS[6]) for d in days], trading_days=days)
    rec = simulate_entry(late, 1, 1, True, "ATM", horizons=(3,), exit_rules=("baseline",))[0]
    assert rec["path"]["outcome"] == "excluded_sample_end"
    early = SyntheticMarket([flat_day(d, expiry=DAYS[2]) for d in days], trading_days=days)
    rec = simulate_entry(early, 1, 1, True, "ATM", horizons=(3,), exit_rules=("baseline",))[0]
    assert rec["path"]["outcome"] == "completed" and rec["path"]["truncated_by_expiry"]
    assert rec["path"]["n_days"] == 2
