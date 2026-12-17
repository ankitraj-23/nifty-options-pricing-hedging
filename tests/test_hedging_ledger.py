"""Hand-calculated and property tests of the self-financing ledger (hedging.ledger)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hedging.ledger import reference_ledger, run_ledger

DAY = 1.0 / 365.0
MIN = DAY / 1440.0


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def check_reconciles(res):
    parts = res["option"] + res["hedge"] + res["carry"] + res["financing"] - res["cost_fv"]
    assert close(parts, res["net"])
    assert close(res["hedge"], res["hedge_price_pnl"])


# --------------------------------------------------------------- hand-calculated ledgers


def test_hand_calculated_three_event_ledger_zero_rate():
    # long call bought at 100, hedge -0.5 at S=24000, rebalanced to -0.6 at 24100, closed at 24050
    t = [0.0, 15 * MIN, 30 * MIN]
    s = [24000.0, 24100.0, 24050.0]
    h = [-0.5, -0.6, 0.0]
    res = run_ledger(t, s, h, 100.0, 130.0, 0.0, cost_bp=1.0)
    # trade cash flows: +0.5*24000 = 12000, +0.1*24100 = 2410, -0.6*24050 = -14430
    assert close(res["hedge"], 12000 + 2410 - 14430)          # = -20
    # = sum h_i (S_{i+1} - S_i): -0.5*100 + -0.6*(-50) = -50 + 30 = -20
    assert close(res["hedge"], -20.0)
    assert close(res["option"], 30.0)
    cost = (0.5 * 24000 + 0.1 * 24100 + 0.6 * 24050) * 1e-4   # 1.2 + 0.241 + 1.443
    assert close(res["cost_raw"], cost) and close(res["cost_fv"], cost)
    assert close(res["net"], 30.0 - 20.0 - cost)
    assert res["n_trades"] == 3
    assert close(res["turnover_units"], 0.5 + 0.1 + 0.6)
    ref = reference_ledger(t, s, h, 100.0, 130.0, 0.0, cost_bp=1.0)
    assert close(ref["terminal"], res["net"])
    ev = ref["events"]
    assert close(ev[0]["cash"], -100.0 + 12000.0 - 1.2)           # premium paid, short proceeds kept
    assert close(ev[1]["cash"], ev[0]["cash"] + 2410.0 - 0.241)
    assert close(ev[2]["cash"], ev[1]["cash"] + 130.0 - 14430.0 - 1.443)
    check_reconciles(res)


def test_overnight_financing_exact():
    # premium 100 borrowed at 6.5% from 15:16 to 09:16 next day (18 h), unhedged
    t = [0.0, 18.0 / 24.0 * DAY]
    res = run_ledger(t, [24000.0, 24000.0], [0.0, 0.0], 100.0, 100.0, 0.065)
    expected = -100.0 * (math.exp(0.065 * t[1]) - 1.0)
    assert close(res["financing"], expected)
    assert close(res["net"], expected)
    assert close(res["discount"], math.exp(-0.065 * t[1]))
    check_reconciles(res)


def test_weekend_accrual_uses_calendar_time():
    # Friday 15:16 -> Monday 15:16 = 3 calendar days; a short hedge's proceeds earn interest
    t = [0.0, 3 * DAY]
    res = run_ledger(t, [24000.0, 24000.0], [-0.5, 0.0], 100.0, 100.0, 0.06)
    cash0 = -100.0 + 0.5 * 24000.0
    assert close(res["financing"], cash0 * (math.exp(0.06 * 3 * DAY) - 1.0))
    one_day = run_ledger([0.0, DAY], [24000.0, 24000.0], [-0.5, 0.0], 100.0, 100.0, 0.06)
    assert res["financing"] > 2.9 * one_day["financing"]


def test_implied_carry_flow_and_no_double_count():
    # long hedge 0.4 held 2 days with q = 2%: carry = 0.4 * 0.02 * S * dt; cash still at r only
    t = [0.0, 2 * DAY]
    res = run_ledger(t, [24000.0, 24000.0], [0.4, 0.0], 0.0, 0.0, 0.05, carry_q=[0.02])
    assert close(res["carry"], 0.4 * 0.02 * 24000.0 * 2 * DAY)
    assert close(res["financing"], -0.4 * 24000.0 * (math.exp(0.05 * 2 * DAY) - 1.0))
    ref = reference_ledger(t, [24000.0, 24000.0], [0.4, 0.0], 0.0, 0.0, 0.05, carry_q=[0.02])
    assert close(ref["terminal"], res["net"])


# --------------------------------------------------------------- deterministic paths


@pytest.mark.parametrize("direction", [+1, -1])
def test_deterministic_trend_hedge_pnl(direction):
    s = 24000.0 + direction * np.arange(6) * 20.0
    h = np.array([-0.5, -0.5, -0.5, -0.5, -0.5, 0.0])
    res = run_ledger(np.arange(6) * MIN, s, h, 50.0, 50.0, 0.0)
    assert close(res["hedge"], -0.5 * direction * 100.0)       # short hedge loses when S rises
    check_reconciles(res)


def test_constant_spot_rebalancing_creates_no_cash():
    rng = np.random.default_rng(1)
    h = np.r_[rng.uniform(-1, 1, 20), 0.0]
    res = run_ledger(np.arange(21) * MIN, np.full(21, 24000.0), h, 80.0, 80.0, 0.0)
    # exact up to float64 rounding of 24,000-point cash flows
    assert abs(res["net"]) < 1e-9 and abs(res["hedge"]) < 1e-9


def test_no_rebalancing_static_and_unhedged_turnover():
    t, s = [0.0, DAY], [24000.0, 24300.0]
    static = run_ledger(t, s, [-0.55, 0.0], 100.0, 250.0, 0.0)
    assert static["n_trades"] == 2 and close(static["turnover_units"], 1.10)
    assert close(static["hedge"], -0.55 * 300.0)
    unhedged = run_ledger(t, s, [0.0, 0.0], 100.0, 250.0, 0.0, cost_bp=10.0)
    assert unhedged["turnover_units"] == 0.0 and unhedged["cost_fv"] == 0.0 and unhedged["n_trades"] == 0
    assert close(unhedged["net"], 150.0)


def test_initial_establishment_and_final_liquidation_once():
    ref = reference_ledger([0.0, MIN, 2 * MIN], [100.0, 101.0, 102.0], [-0.3, -0.7, 0.0], 5.0, 6.0, 0.0)
    ev = ref["events"]
    assert close(ev[0]["trade_cf"], 0.3 * 100.0) and close(ev[0]["option_cf"], -5.0)
    assert close(ev[-1]["trade_cf"], -0.7 * 102.0) and close(ev[-1]["option_cf"], 6.0)
    assert sum(e["option_cf"] != 0 for e in ev) == 2           # premium once, sale once


# --------------------------------------------------------------- properties


def random_case(rng, n=None):
    n = n or int(rng.integers(2, 40))
    t = np.cumsum(np.r_[0.0, rng.uniform(1, 1000, n - 1)]) * MIN
    s = 24000.0 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    h = np.r_[rng.uniform(-1, 1, n - 1), 0.0]
    rates = rng.uniform(0.0, 0.08, n - 1)
    q = rng.uniform(-0.04, 0.04, n - 1)
    return t, s, h, float(rng.uniform(1, 300)), float(rng.uniform(0.05, 400)), rates, q


@pytest.mark.parametrize("seed", range(25))
def test_vectorised_equals_reference_and_reconciles(seed):
    rng = np.random.default_rng(seed)
    t, s, h, p0, p1, rates, q = random_case(rng)
    for bp in (0.0, 2.0, 10.0):
        res = run_ledger(t, s, h, p0, p1, rates, q, cost_bp=bp)
        ref = reference_ledger(t, s, h, p0, p1, rates, q, cost_bp=bp)
        assert close(res["net"], ref["terminal"], 1e-10)
        check_reconciles(res)


@pytest.mark.parametrize("seed", range(25))
def test_costs_never_improve_net_and_are_linear(seed):
    rng = np.random.default_rng(100 + seed)
    t, s, h, p0, p1, rates, q = random_case(rng)
    gross = run_ledger(t, s, h, p0, p1, rates, q)
    prev = gross["net"]
    for bp in (0.5, 1, 2, 5, 10):
        net = run_ledger(t, s, h, p0, p1, rates, q, cost_bp=bp)
        assert net["net"] <= prev + 1e-9
        assert close(net["net"], gross["gross"] - bp * 1e-4 * gross["turnover_fv"], 1e-10)
        assert close(net["gross"], gross["gross"], 1e-12)
        prev = net["net"]


def test_validation_errors():
    with pytest.raises(ValueError):
        run_ledger([0.0, 1.0], [1.0, 1.0], [0.5, 0.5], 1.0, 1.0, 0.0)       # not liquidated
    with pytest.raises(ValueError):
        run_ledger([1.0, 0.0], [1.0, 1.0], [0.5, 0.0], 1.0, 1.0, 0.0)       # time reversed
    with pytest.raises(ValueError):
        run_ledger([0.0, 1.0], [1.0, np.nan], [0.5, 0.0], 1.0, 1.0, 0.0)    # missing price
