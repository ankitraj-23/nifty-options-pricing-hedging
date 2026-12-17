"""Regression tests for the Phase 5A methodological review (development only; no holdout run).

Covers: exact break-even sign analysis (known roots, linear / degenerate / double-root / no-root
cases, mean criterion, dense-grid agreement, bootstrap classification), multiplicity helpers
(Holm, BH, Romano-Wolf, null-centred p-values), the independent discounted-gains identity and the
interest on early costs, the trading-time clock identity, the exploratory IV fallback, boundary
exclusions before initiation, the synthetic leading-order theory, the decomposition identity,
and the candidate-freeze / holdout authorisation checks.
"""

from __future__ import annotations

import inspect
import json
import math
from datetime import date

import numpy as np
import pytest

from hedging import (audit, decompose, engine, experiment, freeze, holdout, inference, inspect_path,
                     market, reconcile, report, report_review, review, stats)
from hedging.engine import IVRow, hedge_deltas, simulate_entry, trading_time_ratio
from hedging.guard import HOLDOUT_START, assert_development
from hedging.identity import discounted_gains_pv
from hedging.ledger import run_ledger
from hedging.stats import (bootstrap_break_even, cost_crossings, grid_crossings, loss_coefficients,
                           quadratic_crossings)
from hedging.synthetic import SyntheticMarket, gbm_spot, make_day, theory_variance, weekdays

DAYS = weekdays(date(2025, 1, 6), 8)
EXPIRY = DAYS[3]


def flat(day, spot=24000.0, expiry=EXPIRY):
    return make_day(day, np.full(375, spot), (23900.0, 24000.0, 24100.0), expiry, sigma=0.15, r=0.065, q=0.0)


# ------------------------------------------------------------------ break-even mathematics
def test_two_positive_roots_finer_worse_at_zero():
    r = quadratic_crossings(1.0, -7.0, 10.0)                  # (c-2)(c-5): b better at 0
    assert r["crossings_bp"] == pytest.approx([2.0, 5.0])
    assert [iv["better"] for iv in r["intervals"]] == ["b", "a", "b"]
    assert r["break_even_bp"] is None                           # a not better just above zero


def test_two_positive_roots_finer_better_at_zero():
    r = quadratic_crossings(-1.0, 7.0, -10.0)
    assert r["break_even_bp"] == pytest.approx(2.0)
    assert r["crossings_bp"] == pytest.approx([2.0, 5.0])
    assert [iv["better"] for iv in r["intervals"]] == ["a", "b", "a"]


def test_linear_degenerate_no_root_and_touching_cases():
    assert quadratic_crossings(0.0, 1.0, -3.0)["break_even_bp"] == pytest.approx(3.0)
    assert quadratic_crossings(0.0, 1.0, -3.0)["kind"] == "linear"
    assert quadratic_crossings(0.0, 0.0, 0.0)["kind"] == "degenerate_identical"
    const = quadratic_crossings(0.0, 0.0, -1.0)
    assert const["break_even_bp"] is None and const["intervals"][0]["better"] == "a"
    nr = quadratic_crossings(1.0, 0.0, 1.0)
    assert nr["kind"] == "quadratic_no_real_root" and nr["intervals"][0]["better"] == "b"
    touch = quadratic_crossings(1.0, -4.0, 4.0)                 # (c-2)^2: touches, never crosses
    assert touch["crossings_bp"] == [] and len(touch["intervals"]) == 1
    neg = quadratic_crossings(1.0, 3.0, 2.0)                    # roots -1, -2 only
    assert neg["crossings_bp"] == [] and neg["intervals"][0]["better"] == "b"


@pytest.mark.parametrize("crit", ["rmse", "sd", "mean"])
@pytest.mark.parametrize("seed", range(4))
def test_cost_crossings_match_dense_grid_recomputation(crit, seed):
    rng = np.random.default_rng(seed)
    g_b = rng.normal(0.5, 30, 500)
    g_a = 0.6 * g_b + rng.normal(0.8, 5, 500)
    a_b = 1e-4 * rng.uniform(20_000, 30_000, 500)
    a_a = a_b * rng.uniform(2.0, 3.0, 500)
    res = cost_crossings(g_a, a_a, g_b, a_b, crit)
    grid = np.arange(0, 60, 0.002)
    num = grid_crossings(g_a, a_a, g_b, a_b, crit, grid)
    ana = [x for x in res["crossings_bp"] if x < 60]
    assert len(num) == len(ana)
    for x, y in zip(ana, num):
        assert abs(x - y) <= 0.0021


def test_mse_identity_and_mean_break_even():
    rng = np.random.default_rng(7)
    g, a = rng.normal(0, 10, 300), rng.uniform(1, 3, 300)
    for c in (0.0, 1.5, 7.0):
        x = g - c * a
        assert np.mean(x * x) == pytest.approx(np.mean(g * g) - 2 * c * np.mean(g * a) + c * c * np.mean(a * a))
    g2, a2 = g + 2.0, a * 2.0
    A, B, C = loss_coefficients(g2, a2, g, a, "mean")
    assert A == 0.0 and -C / B == pytest.approx((g2.mean() - g.mean()) / (a2.mean() - a.mean()))


def test_bootstrap_break_even_unit_weights_reproduce_point_estimate():
    rng = np.random.default_rng(3)
    g_b = rng.normal(0, 30, 200)
    g_a = 0.5 * g_b + rng.normal(0, 4, 200)
    a_b, a_a = np.full(200, 2.0), np.full(200, 5.0)
    W = np.ones((5, 200))
    b = bootstrap_break_even(W, g_a, a_a, g_b, a_b, "rmse")
    pt = cost_crossings(g_a, a_a, g_b, a_b, "rmse")["break_even_bp"]
    assert b["median"] == pytest.approx(pt, rel=1e-5)
    worse = bootstrap_break_even(W, g_b, a_a, g_a, a_b, "rmse")   # finer = the dispersed one
    assert worse["share_not_better_at_zero"] == 1.0 and worse["poorly_identified"]


# ------------------------------------------------------------------ multiplicity
def test_holm_bh_and_romano_wolf_properties():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert inference.holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert inference.bh(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    rng = np.random.default_rng(0)
    Tstar = rng.standard_normal((4000, 5))
    T = np.array([4.0, 0.1, 2.5, -3.0, 0.5])
    rw = inference.romano_wolf(T, Tstar)
    order = np.argsort(-np.abs(T))
    assert np.all(np.diff(rw[order]) >= 0)                       # monotone in |T|
    assert rw[0] < 0.01 and rw[1] > 0.5


def _cells(effect, n=400, nd=120, seed=0):
    rng = np.random.default_rng(seed)
    dates = np.sort(rng.integers(0, nd, n)) + 738000
    base = rng.normal(0, 20, n)
    noise = lambda s: rng.normal(0, s, n)
    gross = {"static": base + noise(30), "daily": base + noise(25), "60min": base + noise(10),
             "30min": base + noise(10 - effect), "15min": base + noise(10 - effect)}
    turn = {s: np.full(n, 1e4 * (i + 1)) for i, s in enumerate(gross)}
    return {"cell": {"source": "x", "horizon": 2, "option_type": "CE", "moneyness": "ATM"},
            "dates": dates, "gross": gross, "turn": turn, "n_paths": n, "n_dates": int(np.unique(dates).size)}


def test_null_centred_bootstrap_detects_effect_and_not_null():
    res = inference.analyse({"x": [_cells(6.0)]}, reps=999, blocks=(10,))
    s = res["families"]["sd_gross:30min-60min"]["by_block"]["10"]["summary"]
    assert s["holm"]["negative"] == 1
    s15 = res["families"]["sd_gross:15min-30min"]["by_block"]["10"]["cells"][0]
    assert s15["p"] > 0.01                                        # same noise level: no effect


# ------------------------------------------------------------------ accounting identity
@pytest.mark.parametrize("seed", range(5))
def test_discounted_gains_identity_equals_ledger(seed):
    rng = np.random.default_rng(seed)
    n = 9
    t = np.sort(rng.uniform(0, 5 / 365, n))
    t[0] = 0.0
    s = 24000 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    h = np.r_[rng.uniform(-0.8, 0.8, n - 1), 0.0]
    r = rng.uniform(0.0, 0.08, n - 1)
    q = rng.uniform(-0.02, 0.03, n - 1)
    for bp in (0.0, 5.0):
        idn = discounted_gains_pv(t, s, h, 150.0, 170.0, r, q, bp)
        led = run_ledger(t, s, h, 150.0, 170.0, r, q, bp)
        assert idn["pv"] == pytest.approx(led["net_pv"], abs=1e-9)
        if bp:
            # interest on early costs: PV of costs exceeds the exit-discounted undiscounted sum
            assert idn["cost_pv"] > idn["cost_discounted_from_exit"]
            assert idn["cost_pv"] == pytest.approx(led["cost_fv"] * led["discount"], rel=1e-12)


# ------------------------------------------------------------------ delta clocks and IV fallback
def test_trading_clock_identical_at_row_instant_and_consistent_when_updated():
    row = IVRow(100, True, "otm_own", 0.14, 24100.0, math.exp(-0.065 * 0.02), 0.02, 24000.0)
    d = hedge_deltas(row, 24000.0, True, 24000.0, 0.02, tt_ratio=1.0)
    assert d["updated_tt"] == pytest.approx(d["primary"], abs=1e-14)
    d2 = hedge_deltas(row, 24000.0, True, 24030.0, 0.0195, tt_ratio=0.0195 / 0.02)
    assert d2["updated_tt"] == pytest.approx(d2["updated"], abs=1e-14)
    d3 = hedge_deltas(row, 24000.0, True, 24030.0, 0.0195, tt_ratio=0.97)
    assert d3["updated_tt"] != pytest.approx(d3["updated"], abs=1e-9)


def test_trading_time_ratio_counts_session_minutes():
    pit = (EXPIRY - market.EPOCH).days
    tm0 = 374 + 375                                          # rest of today + expiry day (Thu after Wed)
    assert trading_time_ratio(DAYS[2], pit, 100, 115) == pytest.approx((tm0 - 115) / (tm0 - 100))


def test_iv_fallback_rebalances_only_in_its_scenario():
    days = [flat(d) for d in DAYS[:3]]
    m = SyntheticMarket(days, trading_days=DAYS)
    for leg in m.days[DAYS[0]].iv.values():
        leg.iv[100:121] = np.nan
    rec = simulate_entry(m, 0, 1, True, "ATM", horizons=(1,), exit_rules=("baseline",))[0]
    base, fb = rec["results"]["15min"]["baseline"], rec["results"]["15min"]["iv_fallback"]
    assert base["missed_stale_iv_skip"] == 1 and fb["missed_stale_iv_skip"] == 1     # still recorded
    assert fb["n_trades"] == base["n_trades"] + 1                                      # but executed
    assert rec["results"]["static"]["iv_fallback"]["n_trades"] == 2                 # static unaffected


def test_boundary_exclusion_classified_before_initiation():
    dev = [date(2026, 3, 26), date(2026, 3, 27), date(2026, 3, 30), date(2026, 3, 31)]
    cal = dev + [HOLDOUT_START, date(2026, 4, 2)]
    m = SyntheticMarket([flat(d, expiry=date(2026, 4, 9)) for d in dev], trading_days=dev, calendar=cal)
    for leg in m.days[dev[2]].iv.values():
        leg.iv[:1] = np.nan                                  # no IV at the entry decision
    recs = simulate_entry(m, 2, 1, True, "ATM", horizons=(1, 2, 3), exit_rules=("baseline",))
    out = {r["path"]["horizon"]: (r["path"]["outcome"], r["path"]["reason"]) for r in recs}
    assert out[1] == ("eligible_not_initiated", "no_iv_at_entry")
    assert out[3] == ("excluded_holdout_crossing", "holdout")


# ------------------------------------------------------------------ synthetic theory and decomposition
def test_synthetic_theory_matches_closed_form_ratio():
    r = theory_variance("15min", 1)["sd"] / theory_variance("60min", 1)["sd"]
    assert r == pytest.approx(math.sqrt(8.5 / 31), abs=2e-3)
    r0 = theory_variance("15min", 1, exec_lag_bars=0)["sd"] / theory_variance("60min", 1, exec_lag_bars=0)["sd"]
    assert r0 == pytest.approx(0.5, abs=2e-3)


def test_decomposition_identity_on_synthetic_multi_day_path():
    rng = np.random.default_rng(11)
    exp = DAYS[6]
    spots = gbm_spot(DAYS[:3], 24000.0, 0.15, 0.0, rng)
    m = SyntheticMarket([make_day(d, spots[d], [24000.0], exp, sigma=0.15, r=0.065, q=0.0) for d in DAYS[:3]],
                        trading_days=DAYS)
    rec = simulate_entry(m, 0, 1, True, "ATM", horizons=(3,), exit_rules=("baseline",), keep_events=True)[0]
    out = decompose.decompose_path(m, rec)
    for s in ("30min", "15min"):
        assert abs(out[s]["identity_error"]) < 1e-8
        assert set(out[s]["by_category"]) <= {"other_intraday", "other_overnight"}


# ------------------------------------------------------------------ freeze and holdout authorisation
def test_freeze_manifest_verifies_and_detects_changes(monkeypatch):
    m = freeze.build()
    assert m["authorisation"]["authorised"] is False and "CANDIDATE" in m["status"]
    assert freeze.verify(m) == []
    bad = json.loads(json.dumps(m))
    bad["material_hashes"]["src/hedging/engine.py"] = "0" * 64
    assert any("engine.py" in p for p in freeze.verify(bad))
    monkeypatch.setattr(stats, "COSTS_BP", (0.0, 1.0))
    assert any("config_hash" in p for p in freeze.verify(m))


def test_holdout_requires_authorised_matching_manifest(tmp_path, monkeypatch):
    marker, cand = tmp_path / "final.json", tmp_path / "candidate.json"
    for name, path in (("FINAL_MARKER", marker), ("CANDIDATE", cand), ("HOLDOUT_OUT", tmp_path / "none"),
                       ("HOLDOUT_JSON", tmp_path / "none.json")):
        monkeypatch.setattr(holdout, name, path)
    m = freeze.build()
    cand.write_text(json.dumps(m))
    marker.write_text(json.dumps(m))
    assert any("authorised" in p for p in holdout.preconditions(True))
    m["authorisation"].update(authorised=True, reviewer="Independent Reviewer", date=m["created_utc"][:10])
    m["material_hashes"]["src/hedging/stats.py"] = "f" * 64
    marker.write_text(json.dumps(m))
    assert any("stats.py" in p for p in holdout.preconditions(True))
    m["material_hashes"] = freeze.material_hashes()
    marker.write_text(json.dumps(m))
    # only local-data availability may remain (environment dependent); never authorisation / candidate
    rest = holdout.preconditions(True)                          # main() is never called here
    assert all("local" in p or "missing" in p for p in rest), rest
    assert holdout.preconditions(False)


def _calls_with_allow_holdout_true(src: str) -> int:
    import ast
    return sum(1 for node in ast.walk(ast.parse(src)) if isinstance(node, ast.Call)
               for kw in node.keywords if kw.arg == "allow_holdout"
               and isinstance(kw.value, ast.Constant) and kw.value.value is True)


def test_no_review_module_enables_holdout_and_stats_needs_explicit_flag():
    from hedging import jsonio, replication
    for mod in (review, audit, decompose, inference, freeze, reconcile, inspect_path, report, report_review,
                experiment, stats, engine, market, replication, jsonio):
        assert _calls_with_allow_holdout_true(inspect.getsource(mod)) == 0, mod.__name__
    assert _calls_with_allow_holdout_true(inspect.getsource(holdout)) == 2   # Market(...), run_pipeline(...)
    assert inspect.signature(stats.load).parameters["allow_holdout"].default is False
