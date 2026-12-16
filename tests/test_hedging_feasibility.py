"""Synthetic tests for the hedging-path feasibility rules (data.hedging_feasibility)."""

from __future__ import annotations

from datetime import date

import numpy as np

from data.hedging_feasibility import (
    GRIDS,
    SESSION_MINUTES,
    PathInputs,
    entry_minute,
    evaluate,
    follow,
    path_days,
    point_available,
    select_entry,
)

EPOCH = date(1970, 1, 1)
MON, TUE, WED, THU, FRI = (date(2025, 1, d) for d in (6, 7, 8, 9, 10))
NEXT_MON = date(2025, 1, 13)


def days_since(d: date) -> int:
    return (d - EPOCH).days


def full() -> np.ndarray:
    return np.ones(SESSION_MINUTES, dtype=bool)


def inputs(trading_days, spot=23000.0) -> PathInputs:
    inp = PathInputs(trading_days=list(trading_days))
    for d in trading_days:
        inp.spot_ok[d] = full()
        inp.spot_at[d] = np.full(SESSION_MINUTES, spot)
    return inp


def key(expiry: date, strike=23000.0, call=True):
    return (days_since(expiry), strike, call)


def add(inp, k, days, observed=None, fresh=None, pit=None):
    for d in days:
        inp.add(k, d, full() if observed is None else observed.copy(),
                full() if fresh is None else fresh.copy(), days_since(pit) if pit else k[0])


# ------------------------------------------------------------------ grids


def test_grids_are_nested_and_end_at_15_15():
    g15, g30, g60, daily = (set(GRIDS[g]) for g in ("15min", "30min", "60min", "daily"))
    assert (len(g15), len(g30), len(g60), len(daily)) == (25, 13, 7, 1)
    assert daily <= g60 <= g30 <= g15
    assert max(g15) == 360  # 09:15 + 360 min = 15:15 IST
    assert min(g15) == 0


def test_matched_sample_is_computed_and_equals_complete_at_15_minutes():
    inp = inputs([MON])
    k = key(THU)
    obs = full()
    obs[45] = False  # a 15-minute point that is not a 30/60/daily point
    add(inp, k, [MON], observed=obs)
    r = evaluate(inp, horizons=(1,), ranks=(1,))["H1"]["observed"]
    assert r["complete"]["15min"] == 0
    assert r["complete"]["30min"] == r["complete"]["60min"] == r["complete"]["daily"] == 1
    assert r["matched_all_four_computed"] == 0 == r["complete"]["15min"]


# --------------------------------------------------------- complete / incomplete


def test_complete_intraday_path():
    inp = inputs([MON])
    add(inp, key(THU), [MON])
    r = evaluate(inp, horizons=(1,), ranks=(1,))["H1"]["observed"]
    assert r["entries"] == 1 and r["complete"] == {"15min": 1, "30min": 1, "60min": 1, "daily": 1}
    assert r["broken_after_entry"] == 0


def test_missing_intermediate_observation_breaks_the_path_after_entry():
    inp = inputs([MON, TUE])
    obs = full()
    obs[120] = False  # 11:15 on day 2
    add(inp, key(THU), [MON])
    add(inp, key(THU), [TUE], observed=obs)
    r = evaluate(inp, horizons=(2,), ranks=(1,))["H2"]["observed"]
    assert r["entries"] == 2  # Mon and Tue starts
    assert r["broken_after_entry"] == 2
    assert r["first_break_trading_day_offset"] == {"0": 1, "1": 1}


def test_missing_entry_observation_means_no_entry_not_a_broken_path():
    inp = inputs([MON])
    obs = full()
    obs[0] = False
    add(inp, key(THU), [MON], observed=obs)
    r = evaluate(inp, horizons=(1,), ranks=(1,))["H1"]["observed"]
    assert r["entries"] == 0 and r["no_entry"] == 2  # CE start + PE start (no PE at all)
    assert r["broken_after_entry"] == 0


def test_missing_exit_observation_breaks_on_the_last_day():
    inp = inputs([MON, TUE])
    obs = full()
    obs[360] = False
    add(inp, key(THU), [MON])
    add(inp, key(THU), [TUE], observed=obs)
    complete, failure = follow(inp, key(THU), [MON, TUE], GRIDS["15min"], "observed")
    assert not complete and failure == (1, 360)
    complete, failure = follow(inp, key(THU), [MON, TUE], GRIDS["daily"], "observed")
    assert not complete and failure == (1, 360)


def test_missing_spot_makes_a_point_unavailable():
    inp = inputs([MON])
    add(inp, key(THU), [MON])
    inp.spot_ok[MON][30] = False
    assert not point_available(inp, key(THU), MON, 30, "observed")


# ------------------------------------------------------------ fresh vs stale


def test_zero_volume_marks_count_as_observed_but_not_fresh():
    inp = inputs([MON])
    fresh = np.zeros(SESSION_MINUTES, dtype=bool)  # every bar zero-volume / stale
    add(inp, key(THU), [MON], fresh=fresh)
    assert point_available(inp, key(THU), MON, 60, "observed")
    assert not point_available(inp, key(THU), MON, 60, "fresh")
    res = evaluate(inp, horizons=(1,), ranks=(1,))["H1"]
    assert res["observed"]["complete"]["15min"] == 1
    assert res["fresh"]["entries"] == 0  # a stale quote cannot be a fresh entry


def test_fresh_lookback_is_backward_only_and_five_minutes():
    inp = inputs([MON])
    fresh = np.zeros(SESSION_MINUTES, dtype=bool)
    fresh[56] = True   # 4 minutes before 60 -> inside the window
    fresh[61] = True   # after 60 -> never used for 60
    add(inp, key(THU), [MON], fresh=fresh)
    assert point_available(inp, key(THU), MON, 60, "fresh")
    fresh2 = np.zeros(SESSION_MINUTES, dtype=bool)
    fresh2[55] = True  # 5 minutes before 60 -> outside [56, 60]
    fresh2[61] = True
    inp2 = inputs([MON])
    add(inp2, key(THU), [MON], fresh=fresh2)
    assert not point_available(inp2, key(THU), MON, 60, "fresh")


# ------------------------------------------------ rolling ATM window / days


def test_contract_leaving_the_atm_window_breaks_multi_day_paths_only():
    inp = inputs([MON, TUE])
    add(inp, key(THU), [MON])           # absent on Tuesday (left the vendor's window)
    add(inp, key(THU, 23500.0), [TUE])  # a different strike is ATM-relative on Tuesday
    r1 = evaluate(inp, horizons=(1,), ranks=(1,))["H1"]["observed"]
    r2 = evaluate(inp, horizons=(2,), ranks=(1,))["H2"]["observed"]
    assert r1["complete"]["15min"] == 2  # Mon and Tue one-day paths
    mon_path = follow(inp, key(THU), [MON, TUE], GRIDS["15min"], "observed")
    assert mon_path == (False, (1, 0))
    assert r2["broken_after_entry"] >= 1


def test_consecutive_days_are_official_trading_days_skipping_weekends():
    inp = inputs([THU, FRI, NEXT_MON])
    days, cut = path_days(inp, 1, 2, days_since(date(2025, 1, 16)))
    assert days == [FRI, NEXT_MON] and not cut


def test_an_official_day_missing_from_the_data_breaks_the_path():
    inp = inputs([MON, TUE, WED])
    del inp.spot_ok[TUE], inp.spot_at[TUE]  # e.g. a session the vendor did not record
    add(inp, key(FRI), [MON, WED])
    complete, failure = follow(inp, key(FRI), [MON, TUE, WED], GRIDS["daily"], "observed")
    assert not complete and failure == (1, 360)


# --------------------------------------------------------- expiry / identity


def test_path_terminates_on_the_contract_expiry_day():
    inp = inputs([MON, TUE, WED, THU, FRI])
    add(inp, key(TUE), [MON, TUE])
    days, cut = path_days(inp, 0, 5, key(TUE)[0])
    assert days == [MON, TUE] and cut
    r = evaluate(inp, horizons=(5,), ranks=(1,))["H5"]["observed"]
    assert r["truncated_by_expiry"] >= 1 and r["complete"]["15min"] >= 1
    assert r["complete_full_horizon"].get("15min", 0) == 0


def test_realigned_contract_is_followed_by_its_physical_identity():
    old, new = date(2025, 12, 24), date(2025, 12, 30)
    inp = inputs([MON, TUE])
    k = key(new)  # contract_expiry = settled date
    add(inp, k, [MON], pit=old)   # listed as 24-DEC before the realignment
    add(inp, k, [TUE], pit=new)   # listed as 30-DEC after it
    assert follow(inp, k, [MON, TUE], GRIDS["15min"], "observed") == (True, None)


def test_entry_ranking_uses_point_in_time_not_retrospective_expiry():
    inp = inputs([MON])
    realigned = key(date(2025, 12, 30), 23000.0)      # point-in-time 24-DEC
    other = key(date(2025, 12, 26), 23000.0)          # point-in-time 26-DEC
    add(inp, realigned, [MON], pit=date(2025, 12, 24))
    add(inp, other, [MON])
    assert select_entry(inp, MON, 1, True, "observed") == realigned
    assert select_entry(inp, MON, 2, True, "observed") == other


# ---------------------------------------------------------- special sessions


def test_muhurat_session_uses_only_grid_points_inside_the_session():
    inp = inputs([MON])
    obs = np.zeros(SESSION_MINUTES, dtype=bool)
    obs[270:375] = True               # 13:45 .. 15:29 only
    inp.spot_ok[MON] = obs.copy()
    add(inp, key(THU), [MON], observed=obs)
    assert evaluate(inp, horizons=(1,), ranks=(1,))["H1"]["observed"]["entries"] == 0
    inp.sessions[MON] = (270, 374)
    assert entry_minute(inp, MON) == 270
    r = evaluate(inp, horizons=(1,), ranks=(1,))["H1"]["observed"]
    assert r["entries"] == 1 and r["complete"]["15min"] == 1


# ------------------------------------------------------------- no look-ahead


def test_entry_selection_ignores_everything_after_the_entry_minute():
    inp = inputs([MON, TUE])
    near, far = key(THU, 23000.0), key(THU, 23500.0)
    add(inp, near, [MON, TUE])
    add(inp, far, [MON, TUE])
    before = select_entry(inp, MON, 1, True, "observed")
    # Destroy all later information: later minutes, later days, later spot.
    inp.bits[(near, MON)][0][1:] = False
    inp.bits[(near, TUE)][0][:] = False
    inp.spot_at[MON][1:] = 99999.0
    inp.spot_ok[TUE][:] = False
    assert select_entry(inp, MON, 1, True, "observed") == before == near


def test_entry_uses_entry_minute_spot_for_the_atm_choice():
    inp = inputs([MON], spot=23400.0)
    add(inp, key(THU, 23000.0), [MON])
    add(inp, key(THU, 23500.0), [MON])
    assert select_entry(inp, MON, 1, True, "observed") == key(THU, 23500.0)
