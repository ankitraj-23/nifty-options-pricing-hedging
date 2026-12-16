"""Smile/skew measures, bootstrap, surface interpolation (synthetic inputs)."""

from __future__ import annotations

import numpy as np
import pytest

from iv.analysis import block_bootstrap_ci, day_series, smile_metrics, surface_grid
from iv.report import clock_runs
from scipy.special import ndtr


def _smile(T=7 / 365, atm=0.15, slope=-0.4, curv=2.0, k=None):
    k = np.linspace(-0.06, 0.05, 23) if k is None else k
    iv = atm + slope * k + curv * k ** 2
    vt = iv * np.sqrt(T)
    d1 = -k / vt + 0.5 * vt
    is_call = k >= 0
    delta = np.where(is_call, ndtr(d1), ndtr(d1) - 1)
    return k, iv, delta, is_call


def test_smile_metrics_on_known_quadratic_smile():
    T = 7 / 365
    k, iv, delta, c = _smile(T)
    m = smile_metrics(k, iv, T, delta, c)
    assert m["atm"] == pytest.approx(0.15, abs=2e-4)
    sd = m["atm"] * np.sqrt(T)
    assert m["rr_z1"] == pytest.approx(-0.4 * 2 * sd, rel=0.02)      # linear term only
    assert m["rr_z1"] < 0 and m["rr25"] < 0                          # downside skew
    assert m["bf25"] > 0                                             # convex smile
    assert m["fit_slope_z"] == pytest.approx(-0.4 * sd, rel=0.05)
    assert m["fit_curv_z"] == pytest.approx(2.0 * sd ** 2, rel=0.05)


def test_no_extrapolation():
    T = 30 / 365
    k, iv, delta, c = _smile(T, k=np.linspace(-0.005, 0.005, 5))     # narrower than +/- 1 sd
    m = smile_metrics(k, iv, T, delta, c)
    assert np.isfinite(m["atm"])
    assert np.isnan(m["rr_z1"]) and np.isnan(m["rr25"])


def test_atm_requires_both_sides_near_the_forward():
    T = 7 / 365
    k, iv, delta, c = _smile(T, k=np.array([-0.05, -0.03, 0.02, 0.04]))
    assert np.isnan(smile_metrics(k, iv, T, delta, c)["atm"])        # nearest strikes beyond 1%


def test_block_bootstrap_is_seeded_and_brackets_mean():
    x = np.random.default_rng(0).normal(-2.0, 1.0, 200)
    a, b = block_bootstrap_ci(x), block_bootstrap_ci(x)
    assert a == b
    assert a["ci95"][0] < a["mean"] < a["ci95"][1] < 0
    assert block_bootstrap_ci(np.array([1.0, 2.0]))["n_days"] == 2


def test_day_series_one_value_per_day_nearest_expiry():
    rows = [{"trade_date": "2024-01-02", "T_days": 6.0, "rr": 1.0},
            {"trade_date": "2024-01-02", "T_days": 8.0, "rr": 2.0},
            {"trade_date": "2024-01-03", "T_days": 5.0, "rr": None},
            {"trade_date": "2024-01-04", "T_days": 20.0, "rr": 3.0}]
    days, vals = day_series(rows, "5-9", "rr")
    assert days == ["2024-01-02"] and vals.tolist() == [1.0]


def test_surface_grid_interpolates_without_extrapolation():
    flat = {"a": {"k": [-0.02, 0.0, 0.02], "iv": [0.2, 0.2, 0.2], "T_days": 7.0},
            "b": {"k": [-0.05, 0.0, 0.01], "iv": [0.2, 0.2, 0.2], "T_days": 30.0},
            "x": {"k": [-0.01, 0.01], "iv": [0.5, 0.5], "T_days": 0.2}}     # expiry day: excluded
    g = surface_grid(flat, n_k=11, n_t=5)
    iv = np.array(g["iv"], float)
    k = np.array(g["k"])
    assert np.nanmax(np.abs(iv - 0.2)) < 1e-12                       # flat stays flat
    assert np.all(np.isnan(iv[:, k < -0.02 - 1e-12]))                # only one expiry covers it
    assert len(g["observed"]) == 2 and g["calendar_violations_fitted"] == 0


def test_surface_calendar_violation_counted():
    pts = {"a": {"k": [-0.01, 0.01], "iv": [0.30, 0.30], "T_days": 7.0},
           "b": {"k": [-0.01, 0.01], "iv": [0.10, 0.10], "T_days": 14.0}}   # w falls with T
    assert surface_grid(pts)["calendar_violations_fitted"] > 0


def test_clock_runs():
    clock = [["d1", 0.0], ["d2", -0.1], ["d3", 8.0], ["d4", 7.9], ["d5", 5.3], ["d6", 0.1]]
    runs = clock_runs(clock)
    assert [r["days"] for r in runs] == [2, 2, 1, 1]
    assert runs[1]["first"] == "d3" and runs[1]["median_hours"] == pytest.approx(7.95)
