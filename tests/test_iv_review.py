"""Review helpers: no look-ahead in regime labels, trading-time clock, constant-maturity ATM."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from iv.review import (constant_maturity_atm, expanding_tercile, regime_compare,
                       trading_minutes_to_expiry)


def test_expanding_tercile_uses_only_earlier_days():
    days = [f"d{i:03d}" for i in range(100)]
    vals = {d: float(i) for i, d in enumerate(days)}
    lab = expanding_tercile(vals, days, burn_in=40)
    assert "d039" not in lab and "d040" in lab
    # an increasing series is always above every earlier tercile: "high"
    assert set(lab.values()) == {"high"}
    # changing a future value never changes an earlier label
    vals2 = dict(vals, d099=-1e9)
    lab2 = expanding_tercile(vals2, days, burn_in=40)
    assert all(lab[d] == lab2[d] for d in days[40:99])


def test_regime_compare_difference_and_ci():
    rng = np.random.default_rng(0)
    days = [f"d{i:03d}" for i in range(150)]
    lab = {d: ("high" if i % 3 == 0 else "low" if i % 3 == 1 else "mid") for i, d in enumerate(days)}
    slopes = {d: (-2.0 if lab[d] == "high" else 0.0) + rng.normal(0, 0.5) for d in days}
    out = regime_compare(slopes, lab)
    assert out["high_minus_low"]["mean"] == pytest.approx(-2.0, abs=0.3)
    assert out["high_minus_low"]["ci95"][1] < 0


def test_trading_minutes_clock():
    # Tuesday 2024-06-04 -> Thursday 2024-06-06 expiry, valued at 15:00 IST bar (label 899 -> avail 900).
    m = trading_minutes_to_expiry(date(2024, 6, 4), date(2024, 6, 6), 899)
    assert m == 30 + 375 + 375                      # rest of today, Wednesday, expiry day
    # Friday -> Monday: the weekend carries no trading time
    m = trading_minutes_to_expiry(date(2024, 6, 7), date(2024, 6, 10), 899)
    assert m == 30 + 375
    # expiry day itself: only the minutes left
    assert trading_minutes_to_expiry(date(2024, 6, 6), date(2024, 6, 6), 899) == 30
    # a holiday (2024-06-17 Bakri Id) between is skipped
    assert trading_minutes_to_expiry(date(2024, 6, 14), date(2024, 6, 18), 899) == 30 + 375


def test_constant_maturity_atm_interpolates_total_variance_only_inside():
    rows = [{"T_days": 3.0, "atm": 0.20}, {"T_days": 10.0, "atm": 0.15}]
    a7 = constant_maturity_atm(rows, 7.0)
    w = 0.2 ** 2 * 3 + (0.15 ** 2 * 10 - 0.2 ** 2 * 3) * 4 / 7
    assert a7 == pytest.approx(np.sqrt(w / 7))
    assert np.isnan(constant_maturity_atm(rows, 14.0))        # no extrapolation
