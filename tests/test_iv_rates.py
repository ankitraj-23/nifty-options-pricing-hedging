"""Historical rates: RBI release parsing, conventions, point-in-time lookup, staleness."""

from __future__ import annotations

import csv
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from iv import rates
from iv.rate_sources import classify_title, parse_release
from iv.rates import MAX_RATE_AGE_DAYS, PolicyRateProxy, ShiftedCurve, TbillCurve

FULL = """Date : Jan 31, 2024 |
Treasury Bills: Full Auction Result |
Auction Results | 91 Days | 182 Days | 364 Days |
I. | Notified Amount | ₹8000 Crore | ₹10000 Crore | ₹9000 Crore |
III. | Cut-off price / Yield | 98.2740 | 96.5415 | 93.3406 |
(YTM: 7.0446%) | (YTM: 7.1845%) | (YTM: 7.1541%) |
IV. | Competitive Bids Accepted | | | |"""

REJECTED = FULL.replace("98.2740 | 96.5415", "- | -").replace("(YTM: 7.0446%) | (YTM: 7.1845%)", "- | -")

CUTOFF = """Date : May 22, 2024 |
91 days, 182 days and 364 days T-Bill Auction Result: Cut-off |
I. | T-Bill | 91 days | 182 days | 364 days |
II. | Total Face Value Notified | ₹4,000 Crore | ₹4,000 Crore | ₹4,000 Crore |
III. | Cut-off Price and Implicit Yield at Cut-Off Price | 98.3200
(YTM: 6.8536%) | 96.6208
(YTM: 7.0140%) | NA |
IV. | Total Face Value Accepted | ₹4,000 Crore | ₹4,000 Crore | NIL |"""


def test_parse_full_result_and_conventions():
    day, digest, rows, missing = parse_release(1, FULL, "full_result")
    assert day == "2024-01-31" and missing == [] and len(digest) == 64
    r91 = rows[0]
    assert r91["tenor_days"] == 91 and r91["cutoff_price"] == 98.274
    assert r91["recomputed_simple_yield_pct"] == pytest.approx(7.0446, abs=1e-4)
    assert r91["continuous_rate"] == pytest.approx(math.log(100 / 98.274) * 365 / 91, abs=1e-10)
    # continuous < simple for a positive rate
    assert r91["continuous_rate"] < r91["quoted_cutoff_yield_pct"] / 100


def test_parse_rejected_tenors_and_cutoff_release():
    _, _, rows, missing = parse_release(2, REJECTED, "full_result")
    assert missing == [91, 182] and [r["tenor_days"] for r in rows] == [364]
    _, _, rows, missing = parse_release(3, CUTOFF, "cutoff")
    assert missing == [364] and [r["cutoff_price"] for r in rows] == [98.32, 96.6208]


def test_quoted_yield_mismatch_is_refused():
    bad = FULL.replace("YTM: 7.0446%", "YTM: 7.1446%")
    with pytest.raises(ValueError, match="quoted"):
        parse_release(4, bad, "full_result")


def test_title_classification():
    assert classify_title("Treasury Bills: Full Auction Result") == "full_result"
    assert classify_title("91-Day, 182-Day and 364-Day T-Bill Auction Result: Cut-off") == "cutoff"
    assert classify_title("Cancellation of Auction of Government of India Treasury Bills") == "cancellation"
    assert classify_title("Auction of 91-Day, 182-Day and 364-Day Treasury Bills") is None


def _write(tmp_path: Path, rows) -> Path:
    p = tmp_path / "tb.csv"
    with p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["release_date", "doc_type", "prid", "tenor_days", "cutoff_price",
                    "quoted_cutoff_yield_pct", "recomputed_simple_yield_pct", "continuous_rate", "text_sha256"])
        for d, t, price, rate in rows:
            w.writerow([d, "full_result", 1, t, price, 0, 0, rate, "x"])
    return p


def test_point_in_time_no_same_day_use(tmp_path):
    p = _write(tmp_path, [("2024-01-03", t, 98.0, 0.06) for t in (91, 182, 364)]
               + [("2024-01-10", t, 98.0, 0.07) for t in (91, 182, 364)])
    c = TbillCurve(p)
    assert c.on(date(2024, 1, 3)) is None                 # released that day: not yet usable
    assert c.on(date(2024, 1, 4)).knot_rates == (0.06, 0.06, 0.06)
    assert c.on(date(2024, 1, 10)).knot_rates == (0.06, 0.06, 0.06)
    assert c.on(date(2024, 1, 11)).knot_rates == (0.07, 0.07, 0.07)


def test_per_tenor_age_and_staleness(tmp_path):
    p = _write(tmp_path, [("2024-01-03", t, 98.0, 0.06) for t in (91, 182, 364)]
               + [("2024-01-10", 364, 98.0, 0.07)])
    snap = TbillCurve(p).on(date(2024, 1, 11))
    assert snap.knot_rates == (0.06, 0.06, 0.07)
    assert snap.max_age_days == 8
    late = TbillCurve(p).on(date(2024, 1, 3) + timedelta(days=MAX_RATE_AGE_DAYS + 1))
    assert not late.usable


def test_interpolation_flat_below_91_days(tmp_path):
    p = _write(tmp_path, [("2024-01-03", 91, 98.0, 0.06), ("2024-01-03", 182, 98.0, 0.07),
                          ("2024-01-03", 364, 98.0, 0.08)])
    snap = TbillCurve(p).on(date(2024, 1, 4))
    np.testing.assert_allclose(snap.rate(np.array([1, 30, 91]) / 365), 0.06)
    assert snap.rate(136.5 / 365) == pytest.approx(0.065)
    assert snap.rate(2.0) == pytest.approx(0.08)
    assert snap.discount(0.5) == pytest.approx(math.exp(-snap.rate(0.5) * 0.5))


def test_shifted_curve():
    c = ShiftedCurve(TbillCurve(), 0.01)
    base = TbillCurve().on(date(2024, 6, 3))
    assert c.on(date(2024, 6, 3)).knot_rates == tuple(r + 0.01 for r in base.knot_rates)


def test_committed_curve_covers_the_dataset_period():
    c = TbillCurve()
    day = date(2024, 1, 1)
    worst = 0
    while day <= date(2026, 7, 24):
        snap = c.on(day)
        assert snap is not None and snap.usable, day
        worst = max(worst, snap.max_age_days)
        assert all(0.03 < r < 0.09 for r in snap.knot_rates)
        day += timedelta(days=1)
    assert worst <= 23


def test_committed_releases_agree_and_policy_proxy():
    with rates.TBILL_CSV.open() as fh:
        rows = list(csv.DictReader(fh))
    seen = {}
    for r in rows:
        key = (r["release_date"], r["tenor_days"])
        if key in seen:
            assert seen[key] == r["cutoff_price"]
        seen[key] = r["cutoff_price"]
        simple = (100 / float(r["cutoff_price"]) - 1) * 365 / int(r["tenor_days"]) * 100
        assert abs(simple - float(r["quoted_cutoff_yield_pct"])) < 6e-4
    snap = PolicyRateProxy().on(date(2024, 6, 3))
    assert snap.knot_rates[0] == pytest.approx(365 * math.log1p(0.065 / 365))
