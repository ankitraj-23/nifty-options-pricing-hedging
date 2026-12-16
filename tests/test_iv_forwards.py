"""Put-call parity forwards: matching, median, leave-one-strike-out, reliability."""

from __future__ import annotations

import numpy as np
import pytest

from iv import forwards as fw


def _chain(F=24100.0, D=0.999, strikes=(23900, 23950, 24000, 24050, 24100, 24150, 24200),
           ts=29_000_000, expiry=20_000, spot=24000.0, noise=None):
    K = np.array(strikes, float)
    C = np.maximum(F - K, 0) * D + 50.0
    P = C - D * (F - K)                     # exact parity
    if noise:
        for k, dc in noise.items():
            C[K == k] += dc
    n = K.size
    return {"ts": np.full(2 * n, ts, np.int64), "expiry": np.full(2 * n, expiry, np.int64),
            "strike": np.r_[K, K], "is_call": np.r_[np.ones(n, bool), np.zeros(n, bool)],
            "close": np.r_[C, P], "spot": np.full(2 * n, spot)}


def _run(rows, D=0.999, **kw):
    pairs = fw.match_pairs(rows["ts"], rows["expiry"], rows["strike"], rows["is_call"], rows["close"],
                           rows["spot"])
    groups = fw.estimate(pairs, np.full(pairs["ts"].size, D))
    loo = fw.leave_one_out(groups)
    return pairs, groups, fw.assign(rows["ts"], rows["expiry"], rows["strike"], groups, loo, **kw)


def test_exact_parity_recovers_forward():
    rows = _chain()
    pairs, groups, a = _run(rows)
    assert pairs["ts"].size == 7
    assert groups["forward_all"][0] == pytest.approx(24100.0, abs=1e-9)
    assert groups["n_all"][0] == fw.N_PAIRS                    # 5 nearest the spot
    assert np.all(a["status"] == fw.FORWARD_STATUS["ok"])
    np.testing.assert_allclose(a["forward"], 24100.0, atol=1e-9)


def test_pairs_nearest_spot_are_used():
    rows = _chain(spot=24000.0)
    _, groups, _ = _run(rows)
    assert sorted(groups["strikes"][0]) == [23900, 23950, 24000, 24050, 24100]


def test_leave_one_strike_out_excludes_target():
    # Corrupt the 24000 call by +30 points: its own pair forward is off by 30/D.
    rows = _chain(noise={24000: 30.0})
    _, groups, a = _run(rows)
    at = rows["strike"] == 24000
    assert np.all(a["target_in_pairs"][at])
    np.testing.assert_allclose(a["forward"][at], 24100.0, atol=1e-9)   # excludes its own pair
    other = rows["strike"] == 24050
    # median of the 4 others includes the corrupted pair but the median resists it
    assert abs(a["forward"][other][0] - 24100.0) < 1e-6


def test_in_sample_mode_uses_all_pairs():
    rows = _chain(noise={24000: 30.0})
    _, groups, a = _run(rows, leave_one_out=False)
    assert not a["target_in_pairs"].any()
    np.testing.assert_allclose(a["forward_loo_raw"], groups["forward_all"][0])


def test_too_few_pairs_and_dispersion():
    rows = _chain(strikes=(24000, 24050))
    _, _, a = _run(rows)
    # each strike leaves one pair: below MIN_PAIRS
    assert np.all(a["status"] == fw.FORWARD_STATUS["too_few_pairs"])
    assert np.all(np.isnan(a["forward"]))
    rows = _chain(noise={23950: 200.0, 24100: -200.0})
    _, _, a = _run(rows, max_spread=0.002)
    assert (a["status"] == fw.FORWARD_STATUS["dispersed"]).any()


def test_unmatched_leg_and_other_minute_not_paired():
    rows = _chain()
    keep = ~((rows["strike"] == 24000) & ~rows["is_call"])            # drop the 24000 put
    rows = {k: v[keep] for k, v in rows.items()}
    later = _chain(ts=29_000_001)
    both = {k: np.r_[rows[k], later[k]] for k in rows}
    pairs = fw.match_pairs(both["ts"], both["expiry"], both["strike"], both["is_call"], both["close"],
                           both["spot"])
    assert pairs["ts"].size == 6 + 7
    assert 24000.0 not in pairs["strike"][pairs["ts"] == 29_000_000]


def test_no_forward_from_another_minute():
    rows = _chain()
    lone = {k: v[:1] for k, v in _chain(ts=29_000_005).items()}     # a call alone, later minute
    both = {k: np.r_[rows[k], lone[k]] for k in rows}
    _, _, a = _run(both)
    assert a["status"][-1] == fw.FORWARD_STATUS["too_few_pairs"] and np.isnan(a["forward"][-1])


def test_duplicate_rows_rejected():
    rows = _chain()
    dup = {k: np.r_[v, v[:1]] for k, v in rows.items()}
    with pytest.raises(ValueError, match="duplicate"):
        fw.match_pairs(dup["ts"], dup["expiry"], dup["strike"], dup["is_call"], dup["close"], dup["spot"])


def test_group_key_range_checked():
    with pytest.raises(ValueError):
        fw.group_key(np.array([1]), np.array([-1]))
