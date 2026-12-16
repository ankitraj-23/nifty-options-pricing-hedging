"""IV partition builder on synthetic canonical partitions (no market data)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.quality import flags
from iv import build
from iv.build import FINAL_STATUS, Config, process_table
from iv.rates import RateSnapshot
from pricing.black_scholes import price as bsm_price

DAY = date(2024, 6, 3)
EXPIRY = date(2024, 6, 6)
S, R, Q, SIGMA = 24000.0, 0.07, 0.012, 0.14
IST = timezone(timedelta(hours=5, minutes=30))


class FlatCurve:
    source = "test_flat"

    def __init__(self, r=R, missing=False):
        self.r, self.missing = r, missing

    def on(self, day):
        return None if self.missing else RateSnapshot(day, (91,), (self.r,), (day - timedelta(days=2),), self.source)


def _T(label_utc: datetime, expiry: date) -> float:
    exp = datetime.combine(expiry, datetime.min.time().replace(hour=15, minute=30), tzinfo=IST)
    return (exp - (label_utc + timedelta(minutes=1))).total_seconds() / (365 * 86400)


def synthetic_table(minutes=(datetime(2024, 6, 3, 3, 50, tzinfo=timezone.utc),), strikes=None,
                    expiry=EXPIRY, overrides=None) -> pa.Table:
    strikes = strikes if strikes is not None else np.arange(23000, 25001, 50, dtype=float)
    cols = {k: [] for k in build.READ_COLUMNS}
    for ts in minutes:
        T = _T(ts, expiry)
        for K in strikes:
            for kind in ("CE", "PE"):
                p = float(bsm_price(S, K, T, R, Q, SIGMA, kind)) if T > 0 else max(
                    (S - K) if kind == "CE" else (K - S), 0.0) + 1.0
                if overrides and (K, kind) in overrides:
                    p = overrides[(K, kind)]
                cols["timestamp_utc"].append(ts)
                cols["trade_date"].append(DAY)
                cols["expiry_date"].append(expiry)
                cols["contract_expiry"].append(expiry)
                cols["strike"].append(K)
                cols["option_type"].append(kind)
                for c in ("open", "high", "low", "close"):
                    cols[c].append(p)
                cols["volume"].append(100)
                cols["spot"].append(S)
                cols["meta_source_spot"].append(None)
                cols["meta_source_iv"].append(None)
                cols["source"].append("senthil")
    return pa.table({
        "timestamp_utc": pa.array(cols["timestamp_utc"], pa.timestamp("us", tz="UTC")),
        "trade_date": pa.array(cols["trade_date"], pa.date32()),
        "expiry_date": pa.array(cols["expiry_date"], pa.date32()),
        "contract_expiry": pa.array(cols["contract_expiry"], pa.date32()),
        "strike": pa.array(cols["strike"], pa.float64()),
        "option_type": pa.array(cols["option_type"]),
        **{c: pa.array(cols[c], pa.float64()) for c in ("open", "high", "low", "close")},
        "volume": pa.array(cols["volume"], pa.int64()),
        "spot": pa.array(cols["spot"], pa.float64()),
        "meta_source_spot": pa.array(cols["meta_source_spot"], pa.float64()),
        "meta_source_iv": pa.array(cols["meta_source_iv"], pa.float64()),
        "source": pa.array(cols["source"]),
    })


def _np(t, c):
    return t.column(c).to_numpy(zero_copy_only=False)


def test_recovers_known_volatility_and_reconciles():
    t = synthetic_table()
    out, stats = process_table(t, DAY, FlatCurve(), Config())
    st = _np(out, "status")
    assert stats["iv_candidates"] == out.num_rows == int(flags(t)["iv_candidate"].sum())
    assert out.num_rows == t.num_rows - int(flags(t)["at_tick_floor"].sum())
    assert sum(stats["final_status"].values()) == out.num_rows
    assert stats["newton"] + stats["brent"] == (stats["final_status"]["reliable"]
                                                + stats["final_status"]["poorly_identified"]
                                                + stats["final_status"]["forward_sensitive"])
    rel = st == FINAL_STATUS["reliable"]
    assert rel.sum() > 0.8 * out.num_rows
    np.testing.assert_allclose(_np(out, "iv")[rel], SIGMA, atol=1e-8)
    F_true = S * np.exp((R - Q) * _np(out, "T"))
    np.testing.assert_allclose(_np(out, "forward")[rel], F_true[rel], rtol=1e-12)


def test_time_and_availability_columns():
    ts = datetime(2024, 6, 3, 3, 50, tzinfo=timezone.utc)
    out, _ = process_table(synthetic_table((ts,)), DAY, FlatCurve(), Config())
    assert out["available_at_utc"][0].as_py() == ts + timedelta(minutes=1)
    assert _np(out, "T")[0] == pytest.approx(_T(ts, EXPIRY), abs=1e-15)
    np.testing.assert_allclose(_np(out, "discount"), np.exp(-R * _np(out, "T")))


def test_forward_never_uses_target_strike():
    # Corrupt the 24000 call: its own IV must come from a forward that excludes 24000.
    t = synthetic_table()
    good, _ = process_table(t, DAY, FlatCurve(), Config())
    T = _np(good, "T")[0]
    c24 = float(bsm_price(S, 24000.0, T, R, Q, SIGMA, "CE"))
    bad, _ = process_table(synthetic_table(overrides={(24000.0, "CE"): c24 + 5.0}), DAY, FlatCurve(),
                           Config())
    k = (_np(bad, "strike") == 24000.0)
    assert _np(bad, "target_strike_excluded")[k].all()
    F_true = S * np.exp((R - Q) * T)
    np.testing.assert_allclose(_np(bad, "forward")[k], F_true, rtol=1e-12)
    put = k & (_np(bad, "option_type") == "PE")
    assert _np(bad, "iv")[put][0] == pytest.approx(SIGMA, abs=1e-8)   # the put is untouched


def test_lower_bound_violation_status():
    T = _T(datetime(2024, 6, 3, 3, 50, tzinfo=timezone.utc), EXPIRY)
    F = S * np.exp((R - Q) * T)
    intrinsic = np.exp(-R * T) * (F - 23000.0)
    out, _ = process_table(synthetic_table(overrides={(23000.0, "CE"): round(intrinsic - 1.0, 2)}),
                           DAY, FlatCurve(), Config())
    row = (_np(out, "strike") == 23000.0) & (_np(out, "option_type") == "CE")
    assert _np(out, "status")[row][0] == FINAL_STATUS["below_lower_bound"]
    assert np.isnan(_np(out, "iv")[row][0])


def test_zero_maturity_and_missing_rate():
    last = datetime(2024, 6, 6, 9, 59, tzinfo=timezone.utc)      # 15:29 IST on the expiry day
    t = synthetic_table((last,), strikes=np.array([24000.0, 24050.0]), expiry=EXPIRY)
    t = t.set_column(t.schema.get_field_index("trade_date"), "trade_date",
                     pa.array([EXPIRY] * t.num_rows, pa.date32()))
    out, stats = process_table(t, EXPIRY, FlatCurve(), Config())
    assert stats["final_status"]["zero_maturity"] == t.num_rows
    out, stats = process_table(synthetic_table(), DAY, FlatCurve(missing=True), Config())
    assert stats["final_status"]["missing_rate"] == out.num_rows


def test_non_candidates_are_not_output():
    t = synthetic_table()
    vol = np.array(_np(t, "volume"))
    vol[:10] = 0                                               # stale: not iv_candidate
    t = t.set_column(t.schema.get_field_index("volume"), "volume", pa.array(vol))
    out, stats = process_table(t, DAY, FlatCurve(), Config())
    assert out.num_rows == int(flags(t)["iv_candidate"].sum()) == stats["iv_candidates"]
    assert int(flags(t)["iv_candidate"][:10].sum()) == 0


def test_far_otm_tick_prices_are_poorly_identified():
    out, _ = process_table(synthetic_table(strikes=np.r_[np.arange(23900, 24151, 50), 26500.0],
                                           overrides={(26500.0, "CE"): 0.10}), DAY, FlatCurve(), Config())
    row = (_np(out, "strike") == 26500.0) & (_np(out, "option_type") == "CE")
    assert _np(out, "status")[row][0] == FINAL_STATUS["poorly_identified"]
    assert _np(out, "iv_hi_halftick")[row][0] - _np(out, "iv_lo_halftick")[row][0] > 0.01


def test_config_digest_tracks_thresholds():
    assert Config().digest() == Config().digest()
    assert Config(iv_width_max=0.02).digest() != Config().digest()
    assert Config(leave_one_out=False).digest() != Config().digest()


def test_build_is_resumable_and_deterministic(tmp_path, monkeypatch):
    src = tmp_path / "processed" / "senthil" / f"trade_date={DAY.isoformat()}"
    src.mkdir(parents=True)
    pq.write_table(synthetic_table(), src / "part-00000.parquet")
    monkeypatch.setattr(build, "TbillCurve", lambda: FlatCurve())
    monkeypatch.setattr(build.TbillCurve, "source", "test_flat", raising=False)
    cfg = Config(rate_source="test_flat")
    out_root = tmp_path / "derived"
    m1 = build.build("senthil", cfg=cfg, workers=1, root=out_root, processed=tmp_path / "processed")
    f = out_root / "senthil" / f"trade_date={DAY.isoformat()}" / "part-00000.parquet"
    first = f.read_bytes()
    assert m1["reconciles"] and m1["partitions_computed_this_run"] == 1
    m2 = build.build("senthil", cfg=cfg, workers=1, root=out_root, processed=tmp_path / "processed")
    assert m2["partitions_reused"] == 1 and m2["partitions_computed_this_run"] == 0
    build.build("senthil", cfg=cfg, workers=1, force=True, root=out_root, processed=tmp_path / "processed")
    assert f.read_bytes() == first
    manifest = json.loads((out_root / "senthil" / "_manifest.json").read_text())
    assert manifest["iv_candidates"] == int(flags(synthetic_table())["iv_candidate"].sum())


def test_forward_uncertainty_flags_itm_not_otm():
    # A 5-point error in one pair spreads the forward estimate by ~2.5 points.  The deep
    # in-the-money call (|delta| ~ 1, small vega) cannot identify sigma; the OTM put at the
    # same strike (|delta| small) still can.
    T = _T(datetime(2024, 6, 3, 3, 50, tzinfo=timezone.utc), EXPIRY)
    c24 = float(bsm_price(S, 24000.0, T, R, Q, SIGMA, "CE"))
    out, stats = process_table(synthetic_table(overrides={(24000.0, "CE"): c24 + 5.0}), DAY, FlatCurve(),
                               Config())
    strike, kind, st = _np(out, "strike"), _np(out, "option_type"), _np(out, "status")
    call = (strike == 23250.0) & (kind == "CE")
    put = (strike == 23250.0) & (kind == "PE")
    assert st[call][0] == FINAL_STATUS["forward_sensitive"]
    assert _np(out, "iv_fwd_uncertainty")[call][0] > 0.01
    assert st[put][0] == FINAL_STATUS["reliable"]
    assert _np(out, "iv_fwd_uncertainty")[put][0] < 0.001
    assert stats["final_status"]["forward_sensitive"] > 0
