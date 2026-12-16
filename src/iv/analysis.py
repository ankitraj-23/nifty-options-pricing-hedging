"""Empirical implied-volatility analysis of the historical IV partitions.

Run::

    PYTHONPATH=src python -m iv.analysis          # -> reports/implied_volatility_analysis.json

Reads ``data/derived/iv/<source>`` (built by :mod:`iv.build`) one trade-date
partition at a time in worker processes; each worker returns small aggregates
(histograms, per-day cross-section metrics), never the rows.

Definitions (all fixed before looking at results)
-------------------------------------------------
* **Holdout.**  Trade dates on/after :data:`HOLDOUT_START` are reserved for
  later (hedging) evaluation: they appear in the reconciliation but in no
  empirical volatility statistic.
* **Reliable observation**: final status ``reliable`` (:mod:`iv.build`).
* **OTM smile**: reliable puts with ``k = ln(K/F) < 0`` and calls with ``k >= 0``.
* **Daily cross-section**: bars labelled 14:30-14:59 IST (a 30-minute window,
  so not strictly synchronous); per contract the median IV, ``k``, ``T``,
  forward delta and the number of reliable minutes.  ``liquid`` contracts have
  a reliable IV in at least :data:`LIQUID_MINUTES` of the 30 minutes.
* **ATM IV**: linear interpolation in ``k`` at ``k = 0`` between the nearest
  OTM put below and OTM call above, both within ``|k| <= ATM_K_MAX``; NaN
  otherwise.  Alternative (robustness): mean of the call and put IV at the
  strike nearest the forward.
* **Standardised moneyness** ``z = k / (sigma_ATM sqrt T)``.
* **Skew**: ``RR_z1 = IV(z=+1) - IV(z=-1)`` (negative = downside skew) by linear
  interpolation on the OTM smile, never extrapolated; ``RR25 = IV(25-delta call) -
  IV(25-delta put)`` (forward deltas, interpolated, no extrapolation);
  ``BF25 = (IV25c + IV25p)/2 - ATM``; quadratic least-squares ``IV = a + b z + c z^2``
  over ``|z| <= 1.5`` (>= 5 points, both sides): local slope ``b`` and curvature ``c``.
* **Day-level statistics** use one value per trade date and expiry bucket (the
  nearest expiry in the bucket), so a day with more option observations does
  not weigh more; confidence intervals are moving-block bootstraps over trade
  days (block 5 days, 2,000 resamples, fixed seed).
* **Snapshot minute** (arbitrage diagnostics): the minute in the window with the
  most reliable observations; prices are compared within that single minute.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data.canonical_store import list_partitions, partition_trade_date
from pricing.conventions import NIFTY_TICK

from .build import DERIVED, FINAL_STATUS, PROCESSED, READ_COLUMNS, Config, process_table
from .rates import PolicyRateProxy, ShiftedCurve, TbillCurve
from .solver import METHOD_NAMES

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "reports/implied_volatility_analysis.json"
HOLDOUT_START = date(2026, 4, 1)
WINDOW_IST = (14 * 60 + 30, 14 * 60 + 59)
LIQUID_MINUTES = 15
ATM_K_MAX = 0.01
Z_FIT_MAX = 1.5
SOURCES = ("senthil", "rahul")
DTE_EDGES = (0.0, 0.5, 1.5, 4.5, 9.5, 30.5, 90.5, np.inf)
DTE_LABELS = ("0", "1", "2-4", "5-9", "10-30", "31-90", ">90")
K_EDGES = (-np.inf, -0.10, -0.05, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.05, 0.10, np.inf)
K_LABELS = ("<-10%", "-10..-5%", "-5..-2%", "-2..-1%", "-1..-0.5%", "-0.5..0.5%", "0.5..1%",
            "1..2%", "2..5%", "5..10%", ">10%")
Z_BINS = np.round(np.arange(-3.0, 3.01, 0.25), 2)
WIDTH_LOG_EDGES = np.arange(-6.0, 1.01, 0.1)          # log10(full half-tick width, decimal vol)
VEGA_LOG_EDGES = np.arange(-4.0, 4.51, 0.1)           # log10(vega per vol point)
THRESHOLDS = (0.0025, 0.005, 0.01, 0.02, 0.05)
VENDOR_DIFF_EDGES = np.arange(-20.0, 20.001, 0.05)    # vol points
IV_SCATTER_EDGES = np.arange(0.0, 80.01, 0.5)         # vol points
COLUMNS = ["source", "timestamp_utc", "trade_date", "expiry_date", "strike", "option_type", "close",
           "volume", "spot", "T", "rate", "discount", "forward", "forward_all", "forward_n_pairs",
           "forward_spread", "forward_status", "target_strike_excluded", "log_moneyness", "iv",
           "solver_status", "method", "iterations", "vega", "iv_lo_halftick", "iv_hi_halftick",
           "iv_fwd_uncertainty", "delta_fwd", "status", "vendor_iv_raw"]
REL = FINAL_STATUS["reliable"]
POOR = FINAL_STATUS["poorly_identified"]
FWDS = FINAL_STATUS["forward_sensitive"]


def _np(t: pa.Table, name: str) -> np.ndarray:
    return t.column(name).combine_chunks().to_numpy(zero_copy_only=False)


def _q(x, qs=(1, 5, 25, 50, 75, 95, 99)) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    out = {"n": int(x.size)}
    if x.size:
        out.update({f"p{q}": float(np.percentile(x, q)) for q in qs})
        out["mean"] = float(x.mean())
    return out


def dte_bucket(T_years) -> np.ndarray:
    return np.digitize(np.asarray(T_years) * 365.0, DTE_EDGES[1:-1])


def k_bucket(k) -> np.ndarray:
    return np.digitize(np.asarray(k), K_EDGES[1:-1])


# ------------------------------------------------------------------ cross-sections
def _interp(x, y, x0):
    """Linear interpolation at x0 within [min x, max x]; NaN outside (no extrapolation)."""
    if x.size < 2 or not (x[0] <= x0 <= x[-1]):
        return np.nan
    return float(np.interp(x0, x, y))


def smile_metrics(k, iv, T, delta, is_call) -> dict:
    """Skew measures of one expiry's OTM smile (arrays of contracts, any order)."""
    order = np.argsort(k)
    k, iv, delta, is_call = k[order], iv[order], delta[order], is_call[order]
    out = {"n": int(k.size), "k_min": float(k[0]) if k.size else np.nan,
           "k_max": float(k[-1]) if k.size else np.nan}
    below = np.flatnonzero(k < 0)
    above = np.flatnonzero(k >= 0)
    atm = np.nan
    if below.size and above.size:
        i, j = below[-1], above[0]
        if -k[i] <= ATM_K_MAX and k[j] <= ATM_K_MAX:
            atm = float(iv[i] + (iv[j] - iv[i]) * (0 - k[i]) / (k[j] - k[i]))
    out["atm"] = atm
    sd = atm * np.sqrt(T) if np.isfinite(atm) else np.nan
    out["sd"] = sd
    if np.isfinite(sd):
        out["iv_zm1"] = _interp(k, iv, -sd)
        out["iv_zp1"] = _interp(k, iv, sd)
        out["rr_z1"] = out["iv_zp1"] - out["iv_zm1"]
        z = k / sd
        m = np.abs(z) <= Z_FIT_MAX
        if m.sum() >= 5 and (z[m] < 0).any() and (z[m] > 0).any():
            c2, c1, c0 = np.polyfit(z[m], iv[m], 2)
            out.update({"fit_a": float(c0), "fit_slope_z": float(c1), "fit_curv_z": float(c2),
                        "fit_slope_per_k": float(c1 / sd), "fit_n": int(m.sum())})
    calls = np.flatnonzero(is_call & (k >= 0))
    puts = np.flatnonzero(~is_call & (k < 0))
    c25 = p25 = np.nan
    if calls.size >= 2:
        o = np.argsort(delta[calls])
        c25 = _interp(delta[calls][o], iv[calls][o], 0.25)
    if puts.size >= 2:
        o = np.argsort(delta[puts])
        p25 = _interp(delta[puts][o], iv[puts][o], -0.25)
    out["iv_c25"], out["iv_p25"] = c25, p25
    out["rr25"] = c25 - p25
    out["bf25"] = 0.5 * (c25 + p25) - atm
    return out


def cross_sections(t: pa.Table, day: date, keep_points: bool = False,
                   usable: np.ndarray | None = None) -> tuple[list, dict]:
    """Per-expiry window cross-sections of one day: metrics rows and smile points.

    ``usable`` overrides the default row selection (``status == reliable``), e.g.
    for reliability-threshold sensitivity.
    """
    ts = _np(t, "timestamp_utc").astype("datetime64[m]").astype(np.int64)
    minute = (ts + 330) % 1440
    st = _np(t, "status")
    k = _np(t, "log_moneyness")
    is_call = _np(t, "option_type") == "CE"
    otm = np.where(is_call, k >= 0, k < 0)
    win = (minute >= WINDOW_IST[0]) & (minute <= WINDOW_IST[1])
    ok = (st == REL) if usable is None else np.asarray(usable, bool)
    sel = win & ok & otm
    rows, points = [], {}
    if not sel.any():
        return rows, points
    ex = _np(t, "expiry_date").astype("datetime64[D]").astype(np.int64)[sel]
    strike = _np(t, "strike")[sel]
    cp = is_call[sel]
    data = {"k": k[sel], "iv": _np(t, "iv")[sel], "T": _np(t, "T")[sel],
            "delta": _np(t, "delta_fwd")[sel].astype(float)}
    # all calls and puts (for the alternative ATM: call/put at the strike nearest F)
    win_rel = win & ok
    ex_all = _np(t, "expiry_date").astype("datetime64[D]").astype(np.int64)[win_rel]
    for e in np.unique(ex):
        m = ex == e
        keys = strike[m] * 2 + cp[m]
        uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        med = {name: np.array([np.median(v[m][inv == i]) for i in range(uk.size)])
               for name, v in data.items()}
        c_flag = (uk % 2) == 1
        T_med = float(np.median(med["T"]))
        metrics = {"trade_date": day.isoformat(), "expiry": str(np.datetime64(int(e), "D")),
                   "T_days": T_med * 365.0}
        metrics.update(smile_metrics(med["k"], med["iv"], T_med, med["delta"], c_flag))
        liquid = cnt >= LIQUID_MINUTES
        liq = smile_metrics(med["k"][liquid], med["iv"][liquid], T_med, med["delta"][liquid],
                            c_flag[liquid])
        metrics.update({f"liq_{n}": liq[n] for n in ("n", "atm", "rr_z1", "rr25", "fit_slope_z")
                        if n in liq})
        # alternative ATM: average call/put IV at the strike nearest the forward
        ma = ex_all == e
        k_all = k[win_rel][ma]
        if k_all.size:
            s_all = _np(t, "strike")[win_rel][ma]
            c_all = is_call[win_rel][ma]
            iv_all = _np(t, "iv")[win_rel][ma]
            nearest = s_all[np.argmin(np.abs(k_all))]
            at = s_all == nearest
            if (c_all[at]).any() and (~c_all[at]).any():
                metrics["atm_cp_avg"] = float(0.5 * (np.median(iv_all[at & c_all])
                                                     + np.median(iv_all[at & ~c_all])))
        rows.append(metrics)
        if keep_points:
            points[metrics["expiry"]] = {"k": med["k"].tolist(), "iv": med["iv"].tolist(),
                                         "T_days": T_med * 365.0, "minutes": cnt.tolist()}
    return rows, points


def minute_atm(t: pa.Table) -> dict:
    """ATM IV per minute for the nearest expiry with DTE >= 1 and for an expiring contract."""
    st = _np(t, "status")
    sel = st == REL
    if not sel.any():
        return {}
    k = _np(t, "log_moneyness")[sel]
    is_call = (_np(t, "option_type") == "CE")[sel]
    otm = np.where(is_call, k >= 0, k < 0)
    ts = _np(t, "timestamp_utc").astype("datetime64[m]").astype(np.int64)[sel][otm]
    T = _np(t, "T")[sel][otm]
    iv = _np(t, "iv")[sel][otm]
    k = k[otm]
    ex = _np(t, "expiry_date").astype("datetime64[D]").astype(np.int64)[sel][otm]
    out = {}
    for label, cond in (("front", T * 365 >= 0.5), ("expiry_day", T * 365 < 0.5)):
        if not cond.any():
            continue
        e = ex[cond].min()
        m = cond & (ex == e)
        order = np.lexsort((k[m], ts[m]))
        tsm, km, ivm = ts[m][order], k[m][order], iv[m][order]
        bounds_ = np.flatnonzero(np.r_[True, tsm[1:] != tsm[:-1], True])
        mins, atms = [], []
        for a, b in zip(bounds_[:-1], bounds_[1:]):
            kk, vv = km[a:b], ivm[a:b]
            lo = np.flatnonzero(kk < 0)
            hi = np.flatnonzero(kk >= 0)
            if lo.size and hi.size and -kk[lo[-1]] <= ATM_K_MAX and kk[hi[0]] <= ATM_K_MAX:
                i, j = lo[-1], hi[0]
                atms.append(vv[i] + (vv[j] - vv[i]) * (-kk[i]) / (kk[j] - kk[i]))
                mins.append(int((tsm[a] + 330) % 1440))
        out[label] = {"minute": mins, "atm": atms}
    return out


def arbitrage_checks(t: pa.Table) -> dict:
    """Single-minute price monotonicity/convexity and total-variance calendar checks."""
    ts = _np(t, "timestamp_utc").astype("datetime64[m]").astype(np.int64)
    minute = (ts + 330) % 1440
    st = _np(t, "status")
    win = (minute >= WINDOW_IST[0]) & (minute <= WINDOW_IST[1])
    if not (win & (st == REL)).any():
        return {}
    cand = ts[win & (st == REL)]
    u, c = np.unique(cand, return_counts=True)
    snap = u[np.argmax(c)]
    have_fwd = np.isfinite(_np(t, "forward_all")) & (ts == snap)
    have_fwd &= ~np.isin(st, [FINAL_STATUS["zero_maturity"], FINAL_STATUS["missing_rate"],
                              FINAL_STATUS["no_forward"]])
    out = {"snapshot_minute_ist": int((snap + 330) % 1440), "strike_triples": 0,
           "monotonicity_pairs": 0, "monotonicity_violations_raw": 0,
           "monotonicity_violations_gt_tick": 0, "convexity_violations_raw": 0,
           "convexity_violations_gt_tick": 0, "calendar_points": 0,
           "monotonicity_pairs_near": 0, "monotonicity_violations_gt_tick_near": 0,
           "strike_triples_near": 0, "convexity_violations_gt_tick_near": 0,
           "convexity_violations_gt_5ticks": 0, "convexity_violations_gt_1pt": 0,
           "convexity_violations_gt_1pt_near": 0, "strike_triples_price_lt5": 0,
           "convexity_violations_gt_tick_price_lt5": 0,
           "calendar_violations_raw": 0, "calendar_violations_robust": 0}
    ex = _np(t, "expiry_date").astype("datetime64[D]").astype(np.int64)
    strike, close = _np(t, "strike"), _np(t, "close")
    is_call = _np(t, "option_type") == "CE"
    fwd, disc = _np(t, "forward_all"), _np(t, "discount")
    for e in np.unique(ex[have_fwd]):
        m = have_fwd & (ex == e)
        # Out-of-the-money legs only (calls K >= F, puts K < F, the put converted to a call
        # price by parity C = P + D (F - K) with the group's in-sample forward): ITM legs are
        # the least liquid and their parity conversion adds the forward's noise.
        K, C, is_c = strike[m], close[m], is_call[m]
        F, D = float(np.median(fwd[m])), float(np.median(disc[m]))
        otm_leg = np.where(is_c, K >= F, K < F)
        K, C, is_c = K[otm_leg], C[otm_leg], is_c[otm_leg]
        o = np.argsort(K)
        ks = K[o]
        cs = np.where(is_c, C, C + D * (F - K))[o]
        near = np.abs(np.log(ks / F)) <= 0.02
        if ks.size >= 2:
            d = np.diff(cs)
            nr = near[1:] & near[:-1]
            out["monotonicity_pairs"] += int(d.size)
            out["monotonicity_violations_raw"] += int((d > 0).sum())
            out["monotonicity_violations_gt_tick"] += int((d > NIFTY_TICK).sum())
            out["monotonicity_pairs_near"] += int(nr.sum())
            out["monotonicity_violations_gt_tick_near"] += int(((d > NIFTY_TICK) & nr).sum())
        if ks.size >= 3:
            s1 = np.diff(cs) / np.diff(ks)
            # butterfly price per unit strike spacing (= C1 - 2 C2 + C3 for equal spacing)
            conv = (s1[1:] - s1[:-1]) * 0.5 * (ks[2:] - ks[:-2])
            nr = near[2:] & near[1:-1] & near[:-2]
            out["strike_triples"] += int(conv.size)
            out["convexity_violations_raw"] += int((conv < 0).sum())
            out["convexity_violations_gt_tick"] += int((conv < -NIFTY_TICK).sum())
            out["strike_triples_near"] += int(nr.sum())
            out["convexity_violations_gt_tick_near"] += int(((conv < -NIFTY_TICK) & nr).sum())
            out["convexity_violations_gt_5ticks"] += int((conv < -5 * NIFTY_TICK).sum())
            out["convexity_violations_gt_1pt"] += int((conv < -1.0).sum())
            out["convexity_violations_gt_1pt_near"] += int(((conv < -1.0) & nr).sum())
            cheap = (cs[2:] < 5) | (cs[:-2] < 5)
            out["strike_triples_price_lt5"] += int(cheap.sum())
            out["convexity_violations_gt_tick_price_lt5"] += int(((conv < -NIFTY_TICK) & cheap).sum())
    # calendar: total variance w = iv^2 T at common k, adjacent expiries, OTM reliable, same minute
    rel = (ts == snap) & (st == REL)
    k = _np(t, "log_moneyness")
    otm = np.where(is_call, k >= 0, k < 0)
    rel &= otm
    T = _np(t, "T")
    iv = _np(t, "iv")
    lo_iv = _np(t, "iv_lo_halftick").astype(float)
    hi_iv = _np(t, "iv_hi_halftick").astype(float)
    slices = []
    for e in np.unique(ex[rel]):
        m = rel & (ex == e)
        o = np.argsort(k[m])
        if m.sum() >= 2:
            slices.append((float(np.median(T[m])), k[m][o], (iv[m] ** 2 * T[m])[o],
                           (lo_iv[m] ** 2 * T[m])[o], (hi_iv[m] ** 2 * T[m])[o]))
    slices.sort(key=lambda s: s[0])
    for (t1, k1, w1, l1, h1), (t2, k2, w2, l2, h2) in zip(slices[:-1], slices[1:]):
        grid = k2[(k2 >= k1[0]) & (k2 <= k1[-1])]
        if grid.size == 0:
            continue
        w1g = np.interp(grid, k1, w1)
        h1g = np.interp(grid, k1, h1)
        sel2 = np.isin(k2, grid)
        out["calendar_points"] += int(grid.size)
        out["calendar_violations_raw"] += int((w2[sel2] < w1g).sum())
        out["calendar_violations_robust"] += int((h2[sel2] < np.interp(grid, k1, l1)).sum())
        del h1g
    return out


def surface_grid(points: dict, n_k: int = 61, n_t: int = 40, min_T_days: float = 0.5) -> dict:
    """Interpolated IV surface from one day's observed OTM smiles; no extrapolation.

    ``points``: expiry -> {"k": [...], "iv": [...], "T_days": float}.  Total
    variance ``w = iv^2 T`` is interpolated linearly in ``k`` within each
    expiry's observed range, then linearly in ``T`` at fixed ``k`` between the two
    bracketing expiries, only where both cover that ``k``.  Expiries shorter than
    ``min_T_days`` (the expiry day) are excluded as unstable.  Cells outside the
    observed support are NaN.  Observed values are returned unchanged alongside.
    """
    sl = sorted(((v["T_days"] / 365.0, np.asarray(v["k"]), np.asarray(v["iv"]))
                 for v in points.values() if v["T_days"] >= min_T_days and len(v["k"]) >= 2),
                key=lambda x: x[0])
    if len(sl) < 2:
        return {"k": [], "T_days": [], "iv": [], "observed": [], "calendar_violations_fitted": 0}
    k_lo = min(s_[1].min() for s_ in sl)
    k_hi = max(s_[1].max() for s_ in sl)
    kg = np.linspace(k_lo, k_hi, n_k)
    W = np.full((len(sl), n_k), np.nan)
    for i, (T, k, iv) in enumerate(sl):
        o = np.argsort(k)
        inside = (kg >= k[o][0]) & (kg <= k[o][-1])
        W[i, inside] = np.interp(kg[inside], k[o], (iv[o] ** 2 * T))
    Ts = np.array([s_[0] for s_ in sl])
    tg = np.linspace(Ts[0], Ts[-1], n_t)
    grid = np.full((n_t, n_k), np.nan)
    for a, t in enumerate(tg):
        j = min(int(np.searchsorted(Ts, t, side="right")), len(Ts) - 1)
        i = max(j - 1, 0)
        if Ts[j] == Ts[i]:
            w = W[i]
        else:
            x = (t - Ts[i]) / (Ts[j] - Ts[i])
            w = (1 - x) * W[i] + x * W[j]           # NaN unless both expiries cover k
        grid[a] = np.sqrt(np.where(w > 0, w, np.nan) / t)
    viol = int(np.nansum(np.diff(W, axis=0) < 0))
    return {"k": kg.tolist(), "T_days": (tg * 365).tolist(), "iv": grid.tolist(),
            "observed": [{"T_days": T * 365, "k": k.tolist(), "iv": iv.tolist()} for T, k, iv in sl],
            "calendar_violations_fitted": viol,
            "calendar_comparisons_fitted": int(np.isfinite(np.diff(W, axis=0)).sum())}


# ------------------------------------------------------------------ per-day worker
def analyse_day(args) -> dict:
    source, path, keep_points = args
    day = partition_trade_date(Path(path))
    t = pq.read_table(Path(path) / "part-00000.parquet", columns=COLUMNS)
    st = _np(t, "status")
    T = _np(t, "T")
    k = _np(t, "log_moneyness")
    is_call = _np(t, "option_type") == "CE"
    db = dte_bucket(T)
    kb = k_bucket(np.nan_to_num(k, nan=0.0))
    solved = (st == REL) | (st == POOR) | (st == FWDS)
    width = (_np(t, "iv_hi_halftick") - _np(t, "iv_lo_halftick")).astype(float)
    vega_pt = _np(t, "vega").astype(float) / 100.0
    nd, nk = len(DTE_LABELS), len(K_LABELS)
    res: dict = {"source": source, "trade_date": day.isoformat(), "holdout": day >= HOLDOUT_START}

    otm_all = np.where(is_call, k >= 0, k < 0)
    minute_all = (_np(t, "timestamp_utc").astype("datetime64[m]").astype(np.int64) + 330) % 1440
    in_win = (minute_all >= WINDOW_IST[0]) & (minute_all <= WINDOW_IST[1])
    res["counts"] = {"rows": int(st.size), "reliable": int((st == REL).sum()),
                     "reliable_otm": int(((st == REL) & otm_all).sum()),
                     "reliable_itm": int(((st == REL) & ~otm_all).sum()),
                     "reliable_otm_window": int(((st == REL) & otm_all & in_win).sum())}
    # coverage & status by bucket
    status_bucket = np.zeros((len(FINAL_STATUS), nd), np.int64)
    np.add.at(status_bucket, (st, db), 1)
    res["status_by_dte"] = status_bucket.tolist()
    cov = np.zeros((nk, nd), np.int64)
    np.add.at(cov, (kb[st == REL], db[st == REL]), 1)
    res["reliable_k_dte"] = cov.tolist()
    # solver
    meth = _np(t, "method")
    sst = _np(t, "solver_status")
    it = _np(t, "iterations").astype(int)
    res["newton_iter_hist"] = np.bincount(it[(meth == 1) & (sst == 0)], minlength=60)[:60].tolist()
    res["brent_calls_hist"] = np.bincount(np.minimum(it[(meth == 2) & (sst == 0)], 199),
                                          minlength=200).tolist()
    # identifiability
    lw = np.log10(np.clip(width, 1e-6, 10.0))
    wh = np.zeros((nk, nd, WIDTH_LOG_EDGES.size - 1), np.int64)
    good = solved & np.isfinite(width)
    wi = np.clip(np.digitize(lw, WIDTH_LOG_EDGES) - 1, 0, WIDTH_LOG_EDGES.size - 2)
    np.add.at(wh, (kb[good], db[good], wi[good]), 1)
    res["width_hist"] = wh.tolist()
    res["width_unbounded"] = int((solved & ~np.isfinite(width)).sum())
    vw = np.zeros((VEGA_LOG_EDGES.size - 1, WIDTH_LOG_EDGES.size - 1), np.int64)
    vi = np.clip(np.digitize(np.log10(np.clip(vega_pt, 1e-4, 1e4)), VEGA_LOG_EDGES) - 1, 0,
                 VEGA_LOG_EDGES.size - 2)
    np.add.at(vw, (vi[good], wi[good]), 1)
    res["vega_width_hist"] = vw.tolist()
    thr = np.zeros((len(THRESHOLDS), nk, nd), np.int64)
    for i, x in enumerate(THRESHOLDS):
        m = solved & (width <= x)
        np.add.at(thr[i], (kb[m], db[m]), 1)
    res["threshold_counts"] = thr.tolist()
    sol_kd = np.zeros((nk, nd), np.int64)
    np.add.at(sol_kd, (kb[solved], db[solved]), 1)
    res["solved_k_dte"] = sol_kd.tolist()
    rng = np.random.default_rng(int(day.strftime("%Y%m%d")))
    gi = np.flatnonzero(good & (vega_pt > 0))
    pick = rng.choice(gi, min(300, gi.size), replace=False) if gi.size else gi
    res["linear_vs_exact_width"] = np.c_[width[pick], 2 * (NIFTY_TICK / 2) / (vega_pt[pick] * 100)].tolist()

    # forwards: group level from rows whose strike was not excluded
    fall = _np(t, "forward_all")
    spot = _np(t, "spot")
    ts = _np(t, "timestamp_utc").astype("datetime64[m]").astype(np.int64)
    ex = _np(t, "expiry_date").astype("datetime64[D]").astype(np.int64)
    gkey = ts * 1_000_000 + ex
    incl = ~_np(t, "target_strike_excluded") & np.isfinite(fall)
    _, first = np.unique(gkey[incl], return_index=True)
    gi = np.flatnonzero(incl)[first]
    spread = _np(t, "forward_spread").astype(float)
    npairs = _np(t, "forward_n_pairs").astype(int)
    rate = _np(t, "rate")
    basis = fall[gi] / spot[gi] - 1.0
    Tg = T[gi]
    with np.errstate(divide="ignore", invalid="ignore"):
        carry = np.log(fall[gi] / spot[gi]) / Tg
    q_impl = rate[gi] - carry
    long_ = Tg * 365 >= 7.0
    res["forward_groups"] = {
        "n": int(gi.size),
        "npairs_hist": np.bincount(np.minimum(npairs[gi], 9), minlength=10).tolist(),
        "spread_by_dte": [spread[gi][dte_bucket(Tg) == b].tolist()[:400] for b in range(nd)],
        "basis_bp_by_dte": [(basis[dte_bucket(Tg) == b] * 1e4).tolist()[:400] for b in range(nd)],
        "q_implied_ge7d": q_impl[long_].tolist()[:400],
        "carry_ge7d": carry[long_].tolist()[:400],
        "carry_all_T_days": np.c_[Tg * 365, carry].tolist()[:400],
    }
    exc = _np(t, "target_strike_excluded") & np.isfinite(fall) & np.isfinite(_np(t, "forward"))
    res["loo_rel_change"] = (np.abs(_np(t, "forward")[exc] / fall[exc] - 1.0)).tolist()[:2000]
    # call-put IV agreement at the same strike and minute (both reliable; leave-one-out forwards)
    strike = _np(t, "strike")
    cp_d, cp_T = cp_pairs(t)
    res["cp_diff_by_dte"] = [cp_d[dte_bucket(cp_T) == b].tolist()[:1000] for b in range(nd)]
    res["cp_pairs"] = int(cp_d.size)
    # vendor
    if source == "rahul":
        vend = _np(t, "vendor_iv_raw").astype(float)
        ivp = _np(t, "iv") * 100
        ok = (st == REL) & np.isfinite(vend) & (vend > 0)
        d = ivp[ok] - vend[ok]
        v = {"n": int(ok.sum()), "vendor_rows": int(np.isfinite(vend).sum()),
             "vendor_gt_200pct": int((vend > 200).sum()),
             "abs_diff_gt_20": int((np.abs(d) > 20).sum()),
             "abs_diff_gt_5": int((np.abs(d) > 5).sum()),
             "vendor_zero_or_negative": int((vend <= 0).sum()),
             "vendor_null": int(np.isnan(vend).sum()),
             "sum_d": float(d.sum()), "sum_abs_d": float(np.abs(d).sum()),
             "sum_d2": float((d ** 2).sum()),
             "sx": float(ivp[ok].sum()), "sy": float(vend[ok].sum()),
             "sxx": float((ivp[ok] ** 2).sum()), "syy": float((vend[ok] ** 2).sum()),
             "sxy": float((ivp[ok] * vend[ok]).sum()),
             "hist": np.histogram(np.clip(d, -19.99, 19.99), VENDOR_DIFF_EDGES)[0].tolist(),
             "scatter": np.histogram2d(np.clip(ivp[ok], 0, 79.9), np.clip(vend[ok], 0, 79.9),
                                       [IV_SCATTER_EDGES, IV_SCATTER_EDGES])[0].astype(int).tolist(),
             "median_d_day": float(np.median(d)) if d.size else None,
             "median_abs_d_day": float(np.median(np.abs(d))) if d.size else None}
        # Expiry-day clock: the time to expiry the vendor value implies for the same price,
        # T_v = (IV / IV_vendor)^2 T (exact when both use the same forward; F ~ S at 0 DTE).
        e0 = ok & (T * 365 < 0.5)
        v["expiry_day_rows"] = int(e0.sum())
        v["expiry_day_implied_T_offset_hours_median"] = (
            float(np.median(((ivp[e0] / vend[e0]) ** 2 - 1.0) * T[e0] * 365 * 24)) if e0.sum() >= 100 else None)
        kbo, dbo = kb[ok], db[ok]
        v["by_k"] = [[float(np.sum(d[kbo == i])), float(np.sum(np.abs(d[kbo == i]))), int((kbo == i).sum())]
                     for i in range(nk)]
        v["by_dte"] = [[float(np.sum(d[dbo == i])), float(np.sum(np.abs(d[dbo == i]))), int((dbo == i).sum())]
                       for i in range(nd)]
        v["sample"] = np.c_[d, kbo, dbo].tolist()[::max(1, d.size // 1500)]
        top = np.argsort(-np.abs(d))[:5]
        oki = np.flatnonzero(ok)[top]
        v["extremes"] = [{"timestamp_utc": str(_np(t, "timestamp_utc")[i]), "strike": float(strike[i]),
                          "type": "CE" if is_call[i] else "PE", "expiry": str(_np(t, "expiry_date")[i]),
                          "T_days": float(T[i] * 365), "k": float(k[i]), "close": float(_np(t, "close")[i]),
                          "iv_pct": float(ivp[i]), "vendor_pct": float(vend[i])} for i in oki]
        res["vendor"] = v
    # cross-sections, minute ATM, arbitrage
    rows, points = cross_sections(t, day, keep_points=keep_points)
    res["xs"] = rows
    res["points"] = points
    res["minute_atm"] = minute_atm(t)
    res["arbitrage"] = arbitrage_checks(t)
    spot_u = np.unique(np.c_[ts, spot], axis=0)
    r = np.diff(np.log(spot_u[:, 1]))
    res["intraday_rv"] = float(np.sqrt(np.sum(r ** 2) * 252)) if r.size > 10 else None
    return res


# ------------------------------------------------------------------ statistics
def block_bootstrap_ci(x, block: int = 5, reps: int = 2000, seed: int = 20261216) -> dict:
    """Mean and 95% moving-block bootstrap CI of a day-ordered series."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2 * block:
        return {"n_days": int(n), "mean": float(x.mean()) if n else None}
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    means = x[idx].mean(axis=1)
    return {"n_days": int(n), "mean": float(x.mean()), "median": float(np.median(x)),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "share_negative": float(np.mean(x < 0)), "block_days": block, "reps": reps}


def day_series(xs: list[dict], bucket: str, field: str) -> tuple[list[str], np.ndarray]:
    """One value per trade date: the nearest expiry whose DTE falls in ``bucket``."""
    b = DTE_LABELS.index(bucket)
    best: dict[str, tuple[float, float]] = {}
    for r in xs:
        if dte_bucket(r["T_days"] / 365.0) != b:
            continue
        v = r.get(field, np.nan)
        if v is None or not np.isfinite(v):
            continue
        if r["trade_date"] not in best or r["T_days"] < best[r["trade_date"]][0]:
            best[r["trade_date"]] = (r["T_days"], v)
    days = sorted(best)
    return days, np.array([best[d][1] for d in days])


# ------------------------------------------------------------------ sensitivity runs
SENSITIVITY_VARIANTS = ("base", "tbill_plus_100bp", "tbill_minus_100bp", "bis_policy_proxy",
                        "zero_rate_illustrative", "in_sample_forward", "n_pairs_3", "n_pairs_9",
                        "max_spread_0.1pct", "max_spread_0.5pct")


def _variant(name: str):
    tb = TbillCurve()
    return {
        "base": (tb, Config()),
        "tbill_plus_100bp": (ShiftedCurve(tb, 0.01), Config()),
        "tbill_minus_100bp": (ShiftedCurve(tb, -0.01), Config()),
        "bis_policy_proxy": (PolicyRateProxy(), Config()),
        "zero_rate_illustrative": (_ZeroCurve(), Config()),
        "in_sample_forward": (tb, Config(leave_one_out=False)),
        "n_pairs_3": (tb, Config(n_pairs=3)),
        "n_pairs_9": (tb, Config(n_pairs=9)),
        "max_spread_0.1pct": (tb, Config(max_spread=0.001)),
        "max_spread_0.5pct": (tb, Config(max_spread=0.005)),
    }[name]


def _sensitivity_day(path: str) -> dict:
    p = Path(path)
    day = partition_trade_date(p)
    t = pq.read_table(p / "part-00000.parquet", columns=READ_COLUMNS)
    tables = {}
    for name in SENSITIVITY_VARIANTS:
        curve, cfg = _variant(name)
        tables[name], _ = process_table(t, day, curve, cfg)
    base = tables["base"]
    b_st, b_iv, b_T = _np(base, "status"), _np(base, "iv"), _np(base, "T")
    base_xs = {r["expiry"]: r for r in cross_sections(base, day)[0]}
    out = {}
    for name, tab in tables.items():
        st, iv = _np(tab, "status"), _np(tab, "iv")
        both = (st == REL) & (b_st == REL)
        d = np.abs(iv[both] - b_iv[both]) * 100
        db = dte_bucket(b_T[both])
        atm, rr = [], []
        for r in cross_sections(tab, day)[0]:
            b = base_xs.get(r["expiry"])
            if b is not None:
                atm.append((r.get("atm", np.nan) - b.get("atm", np.nan)) * 100)
                rr.append((r.get("rr_z1", np.nan) - b.get("rr_z1", np.nan)) * 100)
        cp, _ = cp_pairs(tab)
        out[name] = {"rel": int((st == REL).sum()), "both": int(both.sum()),
                     "d_abs": d[:: max(1, d.size // 500)].tolist(),
                     "d_by_dte": [d[db == i][:200].tolist() for i in range(len(DTE_LABELS))],
                     "atm": atm, "rr": rr, "cp": np.abs(cp)[:2000].tolist()}
    return out


def sensitivity(source: str, every: int = 10, workers: int = 8) -> dict:
    """Re-run the partition computation in memory with alternative rates / forward methods.

    Every ``every``-th pre-holdout trade date; differences are against the stored
    configuration (``base``) for observations reliable under both.
    """
    parts = [p for p in list_partitions(PROCESSED / source) if partition_trade_date(p) < HOLDOUT_START]
    parts = parts[::every]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        days = list(pool.map(_sensitivity_day, [str(p) for p in parts]))
    out = {"days": [partition_trade_date(p).isoformat() for p in parts], "variants": {}}
    for name in SENSITIVITY_VARIANTS:
        a = [d[name] for d in days]
        cat = lambda key: [x for d in a for x in d[key]]  # noqa: E731
        out["variants"][name] = {
            "reliable_rows": sum(d["rel"] for d in a),
            "reliable_in_both_with_base": sum(d["both"] for d in a),
            "abs_iv_change_volpts": _q(cat("d_abs"), (50, 90, 99)),
            "abs_iv_change_volpts_by_dte": {DTE_LABELS[i]: _q([x for d in a for x in d["d_by_dte"][i]], (50, 99))
                                            for i in range(len(DTE_LABELS))},
            "atm_change_volpts": _q(cat("atm"), (1, 50, 99)),
            "rr_z1_change_volpts": _q(cat("rr"), (1, 50, 99)),
            "call_put_abs_iv_diff_volpts": _q(cat("cp"), (50, 90, 99))}
    return out


def vendor_conventions(every: int = 20, workers: int = 8) -> dict:
    """Which pricing convention best reproduces the Rahul vendor IV? (sample of days)."""
    parts = [p for p in list_partitions(DERIVED / "rahul") if partition_trade_date(p) < HOLDOUT_START]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        days = list(pool.map(_vendor_day, [str(p) for p in parts[::every]]))
    out = {"days": len(days), "variants": {}}
    for name in days[0]["mae"]:
        arr = np.concatenate([np.array(x["diff"][name]).reshape(-1, 2) for x in days])
        d, db = arr[:, 0], arr[:, 1].astype(int)
        out["variants"][name] = {
            "rows_sampled": int(d.size), "mae_volpts": float(np.mean(np.abs(d))),
            "median_signed_volpts": float(np.median(d)), "median_abs_volpts": float(np.median(np.abs(d))),
            "median_abs_by_dte": {DTE_LABELS[i]: float(np.median(np.abs(d[db == i])))
                                  for i in range(len(DTE_LABELS)) if (db == i).any()},
            "median_signed_by_dte": {DTE_LABELS[i]: float(np.median(d[db == i]))
                                     for i in range(len(DTE_LABELS)) if (db == i).any()}}
    lag = {}
    for L in ("-2", "-1", "0", "1", "2"):
        v = [x["lag_corr"][L] for x in days if x["lag_corr"].get(L) is not None]
        lag[L] = float(np.median(v)) if v else None
    out["median_corr_of_minute_changes_recovered_vs_vendor_by_lag"] = lag
    out["note"] = ("vendor IV compared with IVs recomputed from the same close under alternative "
                   "conventions; lag L correlates the vendor change at minute t with the recovered "
                   "change at t+L (contract by contract, consecutive minutes only)")
    return out


def _vendor_day(path: str) -> dict:
    from pricing.conventions import SECONDS_PER_YEAR
    from .solver import implied_vol
    p = Path(path)
    t = pq.read_table(p / "part-00000.parquet", columns=COLUMNS)
    st = _np(t, "status")
    vend = _np(t, "vendor_iv_raw").astype(float)
    ok = (st == REL) & np.isfinite(vend) & (vend > 0)
    t = t.filter(pa.array(ok))
    vend = vend[ok]
    close, K, T = _np(t, "close"), _np(t, "strike"), _np(t, "T")
    S, F, D, r = _np(t, "spot"), _np(t, "forward"), _np(t, "discount"), _np(t, "rate")
    is_call = _np(t, "option_type") == "CE"
    ts = _np(t, "timestamp_utc").astype("datetime64[m]").astype(np.int64)
    ex = _np(t, "expiry_date").astype("datetime64[D]").astype(np.int64)
    day0 = ts // 1440
    variants = {
        "recovered_forward_tbill": (F, D, T),
        "spot_r_tbill_q0": (S * np.exp(r * T), D, T),
        "spot_r0_q0": (S, np.ones_like(T), T),
        "spot_r_tbill_q0_T_to_expiry_midnight": None,
        "spot_r_tbill_q0_T_integer_days": None,
    }
    T_mid = ((ex + 1) * 1440 - 330 - (ts + 1)) * 60 / SECONDS_PER_YEAR     # to 24:00 IST
    T_int = np.maximum(ex - (ts + 330) // 1440, 0) / 365.0
    del day0
    variants["spot_r_tbill_q0_T_to_expiry_midnight"] = (S * np.exp(r * T_mid), np.exp(-r * T_mid), T_mid)
    Ti = np.where(T_int > 0, T_int, np.nan)
    variants["spot_r_tbill_q0_T_integer_days"] = (S * np.exp(r * Ti), np.exp(-r * Ti), Ti)
    diff, mae = {}, {}
    for name, (Fv, Dv, Tv) in variants.items():
        res = implied_vol(close, Fv, K, Tv, Dv, is_call)
        good = res["status"] == 0
        d = res["iv"][good] * 100 - vend[good]
        db = dte_bucket(T[good])
        step = max(1, d.size // 3000)
        diff[name] = np.c_[d, db][::step].tolist()
        mae[name] = float(np.mean(np.abs(d))) if d.size else None
    # timing: minute-change correlation by lag, per contract
    iv = _np(t, "iv") * 100
    o = np.lexsort((ts, is_call, K, ex))
    ts_o, key = ts[o], (ex * 100000 + K.astype(np.int64)) * 2 + is_call
    key = key[o]
    dv, dr = np.diff(vend[o]), np.diff(iv[o])
    consec = (np.diff(ts_o) == 1) & (key[1:] == key[:-1])
    lag_corr = {}
    for L in (-2, -1, 0, 1, 2):
        a = np.flatnonzero(consec)
        b = a + L
        valid = (b >= 0) & (b < consec.size)
        a, b = a[valid], b[valid]
        valid = consec[b] & (key[1:][b] == key[1:][a]) & (ts_o[1:][b] - ts_o[1:][a] == L)
        a, b = a[valid], b[valid]
        lag_corr[str(L)] = float(np.corrcoef(dv[a], dr[b])[0, 1]) if a.size > 100 else None
    return {"diff": diff, "mae": mae, "lag_corr": lag_corr}


class _ZeroCurve:
    """r = 0 at every maturity (sensitivity only; not a measured rate)."""

    source = "zero_rate_illustrative"

    def on(self, trade_date):
        from .rates import RateSnapshot
        return RateSnapshot(trade_date, (1,), (0.0,), (trade_date,), self.source)


def cp_pairs(t: pa.Table) -> tuple[np.ndarray, np.ndarray]:
    """``(IV_call - IV_put in vol points, T)`` for every strike and minute where both are reliable."""
    rel = _np(t, "status") == REL
    ts = _np(t, "timestamp_utc").astype("datetime64[m]").astype(np.int64)[rel]
    ex = _np(t, "expiry_date").astype("datetime64[D]").astype(np.int64)[rel]
    strike = _np(t, "strike")[rel]
    iv = _np(t, "iv")[rel]
    T = _np(t, "T")[rel]
    c = (_np(t, "option_type") == "CE")[rel]
    o = np.lexsort((c, strike, ex, ts))
    ts, ex, strike, iv, c, T = ts[o], ex[o], strike[o], iv[o], c[o], T[o]
    same = (ts[1:] == ts[:-1]) & (ex[1:] == ex[:-1]) & (strike[1:] == strike[:-1]) & ~c[:-1] & c[1:]
    i = np.flatnonzero(same)
    return (iv[i + 1] - iv[i]) * 100, T[i]


# ------------------------------------------------------------------ assembly
def _sum_lists(items, key):
    return np.sum([np.array(x[key]) for x in items], axis=0)


def summarise_source(source: str, days: list[dict]) -> dict:
    an = [d for d in days if not d["holdout"]]
    out: dict = {"days_total": len(days), "days_analysed": len(an),
                 "holdout_days": len(days) - len(an)}
    c_all = {k_: sum(d["counts"][k_] for d in days) for k_ in days[0]["counts"]}
    c_an = {k_: sum(d["counts"][k_] for d in an) for k_ in days[0]["counts"]}
    out["surface_eligibility"] = {
        "iv_candidates": c_all["rows"], "reliable": c_all["reliable"],
        "not_reliable": c_all["rows"] - c_all["reliable"],
        "reliable_itm_excluded": c_all["reliable_itm"],
        "reliable_otm_in_holdout_excluded": c_all["reliable_otm"] - c_an["reliable_otm"],
        "eligible_reliable_otm_pre_holdout": c_an["reliable_otm"],
        "excluded_from_surface_analysis": c_all["rows"] - c_an["reliable_otm"],
        "of_which_in_14_30_14_59_window_used_for_daily_cross_sections": c_an["reliable_otm_window"]}
    status_dte = _sum_lists(days, "status_by_dte")
    out["status_by_dte_all_days"] = {name: dict(zip(DTE_LABELS, status_dte[c].tolist()))
                                     for name, c in FINAL_STATUS.items()}
    out["reliable_k_dte"] = _sum_lists(an, "reliable_k_dte").tolist()
    nh = _sum_lists(days, "newton_iter_hist")
    out["newton_iterations"] = {"hist": nh.tolist(), "mean": float((nh * np.arange(nh.size)).sum() / nh.sum()),
                                "p50": int(np.searchsorted(np.cumsum(nh), nh.sum() * 0.5)),
                                "p99": int(np.searchsorted(np.cumsum(nh), nh.sum() * 0.99)),
                                "max": int(np.flatnonzero(nh)[-1])}
    bh = _sum_lists(days, "brent_calls_hist")
    out["brent_calls"] = {"n": int(bh.sum()), "hist": bh.tolist()}
    wh = _sum_lists(an, "width_hist")
    out["width_hist"] = wh.tolist()
    out["width_unbounded"] = int(sum(d["width_unbounded"] for d in an))
    out["vega_width_hist"] = _sum_lists(an, "vega_width_hist").tolist()
    thr = _sum_lists(an, "threshold_counts")
    solved = _sum_lists(an, "solved_k_dte")
    out["solved_k_dte"] = solved.tolist()
    out["threshold_share"] = {f"{x * 100:g}": float(thr[i].sum() / max(1, solved.sum()))
                              for i, x in enumerate(THRESHOLDS)}
    out["threshold_share_by_k"] = {f"{x * 100:g}": (thr[i].sum(axis=1) / np.maximum(1, solved.sum(axis=1))).tolist()
                                   for i, x in enumerate(THRESHOLDS)}
    out["threshold_share_by_dte"] = {f"{x * 100:g}": (thr[i].sum(axis=0) / np.maximum(1, solved.sum(axis=0))).tolist()
                                     for i, x in enumerate(THRESHOLDS)}
    lv = np.array([r for d in an for r in d["linear_vs_exact_width"]])
    ratio = lv[:, 0] / lv[:, 1]
    out["linear_vs_exact_width_ratio"] = _q(ratio)
    out["linear_vs_exact_within_10pct_share"] = float(np.mean(np.abs(ratio - 1) <= 0.1))
    # median width per bucket from the histogram
    centers = 10 ** (0.5 * (WIDTH_LOG_EDGES[1:] + WIDTH_LOG_EDGES[:-1]))
    med = np.full(wh.shape[:2], np.nan)
    for i in range(wh.shape[0]):
        for j in range(wh.shape[1]):
            c = wh[i, j]
            if c.sum() >= 50:
                med[i, j] = centers[np.searchsorted(np.cumsum(c), c.sum() / 2)] * 100
    out["median_width_volpts_k_dte"] = np.where(np.isfinite(med), med, None).tolist()

    # forwards
    fg = [d["forward_groups"] for d in an]
    out["forward"] = {
        "groups": int(sum(f["n"] for f in fg)),
        "npairs_hist_0to9plus": np.sum([f["npairs_hist"] for f in fg], axis=0).tolist(),
        "spread_pct_by_dte": {DTE_LABELS[b]: _q(np.concatenate([np.array(f["spread_by_dte"][b]) for f in fg]) * 100,
                                                 (50, 90, 99)) for b in range(len(DTE_LABELS))},
        "basis_bp_by_dte": {DTE_LABELS[b]: _q(np.concatenate([np.array(f["basis_bp_by_dte"][b]) for f in fg]),
                                               (5, 50, 95)) for b in range(len(DTE_LABELS))},
        "implied_q_ge7d": _q(np.concatenate([np.array(f["q_implied_ge7d"]) for f in fg]), (5, 25, 50, 75, 95)),
        "implied_carry_ge7d": _q(np.concatenate([np.array(f["carry_ge7d"]) for f in fg]), (5, 50, 95)),
        "loo_rel_change_pct": _q(np.concatenate([np.array(d["loo_rel_change"]) for d in an]) * 100,
                                 (50, 90, 99)),
        "call_put_iv_diff_volpts_by_dte": {DTE_LABELS[b]: _q(np.concatenate([np.array(d["cp_diff_by_dte"][b]) for d in an]),
                                                             (5, 25, 50, 75, 95))
                                           for b in range(len(DTE_LABELS))},
        "call_put_pairs": int(sum(d["cp_pairs"] for d in an)),
    }
    ca = [r for f in fg for r in f["carry_all_T_days"]]
    out["forward"]["carry_vs_T_sample"] = ca[:: max(1, len(ca) // 3000)]
    out["forward"]["spread_sample_by_dte"] = [
        np.concatenate([np.array(f["spread_by_dte"][b]) for f in fg])[::7].tolist()[:3000]
        for b in range(len(DTE_LABELS))]

    # vendor
    if source == "rahul":
        vs = [d["vendor"] for d in an]
        n = sum(v["n"] for v in vs)
        sx, sy = sum(v["sx"] for v in vs), sum(v["sy"] for v in vs)
        sxx, syy, sxy = sum(v["sxx"] for v in vs), sum(v["syy"] for v in vs), sum(v["sxy"] for v in vs)
        corr = (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))
        hist = np.sum([v["hist"] for v in vs], axis=0)
        cdf = np.cumsum(hist) / hist.sum()
        centers_d = 0.5 * (VENDOR_DIFF_EDGES[1:] + VENDOR_DIFF_EDGES[:-1])
        sample = np.array([r for v in vs for r in v["sample"]])
        byk = np.sum([v["by_k"] for v in vs], axis=0)
        byd = np.sum([v["by_dte"] for v in vs], axis=0)
        daily_med = np.array([v["median_d_day"] for v in vs if v["median_d_day"] is not None])
        out["vendor"] = {
            "comparable_rows": n,
            "vendor_rows_with_value": sum(v["vendor_rows"] for v in vs),
            "vendor_null_rows": sum(v["vendor_null"] for v in vs),
            "vendor_zero_or_negative_rows": sum(v["vendor_zero_or_negative"] for v in vs),
            "vendor_gt_200pct_rows": sum(v["vendor_gt_200pct"] for v in vs),
            "abs_diff_gt_20_rows": sum(v["abs_diff_gt_20"] for v in vs),
            "abs_diff_gt_5_rows": sum(v["abs_diff_gt_5"] for v in vs),
            "units": "vendor values are in percent (recovered decimal IV x 100 compared)",
            "mean_signed_volpts": sum(v["sum_d"] for v in vs) / n,
            "mae_volpts": sum(v["sum_abs_d"] for v in vs) / n,
            "rmse_volpts": float(np.sqrt(sum(v["sum_d2"] for v in vs) / n)),
            "correlation": float(corr),
            "median_signed_volpts_hist": float(centers_d[np.searchsorted(cdf, 0.5)]),
            "median_abs_volpts_sample": float(np.median(np.abs(sample[:, 0]))),
            "signed_quantiles_sample": _q(sample[:, 0], (1, 5, 25, 50, 75, 95, 99)),
            "hist": hist.tolist(),
            "scatter": np.sum([v["scatter"] for v in vs], axis=0).tolist(),
            "by_k": {K_LABELS[i]: {"n": int(byk[i, 2]), "mean_signed": float(byk[i, 0] / byk[i, 2]) if byk[i, 2] else None,
                                   "mae": float(byk[i, 1] / byk[i, 2]) if byk[i, 2] else None,
                                   "median_signed_sample": float(np.median(sample[sample[:, 1] == i, 0]))
                                   if (sample[:, 1] == i).sum() else None}
                     for i in range(len(K_LABELS))},
            "by_dte": {DTE_LABELS[i]: {"n": int(byd[i, 2]), "mean_signed": float(byd[i, 0] / byd[i, 2]) if byd[i, 2] else None,
                                       "mae": float(byd[i, 1] / byd[i, 2]) if byd[i, 2] else None,
                                       "median_signed_sample": float(np.median(sample[sample[:, 2] == i, 0]))
                                       if (sample[:, 2] == i).sum() else None}
                       for i in range(len(DTE_LABELS))},
            "daily_median_signed": block_bootstrap_ci(daily_med),
            "expiry_day_clock": [[d["trade_date"], d["vendor"]["expiry_day_implied_T_offset_hours_median"]]
                                 for d in days if d["vendor"]["expiry_day_implied_T_offset_hours_median"] is not None],
            "by_dte_excluding_expiry_day_note": "see by_dte; DTE 0 dominates RMSE",
            # Row-level records are not published; only an aggregate of the largest gaps.
            "extremes_summary": {
                "n": len(ext := [e for v in vs for e in v["extremes"]]),
                "vendor_pct_of_top_gaps": _q([e["vendor_pct"] for e in ext], (50, 90, 100)),
                "recovered_pct_of_top_gaps": _q([e["iv_pct"] for e in ext], (50, 90, 100)),
                "abs_k_of_top_gaps": _q([abs(e["k"]) for e in ext], (50, 90))},
        }

    # cross-sections and skew
    xs = [r for d in an for r in d["xs"]]
    out["cross_sections"] = len(xs)
    stats = {}
    for b in DTE_LABELS:
        sb = {}
        for field in ("atm", "rr_z1", "rr25", "bf25", "fit_slope_z", "fit_curv_z", "fit_slope_per_k",
                      "liq_atm", "liq_rr_z1", "liq_rr25", "atm_cp_avg"):
            days_, vals = day_series(xs, b, field)
            sb[field] = block_bootstrap_ci(vals * (100 if field not in ("fit_slope_per_k",) else 1))
        days_, a1 = day_series(xs, b, "atm")
        _, a2 = day_series(xs, b, "atm_cp_avg")
        sb["coverage_rr_z1_days"] = len(day_series(xs, b, "rr_z1")[0])
        sb["coverage_rr25_days"] = len(day_series(xs, b, "rr25")[0])
        stats[b] = sb
    out["skew_by_dte"] = stats
    # periods (half-years) for the 2-4 and 5-9 day buckets
    periods = {}
    for b in ("2-4", "5-9", "10-30"):
        days_, vals = day_series(xs, b, "rr_z1")
        for d, v in zip(days_, vals):
            key = f"{d[:4]}H{1 if int(d[5:7]) <= 6 else 2}"
            periods.setdefault(b, {}).setdefault(key, []).append(v * 100)
    out["rr_z1_by_period"] = {b: {p: block_bootstrap_ci(v) for p, v in ps.items()} for b, ps in periods.items()}
    # average smile shape in z by bucket (median over days of iv - atm)
    out["daily_metrics"] = [{k_: (round(v, 6) if isinstance(v, float) else v) for k_, v in r.items()} for r in xs]
    # term structure
    by_day: dict[str, list] = {}
    for r in xs:
        if r["T_days"] >= 0.5 and np.isfinite(r.get("atm", np.nan)):
            by_day.setdefault(r["trade_date"], []).append((r["T_days"], r["atm"]))
    slopes, front = [], []
    days_sorted = sorted(by_day)
    for d in days_sorted:
        v = sorted(by_day[d])
        if len(v) >= 2:
            slopes.append((v[1][1] - v[0][1]) * 100)
            front.append(v[0][1] * 100)
    slopes, front = np.array(slopes), np.array(front)
    ts_out = {"days": int(slopes.size), "slope_front_to_next_volpts": block_bootstrap_ci(slopes),
              "share_upward": float(np.mean(slopes > 0)) if slopes.size else None}
    if slopes.size >= 9:
        cut = np.percentile(front, [100 / 3, 200 / 3])
        reg = np.digitize(front, cut)
        ts_out["by_front_atm_tercile"] = {
            name: {"front_atm_range": [float(front[reg == i].min()), float(front[reg == i].max())],
                   "slope": block_bootstrap_ci(slopes[reg == i]),
                   "share_upward": float(np.mean(slopes[reg == i] > 0))}
            for i, name in enumerate(("low", "mid", "high"))}
    rv = {d["trade_date"]: d["intraday_rv"] for d in an}
    rv_arr = np.array([rv.get(d) if rv.get(d) is not None else np.nan
                       for d in days_sorted if len(by_day[d]) >= 2], float)
    if np.isfinite(rv_arr).sum() >= 9:
        cut = np.nanpercentile(rv_arr, [100 / 3, 200 / 3])
        reg = np.digitize(rv_arr, cut)
        ts_out["by_intraday_rv_tercile"] = {
            name: {"slope": block_bootstrap_ci(slopes[reg == i]), "share_upward": float(np.mean(slopes[reg == i] > 0))}
            for i, name in enumerate(("low", "mid", "high"))}
    out["term_structure"] = ts_out
    out["atm_by_dte"] = {b: stats[b]["atm"] for b in DTE_LABELS}
    # time of day: ATM / day median - 1, front expiry and expiry day
    tod = {}
    for label in ("front", "expiry_day"):
        acc: dict[int, list] = {}
        for d in an:
            m = d["minute_atm"].get(label)
            if not m or len(m["atm"]) < 30:
                continue
            base = np.median(m["atm"])
            for mi, a in zip(m["minute"], m["atm"]):
                acc.setdefault(mi // 15 * 15, []).append(a / base - 1)
        tod[label] = {str(mi): _q(np.array(v) * 100, (25, 50, 75)) for mi, v in sorted(acc.items())}
        tod[label + "_days"] = sum(1 for d in an if d["minute_atm"].get(label)
                                   and len(d["minute_atm"][label]["atm"]) >= 30)
    out["time_of_day_atm_rel_pct"] = tod
    # arbitrage diagnostics
    arb = [d["arbitrage"] for d in an if d["arbitrage"]]
    keys = [k_ for k_ in (arb[0] if arb else {}) if k_ != "snapshot_minute_ist"]
    out["arbitrage"] = {k_: int(sum(a[k_] for a in arb)) for k_ in keys}
    out["arbitrage"]["days"] = len(arb)
    out["arbitrage"]["days_with_robust_calendar_violation"] = int(sum(a["calendar_violations_robust"] > 0 for a in arb))
    return out


def representative_days(xs: list[dict]) -> dict:
    """Days chosen by rule (not by eye): front-expiry (2-9 days) ATM IV at its 10th, 50th
    and 90th percentile among analysed days, and the surface day = the day with the most
    expiries carrying an ATM IV (ties: closest to the median front ATM)."""
    front: dict[str, float] = {}
    n_atm: dict[str, int] = {}
    for r in xs:
        a = r.get("atm")
        if a is None or not np.isfinite(a):
            continue
        n_atm[r["trade_date"]] = n_atm.get(r["trade_date"], 0) + 1
        if 1.5 <= r["T_days"] <= 9.5 and r["trade_date"] not in front:   # rows ascend in expiry
            front[r["trade_date"]] = a
    days = sorted(front, key=lambda d: front[d])
    out = {}
    for label, q in (("low_vol_p10", 0.10), ("median_vol_p50", 0.50), ("high_vol_p90", 0.90)):
        out[label] = days[min(len(days) - 1, int(round(q * (len(days) - 1))))]
    med = front[out["median_vol_p50"]]
    out["surface"] = max(n_atm, key=lambda d: (n_atm[d], -abs(front.get(d, 9.0) - med)))
    return out


def run(workers: int = 8, sensitivity_every: int = 10) -> dict:
    started = time.perf_counter()
    payload: dict = {"definitions": {
        "holdout_start": HOLDOUT_START.isoformat(), "window_ist": "14:30-14:59 bar labels",
        "liquid_minutes": LIQUID_MINUTES, "atm_k_max": ATM_K_MAX, "z_fit_max": Z_FIT_MAX,
        "dte_buckets_days": dict(zip(DTE_LABELS, [[DTE_EDGES[i], DTE_EDGES[i + 1]] for i in range(len(DTE_LABELS))])),
        "k_buckets": K_LABELS, "width_thresholds_vol": THRESHOLDS,
        "status_codes": FINAL_STATUS, "methods": METHOD_NAMES}}
    manifests = {s: json.loads((DERIVED / s / "_manifest.json").read_text()) for s in SOURCES}
    payload["manifests"] = manifests
    per_source = {}
    for s in SOURCES:
        jobs = [(s, str(p), False) for p in list_partitions(DERIVED / s)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            days = list(pool.map(analyse_day, jobs, chunksize=4))
        per_source[s] = days
        payload[s] = summarise_source(s, days)
        reps = representative_days(payload[s]["daily_metrics"])
        payload[s]["representative_days"] = reps
        payload[s]["representative_points"] = {}
        for label, day in reps.items():
            t = pq.read_table(DERIVED / s / f"trade_date={day}" / "part-00000.parquet", columns=COLUMNS)
            payload[s]["representative_points"][day] = cross_sections(t, date.fromisoformat(day), True)[1]
        payload[s]["surface"] = surface_grid(payload[s]["representative_points"][reps["surface"]])
        print(f"  analysed {s}: {len(days)} days ({time.perf_counter() - started:.0f} s)", flush=True)
    payload["sensitivity"] = {s: sensitivity(s, sensitivity_every, workers) for s in SOURCES}
    payload["rahul"]["vendor_conventions"] = vendor_conventions(workers=workers)
    print(f"  sensitivity done ({time.perf_counter() - started:.0f} s)", flush=True)
    payload["runtime_seconds"] = round(time.perf_counter() - started, 1)
    import resource
    payload["peak_rss_mb_parent"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sensitivity-every", type=int, default=10)
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args(argv)
    payload = run(args.workers, args.sensitivity_every)
    args.out.write_text(json.dumps(_clean(payload), default=_json_default, allow_nan=False) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, {payload['runtime_seconds']} s)")
    return 0


def _clean(o):
    """NaN/inf -> None recursively (strict JSON)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (date,)):
        return o.isoformat()
    raise TypeError(type(o))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
