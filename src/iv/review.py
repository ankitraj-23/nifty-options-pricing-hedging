"""Methodological, statistical and numerical review of Phase 4 (pre-commit audit).

Run::

    PYTHONPATH=src python -m iv.review          # -> reports/iv_review.json  (~2-3 min)

Reads the stored IV partitions (``data/derived/iv``) and, for a sample of days,
re-runs the partition computation in memory with alternative settings.  Unless
a section says otherwise, only **pre-holdout** trade dates (< ``HOLDOUT_START``)
are used.  Sections:

``holdout``       what touched post-boundary data, and how (process audit + checks)
``delta``         forward vs spot delta conventions: Phase-3 BSM delta, finite
                  differences, synthetic and historical observations
``carry``         implied carry / BSM-equivalent dividend yield by source, period,
                  maturity, time of day, dispersion, liquidity, pair count; spot
                  lead/lag; alternative forward estimators; annualisation sensitivity
``term``          term-structure slope under contemporaneous and lagged (realised
                  and implied) regime classifications with expanding-window thresholds
``drift``         intraday ATM IV change open vs close windows: calendar vs
                  trading-time clock, fixed strike vs moving ATM, subsets
``butterfly``     price convexity at progressively stricter filters, rounding
                  tolerance; calendar-violation details; surfaces on several days
``identify``      tick grid on every partition; width conventions; threshold
                  sensitivity of retention and skew; who loses the forward
``vendor``        implied vendor time-offset tests by maturity and time of day;
                  vendor values above 200%
``skew``          25-delta RR robustness: days per bucket, block length, snapshot
                  synchronisation, reliability thresholds, forward variants
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import ndtr

from data.canonical_store import list_partitions, partition_trade_date
from pricing.black_scholes import price as bsm_price
from pricing.conventions import NIFTY_TICK
from pricing.greeks import delta as bsm_delta

from .analysis import (COLUMNS, DERIVED, FWDS, HOLDOUT_START, POOR, REL, WINDOW_IST, _clean, _json_default,
                       _q, _variant, block_bootstrap_ci, cross_sections, surface_grid)
from .build import FINAL_STATUS, PROCESSED, READ_COLUMNS, process_table
from .delta import spot_delta, spot_delta_additive_basis
from .forwards import group_key, match_pairs

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "reports/iv_review.json"
HOLIDAYS = REPO_ROOT / "data/reference/nse_fo_trading_holidays.csv"
SOURCES = ("senthil", "rahul")
SESSION_MIN = 375                      # 09:15 -> 15:30
EXPIRY_MIN = 15 * 60 + 30
OPEN_WIN = (9 * 60 + 30, 9 * 60 + 59)
CLOSE_WIN = (15 * 60, 15 * 60 + 29)
CARRY_EDGES = (0.0, 1.5, 4.5, 9.5, 20.5, 45.5, np.inf)
CARRY_LABELS = ("0-1", "2-4", "5-9", "10-20", "21-45", ">45")
MIN_PER_WINDOW = 10
BURN_IN_DAYS = 40


def _np(t: pa.Table, name: str) -> np.ndarray:
    return t.column(name).combine_chunks().to_numpy(zero_copy_only=False)


def _bucket(x, edges) -> np.ndarray:
    return np.digitize(np.asarray(x, float), edges[1:-1])


# ------------------------------------------------------------------ trading-time clock
def trading_days() -> set:
    with HOLIDAYS.open() as fh:
        hol = {date.fromisoformat(r["holiday_date"]) for r in csv.DictReader(fh)}
    out, d = set(), date(2023, 12, 1)
    while d <= date(2026, 12, 31):
        if d.weekday() < 5 and d not in hol:
            out.add(d)
        d += timedelta(days=1)
    return out


_TDAYS = None


def trading_minutes_to_expiry(day: date, expiry: date, minute_label: int) -> float:
    """Session minutes from the bar's availability (label + 1) to 15:30 IST on ``expiry``.

    Counts the rest of today's session, 375 minutes for every NSE trading day strictly
    between, and the expiry day's full session (zero overnight/weekend variance).
    """
    global _TDAYS
    if _TDAYS is None:
        _TDAYS = sorted(trading_days())
    today = max(0.0, min(EXPIRY_MIN - (minute_label + 1), SESSION_MIN))
    if expiry == day:
        return today
    between = sum(1 for d in _TDAYS if day < d < expiry)
    return today + SESSION_MIN * between + SESSION_MIN


# ------------------------------------------------------------------ delta checks
def delta_checks() -> dict:
    """Synthetic grid + finite differences: spot delta from the stored forward delta."""
    rng = np.random.default_rng(11)
    rows = []
    for S in (24000.0, 100.0):
        for T in (1 / 365, 7 / 365, 30 / 365, 0.5):
            for r, q in ((0.065, 0.012), (0.065, 0.10), (-0.01, 0.0), (0.05, -0.03)):
                for z in (-1.5, -0.5, 0.0, 0.7, 1.8):
                    sig = float(rng.uniform(0.08, 0.5))
                    for kind in ("CE", "PE"):
                        rows.append((S, T, r, q, z, sig, kind))
    S, T, r, q, z, sig, kind = (np.array(c) for c in zip(*rows))
    F = S * np.exp((r - q) * T)
    D = np.exp(-r * T)
    K = F * np.exp(z * sig * np.sqrt(T))
    call = kind == "CE"
    v = sig * np.sqrt(T)
    d1 = np.log(F / K) / v + 0.5 * v
    dfwd = np.where(call, ndtr(d1), ndtr(d1) - 1.0)
    sd = spot_delta(dfwd, F, S, D)
    phase3 = bsm_delta(S, K, T, r, q, sig, kind)
    # Finite differences.  (a) dV/dS with r, q (so the carry b = r - q), sigma, T, K fixed:
    # F = S e^{bT} moves proportionally with S, D fixed.  (b) dV/dF with D, sigma, T fixed.
    fd_s, fd_f = [], []
    for i in range(S.size):
        h = 1e-4 * S[i] * sig[i] * np.sqrt(T[i])
        up = bsm_price(S[i] + h, K[i], T[i], r[i], q[i], sig[i], kind[i])
        dn = bsm_price(S[i] - h, K[i], T[i], r[i], q[i], sig[i], kind[i])
        fd_s.append((up - dn) / (2 * h))
        hf = 1e-4 * F[i] * sig[i] * np.sqrt(T[i])
        rr = -np.log(D[i]) / T[i]
        upf = bsm_price(F[i] + hf, K[i], T[i], rr, rr, sig[i], kind[i])
        dnf = bsm_price(F[i] - hf, K[i], T[i], rr, rr, sig[i], kind[i])
        fd_f.append((upf - dnf) / (2 * hf))
    fd_s, fd_f = np.array(fd_s), np.array(fd_f)
    carry = np.log(F / S) / T
    return {
        "cases": int(S.size),
        "carry_range_pct": [float(carry.min() * 100), float(carry.max() * 100)],
        "discount_range": [float(D.min()), float(D.max())],
        "max_abs_spot_delta_minus_phase3_bsm_delta": float(np.max(np.abs(sd - phase3))),
        "max_abs_spot_delta_minus_fd_dV_dS": float(np.max(np.abs(sd - fd_s))),
        "max_abs_D_times_delta_fwd_minus_fd_dV_dF": float(np.max(np.abs(D * dfwd - fd_f))),
        "max_abs_delta_fwd_minus_fd_dV_dF": float(np.max(np.abs(dfwd - fd_f))),
        "max_abs_wrong_double_discount_error": float(np.max(np.abs(D * D * F / S * dfwd - phase3))),
        "max_abs_missing_discount_error": float(np.max(np.abs(F / S * dfwd - phase3))),
        "fd_note": "dV/dS: central difference in S with r, q (carry), sigma, T, K fixed, so F = S e^{(r-q)T} "
                   "moves proportionally and D is fixed; dV/dF: central difference in F with D, sigma, T, K fixed",
    }


def delta_historical(days_per_source: int = 4) -> dict:
    out = {}
    for s in SOURCES:
        parts = [p for p in list_partitions(DERIVED / s) if partition_trade_date(p) < HOLDOUT_START]
        sel = parts[:: max(1, len(parts) // days_per_source)][:days_per_source]
        diffs, fd, add, n = [], [], [], 0
        for p in sel:
            t = pq.read_table(p / "part-00000.parquet", columns=COLUMNS)
            ok = _np(t, "status") == REL
            t = t.filter(pa.array(ok))
            rng = np.random.default_rng(1)
            idx = rng.choice(t.num_rows, min(3000, t.num_rows), replace=False)
            t = t.take(pa.array(idx))
            S, F, D, T = (_np(t, c) for c in ("spot", "forward", "discount", "T"))
            K, iv = _np(t, "strike"), _np(t, "iv")
            kind = _np(t, "option_type")
            dfwd = _np(t, "delta_fwd").astype(float)
            r = -np.log(D) / T
            q = r - np.log(F / S) / T
            sd = spot_delta(dfwd, F, S, D)
            ph3 = bsm_delta(S, K, T, r, q, iv, kind)
            diffs.extend(np.abs(sd - ph3).tolist())
            h = 1e-4 * S * iv * np.sqrt(T)
            fd.extend(np.abs(sd - (bsm_price(S + h, K, T, r, q, iv, kind)
                                   - bsm_price(S - h, K, T, r, q, iv, kind)) / (2 * h)).tolist())
            add.extend(np.abs(sd - spot_delta_additive_basis(dfwd, D)).tolist())
            n += t.num_rows
        out[s] = {"rows": n, "days": [partition_trade_date(p).isoformat() for p in sel],
                  "abs_spot_delta_minus_phase3": _q(diffs, (50, 99, 100)),
                  "abs_spot_delta_minus_fd": _q(fd, (50, 99, 100)),
                  "abs_proportional_minus_additive_basis_delta": _q(add, (50, 99, 100)),
                  "note": "delta_fwd is stored as float32, so agreement is limited to ~1e-7"}
    return out


# ------------------------------------------------------------------ per-day worker
def _review_day(args) -> dict:
    source, path = args
    p = Path(path)
    day = partition_trade_date(p)
    t = pq.read_table(p / "part-00000.parquet", columns=COLUMNS)
    st = _np(t, "status")
    ts = _np(t, "timestamp_utc").astype("datetime64[m]").astype(np.int64)
    minute = (ts + 330) % 1440
    ex = _np(t, "expiry_date").astype("datetime64[D]").astype(np.int64)
    T = _np(t, "T")
    K = _np(t, "strike")
    S = _np(t, "spot")
    is_call = _np(t, "option_type") == "CE"
    k = _np(t, "log_moneyness")
    iv = _np(t, "iv")
    vol = _np(t, "volume").astype(float)
    close = _np(t, "close")
    width = (_np(t, "iv_hi_halftick") - _np(t, "iv_lo_halftick")).astype(float)
    res: dict = {"source": source, "trade_date": day.isoformat()}

    # spot path: one value per minute
    u_ts, first = np.unique(ts, return_index=True)
    spot_m = S[first]
    res["day"] = {"open_spot": float(spot_m[0]), "close_spot": float(spot_m[-1]),
                  "intraday_rv": float(np.sqrt(np.sum(np.diff(np.log(spot_m)) ** 2) * 252))
                  if spot_m.size > 10 else None}

    # ---- carry, one row per (minute, expiry) group from rows whose strike was not excluded
    fall = _np(t, "forward_all")
    gkey = group_key(ts, ex)
    incl = ~_np(t, "target_strike_excluded") & np.isfinite(fall) & (T > 0)
    _, fi = np.unique(gkey[incl], return_index=True)
    gi = np.flatnonzero(incl)[fi]
    keys_all, inv = np.unique(gkey, return_inverse=True)
    vol_by_group = np.bincount(inv, weights=vol)
    pos = np.searchsorted(keys_all, gkey[gi])
    spot_at = dict(zip(u_ts.tolist(), spot_m.tolist()))
    lead = np.array([spot_at.get(x + 1, np.nan) for x in ts[gi]])
    lag = np.array([spot_at.get(x - 1, np.nan) for x in ts[gi]])
    res["carry"] = {
        "T_days": (T[gi] * 365).tolist(), "minute": minute[gi].tolist(),
        "spread": _np(t, "forward_spread")[gi].astype(float).tolist(),
        "n_pairs": _np(t, "forward_n_pairs")[gi].astype(int).tolist(),
        "group_volume": vol_by_group[pos].tolist(),
        "premium": np.log(fall[gi] / S[gi]).tolist(),
        "premium_spot_lead": np.log(fall[gi] / lead).tolist(),
        "premium_spot_lag": np.log(fall[gi] / lag).tolist(),
        "rate": _np(t, "rate")[gi].tolist(),
    }

    # ---- intraday drift: front expiry (T >= 0.5 d) and the expiring contract
    rel = st == REL
    otm = np.where(is_call, k >= 0, k < 0)
    drift = {}
    for label, cond in (("front", T * 365 >= 0.5), ("expiry_day", T * 365 < 0.5)):
        c = rel & otm & cond
        if not c.any():
            continue
        e = ex[c].min()
        m = c & (ex == e)
        order = np.lexsort((k[m], ts[m]))
        tsm, km, ivm = ts[m][order], k[m][order], iv[m][order]
        cut = np.flatnonzero(np.r_[True, tsm[1:] != tsm[:-1], True])
        mins, atms = [], []
        for a, b in zip(cut[:-1], cut[1:]):
            kk, vv = km[a:b], ivm[a:b]
            lo, hi = np.flatnonzero(kk < 0), np.flatnonzero(kk >= 0)
            if lo.size and hi.size and -kk[lo[-1]] <= 0.01 and kk[hi[0]] <= 0.01:
                i, j = lo[-1], hi[0]
                atms.append(vv[i] + (vv[j] - vv[i]) * (-kk[i]) / (kk[j] - kk[i]))
                mins.append(int((tsm[a] + 330) % 1440))
        mins, atms = np.array(mins), np.array(atms)
        exp_date = date(1970, 1, 1) + timedelta(days=int(e))
        w = {}
        for wn, (a, b) in (("open", OPEN_WIN), ("close", CLOSE_WIN)):
            sel = (mins >= a) & (mins <= b)
            if sel.sum() < MIN_PER_WINDOW:
                break
            mid = int(np.median(mins[sel]))
            T_cal = ((exp_date - day).days * 1440 + EXPIRY_MIN - (mid + 1)) / 1440 / 365
            T_tr = trading_minutes_to_expiry(day, exp_date, mid) / (SESSION_MIN * 252)
            w[wn] = {"atm": float(np.mean(atms[sel])), "minute": mid, "T_cal": T_cal, "T_tr": T_tr,
                     "n": int(sel.sum())}
        if len(w) == 2:
            # fixed contract: strike nearest the open-window forward, mean of call & put IV
            fwd_open = np.nanmedian(_np(t, "forward_all")[(ex == e) & (minute >= OPEN_WIN[0])
                                                           & (minute <= OPEN_WIN[1])])
            strikes = np.unique(K[(ex == e)])
            kstar = strikes[np.argmin(np.abs(strikes - fwd_open))] if np.isfinite(fwd_open) else np.nan
            fixed = {}
            for wn, (a, b) in (("open", OPEN_WIN), ("close", CLOSE_WIN)):
                mm = rel & (ex == e) & (K == kstar) & (minute >= a) & (minute <= b)
                if (mm & is_call).sum() >= 3 and (mm & ~is_call).sum() >= 3:
                    fixed[wn] = 0.5 * (np.median(iv[mm & is_call]) + np.median(iv[mm & ~is_call]))
            w["fixed_open"] = fixed.get("open")
            w["fixed_close"] = fixed.get("close")
            w["expiry"] = exp_date.isoformat()
            w["T_days_open"] = w["open"]["T_cal"] * 365
            drift[label] = w
    res["drift"] = drift
    res["is_expiry_day"] = bool((T * 365 < 0.5).any())

    # ---- butterflies and monotonicity at the snapshot minute (OTM legs, per expiry)
    win = (minute >= WINDOW_IST[0]) & (minute <= WINDOW_IST[1])
    trip = {k_: [] for k_ in ("conv", "tol_round", "min_vol", "min_price", "all_rel", "near",
                              "dS", "span", "T_days")}
    cal = []
    if (win & rel).any():
        uu, cc = np.unique(ts[win & rel], return_counts=True)
        snap = uu[np.argmax(cc)]
        dS = abs(spot_at.get(int(snap), np.nan) - spot_at.get(int(snap) - 1, np.nan))
        have = (ts == snap) & np.isfinite(fall) & ~np.isin(
            st, [FINAL_STATUS["zero_maturity"], FINAL_STATUS["missing_rate"], FINAL_STATUS["no_forward"]])
        disc = _np(t, "discount")
        for e in np.unique(ex[have]):
            m = have & (ex == e)
            F = float(np.median(fall[m]))
            D = float(np.median(disc[m]))
            otm_leg = np.where(is_call[m], K[m] >= F, K[m] < F)
            idx = np.flatnonzero(m)[otm_leg]
            o = idx[np.argsort(K[idx])]
            ks = K[o]
            cs = np.where(is_call[o], close[o], close[o] + D * (F - K[o]))
            if ks.size < 3:
                continue
            h1, h2 = ks[1:-1] - ks[:-2], ks[2:] - ks[1:-1]
            s1 = np.diff(cs) / np.diff(ks)
            span = 0.5 * (h1 + h2)
            conv = (s1[1:] - s1[:-1]) * span
            coef = np.abs(span / h1) + np.abs(span * (1 / h1 + 1 / h2)) + np.abs(span / h2)
            trip["conv"].extend(conv.tolist())
            trip["tol_round"].extend((NIFTY_TICK / 2 * coef).tolist())
            v3 = np.c_[vol[o][:-2], vol[o][1:-1], vol[o][2:]]
            p3 = np.c_[close[o][:-2], close[o][1:-1], close[o][2:]]
            r3 = np.c_[st[o][:-2], st[o][1:-1], st[o][2:]] == REL
            n3 = np.abs(np.log(np.c_[ks[:-2], ks[1:-1], ks[2:]] / F)) <= 0.02
            trip["min_vol"].extend(v3.min(axis=1).tolist())
            trip["min_price"].extend(p3.min(axis=1).tolist())
            trip["all_rel"].extend(r3.all(axis=1).tolist())
            trip["near"].extend(n3.all(axis=1).tolist())
            trip["dS"].extend([float(dS)] * conv.size)
            trip["span"].extend(span.tolist())
            trip["T_days"].extend([float(np.median(T[m]) * 365)] * conv.size)
        # calendar details (reliable OTM, same minute, adjacent expiries, total variance at common k)
        rm = (ts == snap) & rel & otm
        slices = []
        for e in np.unique(ex[rm]):
            mm = rm & (ex == e)
            if mm.sum() >= 2:
                o = np.argsort(k[mm])
                slices.append((float(np.median(T[mm])), k[mm][o], iv[mm][o],
                               _np(t, "iv_lo_halftick")[mm][o].astype(float),
                               _np(t, "iv_hi_halftick")[mm][o].astype(float)))
        slices.sort(key=lambda x: x[0])
        for (t1, k1, v1, l1, u1), (t2, k2, v2, l2, u2) in zip(slices[:-1], slices[1:]):
            g = (k2 >= k1[0]) & (k2 <= k1[-1])
            if not g.any():
                continue
            w1 = np.interp(k2[g], k1, v1 ** 2 * t1)
            w1lo = np.interp(k2[g], k1, l1 ** 2 * t1)
            w2, w2hi = v2[g] ** 2 * t2, u2[g] ** 2 * t2
            bad = w2 < w1
            for j in np.flatnonzero(bad):
                cal.append({"T1_days": t1 * 365, "T2_days": t2 * 365, "k": float(k2[g][j]),
                            "expiry_day_slice": bool(t1 * 365 < 0.5),
                            "iv_T1_interp": float(np.sqrt(w1[j] / t1)), "iv_T2": float(v2[g][j]),
                            "w_shortfall": float(w1[j] - w2[j]), "robust": bool(w2hi[j] < w1lo[j])})
    res["butterfly"] = trip
    res["calendar"] = cal

    # ---- cross-sections under alternative reliability rules + single-minute snapshot
    xs = {"base": cross_sections(t, day)[0]}
    fwd_ok = _np(t, "iv_fwd_uncertainty").astype(float) <= 0.01
    solved = ((st == REL) | (st == POOR) | (st == FWDS)) & fwd_ok
    xs["w0.5"] = cross_sections(t, day, usable=solved & (width <= 0.005))[0]
    xs["w2"] = cross_sections(t, day, usable=solved & (width <= 0.02))[0]
    if (win & rel).any():
        xs["snapshot"] = cross_sections(t.filter(pa.array(ts == snap)), day)[0]
    res["xs"] = {name: [{f: r.get(f) for f in ("trade_date", "expiry", "T_days", "atm", "rr25",
                                                 "rr_z1", "bf25", "liq_rr25")} for r in rows]
                 for name, rows in xs.items()}
    res["counts_by_rule"] = {"base": int(rel.sum()), "w0.5": int((solved & (width <= 0.005)).sum()),
                             "w2": int((solved & (width <= 0.02)).sum())}

    # ---- forward-induced IV uncertainty of reliable rows: dIV = D |delta_fwd| dF / vega
    vega = _np(t, "vega").astype(float)
    dfwd = _np(t, "delta_fwd").astype(float)
    disc_all = _np(t, "discount")
    sens = 100 * disc_all * np.abs(dfwd) / vega                  # vol points per 1 index point of F
    half_spread = 0.5 * _np(t, "forward_spread").astype(float) * _np(t, "forward")
    itm = np.where(is_call, k < 0, k >= 0)
    dbk = np.digitize(T * 365, (0.5, 1.5, 4.5, 9.5, 30.5))
    rng = np.random.default_rng(int(day.strftime("%Y%m%d")))
    fs = {}
    for side, msk in (("otm", rel & ~itm), ("itm", rel & itm)):
        for b in range(6):
            ii = np.flatnonzero(msk & (dbk == b))
            if ii.size:
                ii = rng.choice(ii, min(300, ii.size), replace=False)
                fs[f"{side}_{b}"] = np.c_[sens[ii], sens[ii] * half_spread[ii], width[ii] * 100].tolist()
    res["forward_sensitivity"] = fs

    # ---- who has no forward
    lks = np.log(K / S)
    kb = np.digitize(lks, (-0.05, -0.02, -0.005, 0.005, 0.02, 0.05))
    db = np.digitize(T * 365, (0.5, 1.5, 4.5, 9.5, 30.5, 90.5))
    nf = st == FINAL_STATUS["no_forward"]
    allc = np.zeros((7, 7), np.int64)
    nfc = np.zeros((7, 7), np.int64)
    np.add.at(allc, (kb, db), 1)
    np.add.at(nfc, (kb[nf], db[nf]), 1)
    res["no_forward"] = {"all": allc.tolist(), "nf": nfc.tolist(), "rows": int(st.size),
                         "nf_rows": int(nf.sum())}

    # ---- vendor implied time offsets (Rahul), near-ATM reliable rows
    if source == "rahul":
        vend = _np(t, "vendor_iv_raw").astype(float)
        ok = rel & np.isfinite(vend) & (vend > 0) & (np.abs(k) <= 0.005)
        ratio = (iv[ok] * 100 / vend[ok]) ** 2
        off_h = (ratio - 1) * T[ok] * 365 * 24
        dbo = _bucket(T[ok] * 365, (0, 0.5, 1.5, 4.5, 9.5, np.inf))
        res["vendor"] = {
            "offset_hours_by_dte": [float(np.median(off_h[dbo == b])) if (dbo == b).sum() >= 20 else None
                                    for b in range(5)],
            "ratio_by_dte": [float(np.median(ratio[dbo == b])) if (dbo == b).sum() >= 20 else None
                             for b in range(5)],
            "n_by_dte": [int((dbo == b).sum()) for b in range(5)],
            "expiry_day_offset_by_hour": {str(h): float(np.median(off_h[(dbo == 0) & (minute[ok] // 60 == h)]))
                                          for h in range(9, 16)
                                          if ((dbo == 0) & (minute[ok] // 60 == h)).sum() >= 20},
        }
        big = np.isfinite(vend) & (vend > 200) & (st == REL)
        if big.any():
            F, D = _np(t, "forward")[big], _np(t, "discount")[big]
            r = -np.log(D) / T[big]
            model = bsm_price(F, K[big], T[big], r, r, vend[big] / 100, np.where(is_call[big], "CE", "PE"))
            res["vendor"]["gt200"] = [{"close": float(c_), "model_price_at_vendor_iv": float(m_),
                                       "upper_bound": float(u_), "iv_pct": float(i_ * 100), "vendor_pct": float(v_)}
                                      for c_, m_, u_, i_, v_ in zip(close[big], model, D * np.where(is_call[big], F, K[big]),
                                                                     iv[big], vend[big])]
    return res


# ------------------------------------------------------------------ sample-day recomputations
def _sample_day(path: str) -> dict:
    """Alternative forward estimators (carry) and forward/config variants (skew sign)."""
    p = Path(path)
    day = partition_trade_date(p)
    canon = pq.read_table(p / "part-00000.parquet", columns=READ_COLUMNS)
    out: dict = {"trade_date": day.isoformat(), "rr25": {}, "carry": {}}
    tables = {}
    for name in ("base", "in_sample_forward", "n_pairs_3", "n_pairs_9", "bis_policy_proxy"):
        curve, cfg = _variant(name)
        tables[name], _ = process_table(canon, day, curve, cfg)
        out["rr25"][name] = [(r["expiry"], r["T_days"], r.get("rr25"), r.get("rr_z1"))
                             for r in cross_sections(tables[name], day)[0]]
    # alternative estimators on the base table's candidate rows (same minute pairs)
    t = tables["base"]
    st = _np(t, "status")
    live = ~np.isin(st, [FINAL_STATUS["zero_maturity"], FINAL_STATUS["missing_rate"]])
    t = t.filter(pa.array(live))
    ts = _np(t, "timestamp_utc").astype("datetime64[m]").astype(np.int64)
    ex = _np(t, "expiry_date").astype("datetime64[D]").astype(np.int64)
    pr = match_pairs(ts, ex, _np(t, "strike"), _np(t, "option_type") == "CE", _np(t, "close"), _np(t, "spot"))
    key_rows = group_key(ts, ex)
    o = np.argsort(key_rows, kind="stable")
    pos = o[np.searchsorted(key_rows[o], group_key(pr["ts"], pr["expiry"]))]
    D, T = _np(t, "discount")[pos], _np(t, "T")[pos]
    fk = pr["strike"] + (pr["call"] - pr["put"]) / D
    dist = np.abs(np.log(pr["strike"] / pr["spot"]))
    gk = group_key(pr["ts"], pr["expiry"])
    order = np.lexsort((pr["strike"], dist, gk))
    gk_o, fk_o, d_o = gk[order], fk[order], dist[order]
    cut = np.flatnonzero(np.r_[True, gk_o[1:] != gk_o[:-1], True])
    est = {"nearest_1": [], "median_3": [], "median_5": [], "median_9": [], "median_within_2pct": [],
           "mean_5": []}
    meta = []
    for a, b in zip(cut[:-1], cut[1:]):
        f_, dd = fk_o[a:b], d_o[a:b]
        est["nearest_1"].append(f_[0])
        est["median_3"].append(np.median(f_[:3]))
        est["median_5"].append(np.median(f_[:5]))
        est["median_9"].append(np.median(f_[:9]))
        w = f_[dd <= 0.02]
        est["median_within_2pct"].append(np.median(w) if w.size else np.nan)
        est["mean_5"].append(np.mean(f_[:5]))
        i0 = order[a]
        meta.append((T[i0], pr["spot"][i0], -np.log(D[i0]) / T[i0], b - a))
    meta = np.array(meta)
    for name, vals in est.items():
        vals = np.array(vals)
        ok = meta[:, 3] >= 2
        q = meta[:, 2] - np.log(vals / meta[:, 1]) / meta[:, 0]
        excess_bp = (np.log(vals / meta[:, 1]) - meta[:, 2] * meta[:, 0]) * 1e4
        out["carry"][name] = {"T_days": (meta[ok, 0] * 365).tolist(), "q": q[ok].tolist(),
                              "excess_bp": excess_bp[ok].tolist()}
    return out


# ------------------------------------------------------------------ summaries
def _boot(x, block=5):
    return block_bootstrap_ci(np.asarray(x, float), block=block)


def expanding_tercile(values: dict[str, float], days: list[str], burn_in: int = BURN_IN_DAYS) -> dict:
    """Label each day low/mid/high by the terciles of the values of *earlier* days only."""
    labels, hist = {}, []
    for d in days:
        v = values.get(d)
        if v is None or not np.isfinite(v):
            continue
        if len(hist) >= burn_in:
            lo, hi = np.percentile(hist, [100 / 3, 200 / 3])
            labels[d] = "low" if v <= lo else ("high" if v > hi else "mid")
        hist.append(v)
    return labels


def regime_compare(slopes: dict[str, float], labels: dict[str, str], block: int = 5, reps: int = 2000,
                   seed: int = 7) -> dict:
    days = sorted(d for d in slopes if d in labels and np.isfinite(slopes[d]))
    y = np.array([slopes[d] for d in days])
    lab = np.array([labels[d] for d in days])
    out = {g: {"n_days": int((lab == g).sum()), "mean": float(y[lab == g].mean()) if (lab == g).any() else None,
               "median": float(np.median(y[lab == g])) if (lab == g).any() else None,
               "share_upward": float(np.mean(y[lab == g] > 0)) if (lab == g).any() else None}
           for g in ("low", "mid", "high")}
    n = y.size
    if n >= 3 * block and (lab == "low").any() and (lab == "high").any():
        rng = np.random.default_rng(seed)
        diffs = []
        for _ in range(reps):
            st = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
            idx = (st[:, None] + np.arange(block)).ravel()[:n]
            yy, ll = y[idx], lab[idx]
            if (ll == "high").any() and (ll == "low").any():
                diffs.append(yy[ll == "high"].mean() - yy[ll == "low"].mean())
        out["high_minus_low"] = {"mean": float(y[lab == "high"].mean() - y[lab == "low"].mean()),
                                 "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                                 "block_days": block, "reps": reps}
    return out


def constant_maturity_atm(rows: list[dict], target_days: float) -> float:
    """ATM IV at a fixed maturity by linear interpolation of total variance between bracketing expiries."""
    pts = sorted((r["T_days"], r["atm"]) for r in rows if r.get("atm") is not None and np.isfinite(r["atm"])
                 and r["T_days"] >= 0.5)
    for (t1, a1), (t2, a2) in zip(pts[:-1], pts[1:]):
        if t1 <= target_days <= t2:
            w = a1 ** 2 * t1 + (a2 ** 2 * t2 - a1 ** 2 * t1) * (target_days - t1) / (t2 - t1)
            return float(np.sqrt(w / target_days)) if w > 0 else np.nan
    return np.nan


def term_review(daily_metrics: list[dict], day_info: dict[str, dict]) -> dict:
    by_day: dict[str, list] = {}
    for r in daily_metrics:
        by_day.setdefault(r["trade_date"], []).append(r)
    days = sorted(set(by_day) | set(day_info))
    # slopes
    slope = {"next_minus_front": {}, "next_minus_front_front_ge2d": {}, "cm_14d_minus_7d": {},
             "cm_30d_minus_7d": {}}
    front_atm = {}
    for d, rows in by_day.items():
        v = sorted((r["T_days"], r["atm"]) for r in rows if r.get("atm") is not None and np.isfinite(r["atm"])
                   and r["T_days"] >= 0.5)
        if len(v) >= 2:
            slope["next_minus_front"][d] = (v[1][1] - v[0][1]) * 100
            front_atm[d] = v[0][1] * 100
        v2 = [x for x in v if x[0] >= 1.5]
        if len(v2) >= 2:
            slope["next_minus_front_front_ge2d"][d] = (v2[1][1] - v2[0][1]) * 100
        a7 = constant_maturity_atm(rows, 7.0)
        for tgt, name in ((14.0, "cm_14d_minus_7d"), (30.0, "cm_30d_minus_7d")):
            a = constant_maturity_atm(rows, tgt)
            if np.isfinite(a) and np.isfinite(a7):
                slope[name][d] = (a - a7) * 100
    # regime variables
    closes = [(d, day_info[d]["close_spot"]) for d in sorted(day_info)]
    ret = {closes[i][0]: np.log(closes[i][1] / closes[i - 1][1]) for i in range(1, len(closes))}
    order = [d for d, _ in closes]
    rv10, rv20 = {}, {}
    for i, d in enumerate(order):
        past = [ret[x] for x in order[max(1, i - 20):i] if x in ret]     # returns strictly before d
        if len(past) >= 10:
            rv10[d] = float(np.sqrt(252 * np.mean(np.square(past[-10:]))))
        if len(past) >= 20:
            rv20[d] = float(np.sqrt(252 * np.mean(np.square(past[-20:]))))
    prev_iv = {order[i]: front_atm[order[i - 1]] for i in range(1, len(order)) if order[i - 1] in front_atm}
    classes = {
        "contemporaneous_front_atm_full_sample": None,
        "lagged_rv10_expanding": expanding_tercile(rv10, order),
        "lagged_rv20_expanding": expanding_tercile(rv20, order),
        "previous_day_front_atm_expanding": expanding_tercile(prev_iv, order),
    }
    vals = np.array(list(front_atm.values()))
    if vals.size >= 9:
        lo, hi = np.percentile(vals, [100 / 3, 200 / 3])
        classes["contemporaneous_front_atm_full_sample"] = {
            d: ("low" if v <= lo else ("high" if v > hi else "mid")) for d, v in front_atm.items()}
    out = {"slope_definitions": {k_: len(v) for k_, v in slope.items()}, "results": {}}
    for cname, labels in classes.items():
        if not labels:
            continue
        out["results"][cname] = {sname: regime_compare(s, labels) for sname, s in slope.items() if len(s) >= 30}
    out["overall"] = {sname: _boot(list(s.values())) for sname, s in slope.items() if s}
    out["agreement_lagged_rv10_vs_contemporaneous"] = (
        float(np.mean([classes["lagged_rv10_expanding"][d] == classes["contemporaneous_front_atm_full_sample"][d]
                       for d in classes["lagged_rv10_expanding"]
                       if d in (classes["contemporaneous_front_atm_full_sample"] or {})]))
        if classes["contemporaneous_front_atm_full_sample"] else None)
    return out, rv10


def drift_review(days: list[dict], rv10_labels: dict[str, str]) -> dict:
    out = {}
    for label in ("front", "expiry_day"):
        rows = [(d["trade_date"], d["is_expiry_day"], d["drift"][label]) for d in days if label in d["drift"]]
        if not rows:
            continue

        def summ(sel_rows):
            if not sel_rows:
                return {"n_days": 0}
            o = np.array([w["open"]["atm"] for _, _, w in sel_rows])
            c = np.array([w["close"]["atm"] for _, _, w in sel_rows])
            pct = (c / o - 1) * 100
            # trading-time IV: sigma_tr = sigma_cal sqrt(T_cal / T_tr); prices unchanged
            to = np.array([np.sqrt(w["open"]["T_cal"] / w["open"]["T_tr"]) if w["open"]["T_tr"] > 0 else np.nan
                           for _, _, w in sel_rows])
            tc = np.array([np.sqrt(w["close"]["T_cal"] / w["close"]["T_tr"]) if w["close"]["T_tr"] > 0 else np.nan
                           for _, _, w in sel_rows])
            pct_tr = (c * tc / (o * to) - 1) * 100
            pred = (to / tc - 1) * 100            # calendar change if trading-time IV were constant
            fo = np.array([w["fixed_open"] if w["fixed_open"] is not None else np.nan for _, _, w in sel_rows])
            fc = np.array([w["fixed_close"] if w["fixed_close"] is not None else np.nan for _, _, w in sel_rows])
            fpct = (fc / fo - 1) * 100
            res = {"n_days": len(sel_rows),
                   "calendar_pct": _boot(pct) | {"share_decline": float(np.mean(pct < 0))},
                   "calendar_abs_volpts": _boot((c - o) * 100),
                   "trading_time_pct": _boot(pct_tr) | {"share_decline": float(np.nanmean(pct_tr < 0))},
                   "predicted_by_clock_pct": _boot(pred),
                   "fixed_strike_pct": _boot(fpct) | {"n": int(np.isfinite(fpct).sum())},
                   "pct_quantiles": _q(pct, (5, 25, 50, 75, 95))}
            if np.isfinite(pred).sum() > 10 and np.nanstd(pred) > 1e-6:
                okp = np.isfinite(pred) & np.isfinite(pct)
                res["slope_observed_on_predicted"] = float(np.polyfit(pred[okp], pct[okp], 1)[0])
                res["corr_observed_predicted"] = float(np.corrcoef(pred[okp], pct[okp])[0, 1])
            return res

        o = {"all": summ(rows)}
        if label == "front":
            o["expiry_days"] = summ([r for r in rows if r[1]])
            o["non_expiry_days"] = summ([r for r in rows if not r[1]])
            for name, lo, hi in (("front_1d", 0.5, 1.5), ("front_2_4d", 1.5, 4.5), ("front_5_9d", 4.5, 9.5),
                                 ("front_ge10d", 9.5, 1e9)):
                o[name] = summ([r for r in rows if lo <= r[2]["T_days_open"] < hi])
            for reg in ("low", "high"):
                o[f"lagged_rv10_{reg}"] = summ([r for r in rows if rv10_labels.get(r[0]) == reg])
            o["window_definition"] = {"open_ist": "09:30-09:59", "close_ist": "15:00-15:29",
                                      "min_minutes_with_atm_per_window": MIN_PER_WINDOW}
        out[label] = o
    out["clock_definition"] = ("trading-time T = (rest of today's session + 375 min x NSE trading days strictly "
                               "between + 375 min on the expiry day, to 15:30) / (375 x 252); zero overnight and "
                               "weekend variance; prices, D and F unchanged (sigma_tr = sigma_cal sqrt(T_cal/T_tr))")
    return out


def butterfly_review(days: list[dict]) -> dict:
    cols = {k_: np.concatenate([np.array(d["butterfly"][k_], dtype=float) for d in days])
            for k_ in ("conv", "tol_round", "min_vol", "min_price", "all_rel", "near", "dS", "span")}
    n = cols["conv"].size
    vol_thr = float(np.median(cols["min_vol"][cols["all_rel"] > 0])) if n else 0
    ds_thr = float(np.nanmedian(cols["dS"])) if n else 0
    filters = [("original_eligible", np.ones(n, bool)),
               ("all_legs_reliable", cols["all_rel"] > 0)]
    filters.append(("plus_min_leg_volume_ge_median", filters[-1][1] & (cols["min_vol"] >= vol_thr)))
    filters.append(("plus_near_atm_abs_k_le_2pct", filters[-1][1] & (cols["near"] > 0)))
    filters.append(("plus_all_prices_ge_5", filters[-1][1] & (cols["min_price"] >= 5)))
    filters.append(("plus_calm_minute_abs_dS_le_median", filters[-1][1] & (cols["dS"] <= ds_thr)))
    out = {"triples": n, "liquidity_threshold_min_leg_volume": vol_thr, "calm_minute_threshold_points": ds_thr,
           "filters": {}}
    for name, m in filters:
        c, tol = cols["conv"][m], cols["tol_round"][m]
        out["filters"][name] = {
            "retained": int(m.sum()), "retention": float(m.mean()) if n else None,
            "violation_raw_share": float(np.mean(c < 0)) if c.size else None,
            "violation_beyond_rounding_share": float(np.mean(c < -tol)) if c.size else None,
            "violation_beyond_2x_rounding_share": float(np.mean(c < -2 * tol)) if c.size else None,
            "violation_gt_1pt_share": float(np.mean(c < -1.0)) if c.size else None}
    # does price level explain it? violation share beyond rounding by min price bucket (original sample)
    pb = np.digitize(cols["min_price"], (2, 5, 20, 100))
    out["beyond_rounding_by_min_price"] = {lab: {"n": int((pb == i).sum()),
                                                 "share": float(np.mean(cols["conv"][pb == i] < -cols["tol_round"][pb == i]))
                                                 if (pb == i).any() else None}
                                           for i, lab in enumerate(("<2", "2-5", "5-20", "20-100", ">=100"))}
    db = np.digitize(cols["dS"], np.nanpercentile(cols["dS"], [25, 50, 75])) if n else np.zeros(0)
    rel = cols["all_rel"] > 0
    out["beyond_rounding_by_dS_quartile_reliable"] = [
        float(np.mean(cols["conv"][rel & (db == i)] < -cols["tol_round"][rel & (db == i)]))
        if (rel & (db == i)).any() else None for i in range(4)]
    cal = [dict(c, trade_date=d["trade_date"]) for d in days for c in d["calendar"]]
    ex_day = [c for c in cal if c["expiry_day_slice"]]
    out["calendar_points_note"] = "comparison counts are in iv.analysis (arbitrage.calendar_points)"
    out["calendar"] = {"violations": len(cal), "robust": int(sum(c["robust"] for c in cal)),
                       "involving_expiry_day_slice": len(ex_day),
                       "excluding_expiry_day_slice": len(cal) - len(ex_day),
                       "days_excluding_expiry_day_slice": sorted({c["trade_date"] for c in cal
                                                                  if not c["expiry_day_slice"]}),
                       "days": sorted({c["trade_date"] for c in cal}),
                       "iv_gap_volpts": _q([(c["iv_T1_interp"] - c["iv_T2"]) * 100 for c in cal], (50, 90, 100)),
                       "examples": sorted(cal, key=lambda c: -c["w_shortfall"])[:8]}
    return out


def carry_review(days: list[dict]) -> dict:
    keys = ("T_days", "minute", "spread", "n_pairs", "group_volume", "premium", "premium_spot_lead",
            "premium_spot_lag", "rate")
    c = {k_: np.concatenate([np.array(d["carry"][k_], dtype=float) for d in days]) for k_ in keys}
    day = np.concatenate([np.full(len(d["carry"]["T_days"]), d["trade_date"]) for d in days])
    T = c["T_days"] / 365
    q = c["rate"] - c["premium"] / T
    excess_bp = (c["premium"] - c["rate"] * T) * 1e4          # = -q T, unannualised
    tb = _bucket(c["T_days"], CARRY_EDGES)

    def daylevel(mask, values):
        """Mean over days of the daily median (and block-bootstrap CI)."""
        if not mask.any():
            return {"n_groups": 0}
        dd, v = day[mask], values[mask]
        o = np.argsort(dd, kind="stable")
        dd, v = dd[o], v[o]
        cut = np.flatnonzero(np.r_[True, dd[1:] != dd[:-1], True])
        med = [np.median(v[a:b]) for a, b in zip(cut[:-1], cut[1:])]
        return {"n_groups": int(mask.sum()), **_boot(med)}

    out = {"by_maturity": {}}
    for i, lab in enumerate(CARRY_LABELS):
        m = tb == i
        if m.sum() < 200:
            continue
        out["by_maturity"][lab] = {
            "premium_bp_median": float(np.median(c["premium"][m] * 1e4)),
            "rT_bp_median": float(np.median(c["rate"][m] * T[m] * 1e4)),
            "excess_premium_bp": daylevel(m, excess_bp),
            "implied_q_pct": daylevel(m, q * 100),
            "implied_q_pct_spot_lead": daylevel(m & np.isfinite(c["premium_spot_lead"]),
                                                (c["rate"] - c["premium_spot_lead"] / T) * 100),
            "implied_q_pct_spot_lag": daylevel(m & np.isfinite(c["premium_spot_lag"]),
                                               (c["rate"] - c["premium_spot_lag"] / T) * 100),
            "q_quantiles_pct": _q(q[m] * 100, (5, 25, 50, 75, 95)),
        }
    ge5 = c["T_days"] >= 4.5
    months = np.array([d[:7] for d in day])
    out["by_quarter_T_ge5d"] = {}
    for mth in sorted(set(months)):
        qtr = f"{mth[:4]}Q{(int(mth[5:]) - 1) // 3 + 1}"
        out["by_quarter_T_ge5d"].setdefault(qtr, None)
    for qtr in list(out["by_quarter_T_ge5d"]):
        m = ge5 & np.array([f"{x[:4]}Q{(int(x[5:]) - 1) // 3 + 1}" == qtr for x in months])
        out["by_quarter_T_ge5d"][qtr] = daylevel(m, q * 100)
    hb = (c["minute"] // 60).astype(int)
    out["by_hour_T_ge5d"] = {f"{h:02d}": daylevel(ge5 & (hb == h), q * 100) for h in range(9, 16)}
    for name, x in (("spread", c["spread"]), ("group_volume", c["group_volume"])):
        cut = np.nanpercentile(x[ge5], [100 / 3, 200 / 3])
        b = np.digitize(x, cut)
        out[f"by_{name}_tercile_T_ge5d"] = {lab: daylevel(ge5 & (b == i), q * 100) | {"range": None}
                                            for i, lab in enumerate(("low", "mid", "high"))}
        out[f"by_{name}_tercile_T_ge5d"]["cutpoints"] = cut.tolist()
    out["by_n_pairs_T_ge5d"] = {str(n_): daylevel(ge5 & (c["n_pairs"] == n_), q * 100) for n_ in range(1, 6)}
    out["rate_level_pct"] = _q(c["rate"] * 100, (5, 50, 95))
    return out


def annualisation_table() -> list[dict]:
    rows = []
    for T_days in (0.25, 1, 3, 7, 14, 30, 60):
        rows.append({"T_days": T_days,
                     "q_error_pct_per_1bp_forward_error": 1e-4 / (T_days / 365) * 100,
                     "q_error_pct_per_0.5pt_at_24000": (0.5 / 24000) / (T_days / 365) * 100})
    return rows


def forward_sensitivity_review(days: list[dict]) -> dict:
    labels = ("0", "1", "2-4", "5-9", "10-30", ">30")
    out = {}
    for side in ("otm", "itm"):
        for b, lab in enumerate(labels):
            arr = [r for d in days for r in d["forward_sensitivity"].get(f"{side}_{b}", [])]
            if len(arr) < 100:
                continue
            a = np.array(arr, float)
            out[f"{side}_{lab}"] = {
                "volpts_per_1pt_forward_error": _q(a[:, 0], (50, 90, 99)),
                "volpts_from_half_pair_spread": _q(a[:, 1], (50, 90, 99)),
                "halftick_width_volpts": _q(a[:, 2], (50, 90, 99)),
                "share_forward_term_exceeds_1_volpt": float(np.mean(a[:, 1] > 1.0))}
    return out


def identify_review(days: list[dict], src_days: list[dict]) -> dict:
    allc = np.sum([np.array(d["no_forward"]["all"]) for d in days], axis=0)
    nfc = np.sum([np.array(d["no_forward"]["nf"]) for d in days], axis=0)
    share = np.where(allc > 0, nfc / np.maximum(allc, 1), np.nan)
    rv = np.array([d["day"]["intraday_rv"] or np.nan for d in days])
    sh = np.array([d["no_forward"]["nf_rows"] / max(1, d["no_forward"]["rows"]) for d in days])
    ok = np.isfinite(rv)
    cut = np.percentile(rv[ok], [100 / 3, 200 / 3])
    rb = np.digitize(rv, cut)
    return {
        "no_forward_share_lnKS_x_dte": np.where(np.isfinite(share), share, None).tolist(),
        "lnKS_buckets": ["<-5%", "-5..-2%", "-2..-0.5%", "-0.5..0.5%", "0.5..2%", "2..5%", ">5%"],
        "dte_buckets": ["0", "1", "2-4", "5-9", "10-30", "31-90", ">90"],
        "no_forward_share_by_intraday_rv_tercile": {lab: float(np.mean(sh[ok & (rb == i)]))
                                                    for i, lab in enumerate(("low", "mid", "high"))},
        "corr_daily_no_forward_share_vs_intraday_rv": float(np.corrcoef(rv[ok], sh[ok])[0, 1]),
        "reliable_rows_by_rule": {r_: int(sum(d["counts_by_rule"][r_] for d in days))
                                  for r_ in ("w0.5", "base", "w2")},
    }


def skew_review(days: list[dict], samples: list[dict]) -> dict:
    def series(rule, field, lo, hi):
        best = {}
        for d in days:
            for r in d["xs"].get(rule, []):
                v = r.get(field)
                if v is None or not np.isfinite(v) or not (lo <= r["T_days"] < hi):
                    continue
                if r["trade_date"] not in best or r["T_days"] < best[r["trade_date"]][0]:
                    best[r["trade_date"]] = (r["T_days"], v * 100)
        return np.array([best[k_][1] for k_ in sorted(best)])
    buckets = (("0", 0, 0.5), ("1", 0.5, 1.5), ("2-4", 1.5, 4.5), ("5-9", 4.5, 9.5), ("10-30", 9.5, 30.5),
               ("31-90", 30.5, 90.5))
    out = {}
    for name, lo, hi in buckets:
        x = series("base", "rr25", lo, hi)
        if x.size < 10:
            continue
        o = {"n_days": int(x.size), "share_negative": float(np.mean(x < 0)),
             "block_length": {str(b): _boot(x, b).get("ci95") for b in (1, 5, 10, 20)},
             "mean": float(x.mean())}
        for rule in ("w0.5", "w2", "snapshot"):
            y = series(rule, "rr25", lo, hi)
            o[rule] = _boot(y) | {"share_negative": float(np.mean(y < 0)) if y.size else None}
        y = series("base", "liq_rr25", lo, hi)
        o["liquid"] = _boot(y)
        out[name] = o
    # forward / rate variants on sampled days: sign agreement with base per (day, expiry)
    var = {}
    for s in samples:
        base = {e: r25 for e, _, r25, _ in s["rr25"]["base"] if r25 is not None and np.isfinite(r25)}
        for name, rows in s["rr25"].items():
            for e, T_, r25, _ in rows:
                if e in base and r25 is not None and np.isfinite(r25):
                    var.setdefault(name, []).append((np.sign(r25) == np.sign(base[e]), r25 - base[e], r25 < 0))
    out["variants_on_sampled_days"] = {
        name: {"pairs": len(v), "sign_agreement_with_base": float(np.mean([a for a, _, _ in v])),
               "share_negative": float(np.mean([n_ for _, _, n_ in v])),
               "abs_change_volpts_p99": float(np.percentile(np.abs([b for _, b, _ in v]), 99) * 100)}
        for name, v in var.items()}
    return out


def tick_grid_all() -> dict:
    out = {}
    for s in SOURCES:
        tot = off = 0
        for p in list_partitions(PROCESSED / s):
            t = pq.read_table(p / "part-00000.parquet", columns=["close", "volume"])
            c = t["close"].to_numpy()[t["volume"].to_numpy() > 0]
            tot += c.size
            off += int((np.abs(c / NIFTY_TICK - np.round(c / NIFTY_TICK)) > 1e-6).sum())
        out[s] = {"traded_closes": tot, "off_0.05_grid": off,
                  "note": "every partition including the holdout (data-quality check)"}
    return out


def holdout_audit(pre: dict) -> dict:
    return {
        "boundary": HOLDOUT_START.isoformat(),
        "process_audit_note": "documented from the session's executed steps (not recomputable); see the "
                              "review markdown for the full table",
        "steps": [
            {"step": "IV build (rates, forwards, solver, statuses)", "holdout_used": "mechanical processing",
             "influence": "none on parameters; outputs exist for holdout days"},
            {"step": "forward dispersion threshold MAX_SPREAD = 0.2%", "holdout_used": "yes: 2 of 12 Rahul calibration "
             "days (2026-04-20, 2026-06-05) were in the holdout", "influence": "threshold selection exposure; "
             "re-checked on pre-holdout data below"},
            {"step": "aggregate build status counts (all days)", "holdout_used": "inspected",
             "influence": "data quality only"},
            {"step": "tick grid check", "holdout_used": "yes (sampled, now every partition)", "influence": "data quality"},
            {"step": "vendor expiry-day clock series", "holdout_used": "yes: inspected all 82 expiry days through "
             "2026-07-21, incl. per-day 0-DTE medians", "influence": "vendor data-quality interpretation; "
             "now reported on pre-holdout days with the holdout part disclosed"},
            {"step": "smile/skew/term-structure/surface/drift statistics", "holdout_used": "no",
             "influence": "none (all filtered to < boundary)"},
            {"step": "representative days, regime terciles, liquidity thresholds", "holdout_used": "no",
             "influence": "computed from pre-holdout days only"},
            {"step": "IV reliability threshold (1 vol point), N_PAIRS, MIN_PAIRS, bracket, tolerances",
             "holdout_used": "no", "influence": "set a priori / from synthetic tests and Jan-2024/Jan-2025 benchmark days"},
        ],
        "max_spread_recheck_pre_holdout": pre,
        "classification": "partially exposed: holdout rows were processed and inspected for data quality and "
                          "for one threshold calibration (2 days); no economic statistic was computed on them. "
                          "The holdout is not untouched; it is unused for economic estimation.",
    }


def run(workers: int = 8) -> dict:
    t0 = time.perf_counter()
    payload: dict = {"holdout_start": HOLDOUT_START.isoformat()}
    payload["delta"] = {"synthetic": delta_checks(), "historical": delta_historical()}
    analysis = json.loads((REPO_ROOT / "reports/implied_volatility_analysis.json").read_text())
    per = {}
    for s in SOURCES:
        parts = [p for p in list_partitions(DERIVED / s) if partition_trade_date(p) < HOLDOUT_START]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            per[s] = list(pool.map(_review_day, [(s, str(p)) for p in parts], chunksize=4))
        print(f"  reviewed {s}: {len(per[s])} pre-holdout days ({time.perf_counter() - t0:.0f} s)", flush=True)
    samples = {}
    for s in SOURCES:
        parts = [p for p in list_partitions(PROCESSED / s) if partition_trade_date(p) < HOLDOUT_START][::10]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            samples[s] = list(pool.map(_sample_day, [str(p) for p in parts]))
    print(f"  sample-day recomputations done ({time.perf_counter() - t0:.0f} s)", flush=True)
    spread_pre = {s: analysis[s]["forward"]["spread_pct_by_dte"] for s in SOURCES}
    payload["holdout"] = holdout_audit({"note": "pre-holdout pair-spread quantiles (% of F) by DTE bucket; "
                                                "the 0.2% threshold exceeds every pre-holdout p99 below 31 days",
                                        "quantiles": spread_pre})
    for s in SOURCES:
        days = per[s]
        info = {d["trade_date"]: d["day"] for d in days}
        term, rv10 = term_review(analysis[s]["daily_metrics"], info)
        rv_lab = expanding_tercile(rv10, sorted(info))
        alt = {}
        for name in ("nearest_1", "median_3", "median_5", "median_9", "median_within_2pct", "mean_5"):
            T_ = np.concatenate([np.array(x["carry"][name]["T_days"]) for x in samples[s]])
            q_ = np.concatenate([np.array(x["carry"][name]["q"]) for x in samples[s]])
            e_ = np.concatenate([np.array(x["carry"][name]["excess_bp"]) for x in samples[s]])
            b = _bucket(T_, CARRY_EDGES)
            alt[name] = {lab: {"n": int((b == i).sum()), "q_median_pct": float(np.median(q_[b == i]) * 100),
                               "excess_bp_median": float(np.median(e_[b == i]))}
                         for i, lab in enumerate(CARRY_LABELS) if (b == i).sum() >= 100}
        carry = carry_review(days)
        carry["alternative_estimators_sampled_days"] = alt
        carry["annualisation_sensitivity"] = annualisation_table()
        reps = analysis[s]["representative_days"]
        surfaces = {}
        for label, d in reps.items():
            pts = analysis[s]["representative_points"].get(d)
            if pts:
                g = surface_grid(pts)
                surfaces[f"{label}:{d}"] = {k_: g[k_] for k_ in ("calendar_violations_fitted",
                                                                  "calendar_comparisons_fitted")} | {
                    "expiries_days": [round(o["T_days"], 2) for o in g["observed"]],
                    "supported_share": float(np.isfinite(np.array(g["iv"], float)).mean()) if g["iv"] else 0}
        bf = butterfly_review(days)
        bf["surfaces"] = surfaces
        payload[s] = {"days": len(days), "term": term, "drift": drift_review(days, rv_lab), "carry": carry,
                      "butterfly": bf, "identify": identify_review(days, days),
                      "forward_sensitivity": forward_sensitivity_review(days),
                      "skew": skew_review(days, samples[s])}
        if s == "rahul":
            v = [d["vendor"] for d in days]
            nb = np.sum([x["n_by_dte"] for x in v], axis=0)
            clock = analysis["rahul"]["vendor"]["expiry_day_clock"]
            regimes = {"A_pre_2025-08": ("2025-01-01", "2025-08-06"), "B_2025-08_to_11": ("2025-08-07", "2025-12-01"),
                       "C_2025-12_on": ("2025-12-02", "2026-03-31")}
            by_reg = {}
            for rname, (a, b) in regimes.items():
                vv = [x for d, x in zip(days, v) if a <= d["trade_date"] <= b]
                by_reg[rname] = {
                    "days": len(vv),
                    "offset_hours_median_of_daily_by_dte": [
                        float(np.median([x["offset_hours_by_dte"][i] for x in vv if x["offset_hours_by_dte"][i] is not None]))
                        if any(x["offset_hours_by_dte"][i] is not None for x in vv) else None for i in range(5)],
                    "ratio_median_of_daily_by_dte": [
                        float(np.median([x["ratio_by_dte"][i] for x in vv if x["ratio_by_dte"][i] is not None]))
                        if any(x["ratio_by_dte"][i] is not None for x in vv) else None for i in range(5)],
                    "expiry_day_offset_by_hour": {h: float(np.median([x["expiry_day_offset_by_hour"][h] for x in vv
                                                                      if h in x["expiry_day_offset_by_hour"]]))
                                                  for h in [str(i) for i in range(9, 16)]
                                                  if any(h in x["expiry_day_offset_by_hour"] for x in vv)}}
            gt = [r for x in v for r in x.get("gt200", [])]
            payload["rahul"]["vendor"] = {
                "dte_buckets": ["0", "1", "2-4", "5-9", ">=10"], "near_atm_rows_by_dte": nb.tolist(),
                "regimes": by_reg,
                "pre_holdout_expiry_day_clock": [c_ for c_ in clock if c_[0] < HOLDOUT_START.isoformat()],
                "holdout_expiry_day_clock_previously_inspected": [c_ for c_ in clock if c_[0] >= HOLDOUT_START.isoformat()],
                "gt200_reliable_rows_pre_holdout": len(gt),
                "gt200_model_price_over_close": _q([r["model_price_at_vendor_iv"] / r["close"] for r in gt], (0, 50, 100)),
                "gt200_model_price_over_upper_bound": _q([r["model_price_at_vendor_iv"] / r["upper_bound"] for r in gt],
                                                         (0, 50, 100))}
    from .rates import PolicyRateProxy, TbillCurve
    tb, pol = TbillCurve(), PolicyRateProxy()
    payload["tbill91_minus_policy_pp"] = {}
    for s in SOURCES:
        diffs = [(tb.on(partition_trade_date(p)).knot_rates[0] - pol.on(partition_trade_date(p)).knot_rates[0]) * 100
                 for p in list_partitions(DERIVED / s) if partition_trade_date(p) < HOLDOUT_START]
        payload["tbill91_minus_policy_pp"][s] = _q(diffs, (5, 50, 95))
    payload["tick_grid_all_partitions"] = tick_grid_all()
    payload["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args(argv)
    payload = run(args.workers)
    args.out.write_text(json.dumps(_clean(payload), default=_json_default, allow_nan=False, indent=None) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB, {payload['runtime_seconds']} s)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
