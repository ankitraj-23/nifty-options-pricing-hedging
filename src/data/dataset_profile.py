"""Phase-2b profile: measured statistics, integrity checks and hedging feasibility.

Run (after both stores are built)::

    PYTHONPATH=src python -m data.dataset_profile

Writes ``reports/phase2b_dataset_profile.json`` and ``.md``.  Everything is
read back from the Parquet stores one trade-date partition at a time; nothing
is taken from the builder's own counters except the raw-row reconciliation,
which is cross-checked against the stored row counts.

Hedging-path feasibility is computed by :mod:`data.hedging_feasibility`, whose
docstring fixes every definition (grids, entry rule, availability, outcomes).
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
import time
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .canonical_store import (
    iter_partition_tables,
    list_partitions,
    partition_trade_date,
    quarantine_partitions,
    read_manifest,
    store_size_bytes,
)
from .expiry_calendar import ListedExpiryCalendar
from . import hedging_feasibility
from .hedging_feasibility import PathInputs, evaluate
from .quality import FLAG_NAMES, duplicate_key_mask, flags, ist_minute_of_day

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = REPO_ROOT / "data/processed"
LISTINGS_CSV = REPO_ROOT / "data/reference/nse_expiry_listings.csv"
HOLIDAYS_CSV = REPO_ROOT / "data/reference/nse_fo_trading_holidays.csv"
OFFICIAL_DIR = REPO_ROOT / "data/reference/nse_udiff_cache/probes"
PROVENANCE_CSV = REPO_ROOT / "data/reference/nse_udiff_provenance.csv"
REPORT_JSON = REPO_ROOT / "reports/phase2b_dataset_profile.json"
REPORT_MD = REPO_ROOT / "reports/phase2b_dataset_profile.md"

SESSION_MINUTES = 375  # 09:15 .. 15:29
FIRST = 9 * 60 + 15
DTE_BUCKETS = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 7), (8, 14), (15, 30), (31, 90), (91, 10_000)]
MONEYNESS_EDGES = [-1.0, -0.10, -0.05, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.05, 0.10, 10.0]

#: Mutually exclusive status, first failing rule wins -- so the categories add
#: up to the canonical row count with no double counting.
STATUS_ORDER = (
    ("invalid_price", lambda f: ~f["valid_price"]),
    ("missing_spot", lambda f: ~f["spot_valid"]),
    ("outside_regular_window", lambda f: ~f["in_regular_window"]),
    ("expired", lambda f: f["expired"]),
    ("zero_volume", lambda f: ~f["has_volume"]),
    ("source_spot_deviates", lambda f: f["source_spot_deviates"]),
    ("at_tick_floor", lambda f: f["at_tick_floor"]),
    ("iv_candidate", lambda f: np.ones_like(f["valid_price"])),
)


def _np(t: pa.Table, name: str) -> np.ndarray:
    return t.column(name).combine_chunks().to_numpy(zero_copy_only=False)


def _bucket_dte(values: np.ndarray) -> dict[str, int]:
    out = {}
    for lo, hi in DTE_BUCKETS:
        label = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10_000 else f">{lo - 1}")
        out[label] = int(np.count_nonzero((values >= lo) & (values <= hi)))
    return out


def _quantiles(v: np.ndarray, qs=(0.0, 0.01, 0.5, 0.99, 1.0)) -> dict[str, float]:
    if len(v) == 0:
        return {}
    return {f"p{int(q * 100):02d}": round(float(np.quantile(v, q)), 6) for q in qs}


# ============================================================ source profile


class SourceProfile:
    def __init__(self, source: str, calendar: ListedExpiryCalendar) -> None:
        self.source = source
        self.calendar = calendar
        self.rows = 0
        self.ce = 0
        self.days: list[date] = []
        self.contracts: set[tuple[int, float, bool]] = set()
        self.expiries_pit: set[int] = set()
        self.expiries_contract: set[int] = set()
        self.first_ts: int | None = None
        self.last_ts: int | None = None
        self.flag_counts: Counter = Counter()
        self.status: Counter = Counter()
        self.duplicates = 0
        self.dte = np.zeros(0, dtype=np.int64)
        self.dte_counts: Counter = Counter()
        self.moneyness = np.zeros(len(MONEYNESS_EDGES) - 1, dtype=np.int64)
        self.minutes_per_day: dict[str, int] = {}
        self.window_per_day: dict[str, tuple[int, int]] = {}
        self.pit_violations: list[str] = []
        self.code_rank_violations: list[str] = []
        self.realigned_rows: Counter = Counter()
        self.strike_rel: list[float] = []
        self.oi_zero = 0
        self.oi_null = 0
        self.traded_oi_zero = 0
        self.volume_max = 0
        self.traded_volumes: list[np.ndarray] = []
        self.zero_vol_flat = 0
        self.zero_vol = 0
        # feasibility state
        # (contract) -> {day: present_bits}; observed/fresh bits live in self.paths
        self.contract_days: dict[tuple, dict[date, np.ndarray]] = defaultdict(dict)
        self.paths = PathInputs(trading_days=[])

    # ------------------------------------------------------------- partition

    def add_partition(self, day: date, t: pa.Table) -> None:
        n = t.num_rows
        self.days.append(day)
        if n == 0:
            return
        f = flags(t)
        self.rows += n
        is_call = pc.equal(t.column("option_type"), "CE").combine_chunks().to_numpy(zero_copy_only=False)
        self.ce += int(is_call.sum())
        pit = _np(t, "expiry_date").astype("datetime64[D]").astype(np.int64)
        cexp = _np(t, "contract_expiry").astype("datetime64[D]").astype(np.int64)
        strike = _np(t, "strike")
        ts = _np(t, "timestamp_utc").astype("datetime64[us]").astype(np.int64)
        volume = _np(t, "volume")
        dte = _np(t, "dte").astype(np.int64)
        spot = t.column("spot").combine_chunks().fill_null(0.0).to_numpy(zero_copy_only=False)

        self.first_ts = int(ts.min()) if self.first_ts is None else min(self.first_ts, int(ts.min()))
        self.last_ts = int(ts.max()) if self.last_ts is None else max(self.last_ts, int(ts.max()))
        for name in FLAG_NAMES:
            self.flag_counts[name] += int(np.count_nonzero(f[name]))
        remaining = np.ones(n, dtype=bool)
        for label, rule in STATUS_ORDER:
            hit = remaining & rule(f)
            self.status[label] += int(np.count_nonzero(hit))
            remaining &= ~hit
        self.duplicates += int(np.count_nonzero(duplicate_key_mask(t)))
        values, counts = np.unique(dte, return_counts=True)
        for v, c in zip(values.tolist(), counts.tolist()):
            self.dte_counts[v] += c
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(spot > 0, strike / np.where(spot > 0, spot, 1) - 1.0, np.nan)
        ok = ~np.isnan(rel)
        self.moneyness += np.histogram(rel[ok], bins=MONEYNESS_EDGES)[0]
        if ok.any():
            self.strike_rel.extend([float(np.nanmin(rel)), float(np.nanmax(rel))])

        keys = np.unique(np.rec.fromarrays([cexp, strike, is_call], names="e,s,c"))
        self.contracts.update((int(k["e"]), float(k["s"]), bool(k["c"])) for k in keys)
        self.expiries_pit.update(np.unique(pit).tolist())
        self.expiries_contract.update(np.unique(cexp).tolist())

        # point-in-time: every expiry_date must be listed by NSE on this day
        listing = self.calendar.listing_for(day)
        listed = {(e - date(1970, 1, 1)).days for e in listing.expiries} if listing else set()
        for e in np.unique(pit).tolist():
            if e not in listed:
                self.pit_violations.append(f"{day} {date(1970, 1, 1) + timedelta(days=e)}")
        code = t.column("meta_expiry_code").combine_chunks()
        if code.null_count < n and listing is not None:
            pairs = np.unique(np.rec.fromarrays(
                [code.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64), pit], names="k,e"))
            for p in pairs:
                k = int(p["k"])
                if k < 1:
                    continue
                want = (listing.expiries[k - 1] - date(1970, 1, 1)).days
                if int(p["e"]) != want:
                    self.code_rank_violations.append(f"{day} code{k}")
        realigned = pit != cexp
        if realigned.any():
            for a, b in np.unique(np.rec.fromarrays([pit[realigned], cexp[realigned]], names="a,b")):
                self.realigned_rows[(int(a), int(b))] += int(np.count_nonzero(
                    realigned & (pit == int(a)) & (cexp == int(b))))

        oi = t.column("open_interest").combine_chunks()
        self.oi_null += oi.null_count
        oi_np = oi.fill_null(-1).to_numpy(zero_copy_only=False)
        self.oi_zero += int(np.count_nonzero(oi_np == 0))
        self.traded_oi_zero += int(np.count_nonzero((oi_np == 0) & (volume > 0)))
        self.volume_max = max(self.volume_max, int(volume.max()))
        self.traded_volumes.append(volume[volume > 0])
        zv = volume == 0
        self.zero_vol += int(zv.sum())
        o, h, lo, c = (_np(t, x) for x in ("open", "high", "low", "close"))
        self.zero_vol_flat += int(np.count_nonzero(zv & (o == h) & (h == lo) & (lo == c)))

        minute = ist_minute_of_day(t)
        uniq_min = np.unique(minute)
        self.minutes_per_day[day.isoformat()] = int(len(uniq_min))
        self.window_per_day[day.isoformat()] = (int(uniq_min.min()), int(uniq_min.max()))

        # ---- feasibility bitmaps (regular window only)
        idx = minute - FIRST
        inside = (idx >= 0) & (idx < SESSION_MINUTES)
        observed = inside & f["valid_price"] & f["spot_valid"]
        fresh = inside & f["backtest_candidate"]
        spot_ok = np.zeros(SESSION_MINUTES, dtype=bool)
        spot_val = np.full(SESSION_MINUTES, np.nan)
        spot_ok[idx[observed]] = True
        spot_val[idx[observed]] = spot[observed]
        self.paths.spot_ok[day] = spot_ok
        self.paths.spot_at[day] = spot_val
        order = np.lexsort((idx, is_call, strike, cexp))
        ce_s, st_s, ca_s, pit_s = cexp[order], strike[order], is_call[order], pit[order]
        bounds = np.flatnonzero(
            np.r_[True, (ce_s[1:] != ce_s[:-1]) | (st_s[1:] != st_s[:-1]) | (ca_s[1:] != ca_s[:-1]), True]
        )
        idx_s, obs_s, fr_s, ins_s = idx[order], observed[order], fresh[order], inside[order]
        for a, b in zip(bounds[:-1], bounds[1:]):
            key = (int(ce_s[a]), float(st_s[a]), bool(ca_s[a]))
            obs_bits = np.zeros(SESSION_MINUTES, dtype=bool)
            fr_bits = np.zeros(SESSION_MINUTES, dtype=bool)
            sel = ins_s[a:b]
            obs_bits[idx_s[a:b][sel & obs_s[a:b]]] = True
            fr_bits[idx_s[a:b][sel & fr_s[a:b]]] = True
            present = np.zeros(SESSION_MINUTES, dtype=bool)
            present[idx_s[a:b][sel]] = True
            self.contract_days[key][day] = present
            self.paths.add(key, day, obs_bits, fr_bits, int(pit_s[a]))

    # ------------------------------------------------------------- summaries

    def summary(self) -> dict[str, Any]:
        epoch = date(1970, 1, 1)
        to_iso = lambda us: (np.datetime64(us, "us").astype("datetime64[s]").astype(str) + "Z")  # noqa: E731
        dte_arr = np.repeat(np.array(list(self.dte_counts.keys()), dtype=np.int64),
                            np.array(list(self.dte_counts.values()), dtype=np.int64))
        mlabels = [f"[{a:+.3f},{b:+.3f})" for a, b in zip(MONEYNESS_EDGES[:-1], MONEYNESS_EDGES[1:])]
        odd_days = {
            d: {"minutes": m, "first_ist": f"{w[0] // 60:02d}:{w[0] % 60:02d}",
                "last_ist": f"{w[1] // 60:02d}:{w[1] % 60:02d}"}
            for d, m in self.minutes_per_day.items()
            for w in [self.window_per_day[d]]
            if not (m == SESSION_MINUTES and w == (FIRST, FIRST + SESSION_MINUTES - 1))
        }
        return {
            "canonical_rows": self.rows,
            "trading_days": len(self.days),
            "first_trade_date": min(self.days).isoformat() if self.days else None,
            "last_trade_date": max(self.days).isoformat() if self.days else None,
            "unique_contracts": len(self.contracts),
            "unique_expiries_point_in_time": len(self.expiries_pit),
            "unique_expiries_contract": len(self.expiries_contract),
            "ce_rows": self.ce,
            "pe_rows": self.rows - self.ce,
            "first_timestamp_utc": to_iso(self.first_ts) if self.first_ts else None,
            "last_timestamp_utc": to_iso(self.last_ts) if self.last_ts else None,
            "flag_counts": dict(self.flag_counts),
            "flag_pct": {k: round(100.0 * v / self.rows, 4) for k, v in self.flag_counts.items()} if self.rows else {},
            "zero_volume_pct": round(100.0 * self.zero_vol / self.rows, 4) if self.rows else 0.0,
            "zero_volume_rows_with_flat_ohlc_pct": round(100.0 * self.zero_vol_flat / self.zero_vol, 4) if self.zero_vol else 0.0,
            "missing_spot_rows": self.rows - self.flag_counts["spot_valid"],
            "missing_spot_pct": round(100.0 * (self.rows - self.flag_counts["spot_valid"]) / self.rows, 4) if self.rows else 0.0,
            "duplicate_key_rows": self.duplicates,
            "invalid_price_rows": self.rows - self.flag_counts["valid_price"],
            "exclusive_status": dict(self.status),
            "exclusive_status_sums_to_rows": sum(self.status.values()) == self.rows,
            "dte_distribution": _bucket_dte(dte_arr),
            "dte_quantiles": _quantiles(dte_arr.astype(float)),
            "moneyness_K_over_S_minus_1": dict(zip(mlabels, self.moneyness.tolist())),
            "strike_over_spot_minus_1_range": [round(min(self.strike_rel), 4), round(max(self.strike_rel), 4)] if self.strike_rel else None,
            "point_in_time_expiry_violations": self.pit_violations[:20],
            "point_in_time_expiry_violation_count": len(self.pit_violations),
            "expiry_code_rank_violations": self.code_rank_violations[:20],
            "realigned_rows": {
                f"{epoch + timedelta(days=a)}->{epoch + timedelta(days=b)}": n
                for (a, b), n in sorted(self.realigned_rows.items())
            },
            "open_interest": {"null_rows": self.oi_null, "zero_rows": self.oi_zero,
                              "traded_rows_with_zero_oi": self.traded_oi_zero},
            "max_volume_in_a_minute": self.volume_max,
            "traded_volume_quantiles": _quantiles(
                np.concatenate(self.traded_volumes).astype(float) if self.traded_volumes else np.zeros(0),
                (0.5, 0.9, 0.99, 0.999, 0.9999, 1.0)),
            "non_standard_session_days": odd_days,
        }

    # ------------------------------------------------------- continuity/paths

    def continuity(self) -> dict[str, Any]:
        days = sorted(self.days)
        pos = {d: i for i, d in enumerate(days)}
        last_day = days[-1]
        epoch = date(1970, 1, 1)
        n_days = Counter()
        contiguous = 0
        disappear = 0
        eligible_disappear = 0
        full_minute_days = 0
        contract_days = 0
        missing_minutes_within_span = []
        missing_minutes_total = []
        for key, per_day in self.contract_days.items():
            observed_days = sorted(per_day)
            k = len(observed_days)
            for threshold in (1, 2, 3, 5):
                if k >= threshold:
                    n_days[threshold] += 1
            span = pos[observed_days[-1]] - pos[observed_days[0]] + 1
            contiguous += span == k
            expiry = epoch + timedelta(days=key[0])
            # Last trading day the contract could be seen inside the archive.
            final = min(expiry, last_day)
            final_pos = max(i for d, i in pos.items() if d <= final) if final >= days[0] else None
            if final_pos is not None and expiry <= last_day:
                eligible_disappear += 1
                if pos[observed_days[-1]] < final_pos:
                    disappear += 1
            for d in observed_days:
                present = per_day[d]
                contract_days += 1
                full_minute_days += bool(present.all())
                first, last = np.flatnonzero(present)[[0, -1]]
                missing_minutes_within_span.append(1 - present[first:last + 1].mean())
                missing_minutes_total.append(1 - present.mean())
        mw = np.array(missing_minutes_within_span)
        mt = np.array(missing_minutes_total)
        return {
            "contracts": len(self.contract_days),
            "contracts_observed_at_least_n_trading_days": {str(k): n_days[k] for k in (1, 2, 3, 5)},
            "contracts_with_contiguous_day_runs": contiguous,
            "contracts_expiring_inside_archive": eligible_disappear,
            "of_which_disappear_before_their_last_trading_day": disappear,
            "permanent_disappearance_pct": round(100.0 * disappear / eligible_disappear, 2) if eligible_disappear else None,
            "contract_days": contract_days,
            "contract_days_with_all_375_minutes": full_minute_days,
            "contract_days_with_all_375_minutes_pct": round(100.0 * full_minute_days / contract_days, 2) if contract_days else None,
            "missing_minute_share_within_observed_span": _quantiles(mw, (0.5, 0.9, 0.99)) | {"mean": round(float(mw.mean()), 4)} if len(mw) else {},
            "missing_minute_share_of_full_session": _quantiles(mt, (0.5, 0.9, 0.99)) | {"mean": round(float(mt.mean()), 4)} if len(mt) else {},
        }

    def hedging_paths(self) -> dict[str, Any]:
        """Feasibility over the official trading days of this source's span."""
        first, last = min(self.days), max(self.days)
        with PROVENANCE_CSV.open(newline="", encoding="utf-8") as h:
            official = sorted(
                date.fromisoformat(r["trade_date"]) for r in csv.DictReader(h)
                if r["status"] == "ok" and first.isoformat() <= r["trade_date"] <= last.isoformat()
            )
        self.paths.trading_days = official
        # Official special sessions (Muhurat): grid restricted to the session window.
        for day in special_sessions(official)["muhurat"]:
            d = date.fromisoformat(day)
            bits = self.paths.spot_ok.get(d)
            if bits is not None and bits.any():
                where = np.flatnonzero(bits)
                self.paths.sessions[d] = (int(where[0]), int(where[-1]))
        result = evaluate(self.paths)
        result["official_trading_days"] = len(official)
        result["official_trading_days_missing_from_data"] = sorted(
            d.isoformat() for d in set(official) - set(self.days))
        result["special_session_windows"] = {
            d.isoformat(): [int(w[0]), int(w[1])] for d, w in self.paths.sessions.items()}
        return result


# ================================================================ extra checks


def rahul_parity_check(root: Path) -> dict[str, Any]:
    """Store consensus spot at 15:29 IST vs NSE's put-call-parity implied forward.

    Implied forward = K + C - P at the strike of the nearest listed expiry with
    the smallest |C - P| among strikes where both official closes are > 0.  For
    short-dated contracts the forward exceeds spot by only the carry, so a few
    tenths of a percent agreement shows the consensus series is NIFTY.
    """
    diffs = []
    worst = []
    for directory in list_partitions(root):
        day = partition_trade_date(directory)
        path = OFFICIAL_DIR / f"nifty_contracts_{day:%Y%m%d}.csv"
        if not path.exists():
            continue
        t = pa.concat_tables([tb for _p, tb in iter_partition_tables(directory)])
        minute = ist_minute_of_day(t)
        spot = t.column("spot").combine_chunks().to_numpy(zero_copy_only=False)
        last = minute.max()
        s = float(np.median(spot[minute == last]))
        with path.open(newline="", encoding="utf-8") as h:
            rows = list(csv.DictReader(h))
        expiries = sorted({r["expiry_date"] for r in rows})
        near = expiries[0]
        if near == day.isoformat() and len(expiries) > 1:
            near = expiries[1]  # avoid expiry-day settlement closes
        ce = {float(r["strike"]): float(r["close"]) for r in rows if r["expiry_date"] == near and r["option_type"] == "CE"}
        pe = {float(r["strike"]): float(r["close"]) for r in rows if r["expiry_date"] == near and r["option_type"] == "PE"}
        both = [k for k in ce if k in pe and ce[k] > 0 and pe[k] > 0]
        if not both:
            continue
        k = min(both, key=lambda x: abs(ce[x] - pe[x]))
        forward = k + ce[k] - pe[k]
        rel = (s - forward) / forward
        diffs.append(rel)
        worst.append((abs(rel), day.isoformat(), round(s, 2), round(forward, 2)))
    d = np.array(diffs)
    worst.sort(reverse=True)
    return {
        "days_checked": len(d),
        "consensus_minus_forward_over_forward": _quantiles(d),
        "days_within_1pct": int(np.count_nonzero(np.abs(d) <= 0.01)),
        "worst_days": worst[:5],
        "passed": len(d) > 0 and bool(np.all(np.abs(d) <= 0.01)),
    }


def lag_alignment(root: Path, *, days: int = 40) -> dict[str, Any]:
    """Correlation of near-ATM CE minute changes with spot minute changes by lag."""
    parts = list_partitions(root)
    step = max(1, len(parts) // days)
    corr = {lag: [] for lag in (-2, -1, 0, 1, 2)}
    for directory in parts[::step][:days]:
        t = pa.concat_tables([tb for _p, tb in iter_partition_tables(directory)])
        f = flags(t)
        minute = ist_minute_of_day(t)
        spot = t.column("spot").combine_chunks().fill_null(np.nan).to_numpy(zero_copy_only=False)
        spot_by_min = {}
        for m, s in zip(minute[f["spot_valid"]], spot[f["spot_valid"]]):
            spot_by_min.setdefault(int(m), s)
        cexp = _np(t, "expiry_date").astype("datetime64[D]").astype(np.int64)  # point-in-time
        near = cexp.min()
        is_call = pc.equal(t.column("option_type"), "CE").combine_chunks().to_numpy(zero_copy_only=False)
        strike = _np(t, "strike")
        s0 = spot_by_min.get(int(minute.min()))
        if s0 is None:
            continue
        sel = (cexp == near) & is_call & f["has_volume"]
        strikes = np.unique(strike[sel])
        if len(strikes) == 0:
            continue
        k = strikes[np.argmin(np.abs(strikes - s0))]
        rows = sel & (strike == k)
        series = dict(zip(minute[rows].tolist(), _np(t, "close")[rows].tolist()))
        for lag in corr:
            xo, xs = [], []
            for m in series:
                if m - 1 in series and m + lag in spot_by_min and m + lag - 1 in spot_by_min:
                    xo.append(series[m] - series[m - 1])
                    xs.append(spot_by_min[m + lag] - spot_by_min[m + lag - 1])
            if len(xo) > 30 and np.std(xo) > 0 and np.std(xs) > 0:
                corr[lag].append(float(np.corrcoef(xo, xs)[0, 1]))
    med = {str(lag): round(float(np.median(v)), 3) if v else None for lag, v in corr.items()}
    return {"days_sampled": len(corr[0]), "median_corr_by_lag_minutes": med,
            "peak_at_lag_0": max(med, key=lambda k: med[k] or -9) == "0"}


def quarantine_summary(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    strikes: list[float] = []
    for reason, directory in quarantine_partitions(root):
        rows = 0
        for _p, t in iter_partition_tables(directory):
            rows += t.num_rows
            strikes.extend([float(pc.min(t.column("strike")).as_py()), float(pc.max(t.column("strike")).as_py())])
        out[reason] = out.get(reason, 0) + rows
    return {"by_reason": out, "total": sum(out.values()),
            "strike_range": [min(strikes), max(strikes)] if strikes else None}


def special_sessions(trade_days: list[date]) -> dict[str, list[str]]:
    with HOLIDAYS_CSV.open(newline="", encoding="utf-8") as h:
        muhurat = {r["holiday_date"] for r in csv.DictReader(h) if r["muhurat_session"] == "true"}
    return {
        "muhurat": sorted(d.isoformat() for d in trade_days if d.isoformat() in muhurat),
        "weekend": sorted(d.isoformat() for d in trade_days if d.strftime("%a") in ("Sat", "Sun")),
    }


# ======================================================================= main


def profile_source(source: str, calendar: ListedExpiryCalendar) -> dict[str, Any]:
    root = PROCESSED / source
    manifest = read_manifest(root)
    started = time.perf_counter()
    prof = SourceProfile(source, calendar)
    files = 0
    for directory in list_partitions(root):
        tables = [t for _p, t in iter_partition_tables(directory)]
        files += len(tables)
        prof.add_partition(partition_trade_date(directory), pa.concat_tables(tables))
    summary = prof.summary()
    quarantine = quarantine_summary(root)
    rec = manifest["reconciliation"]
    canonical_bytes = sum(p.stat().st_size for p in root.glob("trade_date=*/*.parquet"))
    out = {
        "manifest": {k: manifest.get(k) for k in (
            "store_format_version", "built_at_utc", "rows", "partitions", "files", "elapsed_seconds",
            "stream_seconds", "peak_rss_mb", "bytes_on_disk", "expiry_authority")},
        "reconciliation": {
            **rec,
            "stored_canonical_rows_measured": summary["canonical_rows"],
            "stored_quarantined_rows_measured": quarantine["total"],
            "measured_reconciles": rec["raw_rows_read"]
            == summary["canonical_rows"] + quarantine["total"] + rec["rejected_malformed_rows"],
        },
        "quarantine": quarantine,
        "profile": summary,
        "special_sessions": special_sessions(sorted(prof.days)),
        "storage": {
            "canonical_bytes": canonical_bytes,
            "quarantine_bytes": store_size_bytes(root / "_quarantine") if (root / "_quarantine").exists() else 0,
            "total_bytes": store_size_bytes(root),
            "files_measured": files,
            "raw_archive_bytes": manifest.get("raw_archive_bytes"),
        },
        "continuity": prof.continuity(),
        "hedging_paths": prof.hedging_paths(),
        "lag_alignment": lag_alignment(root),
        "profile_seconds": round(time.perf_counter() - started, 1),
    }
    if source == "rahul":
        out["spot_parity_check"] = rahul_parity_check(root)
        out["spot_consensus"] = manifest.get("spot")
    else:
        out["spot_join"] = {k: v for k, v in manifest.get("spot_join", {}).items() if k != "index_audit"}
        out["index_audit"] = manifest.get("spot_join", {}).get("index_audit")
    contracts = prof.contracts
    del prof
    return out, contracts


def contract_overlap(contract_sets: dict[str, set]) -> dict[str, Any]:
    """Physical-contract overlap: identity (contract_expiry, strike, type) in both sources."""
    names = list(contract_sets)
    union = set().union(*contract_sets.values())
    out: dict[str, Any] = {"per_source": {n: len(contract_sets[n]) for n in names}, "union": len(union)}
    if len(names) == 2:
        a, b = (contract_sets[n] for n in names)
        both = a & b
        epoch = date(1970, 1, 1)
        out.update({
            "in_both": len(both),
            f"{names[0]}_only": len(a - b),
            f"{names[1]}_only": len(b - a),
            "shared_contract_expiries": {
                (epoch + timedelta(days=e)).isoformat(): n
                for e, n in sorted(Counter(k[0] for k in both).items())
            },
        })
    return out


def combine(parts: dict[str, dict[str, Any]], contract_sets: dict[str, set]) -> dict[str, Any]:
    keys = ("canonical_rows", "ce_rows", "pe_rows", "trading_days",
            "missing_spot_rows", "duplicate_key_rows", "invalid_price_rows")
    out = {k: sum(p["profile"][k] for p in parts.values()) for k in keys}
    overlap = contract_overlap(contract_sets)
    out["unique_physical_contracts"] = overlap["union"]
    out["contract_overlap"] = overlap
    out["raw_rows"] = sum(p["reconciliation"]["raw_rows_read"] for p in parts.values())
    out["quarantined_rows"] = sum(p["quarantine"]["total"] for p in parts.values())
    out["rejected_rows"] = sum(p["reconciliation"]["rejected_malformed_rows"] for p in parts.values())
    out["iv_candidate_rows"] = sum(p["profile"]["flag_counts"]["iv_candidate"] for p in parts.values())
    out["backtest_candidate_rows"] = sum(p["profile"]["flag_counts"]["backtest_candidate"] for p in parts.values())
    out["zero_volume_rows"] = sum(
        p["profile"]["canonical_rows"] - p["profile"]["flag_counts"]["has_volume"] for p in parts.values()
    )
    out["storage_bytes"] = sum(p["storage"]["total_bytes"] for p in parts.values())
    out["reconciles"] = out["raw_rows"] == out["canonical_rows"] + out["quarantined_rows"] + out["rejected_rows"]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", nargs="+", default=["rahul", "senthil"])
    args = parser.parse_args(argv)
    started = time.perf_counter()
    calendar = ListedExpiryCalendar.from_csv(LISTINGS_CSV)
    parts = {}
    contract_sets: dict[str, set] = {}
    for source in args.sources:
        print(f"profiling {source} ...", flush=True)
        parts[source], contract_sets[source] = profile_source(source, calendar)
        print(f"  done in {parts[source]['profile_seconds']}s", flush=True)
    payload = {
        "sources": parts,
        "combined": combine(parts, contract_sets),
        "futures_data": {
            "rahul": "options only (option_type CE/PE); no futures rows or columns",
            "senthil": "option files + 12 NIFTY index (spot) minute files with volume always 0; no futures",
            "conclusion": "no historical NIFTY futures prices are available in either archive",
        },
        "feasibility_definitions": hedging_feasibility.__doc__.split("Definitions (fixed before measuring)")[1]
        .strip().lstrip("-").strip(),
        "profile_seconds": round(time.perf_counter() - started, 1),
        "profile_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    REPORT_MD.write_text(render_markdown(payload), encoding="utf-8")
    print(f"wrote {REPORT_JSON.relative_to(REPO_ROOT)} and {REPORT_MD.relative_to(REPO_ROOT)}")
    return 0



# =================================================================== markdown


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "yes" if v else "**no**"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.4g}" if abs(v) < 1e6 else f"{v:,.0f}"
    return "-" if v is None else str(v)


def render_markdown(p: dict[str, Any]) -> str:
    src = p["sources"]
    names = list(src)
    L = [
        "# Phase 2b Dataset Profile",
        "",
        "Generated by `python -m data.dataset_profile`. Every number is measured from the Parquet "
        "stores in `data/processed/`; raw counts come from the build manifests and are reconciled "
        "against the stored rows. No pricing, IV, Greeks or hedging is performed.",
        "",
        "## Comparison",
        "",
        "| Measure | " + " | ".join(names) + " | combined |",
        "| --- | " + " | ".join("---" for _ in names) + " | --- |",
    ]
    c = p["combined"]

    def row(label: str, get, combined: Any = "") -> None:
        L.append(f"| {label} | " + " | ".join(_fmt(get(src[n])) for n in names) + f" | {_fmt(combined)} |")

    row("raw observations", lambda s: s["reconciliation"]["raw_rows_read"], c["raw_rows"])
    row("canonical observations", lambda s: s["profile"]["canonical_rows"], c["canonical_rows"])
    row("quarantined", lambda s: s["quarantine"]["total"], c["quarantined_rows"])
    row("rejected (malformed)", lambda s: s["reconciliation"]["rejected_malformed_rows"], c["rejected_rows"])
    row("raw = canonical + quarantined + rejected", lambda s: s["reconciliation"]["measured_reconciles"], c["reconciles"])
    row("trading days", lambda s: s["profile"]["trading_days"], c["trading_days"])
    row("first timestamp (UTC)", lambda s: s["profile"]["first_timestamp_utc"])
    row("last timestamp (UTC)", lambda s: s["profile"]["last_timestamp_utc"])
    row("unique physical contracts", lambda s: s["profile"]["unique_contracts"], c["unique_physical_contracts"])
    row("unique expiries (point-in-time)", lambda s: s["profile"]["unique_expiries_point_in_time"])
    row("unique expiries (contract)", lambda s: s["profile"]["unique_expiries_contract"])
    row("CE rows", lambda s: s["profile"]["ce_rows"], c["ce_rows"])
    row("PE rows", lambda s: s["profile"]["pe_rows"], c["pe_rows"])
    row("zero-volume %", lambda s: s["profile"]["zero_volume_pct"])
    row("missing spot %", lambda s: s["profile"]["missing_spot_pct"])
    row("duplicate key rows", lambda s: s["profile"]["duplicate_key_rows"], c["duplicate_key_rows"])
    row("invalid price rows", lambda s: s["profile"]["invalid_price_rows"], c["invalid_price_rows"])
    row("point-in-time expiry violations", lambda s: s["profile"]["point_in_time_expiry_violation_count"])
    row("IV candidates (preliminary)", lambda s: s["profile"]["flag_counts"]["iv_candidate"], c["iv_candidate_rows"])
    row("backtest candidates (preliminary)", lambda s: s["profile"]["flag_counts"]["backtest_candidate"], c["backtest_candidate_rows"])
    row("storage bytes (canonical + quarantine)", lambda s: s["storage"]["total_bytes"], c["storage_bytes"])
    row("raw archive bytes", lambda s: s["storage"]["raw_archive_bytes"])
    row("build seconds", lambda s: s["manifest"]["elapsed_seconds"])
    row("build peak RSS MB", lambda s: s["manifest"]["peak_rss_mb"])
    row("profile seconds", lambda s: s["profile_seconds"])

    for n in names:
        s = src[n]
        pr = s["profile"]
        L += ["", f"## {n}", "", "### Quarantine and rejections", "",
              f"- quarantined by reason: `{json.dumps(s['quarantine']['by_reason'])}`; "
              f"quarantined strike range: {s['quarantine']['strike_range']}",
              f"- reconciliation: `{json.dumps({k: v for k, v in s['reconciliation'].items() if k != 'formula'})}`",
              "", "### Mutually exclusive status of canonical rows (first failing rule)", "",
              "| status | rows | % |", "| --- | --- | --- |"]
        for k, v in pr["exclusive_status"].items():
            L.append(f"| {k} | {v:,} | {100.0 * v / pr['canonical_rows']:.3f} |")
        L += ["", f"Sums to canonical rows: {_fmt(pr['exclusive_status_sums_to_rows'])}.", "",
              "### Flag counts (overlapping; each flag counted independently)", "",
              "| flag | rows | % |", "| --- | --- | --- |"]
        for k, v in pr["flag_counts"].items():
            L.append(f"| {k} | {v:,} | {pr['flag_pct'][k]} |")
        L += ["", "### Distributions", "",
              f"- DTE: `{json.dumps(pr['dte_distribution'])}`",
              f"- K/S - 1: `{json.dumps(pr['moneyness_K_over_S_minus_1'])}`; range "
              f"{pr['strike_over_spot_minus_1_range']}",
              f"- zero-volume rows with O=H=L=C: {pr['zero_volume_rows_with_flat_ohlc_pct']}%",
              f"- open interest: `{json.dumps(pr['open_interest'])}`; max volume in a minute: {pr['max_volume_in_a_minute']:,}",
              f"- traded-volume quantiles (units per minute): `{json.dumps(pr['traded_volume_quantiles'])}`",
              f"- realigned rows (expiry_date -> contract_expiry): `{json.dumps(pr['realigned_rows'])}`",
              f"- expiry-code rank violations: {pr['expiry_code_rank_violations'] or 'none'}",
              f"- special sessions present: `{json.dumps(s['special_sessions'])}`",
              f"- non-standard session days ({len(pr['non_standard_session_days'])}): "
              f"`{json.dumps(pr['non_standard_session_days'])}`",
              f"- timestamp alignment (option vs spot minute changes): `{json.dumps(s['lag_alignment'])}`"]
        if "spot_parity_check" in s:
            L.append(f"- consensus spot vs NSE put-call-parity forward: `{json.dumps(s['spot_parity_check'])}`")
            L.append(f"- spot consensus: `{json.dumps(s['spot_consensus'])}`")
        if "spot_join" in s:
            L.append(f"- spot join: `{json.dumps(s['spot_join'])}`")
        co = s["continuity"]
        L += ["", "### Fixed-contract continuity", "", f"`{json.dumps(co)}`", "",
              "### Hedging paths", "",
              f"Official trading days in span: {s['hedging_paths']['official_trading_days']}; missing "
              f"from data: {s['hedging_paths']['official_trading_days_missing_from_data'] or 'none'}; "
              f"special-session windows (minute index): {s['hedging_paths']['special_session_windows'] or 'none'}.",
              "",
              "`entries` = prospectively selectable at the entry minute; `complete` = retrospective: every "
              "grid point available; `broken` = entered, then a later grid point unavailable. "
              "Restricting to complete paths is survivorship selection.",
              "",
              "| H | mode | starts | entries | complete 15/30/60/daily | matched (computed) | broken after entry | "
              "full-horizon entries -> complete@15 | truncated by expiry | |log move| p50 complete vs broken |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for h, r in s["hedging_paths"].items():
            if not h.startswith("H"):
                continue
            for mode in ("observed", "fresh"):
                m = r[mode]
                cp = m["complete"]
                mv = m["abs_log_spot_move"]
                L.append(
                    f"| {h} | {mode} | {m['starts']:,} | {m['entries']:,} | "
                    f"{cp.get('15min', 0):,} / {cp.get('30min', 0):,} / {cp.get('60min', 0):,} / {cp.get('daily', 0):,} | "
                    f"{m['matched_all_four_computed']:,} | {m['broken_after_entry']:,} | "
                    f"{m['full_horizon_entries']:,} -> {m['complete_full_horizon'].get('15min', 0):,} | "
                    f"{m['truncated_by_expiry']:,} | {mv['complete']['p50']} vs {mv['broken']['p50']} |")
    L += ["", "## Cross-source physical contracts", "",
          f"`{json.dumps(c['contract_overlap'])}`", "",
          "Identity is (contract_expiry, strike, option_type), so Senthil's 2025-12-24 rows meet Rahul's "
          "2025-12-30 contracts. A physical contract seen in both sources is counted once; each "
          "source's rows remain a separate, source-labelled series of observations.",
          "", "## Futures", "", json.dumps(p["futures_data"]), "",
          "## Feasibility definitions", "", p["feasibility_definitions"], ""]
    return "\n".join(L)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
