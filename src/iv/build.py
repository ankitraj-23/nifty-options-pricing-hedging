"""Build historical implied-volatility partitions from the canonical stores.

Run::

    PYTHONPATH=src python -m iv.build senthil rahul            # resumable, 8 workers
    PYTHONPATH=src python -m iv.build rahul --limit 5 --force  # benchmark / rerun a subset

Output (git-ignored, never mixed with the canonical stores)::

    data/derived/iv/<source>/trade_date=YYYY-MM-DD/part-00000.parquet
    data/derived/iv/<source>/_stats/trade_date=YYYY-MM-DD.json   per-partition reconciliation
    data/derived/iv/<source>/_manifest.json                      written last

One output row per ``iv_candidate`` row of the canonical store (the quality
flags of :mod:`data.quality`), keyed by the canonical identity
``(source, timestamp_utc, contract_expiry, strike, option_type)`` plus the
point-in-time ``expiry_date`` used for pricing.  The canonical store is only
read.

Point-in-time information (what a backtest may use, and when)
-------------------------------------------------------------
* Valuation instant ``available_at = timestamp_utc + 1 minute``: bars are
  start-labelled, so the close, the matched-pair forward of that minute and the
  IV are all known only when the bar ends.  ``T`` runs from that instant to the
  point-in-time expiry instant (15:30 IST convention).
* Rate: T-bill cut-offs released strictly before the trade date
  (:mod:`iv.rates`).  Forward: same-minute matched pairs only, leave-one-strike-out
  (:mod:`iv.forwards`); never another minute.  Nothing later than
  ``available_at`` enters any column except the retrospective identity column
  ``contract_expiry`` (used only for joins).

Final status (mutually exclusive, first failing rule; ``FINAL_STATUS``)
----------------------------------------------------------------------
``zero_maturity`` (T = 0: expiry-day 15:29 bar) -> ``missing_rate`` ->
``no_forward`` (fewer than MIN_PAIRS matched pairs after excluding the
target strike) -> ``dispersed_forward`` -> ``below_lower_bound`` ->
``above_upper_bound`` -> ``outside_bracket`` -> ``numerical_failure`` (no
convergence) -> ``vega_too_small`` (root found but sigma not determined at
float64 precision) -> ``poorly_identified`` (half-tick IV interval wider than
``iv_width_max`` or unbounded) -> ``forward_sensitive`` (the IV change implied by
the forward's own uncertainty exceeds ``iv_fwd_max``) -> ``reliable``.

Forward-induced IV uncertainty (added after the pre-commit review): with
``dV/dF = D * delta_fwd``, an error ``dF`` in the parity forward moves the IV by
``D |delta_fwd| dF / vega``.  ``dF = max(half the cross-strike pair range,
one tick)`` -- a deliberately conservative proxy (the median's error is
smaller than half the range).  It matters for deep in-the-money options near
expiry, whose price is almost all forward and almost no volatility.

IVs are computed for every row with a forward value (including dispersed
forwards) so threshold sensitivity can be studied from the stored columns;
only ``reliable`` rows are used for the volatility analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import ndtr

from data.canonical_store import list_partitions, partition_name, partition_trade_date, write_json_atomic
from data.quality import flags
from pricing.conventions import BAR_LENGTH, NIFTY_TICK, SECONDS_PER_YEAR, seconds_to_expiry_utc

from . import forwards as fw
from .rates import TbillCurve
from .solver import STATUS, implied_vol

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = REPO_ROOT / "data/processed"
DERIVED = REPO_ROOT / "data/derived/iv"
FORMAT_VERSION = "iv-parquet-v2"

FINAL_STATUS = {
    "reliable": 0,
    "zero_maturity": 1,
    "missing_rate": 2,
    "no_forward": 3,
    "dispersed_forward": 4,
    "below_lower_bound": 5,
    "above_upper_bound": 6,
    "outside_bracket": 7,
    "numerical_failure": 8,
    "vega_too_small": 9,
    "poorly_identified": 10,
    "forward_sensitive": 11,
}
FINAL_STATUS_NAMES = {v: k for k, v in FINAL_STATUS.items()}

#: Inputs whose content determines the output besides the canonical partition.
CODE_FILES = tuple(Path(__file__).resolve().parent / name for name in
                   ("build.py", "solver.py", "forwards.py", "rates.py")) + (
    REPO_ROOT / "data/reference/rbi_tbill_auctions.csv",
    REPO_ROOT / "src/pricing/black_scholes.py", REPO_ROOT / "src/pricing/greeks.py",
    REPO_ROOT / "src/pricing/conventions.py", REPO_ROOT / "src/data/quality.py")

READ_COLUMNS = ["timestamp_utc", "trade_date", "expiry_date", "contract_expiry", "strike",
                "option_type", "open", "high", "low", "close", "volume", "spot",
                "meta_source_spot", "meta_source_iv", "source"]


@dataclass(frozen=True)
class Config:
    """Every threshold that changes the output (hashed into the manifest)."""

    n_pairs: int = fw.N_PAIRS
    min_pairs: int = fw.MIN_PAIRS
    max_spread: float = fw.MAX_SPREAD
    half_tick: float = NIFTY_TICK / 2
    #: Economic identifiability: full width of the IV interval implied by a
    #: +/- half-tick price change (decimal vol; 0.01 = 1 vol point).
    iv_width_max: float = 0.01
    #: Forward-induced IV uncertainty limit (decimal vol), see the module docstring.
    iv_fwd_max: float = 0.01
    leave_one_out: bool = True
    rate_source: str = "rbi_tbill_cutoff"

    def digest(self) -> str:
        """Hash of the thresholds, the output format, the code and the rate inputs.

        A partition is reused on a rerun only if its recorded digest matches, so
        changing any of these recomputes it (safe resumption).
        """
        h = hashlib.sha256(json.dumps({"format": FORMAT_VERSION, **asdict(self)},
                                      sort_keys=True).encode())
        for path in CODE_FILES:
            h.update(path.read_bytes())
        return h.hexdigest()[:16]


def _np(t: pa.Table, name: str) -> np.ndarray:
    return t.column(name).combine_chunks().to_numpy(zero_copy_only=False)


def half_tick_interval(price, F, K, T, D, is_call, iv, h):
    """IV at ``price - h`` and ``price + h`` (warm-started at ``iv``).

    The lower end is 0 when ``price - h`` is at or below the no-arbitrage lower
    bound (any volatility down to zero is consistent with the quote); the upper
    end is +inf when ``price + h`` reaches the upper bound.  NaN marks a solve
    that failed for another reason.
    """
    lo = implied_vol(price - h, F, K, T, D, is_call, sigma0=iv)
    hi = implied_vol(price + h, F, K, T, D, is_call, sigma0=iv)
    iv_lo = np.where(lo["status"] == STATUS["converged"], lo["iv"], np.nan)
    at_floor = ((lo["status"] == STATUS["below_lower_bound"])
                | (lo["status"] == STATUS["below_bracket"])
                | ((lo["status"] == STATUS["invalid_input"]) & (price - h <= 0)))
    iv_lo = np.where(at_floor, 0.0, iv_lo)
    iv_hi = np.where(hi["status"] == STATUS["converged"], hi["iv"], np.nan)
    iv_hi = np.where((hi["status"] == STATUS["above_upper_bound"])
                     | (hi["status"] == STATUS["above_bracket"]), np.inf, iv_hi)
    return iv_lo, iv_hi


def process_table(t: pa.Table, trade_day: date, curve, cfg: Config) -> tuple[pa.Table, dict]:
    """IV rows and reconciliation counts for one partition's canonical rows."""
    f = flags(t)
    cand = f["iv_candidate"]
    stats = {"canonical_rows": t.num_rows, "iv_candidates": int(cand.sum())}
    t = t.filter(pa.array(cand))
    n = t.num_rows
    labels = _np(t, "timestamp_utc").astype("datetime64[us]")
    valuation = labels + np.timedelta64(BAR_LENGTH)
    expiry = _np(t, "expiry_date").astype("datetime64[D]")
    secs = seconds_to_expiry_utc(valuation, expiry) if n else np.zeros(0)
    if (secs < 0).any():
        raise AssertionError(f"{trade_day}: iv_candidate valued after expiry")
    T = secs / SECONDS_PER_YEAR
    strike = _np(t, "strike")
    is_call = _np(t, "option_type") == "CE"
    close = _np(t, "close")
    spot = _np(t, "spot")
    ts_min = labels.astype("datetime64[m]").astype(np.int64)
    ex_day = expiry.astype(np.int64)
    final = np.full(n, -1, dtype=np.int8)

    def mark(mask, name):
        sel = mask & (final == -1)
        final[sel] = FINAL_STATUS[name]

    mark(T <= 0, "zero_maturity")
    snap = curve.on(trade_day)
    rate = np.full(n, np.nan)
    disc = np.full(n, np.nan)
    age = -1
    if snap is None or not snap.usable:
        mark(np.ones(n, bool), "missing_rate")
    else:
        rate = snap.rate(T)
        disc = np.exp(-rate * T)
        age = snap.max_age_days
    live = final == -1

    # Forwards from same-minute matched pairs among live rows.
    li = np.flatnonzero(live)
    pairs = fw.match_pairs(ts_min[li], ex_day[li], strike[li], is_call[li], close[li], spot[li])
    key_rows = fw.group_key(ts_min[li], ex_day[li])
    order = np.argsort(key_rows, kind="stable")
    pair_key = fw.group_key(pairs["ts"], pairs["expiry"])
    pos = order[np.searchsorted(key_rows[order], pair_key)]
    groups = fw.estimate(pairs, disc[li][pos], cfg.n_pairs)
    loo = fw.leave_one_out(groups)
    a = fw.assign(ts_min[li], ex_day[li], strike[li], groups, loo,
                  min_pairs=cfg.min_pairs, max_spread=cfg.max_spread,
                  leave_one_out=cfg.leave_one_out)
    fwd_used = np.full(n, np.nan)
    fwd_all = np.full(n, np.nan)
    n_pairs = np.zeros(n, np.int16)
    spread = np.full(n, np.nan)
    in_pairs = np.zeros(n, bool)
    fstat = np.full(n, -1, np.int8)
    fwd_used[li] = a["forward_loo_raw"]
    fwd_all[li], n_pairs[li], spread[li] = a["forward_all"], a["n_pairs"], a["spread"]
    in_pairs[li], fstat[li] = a["target_in_pairs"], a["status"]
    mark(live & (fstat == fw.FORWARD_STATUS["too_few_pairs"]), "no_forward")
    mark(live & (fstat == fw.FORWARD_STATUS["dispersed"]), "dispersed_forward")

    # Solve wherever a forward value exists (dispersed forwards included, for sensitivity).
    solve = live & (n_pairs >= cfg.min_pairs) & np.isfinite(fwd_used)
    si = np.flatnonzero(solve)
    iv = np.full(n, np.nan)
    sstat = np.full(n, -1, np.int8)
    method = np.zeros(n, np.int8)
    iters = np.zeros(n, np.int16)
    resid = np.full(n, np.nan)
    vega = np.full(n, np.nan)
    iv_lo = np.full(n, np.nan)
    iv_hi = np.full(n, np.nan)
    if si.size:
        out = implied_vol(close[si], fwd_used[si], strike[si], T[si], disc[si], is_call[si])
        iv[si], sstat[si], method[si] = out["iv"], out["status"], out["method"]
        iters[si], resid[si], vega[si] = out["iterations"], out["residual"], out["vega"]
        ok = np.flatnonzero(out["status"] == STATUS["converged"])
        j = si[ok]
        iv_lo[j], iv_hi[j] = half_tick_interval(close[j], fwd_used[j], strike[j], T[j], disc[j],
                                               is_call[j], iv[j], cfg.half_tick)
    mark(solve & (sstat == STATUS["below_lower_bound"]), "below_lower_bound")
    mark(solve & (sstat == STATUS["above_upper_bound"]), "above_upper_bound")
    mark(solve & ((sstat == STATUS["below_bracket"]) | (sstat == STATUS["above_bracket"])),
         "outside_bracket")
    mark(solve & ((sstat == STATUS["not_converged"]) | (sstat == STATUS["invalid_input"])),
         "numerical_failure")
    mark(solve & (sstat == STATUS["vega_too_small"]), "vega_too_small")
    width = iv_hi - iv_lo
    mark(solve & (sstat == STATUS["converged"]) & ~(width <= cfg.iv_width_max), "poorly_identified")
    with np.errstate(invalid="ignore", divide="ignore"):
        k_used = np.log(strike / fwd_used)
        vt = iv * np.sqrt(T)
        n_d1 = ndtr(-k_used / vt + 0.5 * vt)
        abs_delta = np.where(is_call, n_d1, 1.0 - n_d1)
        d_fwd = np.maximum(0.5 * spread * fwd_used, NIFTY_TICK)
        iv_fwd_unc = disc * abs_delta * d_fwd / vega
    mark(solve & (sstat == STATUS["converged"]) & ~(iv_fwd_unc <= cfg.iv_fwd_max), "forward_sensitive")
    mark(solve & (sstat == STATUS["converged"]), "reliable")
    if (final == -1).any():
        raise AssertionError(f"{trade_day}: {int((final == -1).sum())} rows without a status")

    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.log(strike / fwd_used)
        vol_t = iv * np.sqrt(T)
        d1 = -k / vol_t + 0.5 * vol_t
        delta_fwd = np.where(is_call, ndtr(d1), ndtr(d1) - 1.0)
    out_t = pa.table({
        "source": t.column("source"),
        "timestamp_utc": t.column("timestamp_utc"),
        "available_at_utc": pa.array(valuation, pa.timestamp("us", tz="UTC")),
        "trade_date": t.column("trade_date"),
        "expiry_date": t.column("expiry_date"),
        "contract_expiry": t.column("contract_expiry"),
        "strike": t.column("strike"),
        "option_type": t.column("option_type"),
        "close": t.column("close"),
        "volume": t.column("volume"),
        "spot": t.column("spot"),
        "T": pa.array(T),
        "rate": pa.array(rate),
        "discount": pa.array(disc),
        "forward": pa.array(fwd_used),
        "forward_all": pa.array(fwd_all),
        "forward_n_pairs": pa.array(n_pairs),
        "forward_spread": pa.array(spread, pa.float32()),
        "forward_status": pa.array(fstat),
        "target_strike_excluded": pa.array(in_pairs),
        "log_moneyness": pa.array(k),
        "iv": pa.array(iv),
        "solver_status": pa.array(sstat),
        "method": pa.array(method),
        "iterations": pa.array(iters),
        "residual": pa.array(resid, pa.float32()),
        "vega": pa.array(vega, pa.float32()),
        "iv_lo_halftick": pa.array(iv_lo, pa.float32()),
        "iv_hi_halftick": pa.array(iv_hi, pa.float32()),
        "iv_fwd_uncertainty": pa.array(np.where(sstat == STATUS["converged"], iv_fwd_unc, np.nan),
                                       pa.float32()),
        "delta_fwd": pa.array(delta_fwd, pa.float32()),
        "status": pa.array(final),
        "vendor_iv_raw": t.column("meta_source_iv"),
    })
    counts = np.bincount(final, minlength=len(FINAL_STATUS))
    solved_final = [FINAL_STATUS["reliable"], FINAL_STATUS["poorly_identified"],
                    FINAL_STATUS["forward_sensitive"]]
    stats.update({
        "output_rows": n,
        "final_status": {FINAL_STATUS_NAMES[i]: int(c) for i, c in enumerate(counts)},
        # Solver methods among rows whose final status is numerically solved (reliable or
        # poorly identified); the *_all counts also include solved dispersed-forward rows.
        "newton": int(((method == 1) & np.isin(final, solved_final)).sum()),
        "brent": int(((method == 2) & np.isin(final, solved_final)).sum()),
        "newton_all": int(((method == 1) & (sstat == STATUS["converged"])).sum()),
        "brent_all": int(((method == 2) & (sstat == STATUS["converged"])).sum()),
        "solved_rows": int(si.size),
        "pairs": int(pairs["ts"].size),
        "forward_groups": int(groups["ts"].size),
        "rate_age_days": age,
        "rate_knots": None if snap is None else list(snap.knot_rates),
    })
    return out_t, stats


def output_root(source: str, root: Path | None = None) -> Path:
    return (root or DERIVED) / source


def _partition_job(args) -> dict:
    src_dir, out_root, cfg_dict = args
    cfg = Config(**cfg_dict)
    day = partition_trade_date(Path(src_dir))
    started = time.perf_counter()
    t = pq.read_table(Path(src_dir) / "part-00000.parquet", columns=READ_COLUMNS)
    read_s = time.perf_counter() - started
    if cfg.rate_source != TbillCurve.source:
        raise ValueError("the stored build uses the T-bill curve; other curves are for "
                         "in-memory sensitivity runs (iv.analysis)")
    table, stats = process_table(t, day, TbillCurve(), cfg)
    target = Path(out_root) / partition_name(day) / "part-00000.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd", compression_level=6, row_group_size=200_000)
    os.replace(tmp, target)
    stats.update({"trade_date": day.isoformat(), "config": cfg.digest(),
                  "seconds": round(time.perf_counter() - started, 3), "read_seconds": round(read_s, 3),
                  "bytes": target.stat().st_size,
                  "worker_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)})
    write_json_atomic(Path(out_root) / "_stats" / f"{partition_name(day)}.json", stats)
    return stats


def build(source: str, *, cfg: Config = Config(), workers: int = 8, limit: int | None = None,
          force: bool = False, root: Path | None = None, processed: Path | None = None) -> dict:
    """Build (or resume) one source's IV partitions and write its manifest last."""
    src_root = (processed or PROCESSED) / source
    out_root = output_root(source, root)
    parts = list_partitions(src_root)
    if limit:
        parts = parts[:limit]
    manifest = out_root / "_manifest.json"
    if manifest.exists():
        manifest.unlink()                 # a manifest certifies a finished build only
    todo, reused = [], 0
    for p in parts:
        stat_path = out_root / "_stats" / f"{p.name}.json"
        out_file = out_root / p.name / "part-00000.parquet"
        if not force and stat_path.exists() and out_file.exists():
            st = json.loads(stat_path.read_text())
            if st.get("config") == cfg.digest() and st.get("bytes") == out_file.stat().st_size:
                reused += 1
                continue
        todo.append(p)
    started = time.perf_counter()
    jobs = [(str(p), str(out_root), asdict(cfg)) for p in todo]
    done = 0
    if jobs:
        pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
        try:
            results = pool.map(_partition_job, jobs, chunksize=1) if pool else map(_partition_job, jobs)
            for _ in results:
                done += 1
                if done % 25 == 0 or done == len(jobs):
                    print(f"  {source}: {done}/{len(jobs)} partitions "
                          f"({time.perf_counter() - started:.0f} s)", flush=True)
        finally:
            if pool:
                pool.shutdown()
    wall = time.perf_counter() - started
    stats = [json.loads((out_root / "_stats" / f"{p.name}.json").read_text()) for p in parts]
    total = summarise(stats)
    total.update({"source": source, "format": FORMAT_VERSION, "config": asdict(cfg),
                  "config_digest": cfg.digest(), "partitions": len(parts),
                  "partitions_computed_this_run": len(todo), "partitions_reused": reused,
                  "wall_seconds_this_run": round(wall, 1), "workers": workers,
                  "final_status_codes": FINAL_STATUS,
                  "complete_source": limit is None})
    write_json_atomic(manifest, total)
    return total


def summarise(stats: list[dict]) -> dict:
    keys = ("canonical_rows", "iv_candidates", "output_rows", "newton", "brent", "newton_all",
            "brent_all", "solved_rows",
            "pairs", "forward_groups", "bytes")
    out = {k: int(sum(s[k] for s in stats)) for k in keys}
    out["final_status"] = {name: int(sum(s["final_status"][name] for s in stats))
                           for name in FINAL_STATUS}
    out["reconciles"] = (sum(out["final_status"].values()) == out["output_rows"]
                         == out["iv_candidates"]
                         and out["newton"] + out["brent"] == out["final_status"]["reliable"]
                         + out["final_status"]["poorly_identified"]
                         + out["final_status"]["forward_sensitive"])
    out["partition_seconds_sum"] = round(sum(s["seconds"] for s in stats), 1)
    out["max_worker_peak_rss_mb"] = max((s["worker_peak_rss_mb"] for s in stats), default=0)
    out["rate_age_days_max"] = max((s["rate_age_days"] for s in stats), default=-1)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sources", nargs="+", choices=("rahul", "senthil"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="first N partitions only (benchmark)")
    parser.add_argument("--force", action="store_true", help="recompute even if up to date")
    parser.add_argument("--root", type=Path, help=f"output root (default {DERIVED})")
    args = parser.parse_args(argv)
    for source in args.sources:
        t0 = time.perf_counter()
        m = build(source, workers=args.workers, limit=args.limit, force=args.force, root=args.root)
        print(f"{source}: {m['iv_candidates']:,} candidates -> {m['final_status']} "
              f"reconciles={m['reconciles']} ({time.perf_counter() - t0:.0f} s, "
              f"peak worker RSS {m['max_worker_peak_rss_mb']} MB)")
    print(f"parent peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB; "
          f"children {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024:.0f} MB")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
