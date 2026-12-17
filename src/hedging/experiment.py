"""Run the Phase 5A development hedging experiment (``reports/phase5_protocol.md`` §6).

Run::

    PYTHONPATH=src python -m hedging.experiment senthil rahul            # full development run
    PYTHONPATH=src python -m hedging.experiment rahul --days 5 --out data/derived/hedging_pilot

Outputs (git-ignored; detailed, per path)::

    <out>/<source>/paths.parquet     one row per (entry, horizon, exit rule): outcome and metadata
    <out>/<source>/results.parquet   one row per completed path x strategy x scenario: ledger totals
    <out>/<source>/run.json          configuration, timings, counts

Only development dates are read (:mod:`hedging.guard`); entries whose planned path crosses
2026-04-01 are recorded as ``excluded_holdout_crossing`` and never simulated.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data.canonical_store import partition_name, write_json_atomic
from data.quality import ist_minute_of_day
from iv.review import BURN_IN_DAYS, expanding_tercile

from . import engine
from .guard import HOLDOUT_START, assert_development
from .market import FIRST_MINUTE, SESSION_MINUTES, Market, official_trading_days

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "data/derived/hedging"
PROTOCOL_VERSION = "phase5_protocol.md §1-5 (frozen 2026-12-16) + §6 Phase 5A specification (2026-12-17)"
RV_LOOKBACK_DAYS = 5
RV_STEP_MIN = 5
CHUNK_DAYS = 12
RESULT_FIELDS = ("gross", "net", "discount", "option", "hedge", "carry", "financing", "turnover_units",
                 "turnover_notional", "turnover_fv", "n_trades", "scheduled", "missed",
                 *(f"missed_{r}" for r in engine.MISS_REASONS))


# Explicit, deterministic Parquet schemas (review fix: pa.Table.from_pylist infers the schema from
# the FIRST record, so a run whose first path is incomplete would silently drop later columns).
_D, _I, _F, _S, _B = pa.date32(), pa.int64(), pa.float64(), pa.string(), pa.bool_()
PATH_SCHEMA = pa.schema([
    ("source", _S), ("entry_date", _D), ("rank", _I), ("option_type", _S), ("moneyness", _S), ("strike", _F),
    ("contract_expiry", _I), ("pit_expiry", _I), ("dte_days", _I), ("entry_bar_decision", _I),
    ("spot_entry_decision", _F), ("log_moneyness_entry", _F), ("entry_exec_bar", _I), ("S0", _F), ("P0", _F),
    ("T_entry_years", _F), ("entry_iv_source", _S), ("entry_iv_age", _I), ("entry_delta", _F), ("horizon", _I),
    ("exit_rule", _S), ("planned_exit_date", _D), ("n_days", _I), ("truncated_by_expiry", _B),
    ("abs_log_move_planned", _F), ("e2_triggered", _B), ("outcome", _S), ("reason", _S), ("exit_date", _D),
    ("exit_exec_bar", _I), ("S1", _F), ("P1", _F), ("early_exit", _B), ("n_missed_15", _I), ("clean", _B),
    ("entry_id", _S), ("lagged_rv", _F), ("regime", _S)])
RESULT_KEYS = ("entry_id", "horizon", "exit_rule", "strategy", "scenario")
RESULT_INT = {"n_trades", "scheduled", "missed", *(f"missed_{r}" for r in engine.MISS_REASONS)}
RESULT_SCHEMA = pa.schema([("entry_id", _S), ("horizon", _I), ("exit_rule", _S), ("strategy", _S), ("scenario", _S)]
                          + [(f, _I if f in RESULT_INT else _F) for f in RESULT_FIELDS])


def to_table(records: list[dict], schema: pa.Schema) -> pa.Table:
    """Records -> table with an explicit schema: every schema field is present (missing -> null),
    an unknown key raises (no silent loss), types are fixed regardless of record order."""
    names = set(schema.names)
    for r in records:
        extra = set(r) - names
        if extra:
            raise ValueError(f"record has fields outside the schema: {sorted(extra)}")
    cols = {f.name: [r.get(f.name) for r in records] for f in schema}
    return pa.Table.from_pydict(cols, schema=schema)


def write_outputs(target: Path, paths: list[dict], results: list[dict]) -> tuple[pa.Table, pa.Table]:
    target.mkdir(parents=True, exist_ok=True)
    pt, rt = to_table(paths, PATH_SCHEMA), to_table(results, RESULT_SCHEMA)
    pq.write_table(pt, target / "paths.parquet", compression="zstd")
    pq.write_table(rt, target / "results.parquet", compression="zstd")
    return pt, rt


def config() -> dict:
    return {"protocol": PROTOCOL_VERSION, "holdout_start": HOLDOUT_START.isoformat(),
            "exec_window_min": engine.EXEC_WINDOW, "iv_max_age_min": engine.IV_MAX_AGE,
            "moneyness_offset": engine.MONEYNESS_OFFSET, "e2_threshold": engine.E2_THRESHOLD,
            "ranks": engine.RANKS, "horizons": engine.HORIZONS, "moneyness": engine.MONEYNESS,
            "strategies": engine.STRATEGIES, "scenarios": engine.SCENARIOS,
            "rv_lookback_days": RV_LOOKBACK_DAYS,
            "rv_step_min": RV_STEP_MIN, "regime_burn_in_days": BURN_IN_DAYS}


def simulate_days(market: Market, idx) -> tuple[list[dict], list[dict]]:
    """Every pre-specified entry (rank x type x moneyness) of the given entry-day indices, flattened."""
    paths, results = [], []
    for i in idx:
        for rank in engine.RANKS:
            for is_call in (True, False):
                for mny in engine.MONEYNESS:
                    recs = engine.simulate_entry(market, i, rank, is_call, mny)
                    entry_id = f"{market.trading_days[i]}|r{rank}|{'CE' if is_call else 'PE'}|{mny}"
                    for rec in recs:
                        p = rec["path"]
                        p["entry_id"] = entry_id
                        paths.append(p)
                        for s, by_sc in rec["results"].items():
                            for sc, res in by_sc.items():
                                results.append({"entry_id": entry_id, "horizon": p["horizon"],
                                                "exit_rule": p["exit_rule"], "strategy": s, "scenario": sc,
                                                **{f: res[f] for f in RESULT_FIELDS}})
    return paths, results


def _chunk(args) -> dict:
    source, idx, limit_days = args
    t0 = time.perf_counter()
    market = Market(source)            # development dates only (hedging.guard)
    paths, results = simulate_days(market, idx)
    return {"paths": paths, "results": results, "seconds": time.perf_counter() - t0,
            "days_loaded": market.loaded,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def daily_realised_variance(market: Market) -> dict[date, tuple[float, int]]:
    """Sum of squared 5-minute index log returns per data day (and the return count)."""
    out = {}
    for d in sorted(market.data_days):
        t = pq.read_table(market.processed / partition_name(d) / "part-00000.parquet",
                          columns=["timestamp_utc", "spot"])
        m = ist_minute_of_day(t) - FIRST_MINUTE
        s = t.column("spot").combine_chunks().fill_null(0.0).to_numpy(zero_copy_only=False)
        ok = (m >= 0) & (m < SESSION_MINUTES) & (s > 0)
        arr = np.full(SESSION_MINUTES, np.nan)
        arr[m[ok]] = s[ok]
        pts = arr[::RV_STEP_MIN]
        r = np.diff(np.log(pts))
        r = r[np.isfinite(r)]
        out[d] = (float(np.sum(r * r)), int(r.size))
    return out


def regime_labels(rv: dict[date, tuple[float, int]], trading_days: list[date]) -> dict[str, dict]:
    """Lagged RV (previous RV_LOOKBACK_DAYS data days, strictly before d) and expanding terciles."""
    data_days = sorted(rv)
    lagged = {}
    for d in trading_days:
        prev = [x for x in data_days if x < d][-RV_LOOKBACK_DAYS:]
        if len(prev) < RV_LOOKBACK_DAYS:
            continue
        var = sum(rv[x][0] for x in prev) / len(prev)
        lagged[d.isoformat()] = math.sqrt(var * 252)
    labels = expanding_tercile(lagged, [d.isoformat() for d in trading_days])
    return {d: {"lagged_rv": v, "regime": labels.get(d)} for d, v in lagged.items()}


IV_DIGEST = "25ddfcd745ff1d52"


def check_iv_digest(source: str) -> str:
    """The frozen protocol fixes the IV build (§2); refuse partitions built otherwise."""
    manifest = json.loads((Market(source).derived / "_manifest.json").read_text())
    if manifest.get("config_digest") != IV_DIGEST or not manifest.get("complete_source"):
        raise RuntimeError(f"{source}: IV partitions digest {manifest.get('config_digest')} != {IV_DIGEST}")
    return manifest["config_digest"]


def run_source(source: str, out_root: Path, *, workers: int = 4, days: int | None = None,
               start_day: date | None = None) -> dict:
    t0 = time.perf_counter()
    digest = check_iv_digest(source)
    trading = official_trading_days(source)
    assert_development(trading)
    idx = list(range(len(trading)))
    if start_day is not None:
        idx = [i for i in idx if trading[i] >= start_day]
    if days:
        idx = idx[:days]
    chunks = [(source, idx[i:i + CHUNK_DAYS], days) for i in range(0, len(idx), CHUNK_DAYS)]
    paths, results, stats = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, res in enumerate(pool.map(_chunk, chunks), 1):
            paths += res["paths"]
            results += res["results"]
            stats.append({k: res[k] for k in ("seconds", "days_loaded", "peak_rss_mb")})
            print(f"  {source}: chunk {n}/{len(chunks)} ({time.perf_counter() - t0:.0f} s, "
                  f"{len(paths):,} path rows, worker RSS {res['peak_rss_mb']:.0f} MB)", flush=True)
    sim_s = time.perf_counter() - t0
    market = Market(source)
    regimes = regime_labels(daily_realised_variance(market), trading)
    for p in paths:
        reg = regimes.get(p["entry_date"].isoformat(), {})
        p["lagged_rv"] = reg.get("lagged_rv", float("nan"))
        p["regime"] = reg.get("regime")
    target = out_root / source
    exit_dates = [p["exit_date"] for p in paths if p.get("exit_date") is not None]
    assert_development([p["entry_date"] for p in paths] + exit_dates)
    pt, rt = write_outputs(target, paths, results)
    run = {"source": source, "config": config(), "iv_config_digest": digest, "entry_days": len(idx),
           "first_entry_day": trading[idx[0]].isoformat(), "last_entry_day": trading[idx[-1]].isoformat(),
           "path_rows": pt.num_rows, "result_rows": rt.num_rows, "simulation_seconds": round(sim_s, 1),
           "total_seconds": round(time.perf_counter() - t0, 1), "workers": workers,
           "chunk_seconds_sum": round(sum(s["seconds"] for s in stats), 1),
           "max_worker_peak_rss_mb": round(max(s["peak_rss_mb"] for s in stats), 1),
           "days_loaded_sum": sum(s["days_loaded"] for s in stats),
           "bytes": {f: (target / f).stat().st_size for f in ("paths.parquet", "results.parquet")},
           "max_exit_date": max(exit_dates).isoformat() if exit_dates else None}
    write_json_atomic(target / "run.json", run)
    return run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sources", nargs="+", choices=("rahul", "senthil"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--days", type=int, help="first N entry days only (pilot)")
    parser.add_argument("--start", type=date.fromisoformat, help="first entry day (pilot)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    for s in args.sources:
        run = run_source(s, args.out, workers=args.workers, days=args.days, start_day=args.start)
        print(json.dumps(run, indent=1, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
