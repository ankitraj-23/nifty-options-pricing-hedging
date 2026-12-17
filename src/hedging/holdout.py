"""PROTECTED: the single, future holdout evaluation (``reports/phase5_protocol.md`` §1).

**Not run in Phase 5A.**  The holdout (Rahul trade dates 2026-04-01 .. 2026-07-24) is evaluated
once, with the frozen protocol, after the development results are final and independently
reviewed.  This command refuses to run unless

1. ``--confirm-single-holdout-evaluation`` is given,
2. ``reports/hedging_development.json`` exists and records ``"holdout_evaluated": false``,
3. ``reports/hedging_development_final.json`` exists (written by the reviewer when the development
   results are frozen; Phase 5A does not create it) and records ``"authorised": true``,
4. every material code / configuration / reference hash in that file equals the current
   repository (:func:`hedging.freeze.verify`): any change after the authorisation is refused, and
5. no previous holdout output exists (it is evaluated once).

It then runs the same engine and the same entry rules (:func:`hedging.experiment.simulate_days`)
on the holdout trade dates with ``allow_holdout=True``, labels regimes with the same expanding
terciles (development days as history), writes ``data/derived/hedging_holdout/rahul`` and the
aggregate ``reports/hedging_holdout.json`` with the frozen statistics (:func:`hedging.stats.run`).
The development code paths never pass ``allow_holdout``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_JSON = REPO_ROOT / "reports/hedging_development.json"
FINAL_MARKER = REPO_ROOT / "reports/hedging_development_final.json"
HOLDOUT_OUT = REPO_ROOT / "data/derived/hedging_holdout"
HOLDOUT_JSON = REPO_ROOT / "reports/hedging_holdout.json"


def preconditions(confirm: bool) -> list[str]:
    problems = []
    if not confirm:
        problems.append("missing --confirm-single-holdout-evaluation")
    if not DEV_JSON.exists():
        problems.append(f"{DEV_JSON.name} missing: development results must exist first")
    elif json.loads(DEV_JSON.read_text()).get("holdout_evaluated") is not False:
        problems.append("development report does not record holdout_evaluated = false")
    if not FINAL_MARKER.exists():
        problems.append(f"{FINAL_MARKER.name} missing: development results not frozen by review")
    else:
        from .freeze import verify
        final = json.loads(FINAL_MARKER.read_text())
        if (final.get("authorisation") or {}).get("authorised") is not True:
            problems.append(f"{FINAL_MARKER.name} does not record a reviewer authorisation")
        problems += verify(final)
    if HOLDOUT_OUT.exists() or HOLDOUT_JSON.exists():
        problems.append(f"{HOLDOUT_OUT} or {HOLDOUT_JSON.name} exists: the holdout is evaluated once only")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--confirm-single-holdout-evaluation", action="store_true")
    a = ap.parse_args(argv)
    problems = preconditions(a.confirm_single_holdout_evaluation)
    if problems:
        print("holdout evaluation refused:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    return evaluate()


def evaluate() -> int:  # pragma: no cover - never executed in Phase 5A
    import time

    import pyarrow as pa
    import pyarrow.parquet as pq

    from data.canonical_store import write_json_atomic

    from . import stats
    from .experiment import check_iv_digest, config, daily_realised_variance, regime_labels, simulate_days
    from .market import Market, official_trading_days

    t0 = time.perf_counter()
    digest = check_iv_digest("rahul")
    days = official_trading_days("rahul", period="holdout")
    market = Market("rahul", trading_days=days, allow_holdout=True)
    paths, results = simulate_days(market, range(len(days)))
    # regimes: lagged RV and expanding terciles with the development days as history (as in Phase 5A)
    dev = Market("rahul")
    rv = {**daily_realised_variance(dev), **daily_realised_variance(market)}
    labels = regime_labels(rv, dev.trading_days + days)
    for p in paths:
        reg = labels.get(p["entry_date"].isoformat(), {})
        p["lagged_rv"] = reg.get("lagged_rv", float("nan"))
        p["regime"] = reg.get("regime")
    target = HOLDOUT_OUT / "rahul"
    target.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(paths), target / "paths.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(results), target / "results.parquet", compression="zstd")
    write_json_atomic(target / "run.json", {"source": "rahul", "period": "holdout", "config": config(),
                                            "iv_config_digest": digest, "entry_days": len(days),
                                            "seconds": round(time.perf_counter() - t0, 1)})
    res = stats.run(HOLDOUT_OUT, sources=("rahul",), allow_holdout=True)
    res["holdout_evaluated"] = True
    res["final_manifest_sha256"] = __import__("hashlib").sha256(FINAL_MARKER.read_bytes()).hexdigest()
    HOLDOUT_JSON.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(f"holdout evaluated once: {target}, {HOLDOUT_JSON}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
