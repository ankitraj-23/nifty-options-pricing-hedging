"""PROTECTED: the single, future holdout evaluation (``reports/phase5_protocol.md`` §1).

**Not run in Phase 5A.**  The holdout (Rahul trade dates 2026-04-01 .. 2026-07-24) is evaluated
once, with the frozen protocol, after the development results are final and independently
reviewed.  This command refuses to run unless

1. ``--confirm-single-holdout-evaluation`` is given,
2. ``reports/hedging_development.json`` exists and records ``"holdout_evaluated": false``,
3. ``reports/hedging_development_final.json`` exists (written by the reviewer; never by this
   project) and :func:`hedging.freeze.verify` finds no problem with ``candidate`` = the committed
   ``reports/hedging_development_freeze_candidate.json``, ``require_authorisation`` and
   ``require_local``: it equals the reviewed candidate except the authorisation block and status,
   records ``authorised: true``, a reviewer and a valid date, and every material code /
   configuration / protocol / reference / development-result / data-manifest hash, the data
   boundaries, the holdout plan and the replication reference still match, and
4. no previous holdout output exists (it is evaluated once).

:func:`evaluate` then runs :func:`run_pipeline` once on the real holdout market: the same engine and
entry rules (:func:`hedging.experiment.simulate_days`) with ``allow_holdout=True``, regimes with
the same expanding terciles (development days as history), deterministic Parquet output
(:func:`hedging.experiment.write_outputs`) in ``data/derived/hedging_holdout/rahul`` and
:func:`summarise`: every frozen cell statistic (:func:`hedging.stats.run`; attrition, survivorship,
costs, break-even, scenarios, intervals), the holdout inference design (8 primary ATM cells per
family; OTM / ITM secondary; :func:`hedging.inference.analyse_holdout`), replication scores
(:mod:`hedging.replication`), the full-horizon sensitivity and a required-output checklist, into
``reports/hedging_holdout.json`` (strict JSON).  The pipeline is exercised in tests with a
synthetic market in temporary directories only.  The development code paths never pass
``allow_holdout``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_JSON = REPO_ROOT / "reports/hedging_development.json"
CANDIDATE = REPO_ROOT / "reports/hedging_development_freeze_candidate.json"
FINAL_MARKER = REPO_ROOT / "reports/hedging_development_final.json"
HOLDOUT_OUT = REPO_ROOT / "data/derived/hedging_holdout"
HOLDOUT_JSON = REPO_ROOT / "reports/hedging_holdout.json"
SOURCE = "rahul"


def preconditions(confirm: bool) -> list[str]:
    problems = []
    if not confirm:
        problems.append("missing --confirm-single-holdout-evaluation")
    if not DEV_JSON.exists():
        problems.append(f"{DEV_JSON.name} missing: development results must exist first")
    elif json.loads(DEV_JSON.read_text()).get("holdout_evaluated") is not False:
        problems.append("development report does not record holdout_evaluated = false")
    if not CANDIDATE.exists():
        problems.append(f"{CANDIDATE.name} missing: no reviewed candidate manifest")
    if not FINAL_MARKER.exists():
        problems.append(f"{FINAL_MARKER.name} missing: development results not frozen by review")
    elif CANDIDATE.exists():
        from .freeze import verify
        final = json.loads(FINAL_MARKER.read_text())
        candidate = json.loads(CANDIDATE.read_text())
        problems += verify(final, candidate=candidate, require_authorisation=True, require_local=True)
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


REQUIRED_OUTPUTS = ("eight primary ATM cells per primary family", "multiplicity-adjusted primary results",
                    "replication classification per primary family", "secondary OTM and ITM families",
                    "full-horizon sensitivity", "break-even analysis", "attrition", "survivorship",
                    "transaction-cost sensitivities", "delta and financing sensitivities", "confidence intervals")


def output_checklist(summary: dict) -> dict[str, bool]:
    """Which predefined outputs the summary contains (all must be True)."""
    from .engine import SCENARIOS
    from .inference import HOLDOUT_CELLS, HOLDOUT_PRIMARY_FAMILIES
    hi, rep = summary.get("holdout_inference", {}), summary.get("replication", {})
    cells = summary.get("sources", {}).get(SOURCE, {}).get("cells", [])
    atm = [c for c in cells if c["moneyness"] == "ATM" and c["exit_rule"] == "baseline"]
    with_stats = [c for c in atm if "strategies" in c]
    blk = str(hi.get("primary_block"))
    prim = hi.get("primary", {})
    return {
        REQUIRED_OUTPUTS[0]: all(len(prim.get(f, {}).get("by_block", {}).get(blk, {}).get("cells", []))
                                 == len(HOLDOUT_CELLS) for f in HOLDOUT_PRIMARY_FAMILIES),
        REQUIRED_OUTPUTS[1]: all(all("p_holm" in c and "p_rw" in c for c in prim[f]["by_block"][blk]["cells"])
                                 for f in HOLDOUT_PRIMARY_FAMILIES if f in prim) and bool(prim),
        REQUIRED_OUTPUTS[2]: set(rep) == set(HOLDOUT_PRIMARY_FAMILIES)
                             and all(r["classification"] in ("replicated", "contradicted", "inconclusive")
                                     for r in rep.values()),
        REQUIRED_OUTPUTS[3]: set(hi.get("secondary", {})) == {"OTM", "ITM"},
        REQUIRED_OUTPUTS[4]: bool(summary.get("full_horizon_sensitivity", {}).get("cells")),
        REQUIRED_OUTPUTS[5]: bool(with_stats) and all("break_even" in c for c in with_stats),
        REQUIRED_OUTPUTS[6]: len(atm) == 8 and all("attrition" in c for c in atm),
        REQUIRED_OUTPUTS[7]: bool(with_stats) and all("survivorship" in c for c in with_stats),
        REQUIRED_OUTPUTS[8]: bool(with_stats) and all(len(c["strategies"]["15min"]["by_cost"]) == 6 for c in with_stats),
        REQUIRED_OUTPUTS[9]: bool(with_stats) and all(set(c["scenarios"]) == set(SCENARIOS[1:]) for c in with_stats),
        REQUIRED_OUTPUTS[10]: bool(with_stats) and all("bootstrap" in c for c in with_stats),
    }


def summarise(root: Path, dev_json: dict, *, allow_holdout: bool, reps: int | None = None) -> dict:
    """Frozen statistics + holdout inference + replication + full-horizon sensitivity of ``root``."""
    from . import inference, replication, review, stats
    from .jsonio import CONVENTIONS
    res = stats.run(root, sources=(SOURCE,), allow_holdout=allow_holdout, multiplicity=False)
    paths, table = stats.load(SOURCE, root, allow_holdout=allow_holdout)
    idx, cols = stats.result_index(table)
    cells = inference.cells_for(paths, idx, cols, SOURCE, stats, planned=True)
    hi = inference.analyse_holdout(cells, **({"reps": reps} if reps else {}))
    blk = str(hi["primary_block"])
    res["holdout_inference"] = hi
    res["replication"] = {fam: replication.score(fam, hi["primary"][fam]["by_block"][blk]["cells"],
                                                 replication.development_reference(dev_json, fam))
                          for fam in inference.HOLDOUT_PRIMARY_FAMILIES}
    res["full_horizon_sensitivity"] = review.horizon_sensitivity(paths, idx, cols)
    res["holdout_evaluated"] = allow_holdout
    res["json_conventions"] = CONVENTIONS
    res["required_outputs"] = output_checklist(res)
    return res


def run_pipeline(market, days, out_root: Path, report_path: Path, *, rv: dict, history_days: list,
                 dev_json: dict, allow_holdout: bool, reps: int | None = None) -> dict:
    """Simulate every entry of ``days`` on ``market``, write deterministic outputs to
    ``out_root/rahul`` and the summary to ``report_path``.  ``rv``: daily realised variance by date
    (history + evaluated days) for the lagged-volatility regimes."""
    from data.canonical_store import write_json_atomic

    from .experiment import config, regime_labels, simulate_days, write_outputs
    from .guard import assert_development
    from .jsonio import write_json
    t0 = time.perf_counter()
    paths, results = simulate_days(market, range(len(days)))
    labels = regime_labels(rv, list(history_days) + list(days))
    for p in paths:
        reg = labels.get(p["entry_date"].isoformat(), {})
        p["lagged_rv"] = reg.get("lagged_rv", float("nan"))
        p["regime"] = reg.get("regime")
    assert_development([p["entry_date"] for p in paths], allow_holdout=allow_holdout)
    target = out_root / SOURCE
    if target.exists():
        raise FileExistsError(f"{target} exists: outputs are written once")
    write_outputs(target, paths, results)
    write_json_atomic(target / "run.json", {"source": SOURCE, "period": "holdout" if allow_holdout else "test",
                                            "config": config(), "entry_days": len(days),
                                            "seconds": round(time.perf_counter() - t0, 1)})
    summary = summarise(out_root, dev_json, allow_holdout=allow_holdout, reps=reps)
    missing = [k for k, ok in summary["required_outputs"].items() if not ok]
    write_json(report_path, summary)
    if missing:
        raise RuntimeError(f"required holdout outputs missing: {missing}")
    return summary


def evaluate() -> int:  # pragma: no cover - never executed before reviewer authorisation
    import hashlib

    from .experiment import check_iv_digest, daily_realised_variance
    from .jsonio import loads_strict, write_json
    from .market import Market, official_trading_days

    check_iv_digest(SOURCE)
    days = official_trading_days(SOURCE, period="holdout")
    market = Market(SOURCE, trading_days=days, allow_holdout=True)
    dev = Market(SOURCE)
    rv = {**daily_realised_variance(dev), **daily_realised_variance(market)}
    dev_json = loads_strict(DEV_JSON.read_text())
    summary = run_pipeline(market, days, HOLDOUT_OUT, HOLDOUT_JSON, rv=rv, history_days=dev.trading_days,
                           dev_json=dev_json, allow_holdout=True)
    summary["final_manifest_sha256"] = hashlib.sha256(FINAL_MARKER.read_bytes()).hexdigest()
    write_json(HOLDOUT_JSON, summary)
    print(f"holdout evaluated once: {HOLDOUT_OUT / SOURCE}, {HOLDOUT_JSON}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
