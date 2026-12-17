"""Candidate methodological freeze for the single holdout evaluation (Phase 5A review).

Run::

    PYTHONPATH=src python -m hedging.freeze        # writes reports/hedging_development_freeze_candidate.json

The candidate manifest records everything the holdout evaluation must reproduce: protocol
version, SHA-256 of every material code, configuration and reference file, the IV configuration
digest, data boundaries, selection rules, costs, metrics, statistical method, seeds, development
result hashes and outstanding limitations.  It is **not** an authorisation: a reviewer creates
``reports/hedging_development_final.json`` (a copy of an approved candidate with
``"authorised": true`` and the reviewer's name).  :func:`verify` recomputes the hashes; the
holdout command refuses to run if any material file or the configuration changed since the
authorised manifest (:mod:`hedging.holdout`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from . import engine, inference, stats
from .experiment import IV_DIGEST, OUT, PROTOCOL_VERSION, RV_LOOKBACK_DAYS, RV_STEP_MIN, config
from .guard import HOLDOUT_START
from .market import MAX_RANK_LOADED, official_trading_days

REPO_ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = REPO_ROOT / "reports/hedging_development_freeze_candidate.json"
MANIFEST_VERSION = "hedging-freeze-v1"
#: files whose content defines the holdout computation (code, protocol, reference inputs)
MATERIAL = (
    "src/hedging/__init__.py", "src/hedging/guard.py", "src/hedging/market.py", "src/hedging/engine.py",
    "src/hedging/ledger.py", "src/hedging/experiment.py", "src/hedging/stats.py", "src/hedging/inference.py",
    "src/hedging/holdout.py", "src/hedging/freeze.py",
    "src/data/hedging_feasibility.py", "src/data/quality.py", "src/data/canonical_store.py",
    "src/data/dataset_profile.py", "src/iv/rates.py", "src/iv/build.py", "src/iv/review.py",
    "reports/phase5_protocol.md",
    "data/reference/rbi_tbill_auctions.csv", "data/reference/nse_fo_trading_holidays.csv",
    "data/reference/nse_udiff_provenance.csv",
)
DEV_RESULTS = ("reports/hedging_development.json", "reports/hedging_review.json",
               "reports/hedging_reconciliation.json", "reports/hedging_synthetic.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_config() -> dict:
    """Every constant the holdout statistics depend on (hashed as one canonical JSON string)."""
    return {"experiment": config(), "max_rank_loaded": MAX_RANK_LOADED,
            "rv": {"lookback_days": RV_LOOKBACK_DAYS, "step_min": RV_STEP_MIN},
            "costs_bp_one_way_index": list(stats.COSTS_BP), "option_costs_per_side": list(stats.OPTION_COSTS),
            "bootstrap": {"reps": stats.REPS, "seed": stats.SEED, "block_rule": "max(5, 2H) distinct entry dates"},
            "pairs": [list(p) for p in stats.PAIRS], "es_min_n": stats.ES_MIN_N,
            "premium_floor": stats.PREMIUM_FLOOR, "small_n": stats.SMALL_N,
            "multiplicity": {"reps": inference.B, "blocks": list(inference.BLOCKS),
                             "primary_block": inference.PRIMARY_BLOCK, "seed": inference.SEED,
                             "alpha": inference.ALPHA, "families": [list(f) for f in inference.FAMILIES]},
            "iv_config_digest": IV_DIGEST}


def config_hash(cfg: dict | None = None) -> str:
    blob = json.dumps(cfg or frozen_config(), sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def material_hashes() -> dict[str, str]:
    return {f: sha256(REPO_ROOT / f) for f in MATERIAL}


HOLDOUT_PLAN = {
    "sample": "Rahul trade dates 2026-04-01 .. 2026-07-24 (official NSE days); entries on every holdout "
              "day with the frozen selection rule; paths planned on the holdout calendar; paths whose "
              "planned exit is after 2026-07-24 are excluded (sample end); development days are never "
              "re-entered",
    "primary_cells": "ATM, baseline exit rule, CE and PE, H = 1, 2, 3, 5 (8 cells), expiry ranks pooled",
    "primary_metric": "SD of discounted terminal P&L per option unit (index points), completed paths, "
                      "strategies matched on identical paths",
    "primary_comparisons": [
        "SD(60min) - SD(static), gross", "SD(30min) - SD(60min), gross", "SD(15min) - SD(30min), gross",
        "net RMSE(15min) - net RMSE(30min) at 5 bp and at 10 bp"],
    "secondary": ["all 6 cost scenarios (0, 0.5, 1, 2, 5, 10 bp) for every strategy", "break-even costs "
                  "(RMSE, SD, mean) with paired block-bootstrap intervals", "HE, ES5, mean, RMSE, turnover",
                  "OTM/ITM cells", "E2 exit rule", "full-horizon subset", "sensitivities (delta variants, "
                  "financing, carry, IV fallback, option costs)", "attrition and survivorship tables"],
    "statistics": "paired moving-block bootstrap over distinct entry dates with common draws across cells, "
                  "block 10 trading days (sensitivity 5 and 20), B = 10,000, seed 20261217; null-centred "
                  "studentised two-sided p-values; Holm within each primary family (8 cells); Romano-Wolf "
                  "step-down max-T as sensitivity; percentile 95% intervals; per-cell intervals of the "
                  "frozen design (block max(5, 2H), 2,000 replicates) also reported",
    "interpretation": [
        "A comparison is called a reduction (increase) in a cell only if its Holm-adjusted p < 0.05 "
        "with a negative (positive) difference; otherwise it is 'not distinguishable', which is not "
        "evidence of equivalence.",
        "A development finding is called replicated if the point estimate has the development sign in "
        "at least 6 of the 8 primary cells and at least 4 of the 8 are Holm-significant in that "
        "direction; contradicted if at least 4 are Holm-significant in the opposite direction; "
        "otherwise inconclusive.",
        "No single 'winning' frequency or cost rate is selected; results are reported for every cost "
        "scenario. The holdout has 78 trading days (about 8 independent 10-day blocks): low power is "
        "expected and stated.",
        "The holdout is evaluated once; no method, parameter, filter or exclusion is changed after any "
        "holdout statistic is seen; any deviation is reported with the fact that holdout results were seen."],
}

LIMITATIONS = [
    "Theoretical fractional index hedge at the observed minute spot (no futures in the data); not executable.",
    "Option fills at the last-trade close of a traded minute bar (no quotes, no spreads); option costs are "
    "level shifts only.",
    "Hedge costs are hypothetical one-way bp scenarios, not calibrated NSE charges or impact.",
    "Financing at the 91-day T-bill rate (flat below 91 days); no dividends in the baseline.",
    "Completed paths only: broken paths (Rahul 14% of initiated) have unidentified P&L; completion depends on "
    "the realised move, so completed-path statistics are conditional on survival.",
    "Cells are strongly dependent (CE and PE at one strike are near replicas once hedged; horizons overlap); "
    "48 cells are not 48 independent tests.",
    "Senthil 2024 and Rahul 2025-26 differ in period and vendor; source and period effects are confounded.",
    "Intraday hedging benefits beyond 30 minutes are not distinguishable from zero on development data; "
    "multi-day results are dominated by overnight gaps that intraday rebalancing cannot hedge.",
    "Holdout: 78 days, partially exposed for data-quality checks before Phase 5 (protocol section 1).",
]


def build() -> dict:
    dev_days = {s: official_trading_days(s) for s in ("rahul", "senthil")}
    hold_days = official_trading_days("rahul", period="holdout")          # calendar dates only
    cfg = frozen_config()
    res_hashes = {f: sha256(REPO_ROOT / f) for f in DEV_RESULTS if (REPO_ROOT / f).exists()}
    for s in ("rahul", "senthil"):
        for f in ("paths.parquet", "results.parquet", "run.json"):
            p = OUT / s / f
            if p.exists():
                res_hashes[f"data/derived/hedging/{s}/{f} (local, git-ignored)"] = sha256(p)
    return {
        "manifest_version": MANIFEST_VERSION,
        "status": "CANDIDATE for independent review - NOT an authorisation to evaluate the holdout",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": sha256(REPO_ROOT / "reports/phase5_protocol.md"),
        "material_hashes": material_hashes(),
        "config": cfg,
        "config_hash": config_hash(cfg),
        "iv_config_digest": IV_DIGEST,
        "data_boundaries": {
            "holdout_start": HOLDOUT_START.isoformat(),
            "development": {s: {"first": d[0].isoformat(), "last": d[-1].isoformat(), "official_days": len(d)}
                            for s, d in dev_days.items()},
            "holdout": {"source": "rahul", "first": hold_days[0].isoformat(), "last": hold_days[-1].isoformat(),
                        "official_days": len(hold_days)},
            "max_development_exit_date": _max_exit()},
        "selection_rules": {
            "entry": "first in-session 15-minute grid point (09:15 bar; decision at its end); expiry ranks 1-3 "
                     "by point-in-time expiry among contracts observed at that bar; ATM = strike nearest the "
                     "entry-bar spot (ties: lower strike); OTM/ITM = nearest S(1 +/- 1%) strictly on its side",
            "initiation": "eligible IV within 15 minutes and an option+spot execution bar within 1-5 minutes",
            "boundary": "paths whose planned days cross 2026-04-01 or the source's last official day are "
                        "excluded at selection",
            "exit": "15:15 decision of the H-th official day or the expiry day; liquidation at the first "
                    "traded option bar within 1-5 minutes, else broken (no P&L)",
            "e2": "sensitivity: exit when |K/S - 1| > 1.5% at a 15-minute decision"},
        "transaction_costs": {"index_hedge_bp_one_way": list(stats.COSTS_BP),
                              "units": "bp of |dh| S per hedge trade incl. initial hedge and final unwind; "
                                       "financed to the exit; break-even rates are one-way bp",
                              "option_per_side_fraction_of_premium": list(stats.OPTION_COSTS)},
        "metrics": {"primary": "SD of discounted terminal P&L per option unit (index points), completed, "
                               "matched", "secondary": ["mean", "median", "RMSE", "MAE", "p5", "p95",
                                                         "ES5 (n >= 200)", "HE", "trades", "missed rebalances",
                                                         "turnover", "cost", "break-even costs"]},
        "statistical_methodology": HOLDOUT_PLAN["statistics"],
        "random_seeds": {"bootstrap": stats.SEED, "multiplicity": inference.SEED, "reconciliation": 20261217,
                         "synthetic": 20261217},
        "development_result_hashes": res_hashes,
        "holdout_plan": HOLDOUT_PLAN,
        "outstanding_limitations": LIMITATIONS,
        "authorisation": {"authorised": False, "reviewer": None, "date": None,
                          "instructions": "A reviewer who approves this candidate copies it to "
                                          "reports/hedging_development_final.json, sets authorised = true, "
                                          "reviewer and date, and commits it. Any later change to a material "
                                          "file or the configuration invalidates the authorisation."},
    }


def _max_exit() -> str | None:
    p = REPO_ROOT / "reports/hedging_development.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return max(v.get("max_exit_date", "") for v in d.get("sources", {}).values()) or None


def verify(manifest: dict) -> list[str]:
    """Differences between a manifest and the current repository (empty list = unchanged)."""
    problems = []
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        problems.append(f"manifest version {manifest.get('manifest_version')} != {MANIFEST_VERSION}")
    current = material_hashes()
    for f, h in (manifest.get("material_hashes") or {}).items():
        if current.get(f) != h:
            problems.append(f"material file changed since the freeze: {f}")
    for f in set(current) - set(manifest.get("material_hashes") or {}):
        problems.append(f"material file not covered by the manifest: {f}")
    if manifest.get("config_hash") != config_hash():
        problems.append("frozen configuration changed since the freeze (config_hash)")
    if manifest.get("iv_config_digest") != IV_DIGEST:
        problems.append("IV configuration digest differs")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=CANDIDATE)
    a = ap.parse_args(argv)
    m = build()
    a.out.write_text(json.dumps(m, indent=1, default=str) + "\n")
    print(f"wrote {a.out}: config_hash {m['config_hash'][:16]}, {len(m['material_hashes'])} material files")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
