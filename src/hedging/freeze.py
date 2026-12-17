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

from datetime import date

from . import engine, inference, replication, stats
from .experiment import (IV_DIGEST, OUT, PATH_SCHEMA, PROTOCOL_VERSION, RESULT_SCHEMA, RV_LOOKBACK_DAYS,
                         RV_STEP_MIN, config)
from .jsonio import loads_strict, write_json
from .guard import HOLDOUT_START
from .market import MAX_RANK_LOADED, official_trading_days

REPO_ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = REPO_ROOT / "reports/hedging_development_freeze_candidate.json"
MANIFEST_VERSION = "hedging-freeze-v2"
#: files whose content defines the holdout computation: the full import closure of
#: ``hedging.holdout`` (checked by a test in a fresh interpreter), the protocol and every reference
#: input those modules read.
MATERIAL = (
    "src/hedging/__init__.py", "src/hedging/guard.py", "src/hedging/market.py", "src/hedging/engine.py",
    "src/hedging/ledger.py", "src/hedging/experiment.py", "src/hedging/stats.py", "src/hedging/inference.py",
    "src/hedging/replication.py", "src/hedging/review.py", "src/hedging/jsonio.py",
    "src/hedging/holdout.py", "src/hedging/freeze.py",
    "src/data/__init__.py", "src/data/hedging_feasibility.py", "src/data/quality.py", "src/data/canonical_store.py",
    "src/data/dataset_profile.py", "src/data/errors.py", "src/data/expiry_calendar.py", "src/data/schema.py",
    "src/data/timeutils.py",
    "src/iv/__init__.py", "src/iv/rates.py", "src/iv/build.py", "src/iv/review.py", "src/iv/analysis.py",
    "src/iv/delta.py", "src/iv/forwards.py", "src/iv/solver.py",
    "src/pricing/__init__.py", "src/pricing/black_scholes.py", "src/pricing/conventions.py", "src/pricing/greeks.py",
    "reports/phase5_protocol.md",
    "data/reference/rbi_tbill_auctions.csv", "data/reference/bis_policy_rate_in.csv",
    "data/reference/nse_fo_trading_holidays.csv", "data/reference/nse_udiff_provenance.csv",
    "data/reference/nifty_expiries.csv", "data/reference/nifty_expiry_coverage.csv",
    "data/reference/nse_expiry_listings.csv",
)
#: local (git-ignored) data manifests the holdout run depends on; required when ``require_local``
LOCAL_DATA_MANIFESTS = ("data/processed/rahul/_manifest.json", "data/derived/iv/rahul/_manifest.json",
                        "data/processed/senthil/_manifest.json", "data/derived/iv/senthil/_manifest.json")
#: fields an authorised final manifest may differ in from the reviewed candidate
PERMITTED_FINAL_CHANGES = ("authorisation", "status")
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
            "iv_config_digest": IV_DIGEST,
            "holdout_inference": {"source": inference.HOLDOUT_SOURCE,
                                  "primary_families": list(inference.HOLDOUT_PRIMARY_FAMILIES),
                                  "planned_cells": [list(c) for c in inference.HOLDOUT_CELLS],
                                  "min_paths": inference.MIN_PATHS, "min_valid_share": inference.MIN_VALID_SHARE,
                                  "se_tol": inference.SE_TOL, "seed_offsets": inference.HOLDOUT_SEED_OFFSET},
            "replication": {"min_agree": replication.MIN_AGREE, "min_significant": replication.MIN_SIGNIFICANT,
                            "planned_cells": replication.PLANNED_CELLS, "alpha": inference.ALPHA},
            "parquet_schemas": {"paths": str(PATH_SCHEMA), "results": str(RESULT_SCHEMA)}}


def config_hash(cfg: dict | None = None) -> str:
    blob = json.dumps(cfg or frozen_config(), sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def _canon(obj):
    """JSON-normalised form (tuples -> lists, dates -> str) for comparisons with a loaded manifest."""
    return json.loads(json.dumps(obj, default=str))


def material_hashes(root: Path = REPO_ROOT) -> dict[str, str]:
    return {f: sha256(root / f) for f in MATERIAL if (root / f).exists()}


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
    "Beyond hourly rebalancing, gains are not distinguishable from zero on development data after multiplicity "
    "control (60 -> 30 min: 0 of 48 cells Holm-significant; 30 -> 15 min: none). Multi-day hedged variance is "
    "mostly implied-volatility changes (vega term 33-55%) and intraday gamma/theta; overnight segments carry "
    "17-41% (the synthetic model's overnight floor is only partly supported).",
    "Holdout: 78 days, partially exposed for data-quality checks before Phase 5 (protocol section 1).",
]


LOCAL_TAG = " (local, git-ignored)"


def data_boundaries(root: Path = REPO_ROOT) -> dict:
    dev_days = {s: official_trading_days(s) for s in ("rahul", "senthil")}
    hold_days = official_trading_days("rahul", period="holdout")          # calendar dates only
    return {"holdout_start": HOLDOUT_START.isoformat(),
            "development": {s: {"first": d[0].isoformat(), "last": d[-1].isoformat(), "official_days": len(d)}
                            for s, d in dev_days.items()},
            "holdout": {"source": "rahul", "first": hold_days[0].isoformat(), "last": hold_days[-1].isoformat(),
                        "official_days": len(hold_days)},
            "max_development_exit_date": _max_exit(root)}


def replication_reference(root: Path = REPO_ROOT) -> dict:
    """Unrounded Rahul ATM development differences used to score holdout replication."""
    dev = loads_strict((root / "reports/hedging_development.json").read_text())
    return {fam: [{"horizon": h, "option_type": ot, "development_diff": d}
                  for (h, ot), d in replication.development_reference(dev, fam).items()]
            for fam in inference.HOLDOUT_PRIMARY_FAMILIES}


def result_hashes(root: Path = REPO_ROOT) -> dict:
    out = {f: sha256(root / f) for f in DEV_RESULTS if (root / f).exists()}
    for s in ("rahul", "senthil"):
        for f in ("paths.parquet", "results.parquet", "run.json"):
            p = root / "data/derived/hedging" / s / f
            if p.exists():
                out[f"data/derived/hedging/{s}/{f}{LOCAL_TAG}"] = sha256(p)
    for f in LOCAL_DATA_MANIFESTS:
        if (root / f).exists():
            out[f + LOCAL_TAG] = sha256(root / f)
    return out


def build() -> dict:
    """The candidate manifest in its JSON-canonical form (identical to the manifest read back from disk)."""
    cfg = frozen_config()
    return _canon({
        "manifest_version": MANIFEST_VERSION,
        "status": "CANDIDATE for independent review - NOT an authorisation to evaluate the holdout",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": sha256(REPO_ROOT / "reports/phase5_protocol.md"),
        "material_list": list(MATERIAL),
        "material_hashes": material_hashes(),
        "config": cfg,
        "config_hash": config_hash(cfg),
        "iv_config_digest": IV_DIGEST,
        "data_boundaries": data_boundaries(),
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
        "development_result_hashes": result_hashes(),
        "replication_reference": replication_reference(),
        "holdout_plan": HOLDOUT_PLAN,
        "outstanding_limitations": LIMITATIONS,
        "authorisation": {"authorised": False, "reviewer": None, "date": None,
                          "instructions": "A reviewer who approves this candidate copies it unchanged to "
                                          "reports/hedging_development_final.json and edits ONLY this block "
                                          "(authorised = true, reviewer = name, date = YYYY-MM-DD) and the "
                                          "status line, then commits it. Any other difference from the "
                                          "candidate, or any later change to a material file, result, "
                                          "configuration or data boundary, is refused by hedging.holdout."},
    })


def _max_exit(root: Path = REPO_ROOT) -> str | None:
    p = root / "reports/hedging_development.json"
    if not p.exists():
        return None
    d = loads_strict(p.read_text())
    return max(v.get("max_exit_date", "") for v in d.get("sources", {}).values()) or None


def verify(manifest: dict, *, root: Path = REPO_ROOT, candidate: dict | None = None,
           require_authorisation: bool = False, require_local: bool = False, today: date | None = None) -> list[str]:
    """Every difference between a manifest and the repository at ``root`` (empty list = verified).

    Checks: manifest version; the material file list and every material hash; the protocol hash;
    the recorded configuration against the code's frozen configuration and against its own hash;
    the holdout plan and statistical rules; the data boundaries; the IV digest (and the local IV
    manifest's digest when ``require_local``); every committed development result hash, every local
    result hash whose file exists (local data manifests are required when ``require_local``); the
    replication reference against the development results.  With ``candidate``: the manifest must
    equal the reviewed candidate except :data:`PERMITTED_FINAL_CHANGES`.  With
    ``require_authorisation``: ``authorised`` is true, a reviewer name is given and the date is a
    valid ISO date between the candidate's creation date and today.
    """
    problems = []
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        problems.append(f"manifest version {manifest.get('manifest_version')} != {MANIFEST_VERSION}")
    if list(manifest.get("material_list") or []) != list(MATERIAL):
        problems.append("material file list differs from the code's MATERIAL list")
    recorded = manifest.get("material_hashes") or {}
    for f in MATERIAL:
        if not (root / f).exists():
            problems.append(f"material file missing: {f}")
        elif recorded.get(f) != sha256(root / f):
            problems.append(f"material file changed since the freeze: {f}")
    for f in set(recorded) - set(MATERIAL):
        problems.append(f"manifest hashes a file outside MATERIAL: {f}")
    proto = root / "reports/phase5_protocol.md"
    if not proto.exists() or manifest.get("protocol_sha256") != sha256(proto):
        problems.append("protocol hash differs")
    cfg = manifest.get("config")
    if cfg != _canon(frozen_config()):
        problems.append("recorded configuration differs from the code's frozen configuration")
    if manifest.get("config_hash") != config_hash(cfg or {}) or manifest.get("config_hash") != config_hash():
        problems.append("frozen configuration changed since the freeze (config_hash)")
    if manifest.get("holdout_plan") != _canon(HOLDOUT_PLAN):
        problems.append("holdout plan differs from the code")
    if manifest.get("statistical_methodology") != HOLDOUT_PLAN["statistics"]:
        problems.append("statistical rules differ from the holdout plan")
    if manifest.get("data_boundaries") != _canon(data_boundaries(root)):
        problems.append("data boundaries differ")
    if manifest.get("iv_config_digest") != IV_DIGEST:
        problems.append("IV configuration digest differs")
    hashes = manifest.get("development_result_hashes") or {}
    for f in DEV_RESULTS:
        if f not in hashes:
            problems.append(f"development result not recorded: {f}")
    for key, h in hashes.items():
        local = key.endswith(LOCAL_TAG)
        rel = key[:-len(LOCAL_TAG)] if local else key
        path = root / rel
        if not path.exists():
            if not local or (require_local and rel in LOCAL_DATA_MANIFESTS):
                problems.append(f"development result / input missing: {rel}")
        elif sha256(path) != h:
            problems.append(f"development result / input changed: {rel}")
    if require_local:
        for f in LOCAL_DATA_MANIFESTS:
            if f + LOCAL_TAG not in hashes:
                problems.append(f"local data manifest not recorded: {f}")
        ivm = root / "data/derived/iv/rahul/_manifest.json"
        if not ivm.exists() or json.loads(ivm.read_text()).get("config_digest") != IV_DIGEST:
            problems.append("local IV partitions do not carry the frozen digest")
    try:
        if manifest.get("replication_reference") != _canon(replication_reference(root)):
            problems.append("replication reference differs from the development results")
    except (OSError, KeyError, ValueError) as exc:
        problems.append(f"replication reference cannot be recomputed: {exc}")
    if candidate is not None:
        keys = (set(candidate) | set(manifest)) - set(PERMITTED_FINAL_CHANGES)
        for k in sorted(keys):
            if candidate.get(k) != manifest.get(k):
                problems.append(f"final manifest differs from the reviewed candidate in '{k}'")
    if require_authorisation:
        auth = manifest.get("authorisation") or {}
        if auth.get("authorised") is not True:
            problems.append("no reviewer authorisation (authorised != true)")
        if not isinstance(auth.get("reviewer"), str) or not auth["reviewer"].strip():
            problems.append("reviewer identity missing")
        try:
            d = date.fromisoformat(str(auth.get("date")))
            created = date.fromisoformat(str(manifest.get("created_utc", ""))[:10])
            if not created <= d <= (today or date.today()):
                problems.append("authorisation date outside [candidate creation, today]")
        except ValueError:
            problems.append("authorisation date missing or not an ISO date (YYYY-MM-DD)")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=CANDIDATE)
    a = ap.parse_args(argv)
    m = build()
    write_json(a.out, m)
    print(f"wrote {a.out}: config_hash {m['config_hash'][:16]}, {len(m['material_hashes'])} material files")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
