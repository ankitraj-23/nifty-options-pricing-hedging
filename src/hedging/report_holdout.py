"""Phase 5B report: the single holdout evaluation, rendered from saved aggregate JSON only.

Run::

    PYTHONPATH=src python -m hedging.report_holdout          # writes reports/hedging_holdout.md + figures

Inputs (read-only, strict JSON; nothing else is opened):

* ``reports/hedging_holdout.json`` - the frozen holdout evaluation (written once by ``hedging.holdout``);
* ``reports/hedging_development.json`` - the Rahul development results used as replication references;
* ``reports/hedging_development_final.json`` - the reviewer authorisation manifest;
* ``reports/hedging_development_freeze_candidate.json`` - the reviewed candidate manifest.

This module is deliberately self-contained: it imports **no** other project module (no market-data
loader, engine, experiment, statistics or holdout code), never reads Parquet, raw or processed market
data, and cannot run a simulation or an evaluation.  Every number in the report is either copied
from the inputs or is an elementary function of them (ratios, differences, sums of counts, the Holm
adjustment of saved raw p-values, the replication rule applied to saved cells); each derived number
is cross-checked against the saved value where one exists (:func:`verify`).  Outputs are refused if
they would overwrite an input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "holdout": "reports/hedging_holdout.json",
    "development": "reports/hedging_development.json",
    "final": "reports/hedging_development_final.json",
    "candidate": "reports/hedging_development_freeze_candidate.json",
}
OUT_MD = "reports/hedging_holdout.md"
FIG_DIR = "reports/figures/hedging_holdout"

# ----------------------------------------------------------------------------- provenance (recorded)
FROZEN_COMMIT = "d67dd5e469f9e24f3b962ed9235641347871e2a3"          # reviewed code + candidate manifest
AUTHORISATION_COMMIT = "1b23872c031f62b2793b0e97486e573231aac1cf"   # adds the final manifest only
EXPECTED_SHA256 = {
    "reports/hedging_holdout.json": "d5a364b6d90d01fe7ce473a1f270e13ffcbb7e6aa2439c11e8c497f68b76f308",
    "reports/hedging_development_final.json": "716e73d8ecec8c88f8bcfa69471ff3f2153cf4672c8f8895e50b087302a9ba30",
    "reports/hedging_development_freeze_candidate.json":
        "e3e50e5dced8533ad1f12e9d42e2b1d488bd32ab470a5a61c078533730356886",
}

# ----------------------------------------------------------------------------- frozen design (mirrored)
# Mirrors of frozen constants (hedging.inference / hedging.stats / hedging.replication); a test checks
# that they equal the frozen modules, and :func:`verify` checks them against the saved outputs.
BASE_SEED = 20261217
HOLDOUT_REPS = 10_000
BLOCKS = (5, 10, 20)
PRIMARY_BLOCK = 10
ALPHA = 0.05
MIN_PATHS = 30
SEED_OFFSET = {"ATM": 0, "OTM": 500, "ITM": 600}
FROZEN_CELL_REPS = 2_000
MIN_AGREE, MIN_SIGNIFICANT, PLANNED = 6, 4, 8
HORIZONS = (1, 2, 3, 5)
TYPES = ("CE", "PE")
CELLS = tuple((h, ot) for h in HORIZONS for ot in TYPES)
STRATS = ("unhedged", "static", "daily", "60min", "30min", "15min")
HEDGED = STRATS[1:]
COSTS = ("0.0", "0.5", "1.0", "2.0", "5.0", "10.0")
SCENARIOS = ("delta_updated", "delta_additive", "zero_financing", "implied_carry", "delta_updated_trading_clock",
             "iv_fallback")
FAMILIES = (  # name, short label, metric, finer, coarser, cost bp
    ("sd_gross:60min-static", "Gross SD: 60 min - static", "sd", "60min", "static", 0.0),
    ("sd_gross:30min-60min", "Gross SD: 30 min - 60 min", "sd", "30min", "60min", 0.0),
    ("sd_gross:15min-30min", "Gross SD: 15 min - 30 min", "sd", "15min", "30min", 0.0),
    ("rmse_net_5bp:15min-30min", "Net RMSE at 5 bp: 15 min - 30 min", "rmse", "15min", "30min", 5.0),
    ("rmse_net_10bp:15min-30min", "Net RMSE at 10 bp: 15 min - 30 min", "rmse", "15min", "30min", 10.0),
)
FAM_NAMES = tuple(f[0] for f in FAMILIES)
FAM_LABEL = {f[0]: f[1] for f in FAMILIES}
BE_PAIRS = ("15min-30min", "30min-60min", "60min-static")
LABEL = {"unhedged": "Unhedged", "static": "Static", "daily": "Daily", "60min": "60 min", "30min": "30 min",
         "15min": "15 min"}
FORBIDDEN_KEYS = {"entry_id", "P0", "P1", "S0", "S1", "strike", "entry_exec_bar", "exit_exec_bar", "contract_expiry"}

# ----------------------------------------------------------------------------- figure style
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# ordinal one-hue ramp (validated: monotone lightness, light end >= 2:1 on white) + grey reference
STRAT_COLOR = {"unhedged": "#9c9c9c", "static": "#7db4f2", "daily": "#4f9bec", "60min": "#2a7fdc",
               "30min": "#1d62b8", "15min": "#0e3d7e"}
STRAT_MARKER = {"unhedged": "o", "static": "s", "daily": "D", "60min": "^", "30min": "v", "15min": "o"}
HOLD_C, DEV_C = "#257de0", "#666666"
STATE_FILL = {"sig_same": "#1757ac", "agree": "#cfe3fb", "disagree": "#fbd9c4", "sig_opp": "#c4521a",
              "nontestable": "#e6e6e6"}
STATE_LABEL = {"sig_same": "Holm p < 0.05, development direction", "agree": "development direction, not significant",
               "disagree": "opposite direction, not significant", "sig_opp": "Holm p < 0.05, opposite direction",
               "nontestable": "not testable"}
OUTCOME_C = {"completed": "#1d62b8", "broken": "#f47230", "not initiated": "#f2a600", "boundary": "#9c9c9c"}
RC = {"figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
      "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "axes.edgecolor": INK2,
      "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
      "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
      "legend.frameon": False, "axes.axisbelow": True, "font.family": "DejaVu Sans", "svg.hashsalt": "phase5b"}


# ============================================================================= input
def _reject(token):
    raise ValueError(f"non-strict JSON token {token}")


def loads_strict(text: str):
    """RFC 8259 JSON: NaN / Infinity tokens are refused."""
    return json.loads(text, parse_constant=_reject)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(root: Path = REPO_ROOT) -> dict:
    """Read the four aggregate inputs (strict JSON) and record their SHA-256."""
    root = Path(root)
    data = {"root": root, "sha256": {}}
    for key, rel in INPUTS.items():
        p = root / rel
        data["sha256"][rel] = sha256_file(p)
        data[key] = loads_strict(p.read_text())
    return data


# ============================================================================= accessors
def cell(src: dict, h: int, ot: str, mny: str = "ATM", rule: str = "baseline") -> dict:
    for c in src["sources"]["rahul"]["cells"]:
        if (c["horizon"], c["option_type"], c["moneyness"], c["exit_rule"]) == (h, ot, mny, rule):
            return c
    raise KeyError((h, ot, mny, rule))


def fam_cells(I: dict, fam: str, block: int = PRIMARY_BLOCK, mny: str = "ATM") -> list[dict]:
    hi = I["holdout"]["holdout_inference"]
    node = hi["primary"][fam] if mny == "ATM" else hi["secondary"][mny][fam]
    return sorted(node["by_block"][str(block)]["cells"], key=lambda c: (c["horizon"], c["option_type"]))


def dev_fam_cell(I: dict, fam: str, h: int, ot: str) -> dict:
    for c in I["development"]["multiplicity"]["families"][fam]["by_block"][str(PRIMARY_BLOCK)]["cells"]:
        if (c["source"], c["moneyness"], c["horizon"], c["option_type"]) == ("rahul", "ATM", h, ot):
            return c
    raise KeyError((fam, h, ot))


def rep_cell(I: dict, fam: str, h: int, ot: str) -> dict:
    return next(r for r in I["holdout"]["replication"][fam]["cells"] if (r["horizon"], r["option_type"]) == (h, ot))


def sdv(c: dict, s: str, bp: str = "0.0", key: str = "sd"):
    return c["strategies"][s]["by_cost"][bp].get(key)


def effective_seed(block: int, mny: str = "ATM") -> int:
    """Seed of the holdout inference draws (hedging.inference.analyse_holdout)."""
    return BASE_SEED + 1000 * block + SEED_OFFSET[mny]


# ============================================================================= independent recomputation
def holm(p: list[float]) -> list[float]:
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def _sign(x) -> int:
    if x is None or not isinstance(x, (int, float)) or not math.isfinite(x) or x == 0:
        return 0
    return 1 if x > 0 else -1


def replicate(cells: list[dict], ref: dict) -> dict:
    """The frozen replication rule (protocol 7.4/7.5) applied to saved holdout cells."""
    agree = same = opp = 0
    for c in cells:
        ds, hs = _sign(ref.get((c["horizon"], c["option_type"]))), _sign(c.get("diff"))
        testable = c["status"] == "testable"
        a = testable and ds != 0 and hs == ds
        sig = testable and c.get("p_holm") is not None and c["p_holm"] < ALPHA
        agree += a
        same += a and sig
        opp += testable and ds != 0 and hs == -ds and sig
    cls = ("replicated" if agree >= MIN_AGREE and same >= MIN_SIGNIFICANT else
           "contradicted" if opp >= MIN_SIGNIFICANT else "inconclusive")
    return {"classification": cls, "agrees": agree, "significant_same_direction": same,
            "significant_opposite_direction": opp, "testable": sum(c["status"] == "testable" for c in cells)}


def waterfall(src: dict, rule: str = "baseline") -> dict:
    keys = ("starts", "no_entry", "eligible", "excluded_holdout_crossing", "excluded_sample_end",
            "eligible_not_initiated", "initiated", "completed", "broken", "with_missed_rebalance", "clean_matched",
            "truncated_by_expiry", "early_exit")
    tot = dict.fromkeys(keys, 0)
    reasons: dict[str, int] = {}
    for c in src["sources"]["rahul"]["cells"]:
        if c["exit_rule"] != rule:
            continue
        for k in keys:
            tot[k] += c["attrition"][k]
        for k, v in c["attrition"]["reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    tot["selected"] = tot["eligible"]
    tot["in_sample"] = tot["eligible"] - tot["excluded_holdout_crossing"] - tot["excluded_sample_end"]
    tot["reasons"] = dict(sorted(reasons.items()))
    return tot


def ratios(w: dict) -> dict:
    return {"initiated_of_potential": w["initiated"] / w["starts"], "initiated_of_selected": w["initiated"] / w["selected"],
            "initiated_of_in_sample": w["initiated"] / w["in_sample"], "completed_of_initiated": w["completed"] / w["initiated"],
            "boundary_of_selected": (w["excluded_holdout_crossing"] + w["excluded_sample_end"]) / w["selected"]}


def missed_totals(src: dict, strategy: str, mny: str | None = None) -> dict:
    """Missed / scheduled rebalances summed over baseline cells (scheduled = round(mean x n), exact)."""
    sched = missed = 0
    reasons: dict[str, int] = {}
    for c in src["sources"]["rahul"]["cells"]:
        if c["exit_rule"] != "baseline" or "strategies" not in c or (mny and c["moneyness"] != mny):
            continue
        st = c["strategies"][strategy]
        n = st["by_cost"]["0.0"]["n"]
        sched += round(st["mean_scheduled"] * n)
        for k, v in st["missed_by_reason"].items():
            reasons[k] = reasons.get(k, 0) + v
            missed += v
    return {"scheduled": sched, "missed": missed, "rate": missed / sched if sched else None, "reasons": reasons}


def he_from_sd(c: dict, s: str, bp: str = "0.0") -> float:
    return 1.0 - (sdv(c, s, bp) / sdv(c, "unhedged", bp)) ** 2


def sd_reduction(c: dict, s: str) -> float:
    return 1.0 - sdv(c, s) / sdv(c, "unhedged")


def tercile_pooled(src: dict, h: int) -> list[tuple[int, int]]:
    """(completed, initiated) per move tercile, CE and PE counts summed (terciles are cell-specific)."""
    out = [[0, 0], [0, 0], [0, 0]]
    for ot in TYPES:
        sv = cell(src, h, ot).get("survivorship", {})
        for t in sv.get("terciles", []):
            out[t["tercile"]][0] += t["completed"]
            out[t["tercile"]][1] += t["initiated"]
    return [tuple(x) for x in out]


# ============================================================================= verification
def verify(I: dict) -> list[dict]:
    """Independent checks of the saved outputs; each item: name, ok, detail."""
    H, D, F, C = I["holdout"], I["development"], I["final"], I["candidate"]
    out = []

    def add(name, ok, detail=""):
        out.append({"name": name, "ok": bool(ok), "detail": detail})

    add("inputs parse as strict JSON", True, ", ".join(INPUTS.values()))
    for rel, exp in EXPECTED_SHA256.items():
        add(f"SHA-256 of {rel} equals the recorded digest", I["sha256"][rel] == exp, I["sha256"][rel])
    add("holdout final_manifest_sha256 equals the final manifest file", H.get("final_manifest_sha256")
        == I["sha256"]["reports/hedging_development_final.json"], H.get("final_manifest_sha256", ""))
    dev_hash = F["development_result_hashes"].get("reports/hedging_development.json")
    add("development JSON equals the hash frozen in the final manifest",
        I["sha256"]["reports/hedging_development.json"] == dev_hash, dev_hash or "")
    auth = F["authorisation"]
    add("final manifest is authorised (status, authorised, reviewer, date)",
        F["status"] == "AUTHORISED" and auth["authorised"] is True and isinstance(auth["reviewer"], str)
        and bool(auth["date"]), f"reviewer: {auth['reviewer']}; date: {auth['date']}")
    diff_keys = sorted(k for k in set(C) | set(F) if C.get(k) != F.get(k))
    sub = sorted(k for k in set(C["authorisation"]) | set(F["authorisation"])
                 if C["authorisation"].get(k) != F["authorisation"].get(k))
    add("final manifest differs from the candidate only in status and authorised/reviewer/date",
        diff_keys == ["authorisation", "status"] and sub == ["authorised", "date", "reviewer"],
        f"top-level: {diff_keys}; authorisation: {sub}")
    ro = H.get("required_outputs", {})
    add("all required output flags are true", len(ro) == 11 and all(ro.values()), f"{sum(ro.values())}/{len(ro)}")
    add("holdout_evaluated is true (holdout) and false (development)",
        H.get("holdout_evaluated") is True and D.get("holdout_evaluated") is False)
    hi = H["holdout_inference"]
    add("exactly five primary families with the pre-specified names", list(hi["primary"]) == list(FAM_NAMES),
        ", ".join(hi["primary"]))
    ok_cells, ok_spec = True, True
    for name, _, metric, a, b, bp in FAMILIES:
        node = hi["primary"][name]
        ok_spec &= (node["metric"], node["finer"], node["coarser"], node["cost_bp"], node["moneyness"], node["role"]) \
            == (metric, a, b, bp, "ATM", "primary")
        for L in BLOCKS:
            cs = node["by_block"][str(L)]["cells"]
            ok_cells &= (len(cs) == PLANNED and sorted((c["horizon"], c["option_type"]) for c in cs) == sorted(CELLS)
                         and all(c["source"] == "rahul" and c["moneyness"] == "ATM" for c in cs)
                         and node["by_block"][str(L)]["summary"]["m"] == PLANNED)
    add("each primary family x block has exactly the 8 planned Rahul ATM cells (m = 8)", ok_cells)
    add("family metric / finer / coarser / cost / moneyness match the protocol", ok_spec)
    add("secondary OTM and ITM families present (5 each)",
        set(hi["secondary"]) == {"OTM", "ITM"} and all(list(hi["secondary"][m]) == list(FAM_NAMES) for m in ("OTM", "ITM")))
    settings = (hi["reps"], tuple(hi["blocks"]), hi["primary_block"], hi["seed"], hi["alpha"], hi["min_paths"])
    add("holdout inference settings (B, blocks, primary block, base seed, alpha, min paths)",
        settings == (HOLDOUT_REPS, BLOCKS, PRIMARY_BLOCK, BASE_SEED, ALPHA, MIN_PATHS), str(settings))
    fcfg = F["config"]["holdout_inference"]
    add("seed offsets and planned cells equal the authorised manifest",
        fcfg["seed_offsets"] == SEED_OFFSET and [tuple(x) for x in fcfg["planned_cells"]] == list(CELLS)
        and F["config"]["multiplicity"]["seed"] == BASE_SEED and F["config"]["bootstrap"]["seed"] == BASE_SEED
        and F["config"]["bootstrap"]["reps"] == FROZEN_CELL_REPS)
    vr = [c["valid_replicates"] for fam in FAM_NAMES for L in BLOCKS for c in fam_cells(I, fam, L)]
    add("every primary cell uses all 10,000 valid replicates", min(vr) == max(vr) == HOLDOUT_REPS, f"{min(vr)}-{max(vr)}")
    bs_ok = all(cell(H, h, ot)["bootstrap"]["seed"] == BASE_SEED and cell(H, h, ot)["bootstrap"]["reps"] == FROZEN_CELL_REPS
                and cell(H, h, ot)["bootstrap"]["block_days"] == max(5, 2 * h) for h, ot in CELLS)
    add("frozen per-cell bootstrap: seed 20261217, 2,000 replicates, block max(5, 2H)", bs_ok)
    # non-testable classification
    nt_ok = True
    for fam in FAM_NAMES:
        for L in BLOCKS:
            for mny in ("ATM", "OTM", "ITM"):
                for c in fam_cells(I, fam, L, mny):
                    insuff = c["n_paths"] < MIN_PATHS or c["n_dates"] < 2 * L
                    nt_ok &= (not insuff) or c["status"] == "insufficient_observations"
                    nt_ok &= c["status"] == "testable" or c["p"] == c["p_holm"] == c["p_rw"] == 1.0
    add("non-testable classification rule respected (all families, blocks, moneyness)", nt_ok)
    # development references
    ref_ok = True
    for fam in FAM_NAMES:
        man = {(r["horizon"], r["option_type"]): r["development_diff"] for r in F["replication_reference"][fam]}
        for h, ot in CELLS:
            d = dev_fam_cell(I, fam, h, ot)["diff"]
            ref_ok &= rep_cell(I, fam, h, ot)["development_diff"] == d == man[(h, ot)]
    add("development references = development JSON (block 10) = authorised manifest (unrounded)", ref_ok)
    # Holm
    worst = 0.0
    for fam in FAM_NAMES:
        for L in BLOCKS:
            for mny in ("ATM", "OTM", "ITM"):
                cs = fam_cells(I, fam, L, mny)
                adj = holm([c["p"] for c in cs])
                worst = max(worst, max(abs(a - c["p_holm"]) for a, c in zip(adj, cs)))
    add("Holm adjustment recomputed from saved raw p-values (45 families of 8: 5 x 3 blocks x ATM/OTM/ITM)", worst < 1e-12, f"max |diff| {worst:.1e}")
    # replication
    rep_ok = True
    for fam in FAM_NAMES:
        ref = {(r["horizon"], r["option_type"]): r["development_diff"] for r in F["replication_reference"][fam]}
        mine, saved = replicate(fam_cells(I, fam), ref), H["replication"][fam]
        rep_ok &= all(mine[k] == saved[k] for k in mine)
    add("replication classifications and tallies recomputed", rep_ok,
        "; ".join(f"{fam}: {H['replication'][fam]['classification']}" for fam in FAM_NAMES))
    # differences vs strategy tables
    worst_d = 0.0
    for name, _, metric, a, b, bp in FAMILIES:
        key, cost = ("sd", "0.0") if metric == "sd" else ("rmse", f"{bp:.1f}")
        for c in fam_cells(I, name):
            k = cell(H, c["horizon"], c["option_type"])
            worst_d = max(worst_d, abs(c["diff"] - (sdv(k, a, cost, key) - sdv(k, b, cost, key))))
            worst_d = max(worst_d, abs(c["n_paths"] - k["attrition"]["completed"]))
    add("family differences equal the strategy-table metric differences (6 significant digits)", worst_d < 5e-3,
        f"max |diff| {worst_d:.1e} points")
    # HE
    worst_he = max(abs(he_from_sd(cell(H, h, ot, m), s) - sdv(cell(H, h, ot, m), s, key="he"))
                   for h, ot in CELLS for m in ("ATM", "OTM", "ITM") for s in HEDGED)
    add("hedging effectiveness recomputed as 1 - (SD/SD_unhedged)^2", worst_he < 5e-5, f"max |diff| {worst_he:.1e}")
    # completion
    worst_c = max(abs(c["attrition"]["completed"] / c["attrition"]["initiated"] - c["attrition"]["completion_rate"])
                  for c in H["sources"]["rahul"]["cells"] if c["attrition"]["initiated"])
    add("completion rates recomputed as completed / initiated", worst_c < 1e-5, f"max |diff| {worst_c:.1e}")
    # reconciliation
    rec_ok = True
    days = F["data_boundaries"]["holdout"]["official_days"]
    for rule in ("baseline", "E2"):
        w = waterfall(H, rule)
        rec_ok &= (w["starts"] == days * 72 == w["no_entry"] + w["eligible"]
                   and w["eligible"] == w["excluded_holdout_crossing"] + w["excluded_sample_end"]
                   + w["eligible_not_initiated"] + w["initiated"]
                   and w["initiated"] == w["completed"] + w["broken"]
                   and w["completed"] == w["clean_matched"] + w["with_missed_rebalance"])
        for c in H["sources"]["rahul"]["cells"]:
            a = c["attrition"]
            rec_ok &= a["starts"] == a["no_entry"] + a["eligible"] and a["initiated"] == a["completed"] + a["broken"]
            rec_ok &= sum(a["reasons"].values()) == a["starts"]
    add(f"sample reconciliation exact ({days} days x 72 configurations, both exit rules, every cell)", rec_ok)
    # no row-level data
    longest, bad = [0], set()

    def walk(o):
        if isinstance(o, dict):
            bad.update(set(o) & FORBIDDEN_KEYS)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            longest[0] = max(longest[0], len(o))
            for v in o:
                walk(v)
    walk(H)
    add("no row-level or per-path fields in the holdout JSON", not bad and longest[0] <= 48,
        f"longest list {longest[0]} (the 48 cell summaries); forbidden keys found: {sorted(bad) or 'none'}")
    gc = all(cell(H, h, ot)["break_even_grid_check"]["all_match"] for h, ot in CELLS)
    add("break-even dense-grid check passes in every ATM cell", gc)
    return out


# ============================================================================= formatting
def f(x, nd: int = 2, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:+,.{nd}f}" if signed else f"{x:,.{nd}f}"


def pct(x, nd: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def fp(p) -> str:
    return "n/a" if p is None else f"{p:.4f}"


def fci(ci, nd: int = 2) -> str:
    return "n/a" if not ci or ci[0] is None else f"[{f(ci[0], nd)}, {f(ci[1], nd)}]"


def be_point(be: dict) -> str:
    """Point break-even (one-way bp) with explicit no-crossing / unbounded cases."""
    if be["break_even_bp"] is not None:
        return f(be["break_even_bp"], 2)
    if be["intervals"][0]["better"] != "a":
        return "none (finer not better at 0 bp)"
    return "unbounded (finer better at every cost)"


def be_boot(bb: dict | None) -> str:
    if not bb:
        return "n/a"
    lo, hi = bb["ci95"]
    hi_s = "unbounded" if bb.get("ci95_upper_unbounded") else f(hi, 2)
    s = f"[{f(lo, 2)}, {hi_s}]"
    return s + (" poorly identified" if bb["poorly_identified"] else "")


def table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def cl(h: int, ot: str) -> str:
    return f"H{h} {ot}"


def rng(vals, nd=2, signed=False):
    vals = [v for v in vals if v is not None]
    return f"{f(min(vals), nd, signed)} to {f(max(vals), nd, signed)}"


# ============================================================================= figures
def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def cell_state(r: dict) -> str:
    if r["holdout_status"] != "testable":
        return "nontestable"
    if r["significant_same"]:
        return "sig_same"
    if r["significant_opposite"]:
        return "sig_opp"
    return "agree" if r["agrees"] else "disagree"


def fig_scorecard(I, path):
    H = I["holdout"]
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    for i, fam in enumerate(FAM_NAMES):
        for j, (h, ot) in enumerate(CELLS):
            r = rep_cell(I, fam, h, ot)
            st = cell_state(r)
            ax.add_patch(Rectangle((j + 0.03, i + 0.04), 0.94, 0.92, facecolor=STATE_FILL[st], edgecolor="white", lw=2))
            dark = st in ("sig_same", "sig_opp")
            ax.text(j + 0.5, i + 0.27, f"{r['holdout_diff']:+.2f}", ha="center", va="center", fontsize=10.5,
                    color="white" if dark else INK, fontweight="bold")
            ax.text(j + 0.5, i + 0.55, f"Holm p {r['p_holm']:.4f}", ha="center", va="center", fontsize=8,
                    color="white" if dark else INK2)
            ax.text(j + 0.5, i + 0.79, f"dev. {r['development_diff']:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if dark else INK2)
        rep = H["replication"][fam]
        ax.text(8.15, i + 0.5, f"{rep['classification'].upper()}\nagree {rep['agrees']}/8, Holm-sig "
                f"{rep['significant_same_direction']} same / {rep['significant_opposite_direction']} opposite",
                ha="left", va="center", fontsize=9, color=INK, fontweight="bold" if rep["classification"] != "inconclusive"
                else "normal")
    ax.set_xlim(0, 8)
    ax.set_ylim(len(FAM_NAMES), 0)
    ax.set_xticks([j + 0.5 for j in range(8)], [cl(h, ot) for h, ot in CELLS])
    ax.set_yticks([i + 0.5 for i in range(5)], [FAM_LABEL[n] for n in FAM_NAMES])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Patch(facecolor=STATE_FILL[k], label=STATE_LABEL[k]) for k in ("sig_same", "agree", "disagree", "sig_opp")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=4, fontsize=9)
    ax.set_title("Holdout replication scorecard: 8 planned ATM cells per primary family\n"
                 "cell value = holdout difference (finer - coarser, index points per option unit; "
                 "SD rows gross, RMSE rows net of hypothetical hedge costs)", fontsize=10, color=INK, pad=28)
    _save(fig, path)


def fig_sd_levels(I, path):
    H, D = I["holdout"], I["development"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    w = 0.13
    for ax, ot in zip(axes, TYPES):
        for g, h in enumerate(HORIZONS):
            c, dc = cell(H, h, ot), cell(D, h, ot)
            for k, s in enumerate(STRATS):
                x = g + (k - 2.5) * w
                ax.bar(x, sdv(c, s), width=w * 0.92, color=STRAT_COLOR[s], edgecolor="white", linewidth=0.6,
                       label=LABEL[s] if g == 0 else None)
                ax.plot(x, sdv(dc, s), marker="D", ms=4.5, mfc="white", mec=INK, mew=1.0, ls="none",
                        label="Development (Rahul) value" if (g == 0 and k == 0) else None)
        ax.set_xticks(range(4), [f"H = {h} day{'s' if h > 1 else ''}\n(n = {cell(H, h, ot)['attrition']['completed']})"
                                 for h in HORIZONS])
        ax.set_title(f"ATM {'calls' if ot == 'CE' else 'puts'} ({ot}), holdout")
        ax.set_ylim(0, None)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Gross SD of discounted P&L\n(index points per option unit)")
    axes[0].text(0.02, 0.97, "H = 1: daily = static by construction", transform=axes[0].transAxes, fontsize=8,
                 color=INK2, va="top")
    axes[1].legend(loc="upper left", ncol=2, fontsize=8.5)
    fig.suptitle("Gross hedging-error SD by rebalancing frequency and horizon (bars: holdout; diamonds: development). "
                 "No interval is saved for SD levels.", fontsize=10, color=INK)
    fig.tight_layout()
    _save(fig, path)


def fig_effects(I, path):
    fig, axes = plt.subplots(1, 5, figsize=(17, 5.2), sharey=True)
    ys = list(range(8))
    for ax, (name, label, *_rest) in zip(axes, FAMILIES):
        hc = {(c["horizon"], c["option_type"]): c for c in fam_cells(I, name)}
        for y, (h, ot) in zip(ys, CELLS):
            dv = dev_fam_cell(I, name, h, ot)
            ho = hc[(h, ot)]
            ax.plot(dv["ci95"], [y + 0.18] * 2, color=DEV_C, lw=1.3)
            ax.plot(dv["diff"], y + 0.18, marker="D", ms=6, mfc="white", mec=DEV_C, mew=1.4, ls="none")
            ax.plot(ho["ci95"], [y - 0.18] * 2, color=HOLD_C, lw=2.0)
            sig = ho["p_holm"] < ALPHA
            ax.plot(ho["diff"], y - 0.18, marker="o", ms=7, mfc=HOLD_C if sig else "white", mec=HOLD_C, mew=1.6, ls="none")
        ax.axvline(0, color=INK2, lw=0.9)
        ax.set_title(f"{label}\n[{I['holdout']['replication'][name]['classification']}]", fontsize=9.5)
        ax.set_xlabel("difference (index points)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [cl(h, ot) for h, ot in CELLS])
    axes[0].invert_yaxis()
    handles = [Line2D([], [], color=DEV_C, marker="D", mfc="white", mec=DEV_C, lw=1.3,
                      label="Development: point and 95% percentile interval (48-cell design, block 10)"),
               Line2D([], [], color=HOLD_C, marker="o", mfc=HOLD_C, mec=HOLD_C, lw=2,
                      label="Holdout, Holm p < 0.05 (95% percentile interval, block 10, B = 10,000)"),
               Line2D([], [], color=HOLD_C, marker="o", mfc="white", mec=HOLD_C, lw=2,
                      label="Holdout, not significant after Holm")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=9)
    fig.suptitle("Development versus holdout effect sizes for the five primary families (finer - coarser; negative = "
                 "finer strategy has the lower SD / RMSE). Intervals are unadjusted; significance markers are Holm-adjusted.",
                 fontsize=10, color=INK)
    fig.tight_layout()
    _save(fig, path)


def fig_rmse_cost(I, path):
    H = I["holdout"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.0), sharex=True)
    x = [float(k) for k in COSTS]
    for r, ot in enumerate(TYPES):
        for col, h in enumerate(HORIZONS):
            ax = axes[r, col]
            c = cell(H, h, ot)
            top = 0.0
            for s in HEDGED:
                y = [sdv(c, s, k, "rmse") for k in COSTS]
                top = max(top, max(y))
                ls = "--" if (s == "daily" and h == 1) else "-"
                ax.plot(x, y, color=STRAT_COLOR[s], marker=STRAT_MARKER[s], ms=5, ls=ls, lw=1.8,
                        label=LABEL[s] if (r == 0 and col == 0) else None)
            ax.set_ylim(0, top * 1.08)
            ax.set_title(f"{cl(h, ot)} (n = {c['attrition']['completed']})" + ("; daily = static" if h == 1 else ""),
                         fontsize=10)
            if r == 1:
                ax.set_xlabel("one-way hedge cost (bp of traded notional)")
            if col == 0:
                ax.set_ylabel("net RMSE (index points)")
            ax.set_xticks([0, 1, 2, 5, 10])
    fig.legend(loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), fontsize=9.5)
    fig.suptitle("Holdout net RMSE of discounted P&L versus hypothetical hedge cost (0 bp = gross). "
                 "Points are the six frozen cost scenarios; lines only join them.", fontsize=10.5, color=INK, y=1.05)
    fig.tight_layout()
    _save(fig, path)


def fig_he(I, path):
    H, D = I["holdout"], I["development"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    w = 0.16
    for ax, ot in zip(axes, TYPES):
        for g, h in enumerate(HORIZONS):
            c, dc = cell(H, h, ot), cell(D, h, ot)
            for k, s in enumerate(HEDGED):
                xx = g + (k - 2) * w
                ci = c["bootstrap"]["he_gross"][s]
                ax.plot([xx, xx], ci, color=STRAT_COLOR[s], lw=2.0)
                ax.plot(xx, sdv(c, s, key="he"), marker=STRAT_MARKER[s], ms=7, color=STRAT_COLOR[s], mec="white",
                        mew=1.0, ls="none", label=LABEL[s] if g == 0 else None)
                ax.plot(xx + 0.055, sdv(dc, s, key="he"), marker="D", ms=4, mfc="white", mec=INK, mew=0.9, ls="none",
                        label="Development point" if (g == 0 and k == 0) else None)
        ax.set_xticks(range(4), [f"H = {h}" for h in HORIZONS])
        ax.set_ylim(0.5, 1.0)
        ax.set_title(f"ATM {ot}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("HE = 1 - Var(hedged)/Var(unhedged)\n(gross; axis starts at 0.5)")
    axes[1].legend(loc="lower right", ncol=3, fontsize=8.5)
    fig.suptitle("Holdout hedging effectiveness (variance reduction, not SD reduction) with 95% percentile intervals "
                 "(frozen per-cell bootstrap: block max(5, 2H), 2,000 replicates, unadjusted)", fontsize=10, color=INK)
    fig.tight_layout()
    _save(fig, path)


def fig_break_even(I, path):
    H, D = I["holdout"], I["development"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), sharey=True)
    for ax, pair in zip(axes, BE_PAIRS):
        xmax = 0.0
        for y, (h, ot) in enumerate(CELLS):
            for src, dy, colr, mk in ((H, -0.17, HOLD_C, "o"), (D, 0.17, DEV_C, "D")):
                c = cell(src, h, ot)
                be = c["break_even"][pair]["rmse"]
                bb = c["bootstrap"]["break_even"][pair]["rmse"]
                lo, hi = bb["ci95"]
                hi_plot = hi if hi is not None else lo
                xmax = max(xmax, hi_plot or 0, be["break_even_bp"] or 0)
                poor = bb["poorly_identified"]
                ax.plot([lo, hi_plot], [y + dy] * 2, color=colr, lw=1.3 if src is D else 2.0,
                        ls=(0, (3, 2)) if poor else "-")
                if hi is None:
                    ax.annotate("", xy=(hi_plot + 1.0, y + dy), xytext=(hi_plot, y + dy),
                                arrowprops={"arrowstyle": "->", "color": colr})
                if be["break_even_bp"] is not None:
                    filled = (src is H) and not poor
                    ax.plot(be["break_even_bp"], y + dy, marker=mk, ms=7 if src is H else 6,
                            mfc=colr if filled else "white", mec=colr, mew=1.5, ls="none")
                else:
                    ax.plot(0, y + dy, marker="x", ms=8, color=colr, mew=2, ls="none")
        ax.set_title(f"RMSE break-even: {pair.replace('-', ' vs ').replace('min', ' min')}", fontsize=10)
        ax.set_xlabel("one-way hedge cost (bp); own scale per panel")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-0.04 * xmax * 1.08, xmax * 1.08)
    axes[0].set_yticks(range(8), [cl(h, ot) for h, ot in CELLS])
    axes[0].invert_yaxis()
    handles = [Line2D([], [], color=HOLD_C, marker="o", mfc=HOLD_C, lw=2, label="Holdout, well identified"),
               Line2D([], [], color=HOLD_C, marker="o", mfc="white", lw=2, ls=(0, (3, 2)),
                      label="Holdout, poorly identified (dashed interval)"),
               Line2D([], [], color=DEV_C, marker="D", mfc="white", lw=1.3, label="Development"),
               Line2D([], [], color=INK2, marker="x", lw=0, mew=2,
                      label="no positive break-even (finer not better at 0 bp)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07), fontsize=9)
    fig.suptitle("Cost at which the finer frequency's net RMSE reaches the coarser one's (exact quadratic roots) with "
                 "95% bootstrap intervals (block max(5, 2H), 2,000 replicates). Hypothetical costs.", fontsize=10, color=INK)
    fig.tight_layout()
    _save(fig, path)


def fig_attrition(I, path):
    H, D = I["holdout"], I["development"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    for y, (name, src) in enumerate((("Holdout", H), ("Development", D))):
        w = waterfall(src)
        parts = [("completed", w["completed"]), ("broken", w["broken"]), ("not initiated", w["eligible_not_initiated"]),
                 ("boundary", w["excluded_holdout_crossing"] + w["excluded_sample_end"])]
        left = 0.0
        for k, v in parts:
            share = 100 * v / w["selected"]
            ax.barh(y, share, left=left, color=OUTCOME_C[k], edgecolor="white", linewidth=1.5,
                    label={"boundary": "excluded at sample boundary"}.get(k, k) if y == 0 else None)
            if share > 8:
                ax.text(left + share / 2, y, f"{share:.1f}%", ha="center", va="center", fontsize=9,
                        color="white" if k in ("completed", "broken") else INK)
            left += share
        ax.text(101, y, f"n = {w['selected']:,}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks([0, 1], ["Holdout", "Development"])
    ax.set_xlim(0, 112)
    ax.set_xlabel("% of selected configurations (baseline exit, all moneyness)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.set_title("(a) Outcome of every selected configuration")
    ax = axes[1]
    for src, colr, ls, name in ((D, DEV_C, "--", "Development"), (H, HOLD_C, "-", "Holdout")):
        for ot, mk in (("CE", "o"), ("PE", "s")):
            ax.plot(HORIZONS, [100 * cell(src, h, ot)["attrition"]["completion_rate"] for h in HORIZONS], color=colr,
                    ls=ls, marker=mk, ms=6, mfc=colr if ot == "CE" else "white", label=f"{name} {ot}")
    ax.set_ylim(0, 100)
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("horizon H (trading days)")
    ax.set_ylabel("completed / initiated (%)")
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    ax.set_title("(b) ATM completion rate")
    ax = axes[2]
    xs = range(4)
    for k, (src, colr, name) in enumerate(((D, DEV_C, "Development"), (H, HOLD_C, "Holdout"))):
        vals = [100 * missed_totals(src, s, "ATM")["rate"] for s in ("daily", "60min", "30min", "15min")]
        ax.bar([x + (k - 0.5) * 0.38 for x in xs], vals, width=0.36, color=colr, label=name)
        for x, v in zip(xs, vals):
            ax.text(x + (k - 0.5) * 0.38, v + 0.15, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(xs), ["Daily", "60 min", "30 min", "15 min"])
    ax.set_ylabel("missed / scheduled rebalances (%)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    ax.set_title("(c) Missed rebalances, ATM completed paths")
    fig.suptitle("Attrition and data availability: holdout versus Rahul development sample", fontsize=10.5, color=INK)
    fig.tight_layout()
    _save(fig, path)


def fig_survivorship(I, path):
    H, D = I["holdout"], I["development"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        for src, colr, ls, mk, name in ((D, DEV_C, "--", "D", "Development"), (H, HOLD_C, "-", "o", "Holdout")):
            t = tercile_pooled(src, h)
            ax.plot([1, 2, 3], [100 * c / n for c, n in t], color=colr, ls=ls, marker=mk, ms=7,
                    mfc="white" if src is D else colr, label=name)
            if src is H:
                for x, (cc, n) in zip([1, 2, 3], t):
                    ax.text(x, 4, f"{cc}/{n}", ha="center", fontsize=8.5, color=HOLD_C)
        ax.set_xticks([1, 2, 3], ["small", "middle", "large"])
        ax.set_xlabel("|log spot move| to planned exit\n(tercile within cell and sample)")
        ax.set_title(f"H = {h}")
        ax.set_ylim(0, 105)
        ax.set_xlim(0.55, 3.45)
    axes[0].set_ylabel("completed / initiated (%)\nATM, CE + PE counts summed")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), fontsize=9)
    fig.suptitle("Survivorship: completion falls with the size of the realised move (bottom labels: holdout completed/initiated). "
                 "Broken paths have no identified P&L.", fontsize=10, color=INK)
    fig.tight_layout()
    _save(fig, path)


FIGURES = (
    ("fig01_replication_scorecard.png", fig_scorecard, "Replication scorecard"),
    ("fig02_gross_sd_levels.png", fig_sd_levels, "Gross SD by frequency and horizon"),
    ("fig03_effect_sizes_dev_vs_holdout.png", fig_effects, "Development vs holdout effect sizes"),
    ("fig04_net_rmse_vs_cost.png", fig_rmse_cost, "Net RMSE vs transaction cost"),
    ("fig05_hedging_effectiveness.png", fig_he, "Hedging effectiveness"),
    ("fig06_break_even_costs.png", fig_break_even, "Break-even costs"),
    ("fig07_attrition.png", fig_attrition, "Completion and attrition"),
    ("fig08_survivorship_terciles.png", fig_survivorship, "Survivorship by move tercile"),
)


def make_figures(I: dict, fig_dir: Path) -> list[Path]:
    paths = []
    with plt.rc_context(RC):
        for name, fn, _ in FIGURES:
            p = Path(fig_dir) / name
            fn(I, p)
            paths.append(p)
    return paths


# ============================================================================= markdown
def render(I: dict, checks: list[dict], fig_rel: str) -> str:  # noqa: C901 - a linear document
    H, D, F = I["holdout"], I["development"], I["final"]
    hs = H["sources"]["rahul"]
    bounds = F["data_boundaries"]
    wh, wd = waterfall(H), waterfall(D)
    wh2, wd2 = waterfall(H, "E2"), waterfall(D, "E2")
    rh, rd = ratios(wh), ratios(wd)
    rep = H["replication"]
    ndates = max(c["n_dates"] for c in fam_cells(I, FAM_NAMES[0]))
    ncls = {k: sum(rep[n]["classification"] == k for n in FAM_NAMES) for k in ("replicated", "inconclusive", "contradicted")}
    fc = {name: fam_cells(I, name) for name in FAM_NAMES}
    atm = {(h, ot): cell(H, h, ot) for h, ot in CELLS}
    datm = {(h, ot): cell(D, h, ot) for h, ot in CELLS}
    f60 = fc["sd_gross:60min-static"]
    red60 = [-c["diff"] for c in f60]
    redpct60 = [-c["diff_pct_of_coarser"] for c in f60]
    he = {s: [sdv(atm[k], s, key="he") for k in CELLS] for s in HEDGED}
    sdred = {s: [sd_reduction(atm[k], s) for k in CELLS] for s in HEDGED}
    dhe = {s: [sdv(datm[k], s, key="he") for k in CELLS] for s in HEDGED}
    mh15, md15 = missed_totals(H, "15min"), missed_totals(D, "15min")
    passed = sum(c["ok"] for c in checks)
    L = []
    A = L.append

    A("# Phase 5B: single holdout evaluation of dynamic delta hedging on NIFTY options")
    A("")
    A(f"Generated by `python -m hedging.report_holdout` from saved aggregate JSON only "
      f"(`{INPUTS['holdout']}`, `{INPUTS['development']}`, `{INPUTS['final']}`, `{INPUTS['candidate']}`). "
      "No statistic in this report was recomputed from market data; the holdout was evaluated once and is not re-run. "
      "Monetary values are discounted terminal P&L of one long option unit in NIFTY index points. "
      "The hedge is a theoretical fractional position in the spot index and all hedge costs are hypothetical "
      "scenarios: **nothing here is an executable trading strategy or a profitability result.**")
    A("")
    A(f"Independent verification of the saved outputs: **{passed} of {len(checks)} checks passed** (Appendix A12).")
    A("")

    # 1 ---------------------------------------------------------------------
    A("## 1. Executive summary")
    A("")
    A(f"* **Evaluation sample.** Rahul trade dates {bounds['holdout']['first']} to {bounds['holdout']['last']} "
      f"({bounds['holdout']['official_days']} official trading days; {ndates} distinct entry dates in the primary "
      f"cells, i.e. about {ndates / PRIMARY_BLOCK:.1f} non-overlapping 10-day blocks). {f(wh['initiated'])} paths were "
      f"initiated and {f(wh['completed'])} completed ({pct(rh['completed_of_initiated'])}); each primary cell has "
      f"{rng([c['n_paths'] for c in f60], 0)} completed paths. Paths overlap and CE/PE at one strike are near-replicas "
      "once hedged; they are not independent observations.")
    A(f"* **Classification of the five pre-specified primary families:** {ncls['replicated']} replicated, "
      f"{ncls['inconclusive']} inconclusive, {ncls['contradicted']} contradicted (Section 8).")
    A(f"* **Replicated - hourly rebalancing versus a static hedge (primary).** SD(60 min) - SD(static) is negative "
      f"in 8 of 8 ATM cells and Holm-significant in {rep['sd_gross:60min-static']['significant_same_direction']} of 8: "
      f"the gross SD falls by {rng(red60)} index points ({rng(redpct60, 1)}% of the static SD). This is the 60-minute "
      "versus **static** comparison; hourly versus **daily** is only supported by unadjusted secondary intervals "
      "(Section 9.3).")
    r5 = [c["diff"] for c in fc["rmse_net_5bp:15min-30min"]]
    r10 = [c["diff"] for c in fc["rmse_net_10bp:15min-30min"]]
    A(f"* **Replicated - the cost penalty of 15-minute rebalancing.** At 5 bp and at 10 bp one-way hypothetical hedge "
      f"costs, 15-minute hedging has a higher net RMSE than 30-minute hedging in 8 of 8 cells, Holm-significant in "
      f"{rep['rmse_net_5bp:15min-30min']['significant_same_direction']} and "
      f"{rep['rmse_net_10bp:15min-30min']['significant_same_direction']} of 8 (differences {rng(r5)} and {rng(r10)} "
      "points).")
    A(f"* **Inconclusive - 30 versus 60 minutes (gross SD).** The point estimate favours 30 minutes in "
      f"{rep['sd_gross:30min-60min']['agrees']} of 8 cells (as in development), but no cell is significant after Holm "
      "correction. This is not evidence that the two frequencies are equivalent.")
    A(f"* **Inconclusive - 15 versus 30 minutes (gross SD).** The development pattern (15 minutes worse at H = 2-5) "
      f"did not recur: the holdout point estimates are negative in "
      f"{sum(c['diff'] < 0 for c in fc['sd_gross:15min-30min'])} of 8 cells, agree with the development direction in "
      f"{rep['sd_gross:15min-30min']['agrees']} of 8, and none is significant in either direction.")
    sub = ("60min", "30min", "15min")
    A(f"* **Hedging effectiveness** (variance reduction, HE) at hourly or finer frequency is "
      f"{rng([x for s in sub for x in he[s]], 3)} in the ATM cells, which corresponds to an SD reduction of "
      f"{rng([100 * x for s in sub for x in sdred[s]], 1)}% (HE is not an SD reduction; Section 9).")
    A(f"* **Survivorship is stronger in the holdout:** {pct(rh['completed_of_initiated'])} of initiated paths completed "
      f"versus {pct(rd['completed_of_initiated'])} in development; completion falls steeply with the size of the "
      "realised move and broken paths have no identified P&L. All results are conditional on survival.")
    A("* **Not established:** a preferred hedging frequency or cost rate (none is selected), the 15- vs 30-minute "
      "break-even (poorly identified in every cell), and the causes of the holdout's more negative mean P&L, higher "
      "missed-rebalance rate and larger implied-carry sensitivity (Section 12).")
    A("")

    # 2 ---------------------------------------------------------------------
    A("## 2. Research question")
    A("")
    A("How much does increasing the delta-hedging frequency of a long NIFTY index option reduce hedging risk, and "
      "how do the associated (hypothetical) transaction costs change net hedging performance? Phase 5A answered this "
      "on development data. Phase 5B asks whether the main development findings **replicate** on a later, "
      "pre-specified holdout period under a frozen protocol, evaluated exactly once.")
    A("")

    # 3 ---------------------------------------------------------------------
    A("## 3. Development versus evaluation design")
    A("")
    dr = bounds["development"]["rahul"]
    A(table(["", "Development (Rahul, Phase 5A)", "Holdout (Rahul, Phase 5B)"], [
        ["Trade dates", f"{dr['first']} to {dr['last']}", f"{bounds['holdout']['first']} to {bounds['holdout']['last']}"],
        ["Official trading days", f(dr["official_days"]), f(bounds["holdout"]["official_days"])],
        ["Role", "all method choices, parameters, diagnostics", "single confirmatory evaluation"],
        ["Entries", "every day x 3 expiry ranks x CE/PE x ATM/OTM/ITM x H = 1, 2, 3, 5",
         "identical rule, holdout calendar; development days never re-entered"],
        ["Strategies", "unhedged, static, daily, 60, 30, 15 min on identical paths", "identical"],
        ["Primary inference family", "48 cells (2 sources x 4 H x CE/PE x 3 moneyness); Holm over 48",
         "8 Rahul ATM cells (4 H x CE/PE); Holm over 8"],
        ["Bootstrap", "paired moving blocks of entry dates, B = 10,000", "identical; block 10 (sensitivity 5, 20)"],
        ["Code", "-", f"frozen at commit `{FROZEN_COMMIT[:12]}`; authorised at `{AUTHORISATION_COMMIT[:12]}`"],
    ]))
    A("")
    A("Because the development families contain 48 cells and the holdout families 8, the Holm thresholds differ; "
      "counts of significant cells are therefore not directly comparable between the two samples. Replication is "
      "scored per cell against the matching Rahul development cell (Section 4).")
    A("")

    # 4 ---------------------------------------------------------------------
    A("## 4. Pre-specified hypotheses and replication rules")
    A("")
    A("Primary metric: SD of discounted terminal P&L per option unit (index points), completed paths, all strategies "
      "evaluated on identical (matched) paths. Each family tests D = metric(finer) - metric(coarser) in the 8 planned "
      "ATM cells (H = 1, 2, 3, 5 trading days x CE/PE, baseline exit rule, expiry ranks 1-3 pooled):")
    A("")
    rows = []
    for name, label, metric, a, b, bp in FAMILIES:
        signs = "".join("+" if rep_cell(I, name, h, ot)["development_sign"] > 0 else "-" for h, ot in CELLS)
        rows.append([f"`{name}`", label, "gross" if bp == 0 else f"net of {bp:g} bp", signs])
    A(table(["Family", "Comparison", "Costs", "Development signs (H1 CE, H1 PE, ..., H5 PE)"], rows))
    A("")
    A("* Test: paired moving-block bootstrap over distinct entry dates with common date draws across the 8 cells; "
      "null-centred, studentised, two-sided p-values; **Holm** within each family of 8 (primary); Romano-Wolf "
      "step-down max-T (sensitivity). alpha = 0.05; Holm significance requires p_Holm < 0.05 strictly.")
    A(f"* A cell is non-testable if it has fewer than {MIN_PATHS} completed paths or fewer than 2 x block distinct "
      "dates; it keeps p = 1 and stays in the denominator of 8. (In the holdout every primary cell is testable.)")
    A(f"* **Replicated:** development sign in at least {MIN_AGREE} of 8 cells and at least {MIN_SIGNIFICANT} of 8 "
      f"Holm-significant in that direction. **Contradicted:** at least {MIN_SIGNIFICANT} of 8 Holm-significant in the "
      "opposite direction. **Inconclusive:** otherwise. Inconclusive is not evidence of no difference.")
    A("")
    A("Random seeds. The protocol fixes the **base** seed 20261217; the implementation derives an **effective** seed "
      "per draw (verified in `hedging.inference.analyse_holdout` and `hedging.stats.bootstrap_weights`):")
    A("")
    A(table(["Draw", "Block length", "Replicates", "Effective seed"], [
        ["Holdout primary families (ATM)", "5 / 10 / 20", f(HOLDOUT_REPS),
         " / ".join(str(effective_seed(L, "ATM")) for L in BLOCKS)],
        ["Holdout secondary OTM families", "5 / 10 / 20", f(HOLDOUT_REPS),
         " / ".join(str(effective_seed(L, "OTM")) for L in BLOCKS)],
        ["Holdout secondary ITM families", "5 / 10 / 20", f(HOLDOUT_REPS),
         " / ".join(str(effective_seed(L, "ITM")) for L in BLOCKS)],
        ["Frozen per-cell intervals and break-even bootstrap", "max(5, 2H) = 5 / 5 / 6 / 10", f(FROZEN_CELL_REPS),
         f"{BASE_SEED} (each cell drawn separately)"],
        ["Development 48-cell families (reference only; Rahul)", "5 / 10 / 20", f(HOLDOUT_REPS),
         " / ".join(str(BASE_SEED + 1000 * L) for L in BLOCKS)],
    ]))
    A("")
    A("Effective seed = 20261217 + 1000 x block + offset (ATM 0, OTM 500, ITM 600); in the development design the "
      "offset is the source index (Rahul 0, Senthil 1).")
    A("")

    # 5 ---------------------------------------------------------------------
    A("## 5. Data coverage and prior holdout exposure")
    A("")
    A(f"The holdout covers Rahul (Dhan 1-minute) option data for {bounds['holdout']['official_days']} official NSE "
      "trading days: three nearest expiries and a vendor window of ATM +/- 10 strikes; the hedge instrument is the "
      "spot index (no futures exist in either archive). The IV partitions carry the frozen configuration digest "
      f"`{F['iv_config_digest']}`.")
    A("")
    A("**Prior exposure (the holdout was not untouched).** Before Phase 5 the holdout rows were built mechanically "
      "and inspected for data quality (status counts, tick grid, the vendor expiry-day clock), and 2 of its days were "
      "among the 12 Rahul days used in Phase 4 to calibrate the forward-dispersion threshold (re-checked on development "
      "data; decision unchanged). No hedging P&L, hedging error or other economic statistic had been computed on the "
      "holdout before this single evaluation (protocol section 1, `reports/phase5_protocol.md`). The protocol, code, "
      "configuration and development results were hash-verified against the authorised manifest immediately before "
      "the run.")
    A("")

    # 6 ---------------------------------------------------------------------
    A("## 6. Sample reconciliation and attrition")
    A("")
    A("Baseline exit rule, all 72 configurations per day (3 expiry ranks x CE/PE x ATM/OTM/ITM x 4 horizons). "
      "Every count is a sum of saved per-cell counts and reconciles exactly.")
    A("")
    rows = []
    for label, k in (("Potential configurations", "starts"), ("No contract selected", "no_entry"),
                     ("Selected", "selected"), ("Excluded: crosses the holdout boundary", "excluded_holdout_crossing"),
                     ("Excluded: ends after the sample end", "excluded_sample_end"),
                     ("Selected after boundary exclusions", "in_sample"),
                     ("Not initiated", "eligible_not_initiated"), ("Initiated", "initiated"),
                     ("Broken (no exit execution; P&L unidentified)", "broken"), ("Completed", "completed"),
                     ("  completed, shortened by expiry", "truncated_by_expiry"),
                     ("  completed, no missed 15-min rebalance (clean)", "clean_matched")):
        rows.append([label, f(wd[k]), f(wh[k])])
    A(table(["Step", "Development", "Holdout"], rows))
    A("")
    A(f"Reasons. Holdout no-entry: {', '.join(f'{k.split(':')[1]} {v}' for k, v in wh['reasons'].items() if k.startswith('no_entry'))}; "
      f"not initiated: {', '.join(f'{k.split(':')[1]} {v}' for k, v in wh['reasons'].items() if k.startswith('eligible_not'))}. "
      "The 72 `no_spot_at_entry` configurations are all 72 configurations of one trading day without a spot at the "
      "frozen 09:15 entry bar (no entry is possible that day); development had the same failure on one day.")
    A("")
    A("Ratios with explicit denominators (the same definition in both samples):")
    A("")
    A(table(["Ratio", "Development", "Holdout"], [
        ["Initiated / potential configurations", pct(rd["initiated_of_potential"], 2), pct(rh["initiated_of_potential"], 2)],
        ["Initiated / all selected configurations", pct(rd["initiated_of_selected"], 2), pct(rh["initiated_of_selected"], 2)],
        ["Initiated / selected after boundary exclusions", pct(rd["initiated_of_in_sample"], 2),
         pct(rh["initiated_of_in_sample"], 2)],
        ["Boundary-excluded / selected", pct(rd["boundary_of_selected"], 2), pct(rh["boundary_of_selected"], 2)],
        ["Completed / initiated (baseline exit)", pct(rd["completed_of_initiated"], 2), pct(rh["completed_of_initiated"], 2)],
        ["Completed / initiated (E2 exit rule)", pct(wd2["completed"] / wd2["initiated"], 2),
         pct(wh2["completed"] / wh2["initiated"], 2)],
    ]))
    A("")
    A("The development boundary exclusions are paths that would cross into the holdout; the holdout ones are paths "
      "that would end after the last available day (2026-07-24). They are excluded at selection, before initiation.")
    A("")
    A("ATM completion (completed / initiated):")
    A("")
    rows = [[cl(h, ot), f"{atm[(h, ot)]['attrition']['completed']}/{atm[(h, ot)]['attrition']['initiated']}",
             pct(atm[(h, ot)]["attrition"]["completion_rate"]),
             f"{datm[(h, ot)]['attrition']['completed']}/{datm[(h, ot)]['attrition']['initiated']}",
             pct(datm[(h, ot)]["attrition"]["completion_rate"])] for h, ot in CELLS]
    A(table(["Cell", "Holdout", "Holdout %", "Development", "Development %"], rows))
    A("")
    A(f"Missed rebalances (15-minute strategy, all baseline cells): {f(mh15['missed'])} of {f(mh15['scheduled'])} "
      f"scheduled decisions in the holdout ({pct(mh15['rate'], 2)}) versus {f(md15['missed'])} of "
      f"{f(md15['scheduled'])} in development ({pct(md15['rate'], 2)}). Holdout reasons: "
      f"{', '.join(f'{k} {v:,}' for k, v in mh15['reasons'].items() if v)}. A missed rebalance keeps the previous "
      "hedge; the saved aggregates record the reason (no eligible implied volatility within 15 minutes) but cannot "
      "establish why fewer reliable IV rows were available in the holdout.")
    A("")
    A(f"![Attrition]({fig_rel}/fig07_attrition.png)")
    A("")

    # 7 ---------------------------------------------------------------------
    A("## 7. Primary results")
    A("")
    rows = []
    for name in FAM_NAMES:
        cs, r = fc[name], rep[name]
        dsign = {(x["horizon"], x["option_type"]): x["development_sign"] for x in r["cells"]}
        ci_dev = sum((c["ci95"][1] < 0 if dsign[(c["horizon"], c["option_type"])] < 0 else c["ci95"][0] > 0)
                     for c in cs)
        marg = sum(c["p"] < ALPHA for c in cs)
        holm_n = sum(c["p_holm"] < ALPHA for c in cs)
        rw = sum(c["p_rw"] < ALPHA for c in cs)
        rows.append([FAM_LABEL[name], rng([c["diff"] for c in cs], 2, True), f"{r['agrees']}/8", f"{ci_dev}/8",
                     f"{marg}/8", f"{holm_n}/8 ({r['significant_same_direction']} same, "
                     f"{r['significant_opposite_direction']} opposite)", f"{rw}/8", f"**{r['classification']}**"])
    A(table(["Family", "Holdout differences", "Agrees with development sign", "Unadjusted 95% CI excludes 0 (dev. direction)",
             "Marginal p < 0.05", "Holm p < 0.05", "Romano-Wolf p < 0.05", "Classification"], rows))
    A("")
    A("Per-cell estimates, intervals, raw, Holm and Romano-Wolf p-values for every family are in Appendix A1; "
      "block-length sensitivity in Section 13.")
    A("")
    A("**How to read the uncertainty.** The 95% intervals are *unadjusted* percentile intervals of the paired "
      "block-bootstrap distribution of D (block 10, B = 10,000). The hypothesis tests are *null-centred, studentised* "
      "bootstrap tests, Holm-adjusted for the 8 cells of each family. An interval that excludes zero can coexist with "
      "an adjusted p above 0.05 for two reasons: (i) Holm multiplies the smallest of 8 marginal p-values by 8, the "
      "next by 7, and so on; (ii) the percentile interval and the symmetric studentised test are different "
      "constructions and can disagree near the boundary when the bootstrap distribution is skewed.")
    excl = []
    for name in FAM_NAMES:
        for c in fc[name]:
            if (c["ci95"][0] > 0 or c["ci95"][1] < 0) and c["p_holm"] >= ALPHA:
                excl.append(f"{FAM_LABEL[name]} {cl(c['horizon'], c['option_type'])}: CI {fci(c['ci95'])}, "
                            f"p = {fp(c['p'])}, p_Holm = {fp(c['p_holm'])}")
    A(f"In the holdout this happens in {len(excl)} cells: " + "; ".join(excl) + ". None of them is a confirmed effect.")
    A("With B = 10,000 the smallest attainable marginal p-value is 1/10,001 = 0.0001 and the smallest Holm-adjusted "
      "value in a family of 8 is 0.0008.")
    A("")

    # 8 ---------------------------------------------------------------------
    A("## 8. Replication scorecard")
    A("")
    A(f"![Replication scorecard]({fig_rel}/fig01_replication_scorecard.png)")
    A("")
    rows = [[FAM_LABEL[n], f"{rep[n]['agrees']}/8", rep[n]["significant_same_direction"],
             rep[n]["significant_opposite_direction"], PLANNED - rep[n]["testable"], f"**{rep[n]['classification'].upper()}**"]
            for n in FAM_NAMES]
    A(table(["Family", "Agree with development direction", "Holm-significant, development direction",
             "Holm-significant, opposite direction", "Non-testable", "Classification"], rows))
    A("")
    A("Classifications were recomputed independently from the saved cells and the unrounded development references "
      "and equal the frozen output. Development directions are per cell: in the 15- vs 30-minute gross SD family the "
      "development reference is negative at H = 1 and positive at H = 2, 3, 5, so a negative holdout estimate counts "
      "as agreement at H = 1 only.")
    A("")

    # 9 ---------------------------------------------------------------------
    A("## 9. Hedging effectiveness")
    A("")
    A("Definitions (all gross of costs unless stated). **SD reduction** = 1 - SD(hedged) / SD(unhedged). "
      "**Hedging effectiveness** HE = 1 - Var(hedged) / Var(unhedged) is a *variance* reduction: HE = 0.94 means a "
      "94% variance reduction, which is a 1 - sqrt(0.06) = 75.5% SD reduction. **Gross RMSE** = root mean square of "
      "P&L about zero at 0 bp; **net RMSE** adds the hypothetical hedge costs and therefore also penalises the mean. "
      "**Mean P&L** is the average discounted P&L of the hedged long option (not tested). Economic magnitude (index "
      "points) and statistical significance are reported separately.")
    A("")
    rows = []
    for k in CELLS:
        c, d = atm[k], datm[k]
        b = c["bootstrap"]["he_gross"]
        rows.append([cl(*k), c["attrition"]["completed"], f(sdv(c, "unhedged"), 1), f(sdv(c, "static"), 1),
                     f(sdv(c, "60min"), 1), f(sdv(c, "15min"), 1), pct(sd_reduction(c, "60min")),
                     f"{f(sdv(c, '60min', key='he'), 3)} {fci(b['60min'], 3)}", pct(sd_reduction(c, "15min")),
                     f"{f(sdv(c, '15min', key='he'), 3)} {fci(b['15min'], 3)}", f(sdv(d, "15min", key="he"), 3)])
    A(table(["Cell", "n", "SD unhedged", "SD static", "SD 60 min", "SD 15 min", "SD reduction 60", "HE 60 [95% CI]",
             "SD reduction 15", "HE 15 [95% CI]", "Development HE 15"], rows))
    A("")
    A(f"Across the 8 ATM cells HE is {rng(he['static'], 3)} for the static hedge, {rng(he['60min'], 3)} at 60 minutes "
      f"and {rng(he['15min'], 3)} at 15 minutes (development: {rng(dhe['static'], 3)}, {rng(dhe['60min'], 3)} and "
      f"{rng(dhe['15min'], 3)}). " + ("No HE is negative. " if min(min(v) for v in he.values()) >= 0 else
      "Some HE values are negative (Appendix A4). ") + "The per-cell HE intervals are unadjusted and about "
      f"{rng([b[1] - b[0] for k in CELLS for b in [atm[k]['bootstrap']['he_gross']['15min']]], 2)} wide at 15 minutes.")
    A("")
    A(f"![Gross SD]({fig_rel}/fig02_gross_sd_levels.png)")
    A("")
    A(f"![Hedging effectiveness]({fig_rel}/fig05_hedging_effectiveness.png)")
    A("")
    A("### 9.3 Static, daily and hourly hedges")
    A("")
    A("The primary family compares 60 minutes with the **static** hedge. For H = 1 the daily schedule coincides with "
      "static (its only 15:15 point is the exit), so the comparison is also hourly-versus-daily there; for H = 2-5 the "
      "daily hedge differs from static. **No multiplicity-adjusted test of 60 minutes versus daily was run on the "
      "holdout** (`sd_gross:60min-daily` was a secondary development family only). The frozen per-cell percentile "
      "intervals (unadjusted, block max(5, 2H), 2,000 replicates) give the following secondary evidence:")
    A("")
    rows = []
    for h in (2, 3, 5):
        for ot in TYPES:
            c = atm[(h, ot)]
            b = c["bootstrap"]["d_sd_gross"]
            rows.append([cl(h, ot), f(sdv(c, "60min") - sdv(c, "daily"), 2, True), fci(b["60min-daily"]),
                         f(sdv(c, "daily") - sdv(c, "static"), 2, True), fci(b["daily-static"])])
    A(table(["Cell", "SD(60) - SD(daily)", "unadjusted 95% CI", "SD(daily) - SD(static)", "unadjusted 95% CI"], rows))
    A("")
    n6d = sum(atm[(h, ot)]["bootstrap"]["d_sd_gross"]["60min-daily"][1] < 0 for h in (2, 3, 5) for ot in TYPES)
    nds = sum(atm[(h, ot)]["bootstrap"]["d_sd_gross"]["daily-static"][1] < 0 for h in (2, 3, 5) for ot in TYPES)
    A(f"The 60-minute minus daily interval lies below zero in {n6d} of 6 multi-day cells and the daily minus static "
      f"interval in {nds} of 6. This is descriptive, unadjusted secondary evidence, not a replicated finding.")
    A("")

    # 10 --------------------------------------------------------------------
    A("## 10. Transaction cost analysis")
    A("")
    A("Hedge costs are hypothetical one-way rates on traded index notional |dh| S (0, 0.5, 1, 2, 5, 10 bp), applied to "
      "the initial hedge, every rebalance and the final unwind, financed to the exit; option costs are a separate "
      "sensitivity. None is a calibrated NSE charge, spread or market-impact estimate, and no cost rate is selected "
      "after seeing the holdout.")
    A("")
    A(f"![Net RMSE vs cost]({fig_rel}/fig04_net_rmse_vs_cost.png)")
    A("")
    rows = []
    for k in CELLS:
        c, d = atm[k], datm[k]
        per = {s: sdv(c, s, "1.0", "mean_cost") for s in ("static", "60min", "30min", "15min")}
        rows.append([cl(*k)] + [f(per[s], 2) for s in per] + [f(sdv(d, "15min", "1.0", "mean_cost"), 2),
                    f(c["strategies"]["15min"]["mean_trades"], 1), f(c["strategies"]["15min"]["mean_turnover_units"], 2)])
    A(table(["Cell", "Static", "60 min", "30 min", "15 min", "15 min (development)", "15-min trades", "15-min turnover (units)"],
            rows))
    A("")
    A("Mean discounted hedge cost per path at 1 bp (index points; the cost is exactly linear in the rate, so the "
      "cost at r bp is r times this value). Trade counts and turnover are close to development.")
    A("")
    low5 = sum(min(HEDGED, key=lambda s: sdv(atm[k], s, "5.0", "rmse")) == "60min" for k in CELLS)
    four = ("static", "60min", "30min", "15min")
    oc_same = all(sorted(four, key=lambda s: sdv(atm[k], s, "0.0", "rmse")) ==
                  sorted(four, key=lambda s: atm[k]["option_cost_sensitivity"][o][s]["0.0"]["rmse"])
                  for k in CELLS for o in atm[k]["option_cost_sensitivity"])
    A(f"Descriptively, the 15-minute strategy has a higher net RMSE than the 30-minute strategy at 5 bp and 10 bp in "
      f"every cell (the replicated primary comparisons), and at 5 bp the 60-minute strategy has the lowest point net "
      f"RMSE among the hedged strategies in {low5} of 8 cells. The latter ordering is not a tested hypothesis and no "
      "frequency is recommended. Option-cost sensitivities (0.25% and 1% of premium per side) add the same cost to "
      "every strategy on a path; " + ("they change no ordering of the static / 60 / 30 / 15-minute RMSE in any cell "
      if oc_same else "they change the RMSE ordering in some cells ") + "(Appendix A6).")
    A("")

    # 11 --------------------------------------------------------------------
    A("## 11. Break-even analysis and identification uncertainty")
    A("")
    A("The break-even cost is the smallest one-way rate at which the finer frequency's net RMSE reaches the coarser "
      "one's; net P&L is linear in the rate, so it is an exact root of a quadratic (SD) or a linear equation (mean). "
      "Intervals are percentile intervals of the paired block bootstrap (2,000 replicates); a replicate in which the "
      "finer strategy is not better even at zero cost contributes a break-even of 0. An interval is flagged "
      "**poorly identified** when its lower end is 0, its upper end is unbounded, or upper/lower > 3.")
    A("")
    rows = []
    for k in CELLS:
        c, d = atm[k], datm[k]
        row = [cl(*k)]
        for pair in BE_PAIRS:
            row += [be_point(c["break_even"][pair]["rmse"]), be_boot(c["bootstrap"]["break_even"][pair]["rmse"]),
                    be_point(d["break_even"][pair]["rmse"])]
        rows.append(row)
    A(table(["Cell", "15 vs 30 holdout", "95% CI", "dev.", "30 vs 60 holdout", "95% CI", "dev.",
             "60 vs static holdout", "95% CI", "dev."], rows))
    A("")
    poor = {p: sum(atm[k]["bootstrap"]["break_even"][p]["rmse"]["poorly_identified"] for k in CELLS) for p in BE_PAIRS}
    none_dev = sum(datm[k]["break_even"]["15min-30min"]["rmse"]["break_even_bp"] is None for k in CELLS)
    none_h = sum(atm[k]["break_even"]["15min-30min"]["rmse"]["break_even_bp"] is None for k in CELLS)
    be60 = [atm[k]["break_even"]["60min-static"]["rmse"]["break_even_bp"] for k in CELLS]
    unb = sum(atm[k]["bootstrap"]["break_even"][p]["rmse"]["ci95_upper_unbounded"] for k in CELLS for p in BE_PAIRS)
    A(f"* 15 vs 30 minutes: a positive point break-even exists in {8 - none_h} of 8 holdout cells (development: "
      f"{8 - none_dev} of 8; in the other {none_dev} development cells 15 minutes was not better even at zero cost), "
      f"but {poor['15min-30min']} of 8 holdout intervals are poorly identified. The difference from development is "
      "within this uncertainty and is not interpreted.")
    A(f"* 30 vs 60 minutes: poorly identified in {poor['30min-60min']} of 8 cells.")
    A(f"* 60 minutes vs static: {rng(be60)} bp, poorly identified in {poor['60min-static']} of 8 cells.")
    A(f"* Unbounded upper interval ends: {unb} (of 24 holdout intervals). SD and mean break-evens, including cells "
      "where no positive break-even exists, are in Appendix A7.")
    A("")
    A(f"![Break-even]({fig_rel}/fig06_break_even_costs.png)")
    A("")

    # 12 --------------------------------------------------------------------
    A("## 12. Development versus holdout comparison")
    A("")
    A(f"![Effect sizes]({fig_rel}/fig03_effect_sizes_dev_vs_holdout.png)")
    A("")
    dd60 = [(cl(c["horizon"], c["option_type"]), rep_cell(I, "sd_gross:60min-static", c["horizon"], c["option_type"])
             ["development_diff"], c["diff"]) for c in f60]
    A("Observations (descriptive unless stated):")
    A("")
    A("* **Static -> hourly (replicated).** The reduction is larger in the holdout at H = 5 "
      f"({', '.join(f'{n}: {d:+.2f} -> {h:+.2f}' for n, d, h in dd60 if n.startswith('H5'))}) and smaller at H = 2 "
      f"({', '.join(f'{n}: {d:+.2f} -> {h:+.2f}' for n, d, h in dd60 if n.startswith('H2'))}) points. The sign is "
      "stable; magnitudes vary with the period.")
    f153 = fc["sd_gross:15min-30min"]
    A("* **15 vs 30 minutes, gross SD (inconclusive).** Development differences at H = 2-5 were positive "
      f"({rng([rep_cell(I, 'sd_gross:15min-30min', h, ot)['development_diff'] for h in (2, 3, 5) for ot in TYPES], 2, True)}); "
      "the development decomposition attributed most of the 5-day effect to a handful of positions held through the "
      "2026-02-01 Budget session. The holdout differences are "
      f"{rng([c['diff'] for c in f153], 2, True)} with none significant. The holdout is consistent with, but does not "
      "confirm, that development explanation; it shows no reliable 15-minute benefit either.")
    sdu_ce = [(h, sdv(atm[(h, 'CE')], 'unhedged'), sdv(datm[(h, 'CE')], 'unhedged')) for h in HORIZONS]
    sdu_pe = [(h, sdv(atm[(h, 'PE')], 'unhedged'), sdv(datm[(h, 'PE')], 'unhedged')) for h in HORIZONS]
    word = lambda xs: ("lower" if all(a < b for _, a, b in xs) else "higher" if all(a > b for _, a, b in xs) else "mixed")
    A(f"* **Unhedged risk.** Unhedged call SDs are {word(sdu_ce)} in the holdout ("
      + ", ".join(f"H{h} {a:.1f} vs {b:.1f}" for h, a, b in sdu_ce) + f"); unhedged put SDs are {word(sdu_pe)} ("
      + ", ".join(f"H{h} {a:.1f} vs {b:.1f}" for h, a, b in sdu_pe) + "). Absolute levels are period-specific; the "
      "primary comparisons are differences on matched paths.")
    mean15 = {k: (sdv(atm[k], "15min", key="mean"), sdv(datm[k], "15min", key="mean")) for k in CELLS}
    dec = {k: atm[k]["strategies"]["15min"]["decomposition_mean"] for k in CELLS}
    ddec = {k: datm[k]["strategies"]["15min"]["decomposition_mean"] for k in CELLS}
    pe_more_neg = all(mean15[k][0] < mean15[k][1] for k in CELLS if k[1] == "PE")
    A("* **Mean P&L (not tested).** The mean discounted P&L of the hedged long put is "
      + ("more negative in the holdout in every horizon " if pe_more_neg else "different in the holdout ")
      + "(15 min: " + ", ".join(f"{cl(*k)} {mean15[k][0]:+.1f} vs {mean15[k][1]:+.1f}" for k in CELLS if k[1] == "PE")
      + "). The saved mean decomposition shows the option leg dominating (H5 PE option leg "
      f"{dec[(5, 'PE')]['option']:+.1f} vs {ddec[(5, 'PE')]['option']:+.1f}, hedge leg {dec[(5, 'PE')]['hedge']:+.1f} vs "
      f"{ddec[(5, 'PE')]['hedge']:+.1f}, financing {dec[(5, 'PE')]['financing']:+.1f} vs "
      f"{ddec[(5, 'PE')]['financing']:+.1f}); the H5 call option leg is also negative ({dec[(5, 'CE')]['option']:+.1f} vs "
      f"{ddec[(5, 'CE')]['option']:+.1f}). No interval or test exists for the mean, and no theta / vega attribution was "
      "computed for the holdout, so the cause (index path, implied-volatility changes, time decay or period effects) "
      "is not identified. Mean P&L is not evidence of profitability or loss of a tradable strategy.")
    ic = {k: (100 * (atm[k]["scenarios"]["implied_carry"]["15min"]["sd_gross"] / sdv(atm[k], "15min") - 1),
              100 * (datm[k]["scenarios"]["implied_carry"]["15min"]["sd_gross"] / sdv(datm[k], "15min") - 1))
          for k in CELLS}
    A("* **Implied-carry sensitivity (larger in the holdout).** Adding the option-implied carry to the hedge changes "
      "the 15-minute SD by " + ", ".join(f"{cl(*k)} {ic[k][0]:+.1f}% (dev. {ic[k][1]:+.1f}%)" for k in CELLS if k[1] == "CE")
      + " for calls; puts change by at most "
      f"{max(abs(ic[k][0]) for k in CELLS if k[1] == 'PE'):.1f}%. The aggregates do not identify why (for example, "
      "greater dispersion of parity-implied carry in the holdout); the baseline (no dividends) remains the frozen design.")
    A(f"* **Missed rebalances** roughly doubled ({pct(mh15['rate'], 2)} vs {pct(md15['rate'], 2)} at 15 minutes, almost "
      "all stale implied volatility) and **completion** fell (Section 6). These are data-availability features of the "
      "holdout period; their cause is not identified from the saved aggregates.")
    A("")

    # 13 --------------------------------------------------------------------
    A("## 13. Pre-specified robustness checks")
    A("")
    rows = []
    for n in FAM_NAMES:
        row = [FAM_LABEL[n]]
        for blk in BLOCKS:
            cs = fam_cells(I, n, blk)
            neg = sum(c["p_holm"] < ALPHA and c["diff"] < 0 for c in cs)
            pos = sum(c["p_holm"] < ALPHA and c["diff"] > 0 for c in cs)
            rw = sum(c["p_rw"] < ALPHA for c in cs)
            row.append(f"{neg} / {pos} (RW {rw})")
        rows.append(row)
    A("**Block length.** Holm-significant cells (finer lower / finer higher), Romano-Wolf count in brackets:")
    A("")
    A(table(["Family", "block 5", "block 10 (primary)", "block 20"], rows))
    A("")
    notes = []
    for n in FAM_NAMES:
        base_sig = {(c["horizon"], c["option_type"]): (c["p_holm"] < ALPHA, c["p_rw"] < ALPHA) for c in fam_cells(I, n)}
        for blk in (5, 20):
            for c in fam_cells(I, n, blk):
                k = (c["horizon"], c["option_type"])
                if (c["p_holm"] < ALPHA, c["p_rw"] < ALPHA) != base_sig[k]:
                    notes.append(f"{FAM_LABEL[n]}, {cl(*k)} at block {blk}: Holm p {fp(c['p_holm'])}, RW p {fp(c['p_rw'])} "
                                 f"(block 10: {fp(fam_cells(I, n)[CELLS.index(k)]['p_holm'])}, "
                                 f"{fp(fam_cells(I, n)[CELLS.index(k)]['p_rw'])})")
    A("Cells whose significance differs from the primary block: " + ("; ".join(notes) if notes else "none") + ". "
      "Replication is scored at the primary block only; these sensitivities do not change a classification.")
    A("")
    A("**Secondary OTM and ITM families** (separate families of 8 with their own date draws; not part of the "
      "replication score):")
    A("")
    rows = []
    for mny in ("OTM", "ITM"):
        for n in FAM_NAMES:
            cs = fam_cells(I, n, PRIMARY_BLOCK, mny)
            rows.append([mny, FAM_LABEL[n], f"{sum(c['diff'] < 0 for c in cs)}/8",
                         f"{sum(c['p_holm'] < ALPHA and c['diff'] < 0 for c in cs)}/8",
                         f"{sum(c['p_holm'] < ALPHA and c['diff'] > 0 for c in cs)}/8"])
    A(table(["Moneyness", "Family", "Finer lower (point)", "Holm, finer lower", "Holm, finer higher"], rows))
    A("")
    A("The OTM / ITM families point the same way as the ATM results (hourly beats static; 15 minutes costs more than "
      "30 minutes at 5-10 bp) with fewer significant cells; the few significant 30- vs 60- and 15- vs 30-minute "
      "reductions there are secondary and unconfirmed.")
    A("")
    fh = H["full_horizon_sensitivity"]["cells"]
    fh_max = 0.0
    for r in fh:
        a, b = r["all_completed"], r["full_horizon"]
        if "sd_gross" in a and "sd_gross" in b:
            for s in ("60min", "30min", "15min"):
                fh_max = max(fh_max, abs(b["sd_gross"][s] / a["sd_gross"][s] - 1))
    st5 = [(cl(r["horizon"], r["option_type"]), r["all_completed"]["sd_gross"]["static"], r["full_horizon"]["sd_gross"]["static"],
            (r.get("shortened") or {}).get("sd_gross", {}).get("static")) for r in fh if r["horizon"] == 5]
    A(f"**Full-horizon subset** (paths that can reach their full horizon before expiry, known at entry): hedged "
      f"(60/30/15-minute) SDs change by at most {100 * fh_max:.1f}%. Static SDs are lower in the subset at H = 5 ("
      + ", ".join(f"{n}: {a:.1f} -> {b:.1f}; expiry-shortened paths {c:.1f}" for n, a, b, c in st5) + ").")
    A("")
    A("**Sign agreement of the three gross-SD comparisons with the primary (all completed, baseline exit) holdout "
      "estimates** under the alternative samples (8 cells each; differences computed from the saved SDs):")
    A("")
    rows, flipped_sig = [], []
    for nm, a_, b_, fam in (("60 min - static", "60min", "static", "sd_gross:60min-static"),
                            ("30 min - 60 min", "30min", "60min", "sd_gross:30min-60min"),
                            ("15 min - 30 min", "15min", "30min", "sd_gross:15min-30min")):
        holm_of = {(c["horizon"], c["option_type"]): c["p_holm"] for c in fam_cells(I, fam)}
        base = {k: sdv(atm[k], a_) - sdv(atm[k], b_) for k in CELLS}
        alt = {"full horizon": {(r["horizon"], r["option_type"]): r["full_horizon"]["sd_gross"][a_] - r["full_horizon"]["sd_gross"][b_]
                                for r in fh},
               "E2 exit rule": {k: sdv(cell(H, *k, rule="E2"), a_) - sdv(cell(H, *k, rule="E2"), b_) for k in CELLS},
               "clean sample": {k: atm[k]["clean_sample"][a_]["sd_gross"] - atm[k]["clean_sample"][b_]["sd_gross"] for k in CELLS}}
        row = [nm]
        for lab, d in alt.items():
            agree_n = sum(_sign(d[k]) == _sign(base[k]) for k in CELLS)
            flips = [f"{cl(*k)} ({base[k]:+.2f} -> {d[k]:+.2f})" for k in CELLS if _sign(d[k]) != _sign(base[k])]
            flipped_sig += [k for k in CELLS if _sign(d[k]) != _sign(base[k]) and holm_of[k] < ALPHA]
            row.append(f"{agree_n}/8" + (f"; differs: {', '.join(flips)}" if flips else ""))
        rows.append(row)
    A(table(["Comparison", "full horizon", "E2 exit rule", "clean sample"], rows))
    A("")
    A("No sign change affects a Holm-significant primary cell; the changes that occur involve primary differences that "
      "are not significant, and they are reported, not interpreted." if not flipped_sig else
      f"Sign changes affect {len(flipped_sig)} Holm-significant primary cell(s); see the table.")
    A("")
    sc_rows = []
    for sc in SCENARIOS:
        mh = max(abs(atm[k]["scenarios"][sc][s]["sd_gross"] / sdv(atm[k], s) - 1) for k in CELLS for s in ("60min", "30min", "15min"))
        md_ = max(abs(datm[k]["scenarios"][sc][s]["sd_gross"] / sdv(datm[k], s) - 1) for k in CELLS for s in ("60min", "30min", "15min"))
        mm = max(abs(atm[k]["scenarios"][sc]["15min"]["mean_gross"] - sdv(atm[k], "15min", key="mean")) for k in CELLS)
        sc_rows.append([sc, pct(mh), pct(md_), f(mm, 2)])
    A("**Economic and delta sensitivities** (pre-specified scenarios on the same completed paths):")
    A("")
    A(table(["Scenario", "max abs. relative change of hedged SD, holdout", "same, development", "max abs. change of 15-min mean, holdout (points)"],
            sc_rows))
    A("")
    dmax = max(float(r[1].rstrip("%")) for r in sc_rows if r[0] in ("delta_updated", "delta_additive",
                                                                     "delta_updated_trading_clock", "iv_fallback"))
    A(f"Delta variants (updated spot and maturity, additive basis, trading-time clock) and the exploratory IV fallback "
      f"change hedged SDs by at most {dmax:.1f}% in the holdout; zero financing mainly shifts means; implied carry has "
      "the largest effect on hedged SDs (Section 12). Full SD tables for the E2 exit rule and the clean sample are in "
      "Appendix A9.")
    A("")

    # 14 --------------------------------------------------------------------
    A("## 14. Survivorship and selection bias")
    A("")
    A("* **Matched paths are not unbiased paths.** Every strategy is evaluated on the same completed paths, which "
      "makes the strategy *comparisons* internally consistent within the surviving sample. It does not remove "
      "survivorship bias: a path is broken when the held option has no traded bar in the exit window, and that "
      "event depends on the realised market move. Broken paths have **no identified P&L for any strategy**; there "
      "is no basis for assuming the missing P&L would have affected all strategies equally.")
    mv = [(cl(*k), atm[k]["abs_log_move"]["completed"]["median"], atm[k]["abs_log_move"]["broken"]["median"]) for k in CELLS]
    A("* **Completion depends on the move.** Median |log spot move| to the planned exit, completed vs broken ATM "
      "paths: " + ", ".join(f"{n} {100 * a:.2f}% vs {100 * b:.2f}%" for n, a, b in mv) + ".")
    top = [(h, tercile_pooled(H, h)[2], tercile_pooled(D, h)[2]) for h in HORIZONS]
    A("* **Large-move terciles survive least.** Completion in the largest-move tercile (CE + PE counts summed): "
      + ", ".join(f"H{h} {a[0]}/{a[1]} ({100 * a[0] / a[1]:.0f}%) vs development {b[0]}/{b[1]} ({100 * b[0] / b[1]:.0f}%)"
                  for h, a, b in top) + ".")
    rw = [(cl(*k), atm[k]["survivorship"]["reweighted"]["15min"]["sd_gross"], sdv(atm[k], "15min"),
           atm[k]["survivorship"]["reweighted"]["30min"]["sd_gross"] - atm[k]["survivorship"]["reweighted"]["15min"]["sd_gross"])
          for k in CELLS]
    A("* **Retrospective reweighting** of completed paths by move tercile (diagnostic only; it uses the realised "
      "move) " + ("raises" if all(a > b for _, a, b, _ in rw) else "changes") + " the 15-minute SD in every cell ("
      + ", ".join(f"{n} {b:.2f} -> {a:.2f}" for n, a, b, _ in rw) + ") and leaves "
      f"SD(15) below SD(30) in {sum(d > 0 for *_, d in rw)} of 8 cells. It cannot recover the P&L of broken paths.")
    A("* **Selection.** Rahul records only ATM +/- 10 strikes of three expiries. A plausible mechanism for the "
      "concentration of breaks in large-move paths is that the held contract leaves the recorded window or stops "
      "trading, but the saved aggregates do not verify it. Because surviving paths over-represent small moves and the "
      "retrospective reweighting raises SDs, the completed-path levels are likely to understate hedging risk; the size "
      "of that understatement and the direction of any bias in the *differences* between frequencies are not "
      "identified.")
    A("")
    A(f"![Survivorship]({fig_rel}/fig08_survivorship_terciles.png)")
    A("")

    # 15 --------------------------------------------------------------------
    A("## 15. Limitations")
    A("")
    for s in (
        f"**Short evaluation period.** {bounds['holdout']['official_days']} trading days ({ndates} entry dates, about "
        f"{ndates / PRIMARY_BLOCK:.1f} independent 10-day blocks): low power for small effects, wide intervals, and "
        "period-specific levels.",
        "**Dependence.** Horizons share entry positions and overlap in time; CE and PE at one strike are near-replicas "
        "once hedged; neighbouring entry days share market moves. Path counts overstate the information; only the "
        "block bootstrap over entry dates accounts for it.",
        "**Selection and survivorship.** Rahul's ATM +/- 10 strike window and completed-path conditioning (Section 14); "
        "broken-path P&L is unidentified.",
        "**Hypothetical costs.** One-way bp scenarios on index notional, not calibrated charges, spreads or impact.",
        "**Non-tradable hedge.** A fractional position in the NIFTY 50 price index at the observed minute spot; no "
        "futures exist in the data and nothing is executable.",
        "**Minute-close execution.** Option fills at the last-trade close of a traded minute bar (no quotes or "
        "spreads); the hedge trades one bar after each decision.",
        "**Partial prior exposure.** Holdout rows were inspected for data quality and 2 holdout days were used in a "
        "Phase 4 threshold calibration; no hedging statistic had been computed before the evaluation (Section 5).",
        "**ES5** (mean of the worst 5%) is only computed for cells with at least 200 completed paths under the frozen "
        "rule, i.e. H = 1 in the holdout; it is reported as n/a elsewhere.",
        "**Generalisability.** One index, one vendor and one period of under four months in 2026; results do not establish "
        "behaviour in other regimes, instruments or execution settings.",
    ):
        A(f"* {s}")
    A("")

    # 16 --------------------------------------------------------------------
    A("## 16. Conclusions")
    A("")
    A("1. The pre-specified holdout replicates two development findings: rebalancing hourly rather than holding the "
      "initial (static) hedge reduces the gross SD of hedging P&L in every primary cell, and at 5 bp and 10 bp "
      "hypothetical one-way costs the 15-minute hedge has a significantly higher net RMSE than the 30-minute hedge.")
    A("2. Gains from rebalancing more often than hourly remain unestablished: 30 vs 60 minutes has the development "
      "direction in every cell but no adjusted significance, and 15 vs 30 minutes shows no reliable difference in "
      "either direction. These are inconclusive results, not evidence of equivalence.")
    A("3. No primary family was contradicted.")
    A("4. Break-even costs between the sub-hourly frequencies are poorly identified; the static-to-hourly break-even "
      "is identified in every cell.")
    A("5. The holdout shows stronger survivorship, more missed rebalances, more negative mean P&L and larger "
      "implied-carry sensitivity than development. These are documented descriptively; their causes are not "
      "established by this evaluation.")
    A("")

    # 17 --------------------------------------------------------------------
    A("## 17. Reproducibility and provenance")
    A("")
    A(table(["Item", "Value"], [
        ["Frozen code and candidate manifest (reviewed commit)", f"`{FROZEN_COMMIT}`"],
        ["Authorisation commit (adds the final manifest only)", f"`{AUTHORISATION_COMMIT}`"],
        ["Reviewer declaration (from the manifest)", f"{F['authorisation']['reviewer']}, {F['authorisation']['date']}"],
        ["Candidate manifest SHA-256", f"`{I['sha256']['reports/hedging_development_freeze_candidate.json']}`"],
        ["Final authorisation manifest SHA-256", f"`{I['sha256']['reports/hedging_development_final.json']}`"],
        ["Holdout result `reports/hedging_holdout.json` SHA-256", f"`{I['sha256']['reports/hedging_holdout.json']}`"],
        ["Development result `reports/hedging_development.json` SHA-256", f"`{I['sha256']['reports/hedging_development.json']}`"],
        ["Protocol", f"`reports/phase5_protocol.md` (SHA-256 `{F['protocol_sha256']}`)"],
        ["IV configuration digest", f"`{F['iv_config_digest']}`"],
        ["Frozen configuration hash", f"`{F['config_hash']}`"],
        ["Evaluation command (run once)", "`python -m hedging.holdout --confirm-single-holdout-evaluation`"],
        ["Simulation / statistics runtime (saved)", f"{hs['run']['seconds']} s / {H['seconds']} s"],
    ]))
    A("")
    A("Reproduce this report (reads the four JSON inputs only; no market data is needed):")
    A("")
    A("```")
    A("PYTHONPATH=src python -m hedging.report_holdout")
    A("PYTHONPATH=src python -m pytest tests/test_hedging_report_holdout.py")
    A("```")
    A("")
    A("The holdout evaluation itself cannot be repeated: `hedging.holdout` refuses to run once its outputs exist.")
    A("")

    # 18 --------------------------------------------------------------------
    A("## 18. Detailed statistical appendix")
    A("")
    A("### A1. Primary families, per cell (block 10, B = 10,000)")
    A("")
    A("Difference = finer - coarser in index points; CI = unadjusted 95% percentile interval; p = null-centred "
      "studentised two-sided bootstrap p-value; Holm and RW = Holm and Romano-Wolf adjusted within the family of 8.")
    A("")
    for name in FAM_NAMES:
        A(f"**{FAM_LABEL[name]}** (`{name}`): {rep[name]['classification']}")
        A("")
        rows = []
        for c in fc[name]:
            r = rep_cell(I, name, c["horizon"], c["option_type"])
            rows.append([c["horizon"], c["option_type"], c["n_paths"], c["n_dates"], f(r["development_diff"], 3, True),
                         f(c["diff"], 3, True), fci(c["ci95"]), fp(c["p"]), fp(c["p_holm"]), fp(c["p_rw"]),
                         "yes" if r["agrees"] else "no", c["status"]])
        A(table(["H", "Type", "Completed paths", "Entry dates", "Development diff.", "Holdout diff.", "Holdout 95% CI",
                 "p", "Holm", "RW", "Agrees", "Status"], rows))
        A("")
    A("### A2. Block-length sensitivity: Holm-adjusted p by cell")
    A("")
    rows = []
    for name in FAM_NAMES:
        for blk in BLOCKS:
            rows.append([FAM_LABEL[name], blk] + [fp(c["p_holm"]) for c in fam_cells(I, name, blk)])
    A(table(["Family", "Block"] + [cl(h, ot) for h, ot in CELLS], rows))
    A("")
    A("### A3. Frozen per-cell percentile intervals (block max(5, 2H), 2,000 replicates, unadjusted)")
    A("")
    rows = []
    for k in CELLS:
        b = atm[k]["bootstrap"]
        rows.append([cl(*k), b["block_days"], b["n_dates"], fci(b["d_sd_gross"]["60min-static"]),
                     fci(b["d_sd_gross"]["30min-60min"]), fci(b["d_sd_gross"]["15min-30min"]),
                     fci(b["d_rmse_net"]["15min-30min"]["5.0"]), fci(b["d_rmse_net"]["15min-30min"]["10.0"])])
    A(table(["Cell", "Block", "Dates", "SD 60 - static", "SD 30 - 60", "SD 15 - 30", "RMSE 5 bp 15 - 30",
             "RMSE 10 bp 15 - 30"], rows))
    A("")
    A("### A4. Strategy statistics, ATM, gross (holdout, development in brackets)")
    A("")
    for k in CELLS:
        c, d = atm[k], datm[k]
        A(f"**{cl(*k)}**: n = {c['attrition']['completed']} (development {d['attrition']['completed']})")
        A("")
        rows = []
        for s in STRATS:
            g, gd = c["strategies"][s]["by_cost"]["0.0"], d["strategies"][s]["by_cost"]["0.0"]
            rows.append([LABEL[s], f"{f(g['sd'])} ({f(gd['sd'])})",
                         "-" if s == "unhedged" else f"{pct(sd_reduction(c, s))} ({pct(sd_reduction(d, s))})",
                         "-" if s == "unhedged" else f"{f(g['he'], 3)} ({f(gd['he'], 3)})",
                         f"{f(g['mean'])} ({f(gd['mean'])})", f"{f(g['rmse'])} ({f(gd['rmse'])})",
                         f"{f(g.get('es5'))} ({f(gd.get('es5'))})", f"{f(g['p5'])} ({f(gd['p5'])})",
                         f(c["strategies"][s]["mean_trades"], 1), f(c["strategies"][s]["mean_turnover_units"], 3),
                         pct(c["strategies"][s]["missed_rate"], 2) if c["strategies"][s]["missed_rate"] is not None else "-"])
        A(table(["Strategy", "SD", "SD reduction", "HE", "Mean", "RMSE", "ES5", "p5", "Trades", "Turnover (units)",
                 "Missed rate"], rows))
        A("")
    A("ES5 is n/a where the cell has fewer than 200 completed paths (frozen rule).")
    A("")
    A("### A5. Net RMSE by cost scenario, ATM holdout (static / daily / 60 / 30 / 15 min)")
    A("")
    rows = [[cl(*k)] + ["/".join(f(sdv(atm[k], s, bp, "rmse"), 1) for s in HEDGED) for bp in COSTS] for k in CELLS]
    A(table(["Cell"] + [f"{float(b):g} bp" for b in COSTS], rows))
    A("")
    rows = [[cl(*k)] + ["/".join(f(sdv(datm[k], s, bp, "rmse"), 1) for s in HEDGED) for bp in COSTS] for k in CELLS]
    A("Development, same layout:")
    A("")
    A(table(["Cell"] + [f"{float(b):g} bp" for b in COSTS], rows))
    A("")
    A("### A6. Option transaction-cost sensitivity (holdout; RMSE at 0 bp hedge cost; static / 60 / 30 / 15 min)")
    A("")
    rows = []
    for k in CELLS:
        ocs = atm[k]["option_cost_sensitivity"]
        rows.append([cl(*k), "/".join(f(sdv(atm[k], s, "0.0", "rmse"), 1) for s in ("static", "60min", "30min", "15min"))]
                    + ["/".join(f(ocs[o][s]["0.0"]["rmse"], 1) for s in ("static", "60min", "30min", "15min")) for o in ocs])
    A(table(["Cell", "no option cost", "0.25% per side", "1% per side"], rows))
    A("")
    A("### A7. Break-even costs: RMSE, SD and mean (holdout point; one-way bp)")
    A("")
    rows = []
    for k in CELLS:
        for pair in BE_PAIRS:
            be = atm[k]["break_even"][pair]
            bb = atm[k]["bootstrap"]["break_even"][pair]["rmse"]
            rows.append([cl(*k), pair, be_point(be["rmse"]), be_boot(bb), f(bb["share_not_better_at_zero"], 3),
                         be_point(be["sd"]), be_point(be["mean"])])
    A(table(["Cell", "Pair", "RMSE", "RMSE 95% CI", "share of replicates not better at 0 bp", "SD", "Mean"], rows))
    A("")
    A("### A8. Scenario sensitivities, ATM holdout (gross SD static / 60 / 30 / 15 min; 15-min mean)")
    A("")
    rows = []
    for k in CELLS:
        rows.append([cl(*k), "baseline", "/".join(f(sdv(atm[k], s), 2) for s in ("static", "60min", "30min", "15min")),
                     f(sdv(atm[k], "15min", key="mean"), 2)])
        for sc in SCENARIOS:
            v = atm[k]["scenarios"][sc]
            rows.append(["", sc, "/".join(f(v[s]["sd_gross"], 2) for s in ("static", "60min", "30min", "15min")),
                         f(v["15min"]["mean_gross"], 2)])
    A(table(["Cell", "Scenario", "SD", "Mean 15 min"], rows))
    A("")
    A("### A9. Full-horizon subset, E2 exit rule and clean sample (holdout, gross SD unhedged / static / daily / 60 / 30 / 15)")
    A("")
    rows = []
    for r in fh:
        k = (r["horizon"], r["option_type"])
        a, b = r["all_completed"], r["full_horizon"]
        e2 = cell(H, *k, rule="E2")
        cs = atm[k].get("clean_sample", {})

        def sds(x):
            return "/".join(f(x["sd_gross"][s], 1) for s in STRATS) if x and "sd_gross" in x else "n/a"
        rows.append([cl(*k), f"{a.get('n')}: {sds(a)}", f"{b.get('n')}: {sds(b)}",
                     f"{e2['attrition']['completed']}: " + "/".join(f(sdv(e2, s), 1) for s in STRATS),
                     f"{cs.get('n', 'n/a')}: " + "/".join(f(cs[s]["sd_gross"], 1) for s in STRATS) if cs else "n/a"])
    A(table(["Cell", "all completed (n: SDs)", "full horizon", "E2 exit rule", "clean sample"], rows))
    A("")
    A("### A10. Survivorship by move tercile (holdout; completed / initiated per tercile; reweighted SD)")
    A("")
    rows = []
    for k in CELLS:
        sv = atm[k]["survivorship"]
        rows.append([cl(*k), " / ".join(f"{t['completed']}/{t['initiated']}" for t in sv["terciles"]),
                     " / ".join(f"{100 * e:.2f}%" for e in sv["move_tercile_edges"]),
                     "/".join(f(sv["reweighted"][s]["sd_gross"], 1) for s in ("static", "60min", "30min", "15min")),
                     "/".join(f(sdv(atm[k], s), 1) for s in ("static", "60min", "30min", "15min"))])
    A(table(["Cell", "small / middle / large move", "tercile edges of abs. log move", "reweighted SD static/60/30/15",
             "unweighted"], rows))
    A("")
    A("### A11. Mean P&L decomposition, ATM (discounted means, index points; holdout vs development)")
    A("")
    rows = []
    for k in CELLS:
        for s in ("unhedged", "60min", "15min"):
            a, b = atm[k]["strategies"][s]["decomposition_mean"], datm[k]["strategies"][s]["decomposition_mean"]
            rows.append([cl(*k), LABEL[s]] + [f"{f(a[x])} ({f(b[x])})" for x in ("option", "hedge", "financing", "carry")])
    A(table(["Cell", "Strategy", "Option leg", "Hedge leg", "Financing", "Carry"], rows))
    A("")
    A("### A12. Verification of the saved outputs")
    A("")
    A(table(["Check", "Result", "Detail"], [[c["name"], "pass" if c["ok"] else "**FAIL**", c["detail"]] for c in checks]))
    A("")
    return "\n".join(L) + "\n"


# ============================================================================= entry point
def generate(root: Path = REPO_ROOT, out_md: Path | None = None, fig_dir: Path | None = None,
             figures: bool = True) -> dict:
    root = Path(root)
    out_md = Path(out_md) if out_md else root / OUT_MD
    fig_dir = Path(fig_dir) if fig_dir else root / FIG_DIR
    protected = {(root / rel).resolve() for rel in INPUTS.values()}
    planned = [out_md.resolve()] + [(fig_dir / name).resolve() for name, _, _ in FIGURES]
    if any(p in protected for p in planned):
        raise ValueError("refusing to overwrite an input file")
    I = load(root)
    checks = verify(I)
    fig_rel = os.path.relpath(fig_dir.resolve(), out_md.resolve().parent).replace(os.sep, "/")
    md = render(I, checks, fig_rel)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    figs = make_figures(I, fig_dir) if figures else []
    out_md.write_text(md)
    return {"markdown": out_md, "figures": figs, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root holding the reports/ inputs")
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--fig-dir", type=Path, default=None)
    ap.add_argument("--verify-only", action="store_true", help="print the verification table and write nothing")
    a = ap.parse_args(argv)
    if a.verify_only:
        checks = verify(load(a.root))
    else:
        checks = generate(a.root, a.out_md, a.fig_dir)["checks"]
    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'}  {c['name']}" + (f"  [{c['detail']}]" if c["detail"] else ""))
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
