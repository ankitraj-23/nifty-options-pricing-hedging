"""Review sections of ``reports/hedging_development.md`` (Phase 5A methodological review).

Rendered from ``reports/hedging_development.json`` (multiplicity, break-even), and
``reports/hedging_review.json`` (``review``, ``audit``, ``decomposition``) and
``reports/hedging_synthetic.json``.  Numbers are read from those payloads; the protocol
compliance table and the change log are curated statements with their evidence named.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
REVIEW_JSON = REPO_ROOT / "reports/hedging_review.json"
LABEL = {"unhedged": "Unhedged", "static": "Static", "daily": "Daily", "60min": "60 min",
         "30min": "30 min", "15min": "15 min"}


def f(x, nd=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    if isinstance(x, str):
        return x
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return f"{x:,}"
    return f"{x:,.{nd}f}"


def ci_s(c, nd=2):
    if not c or c[0] is None:
        return "n/a"
    return "[" + ", ".join(v if isinstance(v, str) else f"{v:.{nd}f}" for v in c) + "]"


def load_review() -> dict:
    return json.loads(REVIEW_JSON.read_text())


# ----------------------------------------------------------------------------- compliance
COMPLIANCE = [
    # (requirement, frozen source, category, status, evidence)
    ("Development sample: Senthil 2024, Rahul < 2026-04-01", "§1", "frozen", "followed",
     "guard + loader; max exit 2026-03-30 (Rahul), 2024-12-31 (Senthil)"),
    ("Holdout evaluated once, after development results are final", "§1", "frozen", "followed (not run)",
     "hedging.holdout refuses without authorisation + hash match"),
    ("IV partitions digest 25ddfcd745ff1d52, reliable rows only", "§2", "frozen", "followed",
     "experiment.check_iv_digest; market filters status == reliable"),
    ("Information set: rows with available_at <= decision; spot of the bar ending at/before it", "§2", "frozen",
     "followed", "timing audit: 0 violations"),
    ("OTM-leg IV (age <= 15 min), else own IV, else no rebalance (stale_iv_skip)", "§3", "frozen", "followed",
     "engine.select_iv_row; tests; audit IV-source counts"),
    ("Spot delta D (F/S) delta_fwd from the row's F, D, T; held type recomputed", "§3", "frozen", "followed",
     "engine.hedge_deltas; inspect_path uses pricing.greeks.delta"),
    ("Sensitivity: additive basis D delta_fwd", "§3", "frozen", "run", "scenario delta_additive"),
    ("Sensitivity: trading-time clock (iv.review)", "§3", "frozen",
     "identical under the frozen rule (proved, tested); run for the updated-delta variant in the review",
     "scenario delta_updated_trading_clock; audit delta differences"),
    ("Index hedge; 15/30/60-min and daily 15:15 grids; special sessions in-session points", "§4", "frozen",
     "followed", "data.hedging_feasibility.GRIDS"),
    ("Prospective ATM entry among r-th point-in-time expiry", "§4", "frozen", "followed", "engine.select_contract"),
    ("Every entry reported with its outcome; broken paths reported", "§4", "frozen", "followed",
     "attrition tables; sample waterfall"),
    ("Block-bootstrap intervals by trade day, per source", "§4", "frozen", "followed", "stats.bootstrap_weights"),
    ("Cost model, metric definitions, filters fixed before the holdout", "§5", "specified before results (§6)",
     "followed", "protocol §6.6-6.7"),
    ("Timing: decision at bar end, execution at the first valid bar +1..+5", "§6.2", "specified before results",
     "followed", "timing audit"),
    ("Entry/exit/E2 rules, horizons cut at expiry", "§6.3", "specified before results", "followed",
     "engine.simulate_entry"),
    ("Delta update to the decision instant (brief) as sensitivity", "§6.4", "specified before results", "run",
     "scenario delta_updated"),
    ("Financing at T-bill rate; zero-financing and implied-carry sensitivities", "§6.5",
     "specified before results", "run", "scenarios zero_financing, implied_carry"),
    ("Hedge costs 0-10 bp one way; option costs 0.25% / 1% per side", "§6.6", "specified before results", "run",
     "stats.COSTS_BP, OPTION_COSTS"),
    ("Missing IV: stale_iv_skip keeps the hedge; clean-sample sensitivity", "§3, §6.7",
     "frozen / specified before results", "run; plus exploratory same-day IV fallback (review)",
     "clean_sample; scenario iv_fallback"),
    ("Survivorship diagnostics (move terciles, reweighting, E2)", "§6.8", "specified before results",
     "run; reweighting relabelled retrospective; prospective IPW added (review)", "review survivorship"),
    ("Boundary exclusions before initiation", "§6.1", "implementation correction (review)",
     "corrected (classification only)", "35 configurations per exit rule reclassified; P&L bit-identical"),
    ("Holdout command able to compute the frozen statistics; detects configuration changes", "§1",
     "implementation correction (review)", "corrected", "stats.load(allow_holdout), freeze.verify"),
    ("Break-even: full quadratic sign analysis, mean break-even, bootstrap intervals", "§6.7",
     "implementation correction (review)", "corrected", "stats.quadratic_crossings; grid check"),
    ("Multiplicity adjustment (Holm, Romano-Wolf; BH exploratory)", "-", "additional development analysis (review)",
     "added", "hedging.inference"),
    ("Full-horizon subset, P&L decomposition, influence (LODO / LOMD)", "-",
     "post-hoc diagnostics (review)", "added", "hedging.review, hedging.decompose"),
]

CHANGES = [
    ("Boundary exclusions (holdout crossing, sample end) classified at contract selection",
     "classified only after a successful initiation; failed initiations of boundary paths counted as "
     "'not initiated'", "the exclusion is known at selection; the waterfall must be reconcilable",
     "yes (development results)", "Rahul 16 and Senthil 19 configurations per exit rule moved from not "
     "initiated to excluded; every ledger value bit-identical (checked on all 1.19 M common result rows)"),
    ("Break-even analysis", "smallest positive root of the RMSE / SD quadratic only; 'none' whenever the finer "
     "strategy was worse at zero cost; no mean break-even; no uncertainty", "the quadratic can have 0, 1 or 2 "
     "positive roots and can be linear or degenerate; RMSE / variance are nonlinear in the cost",
     "yes", "point values unchanged where defined; adds dominance intervals, mean break-even, bootstrap "
     "intervals and a dense-grid check (all 1,728 comparisons match within one grid step)"),
    ("Synthetic convergence benchmark", "theory 0.47 = sqrt(rebalances_60 / rebalances_15) = sqrt(5/23)",
     "variance scales with interval length (6 vs 24 intervals) plus the one-bar execution delay",
     "yes", "corrected theory 0.524; simulated 0.519-0.530 over three seeds (CIs cover 0.524, exclude 0.47)"),
    ("Explanation of the Rahul 5-day 15-minute result", "attributed to a 420-point fall between grid bars and "
     "the +2.8% gap on 2026-02-03", "the explanation had not been decomposed", "yes",
     "decomposition: the 6-7 positions held through the Budget session account for about 106% of Var(15) - "
     "Var(30) (2026-02-01 intraday segments about two thirds, their other intraday sessions about 40%, "
     "overnight gaps about 1%; all other paths slightly negative); text corrected"),
    ("Multi-day 'overnight floor' statement", "stated from the synthetic model only",
     "not verified empirically", "yes", "overnight segments carry 17-41% of hedged variance in the 5-day "
     "cells; vega (IV changes) 33-55%; statement revised"),
    ("Statistical significance counts", "percentile intervals excluding zero, no multiplicity control",
     "48 cells per comparison and several cost scenarios", "yes", "30 vs 60 min: 19-20 of 48 -> 0 after Holm "
     "or Romano-Wolf (block 10); other conclusions unchanged"),
    ("Holdout command", "stats.load refused holdout dates; no run.json; no configuration check",
     "the frozen statistics could not have been computed on the holdout; later changes undetectable",
     "no holdout result exists", "stats.run(allow_holdout=True) only from hedging.holdout; manifest hash "
     "verification; never executed"),
    ("Independent reconciliation", "loop ledger from the same module, baseline at 0 bp, 35 paths",
     "shared accounting assumptions", "yes", "discounted-gains identity (separate formula), 3 scenarios x "
     "2 costs, 128 paths: all agree within 1.3e-10 points"),
    ("Example-path figure (fig07)", "plotted the index and the option's raw minute closes of one contract",
     "detailed vendor observations must stay local", "yes", "figure shows derived quantities only (hedge "
     "positions, cumulative hedged P&L)"),
    ("Holdout primary family (corrective review of 96b20af)", "holdout statistics would have run the "
     "development design: 24 cells (ATM, OTM, ITM) per family", "protocol 7.4 fixes 8 ATM cells", "no holdout result "
     "exists", "inference.analyse_holdout: 8 primary ATM cells, OTM / ITM secondary families with separate draws; "
     "development 48-cell families unchanged"),
    ("Zero-SE studentisation (corrective review)", "T = D / se with se = 0 gave NaN comparisons and p = 1/(B+1) for "
     "identical strategies", "division by zero", "yes", "explicit degenerate statuses with p = 1; no development "
     "result changed (all 372 family cells testable, p-values identical)"),
    ("Replication scoring (corrective review)", "rule stated in prose only", "needs a deterministic, per-cell "
     "implementation (mixed development signs)", "no holdout result exists", "hedging.replication.score with full "
     "per-cell evidence"),
    ("Parquet schema (corrective review)", "pa.Table.from_pylist inferred the schema from the first record",
     "an incomplete first path would drop later columns", "yes", "explicit schemas; development outputs already "
     "had the full schema (verified), so no result changed"),
    ("Freeze verification (corrective review)", "checked material hashes, config hash and IV digest only; material "
     "list missed 13 imported modules and 3 reference files", "development results, protocol, plan, boundaries, "
     "reviewer and candidate equality were not verified", "no holdout result exists", "full verification; "
     "material list = holdout import closure (tested)"),
    ("Strict JSON (corrective review)", "1,728 Infinity tokens in hedging_development.json", "not strict JSON",
     "yes", "null + explicit unbounded flags; strict writer for every report"),
    ("Sensitivities added", "trading-time clock declared identical and not run; missing-IV handling only via the "
     "clean sample", "identical only under the frozen rule", "yes", "scenarios delta_updated_trading_clock "
     "and iv_fallback (exploratory) added; primary unchanged"),
]


def compliance_lines() -> list[str]:
    out = ["| requirement | protocol | category | status | evidence |", "| --- | --- | --- | --- | --- |"]
    out += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in COMPLIANCE]
    out += ["", "**Changes made in the review** (each rerun on development data; previous Phase 5A results were "
            "known for every change; no holdout statistic exists):", "",
            "| change | original implementation | reason | previous results known | effect on findings |",
            "| --- | --- | --- | --- | --- |"]
    out += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in CHANGES]
    return out


# ----------------------------------------------------------------------------- sample
def waterfall_lines(rv: dict) -> list[str]:
    out = []
    for src in ("rahul", "senthil"):
        sr = rv["sources"][src]["sample_reconciliation"]
        sd = rv["sources"][src]["special_days"]
        out += [f"**{src.capitalize()}** ({sr['official_development_days']} official development days x "
                f"{sr['configurations_per_day']} configurations = {sr['configuration_definition']}; reconciliation "
                f"identity holds: {sr['identity_holds']}):", "", "| step | n | detail |", "| --- | --- | --- |"]
        for w in sr["waterfall"]:
            det = ", ".join(f"{k} {v}" for k, v in (w.get("by_reason") or {}).items())
            out.append(f"| {w['step']} | {w['n']:+,} | {det} |" if w["n"] < 0 else f"| {w['step']} | {w['n']:,} | {det} |")
        nd = sr["no_entry_by_day"]
        out += ["", "No-entry configurations by day: " + "; ".join(
            f"{d} ({', '.join(f'{k} {v}' for k, v in c.items())})" for d, c in nd.items()) + "."]
        if sd["days_without_entry_bar_spot"]:
            out.append("Days without an entry-bar spot: " + "; ".join(
                f"{x['date']} (first bar with a spot: {x['first_bar_with_spot']}, {x['bars_with_spot']} bars with a "
                "spot; the frozen entry bar is the 09:15 bar, so no entry that day)" for x in sd["days_without_entry_bar_spot"]) + ".")
        if sd["official_days_missing_from_data"]:
            out.append("Official days missing from the data: " + ", ".join(sd["official_days_missing_from_data"]) + ".")
        ds = sr["distinct"]
        keys = [k for k in ds if k not in ("note",)]
        out += ["", "Distinct units: " + "; ".join(f"{k} = {ds[k]:,}" for k in keys) + ". " + ds["note"], ""]
    return out


def holding_lines(rv: dict) -> list[str]:
    out = ["| source | H | completed | full horizon | shortened by expiry | actual trading days held (completed) | "
           "broken (planned full / shortened) | boundary-excluded | full-horizon share by rank 1 / 2 / 3 |",
           "|" + " --- |" * 9]
    for src in ("rahul", "senthil"):
        for h, v in rv["sources"][src]["holding_periods"].items():
            dist = ", ".join(f"{k}d: {n}" for k, n in v["actual_trading_days_held_completed"].items())
            sh = " / ".join(f(v["full_horizon_share_by_rank"].get(str(r)), 2) for r in (1, 2, 3))
            out.append(f"| {src} | {h} | {v['completed']} | {v['completed_full_horizon']} | "
                       f"{v['completed_shortened_by_expiry']} | {dist} | {v['broken']} ({v['broken_full_horizon_planned']} / "
                       f"{v['broken_shortened_planned']}) | {v['excluded_at_boundary']} | {sh} |")
    return out


def horizon_sens_lines(rv: dict) -> tuple[list[str], dict]:
    out = ["| source | H | type | subset | n | dates | SD static | SD 60 | SD 30 | SD 15 | dSD 15-30 [CI] | "
           "dSD 30-60 [CI] | dSD 60-static [CI] |", "|" + " --- |" * 13]
    facts = {"cells": 0, "sign_change_15_30": [], "max_abs_sd_change": 0.0}
    for src in ("rahul", "senthil"):
        for row in rv["sources"][src]["horizon_sensitivity"]["cells"]:
            for key in ("all_completed", "full_horizon", "shortened"):
                r = row.get(key)
                if not r or "sd_gross" not in r:
                    continue
                sd = r["sd_gross"]
                ci = r.get("d_sd_gross_ci", {})
                out.append(f"| {src} | {row['horizon']} | {row['option_type']} | {r['label']} | {r['n']} | "
                           f"{r.get('n_dates', '')} | " + " | ".join(f(sd[s], 1) for s in ("static", "60min", "30min", "15min"))
                           + f" | {sd['15min'] - sd['30min']:+.2f} {ci_s(ci.get('15min-30min'))} | "
                           f"{sd['30min'] - sd['60min']:+.2f} {ci_s(ci.get('30min-60min'))} | "
                           f"{sd['60min'] - sd['static']:+.2f} {ci_s(ci.get('60min-static'))} |")
            a, b = row["all_completed"], row["full_horizon"]
            if "sd_gross" in a and "sd_gross" in b and row["horizon"] > 1:
                facts["cells"] += 1
                da = a["sd_gross"]["15min"] - a["sd_gross"]["30min"]
                db = b["sd_gross"]["15min"] - b["sd_gross"]["30min"]
                if (da < 0) != (db < 0):
                    facts["sign_change_15_30"].append(f"{src} H{row['horizon']} {row['option_type']}")
                    ci = (b.get("d_sd_gross_ci") or {}).get("15min-30min")
                    facts.setdefault("flip_max_abs", 0.0)
                    facts["flip_max_abs"] = max(facts["flip_max_abs"], abs(da), abs(db))
                    facts.setdefault("flip_ci_cover_zero", True)
                    facts["flip_ci_cover_zero"] &= bool(ci and ci[0] <= 0 <= ci[1])
                for s in ("static", "60min", "30min", "15min"):
                    facts["max_abs_sd_change"] = max(facts["max_abs_sd_change"],
                                                     abs(a["sd_gross"][s] - b["sd_gross"][s]) / a["sd_gross"][s])
    return out, facts


# ----------------------------------------------------------------------------- inference
def multiplicity_lines(agg: dict) -> list[str]:
    m = agg["multiplicity"]
    out = [f"B = {m['reps']:,} replicates, seed {m['seed']}, common date draws within each source, block lengths "
           f"{', '.join(map(str, m['blocks']))} (primary {m['primary_block']}); two-sided alpha = {m['alpha']}. "
           "Columns give counts of cells with the finer frequency significantly lower (-) / higher (+).", "",
           "| family | role | m (testable) | finer lower (point) | percentile CI excl. 0 (- / +) | marginal p < 0.05 | Holm | "
           "Romano-Wolf max-T | BH (exploratory) | Holm at block 5 | Holm at block 20 | min p |", "|" + " --- |" * 12]
    for name, fam in m["families"].items():
        b = fam["by_block"][str(m["primary_block"])]["summary"]
        h5 = fam["by_block"]["5"]["summary"]["holm"]
        h20 = fam["by_block"]["20"]["summary"]["holm"]
        pm = lambda d: f"{d['negative']} / {d['positive']}"
        out.append(f"| {name} | {fam['role']} | {b['m']} ({b.get('testable', b['m'])}) | {b['finer_lower_point']} | "
                   f"{b['percentile_ci_excludes_zero_negative']} / {b['percentile_ci_excludes_zero_positive']} | "
                   f"{pm(b['marginal_p_lt_alpha'])} | {pm(b['holm'])} | {pm(b['romano_wolf_maxT'])} | "
                   f"{pm(b['bh_fdr_exploratory'])} | {pm(h5)} | {pm(h20)} | {b['min_marginal_p']:.4f} |")
    return out


def multiplicity_cell_lines(agg: dict, families=("sd_gross:30min-60min", "sd_gross:15min-30min",
                                                 "rmse_net_5bp:15min-30min")) -> list[str]:
    m = agg["multiplicity"]
    out = ["| family | source | H | type | n paths | n dates | diff (points) | % of coarser | 95% CI | p | p Holm | "
           "p Romano-Wolf |", "|" + " --- |" * 12]
    for name in families:
        cells = m["families"][name]["by_block"][str(m["primary_block"])]["cells"]
        for c in cells:
            if c["moneyness"] != "ATM":
                continue
            out.append(f"| {name} | {c['source']} | {c['horizon']} | {c['option_type']} | {c['n_paths']} | "
                       f"{c['n_dates']} | {c['diff']:+.2f} | {c['diff_pct_of_coarser']:+.1f}% | {ci_s(c['ci95'])} | "
                       f"{c['p']:.4f} | {c['p_holm']:.4f} | {c['p_rw']:.4f} |")
    return out


def fig_multiplicity(agg: dict, save) -> str:
    m = agg["multiplicity"]
    fams = ("sd_gross:60min-static", "sd_gross:30min-60min", "sd_gross:15min-30min")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    BLUE, ORANGE, INK2 = "#257de0", "#f47230", "#666666"
    for ax, name in zip(axes, fams):
        cells = [c for c in m["families"][name]["by_block"][str(m["primary_block"])]["cells"] if c["moneyness"] == "ATM"]
        labels = []
        for i, c in enumerate(cells):
            col = BLUE if c["option_type"] == "CE" else ORANGE
            sig = c["p_holm"] < 0.05
            ax.plot(c["ci95"], [i, i], color=col, lw=2)
            ax.plot([c["diff"]], [i], "o", ms=7, color=col if sig else "white", mec=col, mew=2)
            labels.append(f"{c['source'][:1].upper()} H{c['horizon']} {c['option_type']}")
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_title(name.replace("sd_gross:", "SD ").replace("-", " - "), fontsize=9)
        ax.set_xlabel("difference in gross SD (points)")
    axes[0].plot([], [], "o", color="#444", label="Holm p < 0.05")
    axes[0].plot([], [], "o", color="white", mec="#444", mew=2, label="not significant after Holm")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("ATM cells: finer - coarser SD with 95% bootstrap interval (blue CE, orange PE; R = Rahul, S = Senthil)",
                 fontsize=9)
    return save(fig, "fig11_multiplicity_forest.png")


# ----------------------------------------------------------------------------- break-even
def break_even_lines(D, headline) -> list[str]:
    out = ["| cell | pair | criterion | break-even bp (exact) | dominance intervals (bp: better) | bootstrap median "
           "[95% CI] | share: not better at 0 / better at all costs | poorly identified |", "|" + " --- |" * 8]
    for src, h in headline:
        for ot in ("CE", "PE"):
            c = D.cell(src, h, ot)
            bb = (c.get("bootstrap") or {}).get("break_even", {})
            for pair, by in bb.items():
                if c.get("daily_identical_to_static") and "daily" in pair:
                    continue
                for crit in ("rmse", "sd", "mean"):
                    r = c["break_even"][pair][crit]
                    b = by[crit]
                    iv = "; ".join(_iv(x, pair) for x in r["intervals"])
                    med = "inf" if b.get("median_unbounded") else f(b["median"], 2)
                    ci = [b["ci95"][0], "inf" if b.get("ci95_upper_unbounded") else b["ci95"][1]]
                    out.append(f"| {src} H{h} {ot} | {pair} | {crit} | {f(r['break_even_bp'], 2)} | {iv} | "
                               f"{med} {ci_s(ci)} | {f(b['share_not_better_at_zero'], 3)} / "
                               f"{f(b['share_better_at_every_cost'], 3)} | {'yes' if b['poorly_identified'] else 'no'} |")
    return out


def _iv(x, pair) -> str:
    a_name, b_name = pair.split("-")
    to = x["to_bp"]
    to_s = "inf" if x.get("to_unbounded") or to is None or not math.isfinite(to) else f"{to:.1f}"
    who = {"a": a_name, "b": b_name}.get(x["better"], x["better"])
    return f"{x['from_bp']:.1f}-{to_s}: {who}"


def grid_check_summary(agg: dict) -> dict:
    gc = [c["break_even_grid_check"] for s in agg["sources"].values() for c in s["cells"] if "break_even_grid_check" in c]
    return {"cells": len(gc), "comparisons": sum(g["comparisons"] for g in gc),
            "all_match": all(g["all_match"] for g in gc), "max_dev": max(g["max_abs_dev_bp"] for g in gc)}


# ----------------------------------------------------------------------------- survivorship
def survivorship_lines(rv: dict) -> list[str]:
    out = []
    for src in ("rahul", "senthil"):
        sv = rv["sources"][src]["survivorship"]
        for h, hv in sv["horizons"].items():
            pm = hv["prospective_model"]
            for ot, c in hv["cells"].items():
                rt = c.get("retrospective_move_tercile", {})
                pw, rw = c["prospective_weights"], rt.get("weights", {})
                out.append(f"| {src} H{h} {ot} | {c['n_completed']} / {c['n_initiated']} | "
                           f"{f(pm['auc_in_sample'], 3)} / {f(pm['min_p'], 3)} | {f(pw['ess'], 0)} / {f(pw['max'], 2)} | "
                           + " / ".join(f(c[k]["15min"], 1) for k in ("unweighted", "prospective_ipw"))
                           + f" / {f((rt.get('sd') or {}).get('15min'), 1)} | "
                           + " / ".join(f(x, 2) for x in rt.get("completion_by_tercile", []))
                           + f" | {f(rw.get('ess'), 0)} / {f(rw.get('max'), 2)} | "
                           + " / ".join(f(c[k]["30min"], 1) for k in ("unweighted", "prospective_ipw"))
                           + f" / {f((rt.get('sd') or {}).get('30min'), 1)} |")
    head = ["| cell (ATM) | completed / initiated | prospective model AUC / min p | prospective weights ESS / max | "
            "SD 15 unweighted / prospective IPW / retrospective | completion by move tercile | retrospective weights "
            "ESS / max | SD 30 unweighted / prospective / retrospective |", "|" + " --- |" * 8]
    return head + out


def survivorship_compare_lines(rv: dict) -> list[str]:
    out = ["| source | cell | sample | n | completion | SD static | SD 60 | SD 30 | SD 15 |", "|" + " --- |" * 9]
    for src in ("rahul", "senthil"):
        for cell, rows in rv["sources"][src]["survivorship_compare"].items():
            for label, r in rows.items():
                if "sd_gross" not in r:
                    out.append(f"| {src} | {cell} | {label} | {r['n']} | | | | | |")
                    continue
                out.append(f"| {src} | {cell} | {label} | {r['n']} | {f(r['completion_rate'], 3)} | "
                           + " | ".join(f(r["sd_gross"][s], 1) for s in ("static", "60min", "30min", "15min")) + " |")
    return out


# ----------------------------------------------------------------------------- decomposition
def decomposition_lines(dec: dict) -> list[str]:
    out = ["| cell | n | strategy | SD | variance share: gamma / theta / vega / Greek resid / delta mismatch / "
           "entry+exit / financing | overnight / intraday share |", "|" + " --- |" * 6]
    for c in dec["cells"]:
        for s in ("30min", "15min"):
            v = c[s]["variance_share"]
            oi = c[s]["overnight_vs_intraday_variance_share"]
            out.append(f"| {c['source']} H{c['horizon']} {c['option_type']} | {c['n']} | {LABEL[s]} | {c[s]['sd_gross']:.2f} | "
                       f"{v['gamma']:.2f} / {v['theta']:.2f} / {v['vega']:.2f} / {v['resid']:.2f} / {v['mismatch']:.2f} / "
                       f"{v['entry'] + v['exit']:.2f} / {v['financing']:.2f} | {oi['overnight']:.2f} / {oi['intraday']:.2f} |")
    return out


def attribution_lines(dec: dict) -> list[str]:
    cats = ("budget_session_intraday", "post_budget_overnight", "other_intraday", "other_overnight", "entry", "exit",
            "financing")
    out = ["| cell | Var(15) - Var(30) | " + " | ".join(cats) + " | check | paths spanning 2026-02-01 | of which "
           "on those paths / on all other paths | SD 15 / 30 without them |", "|" + " --- |" * (len(cats) + 6)]
    for c in dec["cells"]:
        a = c["attribution_var15_minus_var30"]
        wo = c.get("sd_without_budget_paths")
        out.append(f"| {c['source']} H{c['horizon']} {c['option_type']} | {c['var15_minus_var30']:+.1f} | "
                   + " | ".join(f"{a[k]:+.1f}" if k in a else "-" for k in cats)
                   + f" | {c['attribution_check']:.1e} | {c.get('paths_spanning_budget', 0)} | "
                   + f"{c['attribution_by_path_type']['budget_spanning_paths']:+.1f} / {c['attribution_by_path_type']['other_paths']:+.1f} | "
                   + (f"{wo['15min']:.2f} / {wo['30min']:.2f}" if wo else "-") + " |")
    return out


def residual_lines(dec: dict) -> list[str]:
    out = ["| cell | mean abs Greek residual per path by segment type (points) | mean abs gamma term |", "| --- | --- | --- |"]
    for c in dec["cells"]:
        r, g = c["15min"]["resid_by_category_mean_abs"], c["15min"]["gamma_by_category_mean_abs"]
        out.append(f"| {c['source']} H{c['horizon']} {c['option_type']} | "
                   + ", ".join(f"{k} {v:.1f}" for k, v in r.items()) + " | "
                   + ", ".join(f"{k} {v:.1f}" for k, v in g.items()) + " |")
    return out


def fig_attribution(dec: dict, save) -> str:
    cats = ("budget_session_intraday", "post_budget_overnight", "other_intraday", "other_overnight", "exit")
    colors = {"budget_session_intraday": "#f47230", "post_budget_overnight": "#ffb38a", "other_intraday": "#257de0",
              "other_overnight": "#9dc8f7", "exit": "#9c9c9c"}
    cells = [c for c in dec["cells"]]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, c in enumerate(cells):
        a = c["attribution_var15_minus_var30"]
        pos = neg = 0.0
        for k in cats:
            v = a.get(k, 0.0)
            base = pos if v >= 0 else neg
            ax.barh(i, v, left=base, color=colors[k], height=0.6, edgecolor="white", linewidth=1,
                    label=k.replace("_", " ") if i == 0 else None)
            if v >= 0:
                pos += v
            else:
                neg += v
        ax.plot([c["var15_minus_var30"]], [i], "|", color="#191919", ms=16, mew=2)
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels([f"{c['source']} H{c['horizon']} {c['option_type']}" for c in cells], fontsize=8)
    ax.axvline(0, color="#666666", lw=1)
    ax.set_xlabel("contribution to Var(15 min) - Var(30 min), points^2 (black tick = total)")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    ax.set_title("Exact attribution of the 15- vs 30-minute variance difference by segment (post hoc)", fontsize=9)
    return save(fig, "fig12_variance_attribution.png")


# ----------------------------------------------------------------------------- audit
def audit_lines(au: dict, recon: dict) -> list[str]:
    a, t = au["accounting"], au["timing"]
    rs = recon["summary"]
    out = ["| check | result |", "| --- | --- |",
           f"| paths audited (engine event records; stratified + targeted) | {a['n_paths']} ({', '.join(f'{k} {v}' for k, v in a['labels'].items())}); by horizon {a['by_horizon']}; by exit rule {a['by_exit_rule']} |",
           f"| strategy x scenario x cost ledgers | {a['n_ledgers']:,} (costs {au['cost_bp_checked']} bp) |",
           f"| discounted-gains identity vs ledger | max abs diff {a['max_abs_diff_identity_vs_ledger']:.1e} points |",
           f"| identity vs stored gross / stored net at 5 bp | {a['max_abs_diff_identity_vs_stored_gross']:.1e} / {a['max_abs_diff_identity_vs_stored_net5']:.1e} |",
           f"| explicit cost run vs linear identity net(c) = gross - c A | {a['max_abs_diff_explicit_vs_linear_net5']:.1e} |",
           f"| PV of costs (each discounted from its date) vs undiscounted sum discounted from exit | mean excess "
           f"{a['cost_interest']['mean_rel_excess_pct']:.3f}%, max {a['cost_interest']['max_rel_excess_pct']:.3f}%, max abs "
           f"{a['cost_interest']['max_abs_disc_minus_exit_disc']:.4f} points ({a['cost_interest']['n']:,} ledgers): interest on early costs is included, not assumed away |",
           "| features covered (ledgers) | " + ", ".join(f"{k} {v:,}" for k, v in a["features"].items()) + " |",
           f"| raw-row independent reconciliation | {rs['n_paths']} paths ({rs['n_completed']} completed), {rs['comparisons']:,} "
           f"scenario x cost x strategy comparisons, all agree = {rs['all_agree']}, max diff {rs['max_abs_diff_points']:.1e}; "
           f"prices match = {rs['all_prices_match']}; trade counts match = {rs['all_trade_counts_match']}; features "
           + ", ".join(f"{k} {v}" for k, v in rs["features"].items()) + " |"]
    tl = ["| timing check (engine event records) | result |", "| --- | --- |",
          f"| decisions audited | {t['decisions']:,}; violations: {t['violations'] or 'none'} |",
          f"| IV row age at decision (minutes: count) | {t['iv_age']} |",
          f"| IV source | {t['iv_source']} |",
          f"| rebalance execution lag (bars after the decision bar) | {t['exec_lag']} |",
          f"| entry execution lag (option and hedge on the same bar) | {t['entry_lag']} |",
          f"| exit execution lag (option and hedge on the same bar) | {t['exit_lag']} |",
          f"| hedge sign violations (call hedge <= 0, put hedge >= 0, |h| <= 1.05) | {t['sign_violations']} |",
          f"| exploratory IV-fallback decisions (stale row > 15 min, same day) | {t['fallback_decisions']:,} |"]
    for k in ("async_exposure_entry", "async_exposure_exit"):
        v = t[k]
        tl.append(f"| {k.replace('_', ' ')}: |delta| x |S_k - S_(g+1)| if the hedge leg had traded at the first bar "
                  f"| {v['n_delayed_beyond_first_bar']} of {v['n_paths']} paths delayed; mean {v['mean_points']:.2f}, p99 "
                  f"{v['p99_points']:.2f}, max {v['max_points']:.2f} points (not incurred: legs are synchronised) |")
    for k, v in t.get("delta_variant_abs_diff", {}).items():
        tl.append(f"| |delta difference| {k.replace('_', ' ')} | n {v['n']:,}, mean {v['mean']:.2e}, p99 {v['p99']:.2e}, max {v['max']:.2e} |")
    return out + [""] + tl


# ----------------------------------------------------------------------------- synthetic
def synthetic_lines(sy: dict) -> list[str]:
    th = sy["theory"]
    out = ["| strategy | theory SD H1 | simulated SD H1 (seeds) | theory SD H5 | simulated SD H5 (seeds) |",
           "| --- | --- | --- | --- | --- |"]
    conv = sy["convergence"]
    for s in ("static", "daily", "60min", "30min", "15min"):
        s1 = ", ".join(f"{p['sd'][s]:.3f}" for p in conv["H1"])
        s5 = ", ".join(f"{p['sd'][s]:.2f}" for p in conv["H5"])
        out.append(f"| {LABEL[s]} | {th['sd']['H1'][s]:.3f} | {s1} | {th['sd']['H5'][s]:.2f} | {s5} |")
    r = th["ratio_15_over_60"]
    out += ["", f"SD(15)/SD(60), intraday: theory with the engine's schedule and one-bar delay {r['H1']:.4f} (closed form "
            f"sqrt(8.5/31) = {r['closed_form_equal_spacing_with_delay']:.4f}; without delay {r['H1_no_delay']:.4f}); simulated "
            + ", ".join(f"{p['ratio_15_over_60']:.4f} {ci_s(p['ratio_ci95_paths'], 4)}" for p in conv["H1"])
            + f" ({conv['H1'][0]['n_paths']} paths per seed, path-bootstrap 95% intervals). Five-day: theory {r['H5']:.4f}, "
            "simulated " + ", ".join(f"{p['ratio_15_over_60']:.4f} {ci_s(p['ratio_ci95_paths'], 4)}" for p in conv["H5"]) + ".",
            "", "Superseded Phase 5A benchmark: " + f"{sy['H1']['superseded_theory_ratio_sqrt_trades']['value']:.3f} - "
            + sy["H1"]["superseded_theory_ratio_sqrt_trades"]["defect"] + "."]
    return out


def fig_synthetic(sy: dict, save, engine_strats) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    BLUE, INK2 = "#257de0", "#666666"
    for ax, h in zip(axes, ("H1", "H5")):
        xs = [s for s in ("static", "daily", "60min", "30min", "15min") if not (h == "H1" and s == "daily")]
        st = sy[h]["strategies"]
        tr = [st[s]["mean_trades"] for s in xs]
        sims = np.array([[p["sd"][s] for s in xs] for p in sy["convergence"][h]])
        ax.plot(tr, sims.mean(0), color=BLUE, marker="o", ms=6, label="simulated (mean over seeds)")
        ax.plot(tr, [sy["theory"]["sd"][h][s] for s in xs], color=INK2, ls="--", marker="s", ms=4,
                label="leading-order theory (engine schedule, 1-bar delay)")
        for s, x, y in zip(xs, tr, sims.mean(0)):
            ax.annotate(LABEL[s], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        from matplotlib.ticker import NullFormatter
        ax.set_xticks(tr)
        ax.set_xticklabels([f"{x:g}" for x in tr])
        yt = sorted({float(f"{v:.2g}") for v in sims.mean(0)})
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{v:g}" for v in yt])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("mean hedge trades per path")
        ax.set_ylabel("SD of hedged P&L (points)")
        ax.set_title(f"Synthetic Black-Scholes, {h[1]}-day ATM call (model check only)", fontsize=9)
        ax.legend(fontsize=7)
    return save(fig, "fig10_synthetic_bs.png")


def influence_lines(rv: dict) -> list[str]:
    out = ["| cell | n | SD(15) - SD(30) | leave-one-entry-date-out range | leave-one-market-day-out range | "
           "most influential market days (diff without) | paths spanning 2026-02-01 | diff without them |",
           "|" + " --- |" * 8]
    for r in rv["influence"]:
        top = ", ".join(f"{x['date']} ({x['diff_without']:+.2f})" for x in r["leave_one_market_day_out"]["most_influential"][:3])
        out.append(f"| {r['source']} H{r['horizon']} {r['option_type']} | {r['n']} | {r['full_sample_diff']:+.2f} | "
                   f"{ci_s(r['leave_one_entry_date_out']['range'])} | {ci_s(r['leave_one_market_day_out']['range'])} | "
                   f"{top} | {r['paths_spanning_budget_day']} | {f(r['diff_without_budget_day_paths'])} |")
    return out


def ce_pe_lines(rv: dict) -> list[str]:
    out = ["| cell | matched CE/PE pairs at the same strike | corr unhedged | corr 60 min | corr 15 min |",
           "| --- | --- | --- | --- | --- |"]
    for k, v in rv["ce_pe_dependence"].items():
        out.append(f"| {k} | {v['n_matched_same_strike']} | {f(v['unhedged'], 3)} | {f(v['60min'], 3)} | {f(v['15min'], 3)} |")
    return out
