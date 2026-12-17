"""Headline values and tables for the consolidated research report, read from committed JSON only.

Every number used by ``reports/research_report.{md,pdf}`` (and checked against ``README.md`` and
``docs/``) is computed here from the saved aggregate outputs of the earlier research stages.  The
module opens no market data, imports no simulation code and writes nothing.  Full-precision values
are kept in :class:`Values` and rounded only when formatted for presentation.

Integrity: the SHA-256 digests of the single holdout result and of the authorisation manifests are
checked before anything is read; a mismatch raises :class:`IntegrityError`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

INPUTS = {
    "holdout": "reports/hedging_holdout.json",
    "development": "reports/hedging_development.json",
    "final_manifest": "reports/hedging_development_final.json",
    "candidate_manifest": "reports/hedging_development_freeze_candidate.json",
    "profile": "reports/phase2b_dataset_profile.json",
    "iv": "reports/implied_volatility_analysis.json",
    "pricing": "reports/pricing_model_validation.json",
    "synthetic": "reports/hedging_synthetic.json",
    "reconciliation": "reports/hedging_reconciliation.json",
    "review": "reports/hedging_review.json",
    "iv_review": "reports/iv_review.json",
    "iv_solver": "reports/iv_solver_validation.json",
}

#: earlier-stage outputs written before the strict-JSON convention; they contain NaN tokens for
#: undefined statistics and are read with Python's permissive parser (never rewritten)
LEGACY_NONSTRICT = ("reports/iv_solver_validation.json", "reports/pricing_model_validation.json")

#: digests that must never change (the holdout was evaluated once; see reports/hedging_holdout.md)
EXPECTED_SHA256 = {
    "reports/hedging_holdout.json": "d5a364b6d90d01fe7ce473a1f270e13ffcbb7e6aa2439c11e8c497f68b76f308",
    "reports/hedging_development_final.json": "716e73d8ecec8c88f8bcfa69471ff3f2153cf4672c8f8895e50b087302a9ba30",
    "reports/hedging_development_freeze_candidate.json":
        "e3e50e5dced8533ad1f12e9d42e2b1d488bd32ab470a5a61c078533730356886",
    "reports/hedging_development.json": "4303392530caa6cf5e45d7d2c117b1be0f2675d612cceb27b48f4785acd31c35",
    "reports/phase5_protocol.md": "8618f1881847b1158c7c42667e6d555eb79396d8c6c377a01b06db0b70a0dd0d",
}

#: raw archive digests recorded in PROJECT_STATUS.md (verified by the data builds, not by this module:
#: the archives are external and git-ignored)
RAW_ARCHIVE_SHA256 = {
    "rahul": "05d6adb6cfa9d66433101930658b723fcf97f85b17357d2be16f331fca138626",
    "senthil": "14b8bbe6b04869ee12f029b71cb3e2aabb52ebf7cafdf92c023a9fad28b1ecef",
}

STRATS = ("unhedged", "static", "daily", "60min", "30min", "15min")
HEDGED = ("60min", "30min", "15min")
HORIZONS = (1, 2, 3, 5)
TYPES = ("CE", "PE")
PRIMARY = ("sd_gross:60min-static", "sd_gross:30min-60min", "sd_gross:15min-30min",
           "rmse_net_5bp:15min-30min", "rmse_net_10bp:15min-30min")
FAMILY_LABEL = {
    "sd_gross:60min-static": "Gross SD: 60 min $-$ static",
    "sd_gross:30min-60min": "Gross SD: 30 min $-$ 60 min",
    "sd_gross:15min-30min": "Gross SD: 15 min $-$ 30 min",
    "rmse_net_5bp:15min-30min": "Net RMSE, 5 bp: 15 min $-$ 30 min",
    "rmse_net_10bp:15min-30min": "Net RMSE, 10 bp: 15 min $-$ 30 min",
    "sd_gross:60min-daily": "Gross SD: 60 min $-$ daily",
    "rmse_net_5bp:30min-60min": "Net RMSE, 5 bp: 30 min $-$ 60 min",
    "rmse_net_10bp:30min-60min": "Net RMSE, 10 bp: 30 min $-$ 60 min",
}
#: compact labels for tables (captions define them)
FAMILY_SHORT = {
    "sd_gross:60min-static": "SD: 60 $-$ static", "sd_gross:30min-60min": "SD: 30 $-$ 60",
    "sd_gross:15min-30min": "SD: 15 $-$ 30", "rmse_net_5bp:15min-30min": "RMSE 5 bp: 15 $-$ 30",
    "rmse_net_10bp:15min-30min": "RMSE 10 bp: 15 $-$ 30", "sd_gross:60min-daily": "SD: 60 $-$ daily",
}
STRAT_LABEL = {"unhedged": "Unhedged", "static": "Static", "daily": "Daily",
               "60min": "60 min", "30min": "30 min", "15min": "15 min"}


class IntegrityError(RuntimeError):
    """A frozen research output does not have its recorded digest."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_integrity(root: Path = ROOT) -> dict[str, str]:
    """Return the measured digests; raise if any frozen file differs from its recorded digest."""
    measured = {}
    for rel, want in EXPECTED_SHA256.items():
        got = sha256(root / rel)
        measured[rel] = got
        if got != want:
            raise IntegrityError(f"{rel}: SHA-256 {got} != recorded {want}")
    return measured


def load(root: Path = ROOT) -> dict[str, Any]:
    def strict(x):
        raise ValueError(f"non-finite JSON token {x}")
    # every input except the two legacy files must be strict JSON (RFC 8259)
    return {k: (json.loads((root / rel).read_text()) if rel in LEGACY_NONSTRICT
                else json.loads((root / rel).read_text(), parse_constant=strict)) for k, rel in INPUTS.items()}


# --------------------------------------------------------------------------- formatting
MINUS = "\u2212"


def minus(text: str) -> str:
    """Typographic minus for negative numbers (a leading '-' before a digit)."""
    return re.sub(r"(?<![\w.])-(?=\d)", MINUS, text)


def num(x: float, nd: int = 2, sign: bool = False) -> str:
    return minus(f"{x:+,.{nd}f}" if sign else f"{x:,.{nd}f}")


def sci(x: float, nd: int = 1) -> str:
    """Scientific notation as inline maths, e.g. $1.5 \\times 10^{-7}$ (renders on GitHub and in LaTeX)."""
    mant, exp = f"{x:.{nd}e}".split("e")
    return f"${mant} \\times 10^{{{int(exp)}}}$"


def num2word(k: int) -> str:
    return ("none", "one", "two", "three", "four", "five", "six", "seven", "eight")[k] if 0 <= k <= 8 else str(k)


def i(x: int | float) -> str:
    return f"{int(round(x)):,}"


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


def rng(lo: float, hi: float, nd: int = 2, sign: bool = False, unit: str = "") -> str:
    """Closed range: '19.7–45.0%' (en dash), or '+0.75 to +5.97' when signed or negative."""
    sep = "\u00a0to\u00a0" if (sign or lo < 0) else "\u2013"
    return f"{num(lo, nd, sign)}{sep}{num(hi, nd, sign)}{unit}"


def pval(p: float) -> str:
    return f"{p:.4f}"


# --------------------------------------------------------------------------- cell access
def cell_index(src_json: dict) -> dict[tuple, dict]:
    return {(c["horizon"], c["option_type"], c["moneyness"], c["exit_rule"]): c for c in src_json["cells"]}


def by_cost(cell: dict, strat: str, cost: float = 0.0) -> dict:
    return cell["strategies"][strat]["by_cost"][f"{float(cost):.1f}"]


def sd(cell: dict, strat: str, cost: float = 0.0) -> float:
    return by_cost(cell, strat, cost)["sd"]


def rmse(cell: dict, strat: str, cost: float) -> float:
    return by_cost(cell, strat, cost)["rmse"]


def he(cell: dict, strat: str) -> float:
    return by_cost(cell, strat, 0.0)["he"]


def attrition_sum(cells: dict[tuple, dict], key: str, rule: str = "baseline", mny: str | None = None) -> int:
    return sum(c["attrition"][key] for (h, t, m, r), c in cells.items()
               if r == rule and (mny is None or m == mny))


@dataclass
class Values:
    raw: dict[str, Any]
    v: dict[str, Any] = field(default_factory=dict)     # full-precision values
    f: dict[str, str] = field(default_factory=dict)     # formatted presentation strings
    tables: dict[str, str] = field(default_factory=dict)  # markdown tables

    def __getitem__(self, k: str) -> str:
        return self.f[k]


# --------------------------------------------------------------------------- collection
def collect(root: Path = ROOT, check_integrity: bool = True) -> Values:
    digests = verify_integrity(root) if check_integrity else {}
    raw = load(root)
    V = Values(raw)
    V.v["digests"] = digests
    short = lambda h: f"{h[:8]}\u2026{h[-8:]}"  # noqa: E731
    for rel, h in EXPECTED_SHA256.items():
        V.f[f"sha.{Path(rel).stem}"] = short(h)
    for src, h in RAW_ARCHIVE_SHA256.items():
        V.f[f"sha.raw_{src}"] = short(h)
    _data(V)
    _iv(V)
    _pricing(V)
    _development(V)
    _holdout(V)
    _traceable(V)
    _tables(V)
    return V


def _data(V: Values) -> None:
    p = V.raw["profile"]
    c = p["combined"]
    v, f = V.v, V.f
    for k in ("raw_rows", "canonical_rows", "quarantined_rows", "rejected_rows", "unique_physical_contracts",
              "iv_candidate_rows", "trading_days"):
        v[f"data.{k}"] = c[k]
        f[f"data.{k}"] = i(c[k])
    assert c["raw_rows"] == c["canonical_rows"] + c["quarantined_rows"] + c["rejected_rows"]
    v["data.in_both"] = c["contract_overlap"]["in_both"]
    f["data.in_both"] = i(v["data.in_both"])
    for s in ("rahul", "senthil"):
        rec = p["sources"][s]["reconciliation"]
        prof = p["sources"][s]["profile"]
        for k_out, k_in in (("raw", "raw_rows_read"), ("canonical", "canonical_rows"),
                            ("quarantined", "quarantined_rows"), ("rejected", "rejected_malformed_rows")):
            v[f"data.{s}.{k_out}"] = rec[k_in]
            f[f"data.{s}.{k_out}"] = i(rec[k_in])
        for k in ("trading_days", "unique_contracts", "first_trade_date", "last_trade_date"):
            v[f"data.{s}.{k}"] = prof[k]
            f[f"data.{s}.{k}"] = i(prof[k]) if isinstance(prof[k], int) else str(prof[k])
        v[f"data.{s}.iv_candidates"] = prof["flag_counts"]["iv_candidate"]
        f[f"data.{s}.iv_candidates"] = i(v[f"data.{s}.iv_candidates"])
        v[f"data.{s}.zero_volume_pct"] = prof["flag_pct"].get("has_volume")
        cont = p["sources"][s]["continuity"]
        f[f"data.vanish.{s}"] = f"{cont['permanent_disappearance_pct']:.2f}%"
        lag = p["sources"][s]["lag_alignment"]["median_corr_by_lag_minutes"]
        f[f"data.lag0.{s}"] = f"{lag['0']:.3f}"
        f[f"data.lag_other.{s}"] = f"{max(abs(lag[k]) for k in ('-2', '-1', '1', '2')):.2f}"
        f[f"data.zero_vol_pct.{s}"] = f"{100 - prof['flag_pct']['has_volume']:.1f}%"


def _iv(V: Values) -> None:
    m = V.raw["iv"]["manifests"]
    v, f = V.v, V.f
    tot_rel = tot_zero = tot_cand = 0
    for s in ("senthil", "rahul"):
        st = m[s]["final_status"]
        v[f"iv.{s}.status"] = st
        v[f"iv.{s}.candidates"] = m[s]["iv_candidates"]
        v[f"iv.{s}.newton"] = m[s]["newton"]
        v[f"iv.{s}.brent"] = m[s]["brent"]
        assert sum(st.values()) == m[s]["iv_candidates"], s
        assert m[s]["newton"] + m[s]["brent"] == st["reliable"] + st["poorly_identified"] + st["forward_sensitive"]
        tot_rel += st["reliable"]
        tot_zero += st["zero_maturity"]
        tot_cand += m[s]["iv_candidates"]
        f[f"iv.{s}.reliable"] = i(st["reliable"])
        f[f"iv.{s}.reliable_share"] = pct(st["reliable"] / m[s]["iv_candidates"])
    assert tot_cand == V.v["data.iv_candidate_rows"]
    v["iv.reliable"], v["iv.zero_maturity"], v["iv.candidates"] = tot_rel, tot_zero, tot_cand
    v["iv.positive_maturity"] = tot_cand - tot_zero
    v["iv.config_digest"] = m["rahul"]["config_digest"]
    f["iv.reliable"] = i(tot_rel)
    f["iv.zero_maturity"] = i(tot_zero)
    f["iv.candidates"] = i(tot_cand)
    f["iv.positive_maturity"] = i(tot_cand - tot_zero)
    f["iv.reliable_share_pos"] = pct(tot_rel / (tot_cand - tot_zero))
    f["iv.config_digest"] = v["iv.config_digest"]


def _pricing(V: Values) -> None:
    p = V.raw["pricing"]
    v, f = V.v, V.f
    ps = p["benchmarks"]["published_summary"]
    n_pub = ps["values"] + ps["greeks"]
    v["pricing.published"] = n_pub
    f["pricing.published"] = str(n_pub)
    f["pricing.published_prices"] = str(ps["values"])
    f["pricing.published_greeks"] = str(ps["greeks"])
    f["pricing.within_half_unit"] = str(ps["within_half_unit"])
    f["pricing.within_1e4"] = str(ps["within_quantlib_tolerance_1e-4"])
    f["pricing.max_pub_diff"] = sci(ps['max_abs_diff'])
    rel = p["relations"]
    f["pricing.parity_resid"] = sci(rel['parity_max_abs_residual_points'])
    f["pricing.bound_violations"] = str(rel["bound_violations_call"] + rel["bound_violations_put"])
    f["pricing.grid_contracts"] = str(rel["contracts"])
    gr = p["greek_review"]["summary"]
    worst = max(gr[g]["analytic_vs_reference_rel"]["p100"] for g in gr if g != "price")
    v["pricing.greek_max_rel"] = worst
    f["pricing.greek_max_rel"] = sci(worst)
    f["pricing.price_max_rel"] = sci(gr['price']['analytic_vs_reference_rel']['p100'])
    sl = p["monte_carlo"]["rmse_slope"]
    f["pricing.mc_slope_range"] = rng(min(sl[m]["p50"] for m in sl), max(sl[m]["p50"] for m in sl), 3)
    for m in sl:
        f[f"pricing.mc_slope.{m}"] = f"{sl[m]['p50']:.3f}"


def _development(V: Values) -> None:
    d = V.raw["development"]
    v, f = V.v, V.f
    total = 0
    for s in ("rahul", "senthil"):
        cells = cell_index(d["sources"][s])
        V.v[f"dev.{s}.cells"] = cells
        for k in ("initiated", "completed", "broken", "eligible", "no_entry", "starts",
                  "excluded_holdout_crossing", "excluded_sample_end", "eligible_not_initiated", "clean_matched",
                  "truncated_by_expiry"):
            v[f"dev.{s}.{k}"] = attrition_sum(cells, k)
            f[f"dev.{s}.{k}"] = i(v[f"dev.{s}.{k}"])
        v[f"dev.{s}.entry_days"] = d["sources"][s]["n_entry_dates"]
        f[f"dev.{s}.completion"] = pct(v[f"dev.{s}.completed"] / v[f"dev.{s}.initiated"])
        total += v[f"dev.{s}.completed"]
    v["dev.completed_total"] = total
    f["dev.completed_total"] = i(total)
    fam = d["multiplicity"]["families"]
    for name, fm in fam.items():
        summ = fm["by_block"]["10"]["summary"]
        v[f"dev.mult.{name}"] = summ
        v[f"dev.mult.{name}.cells"] = fm["by_block"]["10"]["cells"]
        v[f"dev.mult.{name}.by_block"] = {b: fm["by_block"][b]["summary"] for b in fm["by_block"]}
    r = V.v["dev.rahul.cells"]
    v["dev.rahul.he15_atm"] = [he(r[(h, t, "ATM", "baseline")], "15min") for h in HORIZONS for t in TYPES]


def _holdout(V: Values) -> None:
    h = V.raw["holdout"]
    v, f = V.v, V.f
    assert h["holdout_evaluated"] is True
    cells = cell_index(h["sources"]["rahul"])
    v["ho.cells"] = cells
    v["ho.days"] = h["sources"]["rahul"]["n_entry_dates"]
    f["ho.days"] = str(v["ho.days"])
    for k in ("starts", "no_entry", "eligible", "excluded_holdout_crossing", "excluded_sample_end",
              "eligible_not_initiated", "initiated", "completed", "broken", "clean_matched", "truncated_by_expiry"):
        v[f"ho.{k}"] = attrition_sum(cells, k)
        f[f"ho.{k}"] = i(v[f"ho.{k}"])
        v[f"ho.atm.{k}"] = attrition_sum(cells, k, mny="ATM")
        f[f"ho.atm.{k}"] = i(v[f"ho.atm.{k}"])
    assert v["ho.initiated"] == v["ho.completed"] + v["ho.broken"]
    f["ho.completion"] = pct(v["ho.completed"] / v["ho.initiated"])
    f["dev.rahul.completion"] = pct(V.v["dev.rahul.completed"] / V.v["dev.rahul.initiated"])
    f["ho.atm.completion"] = pct(v["ho.atm.completed"] / v["ho.atm.initiated"])
    e2c = attrition_sum(cells, "completed", rule="E2")
    e2i = attrition_sum(cells, "initiated", rule="E2")
    f["ho.e2_completion"] = pct(e2c / e2i)
    dcells = V.v["dev.rahul.cells"]
    f["dev.rahul.e2_completion"] = pct(attrition_sum(dcells, "completed", rule="E2")
                                       / attrition_sum(dcells, "initiated", rule="E2"))
    # missed 15-minute rebalances, all baseline cells
    for tag, cs in (("ho", cells), ("dev", dcells)):
        sched = missed = 0
        reasons: dict[str, int] = {}
        for (hh, t, m, rule), c in cs.items():
            if rule != "baseline":
                continue
            st = c["strategies"]["15min"]
            n = c["attrition"]["completed"]
            sched += round(st["mean_scheduled"] * n)
            for rr, cnt in st["missed_by_reason"].items():
                reasons[rr] = reasons.get(rr, 0) + cnt
                missed += cnt
        v[f"{tag}.missed15"], v[f"{tag}.sched15"], v[f"{tag}.missed15_reasons"] = missed, sched, reasons
        f[f"{tag}.missed15_rate"] = pct(missed / sched, 2)
        f[f"{tag}.missed15"] = i(missed)
        f[f"{tag}.sched15"] = i(sched)

    inf = h["holdout_inference"]
    v["ho.inference"] = {k: inf[k] for k in ("reps", "blocks", "primary_block", "seed", "alpha", "min_paths")}
    rep = h["replication"]
    fam_cells = {}
    for name in PRIMARY:
        cs = inf["primary"][name]["by_block"]["10"]["cells"]
        fam_cells[name] = {(c["horizon"], c["option_type"]): c for c in cs}
        diffs = [c["diff"] for c in cs]
        v[f"ho.{name}.min"], v[f"ho.{name}.max"] = min(diffs), max(diffs)
        f[f"ho.{name}.range"] = rng(min(diffs), max(diffs), 2, sign=True)
        f[f"ho.{name}.absrange"] = rng(min(abs(x) for x in diffs), max(abs(x) for x in diffs), 2)
        f[f"ho.{name}.class"] = rep[name]["classification"]
        f[f"ho.{name}.agrees"] = f"{rep[name]['agrees']}/8"
        f[f"ho.{name}.holm_same"] = f"{rep[name]['significant_same_direction']}/8"
        f[f"ho.{name}.holm_opp"] = f"{rep[name]['significant_opposite_direction']}/8"
        f[f"ho.{name}.n_lower"] = num2word(sum(1 for d in diffs if d < 0))
        f[f"ho.{name}.n_higher"] = num2word(sum(1 for d in diffs if d > 0))
        f[f"ho.{name}.max_reduction"] = num(max(-d for d in diffs), 2)
        f[f"ho.{name}.holm_sig"] = num2word(rep[name]["significant_same_direction"]
                                            + rep[name]["significant_opposite_direction"])
        v[f"ho.{name}.rep"] = rep[name]
        v[f"ho.{name}.by_block"] = {b: inf["primary"][name]["by_block"][b]["summary"]
                                    for b in inf["primary"][name]["by_block"]}
    v["ho.fam_cells"] = fam_cells
    v["ho.secondary"] = inf["secondary"]
    classes = [rep[n]["classification"] for n in PRIMARY]
    for k in ("replicated", "inconclusive", "contradicted"):
        v[f"ho.n_{k}"] = classes.count(k)
        f[f"ho.n_{k}"] = str(classes.count(k))
    # hourly vs static: absolute and relative SD reduction
    hs = fam_cells["sd_gross:60min-static"]
    red = [-c["diff_pct_of_coarser"] / 100 for c in hs.values()]
    f["ho.hourly_static.pct_range"] = rng(100 * min(red), 100 * max(red), 1, unit="%")
    f["ho.hourly_static.abs_range"] = f["ho.sd_gross:60min-static.absrange"]
    # hedging effectiveness at hourly or finer frequency, 8 primary cells
    atm = {(hh, t): cells[(hh, t, "ATM", "baseline")] for hh in HORIZONS for t in TYPES}
    hes = [he(c, s) for c in atm.values() for s in HEDGED]
    v["ho.he_hourly_or_finer"] = (min(hes), max(hes))
    f["ho.he_hourly_or_finer"] = rng(min(hes), max(hes), 3)
    he_static = [he(c, "static") for c in atm.values()]
    f["ho.he_static"] = rng(min(he_static), max(he_static), 3)
    he60 = [he(c, "60min") for c in atm.values()]
    he15 = [he(c, "15min") for c in atm.values()]
    f["ho.he60"] = rng(min(he60), max(he60), 3)
    f["ho.he15"] = rng(min(he15), max(he15), 3)
    sdred = [1 - math.sqrt(1 - x) for x in hes]
    f["ho.sdred_hourly_or_finer"] = rng(100 * min(sdred), 100 * max(sdred), 1, unit="%")
    datm = {(hh, t): V.v["dev.rahul.cells"][(hh, t, "ATM", "baseline")] for hh in HORIZONS for t in TYPES}
    dhes = [he(c, s) for c in datm.values() for s in HEDGED]
    f["dev.rahul.he_hourly_or_finer"] = rng(min(dhes), max(dhes), 3)
    n_atm = [c["attrition"]["completed"] for c in atm.values()]
    f["ho.atm.n_range"] = f"{min(n_atm)}–{max(n_atm)}"
    v["ho.atm"] = atm
    v["dev.atm"] = datm
    # break-evens
    for pair in ("15min-30min", "30min-60min", "60min-static"):
        be = [c["break_even"][pair]["rmse"].get("break_even_bp") for c in atm.values()]
        poor = [c["bootstrap"]["break_even"][pair]["rmse"]["poorly_identified"] for c in atm.values()]
        v[f"ho.be.{pair}"] = be
        v[f"ho.be.{pair}.poor"] = sum(poor)
        good = [x for x in be if x is not None]
        f[f"ho.be.{pair}.range"] = rng(min(good), max(good), 2)
        f[f"ho.be.{pair}.poor"] = f"{sum(poor)}/8"
        cis = [c["bootstrap"]["break_even"][pair]["rmse"] for c in atm.values()]
        n_zero = sum(1 for b in cis if b["ci95"][0] <= 0)
        n_wide = sum(1 for b in cis if b["ci95"][0] > 0 and (b["ci95_upper_unbounded"] or b["ci95"][1] > 3 * b["ci95"][0]))
        f[f"ho.be.{pair}.n_zero"] = num2word(n_zero)
        f[f"ho.be.{pair}.n_wide"] = num2word(n_wide)
        f[f"ho.be.{pair}.max_upper"] = num(max(b["ci95"][1] for b in cis if not b["ci95_upper_unbounded"]), 2)
    # unique entry dates in the primary cells
    v["ho.primary_dates"] = max(c["n_dates"] for c in hs.values())
    f["ho.primary_dates"] = str(v["ho.primary_dates"])


def _traceable(V: Values) -> None:
    """Pricing, implied-volatility, data and development-diagnostic numbers quoted in the paper."""
    v, f = V.v, V.f
    p = V.raw["pricing"]
    # pricing: quadrature, CRR grid, dense sweep, Monte Carlo, coverage, control-variate bias, throughput
    f["pr.quad_max"] = sci(p['benchmarks']['quadrature_grid']['max_abs_diff_points'])
    for row in p["binomial"]["grid"]:
        f[f"pr.crr_rmse_{row['steps']}"] = f"{row['rmse']:.3g}"
    atm = next(d for d in p["binomial"]["dense_sweep"] if d["moneyness"] == 1.0)
    f["pr.crr_flips"] = f"{atm['sign_changes']} of {atm['pairs']}"
    mc = {r["method"]: r for r in p["monte_carlo"]["results"] if r["contract"] == "call K/S=1.00 30d sigma=0.15"}
    for m in ("standard", "antithetic", "control_variate"):
        f[f"pr.mc_atm_1e6.{m}"] = f"{mc[m]['by_n']['1000000']['rmse']:.2f}"
    cov = p["coverage"]["by_expected_paths"]
    hi = [c["conditional_coverage"] for c in cov if c["expected_paths_in_region"] == "1000-inf"]
    lo = [c["conditional_coverage"] for c in cov if c["expected_paths_in_region"] in ("0-10", "10-100")]
    f["pr.cov_large"] = rng(100 * min(hi), 100 * max(hi), 1, unit="%")
    f["pr.cov_small"] = f"{100 * min(lo):.0f}\u2013{100 * max(lo):.0f}%"
    # in-sample control-variate bias. Principal estimate (as in the pricing validation report): the
    # paired difference between the in-sample and exact-coefficient estimators on the same draws,
    # divided by the SD of one exact-coefficient run; the paired difference cancels the simulation
    # noise common to both. Cross-check: the in-sample estimator's mean error against the
    # closed-form price over its own SD, which also contains that noise.
    def _cvb(cond, paired):
        vals = []
        for row in p["cv_bias"]["results"]:
            if not cond(row["n"]):
                continue
            if paired:
                vals.append(abs(row["paired_cv_in_sample_minus_exact"]["mean"])
                            / math.sqrt(row["variants"]["cv_exact_beta"]["variance"]))
            else:
                vals.append(abs(row["variants"]["cv_in_sample"]["bias_over_sd"]))
        return max(vals)
    v["pr.cv_bias"] = {k: _cvb(c, pr_) for k, c, pr_ in (
        ("paired_100", lambda n: n == 100, True), ("paired_ge1000", lambda n: n >= 1000, True),
        ("direct_100", lambda n: n == 100, False), ("direct_ge1000", lambda n: n >= 1000, False))}
    f["pr.cv_bias_100"] = f"{100 * v['pr.cv_bias']['paired_100']:.1f}%"
    f["pr.cv_bias_ge1000"] = f"{100 * v['pr.cv_bias']['paired_ge1000']:.1f}%"
    f["pr.cv_bias_direct_100"] = f"{100 * v['pr.cv_bias']['direct_100']:.1f}%"
    f["pr.cv_bias_direct_ge1000"] = f"{100 * v['pr.cv_bias']['direct_ge1000']:.1f}%"
    vr = p["monte_carlo"]["variance_reduction_n100k"]
    f["pr.cv_beats_anti"] = f"{sum(1 for r in vr if r['vrf_control_variate'] > r['vrf_antithetic'])} of {len(vr)}"
    atm_vr = [r["vrf_control_variate"] for r in vr if r["moneyness"] == 1.0]
    f["pr.cv_vrf_atm"] = rng(min(atm_vr), max(atm_vr), 1)
    f["pr.prices_per_s"] = f"{p['throughput']['price']['per_second'] / 1e6:.1f}"
    f["pr.greeks_per_s"] = f"{p['throughput']['price_and_5_greeks']['per_second'] / 1e6:.1f}"
    # implied volatility
    sol = V.raw["iv_solver"]["grid"]
    f["iv.syn_cases"] = i(sol["cases"])
    err = sol["abs_sigma_error_converged"]
    f["iv.syn_max_err"] = sci(err['p100'])
    sens = V.raw["iv"]["sensitivity"]
    for s_ in ("senthil", "rahul"):
        f[f"iv.rate100.{s_}"] = f"{sens[s_]['variants']['tbill_plus_100bp']['abs_iv_change_volpts']['p50']:.4f}"
    ivr = V.raw["iv_review"]
    buckets = {"senthil": ("2-4", "5-9", "10-30", "31-90"), "rahul": ("2-4", "5-9", "10-30")}
    n_ci = n_below = 0
    for s_, bs in buckets.items():
        sk = ivr[s_]["skew"]
        shares = [sk[b]["share_negative"] for b in bs]
        means = [sk[b]["mean"] for b in bs]
        f[f"iv.rr_share.{s_}"] = f"{100 * min(shares):.0f}\u2013{100 * max(shares):.0f}%"
        f[f"iv.rr_mean.{s_}"] = minus(f"{min(means):.2f} to {max(means):.2f}")
        for b in bs:
            cis = list(sk[b]["block_length"].values()) + [sk[b][k]["ci95"] for k in ("w0.5", "w2", "snapshot", "liquid")]
            n_ci += len(cis)
            n_below += sum(1 for c in cis if c[1] < 0)
        v[f"iv.rr_buckets.{s_}"] = bs
    f["iv.rr_ci"] = f"{n_below} of {n_ci}"
    for s_ in ("senthil", "rahul"):
        res = ivr[s_]["term"]["results"]
        tot = sig = 0
        for cls, d in res.items():
            if cls.startswith("contemporaneous"):
                continue
            for slope, r in d.items():
                tot += 1
                sig += r["high_minus_low"]["ci95"][1] < 0
        f[f"iv.term_sig.{s_}"] = f"{sig} of {tot}"
        dr = ivr[s_]["drift"]["front"]["all"]["calendar_pct"]
        f[f"iv.drift_share.{s_}"] = f"{100 * dr['share_negative']:.0f}%"
        f[f"iv.drift_mean.{s_}"] = minus(f"{dr['mean']:.1f}%")
        bf = ivr[s_]["butterfly"]["filters"]
        f[f"iv.bfly_orig.{s_}"] = f"{100 * bf['original_eligible']['violation_beyond_rounding_share']:.1f}%"
        f[f"iv.bfly_strict.{s_}"] = f"{100 * bf['plus_calm_minute_abs_dS_le_median']['violation_beyond_rounding_share']:.1f}%"
    f["iv.expiry_collapse.senthil"] = minus(f"{ivr['senthil']['drift']['expiry_day']['all']['calendar_pct']['mean']:.0f}%")
    q = ivr["rahul"]["carry"]["by_maturity"]["10-20"]["implied_q_pct"]
    f["iv.q_rahul_10_20"] = minus(f"{q['mean']:.2f}%")
    off = ivr["rahul"]["vendor"]["regimes"]
    f["iv.vendor_off_b"] = f"{off['B_2025-08_to_11']['offset_hours_median_of_daily_by_dte'][1]:.1f}"
    f["iv.vendor_off_c"] = f"{off['C_2025-12_on']['offset_hours_median_of_daily_by_dte'][1]:.1f}"
    # development diagnostics
    rv = V.raw["review"]
    cells = rv["decomposition"]["cells"]
    five = [c for c in cells if c["horizon"] == 5]
    vega = [c[s]["variance_share"]["vega"] for c in five for s in ("30min", "15min")]
    ovn = [c[s]["overnight_vs_intraday_variance_share"]["overnight"] for c in five for s in ("30min", "15min")]
    f["dev.vega_share"] = f"{100 * min(vega):.0f}\u2013{100 * max(vega):.0f}%"
    f["dev.overnight_share"] = f"{100 * min(ovn):.0f}\u2013{100 * max(ovn):.0f}%"
    budget = [c["attribution_by_path_type"]["budget_spanning_paths"] / c["var15_minus_var30"]
              for c in cells if c["source"] == "rahul" and c["horizon"] == 5]
    f["dev.budget_share"] = f"{100 * min(budget):.0f}%" if round(100 * min(budget)) == round(100 * max(budget)) \
        else f"{100 * min(budget):.0f}\u2013{100 * max(budget):.0f}%"
    npaths = sorted({c["paths_spanning_budget"] for c in cells if c["source"] == "rahul" and c["horizon"] == 5})
    f["dev.budget_paths"] = " or ".join(str(x) for x in npaths)
    acc = rv["audit"]["accounting"]
    f["dev.audit_max"] = sci(acc['max_abs_diff_identity_vs_ledger'])
    f["dev.audit_ledgers"] = i(acc["n_ledgers"])
    rc = V.raw["reconciliation"]["summary"]
    f["dev.recon_paths"] = i(rc["n_completed"])
    f["dev.recon_comparisons"] = i(rc["comparisons"])
    f["dev.recon_max"] = sci(rc['max_abs_diff_points'])
    dep = rv["review"]["ce_pe_dependence"]
    corr = [d[s] for d in dep.values() for s in ("60min", "15min")]
    f["dev.cepe_corr"] = f"{min(corr):.2f}\u2013{max(corr):.2f}"
    syn = V.raw["synthetic"]
    f["syn.theory"] = f"{syn['theory']['ratio_15_over_60']['H1']:.3f}"
    f["syn.sims"] = ", ".join(f"{c['ratio_15_over_60']:.3f}" for c in syn["convergence"]["H1"])
    ipw = []
    retro = []
    for s_ in ("rahul", "senthil"):
        for hz in rv["review"]["sources"][s_]["survivorship"]["horizons"].values():
            for cell in hz["cells"].values():
                u = cell["unweighted"]["15min"]
                ipw.append(abs(cell["prospective_ipw"]["15min"] / u - 1))
                retro.append(abs(cell["retrospective_move_tercile"]["sd"]["15min"] / u - 1))
    f["dev.ipw_max"] = f"{100 * max(ipw):.0f}%"
    f["dev.retro_max"] = f"{100 * max(retro):.0f}%"
    # development multiplicity headline counts (block 10)
    for name in PRIMARY:
        s_ = v[f"dev.mult.{name}"]
        f[f"dev.mult.{name}.holm_neg"] = str(s_["holm"]["negative"])
        f[f"dev.mult.{name}.holm_pos"] = str(s_["holm"]["positive"])
        f[f"dev.mult.{name}.ci_neg"] = str(s_["percentile_ci_excludes_zero_negative"])
    # development ATM break-even ranges (Rahul and Senthil H1, H5 headline cells)
    for pair in ("15min-30min", "30min-60min"):
        vals = []
        for s_ in ("rahul", "senthil"):
            cs = v[f"dev.{s_}.cells"]
            for hh in (1, 5):
                for t in TYPES:
                    be = cs[(hh, t, "ATM", "baseline")]["break_even"][pair]["rmse"].get("break_even_bp")
                    if be is not None:
                        vals.append(be)
        f[f"dev.be.{pair}"] = rng(min(vals), max(vals), 1)
    # one illustrative holdout cell (H5 CE)
    c = v["ho.atm"][(5, "CE")]
    for s_ in ("static", "60min", "30min", "15min", "unhedged"):
        f[f"ill.sd.{s_}"] = num(sd(c, s_), 1)
        f[f"ill.rmse5.{s_}"] = num(rmse(c, s_, 5.0), 1)
        f[f"ill.mean5.{s_}"] = num(by_cost(c, s_, 5.0)["mean"], 1)
        f[f"ill.mean0.{s_}"] = num(by_cost(c, s_, 0.0)["mean"], 1)
        f[f"ill.cost1.{s_}"] = num(c["strategies"][s_]["by_cost"]["1.0"]["mean_cost"], 2)
        f[f"ill.cost5.{s_}"] = num(c["strategies"][s_]["by_cost"]["5.0"]["mean_cost"], 1)
    f["ill.n"] = str(c["attrition"]["completed"])
    f["ill.trades15"] = f"{c['strategies']['15min']['mean_trades']:.0f}"
    f["ill.trades60"] = f"{c['strategies']['60min']['mean_trades']:.0f}"
    # secondary / robustness numbers used in prose
    sec = v["ho.secondary"]
    for mny in ("OTM", "ITM"):
        f[f"ho.sec.{mny}.hourly"] = str(sec[mny]["sd_gross:60min-static"]["by_block"]["10"]["summary"]["holm"]["negative"])
    for b in ("5", "20"):
        f[f"ho.blk{b}.30_60"] = str(v["ho.sd_gross:30min-60min.by_block"][b]["holm"]["negative"])
    n_ci = sum(1 for cc in v["ho.fam_cells"]["sd_gross:30min-60min"].values() if cc["ci95"][1] < 0)
    f["ho.30_60.ci_neg"] = str(n_ci)
    fh = V.raw["holdout"]["full_horizon_sensitivity"]["cells"]
    mx = 0.0
    for cell in fh:
        a, b2 = cell["all_completed"]["sd_gross"], cell["full_horizon"]["sd_gross"]
        for s_ in HEDGED:
            mx = max(mx, abs(b2[s_] / a[s_] - 1))
    f["ho.full_horizon_max"] = f"{100 * mx:.1f}%"
    t5 = [sum(v[f"{tag}.atm"][(5, t)]["survivorship"]["terciles"][2][k] for t in TYPES) for tag in ("ho", "dev")
          for k in ("completed", "initiated")]
    f["ho.large_tercile_h5"] = f"{100 * t5[0] / t5[1]:.0f}%"
    f["dev.large_tercile_h5"] = f"{100 * t5[2] / t5[3]:.0f}%"


# --------------------------------------------------------------------------- tables
def md_table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or ("l" + "r" * (len(header) - 1))
    # pandoc sets LaTeX column widths from the dash counts of the separator line: make them
    # proportional to the widest cell of each column (header words may wrap)
    widths = []
    for k in range(len(header)):
        body = max([len(r[k]) + (3 if "\u00a0" in r[k] else 0) for r in rows] or [3])  # unbreakable
        vis = re.sub(r"\$|\\mathrm|\\[a-z]+|[{}_^]", "", header[k])
        head = max(len(w) for w in vis.split()) if vis.strip() else 3
        w = max(3, body, head, min(len(vis), 14)) + 2
        widths.append(w + 2 if k == 0 else w)

    def sep(a, w):
        d = "-" * w
        return {"l": ":" + d, "r": d + ":", "c": ":" + d + ":"}[a]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep(a, w) for a, w in zip(align, widths)) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _tables(V: Values) -> None:
    v, T = V.v, V.tables
    # ---- data reconciliation
    rows = []
    for label, key, fmt in (("Coverage (trade dates)", None, None),
                            ("Trading days in archive", "trading_days", i),
                            ("Raw minute-bar rows", "raw", i), ("Canonical rows", "canonical", i),
                            ("Quarantined rows", "quarantined", i), ("Rejected (malformed) rows", "rejected", i),
                            ("Unique physical contracts", "unique_contracts", i),
                            ("IV candidates", "iv_candidates", i)):
        if key is None:
            rows.append([label] + [f"{v[f'data.{s}.first_trade_date']} to {v[f'data.{s}.last_trade_date']}"
                                   for s in ("senthil", "rahul")] + ["2024-01-01 to 2026-07-24"])
            continue
        vals = [v[f"data.{s}.{key}"] for s in ("senthil", "rahul")]
        comb = {"trading_days": v["data.trading_days"], "raw": v["data.raw_rows"],
                "canonical": v["data.canonical_rows"], "quarantined": v["data.quarantined_rows"],
                "rejected": v["data.rejected_rows"], "unique_contracts": v["data.unique_physical_contracts"],
                "iv_candidates": v["data.iv_candidate_rows"]}[key]
        rows.append([label] + [fmt(x) for x in vals] + [fmt(comb)])
    rel = {s: v[f"iv.{s}.status"]["reliable"] for s in ("senthil", "rahul")}
    rows.append(["Reliable implied volatilities"] + [i(rel["senthil"]), i(rel["rahul"]), i(v["iv.reliable"])])
    T["data_reconciliation"] = md_table(["", "Senthil (2024)", "Rahul (2025–26)", "Combined"], rows)

    # ---- IV status
    order = ["zero_maturity", "no_forward", "dispersed_forward", "below_lower_bound", "above_upper_bound",
             "outside_bracket", "numerical_failure", "vega_too_small", "poorly_identified",
             "forward_sensitive", "reliable"]
    label = {"zero_maturity": "Zero maturity ($T=0$)", "no_forward": "No parity forward",
             "dispersed_forward": "Dispersed forward (spread > 0.2%)",
             "below_lower_bound": "Below no-arbitrage lower bound", "above_upper_bound": "Above upper bound",
             "outside_bracket": "Outside solver bracket", "numerical_failure": "Not converged",
             "vega_too_small": "Vega too small", "poorly_identified": "Poorly identified (half-tick width > 1 vol pt)",
             "forward_sensitive": "Forward-sensitive (forward-induced error > 1 vol pt)",
             "reliable": "**Reliable**"}
    rows = [[label[k]] + [i(v[f"iv.{s}.status"][k]) for s in ("senthil", "rahul")]
            + [i(sum(v[f"iv.{s}.status"][k] for s in ("senthil", "rahul")))] for k in order]
    rows.append(["Total (= IV candidates)"] + [i(v[f"iv.{s}.candidates"]) for s in ("senthil", "rahul")]
                + [i(v["iv.candidates"])])
    T["iv_status"] = md_table(["Final status", "Senthil", "Rahul", "Combined"], rows)

    # ---- development and holdout sample reconciliation (baseline exit, all 72 configurations per day)
    def wf(tag):
        g = lambda k: v[f"{tag}.{k}"]  # noqa: E731
        return [g("starts"), g("no_entry"), g("eligible"), g("excluded_holdout_crossing"),
                g("excluded_sample_end"), g("eligible_not_initiated"), g("initiated"), g("broken"),
                g("completed"), g("truncated_by_expiry"), g("clean_matched")]
    labels = ["Potential configurations", "No contract selected", "Contract selected",
              "Excluded: crosses holdout boundary", "Excluded: ends after sample end", "Not initiated",
              "Initiated", "Broken (P&L unidentified)", "Completed", "of which shortened by expiry",
              "of which clean (no missed 15-min rebalance)"]
    cols = [wf("dev.senthil"), wf("dev.rahul"), wf("ho")]
    rows = [[labels[k]] + [i(c[k]) for c in cols] for k in range(len(labels))]
    rows.append(["Completed / initiated", pct(v["dev.senthil.completed"] / v["dev.senthil.initiated"]),
                 pct(v["dev.rahul.completed"] / v["dev.rahul.initiated"]), pct(v["ho.completed"] / v["ho.initiated"])])
    T["sample_waterfall"] = md_table(["Step (baseline exit rule)", "Senthil development", "Rahul development",
                                      "Rahul holdout"], rows)

    # ---- development headline (ATM, gross SD)
    rows = []
    for s, lab in (("senthil", "Senthil"), ("rahul", "Rahul")):
        cs = v[f"dev.{s}.cells"]
        for hh in HORIZONS:
            for t in TYPES:
                c = cs[(hh, t, "ATM", "baseline")]
                rows.append([f"{lab} H{hh} {t}", i(c["attrition"]["completed"])]
                            + [num(sd(c, st), 1) for st in STRATS] + [num(he(c, "15min"), 3)])
    T["dev_atm_sd"] = md_table(["Cell", "$n$", "Unhedged", "Static", "Daily", "60 min", "30 min", "15 min",
                                "HE 15 min"], rows)

    # ---- development multiplicity
    rows = []
    for name in PRIMARY + ("sd_gross:60min-daily",):
        s_ = v[f"dev.mult.{name}"]
        bb = v[f"dev.mult.{name}.by_block"]
        neg_first = name.startswith("sd_gross")
        def cnt(d):  # noqa: E306
            return f"{d['negative']} / {d['positive']}"
        rows.append([FAMILY_SHORT[name], str(s_["m"]), str(s_["finer_lower_point"]),
                     f"{s_['percentile_ci_excludes_zero_negative']} / {s_['percentile_ci_excludes_zero_positive']}",
                     cnt(s_["holm"]), cnt(s_["romano_wolf_maxT"]), cnt(bb["5"]["holm"]), cnt(bb["20"]["holm"])])
    T["dev_multiplicity"] = md_table(["Family", "Cells", "Finer lower", "CI excl. 0", "Holm", "Romano\u2013Wolf",
                                      "Holm, block 5", "Holm, block 20"], rows)

    # ---- holdout primary summary
    rows = []
    for name in PRIMARY:
        rep = v[f"ho.{name}.rep"]
        cs = v["ho.fam_cells"][name].values()
        n_ci = sum(1 for c in cs if (c["ci95"][1] < 0 if c["diff"] < 0 else c["ci95"][0] > 0))
        rows.append([FAMILY_SHORT[name], V.f[f"ho.{name}.range"], f"{rep['agrees']}/8",
                     f"{rep['significant_same_direction']}/8", f"{rep['significant_opposite_direction']}/8",
                     f"{v[f'ho.{name}.by_block']['10']['romano_wolf_maxT']['negative'] + v[f'ho.{name}.by_block']['10']['romano_wolf_maxT']['positive']}/8",
                     rep["classification"].capitalize()])
    T["ho_primary"] = md_table(["Family (finer $-$ coarser)", "Holdout differences (points)", "Sign agrees",
                                "Holm, dev. direction", "Holm, opposite", "Romano\u2013Wolf", "Classification"],
                               rows, "lrrrrrl")

    # ---- holdout per-cell detail: one table per pair of families
    def detail(names):
        rows = []
        for hh in HORIZONS:
            for t in TYPES:
                row = [f"H{hh} {t}", str(v["ho.fam_cells"][names[0]][(hh, t)]["n_paths"])]
                for name in names:
                    c = v["ho.fam_cells"][name][(hh, t)]
                    dev = next(x["development_diff"] for x in v[f"ho.{name}.rep"]["cells"]
                               if x["horizon"] == hh and x["option_type"] == t)
                    row += [num(dev, 2, True), num(c["diff"], 2, True),
                            f"[{num(c['ci95'][0], 2)},\u00a0{num(c['ci95'][1], 2)}]", pval(c["p_holm"])]
                rows.append(row)
        return rows
    T["ho_detail_sd"] = md_table(
        ["Cell", "$n$", "Dev.", "Holdout", "95% CI", "$p_{\\mathrm{Holm}}$",
         "Dev.", "Holdout", "95% CI", "$p_{\\mathrm{Holm}}$",
         "Dev.", "Holdout", "95% CI", "$p_{\\mathrm{Holm}}$"], detail(PRIMARY[:3]))
    T["ho_detail_rmse"] = md_table(
        ["Cell", "$n$", "Dev.", "Holdout", "95% CI", "$p_{\\mathrm{Holm}}$",
         "Dev.", "Holdout", "95% CI", "$p_{\\mathrm{Holm}}$"], detail(PRIMARY[3:]))
    # split SD detail into two narrower tables for layout
    T["ho_detail_sd_a"] = md_table(
        ["Cell", "$n$", "Dev.", "Holdout", "95% CI", "$p_{\\mathrm{Holm}}$",
         "Dev.", "Holdout", "95% CI", "$p_{\\mathrm{Holm}}$"], detail(PRIMARY[:2]))
    T["ho_detail_sd_b"] = md_table(
        ["Cell", "$n$", "Dev.", "Holdout", "95% CI", "$p_{\\mathrm{Holm}}$"], detail(PRIMARY[2:3]))

    # ---- holdout SD levels and HE
    rows = []
    for (hh, t), c in v["ho.atm"].items():
        d = v["dev.atm"][(hh, t)]
        ci15 = c["bootstrap"]["he_gross"]["15min"]
        rows.append([f"H{hh} {t}", i(c["attrition"]["completed"])] + [num(sd(c, s), 1) for s in STRATS]
                    + [num(he(c, "60min"), 3), f"{num(he(c, '15min'), 3)} [{num(ci15[0], 3)}, {num(ci15[1], 3)}]",
                       num(he(d, "15min"), 3)])
    T["ho_sd_he"] = md_table(["Cell", "$n$", "Unh.", "Static", "Daily", "60", "30", "15", "HE 60",
                              "HE 15 [95% CI]", "Dev. HE 15"], rows)

    # ---- holdout net RMSE by cost (static / 60 / 30 / 15)
    rows = []
    for (hh, t), c in v["ho.atm"].items():
        rows.append([f"H{hh} {t}"] + ["/".join(num(rmse(c, s, cost), 1) for s in ("static", "60min", "30min", "15min"))
                                      for cost in (0, 2, 5, 10)])
    T["ho_rmse_cost"] = md_table(["Cell", "0 bp", "2 bp", "5 bp", "10 bp"], rows)

    # ---- break-even
    rows = []
    for (hh, t), c in v["ho.atm"].items():
        row = [f"H{hh} {t}"]
        for pair in ("15min-30min", "30min-60min", "60min-static"):
            be = c["break_even"][pair]["rmse"].get("break_even_bp")
            b = c["bootstrap"]["break_even"][pair]["rmse"]
            dcell = v["dev.atm"][(hh, t)]
            dbe = dcell["break_even"][pair]["rmse"].get("break_even_bp")
            hi = "∞" if b["ci95_upper_unbounded"] else num(b["ci95"][1], 2)
            flag = "†" if b["poorly_identified"] else ""
            row += [("n/a" if be is None else num(be, 2)), f"[{num(b['ci95'][0], 2)},\u00a0{hi}]{flag}",
                    ("none" if dbe is None else num(dbe, 2))]
        rows.append(row)
    T["ho_break_even"] = md_table(["Cell", "15 vs 30", "95% CI", "Dev.", "30 vs 60", "95% CI", "Dev.",
                                   "60 vs static", "95% CI", "Dev."], rows)

    # ---- block-length sensitivity
    rows = []
    for name in PRIMARY:
        bb = v[f"ho.{name}.by_block"]
        rows.append([FAMILY_SHORT[name]] + [
            f"{bb[b]['holm']['negative']} / {bb[b]['holm']['positive']} (RW {bb[b]['romano_wolf_maxT']['negative'] + bb[b]['romano_wolf_maxT']['positive']})"
            for b in ("5", "10", "20")])
    T["ho_blocks"] = md_table(["Family (finer $-$ coarser)", "Block 5", "Block 10 (primary)", "Block 20"], rows)

    # ---- secondary OTM / ITM
    rows = []
    for mny in ("OTM", "ITM"):
        for name in PRIMARY:
            s_ = v["ho.secondary"][mny][name]["by_block"]["10"]["summary"]
            rows.append([mny, FAMILY_SHORT[name], f"{s_['finer_lower_point']}/8",
                         f"{s_['holm']['negative']}/8", f"{s_['holm']['positive']}/8"])
    T["ho_secondary"] = md_table(["Moneyness", "Family", "Finer lower (point)", "Holm, finer lower",
                                  "Holm, finer higher"], rows, "llrrr")

    # ---- scenario sensitivities: max abs relative change of hedged SD (8 ATM cells)
    rows = []
    for sc in ("delta_updated", "delta_additive", "delta_updated_trading_clock", "zero_financing",
               "implied_carry", "iv_fallback"):
        out = []
        for tag in ("ho", "dev"):
            mx = mxm = 0.0
            for (hh, t), c in v[f"{tag}.atm"].items():
                for s in HEDGED:
                    base = sd(c, s)
                    alt = c["scenarios"][sc][s]["sd_gross"]
                    mx = max(mx, abs(alt / base - 1))
                mxm = max(mxm, abs(c["scenarios"][sc]["15min"]["mean_gross"] - by_cost(c, "15min")["mean"]))
            out += [pct(mx, 1), num(mxm, 2)]
        rows.append([sc.replace("_", " "), out[0], out[2], out[1], out[3]])
        V.v[f"scen.{sc}"] = out
    T["ho_scenarios"] = md_table(["Scenario", "Holdout: max. abs. relative change, hedged SD",
                                  "Development (Rahul)", "Holdout: max. abs. change, 15-min mean (points)",
                                  "Development (Rahul)"], rows)
    mx_he = max(abs(float(V.v[f"scen.{sc}"][0].rstrip("%"))) for sc in
                ("delta_updated", "delta_additive", "delta_updated_trading_clock", "iv_fallback"))
    V.f["ho.delta_scen_max"] = f"{mx_he:.1f}%"
    V.f["ho.implied_carry_max"] = V.v["scen.implied_carry"][0]
    V.f["dev.implied_carry_max"] = V.v["scen.implied_carry"][2]

    # ---- survivorship
    rows = []
    for (hh, t), c in v["ho.atm"].items():
        terc = c["survivorship"]["terciles"]
        d = v["dev.atm"][(hh, t)]
        dterc = d["survivorship"]["terciles"]
        am = c["abs_log_move"]
        rows.append([f"H{hh} {t}", f"{c['attrition']['completed']}/{c['attrition']['initiated']}",
                     " / ".join(pct(x["completion_rate"], 0) for x in terc),
                     " / ".join(pct(x["completion_rate"], 0) for x in dterc),
                     f"{pct(am['completed']['median'], 2)} / {pct(am['broken']['median'], 2)}",
                     f"{num(sd(c, '15min'), 2)} → {num(c['survivorship']['reweighted']['15min']['sd_gross'], 2)}"])
    T["ho_survivorship"] = md_table(["Cell", "Completed / initiated", "Completion by move tercile (holdout)",
                                     "Same (development)", "Median abs. log move, completed / broken",
                                     "SD 15 min, reweighted"], rows)


def headline_registry(V: Values) -> dict[str, str]:
    """Formatted headline values that public documents must quote consistently."""
    f = V.f
    return {
        "raw observations": f["data.raw_rows"],
        "canonical observations": f["data.canonical_rows"],
        "quarantined observations": f["data.quarantined_rows"],
        "unique physical contracts": f["data.unique_physical_contracts"],
        "IV candidates": f["iv.candidates"],
        "positive-maturity IV candidates": f["iv.positive_maturity"],
        "reliable IVs": f["iv.reliable"],
        "Rahul development completed": f["dev.rahul.completed"],
        "Senthil development completed": f["dev.senthil.completed"],
        "development completed total": f["dev.completed_total"],
        "holdout trading days": f["ho.days"],
        "holdout initiated": f["ho.initiated"],
        "holdout completed": f["ho.completed"],
        "holdout broken": f["ho.broken"],
        "holdout completion": f["ho.completion"],
        "primary ATM initiated": f["ho.atm.initiated"],
        "primary ATM completed": f["ho.atm.completed"],
        "hourly vs static SD reduction (%)": f["ho.hourly_static.pct_range"],
        "hourly vs static SD reduction (points)": f["ho.hourly_static.abs_range"],
        "HE hourly or finer": f["ho.he_hourly_or_finer"],
        "max sub-hourly gross SD change": f["ho.sd_gross:30min-60min.max_reduction"],
        "15 vs 30 net RMSE 5 bp": f["ho.rmse_net_5bp:15min-30min.range"],
        "15 vs 30 net RMSE 10 bp": f["ho.rmse_net_10bp:15min-30min.range"],
    }


if __name__ == "__main__":  # pragma: no cover - manual inspection
    V = collect()
    for k, s in headline_registry(V).items():
        print(f"{k:45s} {s}")
