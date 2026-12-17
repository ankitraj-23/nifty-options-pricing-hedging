"""Figures and ``reports/hedging_development.md`` from the Phase 5A outputs.

Run (after ``hedging.experiment``, ``hedging.stats``, ``hedging.reconcile``, ``hedging.synthetic``,
``hedging.review``, ``hedging.audit`` and ``hedging.decompose``)::

    PYTHONPATH=src python -m hedging.report

Reads ``reports/hedging_development.json`` (aggregates), ``reports/hedging_reconciliation.json``,
``reports/hedging_synthetic.json``, ``reports/hedging_review.json`` (review analyses) and, for distributions, cost curves, the influence diagnostic
and the example path, the local (git-ignored) per-path Parquet outputs.  Every comparative
statement in the markdown is computed from these inputs.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from . import engine  # noqa: E402
from .experiment import OUT  # noqa: E402
from .ledger import reference_ledger  # noqa: E402
from . import report_review as RV  # noqa: E402
from .stats import COSTS_BP, HEDGED, PAIRS, REPORT_JSON, result_index  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "reports/figures/hedging"
MD = REPO_ROOT / "reports/hedging_development.md"
RECON_JSON = REPO_ROOT / "reports/hedging_reconciliation.json"
SYN_JSON = REPO_ROOT / "reports/hedging_synthetic.json"

# Validated palette (dataviz reference instance). Strategies are ordered by frequency: grey for
# the unhedged baseline, an ordinal blue ramp (light -> dark) for static .. 15 minutes.
BLUE, ORANGE = "#257de0", "#f47230"
GREY = "#9c9c9c"
RAMP = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
STRAT_COLOR = {"unhedged": GREY, "static": RAMP[0], "daily": RAMP[1], "60min": RAMP[2],
               "30min": RAMP[3], "15min": RAMP[5]}
TYPE_COLOR = {"CE": BLUE, "PE": ORANGE}
SRC_LABEL = {"senthil": "Senthil (2024)", "rahul": "Rahul (2025 - Mar 2026)"}
LABEL = {"unhedged": "Unhedged", "static": "Static", "daily": "Daily", "60min": "60 min",
         "30min": "30 min", "15min": "15 min"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
HEADLINE = (("rahul", 1), ("senthil", 1), ("senthil", 5), ("rahul", 5))
BUDGET_DAY = date(2026, 2, 1)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2.0, "legend.frameon": False,
})


def _save(fig, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)
    return f"figures/hedging/{name}"


def f(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    return f"{x:,.{nd}f}"


def ci_s(c, nd=2):
    return "n/a" if not c or c[0] is None else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def excludes_zero(c):
    return bool(c and c[0] is not None and (c[0] > 0 or c[1] < 0))


class Data:
    def __init__(self):
        self.agg = json.loads(REPORT_JSON.read_text())
        self.recon = json.loads(RECON_JSON.read_text())
        self.syn = json.loads(SYN_JSON.read_text())
        rv = RV.load_review()
        self.rv, self.audit, self.dec = rv["review"], rv["audit"], rv["decomposition"]
        self._paths, self._res = {}, {}

    def cell(self, src, h, ot, mny="ATM", rule="baseline"):
        return next(c for c in self.agg["sources"][src]["cells"] if c["horizon"] == h and
                    c["option_type"] == ot and c["moneyness"] == mny and c["exit_rule"] == rule)

    def cells(self, rule="baseline"):
        for src in ("rahul", "senthil"):
            for c in self.agg["sources"][src]["cells"]:
                if c["exit_rule"] == rule:
                    yield c

    def paths(self, src):
        if src not in self._paths:
            self._paths[src] = pq.read_table(OUT / src / "paths.parquet").to_pylist()
            self._res[src] = result_index(pq.read_table(OUT / src / "results.parquet"))
        return self._paths[src]

    def arrays(self, src, h, ot, mny="ATM", rule="baseline", scenario="baseline", where=None):
        ps = [p for p in self.paths(src) if p["horizon"] == h and p["option_type"] == ot and
              p["moneyness"] == mny and p["exit_rule"] == rule and p["outcome"] == "completed"]
        if where is not None:
            ps = [p for p in ps if where(p)]
        idx, cols = self._res[src]
        g, t = {}, {}
        for s in engine.STRATEGIES:
            ii = np.array([idx[(p["entry_id"], h, rule, s, scenario)] for p in ps], dtype=np.int64)
            g[s] = cols["gross"][ii] * cols["discount"][ii]
            t[s] = cols["turnover_fv"][ii] * cols["discount"][ii]
        return ps, g, t


# ----------------------------------------------------------------------------- figures
def fig_distributions(D: Data) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (src, h) in zip(axes, (("rahul", 1), ("senthil", 5))):
        for j, ot in enumerate(("CE", "PE")):
            _, g, _ = D.arrays(src, h, ot)
            pos = np.arange(6) + (j - 0.5) * 0.36
            bp = ax.boxplot([g[s] for s in engine.STRATEGIES], positions=pos, widths=0.3, whis=(5, 95),
                            showfliers=False, patch_artist=True, medianprops={"color": INK, "lw": 1.2})
            for b in bp["boxes"]:
                b.set(facecolor=TYPE_COLOR[ot], alpha=0.55, edgecolor=TYPE_COLOR[ot])
            ax.plot([], [], color=TYPE_COLOR[ot], lw=6, alpha=0.55, label=f"ATM {ot}")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(6), [LABEL[s] for s in engine.STRATEGIES])
        ax.set_title(f"{SRC_LABEL[src]}, H = {h} day{'s' if h > 1 else ''}: gross discounted terminal P&L")
        ax.set_ylabel("index points per option unit")
        ax.legend(loc="upper right")
    fig.text(0.01, -0.02, "Boxes: interquartile range; whiskers: 5th-95th percentile; completed paths, "
             "zero hedge cost.", fontsize=8, color=INK2)
    return _save(fig, "fig01_pnl_distributions.png")


def fig_sd_vs_frequency(D: Data) -> str:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=False)
    x = np.arange(6)
    for ax, (src, h) in zip(axes, HEADLINE):
        for ot in ("CE", "PE"):
            st = D.cell(src, h, ot)["strategies"]
            ax.plot(x, [st[s]["by_cost"]["0.0"]["sd"] for s in engine.STRATEGIES], color=TYPE_COLOR[ot],
                    marker="o", ms=5, label=f"{ot} gross")
            ax.plot(x, [st[s]["by_cost"]["5.0"]["sd"] for s in engine.STRATEGIES], color=TYPE_COLOR[ot],
                    ls="--", marker="s", ms=4, label=f"{ot} net 5 bp")
        ax.set_xticks(x, [LABEL[s] for s in engine.STRATEGIES], rotation=35)
        ax.set_title(f"{src.capitalize()} H={h}, ATM")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("SD of discounted terminal P&L (points)")
    axes[0].legend(fontsize=7)
    return _save(fig, "fig02_sd_vs_frequency.png")


def fig_rmse_vs_cost(D: Data) -> str:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    k = np.linspace(0, 10, 101)
    for ax, (src, h) in zip(axes, HEADLINE):
        _, g, t = D.arrays(src, h, "CE")
        for s in engine.STRATEGIES:
            if s == "daily" and h == 1:
                continue
            r = [math.sqrt(np.mean((g[s] - kk * 1e-4 * t[s]) ** 2)) for kk in k]
            ax.plot(k, r, color=STRAT_COLOR[s], lw=1.8, label=LABEL[s])
        ax.set_title(f"{src.capitalize()} H={h}, ATM CE")
        ax.set_xlabel("one-way hedge cost (bp, hypothetical)")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("RMSE of net P&L about zero (points)")
    axes[2].legend(fontsize=7)
    return _save(fig, "fig03_rmse_vs_cost.png")


def fig_turnover(D: Data) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    x = np.arange(6)
    for ax, (src, h) in zip(axes, (("rahul", 1), ("senthil", 5))):
        for j, ot in enumerate(("CE", "PE")):
            st = D.cell(src, h, ot)["strategies"]
            ax.bar(x + (j - 0.5) * 0.38, [st[s]["mean_turnover_units"] for s in engine.STRATEGIES],
                   width=0.36, color=TYPE_COLOR[ot], label=f"ATM {ot}")
        ax.set_xticks(x, [LABEL[s] for s in engine.STRATEGIES])
        ax.set_title(f"{SRC_LABEL[src]}, H = {h}: mean hedge turnover")
        ax.set_ylabel("sum |change in hedge| (index units per option)")
        ax.legend()
    return _save(fig, "fig04_turnover.png")


def fig_he_vs_cost(D: Data) -> str:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, (src, h) in zip(axes, HEADLINE):
        st = D.cell(src, h, "CE")["strategies"]
        for s in HEDGED:
            if s == "daily" and h == 1:
                continue
            b = st[s]["by_cost"]["2.0"]
            ax.scatter(b["mean_cost"], st[s]["by_cost"]["0.0"]["he"], s=60, color=STRAT_COLOR[s],
                       edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(LABEL[s], (b["mean_cost"], st[s]["by_cost"]["0.0"]["he"]), xytext=(5, -3),
                        textcoords="offset points", fontsize=7, color=INK)
        ax.set_title(f"{src.capitalize()} H={h}, ATM CE")
        ax.set_xlabel("mean hedge cost at 2 bp (points)")
    axes[0].set_ylabel("hedging effectiveness (gross)")
    return _save(fig, "fig05_effectiveness_vs_cost.png")


def fig_gross_net(D: Data) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    costs = ("0.0", "2.0", "5.0", "10.0")
    cc = [RAMP[1], RAMP[2], RAMP[4], RAMP[5]]
    x = np.arange(5)
    for ax, (src, h) in zip(axes, (("rahul", 1), ("senthil", 5))):
        st = D.cell(src, h, "CE")["strategies"]
        for j, c in enumerate(costs):
            ax.bar(x + (j - 1.5) * 0.2, [st[s]["by_cost"][c]["rmse"] for s in HEDGED], width=0.18,
                   color=cc[j], label=f"{float(c):g} bp")
        ax.set_xticks(x, [LABEL[s] for s in HEDGED])
        ax.set_title(f"{src.capitalize()} H={h}, ATM CE: RMSE gross vs net")
        ax.set_ylabel("RMSE of net P&L (points)")
        ax.legend(title="hedge cost", fontsize=7)
    return _save(fig, "fig06_gross_vs_net.png")


def example_path(D: Data):
    from .inspect_path import engine_path
    from .market import Market
    ex = next(p for p in D.recon["paths"] if p["label"] == "multi_day_call")
    s = ex["path_summary"]
    m = Market("senthil")
    rec = engine_path("senthil", date.fromisoformat(s["entry_date"]), int(ex["entry_id"].split("|")[1][1:]),
                      s["option_type"], s["moneyness"], s["horizon"], market=m)
    return rec, m


def fig_example(D: Data) -> str:
    """Derived quantities of one reconciled path only (hedge positions, hedged P&L); raw vendor
    minute prices stay local (review: no detailed vendor records in committed figures)."""
    rec, m = example_path(D)
    p = rec["path"]
    days = [d for d in m.trading_days if p["entry_date"] <= d <= p["exit_date"]]
    key = (p["contract_expiry"], p["strike"], p["option_type"] == "CE")
    first_min = rec["results"]["15min"]["baseline"]["events"]["mins"][0]

    def xpos(minute):
        rel_day = (minute + 330) // 1440 - (days[0].toordinal() - date(1970, 1, 1).toordinal())
        idx = sum(1 for d in days if (d.toordinal() - days[0].toordinal()) < rel_day)
        bar = (minute + 330) % 1440 - (9 * 60 + 15) - 1
        return idx + bar / 375
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    axes[0].set_title(f"Example (reconciled) Senthil 5-day ATM call, entry {p['entry_date']}, DTE {p['dte_days']} "
                      "(derived quantities only)")
    for s in ("static", "daily", "60min", "15min"):
        ev = rec["results"][s]["baseline"]["events"]
        axes[0].step([xpos(mm) for mm in ev["mins"]], ev["hedge"], where="post", color=STRAT_COLOR[s],
                     lw=1.6, label=LABEL[s])
    axes[0].set_ylabel("hedge (index units)")
    axes[0].legend(ncol=4, fontsize=7)
    xe, total = {}, {}
    for s in ("60min", "15min"):          # marked at each strategy's own execution events
        ev = rec["results"][s]["baseline"]["events"]
        t = (np.asarray(ev["mins"], float) - first_min) / engine.MIN_PER_YEAR
        led = reference_ledger(t, ev["spot"], ev["hedge"], p["P0"], p["P1"], ev["rates"])
        opt = []
        for mm in ev["mins"]:
            day = date.fromordinal(date(1970, 1, 1).toordinal() + (mm + 330) // 1440)
            bar = (mm + 330) % 1440 - (9 * 60 + 15) - 1
            c = m.get(day).contracts.get(key)
            opt.append(c.close[bar] - p["P0"] if c is not None and c.traded[bar] else np.nan)
        opt[-1] = p["P1"] - p["P0"]
        hedge_cum = np.cumsum([0.0] + [e["hedge_after"] * (ev["spot"][i + 1] - ev["spot"][i])
                                       for i, e in enumerate(led["events"][:-1])])
        fin_cum = np.cumsum([e["interest"] for e in led["events"]])
        xe[s], total[s] = [xpos(mm) for mm in ev["mins"]], np.array(opt) + hedge_cum + fin_cum
        axes[1].plot(xe[s], total[s], color=STRAT_COLOR[s], lw=2.0 if s == "15min" else 1.4,
                     label=f"hedged P&L, {LABEL[s]}")
    axes[1].axhline(0, color=INK2, lw=0.6)
    axes[1].set_ylabel("cumulative hedged P&L (points)")
    axes[1].set_xlabel("trading day of the path (fraction = time of session)")
    axes[1].legend(ncol=3, fontsize=7)
    return _save(fig, "fig07_example_path.png")


def fig_survivorship(D: Data) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    H = engine.HORIZONS
    for src, col in (("rahul", ORANGE), ("senthil", BLUE)):
        for rule, ls in (("baseline", "-"), ("E2", "--")):
            rates = []
            for h in H:
                init = comp = 0
                for ot in ("CE", "PE"):
                    a = D.cell(src, h, ot, rule=rule)["attrition"]
                    init += a["initiated"]
                    comp += a["completed"]
                rates.append(100 * comp / init)
            axes[0].plot(H, rates, color=col, ls=ls, marker="o", ms=5,
                         label=f"{src.capitalize()} {'baseline exit' if rule == 'baseline' else 'E2 exit rule'}")
    axes[0].set_xticks(H)
    axes[0].set_xlabel("horizon (trading days)")
    axes[0].set_ylabel("completed / initiated (%), ATM CE+PE")
    axes[0].legend(fontsize=7)
    w = 0.2
    for j, (src, col) in enumerate((("rahul", ORANGE), ("senthil", BLUE))):
        for k, part in enumerate(("completed", "broken")):
            vals = [D.cell(src, h, "CE")["abs_log_move"][part]["median"] or 0 for h in H]
            axes[1].bar(np.arange(len(H)) + (2 * j + k - 1.5) * w, np.array(vals) * 100, width=w * 0.9,
                        color=col, alpha=1.0 if part == "completed" else 0.45,
                        label=f"{src.capitalize()} {part}")
    axes[1].set_xticks(range(len(H)), [f"H={h}" for h in H])
    axes[1].set_ylabel("median |log spot move| to planned exit (%)")
    axes[1].set_title("ATM CE: completed vs broken paths")
    axes[1].legend(fontsize=7)
    return _save(fig, "fig08_survivorship.png")


def fig_regimes(D: Data) -> str:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    regs = ("low", "mid", "high")
    rc = [RAMP[1], RAMP[3], RAMP[5]]
    x = np.arange(len(HEDGED))
    for ax, (src, h) in zip(axes, HEADLINE):
        sub = D.cell(src, h, "CE")["subgroups"]["regime"]
        for j, r in enumerate(regs):
            g = sub[r]
            if g["n"] < 3:
                continue
            ax.bar(x + (j - 1) * 0.27, [g[s]["he_gross"] for s in HEDGED], width=0.25, color=rc[j],
                   label=f"{r} (n={g['n']}{', small' if g['small_sample'] else ''})")
        ax.set_xticks(x, [LABEL[s] for s in HEDGED], rotation=35)
        ax.set_title(f"{src.capitalize()} H={h}, ATM CE")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=6, title="lagged RV regime", title_fontsize=6)
    axes[0].set_ylabel("hedging effectiveness (gross)")
    return _save(fig, "fig09_regimes.png")


def fig_synthetic(D: Data) -> str:
    return RV.fig_synthetic(D.syn, _save, engine.STRATEGIES)


# ----------------------------------------------------------------------------- markdown helpers
def strategy_table(c, costs=("2.0", "5.0", "10.0")) -> list[str]:
    st = c["strategies"]
    head = ("| strategy | mean | median | SD | RMSE | MAE | p5 | p95 | ES5 | HE | trades | missed % | "
            "turnover | " + " | ".join(f"RMSE {float(k):g} bp" for k in costs) + f" | cost {float(costs[0]):g} bp |")
    out = [head, "|" + " --- |" * (14 + len(costs))]
    for s in engine.STRATEGIES:
        if s == "daily" and c.get("daily_identical_to_static"):
            out.append("| Daily | = Static (identical schedule: its only 15:15 point is the exit) |" + " |" * (12 + len(costs)))
            continue
        r = st[s]
        b = r["by_cost"]["0.0"]
        out.append(f"| {LABEL[s]} | {f(b['mean'])} | {f(b['median'])} | {f(b['sd'])} | {f(b['rmse'])} | "
                   f"{f(b['mae'])} | {f(b['p5'])} | {f(b['p95'])} | {f(b.get('es5'))} | {f(b['he'], 3)} | "
                   f"{f(r['mean_trades'], 1)} | {f(100 * (r['missed_rate'] or 0), 2)} | "
                   f"{f(r['mean_turnover_units'], 2)} | "
                   + " | ".join(f(r["by_cost"][k]["rmse"]) for k in costs) + f" | {f(r['by_cost'][costs[0]]['mean_cost'])} |")
    return out


def headline_block(D: Data, src, h) -> list[str]:
    out = []
    for ot in ("CE", "PE"):
        c = D.cell(src, h, ot)
        a = c["attrition"]
        out += [f"**{SRC_LABEL[src]}, H = {h}, ATM {ot}** - {a['completed']} completed paths "
                f"({a['broken']} broken, completion {100 * a['completion_rate']:.1f}%), median premium "
                f"{f(c['premium']['median_P0'])} points, median DTE {f(c['premium']['median_dte'], 0)}. "
                "Gross columns at 0 bp; HE = 1 - Var/Var(unhedged).", ""]
        out += strategy_table(c) + [""]
    return out


CI_HEAD = ["| cell | comparison | dSD gross | dRMSE 0 bp | dRMSE 2 bp | dRMSE 5 bp | dCost per bp | "
           "break-even (RMSE) bp | break-even (SD) bp |", "|" + " --- |" * 9]


def ci_block(D: Data, src, h) -> list[str]:
    out = []
    for ot in ("CE", "PE"):
        c = D.cell(src, h, ot)
        bs = c.get("bootstrap")
        if not bs:
            continue
        for a, b in PAIRS:
            k = f"{a}-{b}"
            if c.get("daily_identical_to_static") and "daily" in (a, b):
                continue
            be = c["break_even"][k]
            out.append(f"| {src} H{h} {ot} | {LABEL[a]} - {LABEL[b]} | {ci_s(bs['d_sd_gross'][k])} | "
                       f"{ci_s(bs['d_rmse_net'][k]['0.0'])} | {ci_s(bs['d_rmse_net'][k]['2.0'])} | "
                       f"{ci_s(bs['d_rmse_net'][k]['5.0'])} | {ci_s(bs['d_cost_per_bp'][k], 3)} | "
                       f"{f(be['rmse'].get('break_even_bp'))} | {f(be['sd'].get('break_even_bp'))} |")
    return out


def count_comparisons(D: Data):
    """Data-derived summary of adjacent-frequency comparisons across all baseline cells."""
    res = {}
    for a, b in PAIRS:
        k = f"{a}-{b}"
        n = lower = sig_lower = sig_higher = 0
        rm = {bp: [0, 0, 0] for bp in ("0.0", "2.0", "5.0", "10.0")}
        for c in D.cells():
            if "bootstrap" not in c or (c.get("daily_identical_to_static") and "daily" in (a, b)):
                continue
            n += 1
            st = c["strategies"]
            lower += st[a]["by_cost"]["0.0"]["sd"] < st[b]["by_cost"]["0.0"]["sd"]
            ci = c["bootstrap"]["d_sd_gross"][k]
            sig_lower += excludes_zero(ci) and ci[1] < 0
            sig_higher += excludes_zero(ci) and ci[0] > 0
            for bp in rm:
                cr = c["bootstrap"]["d_rmse_net"][k][bp]
                rm[bp][0] += excludes_zero(cr) and cr[1] < 0
                rm[bp][1] += excludes_zero(cr) and cr[0] > 0
                rm[bp][2] += 1
        res[k] = {"cells": n, "sd_lower": lower, "sd_sig_lower": sig_lower, "sd_sig_higher": sig_higher,
                  "rmse": rm}
    return res


def budget_day_facts() -> dict:
    """Measured index facts of the 2026-02-01 session and the 2026-02-03 open (Rahul consensus spot)."""
    from .market import Market
    m = Market("rahul")
    s1 = m.get(BUDGET_DAY).spot[::15]
    drops = np.diff(s1)
    prev = m.get(date(2026, 2, 2)).spot
    nxt = m.get(date(2026, 2, 3)).spot
    return {"max_15min_drop": float(-np.nanmin(drops)),
            "gap_pct": float(100 * (nxt[0] / prev[np.isfinite(prev)][-1] - 1))}


def influence_diagnostic(D: Data) -> list[str]:
    out = []
    for ot in ("CE", "PE"):
        ps, g, _ = D.arrays("rahul", 5, ot)
        keep = np.array([not (p["entry_date"] <= BUDGET_DAY <= p["exit_date"]) for p in ps])
        out.append(f"| Rahul H5 ATM {ot} | {len(ps)} | {int((~keep).sum())} | " +
                   " | ".join(f"{np.std(g[s], ddof=1):.1f} / {np.std(g[s][keep], ddof=1):.1f}"
                              for s in ("static", "daily", "60min", "30min", "15min")) + " |")
    return out


# ----------------------------------------------------------------------------- review helpers
def _fam(D: Data, name: str, block: str | None = None) -> dict:
    m = D.agg["multiplicity"]
    return m["families"][name]["by_block"][block or str(m["primary_block"])]["summary"]


def mult_bullet(D: Data) -> str:
    a, b, c = (_fam(D, n) for n in ("sd_gross:60min-static", "sd_gross:30min-60min", "sd_gross:15min-30min"))
    r5, r10 = _fam(D, "rmse_net_5bp:15min-30min"), _fam(D, "rmse_net_10bp:15min-30min")
    return (f"* After multiplicity control (review; Holm within each 48-cell family, block 10, B = 10,000): static "
            f"-> 60 min significant in {a['holm']['negative']} cells (Romano-Wolf {a['romano_wolf_maxT']['negative']}); "
            f"60 -> 30 min in {b['holm']['negative']} (Romano-Wolf {b['romano_wolf_maxT']['negative']}; the "
            f"{b['percentile_ci_excludes_zero_negative']} unadjusted percentile intervals below zero do not survive); "
            f"30 -> 15 min in {c['holm']['negative']}. Net RMSE of 15 vs 30 min is significantly higher in "
            f"{r5['holm']['positive']} cells at 5 bp and {r10['holm']['positive']} at 10 bp after Holm.")


def _be_range(D: Data, pair: str, crit: str = "rmse"):
    vals, cis, poor, none0 = [], [], 0, 0
    for src, h in HEADLINE:
        for ot in ("CE", "PE"):
            c = D.cell(src, h, ot)
            r = c["break_even"][pair][crit]
            b = c["bootstrap"]["break_even"][pair][crit]
            if r["break_even_bp"] is None:
                none0 += 1
            else:
                vals.append(r["break_even_bp"])
            cis.append(b["ci95"])
            poor += b["poorly_identified"]
    return vals, cis, poor, none0


def review_summary(D: Data) -> list[str]:
    R, S = (D.rv["sources"][s]["sample_reconciliation"] for s in ("rahul", "senthil"))
    a, b, c = (_fam(D, n) for n in ("sd_gross:60min-static", "sd_gross:30min-60min", "sd_gross:15min-30min"))
    r5, r10 = _fam(D, "rmse_net_5bp:15min-30min"), _fam(D, "rmse_net_10bp:15min-30min")
    b20 = _fam(D, "sd_gross:30min-60min", "20")
    v15, ci15, poor15, none15 = _be_range(D, "15min-30min")
    v30, ci30, poor30, none30 = _be_range(D, "30min-60min")
    _, hf = RV.horizon_sens_lines(D.rv)
    dec = {(x["source"], x["horizon"], x["option_type"]): x for x in D.dec["cells"]}
    bud = []
    for ot in ("CE", "PE"):
        x = dec[("rahul", 5, ot)]
        at = x["attribution_var15_minus_var30"]
        bp = x["attribution_by_path_type"]
        det = bp["detail"]
        bud.append(f"{ot}: total {x['var15_minus_var30']:+.0f} points^2, of which the {x['paths_spanning_budget']} "
                   f"Budget-spanning paths {bp['budget_spanning_paths']:+.0f} (2026-02-01 intraday segments "
                   f"{det.get('budget_paths:budget_session_intraday', 0):+.0f}, their other intraday sessions "
                   f"{det.get('budget_paths:other_intraday', 0):+.0f}, the two following overnight gaps "
                   f"{det.get('budget_paths:post_budget_overnight', 0):+.0f}) and all other paths "
                   f"{bp['other_paths']:+.0f}; without the Budget-spanning paths SD 15 / 30 = "
                   f"{x['sd_without_budget_paths']['15min']:.1f} / {x['sd_without_budget_paths']['30min']:.1f}")
    h5 = [x for x in D.dec["cells"] if x["horizon"] == 5]
    ov = [x[s]["overnight_vs_intraday_variance_share"]["overnight"] for x in h5 for s in ("30min", "15min")]
    vg = [x[s]["variance_share"]["vega"] for x in h5 for s in ("30min", "15min")]
    au, rs, sy = D.audit, D.recon["summary"], D.syn
    conv = [p["ratio_15_over_60"] for p in sy["convergence"]["H1"]]
    pro, ret, flip = [], [], []
    for src in ("rahul", "senthil"):
        for h, hv in D.rv["sources"][src]["survivorship"]["horizons"].items():
            for ot, cc in hv["cells"].items():
                pro.append(abs(cc["prospective_ipw"]["15min"] / cc["unweighted"]["15min"] - 1))
                rt = cc.get("retrospective_move_tercile", {}).get("sd")
                if rt:
                    ret.append(abs(rt["15min"] / cc["unweighted"]["15min"] - 1))
                    if (rt["15min"] < rt["30min"]) != (cc["unweighted"]["15min"] < cc["unweighted"]["30min"]):
                        flip.append(f"{src} H{h} {ot}")
    rr = D.rv["sources"]["rahul"]["survivorship_compare"]
    return ["## § Phase 5A review summary", "",
            "Graded: CONFIRMED = measured on development data with the stated method; INFERRED = interpretation "
            "of measured results; UNRESOLVED = not identifiable from the data.", "",
            f"1. **Sample reconciliation (CONFIRMED).** Rahul {R['potential_configurations']:,} potential "
            f"configurations (309 days x 72) -> {-R['waterfall'][1]['n']} without a contract -> "
            f"{R['waterfall'][2]['n']:,} selected -> {-R['waterfall'][3]['n']} boundary-excluded -> "
            f"{-R['waterfall'][5]['n']} not initiated -> {R['waterfall'][6]['n']:,} initiated -> "
            f"{R['waterfall'][8]['n']:,} completed + {-R['waterfall'][7]['n']:,} broken; Senthil "
            f"{S['potential_configurations']:,} -> {S['waterfall'][2]['n']:,} -> {S['waterfall'][6]['n']:,} -> "
            f"{S['waterfall'][8]['n']:,} + {-S['waterfall'][7]['n']}. The {-R['waterfall'][1]['n']} Rahul no-entry "
            f"configurations: " + _no_entry_text(D) + ".",
            f"2. **Static/daily -> hourly (CONFIRMED).** Lower gross SD in {a['finer_lower_point']} of {a['m']} cells; "
            f"significant after Holm in {a['holm']['negative']} (Romano-Wolf {a['romano_wolf_maxT']['negative']}).",
            f"3. **60 -> 30 minutes (revised).** Lower point estimate in {b['finer_lower_point']} of {b['m']} cells and "
            f"unadjusted percentile intervals below zero in {b['percentile_ci_excludes_zero_negative']}, but "
            f"**{b['holm']['negative']} after Holm** (Romano-Wolf {b['romano_wolf_maxT']['negative']}; block 20: Holm "
            f"{b20['holm']['negative']}). The Phase 5A statement of ~20 significant cells does not survive "
            "multiplicity control: the improvement is small and not distinguishable from zero cell by cell.",
            f"4. **30 -> 15 minutes (CONFIRMED, unchanged).** Lower point estimate in {c['finer_lower_point']} of {c['m']}; "
            f"no cell significant in either direction before or after adjustment (smallest p {c['min_marginal_p']:.3f}). "
            "This is absence of evidence of a benefit, not evidence of equivalence.",
            f"5. **Costs (CONFIRMED).** 15 min has a significantly higher net RMSE than 30 min in {r5['holm']['positive']} "
            f"of 48 cells at 5 bp and {r10['holm']['positive']} at 10 bp (Holm). Exact RMSE break-even, ATM headline "
            f"cells: 15 vs 30 min {min(v15):.1f}-{max(v15):.1f} bp ({none15} cells: not better even at 0 bp), poorly "
            f"identified by bootstrap in {poor15} of 8; 30 vs 60 min {min(v30):.1f}-{max(v30):.1f} bp ({none30} cells "
            f"none), poorly identified in {poor30} of 8. Rates are one-way bp on hedge notional.",
            f"6. **Horizon comparability (CONFIRMED, sensitivity).** Restricting multi-day ATM cells to paths that can "
            f"reach their full horizon changes strategy SDs by at most {100 * hf['max_abs_sd_change']:.0f}% and the sign of "
            f"SD(15) - SD(30) in {len(hf['sign_change_15_30'])} cell(s)"
            + (f" ({', '.join(hf['sign_change_15_30'])}; every flipped difference is below "
               f"{hf['flip_max_abs']:.1f} points and its interval "
               f"{'includes' if hf['flip_ci_cover_zero'] else 'does not always include'} zero)"
               if hf['sign_change_15_30'] else "") + ".",
            "7. **Budget session (CONFIRMED by exact decomposition, post hoc).** Rahul 5-day Var(15) - Var(30): "
            + "; ".join(bud) + ". The earlier attribution to the 2026-02-03 gap is not supported: the effect comes "
            "from intraday re-hedging on a handful of positions held through the Budget episode (the 2026-02-01 "
            "session and the surrounding sessions), not from overnight gaps. The session stays in every primary "
            "result.",
            f"8. **Multi-day risk composition (CONFIRMED, decomposition; INFERRED interpretation).** In the 5-day ATM "
            f"cells overnight segments carry {100 * min(ov):.0f}-{100 * max(ov):.0f}% of hedged-P&L variance and IV "
            f"changes (vega term) {100 * min(vg):.0f}-{100 * max(vg):.0f}%: the plateau beyond 30 minutes is mainly "
            "volatility and gamma/theta risk that delta-rebalancing frequency cannot hedge; the synthetic "
            "'overnight floor' is only partly supported.",
            f"9. **Survivorship (UNRESOLVED in part).** The Phase 5A move-tercile reweighting used the realised future "
            f"move (retrospective only). Prospective IPW from entry-time variables changes SD(15) by at most "
            f"{100 * max(pro):.0f}% (it cannot see the move that drives completion); the retrospective weights change it by "
            f"up to {100 * max(ret):.0f}% and reverse the 15-vs-30 ordering in {len(flip)} ATM cell(s)"
            + (f" ({', '.join(flip)})" if flip else "") + ". Rahul 5-day ATM CE completes "
            f"{100 * rr['H5_CE']['completed_frozen']['completion_rate']:.0f}% (E2 rule "
            f"{100 * rr['H5_CE']['E2_prospective_exit']['completion_rate']:.0f}%). Broken paths' P&L is not identified.",
            f"10. **Accounting and timing (CONFIRMED).** Discounted-gains identity vs ledger and stored results: max "
            f"{au['accounting']['max_abs_diff_identity_vs_ledger']:.1e} points over {au['accounting']['n_ledgers']:,} "
            f"ledgers ({au['accounting']['n_paths']} paths); raw-row reconciliation {rs['n_completed']} completed paths, "
            f"{rs['comparisons']:,} comparisons, max {rs['max_abs_diff_points']:.1e}; timing violations: "
            f"{au['timing']['violations'] or 'none'}; legs synchronised at entry and exit.",
            f"11. **Synthetic check (corrected).** Theory for the engine's schedule gives SD(15)/SD(60) = "
            f"{sy['theory']['ratio_15_over_60']['H1']:.3f}; simulations give {', '.join(f'{x:.3f}' for x in conv)} "
            "(three seeds). The Phase 5A benchmark 0.47 used the wrong formula.",
            "12. **Defects corrected:** holdout pipeline (could not compute statistics; no configuration check), "
            "boundary-exclusion ordering (classification only), incomplete break-even analysis, wrong synthetic "
            "benchmark, unsupported Budget/overnight explanations, missing multiplicity control, non-independent "
            "reconciliation accounting. No frozen primary result changed (bit-identical ledgers).", ""]


def _no_entry_text(D: Data) -> str:
    nd = D.rv["sources"]["rahul"]["sample_reconciliation"]["no_entry_by_day"]
    sp = {x["date"]: x for x in D.rv["sources"]["rahul"]["special_days"]["days_without_entry_bar_spot"]}
    parts, band = [], 0
    for day, c in nd.items():
        if day in sp:
            parts.append(f"{day} has no spot at the frozen 09:15 entry bar (first observation at bar "
                         f"{sp[day]['first_bar_with_spot']}; {sum(c.values())} configurations)")
        elif "no_contract" in c:
            parts.append(f"{day} has no contract of the required type at the opening bar for some ranks "
                         f"({sum(c.values())} configurations incl. OTM/ITM)")
        else:
            band += sum(c.values())
    return "; ".join(parts) + f"; OTM/ITM strike missing strictly on its side on other days ({band})"


def surv_text(D: Data) -> str:
    out = []
    for src in ("rahul", "senthil"):
        for h in ("1", "5"):
            hv = D.rv["sources"][src]["survivorship"]["horizons"].get(h)
            if not hv:
                continue
            cc = hv["cells"].get("CE")
            if not cc:
                continue
            ess = cc["prospective_weights"]["ess"] / cc["n_completed"]
            out.append(f"{src} H{h} CE: prospective ESS {100 * ess:.0f}% of n, max weight "
                       f"{cc['prospective_weights']['max']:.2f}; retrospective lowest-tercile completion "
                       f"{min(cc.get('retrospective_move_tercile', {}).get('completion_by_tercile', [float('nan')])):.2f}")
    return ("Overlap and weights: " + "; ".join(out) + ". Prospective weights are mild because entry-time "
            "variables predict completion only weakly (AUC in the table); the retrospective weights reach the "
            "inverse of the lowest completion rate. Neither identifies the P&L of the missing paths without a "
            "missing-at-random assumption.")


def budget_section(D: Data, figs) -> list[str]:
    from .decompose import __doc__ as ddoc
    bf = budget_day_facts()
    dec = {(x["source"], x["horizon"], x["option_type"]): x for x in D.dec["cells"]}
    L = ["## § P&L decomposition and the 2026-02-01 Budget session (post hoc)", "",
         "Method (`python -m hedging.decompose`): " + " ".join(ddoc.split("\n\n")[1].split()), "",
         "Variance shares are Cov(X, component)/Var(X) (they sum to 1; negative = offsetting). Rows: ATM "
         "cells, completed baseline paths:", ""] + RV.decomposition_lines(D.dec) + [
         "", "Exact attribution of Var(15 min) - Var(30 min) to segment categories (the option terms cancel; only "
         "the two strategies' hedge-P&L differences by segment, plus financing and the exit fill, remain):", "",
         f"![attribution]({figs['attr']})", ""] + RV.attribution_lines(D.dec) + [
         "", "Greek-approximation residuals are largest on jump segments (Budget session and the following "
         "gaps), where second-order Taylor terms are not adequate:", ""] + RV.residual_lines(D.dec) + [
         "", "Leave-one-entry-date-out and leave-one-market-day-out influence on SD(15) - SD(30) (a market day "
         "removes every path whose holding window contains it):", ""] + RV.influence_lines(D.rv)
    out = []
    for ot in ("CE", "PE"):
        x = dec[("rahul", 5, ot)]
        at = x["attribution_var15_minus_var30"]
        bp = x["attribution_by_path_type"]
        out.append(f"Rahul H5 {ot}: Var(15) - Var(30) = {x['var15_minus_var30']:+.0f} points^2; by path type: "
                   f"Budget-spanning paths {bp['budget_spanning_paths']:+.0f}, all other paths {bp['other_paths']:+.0f}; "
                   f"by segment: Budget-session intraday {at['budget_session_intraday']:+.0f}, other intraday "
                   f"{at['other_intraday']:+.0f} ({bp['detail'].get('budget_paths:other_intraday', 0):+.0f} of it on the "
                   "Budget-spanning paths), "
                   f"post-Budget overnight {at.get('post_budget_overnight', 0):+.0f}, other overnight "
                   f"{at['other_overnight']:+.0f}; on the {x['paths_spanning_budget']} Budget-spanning paths the 15-minute "
                   f"strategy earned {min(x['budget_paths_D_total']):.0f}-{max(x['budget_paths_D_total']):.0f} points more "
                   "than the 30-minute one")
    L += ["", "Findings: " + ". ".join(out) + f". Index facts: largest fall between consecutive 15-minute grid bars "
          f"on 2026-02-01 {bf['max_15min_drop']:.0f} points; 2026-02-03 open {bf['gap_pct']:+.1f}% above the previous "
          "close. The gap contributes little because both strategies carry nearly the same hedge overnight; the "
          "difference arises from re-hedging at the extra 15-minute points during the Budget session's large "
          "intraday swings, on a handful of positions whose P&L is far in the tail. Removing those paths reverses "
          "the sign of the 15-vs-30 difference; removing any single entry date does not. These diagnostics are "
          "post hoc; the Budget session stays in every primary result.", ""]
    return L


def holdout_plan_lines() -> list[str]:
    from .freeze import HOLDOUT_PLAN, LIMITATIONS  # noqa: F401
    P = HOLDOUT_PLAN
    return ["### Proposed single holdout evaluation (pre-specified, not executed)", "",
            f"* Sample: {P['sample']}.", f"* Primary cells: {P['primary_cells']}.", f"* Primary metric: {P['primary_metric']}.",
            "* Primary comparisons: " + "; ".join(P["primary_comparisons"]) + ".",
            "* Secondary: " + "; ".join(P["secondary"]) + ".", f"* Statistics: {P['statistics']}.",
            "* Interpretation:"] + [f"  * {x}" for x in P["interpretation"]] + [
            "* Implementation (corrective review of 96b20af): `inference.analyse_holdout` tests exactly the 8 planned "
            "ATM cells per primary family (date draws from the primary cells only; Holm primary, Romano-Wolf "
            "sensitivity); OTM and ITM are separate secondary families; a planned cell with < 30 paths or too few "
            "dates is non-testable (p = 1, kept in m = 8); `replication.score` classifies each family against the "
            "matching Rahul development cell (unrounded) with p_holm < 0.05 strictly and a fixed denominator of 8; "
            "`holdout.run_pipeline` writes explicit-schema Parquet and a strict-JSON report and checks a "
            "required-output list (exercised end to end on a synthetic market in temporary directories).",
            "* Procedure: (1) an independent reviewer checks this report and the candidate manifest; (2) the reviewer "
            "copies the approved candidate unchanged to `reports/hedging_development_final.json`, edits only the "
            "authorisation block (`authorised: true`, name, date) and status, and commits it; (3) `PYTHONPATH=src python -m hedging.holdout "
            "--confirm-single-holdout-evaluation` verifies all hashes, runs the frozen engine once on the holdout "
            "dates and writes `data/derived/hedging_holdout/rahul` and `reports/hedging_holdout.json`; (4) the "
            "holdout report states the results under the criteria above, without changing any method.", ""]


# ----------------------------------------------------------------------------- markdown
def render(D: Data, figs: dict[str, str]) -> str:
    A = D.agg
    cmp_ = count_comparisons(D)
    R, S = A["sources"]["rahul"], A["sources"]["senthil"]
    L = ["# Phase 5A: historical dynamic delta hedging (development data only)", "",
         "Generated by `python -m hedging.report` from `reports/hedging_development.json` "
         "(`python -m hedging.stats`), `reports/hedging_reconciliation.json`, `reports/hedging_synthetic.json` "
         "and the local per-path outputs. **Development sample only. No holdout hedging result was computed "
         f"or inspected** (`holdout_evaluated = {str(A['holdout_evaluated']).lower()}`). Monetary values: "
         "discounted terminal P&L in NIFTY index points per option unit (no lot sizes). The hedge is a "
         "theoretical fractional position in the price index; **nothing here is an executable trading or "
         "profitability result**, and all transaction costs are hypothetical scenarios.", "",
         "This version incorporates the **Phase 5A methodological review** (section 'Phase 5A review summary'): "
         "corrections, multiplicity-adjusted inference, exact break-even analysis, an independent accounting "
         "audit, P&L decompositions and a candidate methodological freeze. Review analyses were defined after the "
         "Phase 5A development results had been seen and are labelled as additional development analysis or "
         "post-hoc diagnostics; the frozen primary design is unchanged.", ""]

    L += ["## § Research question and samples", "",
          "How much does increasing delta-hedging frequency reduce hedging risk, and how does the associated "
          "increase in transaction costs affect net hedging performance?", "",
          f"* Rahul (Dhan 1-minute, ATM+/-10 strikes, 3 expiries): entry days {R['entry_dates'][0]} .. "
          f"{R['entry_dates'][1]} ({R['n_entry_dates']} official days); last exit {R['max_exit_date']}.",
          f"* Senthil (2024, full chains): entry days {S['entry_dates'][0]} .. {S['entry_dates'][1]} "
          f"({S['n_entry_dates']} official days, 4 missing from the data); last exit {S['max_exit_date']}.",
          f"* Holdout boundary {A['holdout_start']}: never read (section 'Holdout protection').", "",
          "Every pre-specified entry (official day x expiry rank 1-3 x CE/PE x ATM/OTM/ITM) is simulated for "
          "H = 1, 2, 3, 5 trading days under the baseline exit and the E2 exit rule; each completed path is "
          "evaluated for six strategies and seven economic scenarios on identical trades.", ""]
    L += review_summary(D)

    L += ["## § Frozen protocol compliance, deviations and review changes", "",
          "The frozen `reports/phase5_protocol.md` sections 1-5 were followed. Its open items were closed in "
          "section 6 (Phase 5A specification), appended **before any hedging statistic existed**. Conflicts "
          "between the task brief and the frozen protocol (protocol section 6.10):", "",
          "1. *Delta inputs.* Frozen: the IV row's F, D, T (and S). Brief: update spot and maturity to the "
          "decision instant. Not a defect -> frozen rule primary; the update is the `delta_updated` sensitivity.",
          "2. *Strategies and moneyness.* Unhedged, static, ITM and OTM entries added as pre-specified "
          "extensions; ATM remains primary.",
          "3. *Path end.* Frozen text: paths end at settlement. No official settlement price is in the data, "
          "so every path is liquidated at the market at the 15:15 decision (execution 15:16 .. 15:20), also on "
          "expiry day.",
          "4. *'Complete'.* Phase 2b: every 15-minute grid point observed; here `completed` = exit executed. "
          "The Phase 2b notion is reported as the *clean* sample.", "",
          "**Defects found and fixed during development (before any performance statistic was inspected):** "
          "(a) synthetic validation dates in 2030 were correctly refused by the holdout guard and moved to "
          "2020; (b) the first full run planned paths over the development-only day list, so paths reaching "
          "past 2026-03-31 (Rahul) or 2024-12-31 (Senthil) were silently shortened instead of excluded. Paths "
          "are now planned over the full official calendar (dates only, never loaded) and recorded as "
          "`excluded_holdout_crossing` / `excluded_sample_end`; tests cover both cases. Only attrition counts "
          "had been looked at when (b) was found. (c) The reconciliation output stored raw vendor option "
          "closes; they were removed (only match flags are kept).", "",
          "**Requirement-by-requirement comparison with the protocol committed at e3efadf** (sections 1-5 "
          "frozen 2026-12-16; section 6 recorded before any hedging statistic; categories: frozen / specified "
          "before results / implementation correction / additional development analysis / post-hoc):", ""]
    L += RV.compliance_lines() + [""]

    L += ["## § Hedging instrument and economic assumptions", "",
          "* **Instrument:** theoretical, fractional position in the NIFTY 50 *price* index at the observed "
          "minute spot (Rahul: minute consensus of vendor spots; Senthil: index minute bars). Neither archive "
          "has futures; no futures price is invented and no parity-synthetic future is used as the hedge.",
          "* **Self-financing:** zero initial wealth; premium and hedge trades financed through one cash "
          "account; short-sale proceeds credited in full; one rate for positive and negative balances.",
          "* **Financing rate:** RBI 91-day T-bill cut-off (continuous, released before the day; the same "
          "curve that discounts the IVs), applied to the interval starting at each event, ACT/365F calendar "
          "time, so overnight and weekend accrual are included.",
          "* **Dividends / carry:** baseline pays **no dividends** (none observed). Sensitivities: zero "
          "financing; *implied carry*, where the hedge also receives `q = r - ln(F/S)/T` from the decision "
          "row so that financing + carry equals the option market's implied forward carry (cash still accrues "
          "at r only: no double counting). The Phase 4 negative implied yields are treated as uncertain market "
          "carry, not dividends.",
          "* Index points per option unit throughout; no lot sizes (no verified point-in-time lot sizes).", ""]

    L += ["## § Contract selection and trading schedule", "",
          "| item | rule |", "| --- | --- |",
          "| entry decision | end of the first 15-minute grid bar in session (09:15 bar, decision 09:16; special sessions: first in-session point) |",
          "| contract | r-th point-in-time expiry (r = 1, 2, 3) among contracts observed at that bar; ATM = strike nearest spot, OTM/ITM = nearest S(1 +/- 1%) on the correct side; fixed physical contract thereafter |",
          "| entry eligibility | eligible IV at the decision (else `no_iv_at_entry`); option traded (non-stale) and spot valid in bars +1..+5 (else `no_entry_execution`) |",
          "| planned exit | decision at the 15:15 bar of trading day H (cut at the contract's expiry day, known at entry); option and hedge liquidated at the first bar 15:16..15:20 with a traded option and spot |",
          "| rebalancing | static: entry only; daily: 15:15 bars; 60/30/15 min: grid bars from 09:15; strictly between entry and exit decisions |",
          "| execution | close of the first later bar (decision bar +1..+5) with a valid spot; the hedge quantity is fixed before that price exists |",
          "| missed rebalance | no IV within 15 min (`stale_iv_skip`), no decision-bar spot, no execution bar, or official day missing from data (`missing_session`): hedge kept |",
          "| maximum holding | H trading days (<= 5); never past 15:20 on expiry day |", "",
          "For H = 1 the daily schedule is identical to static (its only 15:15 point is the exit); tables "
          "show it as identical rather than as a separate strategy.", ""]

    L += ["## § Delta", "",
          "IV: the OTM leg's latest reliable row at the held strike and expiry with `available_at_utc <=` "
          "decision instant and age <= 15 minutes (OTM judged by that row's own parity forward), else the held "
          "contract's own row, else skip. With that row's sigma, F, D, T, S the **held** option's undiscounted "
          "forward delta is recomputed, `N(d1)` (call) or `N(d1) - 1` (put), and converted once: "
          "`spot delta = D (F/S) delta_fwd`; target hedge = -delta (calls short, puts long the index; "
          "tested). Carry and forward are those of the IV row, at most 15 minutes old (stale by up to 15 "
          "minutes, never future). Sensitivities: fixed basis `D delta_fwd`; spot and maturity updated to the "
          "decision instant.", "",
          "*Trading-time clock (protocol section 3 sensitivity).* d1 = ln(F/K)/(sigma sqrt T) + sigma sqrt(T)/2 depends "
          "on sigma and T only through the total variance sigma^2 T; the clock of `iv.review` sets sigma_tr = "
          "sigma sqrt(T_cal/T_tr), so sigma_tr^2 T_tr = sigma^2 T_cal at the row's instant, and D and F/S are "
          "unchanged. Under the frozen rule (delta at the row's own instant) the two clocks therefore give "
          "**identical** deltas (tested; measured on "
          f"{D.audit['timing']['delta_variant_abs_diff']['age0_updated_tt_vs_primary']['n']:,} age-0 decisions: max "
          f"|difference| {D.audit['timing']['delta_variant_abs_diff']['age0_updated_tt_vs_primary']['max']:.1e}). "
          "They differ only when the delta is moved forward in time (the `delta_updated` variant): the review runs "
          "that variant on the trading clock (`delta_updated_trading_clock`); its deltas differ from the "
          "calendar-clock update by "
          f"{D.audit['timing']['delta_variant_abs_diff']['updated_tt_vs_updated']['mean']:.1e} on average (max "
          f"{D.audit['timing']['delta_variant_abs_diff']['updated_tt_vs_updated']['max']:.1e}), because a row is at "
          "most 15 session minutes old.", ""]

    ex = reference_ledger([0.0, 15 / 525600, 30 / 525600], [24000.0, 24100.0, 24050.0], [-0.5, -0.6, 0.0],
                          100.0, 130.0, 0.0, cost_bp=1.0)
    L += ["## § Self-financing accounting", "",
          "Events are executions. `dh_i = h_i - h_{i-1}`; trade cash flow `-dh_i S_i`; cost "
          "`|dh_i| S_i bp/10^4`; cash `C_i = C_{i-1} e^{r dt} + carry_i - dh_i S_i - cost_i`, premium paid at "
          "entry and option proceeds received at exit, each once. Terminal P&L = final cash (all positions "
          "closed). Exact decomposition: option `P_exit - P_entry` + hedge `sum h_i (S_{i+1} - S_i)` + carry + "
          "financing (interest on non-cost flows) - costs carried to the exit. Net P&L is linear in the cost "
          "rate, so `net(bp) = gross - bp 1e-4 x turnover_fv` exactly (tested against explicit runs). Values "
          "are discounted to the entry instant at the financing rate.", "",
          "Independent derivation used by the audit (`hedging.identity`): with the cash-account discount factor "
          "D_i = exp(-int_0^{t_i} r), trades exchange cash and index at the same price, so discounted wealth "
          "changes only through `PV = D_n P_exit - P_entry + sum h_i (D_{i+1} S_{i+1} - D_i S_i) + sum D_{i+1} h_i "
          "q_i S_i dt_i - sum D_i c_i`. Each cost is discounted from the date it is paid, so a cost paid before the "
          "exit forgoes interest; `sum D_i c_i` is not `D_n sum c_i`. The engine's growth-factor ledger and this "
          "identity agree to ~1e-10 points (section 'Accounting and timing audit').", "",
          "Illustrative synthetic ledger (hand-checkable; long call bought at 100, sold at 130; zero rate; "
          "1 bp cost):", "",
          "| event | minute | spot | hedge after | dh | trade cash flow | option cash flow | cost | cash |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for e, mnt in zip(ex["events"], (0, 15, 30)):
        L.append(f"| {e['i']} | {mnt} | {e['spot']:.0f} | {e['hedge_after']:+.1f} | {e['dh']:+.1f} | "
                 f"{e['trade_cf']:+.2f} | {e['option_cf']:+.2f} | {e['cost']:.3f} | {e['cash']:+.3f} |")
    L += ["", f"Terminal P&L {ex['terminal']:+.3f} = option +30 + hedge (-0.5 x 100 - 0.6 x -50 = -20) - "
          "costs 2.884.", ""]

    L += ["## § Transaction costs (hypothetical scenarios)", "",
          f"Index hedge one-way cost on traded notional: {', '.join(f'{c:g}' for c in A['costs_bp'])} bp, "
          "including establishment and liquidation. Option: 0 in the baseline; sensitivity "
          f"{', '.join(f'{100 * c:g}%' for c in A['option_costs_per_side'])} of premium per side (identical "
          "for all strategies). These are not NSE brokerage, taxes or futures charges.", ""]

    L += ["## § Metrics (defined before results)", "",
          "Primary: SD of discounted terminal P&L across completed positions of a cell (source x horizon x "
          "type x moneyness), gross and net. Secondary: mean, median, RMSE about zero, MAE, p5/p95, ES5 (worst "
          "5% mean, n >= 200), HE = 1 - Var(hedged)/Var(unhedged) on matched paths, trades, missed rate, "
          "turnover `sum |dh|`, mean cost. Normalised: bp of entry spot; per premium (premium >= 0.1% of "
          "spot). Break-even (review-corrected): each path's discounted net P&L is exactly `P(c) = P(0) - c A` with A "
          "the financed, discounted cost exposure per bp, so MSE(c), Var(c) and mean(c) are quadratic / linear "
          "in c; the difference between two strategies is solved exactly with every non-negative sign change "
          "and the dominant strategy on each interval (section 'Transaction-cost sensitivity'). *Directional risk reduction* = HE; *replication error* is not identifiable here "
          "because the residual also contains vega (IV repricing), carry and realised-vs-implied gamma P&L; "
          "*profitability* is not claimed. Minimising SD and minimising net RMSE can prefer different "
          "frequencies (RMSE also penalises the mean, which costs shift).", ""]

    L += ["## § Sample reconciliation and attrition (baseline exit rule)", "",
          "Complete reconciliation from potential configurations through every exclusion to terminal outcomes "
          "(review; boundary exclusions are classified at selection, before initiation):", ""]
    L += RV.waterfall_lines(D.rv)
    L += ["Per cell (`eligible` = a contract was selected; it includes the boundary exclusions):", "",
          "| source | H | type | mny | starts | no entry | eligible | excl. holdout | excl. sample end | not initiated | initiated | completed | broken | completion % | with missed rebalance | clean |",
          "|" + " --- |" * 16]
    for c in D.cells():
        a = c["attrition"]
        L.append(f"| {c['source']} | {c['horizon']} | {c['option_type']} | {c['moneyness']} | {a['starts']} | "
                 f"{a['no_entry']} | {a['eligible']} | {a['excluded_holdout_crossing']} | {a['excluded_sample_end']} | "
                 f"{a['eligible_not_initiated']} | {a['initiated']} | {a['completed']} | {a['broken']} | "
                 f"{f(100 * (a['completion_rate'] or 0), 1)} | {a['with_missed_rebalance']} | {a['clean_matched']} |")
    L += ["", "Reasons per cell (e.g. `no_entry:no_strike_in_band`, `broken:no_exit_execution`) are in the JSON "
          "(`attrition.reasons`). Every completed path is usable for all six strategies (missed rebalances keep "
          "the hedge), so the matched sample = completed paths; the clean sample has no missed rebalance.", ""]
    hl, hf = RV.horizon_sens_lines(D.rv)
    L += ["## § Holding periods and horizon comparability", "",
          "The frozen design cuts a nominal horizon at the contract's expiry (known at entry). Actual holding "
          "periods (baseline exit; completed paths):", ""] + RV.holding_lines(D.rv) + [
          "", "Sensitivity (not a replacement of the frozen design): the primary comparisons on the paths that "
          "could prospectively reach their full horizon (expiry after the H-th day), next to all completed paths "
          "and the expiry-shortened paths; the 5-day full-horizon rows are the exactly five-trading-day paths. "
          "Paired block-bootstrap 95% intervals (frozen method):", ""] + hl + [
          "", f"Across the {hf['cells']} multi-day ATM cells the largest relative change of any strategy's SD between "
          f"all completed and full-horizon paths is {100 * hf['max_abs_sd_change']:.1f}%; the sign of SD(15) - SD(30) "
          f"changes in {len(hf['sign_change_15_30'])} cell(s){': ' + ', '.join(hf['sign_change_15_30']) if hf['sign_change_15_30'] else ''}. "
          "Shortened paths are mostly rank-1 (weekly) entries; their SD levels are lower because they are shorter.", ""]

    L += ["## § Results by rebalancing frequency", "",
          f"![distributions]({figs['dist']})", "", f"![sd]({figs['sd']})", ""]
    for src, h in HEADLINE:
        L += headline_block(D, src, h)
    L += ["Compact view of every baseline cell (gross SD by strategy; HE of 15 min; RMSE at 5 bp of 60 vs 15 min):", "",
          "| source | H | type | mny | n | SD unhedged | SD static | SD daily | SD 60 | SD 30 | SD 15 | HE 15 | RMSE5 60 | RMSE5 15 |",
          "|" + " --- |" * 14]
    for c in D.cells():
        if "strategies" not in c:
            continue
        st = c["strategies"]
        sd = lambda s: f(st[s]["by_cost"]["0.0"]["sd"], 1)
        L.append(f"| {c['source']} | {c['horizon']} | {c['option_type']} | {c['moneyness']} | {c['attrition']['completed']} | "
                 + " | ".join(sd(s) for s in engine.STRATEGIES) + f" | {f(st['15min']['by_cost']['0.0']['he'], 3)} | "
                 f"{f(st['60min']['by_cost']['5.0']['rmse'], 1)} | {f(st['15min']['by_cost']['5.0']['rmse'], 1)} |")
    L += [""]

    # data-derived statements
    L += ["### What the frequency comparisons show (computed over the 48 baseline cells with a bootstrap)", "",
          "| comparison (finer - coarser) | cells | finer has lower gross SD | CI of dSD below 0 | CI above 0 | "
          "dRMSE CI < 0 at 0 / 2 / 5 / 10 bp | dRMSE CI > 0 at 0 / 2 / 5 / 10 bp |", "|" + " --- |" * 7]
    for k, v in cmp_.items():
        rm = v["rmse"]
        L.append(f"| {k.replace('-', ' - ')} | {v['cells']} | {v['sd_lower']} | {v['sd_sig_lower']} | {v['sd_sig_higher']} | "
                 + " / ".join(str(rm[b][0]) for b in ("0.0", "2.0", "5.0", "10.0")) + " | "
                 + " / ".join(str(rm[b][1]) for b in ("0.0", "2.0", "5.0", "10.0")) + " |")
    v1, v2, v3 = cmp_["60min-daily"], cmp_["30min-60min"], cmp_["15min-30min"]
    L += ["", f"* Moving from static/daily to hourly rebalancing lowers the gross SD in "
          f"{cmp_['60min-static']['sd_lower']} of {cmp_['60min-static']['cells']} cells (CI below zero in "
          f"{cmp_['60min-static']['sd_sig_lower']}); 60 min vs daily: {v1['sd_lower']} of {v1['cells']} "
          f"({v1['sd_sig_lower']} with CI below zero).",
          f"* 30 vs 60 min: lower SD in {v2['sd_lower']} of {v2['cells']} cells, CI below zero in "
          f"{v2['sd_sig_lower']}, above zero in {v2['sd_sig_higher']}. 15 vs 30 min: lower in {v3['sd_lower']} of "
          f"{v3['cells']}, CI below zero in {v3['sd_sig_lower']}, above zero in {v3['sd_sig_higher']}.",
          f"* Net of costs, 15 min has a significantly *higher* RMSE than 30 min in {v3['rmse']['5.0'][1]} of "
          f"{v3['rmse']['5.0'][2]} cells at 5 bp and {v3['rmse']['10.0'][1]} at 10 bp (significantly lower: "
          f"{v3['rmse']['5.0'][0]} / {v3['rmse']['10.0'][0]}).",
          mult_bullet(D),
          f"* {'No' if v3['sd_sig_lower'] == 0 else v3['sd_sig_lower']} cell{'s' if v3['sd_sig_lower'] != 1 else ''} "
          "show a gross-SD reduction from 30 to 15 minutes whose interval excludes zero. No universal winning "
          "frequency is declared; the preferred frequency depends on horizon, source and the assumed cost "
          "(break-even table below).", ""]

    worse = [f"{src} H{h} {ot}" for src, h in HEADLINE for ot in ("CE", "PE")
             if D.cell(src, h, ot)["strategies"]["15min"]["by_cost"]["0.0"]["sd"]
             > D.cell(src, h, ot)["strategies"]["30min"]["by_cost"]["0.0"]["sd"]]
    L += [f"ATM headline cells where 15 min has a *higher* gross SD than 30 min: {', '.join(worse) or 'none'}. "
          "The explicit decomposition of this result (Budget session) is in section 'P&L decomposition and the "
          "2026-02-01 Budget session'.", ""]

    L += ["## § Transaction-cost sensitivity and break-even costs", "",
          f"![rmse vs cost]({figs['rmse_cost']})", "", f"![gross vs net]({figs['gross_net']})", "",
          f"![turnover]({figs['turnover']})", "", f"![effectiveness vs cost]({figs['he_cost']})", "",
          "Break-even one-way hedge cost (bp) at which the finer strategy's net RMSE (SD) equals the coarser "
          "one's, ATM headline cells; '-' = finer not better even at zero cost:", "",
          "| cell | " + " | ".join(f"{a} vs {b}" for a, b in PAIRS) + " |", "|" + " --- |" * (len(PAIRS) + 1)]
    for src, h in HEADLINE:
        for ot in ("CE", "PE"):
            c = D.cell(src, h, ot)
            row = []
            for a, b in PAIRS:
                be = c["break_even"][f"{a}-{b}"]
                if c.get("daily_identical_to_static") and "daily" in (a, b):
                    row.append("identical")
                    continue
                r1, r2 = be["rmse"].get("break_even_bp"), be["sd"].get("break_even_bp")
                row.append(f"{'-' if r1 is None else f'{r1:.1f}'} ({'-' if r2 is None else f'{r2:.1f}'})")
            L.append(f"| {src} H{h} {ot} | " + " | ".join(row) + " |")
    gc = RV.grid_check_summary(D.agg)
    L += ["", "**Exact break-even analysis (review).** Units: one-way basis points of the index hedge's traded "
          "notional, charged on every hedge trade (initial hedge, rebalances, final unwind) and financed to the "
          "exit; a round trip costs twice the rate. For strategies a (finer) and b, `f(c) = loss_a(c) - loss_b(c) "
          "= A c^2 + B c + C` with loss = MSE (`A = mean(A_a^2) - mean(A_b^2)`, `B = -2 [mean(P_a A_a) - "
          "mean(P_b A_b)]`, `C = mean(P_a^2) - mean(P_b^2)`; RMSE crosses where MSE does), variance (the same with "
          "central moments) or minus the mean (linear: `c* = (mean P_a - mean P_b) / (mean A_a - mean A_b)`). "
          "Every non-negative sign change is reported with the better strategy on each interval; linear, "
          "degenerate and no-real-root cases are classified and no crossing is forced. Validated against a "
          f"direct recomputation on a 0-30 bp grid (step 0.05): {gc['comparisons']:,} comparisons in {gc['cells']} "
          f"cells, all match = {gc['all_match']} (max deviation {gc['max_dev']:.3f} bp, below one grid step). "
          "Paired block-bootstrap distribution of the break-even (same weights as the frozen intervals; 0 = finer "
          "not better at zero cost, inf = finer better at every cost; 'poorly identified' = interval touches 0 or "
          "inf, or upper/lower > 3):", ""]
    L += RV.break_even_lines(D, HEADLINE)
    L += ["", "Option-cost sensitivity (same for every strategy; shifts the mean, raises RMSE, leaves SD "
          "differences between strategies unchanged) is in the JSON (`option_cost_sensitivity`).", ""]

    L += ["## § Hedging effectiveness and 95% confidence intervals", "",
          "Paired moving-block bootstrap over distinct entry dates (block = max(5, 2H) trading days, 2,000 "
          "replicates, seed 20261217; all paths of a sampled date kept together, so overlapping paths and "
          "shared market days are not treated as independent).", "",
          "| cell | HE static | HE daily | HE 60 | HE 30 | HE 15 |", "| --- | --- | --- | --- | --- | --- |"]
    for src, h in HEADLINE:
        for ot in ("CE", "PE"):
            c = D.cell(src, h, ot)
            st, bs = c["strategies"], c["bootstrap"]
            L.append(f"| {src} H{h} {ot} | " + " | ".join(
                f"{st[s]['by_cost']['0.0']['he']:.3f} {ci_s(bs['he_gross'][s], 3)}" for s in HEDGED) + " |")
    L += ["", "Differences (finer - coarser; negative = finer better):", ""] + CI_HEAD
    for src, h in HEADLINE:
        L += ci_block(D, src, h)
    neg = [(c["source"], c["horizon"], c["option_type"], c["moneyness"], s) for c in D.cells() if "strategies" in c
           for s in HEDGED if (c["strategies"][s]["by_cost"]["0.0"]["he"] or 0) < 0]
    L += ["", f"Negative gross HE occurs in {len(neg)} strategy-cell combinations"
          + (f": {neg[:10]}" if neg else "") + ".", ""]
    L += ["## § Multiplicity-adjusted inference (additional development analysis)", "",
          "The percentile intervals above are retained. The review adds hypothesis families defined from the "
          "research questions (one comparison and metric over the 48 baseline cells; primary: static vs 60, "
          "60 vs 30 and 30 vs 15 min gross SD, and 15 vs 30 min net RMSE at 5 and 10 bp), null-centred "
          "studentised paired block-bootstrap p-values (`T* = (D* - D_hat)/se`; p = share of |T*| >= |T|), Holm "
          "within each family, the Romano-Wolf step-down max-T adjustment on joint replicates (common date draws "
          "within a source preserve cross-cell dependence) and Benjamini-Hochberg as an exploratory sensitivity "
          "(the cells are positively dependent). These families were defined after the development results were "
          "seen. A non-significant difference is not evidence of equivalence. Where a percentile interval "
          "excludes zero but the null-centred p-value exceeds 0.05, the bootstrap distribution of the SD "
          "difference is skewed: the percentile interval is not a symmetric test, the centred statistic is.", "",
          f"![multiplicity]({figs['mult']})", ""]
    L += RV.multiplicity_lines(D.agg)
    L += ["", "ATM cells of the 60-vs-30, 30-vs-15 (gross SD) and 15-vs-30 (net RMSE at 5 bp) families (block 10):", ""]
    L += RV.multiplicity_cell_lines(D.agg)
    L += ["", "The cells are not independent: CE and PE at one strike are near-replicas once hedged (put-call "
          "parity) and horizons of one entry overlap. Correlation of hedged gross P&L between CE and PE entered "
          "on the same date, rank and strike:", ""] + RV.ce_pe_lines(D.rv) + [""]

    L += ["## § Sensitivities (predefined; none used to choose an assumption)", "",
          "| cell | scenario | SD static | SD 60 | SD 15 | mean 15 | HE 15 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for src, h in HEADLINE:
        c = D.cell(src, h, "CE")
        base = c["strategies"]
        L.append(f"| {src} H{h} CE | baseline | {f(base['static']['by_cost']['0.0']['sd'])} | "
                 f"{f(base['60min']['by_cost']['0.0']['sd'])} | {f(base['15min']['by_cost']['0.0']['sd'])} | "
                 f"{f(base['15min']['by_cost']['0.0']['mean'])} | {f(base['15min']['by_cost']['0.0']['he'], 3)} |")
        for sc, v in c["scenarios"].items():
            L.append(f"| | {sc} | {f(v['static']['sd_gross'])} | {f(v['60min']['sd_gross'])} | "
                     f"{f(v['15min']['sd_gross'])} | {f(v['15min']['mean_gross'])} | {f(v['15min']['he_gross'], 3)} |")
    L += ["", "`delta_updated_trading_clock`: the updated delta on the trading-time clock (protocol section 3 "
          "sensitivity; identical to the frozen rule at the row instant, see section 'Delta'). `iv_fallback` "
          "(exploratory, review): a decision without an eligible IV within 15 minutes uses the latest same-day "
          "reliable row of any age with spot and maturity updated, instead of keeping the hedge.", "",
          "Clean sample (no missed rebalance) and normalised SDs:", "",
          "| cell | clean n | clean SD static / 60 / 15 | SD bp of spot static / 60 / 15 | SD per premium static / 60 / 15 (n) |",
          "| --- | --- | --- | --- | --- |"]
    for src, h in HEADLINE:
        for ot in ("CE", "PE"):
            c = D.cell(src, h, ot)
            cs, nm = c.get("clean_sample", {}), c["normalised"]
            pp = nm.get("sd_per_premium_gross", {})
            L.append(f"| {src} H{h} {ot} | {cs.get('n')} | " + " / ".join(f(cs.get(s, {}).get("sd_gross"), 1) for s in ("static", "60min", "15min"))
                     + " | " + " / ".join(f(nm["sd_bp_of_spot_gross"][s], 1) for s in ("static", "60min", "15min"))
                     + " | " + " / ".join(f(pp.get(s), 3) for s in ("static", "60min", "15min")) + f" ({nm['premium_normalised_n']}) |")
    L += [""]

    L += ["## § Survivorship and selection bias", "", f"![survivorship]({figs['surv']})", "",
          "Completion is decided by the option's exit availability, identical for all strategies, so the "
          "paired comparison is internally matched; but the completed set can be calmer than the initiated "
          "set. Completion rate by tercile of |log spot move| to the planned exit (terciles over all initiated "
          "paths; diagnostic only, uses the realised move) and the completion-rate reweighted HE:", "",
          "| cell | completion small / mid / large move | HE 15 small / mid / large | HE 15 unweighted | HE 15 reweighted (retrospective: uses the realised move) | E2: completed / initiated | E2 SD static / 60 / 15 |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for src, h in HEADLINE:
        for ot in ("CE", "PE"):
            c = D.cell(src, h, ot)
            sv = c["survivorship"]
            e2 = D.cell(src, h, ot, rule="E2")
            ts = sv["terciles"]
            L.append(f"| {src} H{h} {ot} | " + " / ".join(f(100 * (t['completion_rate'] or 0), 1) for t in ts)
                     + " | " + " / ".join(f((t.get('he_gross') or {}).get('15min'), 3) for t in ts)
                     + f" | {f(sv['unweighted_he_gross']['15min'], 3)} | {f(sv['reweighted']['15min']['he_gross'], 3)} | "
                     f"{e2['attrition']['completed']} / {e2['attrition']['initiated']} | "
                     + " / ".join(f(e2['strategies'][s]['by_cost']['0.0']['sd'], 1) for s in ("static", "60min", "15min")) + " |")
    mono = sum(1 for src, h in HEADLINE for ot in ("CE", "PE")
               if all((D.cell(src, h, ot)["survivorship"]["terciles"][i].get("he_gross") or {}).get("15min", 0)
                      < (D.cell(src, h, ot)["survivorship"]["terciles"][i + 1].get("he_gross") or {}).get("15min", 0)
                      for i in range(2)))
    L += ["", "Median |log move| completed vs broken (ATM CE): " + "; ".join(
          f"{src} H{h} {100 * (D.cell(src, h, 'CE')['abs_log_move']['completed']['median'] or 0):.2f}% vs "
          f"{100 * (D.cell(src, h, 'CE')['abs_log_move']['broken']['median'] or 0):.2f}%" for src, h in HEADLINE) + ".", "",
          f"HE of 15 min rises from the small- to the large-move tercile in {mono} of {len(HEADLINE) * 2} "
          "headline cells (large moves are dominated by delta, which the hedge removes), so losing large-move "
          "paths tends to *lower* measured HE levels rather than inflate them; the completion-rate reweighting "
          "changes HE by the amounts in the table (a retrospective sensitivity, see below). "
          "Rahul multi-day paths remain a calm-market survivor subsample; the E2 rule (prospective exit at "
          "|K/S - 1| > 1.5%) recovers most of them at the price of shorter, path-dependent holding periods.", "",
          "**Review of the reweighting.** The move-tercile weights use the realised move to the planned exit "
          "(`abs_log_move_planned`): this is FUTURE information, so that exercise is a **retrospective "
          "sensitivity**, not a feasible correction; it assumes completion is at random within a tercile. A "
          "feasible alternative models completion from entry-time variables only (" + ", ".join(
          __import__("hedging.review", fromlist=["x"]).PROSPECTIVE_VARS) + "; logistic regression per source and "
          "horizon). Weight distributions, effective sample sizes and resulting SDs (ATM):", ""] + RV.survivorship_lines(D.rv) + [
          "", "Completed (frozen), full-horizon and E2 samples side by side:", ""] + RV.survivorship_compare_lines(D.rv) + [
          "", surv_text(D), "", "**What remains unidentified.** " + D.rv["sources"]["rahul"]["survivorship"]["unidentified"], ""]

    L += ["## § Regimes, maturity and expiry-day positions", "", f"![regimes]({figs['regimes']})", "",
          "Lagged realised-volatility regimes: 5-minute index returns over the previous 5 data days, expanding "
          "terciles of earlier days only (burn-in 40 days). Subgroups with n < 100 are flagged small.", "",
          "| cell | subgroup | n | SD unhedged | SD static | SD 60 | SD 15 | HE 15 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for src, h in HEADLINE:
        sub = D.cell(src, h, "CE")["subgroups"]
        for kind in ("regime", "dte"):
            for name, g in sub[kind].items():
                if g["n"] < 3:
                    continue
                L.append(f"| {src} H{h} CE | {kind} {name}{' (small)' if g['small_sample'] else ''} | {g['n']} | "
                         + " | ".join(f(g[s]["sd_gross"], 1) for s in ("unhedged", "static", "60min", "15min"))
                         + f" | {f(g['15min']['he_gross'], 3)} |")
    L += [""]

    L += budget_section(D, figs)

    rs = D.recon["summary"]
    L += ["## § Accounting and timing audit; independent reconciliation", "",
          "Accounting audit (`python -m hedging.audit`): the engine's own event records of a stratified sample "
          "(every source x horizon x exit rule x option type, plus targeted missed-rebalance, expiry-shortened, "
          "delayed-execution and E2 paths) are re-valued with the discounted-gains identity under every strategy "
          "and scenario (non-zero financing, zero financing, implied carry, delta variants, IV fallback) at 0 and "
          "5 bp, and compared with the ledger and with the stored results. Timing audit: chronological checks on "
          "the same event records.", ""] + RV.audit_lines(D.audit, D.recon) + [
          "", "Execution timing: the hedge quantity is fixed from information available at the decision instant "
          "(IV rows ending at or before it, the decision bar's spot) before any execution price exists. At entry "
          "and exit the hedge trades on the same bar as the option (the first bar in +1..+5 where the option "
          "traded), so the legs are synchronised and no asynchronous exposure is incurred; whether the option "
          "trades within 5 minutes is unknown at the decision and only decides *whether* a position is opened "
          "or closed (else `no_entry_execution` / broken), never the hedge quantity. If the hedge leg had instead "
          "traded at the first bar after the decision, the measured exposure would be as in the table. A missing "
          "exit fill is never replaced by an earlier price (broken path).", "",
          "Independent raw-row reconciliation (`python -m hedging.reconcile`): "
          f"{rs['n_paths']} paths ({rs['n_completed']} completed) were recomputed by `hedging.inspect_path."
          "independent`, which shares no data-access, timing, delta or accounting code with the engine (raw rows via "
          "`data.query`, timezone-aware datetimes, the Phase-3 BSM delta, the discounted-gains identity). Result: "
          f"all agree = {rs['all_agree']}; prices match = {rs['all_prices_match']}; trade counts match = "
          f"{rs['all_trade_counts_match']}; max |difference| = {rs['max_abs_diff_points']:.1e} points over "
          f"{rs['comparisons']:,} comparisons.", "",
          f"{rs['n_paths']} paths ({rs['n_completed']} completed) were recomputed by `hedging.inspect_path."
          "independent`, which shares no data-access, timing or delta code with the engine (raw rows via "
          "`data.query`, timezone-aware datetimes, the Phase-3 BSM delta, the loop ledger). Result: "
          f"all agree = {rs['all_agree']}; prices match = {rs['all_prices_match']}; trade counts match = "
          f"{rs['all_trade_counts_match']}; max |difference| = {rs['max_abs_diff_points']:.1e} points.", "",
          "| example | outcome | path | 15-min decomposition (option / hedge / financing = gross) | trades | missed |",
          "| --- | --- | --- | --- | --- | --- |"]
    for p in D.recon["paths"]:
        if p["label"] == "random":
            continue
        if p["outcome_engine"] != "completed":
            L.append(f"| {p['label']} | {p['outcome_engine']} (independent exit found: {p['independent_exit_found']}) | "
                     f"{p['entry_id']} H{p['horizon']} | no P&L (no exit price invented) | | |")
            continue
        d, ps = p["decomposition_15min"], p["path_summary"]
        miss = {k.replace('missed_', ''): v for k, v in p["missed_by_reason_15min"].items() if v}
        L.append(f"| {p['label']} | completed, max diff {p['max_abs_diff']:.1e} | {p['entry_id']} H{p['horizon']} "
                 f"({ps['entry_date']} -> {ps['exit_date']}) | {d['option']:.2f} / {d['hedge']:.2f} / "
                 f"{d['financing']:.2f} = {d['gross']:.2f} | {d['n_trades']} | {miss or 0} |")
    L += ["", f"![example path]({figs['example']})", ""]

    sy = D.syn
    h1, h5 = sy["H1"]["strategies"], sy["H5"]["strategies"]
    L += ["## § Synthetic validation (model check, separate from the historical findings)", "",
          f"Same engine on synthetic Black-Scholes days ({sy['assumptions']}; {sy['n_paths']} paths per "
          "horizon):", "",
          "| strategy | H1 mean | H1 SD | H1 trades | H5 mean | H5 SD | H5 trades |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for s in engine.STRATEGIES:
        L.append(f"| {LABEL[s]} | {h1[s]['mean']:.3f} | {h1[s]['sd']:.3f} | {h1[s]['mean_trades']:.0f} | "
                 f"{h5[s]['mean']:.3f} | {h5[s]['sd']:.3f} | {h5[s]['mean_trades']:.0f} |")
    cc = sy["carry_check_H1_q3pct"]
    L += ["", "**Theory (review).** For a hedge held on (e_k, e_{k+1}] at the delta of decision instant d_k, "
          "`Delta_t - h_t ~ Gamma_t (S_t - S_{d_k})`, so to leading order `Var = sigma^4 int E[Gamma^2 S^4] (t - d_k) dt`. "
          "With equal spacing dt and execution delay delta this is `Gamma^2 S^4 sigma^4 T (dt/2 + delta)`: the "
          "intraday 15/60-minute SD ratio is sqrt((7.5 + 1)/(30 + 1)) = 0.524, not sqrt(rebalance-count ratio). "
          "The table integrates the formula over the engine's actual schedule (entry 09:17, executions one bar "
          "after each grid decision, exit 15:17), the lognormal spot (Gauss-Hermite) and calendar-time overnight "
          "steps; terminal liquidation is at the model price (no payoff kink). Static/daily theory is a "
          "linearisation and overstates their SD.", ""] + RV.synthetic_lines(sy) + [
          "", f"* Five-day paths: an overnight step of length L adds `Gamma^2 S^4 sigma^4 L^2 / 2`, which no intraday "
          f"rebalancing removes; under calendar-time GBM this floor dominates (theory 60 / 30 / 15 min = "
          f"{sy['theory']['sd']['H5']['60min']:.1f} / {sy['theory']['sd']['H5']['30min']:.1f} / "
          f"{sy['theory']['sd']['H5']['15min']:.1f}). The historical decomposition (section 'P&L decomposition') shows "
          "that in the data overnight segments carry a minority of hedged variance and IV changes (vega) a large "
          "share, so the synthetic floor is a model property, only partly supported empirically.",
          f"* With q = 3%, the implied-carry scenario's mean 15-min P&L is {cc['15min']['implied_carry_mean']:.4f} "
          f"vs {cc['15min']['baseline_no_dividend_mean']:.4f} without dividends: the carry accounting is "
          "consistent.", f"", f"![synthetic]({figs['syn']})", "",
          "Unit tests (`tests/test_hedging_*.py`) cover the 20 required cases: constant / rising / falling "
          "underlying, hand-calculated cash flows, static and unhedged turnover, zero and positive costs "
          "(costs never improve net P&L; cost linearity), call/put hedge signs, establishment and "
          "liquidation once, missed executions, overnight and weekend accrual, stale-IV rejection, "
          "future-data leakage, contract disappearance, missing terminal sessions, holdout refusal, "
          "opposite-leg IV with recomputed held delta, identical schedules, no artificial cash, "
          "reconciliation of every component.", ""]

    L += ["## § Holdout protection", "",
          "* `hedging.guard.assert_development` is called by the market loader, the path builder, the "
          "experiment writer and the statistics loader; the loader opens no partition dated >= 2026-04-01.",
          "* Paths are planned over the full official calendar, so a path reaching the holdout is "
          "`excluded_holdout_crossing` (counts in section 9), never shortened.",
          f"* Largest exit date in the development outputs: Rahul {R['max_exit_date']}, Senthil {S['max_exit_date']} "
          "(asserted when writing and tested on the written files).",
          "* `python -m hedging.holdout` refuses without `--confirm-single-holdout-evaluation`, a reviewer's "
          "`reports/hedging_development_final.json` recording `authorised: true`, an exact match of every "
          "material code / configuration / reference hash with that file (`hedging.freeze.verify`; any later "
          "change is refused) and an absent holdout output; it was **not run**. No development module passes "
          "`allow_holdout=True` (tested). Review correction: before the review the command could not have "
          "produced the frozen statistics (the statistics loader refused holdout dates and no `run.json` was "
          "written); `hedging.stats.run(allow_holdout=True)` is now reachable only from `hedging.holdout`.",
          "* Candidate freeze manifest: `reports/hedging_development_freeze_candidate.json` (protocol version and "
          "hash, code/config/reference hashes, IV digest, data boundaries, rules, costs, metrics, statistical "
          "method, seeds, development result hashes, limitations). It is a candidate for review, not an "
          "authorisation.", ""] + holdout_plan_lines()

    rr, sr = R["run"], S["run"]
    L += ["## § Runtime and storage", "",
          f"* Experiment: Rahul {rr['simulation_seconds']} s wall ({rr['chunk_seconds_sum']} s worker time, "
          f"{rr['workers']} workers, peak worker RSS {rr['max_worker_peak_rss_mb']:.0f} MB); Senthil "
          f"{sr['simulation_seconds']} s ({sr['chunk_seconds_sum']} s, peak {sr['max_worker_peak_rss_mb']:.0f} MB).",
          f"* Local outputs (git-ignored, `data/derived/hedging/`): Rahul {rr['path_rows']:,} path rows / "
          f"{rr['result_rows']:,} result rows ({sum(rr['bytes'].values()) / 1e6:.1f} MB); Senthil "
          f"{sr['path_rows']:,} / {sr['result_rows']:,} ({sum(sr['bytes'].values()) / 1e6:.1f} MB).",
          f"* Statistics {A['seconds']} s; IV inputs: config digest {rr['iv_config_digest']} (checked).", ""]

    L += ["## § Limitations", "",
          "* Index proxy: no futures prices; the spot index cannot be traded fractionally; no basis risk, "
          "margin, roll or execution modelled. No executable or profitability claim.",
          "* Minute closes are last trades, not quotes; option fills at closes ignore spreads (option cost is "
          "only a scenario). Rahul spot is a consensus of vendor fields.",
          "* Hypothetical, not calibrated, cost grid; financing at the 91-day T-bill rate (term mismatch for "
          "overnight funding; Phase 4 suggests market-implied financing ~1.8 pp higher in 2025-26).",
          "* IVs are calendar-time and may be up to 15 minutes old; expiry-day IVs are often unreliable "
          "(missed rebalances concentrate there).",
          "* Survivorship: completion depends on vendor coverage (Rahul ATM+/-10 window) and correlates with "
          "large moves; Senthil lacks 4 official sessions and has the 2024-04-18/19 gaps.",
          "* Overlapping paths and entries share market days; block bootstrap intervals are approximate and "
          "many comparisons are reported; the review adds Holm / Romano-Wolf families, but other tables are "
          "unadjusted; CE/PE cells at one strike are near-replicas; subgroup results with n < 100 are flagged.",
          "* Hedged-P&L variance on multi-day horizons is dominated by IV changes (vega) and intraday gamma/theta, "
          "which delta-hedging frequency cannot remove; Greek approximations leave large residuals on jump days.",
          "* Survivorship: broken paths' P&L is unidentified; prospective reweighting assumes missing-at-random "
          "given entry variables; the move-tercile reweighting uses future information (retrospective only).",
          "* Review analyses (multiplicity families, full-horizon subset, decomposition, influence, IV fallback) "
          "were defined after the development results were seen.",
          "* Results are period-specific (2024 vs 2025-26 cannot be separated from source differences).", ""]

    L += ["## § Reproduce", "", "```",
          "PYTHONPATH=src .venv/bin/python -m pytest tests/test_hedging_*.py      # synthetic + accounting tests",
          "PYTHONPATH=src .venv/bin/python -m hedging.synthetic                   # BS model check (~5 s)",
          "PYTHONPATH=src .venv/bin/python -m hedging.experiment rahul senthil    # development run (~2 min, 4 workers)",
          "PYTHONPATH=src .venv/bin/python -m hedging.reconcile                   # independent reconciliation (~3 min)",
          "PYTHONPATH=src .venv/bin/python -m hedging.stats                       # aggregates, bootstrap, multiplicity (~1.5 min)",
          "PYTHONPATH=src .venv/bin/python -m hedging.review                      # review: sample, horizons, survivorship, influence (~1 min)",
          "PYTHONPATH=src .venv/bin/python -m hedging.audit                       # accounting + timing audit (~2 min)",
          "PYTHONPATH=src .venv/bin/python -m hedging.decompose                   # P&L decomposition (~3 min)",
          "PYTHONPATH=src .venv/bin/python -m hedging.report                      # figures + this file",
          "PYTHONPATH=src .venv/bin/python -m hedging.freeze                      # candidate freeze manifest (last)",
          "PYTHONPATH=src .venv/bin/python -m hedging.inspect_path rahul 2025-03-04 1 CE ATM --horizon 1 --strategy 15min",
          "# protected, NOT run in Phase 5A: python -m hedging.holdout --confirm-single-holdout-evaluation",
          "```", "", "Frequency comparison and cost sensitivity: `cells[*].strategies`, `multiplicity` ("
          "`break_even`, `bootstrap` in the JSON). Configuration, seeds and metric definitions: "
          "`config` in the JSON and `reports/phase5_protocol.md` section 6.", ""]
    return "\n".join(L)


def number_sections(md: str) -> str:
    out, k = [], 0
    for line in md.split("\n"):
        if line.startswith("## § "):
            k += 1
            line = f"## {k}. " + line[5:]
        out.append(line)
    return "\n".join(out)


def main() -> int:
    D = Data()
    figs = {"dist": fig_distributions(D), "sd": fig_sd_vs_frequency(D), "rmse_cost": fig_rmse_vs_cost(D),
            "turnover": fig_turnover(D), "he_cost": fig_he_vs_cost(D), "gross_net": fig_gross_net(D),
            "example": fig_example(D), "surv": fig_survivorship(D), "regimes": fig_regimes(D),
            "syn": fig_synthetic(D), "mult": RV.fig_multiplicity(D.agg, _save),
            "attr": RV.fig_attribution(D.dec, _save)}
    MD.write_text(number_sections(render(D, figs)))
    print(f"wrote {MD} and {len(figs)} figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
