"""Publication summary figures, drawn from committed aggregate JSON only (via :mod:`publication.values`).

Each figure is written as a vector PDF (for the typeset report) and a PNG (for GitHub Markdown)
under ``reports/figures/publication/``.  No figure plots a market observation: inputs are the saved
per-cell statistics, bootstrap intervals and attrition counts.  Palette: Okabe-Ito (colour-blind
safe); strategies are also distinguished by marker shape.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from .values import HORIZONS, PRIMARY, TYPES, Values, rmse, sd  # noqa: E402

OUT = Path("reports/figures/publication")

INK = "#222222"
GRID = "#e6e6e6"
HOLD = "#0072B2"      # holdout
DEV = "#7a7a7a"       # development
SIG = "#0072B2"
NONSIG = "#9ecae1"
COL = {"unhedged": "#bbbbbb", "static": "#999999", "daily": "#E69F00", "60min": "#56B4E9",
       "30min": "#0072B2", "15min": "#D55E00"}
MARK = {"unhedged": "x", "static": "s", "daily": "D", "60min": "^", "30min": "v", "15min": "o"}
LAB = {"unhedged": "Unhedged", "static": "Static", "daily": "Daily", "60min": "60 min", "30min": "30 min",
       "15min": "15 min"}
CELLS = [(h, t) for h in HORIZONS for t in TYPES]


def style(base: float = 8.5) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": base, "axes.titlesize": base + 0.5,
        "axes.labelsize": base, "xtick.labelsize": base - 0.5, "ytick.labelsize": base - 0.5,
        "legend.fontsize": base - 0.5, "axes.edgecolor": "#555555", "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": "#444444", "ytick.color": "#444444",
        "text.color": INK, "axes.labelcolor": INK, "lines.linewidth": 1.3, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.compression": 9,
    })


def save(fig, name: str, out: Path, dpi: int = 200) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    fig.savefig(paths[0], metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})
    fig.savefig(paths[1], dpi=dpi, metadata={"Software": None})
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- diagrams
def _box(ax, x, y, w, h, text, fc="#f4f7fb", ec="#5b7fa6", fs=7.6, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.8, clip_on=False))
    lines = text.split("\n")
    if bold_first:
        ax.text(x + w / 2, y + h - 0.035, lines[0], ha="center", va="top", fontsize=fs + 0.7, weight="bold")
        ax.text(x + w / 2, y + h - 0.115, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs,
                linespacing=1.35, color="#333333")
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, x0, y0, x1, y1, color="#5b7fa6"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=color))


def fig_pipeline(V: Values, out: Path) -> list[Path]:
    """Two rows read left to right; an elbow connector leads from the inputs to the hedging study."""
    f = V.f
    fig, ax = plt.subplots(figsize=(7.0, 3.55))
    ax.set_axis_off()
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.02, 1.04)
    w, h = 0.218, 0.33
    xs = [0.012 + k * 0.2545 for k in range(4)]
    y1, y2 = 0.62, 0.06
    top = [
        f"Raw archives\nTwo vendor archives;\n{f['data.raw_rows']}\nminute bars",
        f"Canonical store\nNSE expiry calendar,\ncontract identity and\nquarantine",
        "Pricing engine\nBSM, CRR, Monte Carlo;\nnumerical validation",
        f"Implied volatility\nParity forwards and\nBlack-76 inversion;\n{f['iv.reliable']} reliable",
    ]
    bottom = [
        "Frozen protocol\nDesign and metrics\nfixed before any\nhedging statistic",
        f"Development run\nSenthil 2024 and\nRahul 2025\u201326;\n{f['dev.completed_total']} completed",
        "Review, freeze\nMultiplicity control,\naudits, hash-verified\nmanifest",
        f"Holdout, run once\nRahul, {f['ho.days']} trading days;\n{f['ho.n_replicated']} of 5 families\nreplicated",
    ]
    ax.text(0.012, 1.0, "A. Data, pricing and implied volatility", fontsize=7.4, color="#444444", va="center")
    ax.text(0.012, 0.44, "B. Hedging study", fontsize=7.4, color="#444444", va="center")
    for k, (x, t) in enumerate(zip(xs, top)):
        _box(ax, x, y1, w, h, f"{k + 1}. " + t, fs=6.3)
    for k, (x, t) in enumerate(zip(xs, bottom)):
        _box(ax, x, y2, w, h, f"{k + 5}. " + t, fs=6.3, fc="#fbf6ee" if k < 3 else "#eaf3ea",
             ec="#b08a4f" if k < 3 else "#4f8a55")
    for k in range(3):
        _arrow(ax, xs[k] + w + 0.004, y1 + h / 2, xs[k + 1] - 0.004, y1 + h / 2)
        _arrow(ax, xs[k] + w + 0.004, y2 + h / 2, xs[k + 1] - 0.004, y2 + h / 2, "#b08a4f")
    # elbow connector: below box 4, left along the gap, down into box 6 (the development run)
    ymid = 0.515
    xr, xl = xs[3] + w / 2, xs[1] + w / 2
    ax.plot([xr, xr, xl], [y1 - 0.005, ymid, ymid], color="#888888", lw=0.9)
    _arrow(ax, xl, ymid, xl, y2 + h + 0.006, "#888888")
    ax.text((xl + xr) / 2, ymid + 0.022, "IV, rate and calendar inputs", ha="center", va="bottom",
            fontsize=6.4, color="#666666", style="italic")
    return save(fig, "fig_pipeline", out)


def fig_timeline(V: Values, out: Path) -> list[Path]:
    """Bar labels, availability, decision and execution instants for a rebalance at grid bar g."""
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    ax.set_axis_off()
    ax.set_xlim(-9.6, 16.6)
    ax.set_ylim(-3.05, 1.75)
    fs = 7.4
    # bar g-15 drawn apart, an ellipsis for g-14 .. g-6, then bars g-5 .. g+5
    ax.add_patch(plt.Rectangle((-7.6, 0), 1.0, 0.55, fc="#dbe9f6", ec="white", lw=0.8))
    ax.text(-6.0, 0.27, "\u22ef", ha="center", va="center", fontsize=fs + 1, color="#555555")
    for m in range(-5, 6):
        fc = "#9ecae1" if m == 0 else ("#dbe9f6" if m < 0 else "#fde3cf")
        ax.add_patch(plt.Rectangle((m, 0), 1.0, 0.55, fc=fc, ec="white", lw=0.8))
    for x, lab in ((-7.1, "g\u221215"), (0.45, "g"), (1.6, "g+1"), (5.5, "g+5")):
        ax.text(x, -0.2, lab, ha="center", va="top", fontsize=fs - 0.6, color="#333333")
    ax.text(-7.75, 0.27, "bars", ha="right", va="center", fontsize=fs - 0.6, color="#555555")
    ax.plot([1.0, 1.0], [-0.65, 0.7], color=INK, lw=1.1)
    ax.text(0.9, -0.75, "decision \u03c4$_g$\n(end of bar g)", ha="right", va="top", fontsize=fs, color=INK)
    ax.plot([2.0, 2.0], [-0.65, 0.7], color="#D55E00", lw=1.0)
    ax.text(2.1, -0.75, "earliest fill\n(g+1 close)", ha="left", va="top", fontsize=fs, color="#D55E00")
    ax.plot([6.0, 6.0], [-1.55, 0.7], color="#D55E00", lw=1.0)
    ax.text(6.1, -1.6, "latest fill\n(g+5 close)", ha="left", va="top", fontsize=fs, color="#D55E00")
    ax.annotate("", xy=(1.0, 0.92), xytext=(-7.6, 0.92), arrowprops=dict(arrowstyle="<->", color=HOLD, lw=0.9))
    ax.text(-7.6, 1.05, "IV rows available by \u03c4$_g$,\nat most 15 minutes old", ha="left", va="bottom", fontsize=fs,
            color=HOLD)
    ax.annotate("", xy=(6.0, 0.92), xytext=(1.0, 0.92), arrowprops=dict(arrowstyle="<->", color="#D55E00", lw=0.9))
    ax.text(3.5, 1.05, "execution window", ha="center", va="bottom", fontsize=fs, color="#D55E00")
    ax.text(8.2, 0.35, "Example (regular session)\nentry bar 09:15: decision 09:16,\n  fill 09:17\u201309:21 IST\n"
            "exit bar 15:15: decision 15:16,\n  fill 15:17\u201315:21 IST", fontsize=fs, va="center", ha="left",
            linespacing=1.4, color="#333333")
    ax.text(-9.5, -2.3, "At \u03c4$_g$ the target hedge h$_g$ = \u2212D (F/S) \u0394$^{fwd}$ is fixed from the selected row "
            "and the spot of bar g. It is filled at the close of the first\nlater bar with a valid spot (option trades "
            "also need a traded, non-stale option bar). With no fill within five bars, no eligible\nimplied volatility or "
            "no spot, the rebalance is missed and the previous hedge is kept.",
            fontsize=fs - 0.6, va="top", ha="left", linespacing=1.45)
    return save(fig, "fig_timeline", out)


# --------------------------------------------------------------------------- holdout results
def fig_sd_frequency(V: Values, out: Path) -> list[Path]:
    """Gross SD by rebalancing strategy, holdout (solid) and Rahul development (dashed)."""
    strats = ["static", "daily", "60min", "30min", "15min"]
    xl = ["Static", "Daily", "60", "30", "15"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    hcol = {1: "#56B4E9", 2: "#009E73", 3: "#E69F00", 5: "#CC79A7"}
    hmark = {1: "o", 2: "s", 3: "^", 5: "D"}
    for ax, t in zip(axes, TYPES):
        for hh in HORIZONS:
            c = V.v["ho.atm"][(hh, t)]
            d = V.v["dev.atm"][(hh, t)]
            ax.plot(range(5), [sd(c, s) for s in strats], color=hcol[hh], marker=hmark[hh], ms=4,
                    label=f"H = {hh} (n = {c['attrition']['completed']})")
            ax.plot(range(5), [sd(d, s) for s in strats], color=hcol[hh], ls=(0, (2, 2)), lw=0.9, alpha=0.8)
        ax.set_xticks(range(5), xl)
        ax.set_xlabel("Rebalancing strategy (minutes)")
        ax.set_title(f"ATM {'calls' if t == 'CE' else 'puts'} ({t})")
        ax.set_ylim(0, None)
        ax.legend(loc="upper right", handlelength=1.6)
    axes[0].set_ylabel("Gross SD of discounted P&L\n(index points per option unit)")
    axes[1].text(0.02, 0.03, "solid: holdout; dashed: Rahul development\nH = 1: daily = static by construction",
                 transform=axes[1].transAxes, fontsize=6.8, color="#555555")
    fig.tight_layout(w_pad=1.2)
    return save(fig, "fig_sd_frequency", out)


def _forest(ax, V: Values, name: str, show_labels: bool, title: str):
    fc = V.v["ho.fam_cells"][name]
    dev = {(x["horizon"], x["option_type"]): x for x in V.v[f"ho.{name}.rep"]["cells"]}
    dcells = {(c["horizon"], c["option_type"]): c for c in V.v[f"dev.mult.{name}.cells"]
              if c["source"] == "rahul" and c["moneyness"] == "ATM"}
    ys = list(range(len(CELLS)))[::-1]
    for y, key in zip(ys, CELLS):
        c = fc[key]
        d = dcells[key]
        ax.plot(d["ci95"], [y - 0.18] * 2, color=DEV, lw=1.0)
        ax.plot(d["diff"], y - 0.18, marker="D", ms=3.6, mfc="white", mec=DEV, ls="none")
        sig = c["p_holm"] < 0.05
        ax.plot(c["ci95"], [y + 0.14] * 2, color=HOLD, lw=1.6)
        ax.plot(c["diff"], y + 0.14, marker="o", ms=4.6, mfc=HOLD if sig else "white", mec=HOLD, ls="none")
        assert abs(dev[key]["development_diff"] - d["diff"]) < 1e-9
    ax.axvline(0, color="#444444", lw=0.8)
    ax.set_yticks(ys, [f"H{h} {t}" for h, t in CELLS] if show_labels else [])
    ax.set_ylim(-0.7, len(CELLS) - 0.3)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("Difference (index points)")
    ax.grid(axis="y", visible=False)


def _forest_legend(fig, y=-0.02):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=HOLD, marker="o", mfc=HOLD, lw=1.6, label="Holdout, Holm $p<0.05$"),
         Line2D([], [], color=HOLD, marker="o", mfc="white", lw=1.6, label="Holdout, not significant after Holm"),
         Line2D([], [], color=DEV, marker="D", mfc="white", lw=1.0, label="Rahul development")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, y))


def fig_effects_sd(V: Values, out: Path) -> list[Path]:
    names = PRIMARY[:3]
    titles = ["60 min $-$ static", "30 min $-$ 60 min", "15 min $-$ 30 min"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.4))
    for k, (ax, n, tt) in enumerate(zip(axes, names, titles)):
        _forest(ax, V, n, k == 0, f"Gross SD: {tt}\n[{V.f[f'ho.{n}.class']}]")
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.8)
    _forest_legend(fig)
    return save(fig, "fig_effects_sd", out)


def fig_effects_rmse(V: Values, out: Path) -> list[Path]:
    names = PRIMARY[3:]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for k, (ax, n) in enumerate(zip(axes, names)):
        bp = "5" if "5bp" in n else "10"
        _forest(ax, V, n, k == 0, f"Net RMSE at {bp} bp: 15 min $-$ 30 min\n[{V.f[f'ho.{n}.class']}]")
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.0)
    _forest_legend(fig)
    return save(fig, "fig_effects_rmse", out)


def fig_rmse_cost(V: Values, out: Path) -> list[Path]:
    costs = [0, 0.5, 1, 2, 5, 10]
    strats = ["static", "daily", "60min", "30min", "15min"]
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.9), sharex=True)
    for col, hh in enumerate(HORIZONS):
        for row, t in enumerate(TYPES):
            ax = axes[row, col]
            c = V.v["ho.atm"][(hh, t)]
            for s in strats:
                if hh == 1 and s == "daily":
                    continue
                ax.plot(costs, [rmse(c, s, x) for x in costs], color=COL[s], marker=MARK[s], ms=2.8, lw=1.0,
                        label=LAB[s])
            ax.set_title(f"H{hh} {t} (n = {c['attrition']['completed']})", fontsize=7.5)
            ax.set_xticks([0, 2, 5, 10])
            ax.tick_params(labelsize=6.8)
            if row == 1:
                ax.set_xlabel("one-way cost (bp)", fontsize=7)
            if col == 0:
                ax.set_ylabel("net RMSE (points)", fontsize=7)
    h, lab = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.5)
    return save(fig, "fig_rmse_cost", out)


def fig_survivorship(V: Values, out: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    names = ["small", "middle", "large"]
    x = list(range(len(HORIZONS)))
    for k, ax in enumerate(axes):
        for tag, color, mk, lab in (("dev", DEV, "D", "Rahul development"), ("ho", HOLD, "o", "Holdout")):
            rates = []
            for hh in HORIZONS:
                comp = sum(V.v[f"{tag}.atm"][(hh, t)]["survivorship"]["terciles"][k]["completed"] for t in TYPES)
                ini = sum(V.v[f"{tag}.atm"][(hh, t)]["survivorship"]["terciles"][k]["initiated"] for t in TYPES)
                rates.append(100 * comp / ini)
            ax.plot(x, rates, color=color, marker=mk, ms=4, mfc="white" if tag == "dev" else color, label=lab)
        ax.set_xticks(x, [str(h) for h in HORIZONS])
        ax.set_xlabel("Horizon H (trading days)")
        ax.set_title(f"{names[k].capitalize()}-move tercile")
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("Completed / initiated (%)")
    axes[0].legend(loc="lower left")
    fig.tight_layout(w_pad=0.8)
    return save(fig, "fig_survivorship", out)


def fig_readme(V: Values, out: Path) -> list[Path]:
    """Two-panel summary for the repository landing page (readable at ~850 px width)."""
    style(10)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    ys = list(range(len(CELLS)))[::-1]
    labels = [f"H{h} {t}" for h, t in CELLS]
    # (a) absolute reduction in gross SD, hourly vs static (positive = reduction): the saved interval
    # [lo, hi] of D = SD(60) - SD(static) becomes [-hi, -lo] for the reduction -D
    ax = axes[0]
    fc = V.v["ho.fam_cells"]["sd_gross:60min-static"]
    dc = {(c["horizon"], c["option_type"]): c for c in V.v["dev.mult.sd_gross:60min-static.cells"]
          if c["source"] == "rahul" and c["moneyness"] == "ATM"}
    xmax = 0.0
    for y, key in zip(ys, CELLS):
        c, d = fc[key], dc[key]
        ax.plot([-c["ci95"][1], -c["ci95"][0]], [y + 0.15] * 2, color=HOLD, lw=2)
        ax.plot(-c["diff"], y + 0.15, "o", color=HOLD, ms=6)
        ax.plot([-d["ci95"][1], -d["ci95"][0]], [y - 0.2] * 2, color=DEV, lw=1.2)
        ax.plot(-d["diff"], y - 0.2, "D", mfc="white", mec=DEV, ms=4.5)
        xmax = max(xmax, -c["ci95"][0], -d["ci95"][0])
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, 1.08 * xmax)
    ax.set_xlabel("Reduction in gross SD, static \u2212 hourly (index points)")
    ax.set_title("A. Hourly vs static rebalancing", loc="left", fontsize=10.5)
    ax.grid(axis="y", visible=False)
    # (b) 15 vs 30 net RMSE differences at 5 and 10 bp
    ax = axes[1]
    for name, off, color, lab in (("rmse_net_5bp:15min-30min", 0.15, "#56B4E9", "5 bp"),
                                  ("rmse_net_10bp:15min-30min", -0.2, "#D55E00", "10 bp")):
        fcells = V.v["ho.fam_cells"][name]
        for y, key in zip(ys, CELLS):
            c = fcells[key]
            ax.plot(c["ci95"], [y + off] * 2, color=color, lw=2)
            ax.plot(c["diff"], y + off, "o", color=color, ms=6, label=lab if key == CELLS[0] else None)
    ax.axvline(0, color="#444444", lw=0.9)
    xmax = max(c["ci95"][1] for n in ("rmse_net_5bp:15min-30min", "rmse_net_10bp:15min-30min")
               for c in V.v["ho.fam_cells"][n].values())
    xmin = min(c["ci95"][0] for n in ("rmse_net_5bp:15min-30min", "rmse_net_10bp:15min-30min")
               for c in V.v["ho.fam_cells"][n].values())
    ax.set_xlim(min(0, xmin) - 0.5, 1.06 * xmax)
    ax.set_yticks(ys, labels)
    ax.set_xlabel("Net RMSE: 15 min $-$ 30 min (index points)")
    ax.set_title("B. Cost penalty of 15-minute rebalancing", loc="left", fontsize=10.5)
    ax.legend(title="one-way hedge cost", loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], color=HOLD, marker="o", lw=2, label="Holdout"),
                            Line2D([], [], color=DEV, marker="D", mfc="white", lw=1.2, label="Development")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout(w_pad=2.0)
    paths = save(fig, "fig_readme_summary", out, dpi=200)
    style()
    return paths


def fig_crr(V: Values, out: Path) -> list[Path]:
    p = V.raw["pricing"]["binomial"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    d = next(x for x in p["dense_sweep"] if x["moneyness"] == 1.0)
    steps, err = d["steps"], d["error"]
    ev = [(n, e) for n, e in zip(steps, err) if n % 2 == 0]
    od = [(n, e) for n, e in zip(steps, err) if n % 2 == 1]
    axes[0].plot(*zip(*ev), "o", ms=1.6, color="#0072B2", label="even N")
    axes[0].plot(*zip(*od), "s", ms=1.6, color="#D55E00", label="odd N")
    axes[0].axhline(0, color="#444444", lw=0.7)
    axes[0].set_xlabel("Steps N")
    axes[0].set_ylabel("CRR \u2212 BSM (index points)")
    axes[0].set_title("ATM 30-day call (\u03c3 = 15%)")
    axes[0].legend(loc="upper right")
    bs = p["by_steps"]
    n = [row["steps"] for row in p["grid"]]
    n = sorted({10, 25, 50, 100, 200, 500, 1000, 2000} & {int(k) for k in bs})
    for key, lab, col, mk in (("max_abs_err", "max |error|", "#0072B2", "o"), ("rmse", "RMSE", "#009E73", "^"),
                              ("median_abs_err", "median |error|", "#D55E00", "s")):
        axes[1].loglog(n, [bs[str(k)][key] for k in n], marker=mk, ms=3, color=col, label=lab)
    axes[1].loglog(n, [bs[str(n[0])]["max_abs_err"] * 2.5 * n[0] / k for k in n], color="#999999", lw=0.8,
                   label="slope \u22121 (reference)")
    axes[1].axhline(0.05, color="#999999", ls=":", lw=0.8)
    axes[1].text(n[0], 0.058, "one tick (0.05)", fontsize=6.5, color="#666666")
    axes[1].set_xlabel("Steps N")
    axes[1].set_ylabel("|CRR \u2212 BSM| (index points)")
    axes[1].set_title("30 subset contracts")
    axes[1].legend(loc="upper right", fontsize=6.5)
    fig.tight_layout(w_pad=1.5)
    return save(fig, "fig_crr", out)


def fig_vr(V: Values, out: Path) -> list[Path]:
    vr = V.raw["pricing"]["monte_carlo"]["variance_reduction_n100k"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    dcol = {7: "#56B4E9", 30: "#0072B2", 90: "#003f6b"}
    for ax, typ in zip(axes, ("call", "put")):
        for days in (7, 30, 90):
            rows = sorted((r for r in vr if r["type"] == typ and r["days"] == days), key=lambda r: r["moneyness"])
            m = [r["moneyness"] for r in rows]
            ax.semilogy(m, [r["vrf_control_variate"] for r in rows], "-o", ms=3, color=dcol[days],
                        label=f"control variate, {days} d")
            ax.semilogy(m, [r["vrf_antithetic"] for r in rows], "--^", ms=3, lw=0.9, color=dcol[days],
                        alpha=0.75, label=f"antithetic, {days} d")
        ax.axhline(1, color="#444444", lw=0.7)
        ax.set_xlabel("Moneyness K/S")
        ax.set_title(f"{typ.capitalize()}s")
    axes[0].set_ylabel("Variance-reduction factor\n(log scale)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=6.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.0)
    return save(fig, "fig_vr", out)


def _bucket_series(a: dict, src: str, field: str, lo=4.5, hi=9.5, end="2026-04-01"):
    best = {}
    for r in a[src]["daily_metrics"]:
        val, T, d = r.get(field), r["T_days"], r["trade_date"]
        if val is None or not (lo <= T < hi) or d >= end:
            continue
        if d not in best or T < best[d][0]:
            best[d] = (T, val)
    import numpy as np
    days = sorted(best)
    return np.array([np.datetime64(d) for d in days]), np.array([best[d][1] for d in days]) * 100


def fig_skew(V: Values, out: Path) -> list[Path]:
    a = V.raw["iv"]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.9), sharex=True)
    col = {"senthil": "#0072B2", "rahul": "#D55E00"}
    lab = {"senthil": "Senthil (2024)", "rahul": "Rahul (2025\u201326)"}
    for s_ in ("senthil", "rahul"):
        for ax, field in ((axes[0], "atm"), (axes[1], "rr25")):
            d, v = _bucket_series(a, s_, field)
            ax.plot(d, v, color=col[s_], lw=0.8, marker="o", ms=1.4, label=lab[s_])
    axes[0].set_ylabel("ATM implied\nvolatility (%)")
    axes[1].set_ylabel("25-delta risk\nreversal (vol pts)")
    axes[1].axhline(0, color="#444444", lw=0.7)
    axes[0].legend(loc="upper right")
    fig.tight_layout(h_pad=0.6)
    return save(fig, "fig_skew", out)


ALL = (fig_crr, fig_vr, fig_skew, fig_pipeline, fig_timeline, fig_sd_frequency, fig_effects_sd, fig_effects_rmse, fig_rmse_cost,
       fig_survivorship, fig_readme)


def generate(V: Values, out: Path = OUT) -> list[Path]:
    style()
    paths: list[Path] = []
    for fn in ALL:
        paths += fn(V, out)
    return paths
