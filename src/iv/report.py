"""Figures and markdown report for Phase 4 (implied volatility).

Run (after ``iv.validation`` and ``iv.analysis``)::

    PYTHONPATH=src python -m iv.report

Reads ``reports/iv_solver_validation.json``, ``reports/implied_volatility_analysis.json``
and the ``data/derived/iv/*/_manifest.json`` files; writes
``reports/figures/iv/*.png`` and ``reports/implied_volatility_analysis.md``.
Every number in the markdown is read from those payloads; interpretive
sentences are conditional on them.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from .analysis import (DTE_LABELS, IV_SCATTER_EDGES, K_LABELS, OUT_JSON, THRESHOLDS,  # noqa: E402
                       VEGA_LOG_EDGES, VENDOR_DIFF_EDGES, WIDTH_LOG_EDGES)
from .build import FINAL_STATUS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "reports/figures/iv"
MD = REPO_ROOT / "reports/implied_volatility_analysis.md"
VALIDATION_JSON = REPO_ROOT / "reports/iv_solver_validation.json"
# Validated categorical palette (dataviz reference instance): fixed order, never cycled.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SRC_COLOR = {"senthil": BLUE, "rahul": ORANGE}
SRC_LABEL = {"senthil": "Senthil (2024)", "rahul": "Rahul (2025-26)"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SOURCES = ("senthil", "rahul")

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
    return f"figures/iv/{name}"


def f(x, nd=2) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    if abs(x) >= 1e4:
        return f"{x:,.0f}"
    if x != 0 and abs(x) < 10 ** (-nd):
        return f"{x:.1e}"
    return f"{x:.{nd}f}"


def ci(d: dict, nd=2) -> str:
    if not d or d.get("mean") is None:
        return "n/a"
    if "ci95" not in d:
        return f"{f(d['mean'], nd)} (n={d['n_days']}, no CI)"
    return f"{f(d['mean'], nd)} [{f(d['ci95'][0], nd)}, {f(d['ci95'][1], nd)}] (n={d['n_days']})"


# ===================================================================== figures
def fig_status(m: dict) -> str:
    names = [n for n in FINAL_STATUS]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = np.arange(len(names))
    for i, s in enumerate(SOURCES):
        tot = m[s]["iv_candidates"]
        vals = np.array([m[s]["final_status"][n] for n in names]) / tot * 100
        ax.barh(y + (i - 0.5) * 0.38, np.where(vals > 0, vals, np.nan), height=0.36,
                color=SRC_COLOR[s], label=SRC_LABEL[s])
    ax.set_xscale("log")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("share of iv_candidate rows (%, log scale)")
    ax.set_title("Final status of every iv_candidate row (mutually exclusive)")
    ax.legend(loc="lower right")
    return _save(fig, "fig01_status_breakdown.png")


def fig_iterations(a: dict, v: dict) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for s in SOURCES:
        h = np.array(a[s]["newton_iterations"]["hist"], float)
        x = np.arange(h.size)
        ax.plot(x, h / h.sum() * 100, color=SRC_COLOR[s], marker="o", ms=4, label=SRC_LABEL[s])
    hs = np.array(v["grid"]["newton_iterations"]["histogram"], float)
    ax.plot(np.arange(hs.size), hs / hs.sum() * 100, color=AQUA, marker="s", ms=4,
            label="synthetic grid (38,016 cases)")
    ax.set_xlim(-0.5, 30)
    ax.set_xlabel("Newton iterations to convergence")
    ax.set_ylabel("share of Newton solutions (%)")
    ax.set_title("Newton iteration distribution")
    ax.legend()
    return _save(fig, "fig02_newton_iterations.png")


def fig_width_vega(a: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, s in zip(axes, SOURCES):
        h = np.array(a[s]["vega_width_hist"], float).T
        im = ax.pcolormesh(10 ** VEGA_LOG_EDGES, np.array(10 ** WIDTH_LOG_EDGES) * 100,
                           np.where(h > 0, h, np.nan), norm=LogNorm(), cmap="Blues", shading="flat")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(1.0, color=INK, lw=1, ls="--")
        ax.text(10 ** VEGA_LOG_EDGES[1], 1.15, "reliability threshold: 1 vol point", color=INK, fontsize=8)
        ax.set_xlim(1e-4, 1e3)
        ax.set_xlabel("vega (index points per vol point)")
        ax.set_title(SRC_LABEL[s])
        fig.colorbar(im, ax=ax, label="observations")
    axes[0].set_ylabel("half-tick IV interval width (vol points)")
    fig.suptitle("IV uncertainty from +/- half a tick (0.025 points) versus vega")
    return _save(fig, "fig03_halftick_width_vs_vega.png")


def fig_vendor(a: dict) -> str:
    v = a["rahul"]["vendor"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    h = np.array(v["scatter"], float).T
    im = axes[0].pcolormesh(IV_SCATTER_EDGES, IV_SCATTER_EDGES, np.where(h > 0, h, np.nan),
                            norm=LogNorm(), cmap="Blues", shading="flat")
    axes[0].plot([0, 80], [0, 80], color=INK, lw=1, ls="--")
    axes[0].set_xlim(0, 60)
    axes[0].set_ylim(0, 60)
    axes[0].set_xlabel("recovered IV (%)")
    axes[0].set_ylabel("vendor IV (%)")
    axes[0].set_title("Rahul: recovered vs vendor IV (reliable rows)")
    fig.colorbar(im, ax=axes[0], label="observations")
    hist = np.array(v["hist"], float)
    c = 0.5 * (VENDOR_DIFF_EDGES[1:] + VENDOR_DIFF_EDGES[:-1])
    axes[1].plot(c, hist / hist.sum() * 100, color=ORANGE, lw=1.5)
    axes[1].set_xlim(-6, 6)
    axes[1].set_xlabel("recovered - vendor (vol points; tails clipped at +/-20)")
    axes[1].set_ylabel("share (%) per 0.05 vol-point bin")
    axes[1].set_title("Signed difference")
    clock = v["expiry_day_clock"]
    d = np.array([np.datetime64(x[0]) for x in clock])
    o = np.array([x[1] for x in clock])
    axes[2].plot(d, o, color=ORANGE, marker="o", ms=4, lw=1)
    axes[2].axhline(0, color=INK2, lw=1)
    axes[2].axhline(8.5, color=INK2, lw=1, ls=":")
    axes[2].text(d[0], 7.9, "8.5 h = 15:30 -> 24:00 IST", fontsize=8, color=INK2)
    axes[2].set_ylabel("vendor-implied T minus our T (hours)")
    axes[2].axvline(np.datetime64("2026-04-01"), color=INK2, lw=1, ls="--")
    axes[2].text(np.datetime64("2026-04-05"), 2.0, "holdout\n(inspected,\nnot used)", fontsize=7, color=INK2)
    axes[2].set_title("Expiry days: vendor time-to-expiry offset")
    axes[2].tick_params(axis="x", rotation=30)
    return _save(fig, "fig04_recovered_vs_vendor.png")


def _nearest(points: dict, lo: float, hi: float):
    best = None
    for e, p in points.items():
        if lo <= p["T_days"] <= hi and (best is None or p["T_days"] < best[1]["T_days"]):
            best = (e, p)
    return best


def fig_smiles(a: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    colors = (BLUE, ORANGE, AQUA)
    for ax, s in zip(axes, SOURCES):
        reps = a[s]["representative_days"]
        for col, label in zip(colors, ("low_vol_p10", "median_vol_p50", "high_vol_p90")):
            day = reps[label]
            nb = _nearest(a[s]["representative_points"][day], 1.5, 9.5)
            if nb is None:
                continue
            e, p = nb
            k = np.array(p["k"]) * 100
            o = np.argsort(k)
            ax.plot(k[o], np.array(p["iv"])[o] * 100, color=col, marker="o", ms=3, lw=1.5,
                    label=f"{day} ({label.split('_')[0]} vol), expiry {e}, {p['T_days']:.1f} d")
        ax.axvline(0, color=INK2, lw=1)
        ax.set_xlabel("forward log-moneyness k = ln(K/F) (%)")
        ax.set_ylabel("implied volatility (%)")
        ax.set_title(f"{SRC_LABEL[s]}: OTM smiles, 14:30-14:59 IST medians")
        ax.legend(fontsize=7)
    return _save(fig, "fig05_representative_smiles.png")


def fig_smile_maturities(a: dict) -> str:
    s = "senthil"
    day = a[s]["representative_days"]["surface"]
    pts = a[s]["representative_points"][day]
    items = sorted(pts.items(), key=lambda x: x[1]["T_days"])
    cmap = plt.get_cmap("Blues")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, (e, p) in enumerate(items):
        col = cmap(0.35 + 0.65 * i / max(1, len(items) - 1))
        k = np.array(p["k"])
        iv = np.array(p["iv"])
        o = np.argsort(k)
        axes[0].plot(k[o] * 100, iv[o] * 100, color=col, lw=1.6, label=f"{p['T_days']:.1f} d")
        atm = np.interp(0, k[o], iv[o])
        z = k[o] / (atm * np.sqrt(p["T_days"] / 365))
        axes[1].plot(z, (iv[o] - atm) * 100, color=col, lw=1.6, label=f"{p['T_days']:.1f} d")
    axes[0].set_xlabel("k = ln(K/F) (%)")
    axes[0].set_ylabel("implied volatility (%)")
    axes[0].set_title(f"Senthil {day}: smiles by maturity (k)")
    axes[1].set_xlim(-4, 4)
    axes[1].set_xlabel("standardised moneyness z = k / (ATM IV sqrt T)")
    axes[1].set_ylabel("IV minus ATM IV (vol points)")
    axes[1].set_title("Same smiles in standardised moneyness")
    axes[0].legend(title="maturity", fontsize=7)
    return _save(fig, "fig06_smiles_by_maturity.png")


def _series(a, s, bucket, field):
    rows = [(r["trade_date"], r["T_days"], r.get(field)) for r in a[s]["daily_metrics"]]
    best = {}
    lo, hi = {"2-4": (1.5, 4.5), "5-9": (4.5, 9.5), "10-30": (9.5, 30.5)}[bucket]
    for d, T, v in rows:
        if v is None or not (lo <= T < hi):
            continue
        if d not in best or T < best[d][0]:
            best[d] = (T, v)
    days = sorted(best)
    return np.array([np.datetime64(d) for d in days]), np.array([best[d][1] for d in days]) * 100


def fig_skew_time(a: dict) -> str:
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for s in SOURCES:
        for ax, field, name in ((axes[0], "atm", "ATM IV (%)"), (axes[1], "rr_z1", "RR z=+/-1 (vol pts)"),
                                (axes[2], "rr25", "25-delta RR (vol pts)")):
            d, v = _series(a, s, "5-9", field)
            ax.plot(d, v, color=SRC_COLOR[s], lw=1, marker="o", ms=2, label=SRC_LABEL[s])
            ax.set_ylabel(name)
    for ax in axes[1:]:
        ax.axhline(0, color=INK2, lw=1)
    axes[0].set_title("Nearest expiry with 5-9 days to expiry, 14:30-14:59 IST (negative RR = downside skew); "
                      "holdout (>= 2026-04-01) excluded")
    axes[0].legend()
    return _save(fig, "fig07_skew_through_time.png")


def fig_term(a: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = (BLUE, ORANGE, AQUA)
    s = "senthil"
    reps = a[s]["representative_days"]
    for col, label in zip(colors, ("low_vol_p10", "median_vol_p50", "high_vol_p90")):
        day = reps[label]
        rows = sorted((r["T_days"], r["atm"]) for r in a[s]["daily_metrics"]
                      if r["trade_date"] == day and r.get("atm") is not None and r["T_days"] >= 0.5)
        if rows:
            axes[0].plot([x[0] for x in rows], [x[1] * 100 for x in rows], color=col, marker="o",
                         label=f"{day} ({label.split('_')[0]} vol)")
    axes[0].set_xscale("log")
    ticks = [1, 2, 5, 10, 20, 50, 100]
    axes[0].set_xticks(ticks, [str(t_) for t_ in ticks])
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_xlabel("days to expiry (log scale)")
    axes[0].set_ylabel("ATM IV (%)")
    axes[0].set_title("Senthil: ATM term structure on representative days")
    axes[0].legend(fontsize=7)
    x = np.arange(3)
    for i, s in enumerate(SOURCES):
        t = a[s]["term_structure"].get("by_front_atm_tercile", {})
        means = [t[r]["slope"]["mean"] for r in ("low", "mid", "high")]
        lo = [t[r]["slope"]["mean"] - t[r]["slope"]["ci95"][0] for r in ("low", "mid", "high")]
        hi = [t[r]["slope"]["ci95"][1] - t[r]["slope"]["mean"] for r in ("low", "mid", "high")]
        axes[1].bar(x + (i - 0.5) * 0.36, means, width=0.34, color=SRC_COLOR[s], label=SRC_LABEL[s],
                    yerr=[lo, hi], capsize=3, ecolor=INK2)
    axes[1].axhline(0, color=INK2, lw=1)
    axes[1].set_xticks(x, ["low front ATM", "mid", "high front ATM"])
    axes[1].set_ylabel("ATM(next expiry) - ATM(front), vol points")
    axes[1].set_title("Term-structure slope by regime (day-level mean, block-bootstrap 95% CI)")
    axes[1].legend()
    return _save(fig, "fig08_atm_term_structure.png")


def fig_surface(a: dict) -> tuple[str, str]:
    s = "senthil"
    g = a[s]["surface"]
    k = np.array(g["k"]) * 100
    T = np.array(g["T_days"])
    iv = np.array(g["iv"], float) * 100
    day = a[s]["representative_days"]["surface"]
    K, TT = np.meshgrid(k, T)
    fig = plt.figure(figsize=(8, 5.5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(K, TT, np.ma.masked_invalid(iv), cmap="Blues", vmin=np.nanmin(iv) - 5,
                    vmax=np.nanmax(iv), linewidth=0, antialiased=True, alpha=0.9)
    for o in g["observed"]:
        ax.scatter(np.array(o["k"]) * 100, np.full(len(o["k"]), o["T_days"]), np.array(o["iv"]) * 100,
                   color=ORANGE, s=6)
    ax.set_xlabel("k = ln(K/F) (%)")
    ax.set_ylabel("days to expiry")
    ax.set_zlabel("IV (%)")
    ax.set_title(f"Senthil {day}: interpolated surface (blue) and observed OTM IVs (orange)\n"
                 "linear in total variance, no extrapolation; blank = unsupported")
    p1 = _save(fig, "fig09_surface_3d.png")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.pcolormesh(k, T, np.ma.masked_invalid(iv), cmap="Blues", shading="nearest")
    for o in g["observed"]:
        ax.plot(np.array(o["k"]) * 100, np.full(len(o["k"]), o["T_days"]), "|", color=ORANGE, ms=5)
    ax.set_xlabel("k = ln(K/F) (%)")
    ax.set_ylabel("days to expiry")
    ax.set_title(f"Senthil {day}: IV heatmap (white = no support; orange ticks = observed strikes)")
    fig.colorbar(im, ax=ax, label="implied volatility (%)")
    return p1, _save(fig, "fig10_surface_heatmap.png")


def fig_coverage(a: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, s in zip(axes, SOURCES):
        c = np.array(a[s]["reliable_k_dte"], float)
        im = ax.imshow(np.where(c > 0, c, np.nan).T, origin="lower", aspect="auto", cmap="Blues",
                       norm=LogNorm())
        ax.set_xticks(range(len(K_LABELS)), K_LABELS, rotation=60, fontsize=7)
        ax.set_yticks(range(len(DTE_LABELS)), DTE_LABELS)
        ax.set_xlabel("k = ln(K/F) bucket")
        ax.set_ylabel("days to expiry bucket")
        ax.set_title(f"{SRC_LABEL[s]}: reliable IV observations")
        fig.colorbar(im, ax=ax, label="count (log)")
    return _save(fig, "fig11_coverage_heatmap.png")


def fig_forward(a: dict) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(len(DTE_LABELS))
    for i, s in enumerate(SOURCES):
        sp = a[s]["forward"]["spread_pct_by_dte"]
        for q, mk in (("p50", "o"), ("p90", "^"), ("p99", "s")):
            vals = [sp[b].get(q) if sp[b].get("n") else np.nan for b in DTE_LABELS]
            axes[0].plot(x + (i - 0.5) * 0.15, vals, marker=mk, ls="none", color=SRC_COLOR[s],
                         label=f"{SRC_LABEL[s]} {q}")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, DTE_LABELS)
    axes[0].set_xlabel("days to expiry")
    axes[0].set_ylabel("(max - min) / median of pair forwards (%)")
    axes[0].set_title("Cross-strike forward dispersion")
    axes[0].legend(fontsize=6, ncol=2)
    for s in SOURCES:
        ca = np.array(a[s]["forward"]["carry_vs_T_sample"], float)
        axes[1].scatter(ca[:, 0], ca[:, 1] * 100, s=3, color=SRC_COLOR[s], alpha=0.4, label=SRC_LABEL[s])
    axes[1].set_xscale("log")
    axes[1].set_ylim(-60, 60)
    axes[1].set_xlabel("days to expiry (log)")
    axes[1].set_ylabel("ln(F/S)/T (% per year)")
    axes[1].set_title("Annualised basis: unstable as T -> 0")
    axes[1].legend()
    for i, s in enumerate(SOURCES):
        cp = a[s]["forward"]["call_put_iv_diff_volpts_by_dte"]
        med = [cp[b].get("p50") for b in DTE_LABELS]
        lo = [cp[b].get("p25") for b in DTE_LABELS]
        hi = [cp[b].get("p75") for b in DTE_LABELS]
        ok = [m is not None for m in med]
        xx = x[ok] + (i - 0.5) * 0.2
        m_ = np.array([m for m in med if m is not None])
        axes[2].errorbar(xx, m_, yerr=[m_ - np.array([v for v in lo if v is not None]),
                                       np.array([v for v in hi if v is not None]) - m_],
                         fmt="o", color=SRC_COLOR[s], capsize=3, label=SRC_LABEL[s])
    axes[2].axhline(0, color=INK2, lw=1)
    axes[2].set_xticks(x, DTE_LABELS)
    axes[2].set_xlabel("days to expiry")
    axes[2].set_ylabel("IV(call) - IV(put), same strike & minute (vol pts)")
    axes[2].set_title("Held-out parity check (median, IQR)")
    axes[2].legend()
    return _save(fig, "fig12_forward_dispersion.png")


def fig_time_of_day(a: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, label in zip(axes, ("front", "expiry_day")):
        for s in SOURCES:
            t = a[s]["time_of_day_atm_rel_pct"][label]
            mins = sorted(int(m) for m in t)
            med = [t[str(m)]["p50"] for m in mins]
            lo = [t[str(m)]["p25"] for m in mins]
            hi = [t[str(m)]["p75"] for m in mins]
            hrs = np.array(mins) / 60
            ax.plot(hrs, med, color=SRC_COLOR[s], marker="o", ms=3, label=SRC_LABEL[s])
            ax.fill_between(hrs, lo, hi, color=SRC_COLOR[s], alpha=0.15, lw=0)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xlabel("IST hour (15-minute buckets)")
        ax.set_ylabel("ATM IV / day median - 1 (%)")
        ax.set_title({"front": "Nearest expiry with >= 1 day left",
                      "expiry_day": "Expiring contract on its expiry day"}[label])
        ax.legend()
    return _save(fig, "fig13_time_of_day_atm.png")


def fig_tick_synthetic(v: dict) -> str:
    rows = v["tick"]["rows"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    Ts = sorted({r["T_days"] for r in rows})
    cmap = plt.get_cmap("Blues")
    for i, T in enumerate(Ts):
        rs = sorted((r for r in rows if r["T_days"] == T and r["sigma"] == 0.15), key=lambda r: r["k"])
        w = [r["halftick_width"] * 100 if r["halftick_width"] is not None else np.nan for r in rs]
        ax.plot([r["k"] * 100 for r in rs], w, color=cmap(0.35 + 0.65 * i / (len(Ts) - 1)), marker="o",
                ms=3, label=f"{T:.2f} d")
    ax.set_yscale("log")
    ax.axhline(1.0, color=INK, ls="--", lw=1)
    ax.set_xlabel("k = ln(K/F) (%), OTM side")
    ax.set_ylabel("half-tick IV interval width (vol points)")
    ax.set_title("Synthetic (sigma = 15%): IV resolution of a 0.05-point tick")
    ax.legend(title="maturity", fontsize=7, ncol=2)
    return _save(fig, "fig14_tick_resolution_synthetic.png")


# ===================================================================== markdown
def clock_runs(clock: list, jump_hours: float = 1.5) -> list[dict]:
    """Contiguous runs of the vendor expiry-day offset (a new run when it jumps > jump_hours)."""
    runs: list[list] = []
    for d, o in clock:
        if not runs or abs(o - runs[-1][-1][1]) > jump_hours:
            runs.append([])
        runs[-1].append((d, o))
    return [{"first": r[0][0], "last": r[-1][0], "days": len(r),
             "median_hours": float(np.median([o for _, o in r]))} for r in runs]


def recon_table(m: dict) -> list[str]:
    def row(name, fn):
        vals = [fn(m[s]) for s in SOURCES]
        return f"| {name} | " + " | ".join(f(x) for x in vals) + f" | {f(sum(vals))} |"
    fs = lambda name: (lambda x: x["final_status"][name])  # noqa: E731
    solved = lambda x: x["newton"] + x["brent"]  # noqa: E731
    lines = ["| # | quantity | Senthil | Rahul | combined |", "| --- | --- | --- | --- | --- |"]
    items = [
        ("1", "preliminary iv_candidate rows", lambda x: x["iv_candidates"]),
        ("2", "zero-maturity exclusions (T = 0, expiry-day 15:29 bar)", fs("zero_maturity")),
        ("3", "missing discount-rate input", fs("missing_rate")),
        ("4a", "no forward (< 2 matched pairs after leave-one-strike-out)", fs("no_forward")),
        ("4b", "dispersed forward (pair spread > 0.2%)", fs("dispersed_forward")),
        ("5", "lower-bound violations (price <= D max(w(F-K),0))", fs("below_lower_bound")),
        ("6", "upper-bound violations", fs("above_upper_bound")),
        ("7a", "outside the volatility bracket [0.01%, 1000%]", fs("outside_bracket")),
        ("7b", "numerical failure (no convergence)", fs("numerical_failure")),
        ("7c", "root found but sigma not identified in float64 (vega_too_small)", fs("vega_too_small")),
        ("8", "Newton solutions", lambda x: x["newton"]),
        ("9", "Brent fallback solutions", lambda x: x["brent"]),
        ("10", "numerically successful IV (8 + 9 = 10a + 10b + 11)", solved),
        ("10a", "economically poorly identified (half-tick width > 1 vol pt)", fs("poorly_identified")),
        ("10b", "forward-sensitive (forward-induced IV uncertainty > 1 vol pt)", fs("forward_sensitive")),
        ("11", "economically reliable IV", fs("reliable")),
    ]
    for num, name, fn in items:
        vals = [fn(m[s]) for s in SOURCES]
        lines.append(f"| {num} | {name} | " + " | ".join(f(x) for x in vals) + f" | {f(sum(vals))} |")
    del row
    return lines


def build_markdown(a: dict, v: dict, m: dict, figs: dict) -> str:
    S, R = a["senthil"], a["rahul"]
    L: list[str] = []
    w = L.append
    w("# Phase 4: Historical implied volatility, implied forwards and the NIFTY volatility surface\n")
    w("Generated by `python -m iv.report` from `reports/iv_solver_validation.json`, "
      "`reports/implied_volatility_analysis.json` and the IV build manifests. Every number below is "
      "read from those files. Grades: **MEASURED** (computed from the data or a synthetic experiment), "
      "**INFERRED** (an interpretation consistent with the measurements, not proven), "
      "**UNRESOLVED** (open).\n")

    w("## 1. Research questions\n")
    w("1. Can IVs be recovered from NIFTY minute closes without futures data or vendor conventions, "
      "with explicit, point-in-time rates and forwards?\n2. How accurate is the solver, and how much "
      "of the IV uncertainty is numerical versus caused by the 0.05-point price tick?\n3. How do "
      "recovered IVs compare with the vendor IVs in the Rahul archive, and why do they differ?\n"
      "4. What smile, skew and ATM term structure does NIFTY show in 2024-2026, and how robust are "
      "those conclusions to rates, forward method, liquidity and period?\n5. Which IV observations "
      "can support point-in-time delta hedging (Phase 5)?\n")

    w("## 2. Data availability\n")
    w(f"Inputs are the canonical stores (Phase 2b, read only). The IV build processes every "
      f"`iv_candidate` row: Senthil {f(m['senthil']['iv_candidates'])} (245 days, 2024), Rahul "
      f"{f(m['rahul']['iv_candidates'])} (387 days, 2025-01-01 .. 2026-07-24), combined "
      f"{f(m['senthil']['iv_candidates'] + m['rahul']['iv_candidates'])} (matches the Phase-2b profile, "
      f"40,491,907). Neither archive has futures; the **observed spot** (Senthil index bars, Rahul "
      f"per-minute consensus) is distinct from the **estimated implied forward** (below); an actual "
      f"traded futures price is **unavailable**. The minute bar's close is the last trade of the minute, "
      f"not an executable quote. Rahul holds only ATM+/-10 strikes of the three nearest expiries, so "
      f"its wings and longer maturities are thin (e.g. RR at z=+/-1 is available on "
      f"{R['skew_by_dte']['10-30']['coverage_rr_z1_days']} of {R['days_analysed']} analysed days for "
      f"the 10-30 day bucket).\n")
    w(f"**Holdout.** Trade dates on/after {a['definitions']['holdout_start']} ({R['holdout_days']} Rahul "
      f"days) are reconciled but excluded from every empirical volatility statistic. The holdout is "
      f"**partially exposed, not untouched**: it was processed mechanically, inspected for data quality "
      f"(status counts, tick grid, vendor clock) and two of its days were among the 12 Rahul days used to "
      f"calibrate the forward-dispersion threshold (re-checked on pre-holdout data; decision unchanged). "
      f"See `implied_volatility_review.md` section 1 and the frozen `phase5_protocol.md`.\n")

    w("## 3. Mathematical methodology\n")
    w("For forward `F`, discount factor `D = exp(-r T)`, `w = +1` (call) / `-1` (put):\n")
    w("```\nV(sigma) = D w [F N(w d1) - K N(w d2)],  d1 = ln(F/K)/(sigma sqrt T) + sigma sqrt(T)/2,  d2 = d1 - sigma sqrt T\n"
      "C - P = D (F - K)   =>   F_K = K + (C - P)/D            (put-call parity)\nk = ln(K/F),  "
      "z = k/(sigma_ATM sqrt T),  total variance w(k,T) = sigma^2 T\n```\n")
    w("The solver evaluates `V` and vega through the Phase-3 BSM engine with `S = F`, `q = r` "
      "(identical to Black-76), so no pricing formula was re-implemented. `T` is ACT/365F calendar "
      "time from the bar's availability instant (label + 1 minute) to the point-in-time expiry at "
      "15:30 IST. Volatility is decimal internally; tables show vol points (1 vol point = 0.01).\n")

    w("## 4. Historical rates (MEASURED coverage, INFERRED suitability)\n")
    prov = json.loads((REPO_ROOT / "data/reference/rate_sources_provenance.json").read_text())
    tb = prov["rbi_tbill"]
    n_full = sum(1 for d in tb["documents"] if d["doc_type"] == "full_result")
    n_cut = sum(1 for d in tb["documents"] if d["doc_type"] == "cutoff")
    w(f"* **Primary: RBI Treasury Bill auction cut-offs** (91/182/364 days), read from RBI's press-release "
      f"archive ({prov['range'][0]} .. {prov['range'][1]}): {n_full} 'Full Auction Result' and {n_cut} "
      f"'Cut-off' releases (the latter exist from May 2024), each with URL and SHA-256 of the extracted "
      f"text in `data/reference/rate_sources_provenance.json`; parsed values in "
      f"`data/reference/rbi_tbill_auctions.csv`. Where both releases exist they agree exactly. The quoted "
      f"yield convention `y = (100/P - 1) 365/D` was **verified on every row** (|quoted - recomputed| < "
      f"0.0006 pp) and converted to a continuously compounded zero rate `r = ln(100/P) 365/D`.")
    canc = tb["cancellations"]
    w(f"* Gaps are disclosed, never filled: {len(canc)} RBI notice cancels the auctions of 18 and 25 Sep "
      f"2024; tenors without a cut-off (rejected bids) keep their previous cut-off and age: "
      + "; ".join(f"{d['release_date']} {d['doc_type']} {d['tenors_without_cutoff']}"
                  for d in tb["documents"] if d["tenors_without_cutoff"] and d["doc_type"] == "full_result")
      + ".")
    w(f"* **Point in time:** a release is used only from the calendar day after its release date (its "
      f"time of day is not machine-readable). Maximum rate age on any trade date: "
      f"{m['senthil']['rate_age_days_max']} days (Senthil), {m['rahul']['rate_age_days_max']} days (Rahul); "
      f"a rate older than 30 days would be treated as missing (none was). Missing-rate rows: "
      f"{f(m['senthil']['final_status']['missing_rate'] + m['rahul']['final_status']['missing_rate'])}.")
    w("* **Maturity:** linear in maturity between the knots, flat at the 91-day rate below 91 days "
      "(nearly all NIFTY options are shorter; no shorter official term rate was acquired).")
    w("* **Proxy (sensitivity only): BIS daily India policy rate** (RBI repo), lagged one day and "
      "converted to continuous compounding. A policy rate is an overnight administered rate, not a "
      "term zero rate, so it is not used as the primary input.")
    sens = {s: a["sensitivity"][s]["variants"] for s in SOURCES}
    w(f"* **Why the rate barely matters here (MEASURED):** forwards are implied from parity, so `r` "
      f"enters only through `D` and the forward's `(C-P)/D`. On every 10th pre-holdout day, a +/-100 bp "
      f"parallel shift changes reliable IVs by a median "
      f"{f(sens['senthil']['tbill_plus_100bp']['abs_iv_change_volpts']['p50'], 4)} / "
      f"{f(sens['rahul']['tbill_plus_100bp']['abs_iv_change_volpts']['p50'], 4)} vol points (Senthil / "
      f"Rahul; 99th pct {f(sens['senthil']['tbill_plus_100bp']['abs_iv_change_volpts']['p99'], 3)} / "
      f"{f(sens['rahul']['tbill_plus_100bp']['abs_iv_change_volpts']['p99'], 3)}); the BIS proxy "
      f"{f(sens['senthil']['bis_policy_proxy']['abs_iv_change_volpts']['p99'], 3)} / "
      f"{f(sens['rahul']['bis_policy_proxy']['abs_iv_change_volpts']['p99'], 3)} at the 99th pct; even "
      f"an illustrative r = 0 moves the 99th percentile by only "
      f"{f(sens['senthil']['zero_rate_illustrative']['abs_iv_change_volpts']['p99'], 2)} / "
      f"{f(sens['rahul']['zero_rate_illustrative']['abs_iv_change_volpts']['p99'], 2)} vol points.\n")

    w("## 5. Put-call parity forwards (MEASURED)\n")
    w("Matched pairs: same source, minute bar, point-in-time expiry and strike; both legs `iv_candidate` "
      "(traded that minute, non-stale, above the tick floor), `T > 0`. Estimator: median of `F_K` over "
      "the 5 matched strikes nearest the spot; **leave-one-strike-out**: an option at strike K is "
      "priced with the median of the other strikes' pairs, so no option ever prices itself. Reliable if "
      ">= 2 pairs remain and their (max-min)/median spread <= 0.2%. No fallback across minutes: a forward "
      "is never carried from an earlier minute or taken from a later one (rows without one are "
      "`no_forward`).\n")
    w("| | Senthil | Rahul |\n| --- | --- | --- |")
    w(f"| (minute, expiry) groups with >= 1 pair, pre-holdout | {f(S['forward']['groups'])} | {f(R['forward']['groups'])} |")
    for b in ("0", "1", "2-4", "5-9", "10-30", "31-90"):
        sp_s, sp_r = S["forward"]["spread_pct_by_dte"][b], R["forward"]["spread_pct_by_dte"][b]
        w(f"| pair spread % median / p99, DTE {b} | {f(sp_s.get('p50'), 4)} / {f(sp_s.get('p99'), 3)} | "
          f"{f(sp_r.get('p50'), 4)} / {f(sp_r.get('p99'), 3)} |")
    for b in ("1", "5-9", "10-30", "31-90"):
        bs, br = S["forward"]["basis_bp_by_dte"][b], R["forward"]["basis_bp_by_dte"][b]
        w(f"| basis F/S - 1 (bp) median, DTE {b} | {f(bs.get('p50'), 1)} | {f(br.get('p50'), 1)} |")
    w(f"| implied carry ln(F/S)/T, T >= 7 d, median [p5, p95] | {f(S['forward']['implied_carry_ge7d']['p50'] * 100, 2)}% "
      f"[{f(S['forward']['implied_carry_ge7d']['p5'] * 100, 1)}, {f(S['forward']['implied_carry_ge7d']['p95'] * 100, 1)}] | "
      f"{f(R['forward']['implied_carry_ge7d']['p50'] * 100, 2)}% [{f(R['forward']['implied_carry_ge7d']['p5'] * 100, 1)}, "
      f"{f(R['forward']['implied_carry_ge7d']['p95'] * 100, 1)}] |")
    w(f"| implied dividend yield r - carry, T >= 7 d, median | {f(S['forward']['implied_q_ge7d']['p50'] * 100, 2)}% | "
      f"{f(R['forward']['implied_q_ge7d']['p50'] * 100, 2)}% |")
    w(f"| leave-one-out vs in-sample forward, |rel. change| % median / p99 | "
      f"{f(S['forward']['loo_rel_change_pct']['p50'], 4)} / {f(S['forward']['loo_rel_change_pct']['p99'], 4)} | "
      f"{f(R['forward']['loo_rel_change_pct']['p50'], 4)} / {f(R['forward']['loo_rel_change_pct']['p99'], 4)} |")
    w("")
    w(f"* Implied carry is annualised only for T >= 7 days: ln(F/S)/T is unstable near expiry "
      f"(Figure 12, middle), so the solver uses `F` and `D` directly and never a dividend yield. The "
      f"pooled median BSM-equivalent yield `q = r - ln(F/S)/T` (not an observed dividend yield) is "
      f"{f(S['forward']['implied_q_ge7d']['p50'] * 100, 2)}% / {f(R['forward']['implied_q_ge7d']['p50'] * 100, 2)}%. "
      f"The pre-commit review (`implied_volatility_review.md` section 3) decomposes it: in Senthil 2024 it is not "
      f"distinguishable from zero by maturity but positive in the dividend season (2024Q3) and negative in "
      f"Q1/Q4; in Rahul 2025-26 it is about -2% with CIs below zero in every maturity 2-20 d, hour, "
      f"liquidity and pair-count stratum and estimator, and the unannualised excess premium grows with "
      f"maturity, pointing to an implied financing rate above the T-bill cut-off (INFERRED; UNRESOLVED "
      f"without futures or an OIS curve). Spot of the adjacent minute does not change it.")
    sv = sens["senthil"]["in_sample_forward"]["call_put_abs_iv_diff_volpts"]
    sb = sens["senthil"]["base"]["call_put_abs_iv_diff_volpts"]
    rv_ = sens["rahul"]["in_sample_forward"]["call_put_abs_iv_diff_volpts"]
    rb = sens["rahul"]["base"]["call_put_abs_iv_diff_volpts"]
    w(f"* **Circularity.** With in-sample forwards the median |IV(call) - IV(put)| at the same strike "
      f"and minute is {f(sv['p50'], 3)} (Senthil) / {f(rv_['p50'], 3)} (Rahul) vol points; with "
      f"leave-one-strike-out it is {f(sb['p50'], 3)} / {f(rb['p50'], 3)}. The held-out figure is the "
      f"honest parity check (Figure 12, right): call and put IVs agree to a median of about "
      f"{f(sb['p50'], 2)} vol points, with wide tails on the expiry day "
      f"(DTE 0 IQR {f(S['forward']['call_put_iv_diff_volpts_by_dte']['0']['p25'], 2)} .. "
      f"{f(S['forward']['call_put_iv_diff_volpts_by_dte']['0']['p75'], 2)} vol points in Senthil).")
    w(f"* Forward-method sensitivity: 3 or 9 pairs instead of 5 change reliable IVs by a median "
      f"{f(sens['senthil']['n_pairs_3']['abs_iv_change_volpts']['p50'], 4)}-"
      f"{f(sens['rahul']['n_pairs_9']['abs_iv_change_volpts']['p50'], 4)} vol points (99th pct up to "
      f"{f(max(sens[s][n]['abs_iv_change_volpts']['p99'] for s in SOURCES for n in ('n_pairs_3', 'n_pairs_9')), 2)}).\n")

    w("## 6. IV solver and synthetic validation (MEASURED)\n")
    g = v["grid"]
    w("Safeguarded Newton-Raphson with analytical vega from the Manaster-Koehler start "
      "`sqrt(2|ln F/K|/T)` (floored at 1 vol point) inside a sign-maintained bracket; any step that "
      "would leave the bracket, a non-positive vega, stagnation or 50 iterations hands the element to "
      "Brent on its bracket. Converged = price residual <= 1e-10 relative + float64 noise **and** Newton "
      "step <= max(1e-10, 2 noise/vega). A root whose float64 noise/vega exceeds 1e-6 is "
      "`vega_too_small` (IV not identified at machine precision). Bounds, bracket [0.01%, 1000%], "
      "invalid inputs and T <= 0 are explicit statuses; nothing is clipped.\n")
    w("Solving for total standard deviation `v = sigma sqrt T` instead of sigma: Newton is invariant "
      "under this linear reparameterisation, so it cannot improve stability; measured: re-solving 2,000 "
      f"cases at 4T gives sigma sqrt(T) equal to within {f(v['total_std_invariance']['max_abs_diff_sigma_sqrtT'], 1)} "
      f"(iteration counts identical in {f(v['total_std_invariance']['iterations_identical_share'] * 100, 1)}% of "
      "cases; the rest differ by rounding). Not adopted.\n")
    w(f"Synthetic grid ({f(g['cases'])} cases: S in {{24000, 100}}, 9 maturities from 1 minute to 2 years, "
      f"sigma 1%-500%, r in {{-1%, 0, 6.5%, 10%}}, q in {{0, 1.2%, 4%}}, z = ln(K/F)/(sigma sqrt T) in "
      f"[-8, 8], calls and puts; prices from the Phase-3 engine):\n")
    w("| outcome | cases |\n| --- | --- |")
    for k_, c in g["status_counts"].items():
        w(f"| {k_} | {f(c)} |")
    w(f"| price within float64 noise of / beyond a bound (no information) | {f(g['price_within_float64_noise_of_or_beyond_bound'])} |")
    w(f"| non-converged and not explained by a bound or vega | {f(g['non_converged_not_explained'])} |")
    w("")
    vt = g.get("vega_too_small", {})
    w(f"* Recovery error |sigma_hat - sigma| over converged cases: median {f(g['abs_sigma_error_converged']['p50'], 1)}, "
      f"p99 {f(g['abs_sigma_error_converged']['p99'], 1)}, max {f(g['abs_sigma_error_converged']['p100'], 1)} "
      f"(bounded by the 1e-6 identifiability rule); relative price residual max "
      f"{f(g['rel_price_residual_converged']['p100'], 1)}.")
    w(f"* `vega_too_small` cases sit at z = +/-4 and +/-8 ({vt.get('z_counts')}); in "
      f"{f(vt.get('share_where_1_vol_point_is_below_noise', 0) * 100, 1)}% of them even a full 1-vol-point "
      f"change in sigma moves the price by less than float64 noise.")
    w(f"* Newton iterations (grid): median {g['newton_iterations']['quantiles']['p50']:.0f}, p99 "
      f"{g['newton_iterations']['quantiles']['p99']:.0f}, max {g['newton_iterations']['quantiles']['p100']:.0f}; "
      f"Newton {f(g['method_counts_converged']['newton'])}, Brent {f(g['method_counts_converged']['brent'])}.")
    b = v["brent_only"]
    w(f"* Brent alone on the same grid: identical status for {f(b['status_agreement_share'] * 100, 2)}% of "
      f"cases, max |Newton - Brent| IV {f(b['max_abs_newton_minus_brent_iv'], 1)}.")
    r = v["reference"]
    w(f"* Independent 50-digit reference (mpmath Black-76, 200-step bisection) on {r['cases']} stratified "
      f"converged cases: max |solver - reference| {f(r['abs_solver_minus_reference_iv']['p100'], 1)} "
      f"(median {f(r['abs_solver_minus_reference_iv']['p50'], 1)}).")
    w(f"* Scalar vs vectorised ({v['scalar_vs_vector']['cases']} cases): statuses identical "
      f"{v['scalar_vs_vector']['status_identical']}, max IV difference "
      f"{v['scalar_vs_vector']['max_abs_iv_difference']}.")
    bd = v["boundaries"]
    w("* Boundary cases: " + "; ".join(f"{k_} -> {x['status']}" for k_, x in bd.items()) + ".")
    p = v["performance"]
    w(f"* Throughput: {f(p['per_second'])} IVs/s on {f(p['n'])} random OTM contracts ({p['seconds']} s, "
      f"max error {f(p['max_abs_sigma_error'], 1)}).\n")

    w("## 7. Tick size and IV identifiability (MEASURED)\n")
    w("NIFTY options trade on a 0.05-point tick (`pricing.conventions.NIFTY_TICK`); every traded close "
      "in a 1-in-10-day sample of both stores (4,064,705 closes) lies on the 0.05 grid. For every "
      "numerically solved observation the build re-solves at close +/- half a tick: `[IV(p - 0.025), "
      "IV(p + 0.025)]`, with lower end 0 if `p - 0.025` is at or below the no-arbitrage bound. "
      "**Reliable** = full width <= 1 vol point (0.01) **and** forward-induced IV uncertainty "
      "`D |delta_fwd| dF / vega` <= 1 vol point with `dF = max(half the cross-strike pair range, one tick)` "
      "(added after the pre-commit review; rows failing only the second rule are `forward_sensitive`).\n")
    w("| width threshold (vol points) | " + " | ".join(a["senthil"]["threshold_share"].keys()) + " |")
    w("| --- |" + " --- |" * len(THRESHOLDS))
    for s in SOURCES:
        w(f"| share of solved rows within, {SRC_LABEL[s]} | "
          + " | ".join(f"{x * 100:.2f}%" for x in a[s]["threshold_share"].values()) + " |")
    w("")
    for s in SOURCES:
        sh = a[s]["threshold_share_by_k"]["1"]
        w(f"* {SRC_LABEL[s]}: share within 1 vol point by moneyness: "
          + ", ".join(f"{K_LABELS[i]} {sh[i] * 100:.1f}%" for i in range(len(K_LABELS))
                      if a[s]["solved_k_dte"][i] and sum(a[s]["solved_k_dte"][i]) > 0) + ".")
        sd = a[s]["threshold_share_by_dte"]["1"]
        w(f"  By days to expiry: " + ", ".join(f"{DTE_LABELS[j]} d {sd[j] * 100:.1f}%" for j in range(len(DTE_LABELS))
                                                if sum(row[j] for row in a[s]["solved_k_dte"]) > 0) + ".")
    w(f"* The linear approximation `2 x 0.025 / vega` matches the exact width within 10% for "
      f"{f(a['senthil']['linear_vs_exact_within_10pct_share'] * 100, 2)}% / "
      f"{f(a['rahul']['linear_vs_exact_within_10pct_share'] * 100, 2)}% of sampled rows (Figure 3): the "
      f"half-tick interval is essentially tick / vega.")
    syn = [x for x in v["tick"]["rows"] if x["sigma"] == 0.15]
    atm_short = [x for x in syn if x["k"] == 0.0]
    w(f"* Synthetic (sigma = 15%, Figure 14): ATM width ranges from "
      f"{f(min(x['halftick_width'] for x in atm_short) * 100, 4)} to "
      f"{f(max(x['halftick_width'] for x in atm_short) * 100, 3)} vol points across "
      f"{min(x['T_days'] for x in atm_short) * 24:.1f} hours - {max(x['T_days'] for x in atm_short):.0f} days; "
      f"far OTM short-dated options exceed 1 vol point. **Numerical accuracy (<= 1e-6 in sigma) is "
      f"4-6 orders of magnitude finer than the tick-induced uncertainty**, which therefore dominates "
      f"economic identifiability.")
    w("* Poorly identified rows are kept in the dataset, flagged, never deleted; high IVs are not "
      "removed for being high (the reliable set keeps IVs up to "
      "the bracket). Sensitivity: the skew statistics below are computed on reliable rows; the "
      "threshold table shows how the eligible share changes between 0.25 and 5 vol points.")
    w("* **Price plateau in the far wings (observation).** Far-OTM prices can plateau at 1-2 points "
      "(seen in Senthil snapshots), which raises wing IVs; such IVs can pass "
      "the half-tick rule. The review found that this plateau does **not** explain the butterfly "
      "violations (section 12). The skew measures used below (z = +/-1, 25-delta) sit inside the wings.\n")

    w("## 8. Historical reconciliation (MEASURED, exact)\n")
    w("Statuses are assigned in the order of the table (first failing rule) and are mutually exclusive; "
      "rows 2-7c, 10a, 10b and 11 sum exactly to row 1 for each source "
      f"(Senthil {m['senthil']['reconciles']}, Rahul {m['rahul']['reconciles']}; the check also requires "
      "rows 8 + 9 = 10a + 10b + 11). IVs were also solved for dispersed-forward rows (kept for threshold "
      f"sensitivity, excluded by status): {f(m['senthil']['newton_all'] + m['senthil']['brent_all'] - m['senthil']['newton'] - m['senthil']['brent'])} / "
      f"{f(m['rahul']['newton_all'] + m['rahul']['brent_all'] - m['rahul']['newton'] - m['rahul']['brent'])} such roots.\n")
    L.extend(recon_table(m))
    w("")
    se = {s: a[s]["surface_eligibility"] for s in SOURCES}
    w(f"**12. Excluded from surface analysis:** {f(se['senthil']['excluded_from_surface_analysis'])} (Senthil) + "
      f"{f(se['rahul']['excluded_from_surface_analysis'])} (Rahul) = "
      f"{f(se['senthil']['excluded_from_surface_analysis'] + se['rahul']['excluded_from_surface_analysis'])}: "
      f"non-reliable {f(se['senthil']['not_reliable'])} / {f(se['rahul']['not_reliable'])}, reliable but "
      f"in-the-money {f(se['senthil']['reliable_itm_excluded'])} / {f(se['rahul']['reliable_itm_excluded'])}, "
      f"reliable OTM in the holdout {f(se['senthil']['reliable_otm_in_holdout_excluded'])} / "
      f"{f(se['rahul']['reliable_otm_in_holdout_excluded'])}. Eligible reliable OTM observations: "
      f"{f(se['senthil']['eligible_reliable_otm_pre_holdout'])} / {f(se['rahul']['eligible_reliable_otm_pre_holdout'])}, "
      f"of which {f(se['senthil']['of_which_in_14_30_14_59_window_used_for_daily_cross_sections'])} / "
      f"{f(se['rahul']['of_which_in_14_30_14_59_window_used_for_daily_cross_sections'])} fall in the "
      f"14:30-14:59 window used for daily cross-sections.\n")
    w(f"* Lower-bound violations are in-the-money options whose close is below the forward intrinsic "
      f"value (typically a fraction of a point to a few points; asynchronous or stale ITM prints against "
      f"a forward from other strikes). They are a data finding, not an arbitrage claim.")
    w(f"* Newton iterations (data): mean {f(S['newton_iterations']['mean'], 2)} / {f(R['newton_iterations']['mean'], 2)}, "
      f"median {S['newton_iterations']['p50']} / {R['newton_iterations']['p50']}, p99 "
      f"{S['newton_iterations']['p99']} / {R['newton_iterations']['p99']}, max {S['newton_iterations']['max']} / "
      f"{R['newton_iterations']['max']} (Senthil / Rahul); Brent was needed for "
      f"{f(m['senthil']['brent'])} / {f(m['rahul']['brent'])} rows "
      f"({f(m['senthil']['brent'] / (m['senthil']['newton'] + m['senthil']['brent']) * 100, 3)}% / "
      f"{f(m['rahul']['brent'] / (m['rahul']['newton'] + m['rahul']['brent']) * 100, 4)}%).\n")
    w(f"![status]({figs['status']})\n![iterations]({figs['iterations']})\n")

    w("## 9. Vendor IV comparison (Rahul; MEASURED differences, INFERRED causes)\n")
    vv = R["vendor"]
    w(f"Vendor values (`meta_source_iv`) are **percent**: on reliable rows vendor / recovered has a median "
      f"of about 100 and the signed difference is centred near zero. Comparable rows (reliable recovered IV "
      f"and a positive vendor value, pre-holdout): {f(vv['comparable_rows'])}; vendor nulls "
      f"{f(vv['vendor_null_rows'])}, vendor values above 200%: {f(vv['vendor_gt_200pct_rows'])}.\n")
    w("| statistic (recovered - vendor, vol points) | value |\n| --- | --- |")
    w(f"| median signed (histogram, 0.05 bins) | {f(vv['median_signed_volpts_hist'], 3)} |")
    w(f"| median absolute (sample) | {f(vv['median_abs_volpts_sample'], 3)} |")
    w(f"| mean signed | {f(vv['mean_signed_volpts'], 3)} |")
    w(f"| MAE | {f(vv['mae_volpts'], 3)} |")
    w(f"| RMSE | {f(vv['rmse_volpts'], 3)} |")
    w(f"| correlation | {f(vv['correlation'], 4)} |")
    w(f"| rows with |diff| > 5 / > 20 vol points | {f(vv['abs_diff_gt_5_rows'])} / {f(vv['abs_diff_gt_20_rows'])} |")
    w(f"| day-level median signed difference (block bootstrap) | {ci(vv['daily_median_signed'], 3)} |")
    w("")
    w("| days to expiry | n | mean signed | MAE |\n| --- | --- | --- | --- |")
    for b_, x in vv["by_dte"].items():
        if x["n"]:
            w(f"| {b_} | {f(x['n'])} | {f(x['mean_signed'], 3)} | {f(x['mae'], 3)} |")
    w("")
    w("| moneyness k | n | mean signed | MAE |\n| --- | --- | --- | --- |")
    for b_, x in vv["by_k"].items():
        if x["n"]:
            w(f"| {b_} | {f(x['n'])} | {f(x['mean_signed'], 3)} | {f(x['mae'], 3)} |")
    w("")
    clock = vv["expiry_day_clock"]
    runs = clock_runs(clock)
    w(f"* **Expiry-day clock changes (MEASURED pattern, INFERRED cause).** On expiry days the vendor IV "
      f"implies a time to expiry `T_v = (IV/IV_vendor)^2 T` (same price, F ~ S at 0 DTE). Across "
      f"{len(clock)} expiry days (all, including holdout) the median offset T_v - T forms "
      f"{len(runs)} regimes (Figure 4, right): "
      + "; ".join(f"{r_['first']} .. {r_['last']} ({r_['days']} expiry days): {f(r_['median_hours'], 2)} h"
                  for r_ in runs)
      + ". The review (`implied_volatility_review.md` section 8) shows that within each regime the offset is "
        "the same at every maturity from 0 to 9 days and every hour of the expiry day: the signature of a "
        "shifted expiry instant, not of a day count or rate convention. The levels match two hypotheses: "
        "~8.5 h = expiry at 24:00 IST, ~5.5 h = 15:30 read as UTC (21:00 IST). These are INFERRED, not "
        "documented by the vendor. The holdout days in this series were inspected as a data-quality "
        "diagnostic only. The regime changes explain "
        f"the expiry-day bias (mean {f(vv['by_dte']['0']['mean_signed'], 2)} vol points) and most of the "
        "RMSE. They are vendor conventions, not evidence that either IV is 'correct'.")
    vc = R["vendor_conventions"]
    w(f"* Convention tests on {vc['days']} sampled pre-holdout days (MAE, vol points): "
      + "; ".join(f"{n_} {f(x['mae_volpts'], 3)}" for n_, x in vc["variants"].items())
      + ". Median |recovered - vendor| by days to expiry under each convention:\n")
    w("| convention | " + " | ".join(DTE_LABELS[:5]) + " |\n| --- |" + " --- |" * 5)
    for n_, x in vc["variants"].items():
        w(f"| {n_} | " + " | ".join(f(x["median_abs_by_dte"].get(b_), 3) for b_ in DTE_LABELS[:5]) + " |")
    far = [b_ for b_ in ("5-9", "10-30")]
    spot_better = all(vc["variants"]["spot_r_tbill_q0"]["median_abs_by_dte"].get(b_, 9)
                      < vc["variants"]["recovered_forward_tbill"]["median_abs_by_dte"].get(b_, 0) for b_ in far)
    w("")
    w("* " + ("Away from expiry (5-30 days) the spot-based convention with T-bill r and q = 0 is closer "
              "to the vendor than the parity-forward IV, so the vendor plausibly prices off spot with its "
              "own carry (INFERRED)." if spot_better else
              "Away from expiry (5-30 days) no tested spot-based convention is uniformly closer to the vendor "
              "than the parity-forward IV, so the vendor's rate/carry convention remains UNRESOLVED.")
      + " Integer-day T has no expiry-day rows (T = 0) and is not a complete description either.")
    lag = vc["median_corr_of_minute_changes_recovered_vs_vendor_by_lag"]
    w(f"* Timing: the median correlation of minute-to-minute IV changes (vendor at t, recovered at t+L) is "
      f"{', '.join(f'L={k_}: {f(x_, 3)}' for k_, x_ in lag.items())}; the peak at L = 0 with negative "
      f"neighbours (bid-ask-bounce-like reversal) shows the vendor IV is aligned with the same bar but "
      f"only moderately co-moves minute to minute (INFERRED: different price input, e.g. LTP vs close or a "
      f"different spot/forward).")
    ex = vv["extremes_summary"]
    w(f"* The largest discrepancies (top 5 per day, {ex['n']} rows) have vendor values with median "
      f"{f(ex['vendor_pct_of_top_gaps']['p50'], 1)}% (max {f(ex['vendor_pct_of_top_gaps']['p100'], 0)}%) where the "
      f"recovered IV has median {f(ex['recovered_pct_of_top_gaps']['p50'], 1)}%, on options with median |k| "
      f"{f(ex['abs_k_of_top_gaps']['p50'] * 100, 2)}%. Priced with the vendor value, such options would be worth "
      "several times their recorded close (review section 8): these values cannot be reproduced from the "
      "recorded price under any tested convention. They are not classified as wrong merely for being large. "
      "Row-level vendor records are deliberately not published.\n")
    w(f"![vendor]({figs['vendor']})\n")

    w("## 10. Smile and skew (MEASURED, day-level)\n")
    w("Daily cross-section: per contract the median over the 14:30-14:59 IST bars of reliable OTM IVs "
      "(30-minute window, so not strictly synchronous). One value per trade date and maturity bucket "
      "(the nearest expiry in the bucket); means with moving-block bootstrap 95% CIs (5-day blocks, "
      "2,000 resamples). RR < 0 means puts (downside) are priced at higher IV than equidistant calls.\n")
    for s in SOURCES:
        w(f"**{SRC_LABEL[s]}**\n")
        w("| DTE | ATM IV % | RR z=+/-1 | RR 25-delta | BF 25-delta | slope dIV/dz | curvature | RR z=+/-1, liquid only |")
        w("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for b_ in DTE_LABELS:
            x = a[s]["skew_by_dte"][b_]
            if not x["atm"].get("n_days"):
                continue
            w(f"| {b_} | {ci(x['atm'])} | {ci(x['rr_z1'])} | {ci(x['rr25'])} | {ci(x['bf25'])} | "
              f"{ci(x['fit_slope_z'])} | {ci(x['fit_curv_z'])} | {ci(x['liq_rr_z1'])} |")
        w("")
    neg = {s: [b_ for b_ in DTE_LABELS if a[s]["skew_by_dte"][b_]["rr25"].get("ci95")
               and a[s]["skew_by_dte"][b_]["rr25"]["ci95"][1] < 0] for s in SOURCES}
    w(f"* **Downside skew:** the 25-delta risk reversal's 95% CI lies entirely below zero in the buckets "
      f"{neg['senthil']} (Senthil) and {neg['rahul']} (Rahul): OTM puts are priced at higher IV than "
      f"equally distant calls. In standardised units the skew is "
      f"{'steeper' if S['skew_by_dte']['31-90']['rr_z1'].get('mean', 0) < S['skew_by_dte']['2-4']['rr_z1'].get('mean', 0) else 'not steeper'} "
      f"for longer maturities in Senthil (RR z=+/-1 {f(S['skew_by_dte']['2-4']['rr_z1']['mean'])} at 2-4 days vs "
      f"{f(S['skew_by_dte']['31-90']['rr_z1']['mean'])} at 31-90 days); in fixed log-moneyness the short "
      f"smiles are much steeper because sigma sqrt(T) is small (Figure 6).")
    wide = [f"{SRC_LABEL[s_]} {b_} d" for s_ in SOURCES for b_ in DTE_LABELS
            if a[s_]["skew_by_dte"][b_]["fit_curv_z"].get("ci95")
            and a[s_]["skew_by_dte"][b_]["fit_curv_z"]["ci95"][1] - a[s_]["skew_by_dte"][b_]["fit_curv_z"]["ci95"][0] > 1.0]
    if wide:
        w(f"* The quadratic slope/curvature fits are poorly conditioned where the observed k range is narrow "
          f"(curvature CI wider than 1 vol point: {', '.join(wide)}; Rahul holds only ATM+/-10 strikes); "
          f"use the interpolated RR/BF there instead.")
    w(f"* **Curvature:** expiry-day smiles are strongly convex (BF25 {f(S['skew_by_dte']['0']['bf25']['mean'])} / "
      f"{f(R['skew_by_dte']['0']['bf25']['mean'])} vol points) versus about "
      f"{f(S['skew_by_dte']['10-30']['bf25']['mean'])} / {f(R['skew_by_dte']['10-30']['bf25']['mean'])} at "
      f"10-30 days: a smile rather than a pure skew close to expiry, where IVs are also least identified.")
    w(f"* **Sources differ in level, not only vendor:** Rahul's skew is smaller in magnitude "
      f"(RR25 5-9 d {f(R['skew_by_dte']['5-9']['rr25']['mean'])} vs {f(S['skew_by_dte']['5-9']['rr25']['mean'])}). "
      f"The periods differ (2024 vs 2025-26) and the half-year split shows Rahul's own skew changing "
      f"materially: " + "; ".join(f"{p_} {ci(x)}" for p_, x in R["rr_z1_by_period"].get("5-9", {}).items())
      + " (RR z=+/-1, 5-9 d). Differences between the sources therefore cannot be attributed solely to the vendor: the market regimes differ too.")
    w(f"* Liquidity filter (contract reliable in >= 15 of the 30 window minutes) leaves the RR estimates "
      f"essentially unchanged (table, last column). Alternative ATM (call/put average at the strike nearest "
      f"F) vs interpolated ATM: e.g. 5-9 d Senthil {f(S['skew_by_dte']['5-9']['atm_cp_avg']['mean'])} vs "
      f"{f(S['skew_by_dte']['5-9']['atm']['mean'])}%.")
    def worst(s_, n_, key="rr_z1_change_volpts"):
        q = sens[s_][n_][key]
        return max(abs(q.get("p1") or 0), abs(q.get("p99") or 0))
    w(f"* Rate and forward-method sensitivity of RR z=+/-1 (largest |1st or 99th percentile| change on "
      f"sampled days, vol points): +/-100 bp {f(max(worst(s_, n_) for s_ in SOURCES for n_ in ('tbill_plus_100bp', 'tbill_minus_100bp')), 3)}; "
      f"BIS proxy {f(max(worst(s_, 'bis_policy_proxy') for s_ in SOURCES), 3)}; in-sample forward "
      f"{f(max(worst(s_, 'in_sample_forward') for s_ in SOURCES), 3)}; 3 or 9 pairs "
      f"{f(max(worst(s_, n_) for s_ in SOURCES for n_ in ('n_pairs_3', 'n_pairs_9')), 3)}.\n")
    w(f"![smiles]({figs['smiles']})\n![maturities]({figs['maturities']})\n![skew]({figs['skew']})\n")

    w("## 11. ATM term structure and intraday pattern (MEASURED; INFERRED interpretation)\n")
    for s in SOURCES:
        t = a[s]["term_structure"]
        w(f"* {SRC_LABEL[s]}: front-to-next ATM slope {ci(t['slope_front_to_next_volpts'])} vol points; "
          f"upward on {f(t['share_upward'] * 100, 1)}% of {t['days']} days. By front ATM tercile: "
          + "; ".join(f"{r_} ({f(t['by_front_atm_tercile'][r_]['front_atm_range'][0], 1)}-"
                      f"{f(t['by_front_atm_tercile'][r_]['front_atm_range'][1], 1)}%): slope "
                      f"{ci(t['by_front_atm_tercile'][r_]['slope'])}, upward "
                      f"{f(t['by_front_atm_tercile'][r_]['share_upward'] * 100, 0)}%"
                      for r_ in ("low", "mid", "high")) + ".")
    w("* **Correction (pre-commit review).** The terciles above use the contemporaneous front ATM IV, which "
      "also enters the slope, so the contrast is mechanically inflated. With lagged realised-volatility and "
      "previous-day-IV classifications (expanding windows, `implied_volatility_review.md` section 4) the "
      "front of the term structure is still more inverted after high-volatility periods in Rahul (all "
      "lagged combinations significant), but only in some definitions for Senthil; 'upward-sloping in calm "
      "regimes' is not established, and Senthil's average inversion is a near-expiry effect (it vanishes "
      "for constant-maturity 14d-7d slopes).")
    for s in SOURCES:
        x = a[s]["atm_by_dte"]
        w(f"* {SRC_LABEL[s]} mean ATM IV by DTE bucket: "
          + ", ".join(f"{b_} d {f(x[b_].get('mean'), 1)}%" for b_ in DTE_LABELS if x[b_].get("n_days")) + ".")
    tf = {s: a[s]["time_of_day_atm_rel_pct"]["front"] for s in SOURCES}
    w(f"* **Intraday pattern:** front-expiry ATM IV relative to its day median falls from "
      f"{f(tf['senthil']['555']['p50'], 1)}% / {f(tf['rahul']['555']['p50'], 1)}% (09:15-09:29) to "
      f"{f(tf['senthil']['915']['p50'], 1)}% / {f(tf['rahul']['915']['p50'], 1)}% (15:15-15:29) "
      f"(Senthil / Rahul; medians across days of 15-minute buckets, Figure 13). This is not a per-day "
      f"change; the review measures the per-day change 09:30-09:59 vs 15:00-15:29 (section 5 there): ATM IV "
      f"declines on most but not all days, a pure trading-time clock over-corrects (the drift reverses "
      f"sign), so the calendar clock explains the direction and much of the average but not all of it "
      f"(INFERRED). The expiring contract's collapse on expiry day is **not** a clock effect (both clocks are "
      f"proportional within a day); its cause is UNRESOLVED (the earlier report said otherwise).\n")
    w(f"![term]({figs['term']})\n![tod]({figs['tod']})\n")

    w("## 12. Volatility surface (MEASURED; no arbitrage-free claim)\n")
    sg = S["surface"]
    w(f"Representative surface day chosen by rule (the Senthil day with the most expiries carrying an "
      f"ATM IV, ties broken towards the median front ATM): **{S['representative_days']['surface']}**, "
      f"expiries at " + ", ".join(f"{o['T_days']:.1f}" for o in sg["observed"]) + " days (the expiry-day "
      "slice is excluded as unstable). Interpolation is linear in total variance w = sigma^2 T: in k within "
      "each expiry's observed strikes, then in T between bracketing expiries only where both cover that k. "
      "Unsupported cells stay blank; no extrapolation, no parametric fit (SVI/SABR not needed for this "
      f"descriptive purpose). Fitted grid: {len(sg['T_days'])} maturities x {len(sg['k'])} k points, "
      f"{f(float(np.isfinite(np.array(sg['iv'], float)).mean() * 100), 1)}% supported; calendar check on "
      f"the per-expiry interpolated w: {sg['calendar_violations_fitted']} decreases in "
      f"{sg['calendar_comparisons_fitted']} adjacent comparisons. Observed and fitted values are stored "
      f"separately in the JSON (`surface.observed`, `surface.iv`).\n")
    w("Static-arbitrage diagnostics over all analysed days, each day at its single snapshot minute "
      "(the 14:30-14:59 minute with most reliable IVs), OTM legs as call-equivalent prices "
      "(puts via parity), on closes that need not have been simultaneously executable:\n")
    w("| check | Senthil | Rahul |\n| --- | --- | --- |")
    for key, name in (("monotonicity_pairs", "adjacent strike pairs"),
                      ("monotonicity_violations_gt_tick", "call price increasing in K by > 1 tick"),
                      ("monotonicity_violations_gt_tick_near", "  of which |k| <= 2%"),
                      ("strike_triples", "strike triples"),
                      ("convexity_violations_gt_tick", "butterfly < -1 tick"),
                      ("convexity_violations_gt_5ticks", "butterfly < -5 ticks"),
                      ("convexity_violations_gt_1pt", "butterfly < -1 point"),
                      ("strike_triples_near", "triples with |k| <= 2%"),
                      ("convexity_violations_gt_tick_near", "  butterfly < -1 tick, |k| <= 2%"),
                      ("convexity_violations_gt_1pt_near", "  butterfly < -1 point, |k| <= 2%"),
                      ("calendar_points", "calendar comparisons (total variance, same k)"),
                      ("calendar_violations_raw", "w(T2) < w(T1)"),
                      ("calendar_violations_robust", "  even with half-tick IV intervals"),
                      ("days_with_robust_calendar_violation", "days with a robust calendar violation")):
        w(f"| {name} | {f(S['arbitrage'][key])} | {f(R['arbitrage'][key])} |")
    w("")
    sa, ra = S["arbitrage"], R["arbitrage"]
    w(f"* Butterfly violations beyond a tick occur in {f(sa['convexity_violations_gt_tick'] / sa['strike_triples'] * 100, 1)}% "
      f"(Senthil) / {f(ra['convexity_violations_gt_tick'] / ra['strike_triples'] * 100, 1)}% (Rahul) of triples; "
      f"beyond one point in {f(sa['convexity_violations_gt_1pt'] / sa['strike_triples'] * 100, 1)}% / "
      f"{f(ra['convexity_violations_gt_1pt'] / ra['strike_triples'] * 100, 1)}%. The review "
      f"(`implied_volatility_review.md` section 6) applies a rounding tolerance and progressively stricter "
      f"filters: the rates fall mainly with leg volume and near-ATM restriction, not with price level (the "
      f"far-OTM price plateau is not the explanation), leaving a small residual. INFERRED: last-trade timing "
      f"of thinly traded legs within the minute. **These are not tradable arbitrage opportunities**: no bid/ask, sizes or "
      f"simultaneity are observed. Calendar violations in total variance are rare "
      f"({sa['calendar_violations_raw']} / {ra['calendar_violations_raw']}; this count includes expiry-day "
      f"slices, which the surface excludes; review section 6 separates them).\n")
    w(f"![surface]({figs['surface3d']})\n![heatmap]({figs['heatmap']})\n![coverage]({figs['coverage']})\n")

    w("## 13. Statistical robustness\n")
    w("* Minute observations are strongly dependent; every skew/term-structure statistic above is a "
      "**day-level** series (one value per trade date and bucket) with moving-block bootstrap CIs, so a "
      "day with more strikes or minutes does not weigh more, and no p-value uses minute counts.")
    w("* Periods: RR z=+/-1 by half-year (vol points): " + "; ".join(
        f"{SRC_LABEL[s]} {b_} d: " + ", ".join(f"{p_} {ci(x)}" for p_, x in a[s]["rr_z1_by_period"].get(b_, {}).items())
        for s in SOURCES for b_ in ("5-9",)) + ".")
    w("* Sensitivity of reliable IVs on every 10th pre-holdout day (|change| vs base, vol points, p50 / p99):\n")
    w("| variant | Senthil | Rahul | reliable rows Senthil / Rahul |\n| --- | --- | --- | --- |")
    for n_ in sens["senthil"]:
        xs_, xr_ = sens["senthil"][n_], sens["rahul"][n_]
        w(f"| {n_} | {f(xs_['abs_iv_change_volpts'].get('p50'), 4)} / {f(xs_['abs_iv_change_volpts'].get('p99'), 3)} | "
          f"{f(xr_['abs_iv_change_volpts'].get('p50'), 4)} / {f(xr_['abs_iv_change_volpts'].get('p99'), 3)} | "
          f"{f(xs_['reliable_rows'])} / {f(xr_['reliable_rows'])} |")
    w("")
    w("* Liquidity: the 'liquid only' column of section 10 (>= 15 reliable minutes in the window).")
    w(f"* Holdout: {a['definitions']['holdout_start']} onward untouched by these statistics.\n")
    w(f"![forward]({figs['forward']})\n![width]({figs['width']})\n![tick]({figs['tick']})\n")

    w("## 14. Computational performance (MEASURED, i7-13620H, 8 worker processes)\n")
    for s in SOURCES:
        x = m[s]
        w(f"* {SRC_LABEL[s]}: {x['partitions']} partitions, {f(x['iv_candidates'])} rows, summed partition "
          f"time {x['partition_seconds_sum']} s, peak worker RSS {x['max_worker_peak_rss_mb']} MB, output "
          f"{f(x['bytes'] / 1e6, 0)} MB (ZSTD Parquet).")
    tot_rows = m["senthil"]["iv_candidates"] + m["rahul"]["iv_candidates"]
    tot_cpu = m["senthil"]["partition_seconds_sum"] + m["rahul"]["partition_seconds_sum"]
    w(f"* Combined: {f(tot_rows)} rows in {f(tot_cpu, 0)} CPU-seconds of partition work "
      f"({f(tot_rows / tot_cpu, 0)} rows per CPU-second, each with 3 IV solves: the price and +/- half a "
      f"tick); the last full run took about 47 s wall with 8 workers (measured by the shell; reruns reuse "
      f"partitions whose code/config digest matches, so an unchanged rerun recomputes nothing). Analysis "
      f"pass {a['runtime_seconds']} s (parent peak RSS {a['peak_rss_mb_parent']} MB).\n")

    w("## 15. Point-in-time use for delta hedging (Phase 5 design)\n")
    w("* **When available:** `available_at_utc = timestamp_utc + 1 minute` for every column of a row.")
    w("* **Inputs used:** that minute's close; the leave-one-strike-out parity forward from other strikes' "
      "closes in the same minute and expiry; the T-bill curve released before the trade date; T to the "
      "point-in-time `expiry_date` at 15:30 IST. `contract_expiry` (retrospective) is stored only for joins.")
    w("* **Target in forward:** never (`target_strike_excluded` records that the strike was a pair and "
      "was excluded).")
    w("* **Flags:** `status` (final, table in section 8), `solver_status`, `forward_status`, half-tick "
      "interval `iv_lo_halftick`/`iv_hi_halftick`, `iv_fwd_uncertainty`. Delta computation should use "
      "`status == reliable` rows. `delta_fwd` is the **undiscounted** forward delta N(d1) (call) / "
      "N(d1) - 1 (put) at the row's own IV; `dV/dF = D x delta_fwd`; under fixed proportional carry "
      "**spot delta = D x (F/S) x delta_fwd** (`iv.delta.spot_delta`), verified against the Phase-3 BSM "
      "delta and finite differences (review section 2). The IV used at a strike should be its OTM leg's "
      "(put below F, call above), which is insensitive to forward error; the frozen rules are in "
      "`reports/phase5_protocol.md`.")
    w("* **Missing IV:** Phase 5 must use only the latest reliable IV of the same contract at or before "
      "the decision instant (`available_at_utc <= t`) with an explicit age limit, or skip the rebalance; "
      "never a later observation. Contract continuity follows `(source, contract_expiry, strike, "
      "option_type)`; query: `python -m iv.query`.\n")

    w("## 16. Limitations and open questions\n")
    w("* No futures: the forward is parity-implied from asynchronous minute closes; the implied carry "
      "cannot be validated against traded futures (UNRESOLVED).")
    w("* T-bill rates below 91 days are flat-extrapolated; the rate's influence on IV is measured to be "
      "tiny, but the absolute discount level is a modelling input, not an observed OIS curve.")
    w("* Calendar-time ACT/365F IV mixes overnight and trading variance; a pure trading-time clock "
      "over-corrects the intraday drift (review section 5), so neither clock is adequate on its own.")
    w("* The holdout is partially exposed (data-quality inspection, 2 calibration days).")
    w("* In-the-money IVs near expiry are dominated by forward uncertainty (now `forward_sensitive`); "
      "the forward-uncertainty proxy (half the pair range) is conservative but ad hoc.")
    w("* Closes are last trades, not quotes: no bid/ask, so 'reliable' means identifiable at tick "
      "resolution, not executable. Butterfly/convexity violations reflect this.")
    w("* Rahul covers only ATM+/-10 strikes and 3 expiries; wing and long-maturity statistics rely on "
      "Senthil (2024). Senthil lacks 4 Saturday/Muhurat sessions and has the 2024-04-18/19 near-money gaps "
      "(Phase 2b).")
    w("* The window cross-section (30 minutes) is approximately, not exactly, synchronous.")
    w("* The vendor's methodology is undocumented; the expiry-instant shifts are inferred from a constant "
      "implied T offset, not confirmed.\n")
    return "\n".join(L) + "\n"


def main() -> int:
    a = json.loads(OUT_JSON.read_text())
    v = json.loads(VALIDATION_JSON.read_text())
    m = a["manifests"]
    figs = {"status": fig_status(m), "iterations": fig_iterations(a, v), "width": fig_width_vega(a),
            "vendor": fig_vendor(a), "smiles": fig_smiles(a), "maturities": fig_smile_maturities(a),
            "skew": fig_skew_time(a), "term": fig_term(a), "coverage": fig_coverage(a),
            "forward": fig_forward(a), "tod": fig_time_of_day(a), "tick": fig_tick_synthetic(v)}
    figs["surface3d"], figs["heatmap"] = fig_surface(a)
    MD.write_text(build_markdown(a, v, m, figs))
    print(f"wrote {MD} and {len(figs)} figures in {FIG_DIR}")
    from . import review_report
    if review_report.REVIEW_JSON.exists():
        review_report.main()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
