"""Multiplicity-adjusted inference for the main frequency comparisons (Phase 5A review).

Additional development analysis, defined after the Phase 5A development results had been seen
(the Phase 5A specification fixed percentile bootstrap intervals but no multiplicity rule).  It
keeps the original intervals and adds, per hypothesis family (one comparison and metric over the
48 baseline cells = 2 sources x 4 horizons x CE/PE x ATM/OTM/ITM):

* a **paired moving-block bootstrap with common date draws**: within a source every cell is
  resampled with the same blocks of consecutive distinct entry dates, so the dependence between
  cells (overlapping horizons, CE and PE at one strike, neighbouring strikes) is preserved;
  the two sources (disjoint periods) are drawn independently;
* **null-centred, studentised** statistics ``T* = (D* - D_hat) / se`` (``se`` = bootstrap SD of
  ``D*``); two-sided marginal p-values ``(1 + #{|T*| >= |T|}) / (B + 1)`` (never a share of
  uncentred replicates on one side of zero);
* Holm-Bonferroni on the marginal p-values, the Romano-Wolf step-down max-T adjustment on the
  joint replicates, and Benjamini-Hochberg as an exploratory sensitivity;
* B = 10,000 replicates (the smallest Holm threshold at m = 48 is 0.05 / 48 = 0.00104, resolved
  by the 1 / 10,001 p-value grid), block lengths 5, 10 (primary: the longest cell block of the
  original design, max(5, 2 x 5)) and 20 trading days.

D = metric(finer) - metric(coarser); negative = the finer frequency has the lower SD / RMSE.
A non-significant difference is not evidence of equivalence.
"""

from __future__ import annotations

import math

import numpy as np

from . import engine

B = 10_000
BLOCKS = (5, 10, 20)
PRIMARY_BLOCK = 10
SEED = 20261217
ALPHA = 0.05
FAMILIES = (  # (name, metric, finer, coarser, cost bp, role)
    ("sd_gross:60min-static", "sd", "60min", "static", 0.0, "primary"),
    ("sd_gross:30min-60min", "sd", "30min", "60min", 0.0, "primary"),
    ("sd_gross:15min-30min", "sd", "15min", "30min", 0.0, "primary"),
    ("rmse_net_5bp:15min-30min", "rmse", "15min", "30min", 5.0, "primary"),
    ("rmse_net_10bp:15min-30min", "rmse", "15min", "30min", 10.0, "primary"),
    ("sd_gross:60min-daily", "sd", "60min", "daily", 0.0, "secondary"),
    ("rmse_net_5bp:30min-60min", "rmse", "30min", "60min", 5.0, "secondary"),
    ("rmse_net_10bp:30min-60min", "rmse", "30min", "60min", 10.0, "secondary"),
)


def mbb_counts(nd: int, block: int, reps: int, seed: int) -> np.ndarray:
    """Moving-block bootstrap counts (reps x nd) over nd ordered distinct dates."""
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(nd / block))
    starts = rng.integers(0, nd - block + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :nd]
    counts = np.zeros((reps, nd), dtype=np.float32)
    np.add.at(counts, (np.repeat(np.arange(reps), idx.shape[1]), idx.ravel()), 1.0)
    return counts


def metric(x: np.ndarray, kind: str) -> float:
    return float(np.std(x, ddof=1)) if kind == "sd" else float(math.sqrt(np.mean(x * x)))


def boot_metric(W: np.ndarray, x: np.ndarray, kind: str) -> np.ndarray:
    s0 = W.sum(1)
    m1 = (W @ x) / s0
    m2 = (W @ (x * x)) / s0
    if kind == "sd":
        return np.sqrt(np.maximum(m2 - m1 * m1, 0.0) * s0 / (s0 - 1))
    return np.sqrt(m2)


def holm(p: np.ndarray) -> np.ndarray:
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def bh(p: np.ndarray) -> np.ndarray:
    m = p.size
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    run = 1.0
    for k, i in enumerate(order):
        run = min(run, p[i] * m / (m - k))
        adj[i] = run
    return adj


def romano_wolf(T: np.ndarray, Tstar: np.ndarray) -> np.ndarray:
    """Step-down max-|T| adjusted p-values (T: m, Tstar: reps x m, both studentised, centred)."""
    m = T.size
    order = np.argsort(-np.abs(T))
    absT = np.abs(Tstar)
    adj = np.empty(m)
    prev = 0.0
    for j, c in enumerate(order):
        mx = absT[:, order[j:]].max(axis=1)
        p = (1 + np.sum(mx >= abs(T[c]))) / (Tstar.shape[0] + 1)
        prev = max(prev, p)
        adj[c] = prev
    return adj


def analyse(cells_by_source: dict[str, list[dict]], reps: int = B, blocks=BLOCKS) -> dict:
    """``cells_by_source[src]`` = list of dicts with keys cell, dates (ordinal per path), gross and
    turn (strategy -> discounted arrays) for the completed baseline paths of each cell."""
    out = {"reps": reps, "blocks": list(blocks), "primary_block": PRIMARY_BLOCK, "seed": SEED,
           "alpha": ALPHA, "families": {}, "definition": __doc__.split("\n\n")[1].strip()}
    # date universe per source and per-cell inverse maps
    universe = {}
    for src, cells in cells_by_source.items():
        uniq = np.unique(np.concatenate([c["dates"] for c in cells]))
        universe[src] = uniq
        for c in cells:
            c["inv"] = np.searchsorted(uniq, c["dates"])
    stats_by_block = {}
    for L in blocks:
        draws = {src: mbb_counts(u.size, L, reps, SEED + 1000 * L + i)
                 for i, (src, u) in enumerate(sorted(universe.items()))}
        per = {}
        for src, cells in cells_by_source.items():
            for c in cells:
                W = draws[src][:, c["inv"]].astype(np.float64)
                res = {}
                for name, kind, a, b_, bp, _ in FAMILIES:
                    if a == "daily" or b_ == "daily":
                        if c["cell"]["horizon"] == 1:
                            continue
                    xa = c["gross"][a] - bp * 1e-4 * c["turn"][a]
                    xb = c["gross"][b_] - bp * 1e-4 * c["turn"][b_]
                    d_hat = metric(xa, kind) - metric(xb, kind)
                    d_star = boot_metric(W, xa, kind) - boot_metric(W, xb, kind)
                    res[name] = (d_hat, d_star, metric(xb, kind))
                per[(src, c["cell"]["horizon"], c["cell"]["option_type"], c["cell"]["moneyness"])] = (
                    res, c["n_paths"], c["n_dates"])
        stats_by_block[L] = per
    for name, kind, a, b_, bp, role in FAMILIES:
        fam = {"metric": kind, "finer": a, "coarser": b_, "cost_bp": bp, "role": role, "by_block": {}}
        for L in blocks:
            per = stats_by_block[L]
            keys = [k for k in sorted(per) if name in per[k][0]]
            d_hat = np.array([per[k][0][name][0] for k in keys])
            d_star = np.stack([per[k][0][name][1] for k in keys], axis=1)
            base = np.array([per[k][0][name][2] for k in keys])
            se = d_star.std(axis=0, ddof=1)
            T = d_hat / se
            Tstar = (d_star - d_hat) / se
            p = (1 + np.sum(np.abs(Tstar) >= np.abs(T), axis=0)) / (reps + 1)
            p_holm, p_bh, p_rw = holm(p), bh(p), romano_wolf(T, Tstar)
            lo, hi = np.percentile(d_star, [2.5, 97.5], axis=0)
            # basic (pivot) interval = 2 D_hat - percentiles: also centred on the estimate
            summary = {
                "m": len(keys),
                "finer_lower_point": int(np.sum(d_hat < 0)),
                "percentile_ci_excludes_zero_negative": int(np.sum(hi < 0)),
                "percentile_ci_excludes_zero_positive": int(np.sum(lo > 0)),
                "marginal_p_lt_alpha": {"negative": int(np.sum((p < ALPHA) & (d_hat < 0))),
                                        "positive": int(np.sum((p < ALPHA) & (d_hat > 0)))},
                "holm": {"negative": int(np.sum((p_holm < ALPHA) & (d_hat < 0))),
                         "positive": int(np.sum((p_holm < ALPHA) & (d_hat > 0)))},
                "romano_wolf_maxT": {"negative": int(np.sum((p_rw < ALPHA) & (d_hat < 0))),
                                     "positive": int(np.sum((p_rw < ALPHA) & (d_hat > 0)))},
                "bh_fdr_exploratory": {"negative": int(np.sum((p_bh < ALPHA) & (d_hat < 0))),
                                       "positive": int(np.sum((p_bh < ALPHA) & (d_hat > 0)))},
                "min_marginal_p": float(p.min()),
            }
            block = {"summary": summary}
            if L == PRIMARY_BLOCK:
                block["cells"] = [{
                    "source": k[0], "horizon": k[1], "option_type": k[2], "moneyness": k[3],
                    "n_paths": per[k][1], "n_dates": per[k][2],
                    "diff": round(float(d_hat[i]), 4), "coarser_metric": round(float(base[i]), 4),
                    "diff_pct_of_coarser": round(float(100 * d_hat[i] / base[i]), 2),
                    "se": round(float(se[i]), 4), "ci95": [round(float(lo[i]), 4), round(float(hi[i]), 4)],
                    "p": float(p[i]), "p_holm": float(p_holm[i]), "p_rw": float(p_rw[i]),
                    "p_bh": float(p_bh[i])} for i, k in enumerate(keys)]
            fam["by_block"][str(L)] = block
        out["families"][name] = fam
    return out


def cells_for(paths, idx, cols, source: str, stats_mod) -> list[dict]:
    """Completed baseline-exit cells of one source in the shape :func:`analyse` needs."""
    out = []
    for h in engine.HORIZONS:
        for otype in ("CE", "PE"):
            for mny in engine.MONEYNESS:
                comp = [p for p in paths if p["horizon"] == h and p["exit_rule"] == "baseline"
                        and p["option_type"] == otype and p["moneyness"] == mny and p["outcome"] == "completed"]
                if len(comp) < 30:
                    continue
                gross, turn, _ = stats_mod.cell_arrays(comp, idx, cols, h, "baseline")
                dates = np.array([p["entry_date"].toordinal() for p in comp])
                out.append({"cell": {"source": source, "horizon": h, "option_type": otype, "moneyness": mny},
                            "dates": dates, "gross": gross, "turn": turn, "n_paths": len(comp),
                            "n_dates": int(np.unique(dates).size)})
    return out
