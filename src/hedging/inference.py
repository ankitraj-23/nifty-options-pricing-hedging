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

Two designs (corrective review of 96b20af):

* :func:`analyse` - **development** design: per family the 48 baseline cells (2 sources x 4
  horizons x CE/PE x ATM/OTM/ITM), common date draws over the union of a source's cell dates.
* :func:`analyse_holdout` - **holdout** design of protocol section 7.4: per primary family exactly
  the 8 planned Rahul ATM cells (H = 1, 2, 3, 5 x CE/PE, baseline exit, ranks pooled), with date
  draws over the union of the *primary* cells' dates only; Holm (primary) and Romano-Wolf
  (sensitivity) over the same 8 cells.  OTM and ITM are two separate secondary families with their
  own date universes and draws, so they cannot change any primary p-value.

Degenerate cases (:func:`test_family`) never manufacture significance: a planned cell with fewer
than ``MIN_PATHS`` completed paths or ``2 x block`` distinct dates is ``insufficient``; replicates
whose statistic is not finite (e.g. a bootstrap sample with < 2 paths in the cell) are invalid
and dropped (a cell with < ``MIN_VALID_SHARE`` valid replicates is ``insufficient_bootstrap``);
a non-finite estimate is ``nonfinite_estimate``; a bootstrap SE at or below
``SE_TOL x max(1, |coarser metric|)`` is ``zero_difference_zero_se`` when ``|D| <= SE_TOL x
max(1, |coarser|)`` and ``degenerate_nonzero_zero_se`` otherwise.  Every non-testable cell gets
p = p_holm = p_bh = p_rw = 1, stays in the family (the planned family size m is never reduced)
and is excluded from the Romano-Wolf maximum; invalid replicates of a testable cell count as
exceeding every threshold in the max-T step (conservative).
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
MIN_PATHS = 30
MIN_VALID_SHARE = 0.5
SE_TOL = 1e-12
TESTABLE = "testable"
HOLDOUT_SOURCE = "rahul"
HOLDOUT_PRIMARY_FAMILIES = ("sd_gross:60min-static", "sd_gross:30min-60min", "sd_gross:15min-30min",
                            "rmse_net_5bp:15min-30min", "rmse_net_10bp:15min-30min")
HOLDOUT_CELLS = tuple((h, ot) for h in engine.HORIZONS for ot in ("CE", "PE"))      # 8 planned cells
HOLDOUT_SEED_OFFSET = {"ATM": 0, "OTM": 500, "ITM": 600}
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
    """Replicate SD / RMSE; NaN where a replicate has too few paths (s0 < 2 for SD, 0 for RMSE)."""
    s0 = W.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = (W @ x) / s0
        m2 = (W @ (x * x)) / s0
        out = (np.sqrt(np.maximum(m2 - m1 * m1, 0.0) * s0 / (s0 - 1)) if kind == "sd" else np.sqrt(m2))
    out[(s0 < (2 if kind == "sd" else 1)) | ~np.isfinite(out)] = np.nan
    return out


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
    """Step-down max-|T| adjusted p-values (T: m, Tstar: reps x m, both studentised, centred).
    Non-finite entries of Tstar count as exceeding every threshold (conservative)."""
    m = T.size
    order = np.argsort(-np.abs(T))
    absT = np.where(np.isfinite(Tstar), np.abs(Tstar), np.inf)
    adj = np.empty(m)
    prev = 0.0
    for j, c in enumerate(order):
        mx = absT[:, order[j:]].max(axis=1)
        p = (1 + np.sum(mx >= abs(T[c]))) / (Tstar.shape[0] + 1)
        prev = max(prev, p)
        adj[c] = prev
    return adj


def cell_estimates(cell: dict, W: np.ndarray | None, kind: str, a: str, b: str, bp: float):
    """(D_hat, replicate D*, coarser metric) of one cell and comparison; W None -> no replicates."""
    xa = np.asarray(cell["gross"][a], float) - bp * 1e-4 * np.asarray(cell["turn"][a], float)
    xb = np.asarray(cell["gross"][b], float) - bp * 1e-4 * np.asarray(cell["turn"][b], float)
    if xa.size < 2:
        return math.nan, None, math.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        d_hat = metric(xa, kind) - metric(xb, kind)
        base = metric(xb, kind)
    d_star = None if W is None else boot_metric(W, xa, kind) - boot_metric(W, xb, kind)
    return d_hat, d_star, base


def test_family(entries: list[dict], reps: int) -> tuple[list[dict], dict]:
    """Null-centred studentised tests with explicit degenerate-case handling (module docstring).

    ``entries``: one dict per PLANNED cell with ``d_hat``, ``d_star`` (reps array or None),
    ``base``, ``insufficient`` (bool) and descriptive keys.  The family size is len(entries).
    """
    m = len(entries)
    p = np.ones(m)
    T = np.full(m, np.nan)
    Tstar = np.full((reps, m), np.nan)
    rows = []
    for i, e in enumerate(entries):
        d_hat, d_star, base = e["d_hat"], e["d_star"], e["base"]
        tol = SE_TOL * max(1.0, abs(base) if math.isfinite(base) else 1.0)
        row = {k: v for k, v in e.items() if k not in ("d_hat", "d_star", "base", "insufficient")}
        row.update(diff=float(d_hat) if math.isfinite(d_hat) else None,
                   coarser_metric=float(base) if math.isfinite(base) else None)
        valid = d_star[np.isfinite(d_star)] if d_star is not None else np.array([])
        row["valid_replicates"] = int(valid.size)
        se = float(valid.std(ddof=1)) if valid.size > 1 else math.nan
        if e["insufficient"] or d_star is None:
            status = "insufficient_observations"
        elif not math.isfinite(d_hat):
            status = "nonfinite_estimate"
        elif valid.size < MIN_VALID_SHARE * reps:
            status = "insufficient_bootstrap"
        elif not math.isfinite(se) or se <= tol:
            status = "zero_difference_zero_se" if abs(d_hat) <= tol else "degenerate_nonzero_zero_se"
        else:
            status = TESTABLE
        row["status"] = status
        row["se"] = se if math.isfinite(se) else None
        row["diff_pct_of_coarser"] = (100 * d_hat / base) if (math.isfinite(d_hat) and math.isfinite(base)
                                                                and base != 0) else None
        row["ci95"] = ([float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))]
                       if valid.size > 1 else None)
        if status == TESTABLE:
            T[i] = d_hat / se
            ts = (d_star - d_hat) / se                    # NaN where the replicate is invalid
            Tstar[:, i] = ts
            ok = np.isfinite(ts)
            p[i] = (1 + np.sum(np.abs(ts[ok]) >= abs(T[i]))) / (ok.sum() + 1)
        rows.append(row)
    testable = np.isfinite(T)
    p_holm, p_bh = holm(p), bh(p)
    p_rw = np.ones(m)
    if testable.any():
        p_rw[testable] = romano_wolf(T[testable], Tstar[:, testable])
    neg = lambda q: int(np.sum((q < ALPHA) & testable & (np.nan_to_num(T) < 0)))
    pos = lambda q: int(np.sum((q < ALPHA) & testable & (np.nan_to_num(T) > 0)))
    for i, row in enumerate(rows):
        row.update(p=float(p[i]), p_holm=float(p_holm[i]), p_bh=float(p_bh[i]), p_rw=float(p_rw[i]))
    d = np.array([r["diff"] if r["diff"] is not None else np.nan for r in rows])
    lo = np.array([r["ci95"][0] if r["ci95"] else np.nan for r in rows])
    hi = np.array([r["ci95"][1] if r["ci95"] else np.nan for r in rows])
    summary = {
        "m": m, "testable": int(testable.sum()),
        "status_counts": {k: sum(1 for r in rows if r["status"] == k) for k in sorted({r["status"] for r in rows})},
        "finer_lower_point": int(np.sum(d < 0)),
        "percentile_ci_excludes_zero_negative": int(np.sum(hi < 0)),
        "percentile_ci_excludes_zero_positive": int(np.sum(lo > 0)),
        "marginal_p_lt_alpha": {"negative": neg(p), "positive": pos(p)},
        "holm": {"negative": neg(p_holm), "positive": pos(p_holm)},
        "romano_wolf_maxT": {"negative": neg(p_rw), "positive": pos(p_rw)},
        "bh_fdr_exploratory": {"negative": neg(p_bh), "positive": pos(p_bh)},
        "min_marginal_p": float(p.min()) if m else None,
    }
    return rows, summary


def _family_specs(names=None):
    return [f for f in FAMILIES if names is None or f[0] in names]


def analyse(cells_by_source: dict[str, list[dict]], reps: int = B, blocks=BLOCKS) -> dict:
    """Development design (48 cells per family; see module docstring)."""
    out = {"design": "development: 48 baseline cells per family (2 sources x 4 horizons x CE/PE x "
                     "ATM/OTM/ITM); common date draws over the union of each source's cell dates",
           "reps": reps, "blocks": list(blocks), "primary_block": PRIMARY_BLOCK, "seed": SEED,
           "alpha": ALPHA, "families": {}, "definition": __doc__.split("\n\n")[1].strip()}
    universe = {}
    for src, cells in cells_by_source.items():
        uniq = np.unique(np.concatenate([c["dates"] for c in cells])) if cells else np.array([], int)
        universe[src] = uniq
        for c in cells:
            c["inv"] = np.searchsorted(uniq, c["dates"])
    for name, kind, a, b_, bp, role in FAMILIES:
        fam = {"metric": kind, "finer": a, "coarser": b_, "cost_bp": bp, "role": role, "by_block": {}}
        for L in blocks:
            draws = {src: mbb_counts(u.size, L, reps, SEED + 1000 * L + i) if u.size >= 2 * L else None
                     for i, (src, u) in enumerate(sorted(universe.items()))}
            entries = []
            for src in sorted(cells_by_source):
                for c in cells_by_source[src]:
                    if "daily" in (a, b_) and c["cell"]["horizon"] == 1:
                        continue
                    insufficient = c["n_paths"] < MIN_PATHS or c["n_dates"] < 2 * L or draws[src] is None
                    W = None if insufficient else draws[src][:, c["inv"]].astype(np.float64)
                    d_hat, d_star, base = cell_estimates(c, W, kind, a, b_, bp)
                    entries.append({**c["cell"], "n_paths": c["n_paths"], "n_dates": c["n_dates"],
                                    "d_hat": d_hat, "d_star": d_star, "base": base, "insufficient": insufficient})
            entries.sort(key=lambda e: (e["source"], e["horizon"], e["option_type"], e["moneyness"]))
            rows, summary = test_family(entries, reps)
            block = {"summary": summary}
            if L == PRIMARY_BLOCK:
                block["cells"] = rows
            fam["by_block"][str(L)] = block
        out["families"][name] = fam
    return out


def analyse_holdout(cells: list[dict], reps: int = B, blocks=BLOCKS) -> dict:
    """Holdout design of protocol 7.4 (module docstring): ``cells`` = cells_for(..., planned=True)
    of the holdout source; primary families over exactly the 8 planned ATM cells, OTM and ITM as
    separate secondary families with their own date universes and draws."""
    by_key = {(c["cell"]["moneyness"], c["cell"]["horizon"], c["cell"]["option_type"]): c for c in cells}
    out = {"design": "holdout (protocol 7.4): primary = 8 planned Rahul ATM cells (H 1/2/3/5 x CE/PE, baseline "
                     "exit, ranks pooled) per family; Holm primary, Romano-Wolf sensitivity on the same 8 cells; "
                     "OTM and ITM are separate secondary families with independent date universes",
           "reps": reps, "blocks": list(blocks), "primary_block": PRIMARY_BLOCK, "seed": SEED, "alpha": ALPHA,
           "planned_cells": [list(k) for k in HOLDOUT_CELLS], "min_paths": MIN_PATHS, "primary": {}, "secondary": {}}
    for mny in ("ATM", "OTM", "ITM"):
        planned = [by_key.get((mny, h, ot)) for h, ot in HOLDOUT_CELLS]
        present = [c for c in planned if c is not None and c["n_paths"] > 0]
        uniq = np.unique(np.concatenate([c["dates"] for c in present])) if present else np.array([], int)
        target = out["primary"] if mny == "ATM" else out["secondary"].setdefault(mny, {})
        names = HOLDOUT_PRIMARY_FAMILIES
        for name, kind, a, b_, bp, role in _family_specs(names):
            fam = {"metric": kind, "finer": a, "coarser": b_, "cost_bp": bp, "moneyness": mny,
                   "role": "primary" if mny == "ATM" else "secondary", "by_block": {}}
            for L in blocks:
                draws = (mbb_counts(uniq.size, L, reps, SEED + 1000 * L + HOLDOUT_SEED_OFFSET[mny])
                         if uniq.size >= 2 * L else None)
                entries = []
                for (h, ot), c in zip(HOLDOUT_CELLS, planned):
                    desc = {"source": HOLDOUT_SOURCE, "horizon": h, "option_type": ot, "moneyness": mny}
                    if c is None or c["n_paths"] == 0:
                        entries.append({**desc, "n_paths": 0, "n_dates": 0, "d_hat": math.nan, "d_star": None,
                                        "base": math.nan, "insufficient": True})
                        continue
                    insufficient = c["n_paths"] < MIN_PATHS or c["n_dates"] < 2 * L or draws is None
                    W = None if insufficient else draws[:, np.searchsorted(uniq, c["dates"])].astype(np.float64)
                    d_hat, d_star, base = cell_estimates(c, W, kind, a, b_, bp)
                    entries.append({**desc, "n_paths": c["n_paths"], "n_dates": c["n_dates"], "d_hat": d_hat,
                                    "d_star": d_star, "base": base, "insufficient": insufficient})
                rows, summary = test_family(entries, reps)
                fam["by_block"][str(L)] = {"summary": summary, "cells": rows}
            target[name] = fam
    return out


def cells_for(paths, idx, cols, source: str, stats_mod, planned: bool = False) -> list[dict]:
    """Completed baseline-exit cells of one source in the shape :func:`analyse` needs.
    ``planned=False`` (development): cells with >= MIN_PATHS paths.  ``planned=True`` (holdout):
    every planned cell, empty ones included, so the family size is never silently reduced."""
    out = []
    for h in engine.HORIZONS:
        for otype in ("CE", "PE"):
            for mny in engine.MONEYNESS:
                comp = [p for p in paths if p["horizon"] == h and p["exit_rule"] == "baseline"
                        and p["option_type"] == otype and p["moneyness"] == mny and p["outcome"] == "completed"]
                if len(comp) < MIN_PATHS and not planned:
                    continue
                if comp:
                    gross, turn, _ = stats_mod.cell_arrays(comp, idx, cols, h, "baseline")
                else:
                    gross = turn = {s: np.array([]) for s in engine.STRATEGIES}
                dates = np.array([p["entry_date"].toordinal() for p in comp], dtype=np.int64)
                out.append({"cell": {"source": source, "horizon": h, "option_type": otype, "moneyness": mny},
                            "dates": dates, "gross": gross, "turn": turn, "n_paths": len(comp),
                            "n_dates": int(np.unique(dates).size)})
    return out
