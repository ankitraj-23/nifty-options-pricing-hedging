"""Synthetic Black-Scholes markets for the hedging engine (validation only, never research data).

:class:`SyntheticMarket` has the interface :func:`hedging.engine.simulate_entry` uses
(``source``, ``trading_days``, ``get``, ``financing_rate``), so the **same** engine code runs on
synthetic days whose option closes are exact BSM prices and whose IV rows are exact (sigma, F, D,
T, S).  :func:`run_validation` checks, under the model's own assumptions (constant sigma, r, q,
continuous GBM in calendar time, no costs), that discrete delta hedging behaves as the theory
predicts: mean hedged P&L near zero and SD falling roughly like 1/sqrt(number of rebalances) for
intraday paths (no overnight gaps), while multi-day hedges keep an overnight-gap floor that more
intraday rebalancing cannot remove.

Run::

    PYTHONPATH=src python -m hedging.synthetic          # writes reports/hedging_synthetic.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from pricing.black_scholes import price as bsm_price

from .engine import (MIN_PER_YEAR, STRATEGIES, bar_end_minutes, expiry_minutes, simulate_entry)
from .jsonio import write_json
from .market import EPOCH, SESSION_MINUTES, ContractDay, DayData, IVDay

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = 20261217


def weekdays(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def make_day(day: date, spot: np.ndarray, strikes, expiry: date, *, sigma: float, r: float, q: float,
             rate: float | None = None, session=(0, SESSION_MINUTES - 1)) -> DayData:
    """One synthetic day: exact BSM closes and IV rows for CE and PE at each strike."""
    spot = np.asarray(spot, float)
    pit = (expiry - EPOCH).days
    ends = np.array([bar_end_minutes(day, m) for m in range(SESSION_MINUTES)])
    T = (expiry_minutes(pit) - ends) / MIN_PER_YEAR
    ok = np.isfinite(spot) & (T > 0)
    dd = DayData(day=day, spot=spot.copy(), session=session, rate=r if rate is None else rate)
    for K in strikes:
        for is_call in (True, False):
            close = np.full(SESSION_MINUTES, np.nan)
            close[ok] = bsm_price(spot[ok], K, T[ok], r, q, sigma, "call" if is_call else "put")
            key = (pit, float(K), is_call)
            dd.contracts[key] = ContractDay(close, ok.copy(), ok.copy(), pit)
            nan = np.full(SESSION_MINUTES, np.nan)
            iv, F, D, TT, S = (nan.copy() for _ in range(5))
            iv[ok] = sigma
            F[ok] = spot[ok] * np.exp((r - q) * T[ok])
            D[ok] = np.exp(-r * T[ok])
            TT[ok], S[ok] = T[ok], spot[ok]
            dd.iv[key] = IVDay(iv, F, D, TT, S)
    return dd


class SyntheticMarket:
    def __init__(self, days: list[DayData], trading_days: list[date] | None = None, source="synthetic",
                 calendar: list[date] | None = None):
        self.source = source
        self.days = {d.day: d for d in days}
        self.trading_days = trading_days or sorted(self.days)
        self.calendar = calendar or self.trading_days
        self.loaded = 0

    def get(self, day: date):
        return self.days.get(day)

    def financing_rate(self, day: date) -> float:
        dd = self.days.get(day)
        if dd is not None:
            return dd.rate
        return next(iter(self.days.values())).rate


def gbm_spot(days: list[date], s0: float, sigma: float, mu: float, rng) -> dict[date, np.ndarray]:
    """Minute closes of a calendar-time GBM: overnight/weekend gaps carry their calendar variance."""
    out, s, prev_end = {}, s0, None
    for d in days:
        ends = np.array([bar_end_minutes(d, m) for m in range(SESSION_MINUTES)], float)
        gaps = np.diff(np.r_[ends[0] - 1 if prev_end is None else prev_end, ends]) / MIN_PER_YEAR
        z = rng.standard_normal(SESSION_MINUTES)
        path = s * np.exp(np.cumsum((mu - 0.5 * sigma ** 2) * gaps + sigma * np.sqrt(gaps) * z))
        out[d], s, prev_end = path, path[-1], ends[-1]
    return out


def simulate_paths(n_paths: int, horizon: int, *, sigma=0.15, r=0.065, q=0.0, mu=0.0, dte=7,
                   s0=24000.0, seed=SEED, scenario="baseline") -> dict[str, np.ndarray]:
    """Discounted terminal P&L per strategy over independent synthetic ATM-call paths."""
    rng = np.random.default_rng(seed)
    days = weekdays(date(2020, 1, 6), max(horizon, 1) + dte + 2)
    expiry = days[dte]
    pnl = {s: [] for s in STRATEGIES}
    trades = {s: [] for s in STRATEGIES}
    for _ in range(n_paths):
        spots = gbm_spot(days[:horizon], s0, sigma, mu, rng)
        strikes = [round(s0 / 50) * 50]
        market = SyntheticMarket([make_day(d, spots[d], strikes, expiry, sigma=sigma, r=r, q=q)
                                  for d in days[:horizon]], trading_days=days)
        rec = simulate_entry(market, 0, 1, True, "ATM", horizons=(horizon,), exit_rules=("baseline",))[0]
        assert rec["path"]["outcome"] == "completed", rec["path"]
        for s in STRATEGIES:
            res = rec["results"][s][scenario]
            pnl[s].append(res["gross"] * res["discount"])
            trades[s].append(res["n_trades"])
    return {"pnl": {s: np.array(v) for s, v in pnl.items()},
            "trades": {s: float(np.mean(v)) for s, v in trades.items()}}


GRID_OF = {"60min": tuple(range(0, 361, 60)), "30min": tuple(range(0, 361, 30)),
           "15min": tuple(range(0, 361, 15)), "daily": (360,), "static": ()}


def theory_variance(strategy: str, horizon: int, *, sigma=0.15, r=0.065, s0=24000.0, dte=7,
                    exec_lag_bars: int = 1, n_gh: int = 48) -> dict:
    """Leading-order variance of the discrete delta-hedging error for the engine's actual schedule.

    The hedge in force on (e_k, e_{k+1}] is the delta at decision instant d_k (end of bar g),
    executed ``exec_lag_bars`` later.  With ``Delta_t - h_t ~ Gamma_t (S_t - S_{d_k})`` and GBM in
    calendar time, ``Var ~ sigma^4 sum_steps E[Gamma^2 S^4] (lag_start L + L^2 / 2)`` over the
    spot's steps (1-minute bars intraday, one step per overnight/weekend gap of length L), with
    ``lag_start`` = time since the decision whose delta is held.  For equally spaced intraday
    rebalancing every dt this is ``Gamma^2 S^4 sigma^4 T (dt/2 + delta)`` with delay delta, so the
    15/60-minute SD ratio is ``sqrt((7.5 + 1) / (30 + 1)) = 0.524`` (0.5 without the delay).
    ``E[Gamma^2 S^4]`` is integrated over the lognormal spot by Gauss-Hermite quadrature (zero
    drift).  Terminal liquidation is at the model price (no payoff kink); costs are zero.
    """
    days = weekdays(date(2020, 1, 6), max(horizon, 1) + dte + 2)
    expiry = days[dte]
    pit = (expiry - EPOCH).days
    path_days = days[:horizon]
    closes = [bar_end_minutes(d, m) for d in path_days for m in range(SESSION_MINUTES)]
    grid = GRID_OF[strategy]
    dec = [(bar_end_minutes(path_days[0], 0), bar_end_minutes(path_days[0], exec_lag_bars))]
    for off, d in enumerate(path_days):
        for g in grid:
            if (off == 0 and g <= 0) or (off == horizon - 1 and g >= 360):
                continue
            dec.append((bar_end_minutes(d, g), bar_end_minutes(d, g + exec_lag_bars)))
    exit_exec = bar_end_minutes(path_days[-1], 360 + exec_lag_bars)
    x, w = np.polynomial.hermite_e.hermegauss(n_gh)
    w = w / w.sum()
    t0 = dec[0][1]
    var, k = 0.0, 0
    for a, b in zip(closes[:-1], closes[1:]):
        if a < t0 or b > exit_exec:
            continue
        while k + 1 < len(dec) and dec[k + 1][1] <= a:
            k += 1
        L = (b - a) / MIN_PER_YEAR
        lag = (a - dec[k][0]) / MIN_PER_YEAR
        tau = (a - t0) / MIN_PER_YEAR
        T = (expiry_minutes(pit) - a) / MIN_PER_YEAR
        S = s0 * np.exp(-0.5 * sigma ** 2 * tau + sigma * math.sqrt(max(tau, 1e-12)) * x)
        K = round(s0 / 50) * 50
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        g2s4 = (np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi) * S / (sigma * math.sqrt(T))) ** 2
        var += float(np.sum(w * g2s4)) * sigma ** 4 * (lag * L + 0.5 * L * L)
    return {"variance": var, "sd": math.sqrt(var), "rebalance_decisions": len(dec) - 1}


def _ratio_ci(a: np.ndarray, b: np.ndarray, reps: int = 4000, seed: int = SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(reps, a.size))
    r = a[idx].std(axis=1, ddof=1) / b[idx].std(axis=1, ddof=1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def run_validation(n_paths: int = 400, seeds=(SEED, SEED + 11, SEED + 22), n_conv: int = 1500) -> dict:
    out = {"seed": SEED, "n_paths": n_paths, "assumptions": "constant sigma=15%, r=6.5%, q=0, GBM in "
           "calendar time (overnight variance included), ATM call, 7 calendar-weekday DTE, exact BSM "
           "closes and exact IV rows, decision at bar end, execution one bar later, zero costs"}
    for horizon in (1, 5):
        t0 = time.perf_counter()
        sim = simulate_paths(n_paths, horizon)
        rows = {}
        for s in STRATEGIES:
            x = sim["pnl"][s]
            rows[s] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                       "se_mean": float(x.std(ddof=1) / math.sqrt(x.size)),
                       "mean_trades": sim["trades"][s]}
        out[f"H{horizon}"] = {"strategies": rows, "seconds": round(time.perf_counter() - t0, 1)}
    h1 = out["H1"]["strategies"]
    out["H1"]["sd_ratio_15_over_60"] = h1["15min"]["sd"] / h1["60min"]["sd"]
    out["H1"]["superseded_theory_ratio_sqrt_trades"] = {
        "value": math.sqrt((h1["60min"]["mean_trades"] - 2) / (h1["15min"]["mean_trades"] - 2)),
        "defect": "Phase 5A compared with sqrt(rebalances_60 / rebalances_15) = sqrt(5/23); the variance "
                  "scales with the hedging interval length (6 vs 24 intervals of 60 / 15 minutes) and the "
                  "one-bar execution delay adds delta x dt; see 'theory' (review correction)"}
    # review: schedule-exact leading-order theory, and convergence over more paths and seeds
    theory = {f"H{h}": {s: theory_variance(s, h)["sd"] for s in ("static", "daily", "60min", "30min", "15min")}
              for h in (1, 5)}
    theory["H1_no_delay"] = {s: theory_variance(s, 1, exec_lag_bars=0)["sd"] for s in ("60min", "15min")}
    t1 = theory["H1"]
    out["theory"] = {
        "sd": theory,
        "ratio_15_over_60": {"H1": t1["15min"] / t1["60min"],
                             "H1_no_delay": theory["H1_no_delay"]["15min"] / theory["H1_no_delay"]["60min"],
                             "closed_form_equal_spacing_with_delay": math.sqrt((7.5 + 1) / (30 + 1)),
                             "closed_form_no_delay": 0.5,
                             "H5": theory["H5"]["15min"] / theory["H5"]["60min"]},
        "definition": theory_variance.__doc__.strip().split("\n\n")[0]}
    conv = {}
    for h, n, seeds_h in ((1, n_conv, seeds), (5, n_conv // 2, seeds[:2])):
        per = []
        for sd_ in seeds_h:
            sim = simulate_paths(n, h, seed=sd_)
            x15, x30, x60 = (sim["pnl"][s] for s in ("15min", "30min", "60min"))
            per.append({"seed": sd_, "n_paths": n,
                        "sd": {s: float(sim["pnl"][s].std(ddof=1)) for s in ("static", "daily", "60min", "30min", "15min")},
                        "ratio_15_over_60": float(x15.std(ddof=1) / x60.std(ddof=1)),
                        "ratio_ci95_paths": _ratio_ci(x15, x60),
                        "mean_15min": float(x15.mean()), "se_mean_15min": float(x15.std(ddof=1) / math.sqrt(n))})
        conv[f"H{h}"] = per
    out["convergence"] = conv
    # implied-carry scenario with q != 0: the hedge then carries exactly the model's carry.
    sim_q = simulate_paths(n_paths // 2, 1, q=0.03, scenario="implied_carry", seed=SEED + 1)
    sim_q0 = simulate_paths(n_paths // 2, 1, q=0.03, scenario="baseline", seed=SEED + 1)
    out["carry_check_H1_q3pct"] = {
        s: {"implied_carry_mean": float(sim_q["pnl"][s].mean()),
            "baseline_no_dividend_mean": float(sim_q0["pnl"][s].mean())} for s in ("static", "15min")}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=int, default=400)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports/hedging_synthetic.json")
    args = parser.parse_args(argv)
    res = run_validation(args.paths)
    write_json(args.out, res)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
