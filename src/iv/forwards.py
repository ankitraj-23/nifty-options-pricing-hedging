"""Market-implied forwards from European put-call parity.

For a matched call/put at strike ``K``, expiry ``T`` and discount factor
``D``::

    C - P = D (F - K)      =>      F_K = K + (C - P) / D

Matching (all required): same source, same minute bar (``timestamp_utc``),
same point-in-time ``expiry_date``, same physical strike, both legs
``iv_candidate`` (traded in that minute, non-stale, price above the tick
floor -- see :mod:`data.quality`) and ``T > 0``.  Minute closes are the last
trade of each leg within the minute, so a pair is near-simultaneous, not
simultaneous; cross-strike dispersion measures that noise.

Estimator for one ``(minute, expiry)`` group
--------------------------------------------
* Use the ``N_PAIRS`` matched strikes nearest the observed spot in
  ``|ln(K/S)|`` (both legs carry time value there, and the deep in-the-money
  leg -- the least liquid -- is avoided).  Spot is only used to *rank* strikes.
* ``forward_all`` = median of their ``F_K``; ``n_all`` = number of pairs.
* **Leave-one-strike-out.**  For an option at strike ``K`` the forward used to
  price it is the median of the pairs **excluding strike K** (``forward``);
  for a strike outside the pair set that is ``forward_all``.  So no option is
  ever priced with a forward estimated from itself, and the call-put implied
  volatility agreement at a strike is an out-of-sample check.
* Dispersion: ``spread`` = (max - min) / median of the pairs used.

Reliability (``FORWARD_STATUS``): ``ok`` needs at least ``MIN_PAIRS`` pairs after
the exclusion and ``spread <= MAX_SPREAD``; otherwise ``too_few_pairs`` or
``dispersed``.  No fallback to another minute is applied: a forward is never
carried from an earlier minute or taken from a later one.  The thresholds
are justified empirically in the Phase-4 report.

Implied carry (diagnostic only): ``ln(F/S)/T`` is the annualised basis
``r - q``; it is unstable as ``T -> 0`` (a 1-point basis is 0.4%/yr at 30 days
but ~150%/yr at one hour) and is reported only for ``T >= CARRY_MIN_DAYS``.
"""

from __future__ import annotations

import numpy as np

N_PAIRS = 5
MIN_PAIRS = 2
MAX_SPREAD = 0.002          # 0.2% of the forward (calibrated in the report)
CARRY_MIN_DAYS = 7.0

FORWARD_STATUS = {"ok": 0, "too_few_pairs": 1, "dispersed": 2}
FORWARD_STATUS_NAMES = {v: k for k, v in FORWARD_STATUS.items()}


def group_key(ts_minute: np.ndarray, expiry_day: np.ndarray) -> np.ndarray:
    """One sortable int64 per (minute, expiry): minutes since epoch, days since epoch."""
    ts_minute = np.asarray(ts_minute, dtype=np.int64)
    expiry_day = np.asarray(expiry_day, dtype=np.int64)
    if expiry_day.size and (expiry_day.min() < 0 or expiry_day.max() >= 1_000_000):
        raise ValueError("expiry day number out of range")
    return ts_minute * 1_000_000 + expiry_day


def _group_ids(*keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(group_id per row, index of first row of each group)`` for sorted keys."""
    n = keys[0].size
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    change = np.zeros(n, dtype=bool)
    change[0] = True
    for k in keys:
        change[1:] |= k[1:] != k[:-1]
    return np.cumsum(change) - 1, np.flatnonzero(change)


def match_pairs(ts, expiry, strike, is_call, close, spot):
    """Matched call/put pairs among the given rows (one row per contract and minute).

    ``ts``: int64 minutes since the epoch (bar label); ``expiry``: int64 days
    since the epoch (point-in-time expiry date).

    Returns a dict of pair arrays: ``ts``, ``expiry``, ``strike``, ``call``,
    ``put``, ``spot``.
    """
    order = np.lexsort((is_call, strike, expiry, ts))
    ts_s, ex_s, k_s, c_s = ts[order], expiry[order], strike[order], is_call[order]
    same = (ts_s[1:] == ts_s[:-1]) & (ex_s[1:] == ex_s[:-1]) & (k_s[1:] == k_s[:-1])
    if (same & (c_s[1:] == c_s[:-1])).any():
        raise ValueError("duplicate (minute, expiry, strike, type) rows")
    first = np.flatnonzero(same & ~c_s[:-1] & c_s[1:])     # put then call (False < True)
    put_i, call_i = order[first], order[first + 1]
    return {"ts": ts[call_i], "expiry": expiry[call_i], "strike": strike[call_i],
            "call": close[call_i], "put": close[put_i], "spot": spot[call_i]}


def estimate(pairs: dict, discount: np.ndarray, n_pairs: int = N_PAIRS) -> dict:
    """Group forwards from matched pairs.

    ``discount``: ``D`` per pair (same for every pair of a group).  Returns
    per-group arrays ``ts``, ``expiry``, ``forward_all``, ``n_all``,
    ``spread_all``, and the ``(groups, n_pairs)`` matrices ``strikes`` and
    ``fk`` (NaN padded) used for leave-one-out.
    """
    fk = pairs["strike"] + (pairs["call"] - pairs["put"]) / discount
    dist = np.abs(np.log(pairs["strike"] / pairs["spot"]))
    order = np.lexsort((pairs["strike"], dist, pairs["expiry"], pairs["ts"]))
    ts, ex = pairs["ts"][order], pairs["expiry"][order]
    gid, starts = _group_ids(ts, ex)
    rank = np.arange(order.size) - starts[gid]
    keep = rank < n_pairs
    g = gid.size and int(gid[-1]) + 1
    strikes = np.full((g, n_pairs), np.nan)
    fmat = np.full((g, n_pairs), np.nan)
    strikes[gid[keep], rank[keep]] = pairs["strike"][order][keep]
    fmat[gid[keep], rank[keep]] = fk[order][keep]
    n_all = np.isfinite(fmat).sum(axis=1)
    with np.errstate(invalid="ignore"), _quiet():
        fwd = np.nanmedian(fmat, axis=1)
        spread = (np.nanmax(fmat, axis=1) - np.nanmin(fmat, axis=1)) / fwd
    return {"ts": ts[starts], "expiry": ex[starts], "forward_all": fwd, "n_all": n_all,
            "spread_all": spread, "strikes": strikes, "fk": fmat}


class _quiet:
    """Silence 'All-NaN slice' warnings from nanmedian on empty groups."""

    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        return self._w.__exit__(*exc)


def leave_one_out(groups: dict) -> dict:
    """Per group and pair column: forward, count and spread excluding that column."""
    fk = groups["fk"]
    g, m = fk.shape
    fwd = np.full((g, m), np.nan)
    cnt = np.zeros((g, m), dtype=np.int64)
    spr = np.full((g, m), np.nan)
    with np.errstate(invalid="ignore"), _quiet():
        for j in range(m):
            x = fk.copy()
            x[:, j] = np.nan
            fwd[:, j] = np.nanmedian(x, axis=1)
            cnt[:, j] = np.isfinite(x).sum(axis=1)
            spr[:, j] = (np.nanmax(x, axis=1) - np.nanmin(x, axis=1)) / fwd[:, j]
    return {"forward": fwd, "n": cnt, "spread": spr}


def assign(ts, expiry, strike, groups: dict, loo: dict, *, min_pairs: int = MIN_PAIRS,
           max_spread: float = MAX_SPREAD, leave_one_out: bool = True) -> dict:
    """Forward for each option row, excluding the row's own strike.

    ``leave_one_out=False`` (sensitivity analysis only) uses the in-sample
    ``forward_all`` for every row, so a strike in the pair set contributes to its
    own forward.

    Returns per-row arrays: ``forward`` (NaN unless status ok), ``forward_loo_raw``
    (the leave-one-strike-out value whatever its status), ``forward_all``
    (includes the target strike if it is a pair), ``n_pairs`` (used),
    ``spread`` (used), ``target_in_pairs`` (the row's strike was one of the
    group's pairs and was excluded) and ``status`` (:data:`FORWARD_STATUS`).
    """
    n = ts.size
    out = {"forward": np.full(n, np.nan), "forward_all": np.full(n, np.nan),
           "n_pairs": np.zeros(n, dtype=np.int16), "spread": np.full(n, np.nan),
           "target_in_pairs": np.zeros(n, dtype=bool),
           "status": np.full(n, FORWARD_STATUS["too_few_pairs"], dtype=np.int8),
           "forward_loo_raw": np.full(n, np.nan)}
    if groups["ts"].size == 0 or n == 0:
        return out
    # Locate each row's group by (ts, expiry); groups are sorted by (ts, expiry).
    g_key = group_key(groups["ts"], groups["expiry"])
    r_key = group_key(ts, expiry)
    pos = np.searchsorted(g_key, r_key)
    pos_c = np.minimum(pos, g_key.size - 1)
    found = (pos < g_key.size) & (g_key[pos_c] == r_key)
    rows = np.flatnonzero(found)
    gi = pos_c[rows]
    match = groups["strikes"][gi] == strike[rows, None]
    in_pairs = match.any(axis=1) & leave_one_out
    col = np.argmax(match, axis=1)
    fwd = np.where(in_pairs, loo["forward"][gi, col], groups["forward_all"][gi])
    cnt = np.where(in_pairs, loo["n"][gi, col], groups["n_all"][gi])
    spr = np.where(in_pairs, loo["spread"][gi, col], groups["spread_all"][gi])
    status = np.where(cnt < min_pairs, FORWARD_STATUS["too_few_pairs"],
                      np.where(~(spr <= max_spread), FORWARD_STATUS["dispersed"],
                               FORWARD_STATUS["ok"]))
    out["forward_all"][rows] = groups["forward_all"][gi]
    out["n_pairs"][rows] = cnt
    out["spread"][rows] = spr
    out["target_in_pairs"][rows] = in_pairs
    out["status"][rows] = status
    out["forward"][rows] = np.where(status == FORWARD_STATUS["ok"], fwd, np.nan)
    out["forward_loo_raw"][rows] = fwd
    return out
