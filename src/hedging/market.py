"""Per-day minute arrays for the hedging engine, read from the canonical store and IV partitions.

Only development trade dates are ever opened (:mod:`hedging.guard`).  Bar index ``m`` = minutes
after 09:15 IST (0 .. 374).  Arrays hold what is *observed* at each bar; nothing is
forward-filled.  Which bar may be used when is decided by :mod:`hedging.engine`.

Per day
    ``spot[m]``        index level of bar m (NaN if no valid spot: no option row of that minute
                       with a valid price and spot, the Phase-2b ``observed`` rule)
    ``session``        (first, last) bar of an official special session (Muhurat), else (0, 374)
    ``rate``           RBI 91-day T-bill rate (continuous) known before the day (financing)
Per contract ``(contract_expiry days since epoch, strike, is_call)``
    ``close[m]``       close of a bar with a valid price (NaN otherwise)
    ``observed[m]``    valid price and valid spot (entry selection, Phase-2b ``observed``)
    ``traded[m]``      ``backtest_candidate`` (traded, non-stale): option execution allowed
    ``pit``            point-in-time expiry (days since epoch) listed that day
Per contract, reliable IV rows only (``status == reliable``)
    ``iv, F, D, T, S`` of the row of bar m (NaN where none); available at the end of bar m.
"""

from __future__ import annotations

import csv
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data.canonical_store import partition_name
from data.dataset_profile import PROVENANCE_CSV, special_sessions
from data.quality import flags, ist_minute_of_day
from iv.build import DERIVED, FINAL_STATUS
from iv.rates import TbillCurve

from .guard import assert_development, development_days

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = REPO_ROOT / "data/processed"
SESSION_MINUTES = 375
FIRST_MINUTE = 9 * 60 + 15
EPOCH = date(1970, 1, 1)
#: expiries ranked beyond this (by point-in-time expiry among those present that day) are not
#: loaded; entries use ranks 1-3 and a held contract's rank can only fall over time.
MAX_RANK_LOADED = 5
SOURCE_SPAN = {"senthil": (date(2024, 1, 1), date(2024, 12, 31)),
               "rahul": (date(2025, 1, 1), date(2026, 7, 24))}

Key = tuple[int, float, bool]

CANON_COLS = ["timestamp_utc", "trade_date", "expiry_date", "contract_expiry", "strike",
              "option_type", "open", "high", "low", "close", "volume", "spot", "meta_source_spot"]
IV_COLS = ["timestamp_utc", "contract_expiry", "strike", "option_type", "iv", "forward",
           "discount", "T", "spot", "status"]


@dataclass
class ContractDay:
    close: np.ndarray
    observed: np.ndarray
    traded: np.ndarray
    pit: int


@dataclass
class IVDay:
    iv: np.ndarray
    F: np.ndarray
    D: np.ndarray
    T: np.ndarray
    S: np.ndarray


@dataclass
class DayData:
    day: date
    spot: np.ndarray
    session: tuple[int, int]
    rate: float
    contracts: dict[Key, ContractDay] = field(default_factory=dict)
    iv: dict[Key, IVDay] = field(default_factory=dict)


def days_since_epoch(d: date) -> int:
    return (d - EPOCH).days


def official_calendar(source: str) -> list[date]:
    """Every official trading day in the source's span (dates only; used to *plan* paths, so a
    path reaching into the holdout or past the sample end is recognised; never loaded)."""
    lo, hi = SOURCE_SPAN[source]
    with PROVENANCE_CSV.open(newline="", encoding="utf-8") as h:
        return sorted(date.fromisoformat(r["trade_date"]) for r in csv.DictReader(h)
                      if r["status"] == "ok" and lo.isoformat() <= r["trade_date"] <= hi.isoformat())


def official_trading_days(source: str, period: str = "development") -> list[date]:
    """Official NSE trading days (bhavcopy dates) in the source's span.

    ``period="development"`` (every Phase 5A caller) drops holdout dates before anything is read;
    ``"holdout"`` is used only by the protected :mod:`hedging.holdout` command.
    """
    days = official_calendar(source)
    if period == "development":
        return development_days(days)
    if period == "holdout":
        return sorted(set(days) - set(development_days(days)))
    raise ValueError(period)


def _np(t, name):
    return t.column(name).combine_chunks().to_numpy(zero_copy_only=False)


def _group_bounds(*cols):
    change = np.zeros(cols[0].size, bool)
    for c in cols:
        change[1:] |= c[1:] != c[:-1]
    change[0] = True
    starts = np.flatnonzero(change)
    return starts, np.r_[starts[1:], cols[0].size]


def build_day(day: date, canon, iv_table, rate: float, muhurat: bool) -> DayData:
    """Arrays of one trade date from its canonical rows and IV rows (pyarrow tables)."""
    f = flags(canon)
    idx = ist_minute_of_day(canon) - FIRST_MINUTE
    inside = (idx >= 0) & (idx < SESSION_MINUTES)
    observed = inside & f["valid_price"] & f["spot_valid"]
    traded = inside & f["backtest_candidate"]
    spot_col = _np(canon, "spot")
    spot = np.full(SESSION_MINUTES, np.nan)
    spot[idx[observed]] = spot_col[observed]
    session = (0, SESSION_MINUTES - 1)
    if muhurat and np.isfinite(spot).any():
        where = np.flatnonzero(np.isfinite(spot))
        session = (int(where[0]), int(where[-1]))
    cexp = _np(canon, "contract_expiry").astype("datetime64[D]").astype(np.int64)
    pit = _np(canon, "expiry_date").astype("datetime64[D]").astype(np.int64)
    strike = _np(canon, "strike")
    is_call = _np(canon, "option_type") == "CE"
    close = _np(canon, "close")
    keep_pit = np.unique(pit[observed])[:MAX_RANK_LOADED]
    sel = inside & np.isin(pit, keep_pit)
    out = DayData(day=day, spot=spot, session=session, rate=rate)
    order = np.flatnonzero(sel)[np.lexsort((idx[sel], is_call[sel], strike[sel], cexp[sel]))]
    if order.size:
        starts, ends = _group_bounds(cexp[order], strike[order], is_call[order])
        for a, b in zip(starts, ends):
            rows = order[a:b]
            m = idx[rows]
            c = np.full(SESSION_MINUTES, np.nan)
            ok = f["valid_price"][rows]
            c[m[ok]] = close[rows][ok]
            ob = np.zeros(SESSION_MINUTES, bool)
            ob[m[observed[rows]]] = True
            tr = np.zeros(SESSION_MINUTES, bool)
            tr[m[traded[rows]]] = True
            key = (int(cexp[rows[0]]), float(strike[rows[0]]), bool(is_call[rows[0]]))
            out.contracts[key] = ContractDay(c, ob, tr, int(pit[rows[0]]))
    if iv_table is not None and iv_table.num_rows:
        t = iv_table.filter(pc.equal(iv_table["status"], FINAL_STATUS["reliable"]))
        im = ist_minute_of_day(t) - FIRST_MINUTE
        ie = _np(t, "contract_expiry").astype("datetime64[D]").astype(np.int64)
        ik = _np(t, "strike")
        ic = _np(t, "option_type") == "CE"
        vals = {n: _np(t, c) for n, c in (("iv", "iv"), ("F", "forward"), ("D", "discount"),
                                          ("T", "T"), ("S", "spot"))}
        ok = (im >= 0) & (im < SESSION_MINUTES)
        order = np.flatnonzero(ok)[np.lexsort((im[ok], ic[ok], ik[ok], ie[ok]))]
        if order.size:
            starts, ends = _group_bounds(ie[order], ik[order], ic[order])
            for a, b in zip(starts, ends):
                rows = order[a:b]
                arrs = {}
                for n, v in vals.items():
                    arr = np.full(SESSION_MINUTES, np.nan)
                    arr[im[rows]] = v[rows]
                    arrs[n] = arr
                key = (int(ie[rows[0]]), float(ik[rows[0]]), bool(ic[rows[0]]))
                out.iv[key] = IVDay(**arrs)
    return out


class Market:
    """Lazy, bounded cache of :class:`DayData` for one source (development dates only)."""

    def __init__(self, source: str, *, processed: Path | None = None, derived: Path | None = None,
                 trading_days: list[date] | None = None, cache_days: int = 8,
                 allow_holdout: bool = False):
        self.source = source
        self.allow_holdout = allow_holdout
        self.processed = (processed or PROCESSED) / source
        self.derived = (derived or DERIVED) / source
        self.trading_days = trading_days if trading_days is not None else official_trading_days(source)
        assert_development(self.trading_days, allow_holdout=allow_holdout)
        self.calendar = official_calendar(source) if trading_days is None else list(trading_days)
        self.data_days = {d for d in self.trading_days
                          if (self.processed / partition_name(d) / "part-00000.parquet").exists()}
        self.muhurat = {date.fromisoformat(d) for d in special_sessions(self.trading_days)["muhurat"]}
        self.curve = TbillCurve()
        self.cache: OrderedDict[date, DayData] = OrderedDict()
        self.cache_days = cache_days
        self.loaded = 0

    def financing_rate(self, day: date) -> float:
        snap = self.curve.on(day)
        if snap is None or not snap.usable:
            raise ValueError(f"no usable T-bill rate before {day}")
        return float(snap.rate(0.0))

    def get(self, day: date) -> DayData | None:
        """Arrays of ``day``; None if the official day is missing from the data."""
        assert_development(day, allow_holdout=self.allow_holdout)
        if day in self.cache:
            self.cache.move_to_end(day)
            return self.cache[day]
        if day not in self.data_days:
            return None
        canon = pq.read_table(self.processed / partition_name(day) / "part-00000.parquet",
                              columns=CANON_COLS)
        iv_path = self.derived / partition_name(day) / "part-00000.parquet"
        iv_table = pq.read_table(iv_path, columns=IV_COLS) if iv_path.exists() else None
        dd = build_day(day, canon, iv_table, self.financing_rate(day), day in self.muhurat)
        self.loaded += 1
        self.cache[day] = dd
        while len(self.cache) > self.cache_days:
            self.cache.popitem(last=False)
        return dd
