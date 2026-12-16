"""Checks that validate the authoritative calendar against circulars and Rahul data.

Synthetic inputs pin the logic; the real-data assertions live at the bottom and
skip when the git-ignored archives are absent.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pytest

from data.calendar_validation import (
    SEPTEMBER_2025_REGRESSION,
    DailyAggregate,
    RahulProbeScan,
    check_holidays,
    check_official_range_containment,
    check_realignments,
    check_rollover_continuity,
    check_september_2025,
    compare_resolvers,
    count_observations,
    phase1_calendar,
)
from data.expiry_calendar import ListedExpiryCalendar, TradeDateListing

REPO_ROOT = Path(__file__).resolve().parents[1]
REF = REPO_ROOT / "data/reference"
D = date


def _listings(entries: dict[date, tuple[date, ...]]) -> ListedExpiryCalendar:
    return ListedExpiryCalendar(
        TradeDateListing(t, e, tuple(10 for _ in e)) for t, e in entries.items()
    )


# ------------------------------------------------------------ realignments


def _realignment_calendar() -> ListedExpiryCalendar:
    return _listings({
        D(2025, 7, 31): (D(2025, 7, 31), D(2025, 9, 25)),
        D(2025, 8, 1): (D(2025, 8, 7), D(2025, 9, 30)),
        D(2025, 9, 30): (D(2025, 9, 30),),
    })


def test_a_realignment_visible_at_its_cutover_is_confirmed():
    result = check_realignments(_realignment_calendar(), [
        {"old_expiry": "2025-09-25", "new_expiry": "2025-09-30", "circular": "c",
         "last_trade_date_with_old_expiry": "2025-07-31"}
    ])
    assert result["passed"] and result["realignments_confirmed"] == 1
    assert result["contract_counts_preserved"] == 1


def test_a_realignment_at_the_wrong_cutover_is_rejected():
    result = check_realignments(_realignment_calendar(), [
        {"old_expiry": "2025-09-25", "new_expiry": "2025-09-30", "circular": "c",
         "last_trade_date_with_old_expiry": "2025-08-01"}
    ])
    assert not result["passed"]
    assert result["details"][0]["old_last_listed_on_cutover"] is False


# ---------------------------------------------------------------- holidays


def _prov(status_by_day: dict[str, str]) -> list[dict[str, str]]:
    return [{"trade_date": d, "status": s} for d, s in status_by_day.items()]


def _holiday(day: str, muhurat: bool = False) -> dict[str, str]:
    return {"holiday_date": day, "muhurat_session": "true" if muhurat else "false"}


def test_weekday_404s_are_matched_to_circular_holidays():
    cal = _listings({D(2025, 8, 14): (D(2025, 8, 14),)})
    prov = _prov({"2025-08-14": "ok", "2025-08-15": "not_a_trading_day",
                  "2025-08-16": "not_a_trading_day"})
    result = check_holidays(prov, [_holiday("2025-08-15")], cal, [D(2025, 8, 14)])
    assert result["passed"]
    assert result["weekday_404_explained_by_located_circular"] == 1
    assert result["weekday_404_without_located_circular"] == []


def test_a_404_without_a_circular_is_reported_not_hidden():
    cal = _listings({D(2024, 1, 19): (D(2024, 1, 25),)})
    prov = _prov({"2024-01-19": "ok", "2024-01-22": "not_a_trading_day"})
    result = check_holidays(prov, [], cal, [D(2024, 1, 19)])
    assert result["weekday_404_without_located_circular"] == ["2024-01-22"]


def test_a_rahul_trade_date_on_a_non_trading_day_fails():
    cal = _listings({D(2025, 8, 14): (D(2025, 8, 14),)})
    prov = _prov({"2025-08-14": "ok", "2025-08-15": "not_a_trading_day"})
    result = check_holidays(prov, [_holiday("2025-08-15")], cal, [D(2025, 8, 15)])
    assert not result["passed"]
    assert result["rahul_trade_dates_on_non_trading_days"] == ["2025-08-15"]


def test_muhurat_sessions_may_have_a_bhavcopy():
    cal = _listings({D(2025, 10, 21): (D(2025, 10, 28),)})
    prov = _prov({"2025-10-21": "ok"})
    result = check_holidays(prov, [_holiday("2025-10-21", muhurat=True)], cal, [])
    assert result["passed"]
    assert result["muhurat_sessions_with_bhavcopy"] == ["2025-10-21"]


# ---------------------------------------------------------- September 2025


def test_the_phase1_calendar_reproduces_the_old_wrong_answer():
    old = phase1_calendar()
    assert old.resolve_expiry_code(D(2025, 9, 24), 1) == D(2025, 9, 25)


def test_september_check_gates_on_resolvers_but_not_on_the_baseline():
    cal = _listings({
        D(2025, 7, 31): (D(2025, 7, 31), D(2025, 9, 25)),
        D(2025, 8, 1): (D(2025, 8, 7), D(2025, 9, 30)),
        **{t: e for t, e in SEPTEMBER_2025_REGRESSION.items()},
        D(2025, 9, 30): (D(2025, 9, 30),),
    })
    result = check_september_2025(cal, baseline=("phase1_manual", phase1_calendar()))
    assert result["passed"]
    assert result["old_2025_09_25_last_listed"] == "2025-07-31"
    assert result["new_2025_09_30_first_listed"] == "2025-08-01"
    assert result["listed_together_on_any_trade_date"] is False
    assert not result["resolutions"]["phase1_manual"]["2025-09-24"]["matches_expected"]


def test_september_check_fails_if_both_dates_are_ever_live_together():
    cal = _listings({
        D(2025, 8, 1): (D(2025, 8, 7), D(2025, 9, 25), D(2025, 9, 30)),
        **{t: e for t, e in SEPTEMBER_2025_REGRESSION.items()},
    })
    assert check_september_2025(cal)["passed"] is False


# ------------------------------------------------------- resolver comparison


def test_compare_resolvers_counts_fail_closed_and_wrong_answers():
    cal = _listings({D(2025, 9, 24): SEPTEMBER_2025_REGRESSION[D(2025, 9, 24)]})
    result = compare_resolvers(cal, phase1_calendar(), [D(2025, 9, 24)])
    assert result["pairs_answered"] == 3
    assert result["pairs_agreeing_with_authoritative"] == 0
    assert result["trade_dates_all_three_resolved"] == 1


def test_observation_counts_split_resolved_and_unresolved():
    cal = _listings({D(2025, 9, 24): SEPTEMBER_2025_REGRESSION[D(2025, 9, 24)]})
    scan = RahulProbeScan(rows_by_date_code={(D(2025, 9, 24), 1): 5, (D(2025, 9, 26), 1): 7})
    result = count_observations(scan, cal)
    assert result["rows_resolved"] == 5 and result["rows_unresolved"] == 7
    assert result["unresolved_dates_sample"] == {"2025-09-26": [1]}


# ------------------------------------------------------------ fingerprints


def _agg(high, low, oi, *, first="2025-09-24T03:45:00+00:00", last="2025-09-24T09:59:00+00:00",
         first_oi=None, close=10.0, open_=10.0, volume=75):
    a = DailyAggregate()
    a.observe(high, low, volume, first, first_oi if first_oi is not None else oi, open_, close)
    a.observe(high, low, volume, last, oi, open_, close)
    return a


def _write_official(cache: Path, rows) -> None:
    cache.mkdir(exist_ok=True)
    with (cache / f"nifty_contracts_{rows[0].trade_date:%Y%m%d}.csv").open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["trade_date", "expiry_date", "actual_expiry_date", "strike", "option_type",
                    "open", "high", "low", "close", "open_interest", "volume_contracts"])
        for r in rows:
            w.writerow([r.trade_date, r.expiry_date, r.actual_expiry_date, r.strike,
                        r.option_type, r.open, r.high, r.low, r.close, r.open_interest,
                        r.volume_contracts])


def test_containment_and_oi_both_peak_at_the_resolved_expiry(tmp_path: Path):
    from data.nse_udiff import ContractRow

    day = D(2025, 9, 24)
    cal = _listings({day: (D(2025, 9, 30), D(2025, 10, 7))})
    rows = [
        ContractRow(day, D(2025, 9, 30), D(2025, 9, 30), 25000.0, "CE", 1, 20, 5, 10, 1000, 1),
        ContractRow(day, D(2025, 10, 7), D(2025, 10, 7), 25000.0, "CE", 1, 60, 40, 50, 90, 1),
    ]
    cache = tmp_path / "probes"
    _write_official(cache, rows)
    scan = RahulProbeScan(daily={(day, 1, 25000.0, "CE"): _agg(15, 6, 1020)})
    result = check_official_range_containment(scan, cal, cache, candidate_ranks=2)
    assert result["passed"] and result["both_fingerprints_match"] == 1

    wrong = RahulProbeScan(daily={(day, 1, 25000.0, "CE"): _agg(55, 45, 91)})
    assert check_official_range_containment(wrong, cal, cache, candidate_ranks=2)["passed"] is False


def test_stale_zero_volume_fragments_are_not_range_evidence(tmp_path: Path):
    """A zero-volume fragment carrying an old price is counted as stale, not scored."""
    from data.nse_udiff import ContractRow

    day = D(2025, 5, 19)
    cal = _listings({day: (D(2025, 5, 22), D(2025, 6, 5))})
    rows = [
        ContractRow(day, D(2025, 5, 22), D(2025, 5, 22), 24000.0, "CE", 1, 20, 5, 10, 1000, 1),
        ContractRow(day, D(2025, 5, 22), D(2025, 5, 22), 24100.0, "CE", 1, 20, 5, 10, 500, 1),
        ContractRow(day, D(2025, 6, 5), D(2025, 6, 5), 24000.0, "CE", 1, 60, 40, 50, 90, 1),
        ContractRow(day, D(2025, 6, 5), D(2025, 6, 5), 24100.0, "CE", 0, 0, 0, 0, 80, 0),
    ]
    cache = tmp_path / "probes"
    _write_official(cache, rows)
    scan = RahulProbeScan(daily={
        (day, 1, 24000.0, "CE"): _agg(15, 6, 1000),
        # Zero-volume, carried price far outside today's traded range:
        (day, 1, 24100.0, "CE"): _agg(99, 98, 505, volume=0),
    })
    result = check_official_range_containment(scan, cal, cache, candidate_ranks=2)
    assert result["passed"]
    assert result["traded_fragments_scored_resolved"] == 1
    assert result["stale_only_fragments_resolved"] == 1
    assert result["stale_only_outside_official_range"] == 1


def test_rollover_requires_codes_to_shift_after_an_expiry():
    t, t2 = D(2025, 9, 23), D(2025, 9, 24)
    cal = _listings({
        t: (D(2025, 9, 23), D(2025, 9, 30), D(2025, 10, 7), D(2025, 10, 14)),
        t2: (D(2025, 9, 30), D(2025, 10, 7), D(2025, 10, 14)),
    })
    day1 = "2025-09-23T09:59:00+00:00"
    day2 = "2025-09-24T03:45:00+00:00"
    daily = {}
    for k in range(5):
        strike = 25000.0 + 50 * k
        for code, oi in ((1, 100), (2, 200), (3, 300)):
            daily[(t, code, strike, "CE")] = _agg(1, 1, oi + k, first=day1, last=day1)
        # Next day, the old code-2 contract (OI 200+k) is code 1, and so on.
        for code, oi in ((1, 200), (2, 300), (3, 999)):
            daily[(t2, code, strike, "CE")] = _agg(1, 1, oi + k, first=day2, last=day2)
    result = check_rollover_continuity(RahulProbeScan(daily=daily), cal)
    assert result["passed"]
    assert result["expiry_shift_days"] == 1
    assert result["outcomes"]["agree"] == 3

    # If Rahul did NOT shift (code 1 still carries the expired contract's OI), it fails.
    for k in range(5):
        daily[(t2, 1, 25000.0 + 50 * k, "CE")] = _agg(1, 1, 100 + k, first=day2, last=day2)
    assert check_rollover_continuity(RahulProbeScan(daily=daily), cal)["passed"] is False


# ------------------------------------------------------------- real data


listings_only = pytest.mark.skipif(
    not (REF / "nse_expiry_listings.csv").exists(), reason="official listings not built"
)


def _read(name: str) -> list[dict[str, str]]:
    with (REF / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@listings_only
def test_every_documented_realignment_is_visible_in_the_official_listings():
    cal = ListedExpiryCalendar.from_csv(REF / "nse_expiry_listings.csv")
    result = check_realignments(cal, _read("nse_expiry_realignments.csv"))
    assert result["realignments_checked"] == 12
    assert result["passed"], [d for d in result["details"] if not d["passed"]]


@listings_only
def test_official_404s_match_holiday_circulars():
    from data.build_calendar import read_rahul_trade_dates_csv

    cal = ListedExpiryCalendar.from_csv(REF / "nse_expiry_listings.csv")
    result = check_holidays(
        _read("nse_udiff_provenance.csv"), _read("nse_fo_trading_holidays.csv"), cal,
        read_rahul_trade_dates_csv(REF / "rahul_trade_dates.csv"),
    )
    assert result["passed"]
    # The only weekday closure whose F&O circular was not located.
    assert result["weekday_404_without_located_circular"] == ["2024-01-22"]
    assert result["settled_expiries_on_holidays"] == []


@listings_only
def test_the_real_september_2025_transition():
    cal = ListedExpiryCalendar.from_csv(REF / "nse_expiry_listings.csv")
    result = check_september_2025(cal, baseline=("phase1_manual", phase1_calendar()))
    assert result["passed"]
    assert result["contract_counts_at_handover"] == {
        "2025-07-31": {"2025-09-25": 198}, "2025-08-01": {"2025-09-30": 198}
    }


@listings_only
def test_every_rahul_trade_date_resolves_all_three_codes():
    from data.build_calendar import read_rahul_trade_dates_csv

    cal = ListedExpiryCalendar.from_csv(REF / "nse_expiry_listings.csv")
    codes = read_rahul_trade_dates_csv(REF / "rahul_trade_dates.csv")
    assert len(codes) == 387
    for day in codes:
        resolved = [cal.resolve_expiry_code(day, c) for c in (1, 2, 3)]
        assert resolved == sorted(set(resolved)) and resolved[0] >= day


# ------------------------------------------------ offline probe-cache rebuild


def test_probe_cache_can_be_rebuilt_offline_from_local_official_files(tmp_path, make_udiff_zip, udiff_rows):
    import hashlib

    from data.calendar_validation import load_official_contracts
    from data.nse_udiff import NseSourceError

    payload = make_udiff_zip(udiff_rows)
    local = tmp_path / "official"
    local.mkdir()
    (local / "BhavCopy_NSE_FO_0_0_0_20250102_F_0000.csv.zip").write_bytes(payload)
    good = {"2025-01-02": {"sha256": hashlib.sha256(payload).hexdigest()}}
    rows, prov = load_official_contracts(D(2025, 1, 2), tmp_path / "probes", good, import_dir=local)
    assert len(rows) == 4 and prov["sha256_matches_ledger"] is True
    assert (tmp_path / "probes" / "nifty_contracts_20250102.csv").exists()

    with pytest.raises(NseSourceError, match="does not match the provenance ledger"):
        load_official_contracts(D(2025, 1, 2), tmp_path / "probes2", {"2025-01-02": {"sha256": "x"}},
                                import_dir=local)


def test_rahul_build_fails_closed_without_the_probe_cache(tmp_path):
    from data.build_store import load_official_contract_sets

    with pytest.raises(SystemExit, match="run `python -m data.expiry_audit`"):
        load_official_contract_sets([D(2025, 1, 2)], tmp_path / "missing")
